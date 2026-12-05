import {describe, it, expect} from 'vitest'
import * as fs from 'node:fs'
import * as path from 'node:path'
import ts from 'typescript'
import {tgpu} from '@coreroot/gpu/kit'
import {composeNodeTree, call} from '@coreroot/gpu/composer'
import {tgpu as kitTgpu, d} from '@coreroot/gpu/kit'
import type {GpuShaderDefinition, GpuFragmentParams, Expr} from '@coreroot/gpu/contract'
import * as std from '@coreroot/std'
import * as library from '@coreroot/std/library/index'
import {
    parseComponentSource, componentSourceForExport, evaluateComponentIR, defineStoredComponent, sourceHash, isStoredComponent,
    validateShaderEnvelope, validateWgslEnvelope, wgslComponentSource, ComponentIRError, type StoredComponent,
} from '@coreroot/std/document/index'
import {buildRegistry, RootContainer} from './_patternHarness'

/**
 * The agent format's document layer: every example in examples/agent is parsed WITHOUT running it,
 * its IR evaluated back into a definition, and that definition compared with the one the file
 * produces when it really runs (the drift guard). Then each one composes to WGSL.
 */

const EXAMPLES = path.resolve(__dirname, '../../../examples/agent')
const files = fs.readdirSync(EXAMPLES).filter((f) => f.endsWith('.ts'))

/** Run a component file for real: transpile it and resolve its imports to the engine's std. */
function runModule(source: string): Record<string, unknown> {
    const js = ts.transpileModule(source, {compilerOptions: {module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022}}).outputText
    const module = {exports: {} as Record<string, unknown>}
    const require = (id: string) => {
        if (id === 'shaders/std') return std
        if (id === 'shaders/std/wgsl') return library
        throw new Error(`unexpected import ${id}`)
    }
    new Function('exports', 'module', 'require', js)(module.exports, module, require)
    return module.exports
}
function runFile(source: string): GpuShaderDefinition {
    const exports = runModule(source)
    return (exports.default ?? Object.values(exports)[0]) as GpuShaderDefinition
}

/** What must match between the parsed-and-evaluated definition and the run one. */
function shape(def: GpuShaderDefinition) {
    return {
        name: def.name,
        revision: def.revision,
        props: Object.fromEntries(Object.entries(def.props).map(([k, v]) => [k, JSON.stringify((v as {default: unknown}).default)])),
        requiresChild: !!def.requiresChild,
        usesPointer: !!def.usesPointer,
        animatedTime: def.animatedTime,
        extraFields: Object.keys(def.extraFields ?? {}).sort(),
        compute: typeof def.compute,
        uvRemap: typeof def.uvRemap,
    }
}

const genBody = kitTgpu.fn([d.vec2f], d.vec4f)((uv) => {
    'use gpu'
    return d.vec4f(uv.x, uv.y, 0.5, 1.0)
})
const Generator: GpuShaderDefinition = {
    name: 'Generator',
    props: {} as never,
    fragment: ({ctx}: GpuFragmentParams): Expr => call(genBody, 'genBody', [ctx.uv]),
}

describe('agent-format examples', () => {
    it('finds the examples', () => {
        expect(files.length).toBeGreaterThanOrEqual(12)
    })

    for (const file of files) {
        const source = fs.readFileSync(path.join(EXAMPLES, file), 'utf8')
        describe(file, () => {
            it('parses without running, and the IR matches running the file', () => {
                const parsed = parseComponentSource(source, ts, file)
                if (!parsed.ok) throw new Error(parsed.errors.map((e) => `${e.line}:${e.column} ${e.message}`).join('\n'))
                // The IR is plain JSON.
                const ir = JSON.parse(JSON.stringify(parsed.ir))
                const fromIR = evaluateComponentIR(ir)
                const fromRun = runFile(source)
                expect(shape(fromIR)).toEqual(shape(fromRun))
            })

            it('exports under a new name and identifier, still a valid component file', () => {
                const out = componentSourceForExport(source, ts, {identifier: 'Exported', name: 'Renamed_1234abcd', header: ['from a test']})
                expect(out).not.toBeNull()
                expect(out!.startsWith('// from a test\n')).toBe(true)
                const reparsed = parseComponentSource(out!, ts, file)
                if (!reparsed.ok) throw new Error(reparsed.errors.map((e) => `${e.line}:${e.column} ${e.message}`).join('\n'))
                expect(reparsed.ir.name).toBe('Renamed_1234abcd')
                const exports = runModule(out!)
                expect((exports.Exported as GpuShaderDefinition).name).toBe('Renamed_1234abcd')
                expect(exports.default ?? exports.Exported).toBeTruthy()
            })

            it('composes to WGSL', () => {
                const parsed = parseComponentSource(source, ts, file)
                if (!parsed.ok) throw new Error('parse failed')
                const stored: StoredComponent = {kind: 'source', source, ir: parsed.ir, irVersion: parsed.ir.v, parserVersion: parsed.ir.parser, hash: sourceHash(source)}
                const def = defineStoredComponent(stored)
                const wantsChild = def.requiresChild || !!def.uvRemap
                const {registry} = buildRegistry([
                    {id: 'root', def: RootContainer, parentId: null},
                    {id: 'c', def, parentId: 'root', metadata: {renderOrder: 0}},
                    ...(wantsChild ? [{id: 'gen', def: Generator, parentId: 'c', metadata: {renderOrder: 0}}] : []),
                ])
                const ir = composeNodeTree(registry)
                const text = tgpu.resolve([ir.finalPass.entry], {names: 'strict'})
                expect(text.length).toBeGreaterThan(100)
            })
        })
    }
})

describe('the reader refuses what a component file may not hold', () => {
    const refuse = (source: string) => {
        const r = parseComponentSource(source, ts)
        expect(r.ok).toBe(false)
        return r.ok ? [] : r.errors
    }

    it('names the line and column', () => {
        const errors = refuse(`import {defineShader, wgsl} from 'shaders/std'
const k = () => 3
export default defineShader({name: 'X', props: {}, paint: wgsl\`return vec4f(1.0);\`})`)
        expect(errors[0]).toMatchObject({line: 2, column: 11})
        expect(errors[0].message).toMatch(/functions cannot be part of a component/)
    })

    it('refuses other imports, let, loops and unknown words', () => {
        expect(refuse(`import fs from 'node:fs'\nimport {defineShader} from 'shaders/std'`)[0].message).toMatch(/imports may only come from/)
        expect(refuse(`import {defineShader} from 'shaders/std'\nlet x = 1`)[0].message).toMatch(/use const/)
        expect(refuse(`import {defineShader} from 'shaders/std'\nfor (;;) {}`)[0].message).toMatch(/a component file holds/)
        expect(refuse(`import {defineShader, registerShader} from 'shaders/std'`)[0].message).toMatch(/cannot be used in a component file/)
        expect(refuse(`import {defineShader} from 'shaders/std'\nimport {nope} from 'shaders/std/wgsl'`)[0].message).toMatch(/not in the WGSL library/)
    })

    it('folds arithmetic and inlines const numbers into WGSL', () => {
        const r = parseComponentSource(`import {defineShader, wgsl} from 'shaders/std'
const N = 4 * 2
export default defineShader({name: 'Folded', props: {k: {default: 1 / 2}}, paint: wgsl\`for (var i = 0; i < \${N}; i++) {} return vec4f(1.0);\`})`, ts)
        expect(r.ok).toBe(true)
        if (!r.ok) return
        expect((r.ir.definition.props as Record<string, {default: number}>).k.default).toBe(0.5)
        expect(JSON.stringify(r.ir.definition.paint)).toContain('i < 8')
    })

    it('keeps older envelopes working', () => {
        const def = defineStoredComponent({kind: 'wgsl', name: 'OldOne', props: {}, body: 'return vec4f(uv, 0.0, 1.0);'})
        expect(def.name).toBe('OldOne')
    })
})

describe('exports and imports the reader resolves', () => {
    const HEAD = `import {defineShader as make, wgsl as shaderBody} from 'shaders/std'\n`
    const BODY = `{name: 'Halo', props: {}, paint: shaderBody\`return vec4f(1.0);\`}`
    const parse = (source: string) => parseComponentSource(source, ts)
    const errorsOf = (source: string) => {
        const r = parse(source)
        return r.ok ? [] : r.errors.map((e) => e.message)
    }
    const exported = (source: string, identifier = 'Halo', name = 'Renamed') => {
        const out = componentSourceForExport(source, ts, {identifier, name})
        if (out === null) throw new Error('no output')
        const reparsed = parse(out)
        if (!reparsed.ok) throw new Error(reparsed.errors.map((e) => e.message).join('\n'))
        return {out, ir: reparsed.ir, exports: runModule(out)}
    }

    it('reads defineShader and wgsl through aliased imports, and not a look-alike', () => {
        const r = parse(`${HEAD}export default make(${BODY})`)
        expect(r.ok && r.ir.name).toBe('Halo')
        expect(exported(`${HEAD}export default make(${BODY})`).exports.default).toBeTruthy()
        expect(errorsOf(`import {p as defineShader, wgsl} from 'shaders/std'\nexport default defineShader({name: 'X', paint: wgsl\`return vec4f(1.0);\`})`)[0]).toMatch(/defineShader here is 'p'/)
    })

    it('resolves export default and export {…} to the definition binding', () => {
        const local = `${HEAD}const Halo = make(${BODY})\n`
        expect(parse(`${local}export default Halo`)).toMatchObject({ok: true, ir: {exportName: 'default'}})
        expect(parse(`${local}export {Halo}`)).toMatchObject({ok: true, ir: {exportName: 'Halo'}})
        expect(parse(`${local}export {Halo as default}`)).toMatchObject({ok: true, ir: {exportName: 'default'}})
        expect(parse(local)).toMatchObject({ok: true, ir: {exportName: 'Halo'}})
        expect(errorsOf(`${HEAD}const other = 1\nexport const Halo = make(${BODY})\nexport default other`)[0]).toMatch(/export default must be the component/)
        expect(errorsOf(`${HEAD}export default Halo\nconst Halo = make(${BODY})`)[0]).toMatch(/export default must be the component/)
        expect(errorsOf(`${HEAD}export const Halo = make(${BODY})\nexport {Halo}`)[0]).toMatch(/exported twice/)
    })

    it('applies the module allowlist to re-exports', () => {
        expect(errorsOf(`${HEAD}export default make(${BODY})\nexport {readFile} from 'node:fs'`)[0]).toMatch(/re-exports may only come from/)
        expect(errorsOf(`${HEAD}export default make(${BODY})\nexport * from './util'`)[0]).toMatch(/re-exports may only come from/)
    })

    it('spreads a const array', () => {
        const r = parse(`${HEAD}const stops = [0, 1]\nexport default make({name: 'S', props: {k: {default: [...stops, 2]}}, paint: shaderBody\`return vec4f(1.0);\`})`)
        expect(r.ok && (r.ir.definition.props as Record<string, {default: number[]}>).k.default).toEqual([0, 1, 2])
    })

    it('exports only what resolves to the component', () => {
        const source = `${HEAD}export const Other = 1\nexport const Comp = make(${BODY})\n`
        expect(() => componentSourceForExport(source, ts, {identifier: 'Other', name: 'X'})).toThrow(/already exports "Other"/)
        expect(exported(source, 'Comp').exports.Comp).toMatchObject({name: 'Renamed'})
        expect(exported(source, 'Fresh').exports.Fresh).toMatchObject({name: 'Renamed'})
    })

    it('makes the requested name the effective one, through a spread', () => {
        const spread = exported(`${HEAD}const meta = {name: 'Halo'}\nexport default make({...meta, props: {}, paint: shaderBody\`return vec4f(1.0);\`})`)
        expect(spread.ir.name).toBe('Renamed')
        expect((spread.exports.default as GpuShaderDefinition).name).toBe('Renamed')
        const overridden = exported(`${HEAD}const meta = {name: 'Halo'}\nexport default make({name: 'Old', ...meta, props: {}, paint: shaderBody\`return vec4f(1.0);\`})`)
        expect(overridden.ir.name).toBe('Renamed')
    })

    it('exports a default component without clashing with a local of the same name, terminated', () => {
        const clash = exported(`${HEAD}const Halo = 1\nexport default make({name: 'H', props: {k: {default: Halo}}, paint: shaderBody\`return vec4f(1.0);\`})`)
        expect((clash.exports.Halo as GpuShaderDefinition).name).toBe('Renamed')
        expect(clash.exports.default).toBe(clash.exports.Halo)
        const sameLine = exported(`${HEAD}export default make(${BODY}); const spare = 1`)
        expect(sameLine.exports.default).toBe(sameLine.exports.Halo)
        expect(() => componentSourceForExport(`${HEAD}export default make(${BODY})`, ts, {identifier: 'class', name: 'X'})).toThrow(/not a valid binding name/)
    })

    it('exports a parenthesized aliased call', () => {
        const wrapped = exported(`${HEAD}export default (make)(${BODY})`)
        expect((wrapped.exports.Halo as GpuShaderDefinition).name).toBe('Renamed')
        expect(wrapped.exports.default).toBe(wrapped.exports.Halo)
    })

    it('never shadows a global the file reads', () => {
        const global = exported(`${HEAD}const tau = 2 * Math.PI\nexport default make({name: 'H', props: {k: {default: tau}}, paint: shaderBody\`return vec4f(1.0);\`})`, 'Math')
        expect(global.out).not.toMatch(/const Math\b/)
        expect((global.exports.Math as GpuShaderDefinition).name).toBe('Renamed')
    })
})

describe('stored components and envelopes', () => {
    const source = `import {defineShader, wgsl} from 'shaders/std'\nexport default defineShader({name: 'Halo', props: {}, paint: wgsl\`return vec4f(1.0);\`})`
    const parsed = parseComponentSource(source, ts)
    if (!parsed.ok) throw new Error('parse failed')
    const stored: StoredComponent = {kind: 'source', source, ir: parsed.ir, irVersion: parsed.ir.v, parserVersion: parsed.ir.parser, hash: sourceHash(source)}

    it('refuses a record without an IR, or one whose IR no longer matches its source', () => {
        expect(isStoredComponent({...stored, ir: null})).toBe(false)
        expect(() => defineStoredComponent({...stored, ir: null} as never)).toThrow(ComponentIRError)
        expect(() => defineStoredComponent({...stored, source: `${source}\n`})).toThrow(/does not match its source/)
        expect(defineStoredComponent(stored).name).toBe('Halo')
    })

    it('refuses an inherited name as a value', () => {
        expect(() => evaluateComponentIR({...parsed.ir, definition: {...parsed.ir.definition, extra: {$value: 'toString'}}})).toThrow(/not a value a component may use/)
    })

    it('validates without throwing, even when reading kind throws', () => {
        const hostile = new Proxy({}, {get: () => { throw new Error('nope') }})
        expect(validateShaderEnvelope(hostile)).toMatchObject({ok: false})
    })

    it('checks a wgsl envelope\'s return, props, ranges, list limits and shape names', () => {
        const ok = {kind: 'wgsl', name: 'X', body: 'return vec4f(1.0);'}
        expect(validateWgslEnvelope({...ok, body: 'let a = 1.0; // return the colour'}).error).toMatch(/return/)
        expect(validateWgslEnvelope({...ok, props: 42}).error).toMatch(/props must be an object/)
        expect(validateWgslEnvelope({...ok, props: {r: {kind: 'range', default: 0, min: NaN, max: 1}}}).error).toMatch(/finite/)
        const list = {kind: 'list', item: {at: {kind: 'position', default: {x: 0.5, y: 0.5}}}, maxItems: 2, default: []}
        expect(validateWgslEnvelope({...ok, props: {pts: {...list, minItems: 3}}}).error).toMatch(/minItems/)
        expect(validateWgslEnvelope({...ok, props: {pts: {...list, minItems: 1}}}).error).toMatch(/1 to 2 items/)
        expect(validateWgslEnvelope({...ok, props: {pts: {...list, minItems: 1, default: [{at: {x: 0, y: 0}}]}}}).ok).toBe(true)
        expect(validateWgslEnvelope({...ok, body: 'return vec4f(shapeDistance);'}).error).toMatch(/no shape/)
        expect(validateWgslEnvelope({...ok, body: 'let shapeDistance = 0.5; return vec4f(shapeDistance);'}).ok).toBe(true)
        expect(validateWgslEnvelope({...ok, body: 'let time = 0.5; return vec4f(time);'}).usesTime).toBe(false)
        expect(validateWgslEnvelope({...ok, body: 'return child * 0.5;'}).role).toBe('filter')
        expect(validateWgslEnvelope({...ok, body: 'let child = vec4f(1.0); return child;'}).role).toBe('generator')
    })

    it('writes a source file that survives CRLF and refuses an identifier the file imports', () => {
        const envelope = {kind: 'wgsl' as const, name: 'X', description: 'one\r\ntwo', body: 'return vec4f(1.0);'}
        const out = wgslComponentSource(envelope, {identifier: 'Halo'})
        expect((runModule(out).Halo as GpuShaderDefinition).description).toBe('one\r\ntwo')
        expect(() => wgslComponentSource(envelope, {identifier: 'wgsl'})).toThrow(/imported by the file/)
        expect(() => wgslComponentSource(envelope, {identifier: 'class'})).toThrow(/not a valid binding name/)
    })
})

describe('helpers in a fragment slot', () => {
    const compose = (def: GpuShaderDefinition) => {
        const {registry} = buildRegistry([
            {id: 'root', def: RootContainer, parentId: null},
            {id: 'c', def, parentId: 'root', metadata: {renderOrder: 0}},
        ])
        return tgpu.resolve([composeNodeTree(registry).finalPass.entry], {names: 'strict'})
    }

    it('inlines a const used only inside a helper, including consts built from consts', () => {
        const def = std.defineShader({
            name: 'ConstHelper',
            props: {},
            helpers: std.wgsl(`
                const BASE = 0.25;
                const GAIN = BASE * 3.0;
                const K: f32 = 2;
                fn shade(t: f32) -> f32 { return t * GAIN + K * 0.0; }
            `),
            paint: std.wgsl('return vec4f(vec3f(shade(uv.x)), 1.0);'),
        } as never)
        const text = compose(def)
        expect(text).not.toMatch(/\bGAIN\b|\bBASE\b/)
        expect(text).toContain('0.25')
    })

    it('lets a helper local shadow a built-in name', () => {
        const def = std.defineShader({
            name: 'LocalUv',
            props: {},
            helpers: std.wgsl(`
                fn wobble(p: vec2f) -> vec2f {
                    var uv = p;
                    uv.x += 0.1;
                    return uv;
                }
            `),
            paint: std.wgsl('return vec4f(wobble(uv), 0.0, 1.0);'),
        } as never)
        const text = compose(def)
        expect(text).toMatch(/fn wobble\(p: vec2f\)/)
    })

    it('lets a body own a built-in name it declares, nested or at the top (old envelopes wrote `let dt`)', () => {
        const nested = compose(std.defineShader({
            name: 'NestedDt',
            props: {},
            paint: std.wgsl('var acc = 0.0;\nfor (var s = 0; s < 4; s++) { let dt = 0.1 * f32(s); acc += dt; }\nreturn vec4f(vec3f(acc), 1.0);'),
        } as never))
        expect(nested.length).toBeGreaterThan(100)
        const top = compose(std.defineShader({
            name: 'TopDt',
            props: {},
            paint: std.wgsl('let dt = 0.5;\nlet frame = 2.0;\nreturn vec4f(vec3f(dt * frame), 1.0);'),
        } as never))
        expect(top).not.toMatch(/_b_dt|_b_frame/)
    })
})

describe('built-ins read inside input code', () => {
    it('sees pointer use after a // comment in a simulation step', () => {
        const make = (body: string) => std.defineShader({
            name: 'PointerAfterComment',
            props: {},
            inputs: {g: std.simulate.grid({resolution: 32, step: [std.op.kernel(std.wgsl(body))]})},
            paint: std.wgsl('return g(uv);'),
        } as never) as GpuShaderDefinition
        const commented = make("// the hand's push\nlet c = read(cell);\nreturn c + vec4f(pointer * dt, 0.0, 0.0);")
        expect(commented.usesPointer).toBe(true)
        expect(Object.keys(commented.extraFields ?? {})).toContain('_b_dt')
    })
})

describe('child in a filter that samples childTexture', () => {
    it('keeps child (the pixel beneath) available alongside childTexture', () => {
        const def = std.defineShader({
            name: 'ChildAndTexture',
            props: {},
            effect: std.wgsl('let n = textureSample(childTexture, childSampler, uv + vec2f(0.01, 0.0)); return mix(child, n, 0.5);'),
        } as never) as GpuShaderDefinition
        const {registry} = buildRegistry([
            {id: 'root', def: RootContainer, parentId: null},
            {id: 'c', def, parentId: 'root', metadata: {renderOrder: 0}},
            {id: 'gen', def: Generator, parentId: 'c', metadata: {renderOrder: 0}},
        ])
        const text = tgpu.resolve([composeNodeTree(registry).finalPass.entry], {names: 'strict'})
        expect(text.length).toBeGreaterThan(100)
    })
})

describe('alpha on an effect that samples childTexture', () => {
    const composeFile = (alphaLine: string) => {
        const r = parseComponentSource(`import {defineShader, wgsl} from 'shaders/std'
export default defineShader({name: 'AlphaMode', props: {}, ${alphaLine} effect: wgsl\`return textureSample(childTexture, childSampler, uv);\`})`, ts)
        if (!r.ok) throw new Error(JSON.stringify(r.errors))
        const def = evaluateComponentIR(r.ir)
        const {registry} = buildRegistry([
            {id: 'root', def: RootContainer, parentId: null},
            {id: 'c', def, parentId: 'root', metadata: {renderOrder: 0}},
            {id: 'gen', def: Generator, parentId: 'c', metadata: {renderOrder: 0}},
        ])
        return tgpu.resolve([composeNodeTree(registry).finalPass.entry], {names: 'strict'})
    }

    it("a top-level alpha: 'straight' changes how the result is treated", () => {
        expect(composeFile("alpha: 'straight',")).not.toEqual(composeFile(''))
    })
})

describe('a layer that fails to build', () => {
    it('is named in a LayerBuildError, so the author learns which layer and why', async () => {
        const {LayerBuildError} = await import('@coreroot/gpu/composer')
        const Broken: GpuShaderDefinition = {
            name: 'BrokenCustom',
            revision: 'abc123',
            props: {} as never,
            fragment: () => {
                throw new Error('wgsl: something the author wrote')
            },
        }
        const {registry} = buildRegistry([
            {id: 'root', def: RootContainer, parentId: null},
            {id: 'b', def: Broken, parentId: 'root', metadata: {renderOrder: 0}},
        ])
        let caught: unknown
        try {
            composeNodeTree(registry)
        } catch (e) {
            caught = e
        }
        expect(caught).toBeInstanceOf(LayerBuildError)
        expect((caught as {nodeId: string}).nodeId).toBe('b')
        expect((caught as Error).message).toBe('BrokenCustom could not be built: wgsl: something the author wrote')
    })
})

describe('inputs that read the pointer through data', () => {
    // The renderer attaches mouse listeners only for definitions that declare usesPointer; a
    // cursor force, a fluid's stir or a splat step read the pointer without naming it in code.
    const def = (inputs: Record<string, unknown>) => std.defineShader({name: 'P', props: {}, inputs, paint: std.wgsl('return vec4f(0.0);')} as never) as GpuShaderDefinition
    it('declare usesPointer', () => {
        expect(def({s: std.simulate.particles({count: 10, forces: [{cursor: 1}]})}).usesPointer).toBe(true)
        expect(def({f: std.simulate.fluid({})}).usesPointer).toBe(true)
        expect(def({g: std.simulate.grid({resolution: 16, step: [std.op.splat({at: std.pointer(), amount: std.pointerSpeed({max: 1}), radius: 0.3})]})}).usesPointer).toBe(true)
        expect(def({s: std.simulate.particles({count: 10, forces: [{drag: 1}]})}).usesPointer).toBeFalsy()
    })
})

describe('text with typography', () => {
    const make = (opts: Record<string, unknown> = {}) => std.defineShader({
        name: 'Typo',
        props: {label: {default: 'HELLO', ui: {type: 'text', label: 'Text'}}},
        inputs: {word: std.text(std.p('label'), {font: '800 Inter', size: 0.28, ...opts})},
        paint: std.wgsl('return word(uv);'),
    } as never) as GpuShaderDefinition & {inlineText?: string}

    it('gives the component the Text controls, the ink-hugging box and inline editing', () => {
        const def = make()
        const props = def.props as Record<string, {default: unknown; ui?: {type?: unknown}}>
        for (const f of ['fontFamily', 'fontWeight', 'italic', 'textTransform', 'fontSize', 'letterSpacing', 'lineHeight', 'textAlign', 'width', 'origin', 'center', 'rotation']) expect(props).toHaveProperty(f)
        expect(props.origin.default).toBe('center')
        expect(props.fontFamily.ui?.type).toBe('font-family')
        expect(props.fontFamily.default).toBe('Inter')
        expect(props.fontWeight.default).toBe(800)
        expect(props.fontSize.default).toBe(0.28)
        expect(typeof def.boundingBoxDeclaration?.computeBounds).toBe('function')
        expect(def.inlineText).toBe('label')
        // Edited on the canvas, so hidden from the panel like Text's own field.
        expect((props.label.ui as {hidden?: boolean}).hidden).toBe(true)
    })

    it('leaves the text field in the panel when the author asks for it, or when it is not inline-edited', () => {
        const shown = std.defineShader({
            name: 'Typo',
            props: {label: {default: 'HELLO', ui: {type: 'text', label: 'Text', hidden: false}}},
            inputs: {word: std.text(std.p('label'))},
            paint: std.wgsl('return word(uv);'),
        } as never) as GpuShaderDefinition
        expect(((shown.props as Record<string, {ui?: {hidden?: boolean}}>).label.ui)?.hidden).toBe(false)
        const partial = make({typography: ['fontFamily']})
        expect(((partial.props as Record<string, {ui?: {hidden?: boolean}}>).label.ui)?.hidden).toBeUndefined()
    })

    it('keeps only the chosen controls, and none with typography: false', () => {
        const some = make({typography: ['fontFamily', 'fontWeight']})
        expect(Object.keys(some.props).sort()).toEqual(['fontFamily', 'fontWeight', 'label'])
        expect(some.boundingBoxDeclaration?.computeBounds).toBeUndefined()
        expect(some.inlineText).toBeUndefined()
        expect(Object.keys(make({typography: false}).props)).toEqual(['label'])
    })
})
