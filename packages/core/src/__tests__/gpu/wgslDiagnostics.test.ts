import {describe, it, expect, vi} from 'vitest'
import ts from 'typescript'
import {tgpu, d} from '@coreroot/gpu/kit'
import {composeNodeTree, call} from '@coreroot/gpu/composer'
import type {CustomWgslSource, GpuShaderDefinition, GpuFragmentParams, Expr} from '@coreroot/gpu/contract'
import {defineShader, wgsl} from '@coreroot/std'
import {parseComponentSource, evaluateComponentIR} from '@coreroot/std/document/index'
import {describeCompileErrors, explainCustomWgslErrors, probeCode} from '@coreroot/gpu/wgslDiagnostics'
import {buildRegistry, RootContainer} from './_patternHarness'

/**
 * A custom component whose WGSL fails to compile must tell its author where: each user-written
 * function a composition lowers is recorded with the regions of the author's code in it, compiled
 * on its own as a probe, and the compiler's errors are mapped back to the slot body, the helper and,
 * for a component file, the file's line. No GPU here: the compiler is faked, flagging the line
 * that holds a marker, which is what a real compiler's `lineNum` points at.
 */

const genBody = tgpu.fn([d.vec2f], d.vec4f)((uv) => {
    'use gpu'
    return d.vec4f(uv.x, uv.y, 0.5, 1.0)
})
const Generator: GpuShaderDefinition = {
    name: 'Generator',
    props: {} as never,
    fragment: ({ctx}: GpuFragmentParams): Expr => call(genBody, 'genBody', [ctx.uv]),
}

function sourcesOf(def: GpuShaderDefinition): CustomWgslSource[] {
    const {registry} = buildRegistry([
        {id: 'root', def: RootContainer, parentId: null},
        {id: 'x', def, parentId: 'root', metadata: {renderOrder: 0}},
        {id: 'gen', def: Generator, parentId: 'x', metadata: {renderOrder: 0}},
    ])
    return composeNodeTree(registry).customWgslSources
}

/** What a compiler reports for a module whose line holding `marker` doesn't compile. */
function errorAt(code: string, marker: string, message = 'unresolved value') {
    const lineNum = code.split('\n').findIndex((l) => l.includes(marker)) + 1
    expect(lineNum).toBeGreaterThan(0)
    return [{type: 'error', lineNum, message}]
}

const FILE = `import {defineShader, wgsl} from 'shaders/std'

export default defineShader({
  name: 'Ripple',
  props: {amount: {default: 0.5}},
  helpers: wgsl\`
    fn wobble(q: vec2f) -> vec2f {
      let w = sin(q * 40.0) * amount;
      return q + w * 0.01 * BAD_HELPER;
    }\`,
  effect: wgsl\`
    let q = wobble(uv);
    let d = BAD_BODY;
    return textureSample(childTexture, childSampler, q) * d;
  \`,
})
`

describe('compile errors name the author\'s line', () => {
    it('a composition records each lowered wgsl function with its regions', () => {
        const Tint = defineShader({
            name: 'Tint',
            props: {},
            helpers: wgsl`fn shade(c: vec4f) -> vec4f { return c * 0.5; }`,
            effect: wgsl`return shade(child);`,
        })
        const [source] = sourcesOf(Tint)
        expect(source.component).toBe('Tint')
        expect(source.regions.map((r) => r.label)).toEqual(['effect', 'fn shade'])
        const code = probeCode(source)!
        expect(code).toMatch(/fn shade\(c: vec4f\) -> vec4f/)
        expect(code).toMatch(/return shade\(child\);/)
    })

    it('maps a body error and a helper error to the block lines when there is no file', () => {
        const Broken = defineShader({
            name: 'Broken',
            props: {},
            helpers: wgsl`
                fn first() -> f32 { return 1.0; }
                fn second(q: vec2f) -> f32 {
                    return q.x + MISSING_IN_HELPER;
                }`,
            effect: wgsl`
                let a = second(uv);
                return child * MISSING_IN_BODY;`,
        })
        const [source] = sourcesOf(Broken)
        const code = probeCode(source)!
        const body = describeCompileErrors(source, code, errorAt(code, 'MISSING_IN_BODY'))!
        expect(body).toContain('[shaders] Broken: the WGSL failed to compile:')
        // Line 1 of the body is the empty line after the opening backtick.
        expect(body).toContain('effect, line 3: unresolved value')
        expect(body).toContain('return child * MISSING_IN_BODY;')
        const helper = describeCompileErrors(source, code, errorAt(code, 'MISSING_IN_HELPER'))!
        expect(helper).toContain('helpers, line 4 (fn second): unresolved value')
    })

    it('maps errors in a component file to the file\'s lines', () => {
        const parsed = parseComponentSource(FILE, ts, 'ripple.ts')
        if (!parsed.ok) throw new Error(JSON.stringify(parsed.errors))
        const Ripple = evaluateComponentIR(parsed.ir) as GpuShaderDefinition
        const [source] = sourcesOf(Ripple)
        const code = probeCode(source)!
        const fileLine = (marker: string) => FILE.split('\n').findIndex((l) => l.includes(marker)) + 1
        expect(describeCompileErrors(source, code, errorAt(code, 'BAD_BODY'))).toContain(`line ${fileLine('BAD_BODY')} (effect): unresolved value`)
        // The helper reads the prop `amount`, so the lowering threads it in: the lines stay put.
        expect(describeCompileErrors(source, code, errorAt(code, 'BAD_HELPER'))).toContain(`line ${fileLine('BAD_HELPER')} (fn wobble): unresolved value`)
    })

    it('a helper prelude the lowering inserts does not shift the lines after it', () => {
        const Shadow = defineShader({
            name: 'Shadow',
            props: {gain: {default: 0.8}},
            helpers: wgsl`
                fn mixed() -> f32 {
                    let base = gain;
                    { let gain = 0.2; return base + gain; }
                    return OOPS;
                }`,
            paint: wgsl`return vec4f(mixed());`,
        })
        const [source] = sourcesOf(Shadow)
        const code = probeCode(source)!
        expect(code).toMatch(/let gain = _hp_gain;/)
        expect(describeCompileErrors(source, code, errorAt(code, 'OOPS'))).toContain('helpers, line 5 (fn mixed)')
    })

    it('a brace in a helper comment does not end the helper early', () => {
        const Commented = defineShader({
            name: 'Commented',
            props: {},
            helpers: wgsl`
                fn tap() -> f32 {
                    // }
                    return BAD_AFTER_COMMENT;
                }`,
            effect: wgsl`return child * tap();`,
        })
        const [source] = sourcesOf(Commented)
        const code = probeCode(source)!
        expect(describeCompileErrors(source, code, errorAt(code, 'BAD_AFTER_COMMENT'))).toContain('(fn tap): unresolved value')
    })

    it('a helper named like another with a suffix (tap_1) does not take its place', () => {
        const Suffixed = defineShader({
            name: 'Suffixed',
            props: {},
            helpers: wgsl`
                fn tap_1() -> f32 { return 1.0; }
                fn tap() -> f32 {
                    return tap_1() + BAD_IN_TAP;
                }`,
            effect: wgsl`return child * tap();`,
        })
        const [source] = sourcesOf(Suffixed)
        const code = probeCode(source)!
        expect(code.indexOf('fn tap_1(')).toBeLessThan(code.indexOf('fn tap('))
        expect(describeCompileErrors(source, code, errorAt(code, 'BAD_IN_TAP'))).toContain('(fn tap): unresolved value')
    })

    it('generated-code errors do not push the author\'s error past the limit', () => {
        const Late = defineShader({
            name: 'Late',
            props: {},
            effect: wgsl`return child * LATE_BAD;`,
        })
        const [source] = sourcesOf(Late)
        const code = probeCode(source)!
        const generated = Array.from({length: 5}, () => ({type: 'error', lineNum: 0, message: 'generated'}))
        const report = describeCompileErrors(source, code, [...generated, ...errorAt(code, 'LATE_BAD')])!
        expect(report).toContain('effect, line 1: unresolved value')
        expect(report).toContain('(2 more)')
    })

    it('no compiler errors means nothing to explain (the renderer keeps its own message)', () => {
        const Fine = defineShader({name: 'Fine', props: {}, effect: wgsl`return child;`})
        const [source] = sourcesOf(Fine)
        expect(describeCompileErrors(source, probeCode(source)!, [{type: 'warning', lineNum: 1, message: 'unused'}])).toBeNull()
        // An error only outside the author's code says nothing about it either.
        expect(describeCompileErrors(source, probeCode(source)!, [{type: 'error', lineNum: 999, message: 'elsewhere'}])).toBeNull()
    })

    it('asks the device to compile each function on its own, inside an error scope', async () => {
        const Broken = defineShader({name: 'Probe', props: {}, effect: wgsl`return child * NOPE;`})
        const sources = sourcesOf(Broken)
        const scopes: string[] = []
        const device = {
            pushErrorScope: vi.fn((f: string) => scopes.push(f)),
            popErrorScope: vi.fn(async () => {
                scopes.pop()
                return null
            }),
            createShaderModule: vi.fn(({code}: {code: string}) => ({
                getCompilationInfo: async () => ({messages: errorAt(code, 'NOPE', "unresolved value 'NOPE'")}),
            })),
        }
        const report = await explainCustomWgslErrors(device as unknown as GPUDevice, sources)
        expect(device.createShaderModule).toHaveBeenCalledTimes(1)
        expect(scopes).toEqual([])
        expect(report).toContain("effect, line 1: unresolved value 'NOPE'")
    })

    it('gives up quietly when the compiler does not answer in time', async () => {
        const sources = sourcesOf(defineShader({name: 'Slow', props: {}, effect: wgsl`return child;`}))
        const device = {
            pushErrorScope: () => undefined,
            popErrorScope: async () => null,
            createShaderModule: () => ({getCompilationInfo: () => new Promise(() => undefined)}),
        }
        expect(await explainCustomWgslErrors(device as unknown as GPUDevice, sources, 10)).toBeNull()
    })
})
