import {describe, it, expect} from 'vitest'
import {tgpu} from '@coreroot/gpu/kit'
import {composeNodeTree} from '@coreroot/gpu/composer'
import {defineShader, wgsl, p, simulate} from '@coreroot/std'
import {child, blur, bloom, previousFrame, pass, downsample, directionalBlur, text} from '@coreroot/std/inputs'
import {buildOrder, inputsCompute, planInputs} from '@coreroot/std/inputs/graph'
import {buffer, events, kernel, struct} from '@coreroot/std/inputs'
import {rasterize} from '@coreroot/std/inputs/rasterize'
import {collectAuthorWarnings} from '@coreroot/std/authorWarnings'
import {canvasTextureSize, floatLiteral} from '@coreroot/std/inputs/common'
import {structDecls, type BufferHandle} from '@coreroot/std/inputs/compute'
import {helperReach, rewriteForModule, unboundPropsOf, type ModuleTextureRead} from '@coreroot/std/inputs/module'
import {colorStopsTransform, listPropTransform} from '@coreroot/std'
import {withBuilder, type InputTexture} from '@coreroot/std/inputs/types'
import {libFn} from '@coreroot/std/wgslLibrary'
import {transformColor} from '@coreroot/utilities/transformations'
import {buildRegistry, RootContainer} from './_patternHarness'
import {tgpu as kitTgpu, d} from '@coreroot/gpu/kit'
import {call} from '@coreroot/gpu/composer'
import type {GpuShaderDefinition, GpuFragmentParams, Expr} from '@coreroot/gpu/contract'

const genBody = kitTgpu.fn([d.vec2f], d.vec4f)((uv) => {
    'use gpu'
    return d.vec4f(uv.x, uv.y, 0.5, 1.0)
})
const Generator: GpuShaderDefinition = {
    name: 'Generator',
    props: {} as never,
    fragment: ({ctx}: GpuFragmentParams): Expr => call(genBody, 'genBody', [ctx.uv]),
}

/**
 * Inputs, library functions, helpers and frame built-ins in the agent format: the GPU-free half.
 * Compositions resolve to WGSL here; the compute work itself needs a device and is not run.
 */

function resolveTree(specs: Parameters<typeof buildRegistry>[0]) {
    const {registry} = buildRegistry(specs)
    const ir = composeNodeTree(registry)
    const wgslText = tgpu.resolve([ir.finalPass.entry], {names: 'strict'})
    return {ir, wgsl: wgslText}
}

const wobble = libFn({
    name: 'wobble',
    family: 'test',
    signature: 'wobble(p: vec2f) -> f32',
    doc: 'A test wave.',
    code: 'fn wobble(p: vec2f) -> f32 { return sin(p.x * 10.0) * 0.5 + 0.5; }',
})

describe('helpers, library functions and built-ins', () => {
    const Rings = defineShader({
        name: 'Rings',
        props: {
            tint: {default: '#ff8800', transform: transformColor},
            bands: {default: 6},
        },
        inputs: {wobble},
        helpers: wgsl`
            struct Band { value: f32, edge: f32 }
            fn band(d: f32) -> Band {
                let v = fract(d * bands + wobble(vec2f(d, time)));
                return Band(v, smoothstep(0.45, 0.5, v));
            }
            fn shade(d: f32) -> vec3f { return tint.rgb * band(d).edge; }
        `,
        paint: wgsl`
            let d = length(uv - 0.5) + dt * 0.0;
            let b = band(d);
            return vec4f(shade(d) * b.value, 1.0);
        `,
    })

    it('threads props, built-ins and library functions through helpers as parameters', () => {
        const {wgsl: out} = resolveTree([
            {id: 'root', def: RootContainer, parentId: null},
            {id: 'r', def: Rings, parentId: 'root', metadata: {renderOrder: 0}},
        ])
        // `band` reads bands + time + wobble; `shade` reads tint and calls band, so it inherits its needs.
        expect(out).toMatch(/fn band\(d: f32, bands: f32, time: f32\) -> Band/)
        expect(out).toMatch(/fn shade\(d: f32, bands: f32, time: f32, tint: vec4f\) -> vec3f/)
        expect(out).toMatch(/fn wobble\(p: vec2f\) -> f32/)
        expect(out).toMatch(/struct Band/)
        // `dt` reads its per-frame field.
        expect(out).toMatch(/_b_dt/)
    })

    it('declares the frame field a built-in reads', () => {
        expect(Rings.extraFields).toHaveProperty('_b_dt')
    })

    it('refuses a non-input in inputs', () => {
        expect(() => defineShader({
            name: 'Bad',
            props: {},
            inputs: {nope: 4 as never},
            paint: wgsl`return vec4f(1.0);`,
        })).toThrow(/'nope' must be input words/)
    })
})

describe('inputs in a body', () => {
    const Dreamy = defineShader({
        name: 'Dreamy',
        props: {softness: {default: 20}, glow: {default: 0.5}},
        inputs: {
            soft: blur(child, {radius: p('softness')}),
            halo: bloom(child, {threshold: 0.7}),
        },
        effect: wgsl`
            let band = smoothstep(0.2, 0.6, abs(uv.y - 0.5));
            return mix(child, soft(uv), band) + halo(uv) * glow;
        `,
    })

    it('reads each input through a sampler call, and asks for the child', () => {
        expect(Dreamy.requiresChild).toBe(true)
        expect(Dreamy.compute).toBeTypeOf('function')
        const {wgsl: out} = resolveTree([
            {id: 'root', def: RootContainer, parentId: null},
            {id: 'd', def: Dreamy, parentId: 'root', metadata: {renderOrder: 0}},
            {id: 'gen', def: Generator, parentId: 'd', metadata: {renderOrder: 0}},
        ])
        expect(out).toMatch(/_inRead_soft\(_inTex_soft, _inSamp, uv\)/)
        expect(out).toMatch(/_inRead_\w+\(_inTex_halo, _inSamp, uv\)/)
        expect(out).toMatch(/textureSampleLevel/)
    })

    it('reads `child` back from the texture its inputs read, so the layers inside run once', () => {
        const {ir, wgsl: out} = resolveTree([
            {id: 'root', def: RootContainer, parentId: null},
            {id: 'd', def: Dreamy, parentId: 'root', metadata: {renderOrder: 0}},
            {id: 'gen', def: Generator, parentId: 'd', metadata: {renderOrder: 0}},
        ])
        // One texture of the layer inside (the inputs bind it once a device composes them).
        expect(ir.rttPasses.length).toBe(1)
        expect(tgpu.resolve([ir.rttPasses[0].fragment.entry], {names: 'strict'})).toMatch(/genBody/)
        expect(out).not.toMatch(/genBody/)
    })

    it('mixes a faded effect over the layers beneath from that same texture', () => {
        const {ir, wgsl: out} = resolveTree([
            {id: 'root', def: RootContainer, parentId: null},
            {id: 'gen', def: Generator, parentId: 'root', metadata: {renderOrder: 0}},
            {id: 'd', def: Dreamy, parentId: 'root', metadata: {renderOrder: 1, opacity: 0.5}},
        ])
        expect(ir.rttPasses.length).toBe(1)
        expect(out).not.toMatch(/genBody/)
    })

    it('plans nested and named inputs deps-first', () => {
        const small = downsample(child, {scale: 0.25})
        const plan = planInputs({
            streak: directionalBlur(small, {angle: 30, length: 40}),
            clouds: pass(wgsl`return streak(uv) * 0.5;`, {scale: 0.5}),
        })
        expect(plan.inputs.map((i) => i.name)).toEqual(['_in0', 'streak', 'clouds'])
        expect(plan.reads.map((r) => r.call)).toEqual(['streak', 'clouds'])
        expect(plan.readsChild).toBe(true)
    })

    it('renders a body with a history to a texture and samples it', () => {
        const Trail = defineShader({
            name: 'Trail',
            props: {fade: {default: 0.95}},
            inputs: {last: previousFrame()},
            paint: wgsl`
                let ink = 1.0 - smoothstep(0.0, 0.03, distance(uv, pointer));
                return max(last(uv) * fade, vec4f(ink));
            `,
        })
        expect(Trail.usesPointer).toBe(true)
        const {ir} = resolveTree([
            {id: 'root', def: RootContainer, parentId: null},
            {id: 't', def: Trail, parentId: 'root', metadata: {renderOrder: 0}},
        ])
        // The body is its own render pass now (the history copy reads it next frame).
        expect(ir.rttPasses.length).toBeGreaterThanOrEqual(1)
    })

    it('stores inputs as plain data (the builder is not serialised)', () => {
        const node = blur(child, {radius: p('softness')})
        expect(JSON.parse(JSON.stringify(node))).toEqual({kind: 'blur', source: {kind: 'child'}, radius: {kind: 'prop', name: 'softness'}})
    })
})

describe('text shape outputs (distance, nearest, letters)', () => {
    it('plans each output with its own read kind', () => {
        const word = text(p('label'), {distance: true, letters: 12})
        expect(word.outputNames).toEqual(['distance', 'nearest', 'letters'])
        const plan = planInputs({word})
        const by = Object.fromEntries(plan.reads.map((r) => [r.call, [r.by, !!r.unfilterable]]))
        expect(by).toEqual({
            word: ['uv', false],
            'word.distance': ['uv', true],
            'word.nearest': ['texel', true],
            'word.letters': ['index', true],
        })
    })

    it('leaves a plain text input with only its coverage', () => {
        const word = text('HELLO')
        expect(word.outputNames).toBeUndefined()
        expect(planInputs({word}).reads.map((r) => r.call)).toEqual(['word'])
    })

    it('resolves a body reading the field smoothly, exactly and by letter', () => {
        const word = text(p('label'), {distance: true, letters: true})
        const Halo = defineShader({
            name: 'Halo',
            props: {label: {default: 'HI', ui: {type: 'text', label: 'Text'}}},
            inputs: {word},
            paint: wgsl`
                let f = word.distance(uv);
                let n = word.nearest(uv);
                let box = word.letters(i32(n.w));
                return vec4f(vec3f(exp(-max(f.x, 0.0) / 40.0)) * step(0.0, box.z), 1.0);
            `,
        })
        const {wgsl: out} = resolveTree([
            {id: 'root', def: RootContainer, parentId: null},
            {id: 'h', def: Halo, parentId: 'root', metadata: {renderOrder: 0}},
        ])
        // distance: four exact texels blended; nearest: the one texel under p; letters: slot i.
        expect(out).toMatch(/textureLoad\(t, clamp\(vec2i\(floor\(p \* vec2f\(size\)\)\)/)
        expect(out).toMatch(/let q = p \* vec2f\(size\) - 0\.5/)
        expect(out).toMatch(/clamp\(i, 0, i32\(textureDimensions\(tex\)\.x\) - 1\)/)
    })

    it('keeps the options as plain data', () => {
        const node = JSON.parse(JSON.stringify(text('A', {distance: true, letters: 300})))
        expect(node.distance).toBe(true)
        expect(node.letters).toBe(256)
    })
})

describe('input kit edge cases', () => {
    const tex = (format: GPUTextureFormat = 'rgba16float'): InputTexture => ({current: () => null, premultiplied: false, format, size: () => ({width: 1, height: 1})})

    it('reads only WGSL fields for names, never option strings (splat: \'soft\' is not an input read)', () => {
        const motes = simulate.particles({count: 10, spawn: 'ring'})
        // The particles' default `splat: 'soft'` once looked like a read of `soft`: a false loop.
        const plan = planInputs({motes, soft: blur(motes, {radius: 4})})
        expect(plan.inputs.map((i) => i.name)).toEqual(['motes', 'soft'])
        // Code still orders by name: a step that reads `glow` builds after it.
        const ordered = planInputs({
            dust: simulate.particles({count: 10, step: wgsl`p.vel += glow(p.pos).xy * dt; return p;`}),
            glow: pass(wgsl`return vec4f(uv, 0.0, 1.0);`),
        })
        expect(ordered.inputs.map((i) => i.name)).toEqual(['glow', 'dust'])
        // A kernel's `over` names its buffer: the buffer is built first.
        const stars = buffer(struct('Star', {pos: 'vec2f'}), 8)
        const move = kernel(wgsl`let i = index;`, {over: 'stars'})
        expect(planInputs({move, stars}).inputs.map((i) => i.name)).toEqual(['stars', 'move'])
    })

    it('reads a late texture live: a swap or in-place resize is seen without rebinding, at its real size', () => {
        let seen: InputTexture | null = null
        const probe = withBuilder({kind: 'probe'}, (ctx) => {
            seen = ctx.source(child)
            return {outputs: {}, steps: () => []}
        })
        const hook = inputsCompute(planInputs({probe}), {name: 'Probe', props: {}, animated: false, helpers: null})
        const params = {
            gpu: {root: {}, device: {}},
            dimensions: {width: 800, height: 600},
            childNode: {},
            convertToTexture: () => ({key: 'rtt_child'}),
            registerMediaTexture: () => ({key: 'media_0'}),
            onBeforeRender: () => {},
            onCleanup: () => {},
            onResize: () => {},
            getCpuValue: () => undefined,
        } as unknown as GpuFragmentParams
        const node = hook(params)!
        const a = {label: 'a'}
        const b = {label: 'b'}
        // A RenderTexture: its own width/height, never the compose-time canvas size.
        const rt: {texture: unknown; width: number; height: number} = {texture: a, width: 400, height: 300}
        node.bindInputs!(() => rt as never)
        const input = seen as InputTexture | null
        expect(input!.current()).toBe(a)
        expect(input!.size()).toEqual({width: 400, height: 300})
        rt.texture = b
        rt.width = 1024
        rt.height = 512
        expect(input!.current()).toBe(b)
        expect(input!.size()).toEqual({width: 1024, height: 512})
        // A media resource: the size is the TypeGPU texture's props.size.
        node.bindInputs!(() => ({texture: {props: {size: [64, 32]}}}))
        expect(input!.size()).toEqual({width: 64, height: 32})
    })

    it('never gives a nested input the name of a listed one', () => {
        const plan = planInputs({
            _in0: pass(wgsl`return vec4f(uv, 0.0, 1.0);`),
            streak: directionalBlur(downsample(child, {scale: 0.5}), {angle: 0, length: 10}),
        })
        const names = plan.inputs.map((i) => i.name)
        expect(new Set(names).size).toBe(names.length)
        expect(names).toContain('_in0')
    })

    it('builds an input read through a helper before the input whose code calls the helper', () => {
        const plan = planInputs({
            user: pass(wgsl`return lookup(uv);`),
            producer: pass(wgsl`return vec4f(uv, 0.0, 1.0);`),
        })
        const helpers = 'fn lookup(p: vec2f) -> vec4f { return producer(p); }'
        expect(buildOrder(plan.inputs, helpers).map((i) => i.name)).toEqual(['producer', 'user'])
        expect(buildOrder(plan.inputs, null)).toBe(plan.inputs)
    })

    it('finds input reads inside the helpers a body reaches, and only those', () => {
        const helpers = 'fn latest() -> vec4f { return clicks(0); }\nfn unused() -> vec4f { return other(0); }'
        const {ids, fns} = helperReach(helpers, 'let e = latest();')
        expect(ids.has('clicks')).toBe(true)
        expect(ids.has('other')).toBe(false)
        expect([...fns]).toEqual(['latest'])
    })

    it('reaches the types the helper structs and consts use, without their unused functions', () => {
        const helpers = 'struct Saved { value: Worley }\nconst K: f32 = scale2(1.0);\nfn unused() -> vec4f { return other(0); }'
        const {ids, fns} = helperReach(helpers, 'return vec4f(1.0);')
        expect(ids.has('Worley')).toBe(true)
        expect(ids.has('scale2')).toBe(true)
        expect(ids.has('other')).toBe(false)
        expect(fns.size).toBe(0)
    })

    it('qualifies frame fields and props without touching comments, members or longer names', () => {
        const propSlots = ['tint', 'timeScale'].map((name, offset) => ({name, offset, type: 'f32' as const, position: false}))
        const code = '/* time /* tint */ dt */ let t = time * timeScale + dt; // tint\nreturn tint + other . tint + t + timer;'
        expect(rewriteForModule(code, {propSlots}, [])).toBe(
            '/* time /* tint */ dt */ let t = _f.time * _p.timeScale + _f.dt; // tint\nreturn _p.tint + other . tint + t + timer;',
        )
    })

    it('gives reads whose names sanitize alike distinct helpers', () => {
        const reads: ModuleTextureRead[] = [{call: 'field.slope', texture: tex()}, {call: 'field_slope', texture: tex()}]
        const out = rewriteForModule('let a = field.slope(uv); let b = field_slope(uv);', {propSlots: []}, reads)
        expect(out).toContain('_read_field_slope(uv)')
        expect(out).toContain('_read_field_slope_1(uv)')
    })

    it('marks an r32float pass unfilterable and ignores child in comments', () => {
        const plan = planInputs({h: pass(wgsl`// no child needed\nreturn vec4f(1.0);`, {format: 'r32float'})})
        expect(plan.readsChild).toBe(false)
        expect(plan.reads[0].unfilterable).toBe(true)
        expect(planInputs({h: pass(wgsl`return child;`)}).readsChild).toBe(true)
    })

    it('keeps a positive maxAge below 100 ms and rejects bad numbers', () => {
        expect(events('click', {maxAge: 0.01}).maxAge).toBe(0.01)
        expect(() => events('click', {maxAge: 0})).toThrow(/maxAge/)
        expect(() => previousFrame({frames: Number.NaN})).toThrow(/frames/)
        expect(() => kernel('', {over: [0, 4]})).toThrow(/over/)
    })

    it('refuses two different structs under one name, and a buffer past the binding limit', () => {
        const handle = (name: string, type: ReturnType<typeof struct>): BufferHandle => ({name, type, buffer: () => null as never, count: () => 1})
        const a = struct('Item', {mass: 'f32'})
        expect(structDecls([handle('x', a), handle('y', struct('Item', {mass: 'f32'}))])).toContain('struct Item')
        expect(() => structDecls([handle('x', a), handle('y', struct('Item', {color: 'vec4f'}))])).toThrow(/'x' and 'y'/)
        expect(() => buffer(struct('Big', {a: 'vec4f', b: 'vec4f', c: 'vec4f'}), 1 << 22)).toThrow(/bind/)
    })

    it('caps a canvas texture evenly, by side and by area', () => {
        expect(canvasTextureSize({width: 3840, height: 2160}, {scale: 0.5, max: 1024})).toEqual({width: 1024, height: 576})
        const big = canvasTextureSize({width: 5120, height: 2880}, {maxPixels: 8_388_608})
        expect(big.width * big.height).toBeLessThanOrEqual(8_388_608)
        expect(big.width / big.height).toBeCloseTo(16 / 9, 2)
        expect(canvasTextureSize({width: 800, height: 600}, {scale: 0.5})).toEqual({width: 400, height: 300})
        // Both sides rounding up would carry the area past the cap: they round down instead.
        const edge = canvasTextureSize({width: 5793, height: 5791}, {scale: 0.5, maxPixels: 8_388_608})
        expect(edge).toEqual({width: 2896, height: 2895})
    })

    it('writes only valid WGSL float literals', () => {
        expect(floatLiteral(2, 'x')).toBe('2.0')
        expect(floatLiteral(-0.5, 'x')).toBe('(-0.5)')
        expect(floatLiteral(1e21, 'x')).toBe('1e+21')
        expect(() => floatLiteral(Infinity, 'halfLife')).toThrow(/halfLife/)
    })
})

describe('props an input body cannot read', () => {
    const props = {
        logo: {default: 'https://example.com/a.png', ui: {type: 'image-upload'}},
        palette: {default: [{color: '#ff0000', position: 0}, {color: '#0000ff', position: 1}], transform: colorStopsTransform, ui: {type: 'gradient-stops'}},
        dots: {
            default: [{at: {x: 0.3, y: 0.5}}],
            transform: listPropTransform,
            ui: {type: 'list', item: {at: {kind: 'position', default: {x: 0.5, y: 0.5}}}, maxItems: 4},
        },
        ink: {default: '#000000', transform: transformColor},
        amount: {default: 0.5},
    } as never
    const unbound = unboundPropsOf(props)
    const rewrite = (code: string) => rewriteForModule(code, {propSlots: [], unboundProps: unbound}, [])

    it('lists only the image, gradient and list props, with every name a slot body reads them by', () => {
        expect(unbound.map((u) => u.name)).toEqual(['logo', 'palette', 'dots'])
        expect(unbound[0].names).toEqual(expect.arrayContaining(['logo', 'logoTexture', 'logoSampler']))
        expect(unbound[1].names).toContain('palette')
        expect(unbound[2].names).toEqual(expect.arrayContaining(['dots_at', 'dotsCount']))
    })

    it('names the prop and where it can be read instead of an unresolved value', () => {
        expect(() => rewrite('fn _d() -> vec4f { return palette(0.5); }')).toThrow(/'palette' is a gradient prop.*number, colour, position and list props.*paint, effect or surface body/)
        expect(() => rewrite('let c = textureSampleLevel(logoTexture, logoSampler, uv, 0.0);')).toThrow(/'logoTexture' belongs to 'logo', an image prop/)
        expect(() => rewrite('let n = i32(dotsCount);')).toThrow(/a list prop/)
    })

    it('leaves names the body declares itself, comments and member accesses alone', () => {
        expect(() => rewrite('fn f(palette: vec4f) -> vec4f { return palette; }')).not.toThrow()
        expect(() => rewrite('let logo = vec4f(1.0); // palette(t) would not work here')).not.toThrow()
        expect(() => rewrite('let c = s.palette;')).not.toThrow()
        expect(() => rewrite('let c = ink * amount;')).not.toThrow()
        expect(() => rewrite('var<function> palette = vec4f(1.0); return palette;')).not.toThrow()
    })

    it('a sibling input named like a resource prop is a texture read; a bare name is still the prop', () => {
        const reads = [{call: 'logo', texture: {}}] as unknown as ModuleTextureRead[]
        const withRead = (code: string) => rewriteForModule(code, {propSlots: [], unboundProps: unbound}, reads)
        expect(() => withRead('return logo(uv);')).not.toThrow()
        expect(() => withRead('let t = logo;')).toThrow(/'logo' is an image prop/)
    })

    it('treats a helper fn of the same name as the helper, not the prop', () => {
        const own = unboundPropsOf(props, 'fn palette(t: f32) -> vec4f { return vec4f(t); }')
        expect(own.find((u) => u.name === 'palette')?.names).not.toContain('palette')
        expect(() => rewriteForModule('let c = palette(0.5);', {propSlots: [], unboundProps: own}, [])).not.toThrow()
    })
})

describe('simulate.particles limits', () => {
    const warned = (make: () => unknown) => collectAuthorWarnings(make).warnings

    it('says so when more particles are asked for than one field holds', () => {
        expect(warned(() => simulate.particles({count: 2_000_000}))[0]).toMatch(/count 2000000 .*runs 1048576/)
        expect(warned(() => simulate.particles({count: p('n'), max: 3_000_000}))[0]).toMatch(/max 3000000/)
        expect(warned(() => simulate.particles({count: 1 << 20}))).toEqual([])
    })

    it('names an option it does not have', () => {
        expect(warned(() => simulate.particles({count: 10, sizes: 3} as never))[0]).toMatch(/unknown option 'sizes'/)
        expect(warned(() => rasterize({kind: 'x'} as never, {samples: 8 as never}))[0]).toMatch(/samples is 1 or 4/)
    })
})
