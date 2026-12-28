import {afterEach, beforeAll, describe, expect, it, vi} from 'vitest'
import {tgpu} from '@coreroot/gpu/kit'
import {composeNodeTree, type ComposeOptions} from '@coreroot/gpu/composer'
import type {GpuFragmentParams, GpuShaderDefinition} from '@coreroot/gpu/contract'
import {
    blur, buffer, child, collectAuthorWarnings, defineShader, downsample, kernel, listPropTransform, onAuthorWarning, op, pass, simulate, struct, transformPosition, wgsl,
} from '@coreroot/std'
import {buildOrder, inputsCompute, planInputs} from '@coreroot/std/inputs/graph'
import {canvasTextureSize} from '@coreroot/std/inputs/common'
import {helperReach} from '@coreroot/std/inputs/module'
import {reuseScope} from '@coreroot/gpu/passManager'
import {readsIn, replaceMemberValue} from '@coreroot/std/wgslSource'
import {buildRegistry, RootContainer} from './_patternHarness'

/**
 * How code reads inputs: which names count as reads (never a local, a parameter or a comment),
 * the exact and smooth reads beside `name(uv)`, list props in input bodies, fixed-size passes,
 * grids that run only when something changes, and warnings for options that don't exist.
 */

beforeAll(() => {
    vi.stubGlobal('GPUShaderStage', {COMPUTE: 4, VERTEX: 1, FRAGMENT: 2})
    vi.stubGlobal('GPUBufferUsage', {UNIFORM: 64, COPY_DST: 8, STORAGE: 128, COPY_SRC: 4})
})
afterEach(() => vi.restoreAllMocks())

const order = (inputs: Record<string, unknown>) => planInputs(inputs).inputs.map((i) => i.name)

/** Build inputs on a mock device: the modules' WGSL, the sizes of their textures, and a frame counter. */
async function build(inputs: Record<string, unknown>, opts: {values?: Record<string, unknown>; props?: Record<string, unknown>; helpers?: string; canvas?: {width: number; height: number}} = {}) {
    const code: Record<string, string> = {}
    const written: {buffer: unknown; data: Float32Array}[] = []
    const device = {
        limits: {maxComputeWorkgroupsPerDimension: 65535, maxUniformBufferBindingSize: 65536},
        createBuffer: vi.fn(({label}: {label: string}) => ({label, destroy: vi.fn()})),
        createSampler: vi.fn(() => ({})),
        createBindGroupLayout: vi.fn(() => ({})),
        createShaderModule: vi.fn((m: {code: string; label: string}) => {
            code[m.label.replace(/^Test: /, '')] = m.code
            return {}
        }),
        createPipelineLayout: vi.fn(() => ({})),
        createComputePipelineAsync: vi.fn(() => Promise.resolve({})),
        createBindGroup: vi.fn(() => ({})),
        createCommandEncoder: vi.fn(() => ({
            beginComputePass: () => ({setPipeline: vi.fn(), setBindGroup: vi.fn(), dispatchWorkgroups: vi.fn(), end: vi.fn()}),
            finish: vi.fn(),
        })),
        pushErrorScope: vi.fn(),
        popErrorScope: vi.fn(() => Promise.resolve(null)),
        queue: {submit: vi.fn(), writeBuffer: vi.fn((b: {label: string}, _o: number, data: Float32Array) => written.push({buffer: b.label, data: Float32Array.from(data)}))},
    }
    const sizes: Record<string, readonly number[]> = {}
    const root = {
        createTexture: vi.fn(({size, label}: {size: readonly number[]; label: string}) => {
            sizes[label] = size
            const tex = {destroy: vi.fn(), $usage: () => tex}
            return tex
        }),
        unwrap: () => ({createView: () => ({})}),
    }
    const dimensions = opts.canvas ?? {width: 800, height: 600}
    const values = opts.values ?? {}
    type ResizeListener = (size: {width: number; height: number}) => void
    const resized: ResizeListener[] = []
    const params = {
        gpu: {root, device}, dimensions, childNode: {},
        convertToTexture: () => ({key: 'rtt_child'}),
        registerMediaTexture: () => ({key: 'media_0'}),
        onBeforeRender: () => {}, onCleanup: () => {}, onResize: (fn: ResizeListener) => { resized.push(fn) },
        getCpuValue: (name: string) => values[name],
    } as unknown as GpuFragmentParams
    const node = inputsCompute(planInputs(inputs), {name: 'Test', props: (opts.props ?? {}) as never, animated: false, helpers: opts.helpers ?? null})(params)!
    let frame = 0
    const steps = () => {
        frame++
        const list = node.getComputeNodes!({elapsed: frame / 60, frameId: frame, deltaTime: 1 / 60, pointer: {x: 0.5, y: 0.5}} as never) ?? []
        for (const step of list) (step as (t?: unknown) => void)()
        return list.length
    }
    steps()
    await new Promise((r) => setTimeout(r, 0))
    const resize = (width: number, height: number) => {
        Object.assign(dimensions, {width, height})
        for (const fn of resized) fn({width, height})
    }
    return {code, sizes, steps, values, dimensions, resize, written, params}
}

describe('what counts as reading a name', () => {
    it('a free name or a call, never a local, a parameter or a comment', () => {
        expect([...readsIn('let mark = 1.0; return vec4f(mark); // soft(uv)')]).not.toEqual(expect.arrayContaining(['mark']))
        expect(readsIn('return vec4f(1.0); // soft(uv)').has('soft')).toBe(false)
        expect(readsIn('fn f(mark: f32) -> f32 { return mark; }').has('mark')).toBe(false)
        expect(readsIn('let mark = mark(uv); return mark;').has('mark')).toBe(true)
        // A local can't be called, so this is the input even where the local is in scope
        expect(readsIn('let mark = 0.5; return mark(uv);').has('mark')).toBe(true)
        expect(readsIn('let field = 0.5; return field.slope(uv);').has('field')).toBe(true)
        expect(readsIn('return stars[0].pos;').has('stars')).toBe(true)
        expect([...readsIn('fn f(h: Hit) -> Other { return make(h.t); }')]).toEqual(expect.arrayContaining(['Hit', 'Other', 'make']))
    })

    it('a helper is reached by its call, and its own names are not reads', () => {
        const helpers = 'fn a(x: f32) -> f32 { let glow = x; return glow; }\nfn b() -> f32 { return glow(vec2f(0.0)).x; }'
        expect(helperReach(helpers, 'return a(1.0);').ids.has('glow')).toBe(false)
        expect(helperReach(helpers, 'return b();').ids.has('glow')).toBe(true)
        expect([...helperReach(helpers, 'let b = a(1.0); return b;').fns]).toEqual(['a'])
    })

    it('one body of a list never hides what the next one reads', () => {
        expect(helperReach(null, ['let stars = 1.0;', 'return stars[0].pos;']).ids.has('stars')).toBe(true)
    })

    it('replaces a member value only where the name is not a local', () => {
        expect(replaceMemberValue('let a = field.size.x; { let field = hit(); let b = field.size; } let c = field.size(uv);', 'field', 'size', 'S()'))
            .toBe('let a = S().x; { let field = hit(); let b = field.size; } let c = field.size(uv);')
    })
})

describe('input order', () => {
    it('a local named like an input is not a dependency, so there is no false loop', () => {
        const inputs = {
            glow: pass(wgsl`let edge = 0.5; return vec4f(edge);`),
            edge: pass(wgsl`return glow(uv);`),
        }
        expect(order(inputs)).toEqual(['glow', 'edge'])
        // A real loop is still one
        expect(() => planInputs({glow: pass(wgsl`return edge(uv);`), edge: pass(wgsl`return glow(uv);`)})).toThrow(/a loop/)
    })

    it('a parameter the engine hands a body is not an input of that name', () => {
        const inputs = {
            ink: simulate.fluid({inject: wgsl`return vec4f(dye.rgb, 0.1);`}),
            dye: pass(wgsl`return ink(uv);`),
        }
        expect(order(inputs)).toEqual(['ink', 'dye'])
    })

    it('a real read, a helper read and `over` still order what they need first', () => {
        expect(order({b: pass(wgsl`return a(uv);`), a: pass(wgsl`return vec4f(1.0);`)})).toEqual(['a', 'b'])
        const plan = planInputs({b: pass(wgsl`return look(uv);`), a: pass(wgsl`return vec4f(1.0);`)})
        expect(buildOrder(plan.inputs, 'fn look(p: vec2f) -> vec4f { return a(p); }').map((i) => i.name)).toEqual(['a', 'b'])
        expect(buildOrder(plan.inputs, 'fn look(p: vec2f) -> vec4f { let a = p; return vec4f(a, a); }').map((i) => i.name)).toEqual(['b', 'a'])
        const Star = struct('Star', {pos: 'vec2f'})
        expect(order({move: kernel(wgsl`let k = 1.0;`, {over: 'stars'}), stars: buffer(Star, 4)})).toEqual(['stars', 'move'])
        // Named outright, so it is that input even where the body's own `cell` is its parameter
        expect(order({move: kernel(wgsl`let k = cell;`, {over: 'cell'}), cell: buffer(Star, 4)})).toEqual(['cell', 'move'])
    })

    it('a pass is not rerun for a frame name or prop that is only its own local', async () => {
        const {steps, values} = await build(
            {still: pass(wgsl`let time = 0.5; let tint = 1.0; return vec4f(time * tint);`)},
            {values: {tint: 1}, props: {tint: {default: 1}}},
        )
        steps()
        expect(steps()).toBe(0)
        values.tint = 2
        expect(steps()).toBe(0)
    })
})

const composeOptions: ComposeOptions = {
    createMediaTexture: (opts) => ({texture: {__mediaTex: Symbol('media')}, width: opts.width, height: opts.height, write: vi.fn(), unwrap: vi.fn(() => ({})), destroy: vi.fn()}) as never,
}
function resolve(def: GpuShaderDefinition, props: Record<string, unknown> = {}): string {
    const {registry} = buildRegistry([
        {id: 'root', def: RootContainer, parentId: null},
        {id: 'x', def, parentId: 'root', props, metadata: {renderOrder: 9}},
    ])
    const ir = composeNodeTree(registry, composeOptions)
    return [...ir.rttPasses.map((p) => p.fragment.entry), ir.finalPass.entry].map((e) => tgpu.resolve([e as never], {names: 'strict'})).join('\n')
}

describe('what a slot links', () => {
    it('only the helpers its code calls, not one a comment or a local names', () => {
        const Card = defineShader({
            name: 'Card', props: {},
            helpers: wgsl`
                fn edgeAA(d: f32) -> f32 { return fwidth(d); }
                // edgeAA is for the paint body
                fn plain(d: f32) -> f32 { let edgeAA = d * 2.0; return edgeAA; }`,
            paint: wgsl`
                // no edgeAA(d) here
                return vec4f(plain(uv.x));`,
        })
        const out = resolve(Card)
        expect(out).toMatch(/fn plain\(/)
        expect(out).not.toMatch(/fn edgeAA/)
        expect(out).not.toMatch(/fwidth/)
    })
})

const field = (extra: Record<string, unknown> = {}) => simulate.grid({resolution: [16, 9], step: [op.kernel(wgsl`return read(cell);`)], derive: {slope: op.gradient()}, ...extra} as never)

describe('name.cell, name.size and name.smooth', () => {
    it('read an input in a slot and in a helper, sharing its one texture', () => {
        const Reads = defineShader({
            name: 'Reads', props: {}, inputs: {field: field()},
            helpers: wgsl`fn at(q: vec2f) -> vec4f { return field.cell(vec2i(q * field.size)); }`,
            paint: wgsl`return at(uv) + field.smooth(uv) + field.slope.cell(vec2i(0)) + vec4f(field.slope.size, field(uv).xy);`,
        })
        const out = resolve(Reads)
        // TypeGPU names a shared helper after its first use, so only the arguments are checked
        expect(out.match(/var media_\d+: texture_2d<f32>/g)).toHaveLength(2)
        expect(out).toMatch(/\(_inTex_field, _inSamp, vec2i\(q \* \w+\(_inTex_field, _inSamp, \)\)\)/)
        expect(out).toMatch(/smooth\(_inTex_field, _inSamp, uv\)/)
        expect(out).toMatch(/cell\(_inTex_field__slope, _inSamp, vec2i\(0\)\)/)
        expect(out).toMatch(/-> vec2f \{\s*return vec2f\(textureDimensions\(t\)\);/)
    })

    it('blends a 32-bit grid by hand', () => {
        const Full = defineShader({name: 'Full', props: {}, inputs: {field: field({precision: 'full'})}, paint: wgsl`return field.smooth(uv);`})
        const out = resolve(Full)
        const smooth = /fn \w+__smooth[^{]*\{[\s\S]*?\n\}/.exec(out)![0]
        expect(smooth).toContain('(t, samp, lo)')
        expect(smooth).not.toContain('textureSampleLevel')
    })

    it("an author's own output of that name wins, and a struct field called size is a field", () => {
        const Own = defineShader({
            name: 'Own', props: {}, inputs: {field: field({derive: {size: op.gradient()}})},
            helpers: wgsl`struct Hit { size: f32 }
                fn hit() -> Hit { return Hit(0.5); }`,
            paint: wgsl`let a = field.size(uv); { let field = hit(); if (field.size > 0.1) { return a; } } return a;`,
        })
        const out = resolve(Own)
        expect(out).toMatch(/\(_inTex_field__size, _inSamp, uv\)/)
        expect(out).toContain('field.size > 0.1')
    })

    it("never take the name of an author's own input or helper", () => {
        const Input = defineShader({
            name: 'TwoInputs', props: {}, inputs: {field: field(), field__smooth: field()},
            paint: wgsl`return field__smooth(uv) + field.smooth(uv);`,
        })
        const out = resolve(Input)
        expect(out).toMatch(/\(_inTex_field__smooth, _inSamp, uv\) \+ \w+\(_inTex_field, _inSamp, uv\)/)
        const Helper = defineShader({
            name: 'OwnHelper', props: {}, inputs: {field: field()},
            helpers: wgsl`fn field__smooth(q: vec2f) -> vec4f { return vec4f(q, 0.25, 1.0); }`,
            paint: wgsl`return field__smooth(uv);`,
        })
        expect(resolve(Helper)).toContain('0.25')
        expect(resolve(Helper)).not.toContain('_inTex_field')
    })

    it('read a sibling in an input body too, through one binding', async () => {
        const {code} = await build({field: field(), out: pass(wgsl`return field.cell(vec2i(uv * field.size)) + field.smooth(uv);`)})
        const wgslText = code["pass 'out'"]!
        expect(wgslText).toContain('_read_field_cell(vec2i(uv * _read_field_size())) + _read_field_smooth(uv)')
        expect(wgslText.match(/var _t_\w+: texture_2d<f32>;/g)).toHaveLength(1)
        expect(wgslText).toMatch(/fn _read_field_size\(\) -> vec2f \{\s*return vec2f\(textureDimensions\(_t_field\)\);/)
    })
})

describe('list props in input bodies', () => {
    const props = {
        amount: {default: 0.5},
        dots: {
            default: [], transform: listPropTransform,
            ui: {type: 'list', item: {at: {kind: 'position', default: {x: 0.5, y: 0.5}}, size: {kind: 'number', default: 1}}, maxItems: 4},
        },
        center: {default: {x: 0.5, y: 0.5}, transform: transformPosition},
    }
    const body = wgsl`return vec4f(dots_at[0].xy, dots_size[1].x, dotsCount * amount);`

    it('bind their lanes and count under the names a slot reads them by, live', async () => {
        const values: Record<string, unknown> = {amount: 0.5, center: {x: 0.5, y: 0.5}, dots: [{at: {x: 0.2, y: 0.7}, size: 3}, {at: {x: 0.4, y: 0.1}, size: 5}]}
        const {code, steps, written} = await build({p: pass(body)}, {values, props})
        expect(code["pass 'p'"]).toMatch(/dots_at: array<vec4f, 4>,\s*dots_size: array<vec4f, 4>,\s*dotsCount: f32,/)
        expect(code["pass 'p'"]).toContain('_p.dots_at[0].xy, _p.dots_size[1].x, _p.dotsCount * _p.amount')
        expect(steps()).toBe(1)
        const last = () => [...written.filter((w) => w.buffer === 'Test:props').at(-1)!.data]
        // center (vec2f), amount, padding; then the lanes, as the paint body gets them (y up), then the count
        expect(last()[2]).toBeCloseTo(0.5)
        expect(last().slice(4, 6).map((x) => +x.toFixed(3))).toEqual([0.2, 0.7])
        expect(last()[4 + 16 + 4]).toBe(5)
        expect(last()[4 + 32]).toBe(2)
        expect(steps()).toBe(0)
        values.dots = [{at: {x: 0.9, y: 0.9}, size: 1}]
        expect(steps()).toBe(1)
        expect(last()[4 + 32]).toBe(1)
        expect(last()[4 + 16 + 4]).toBe(0)
    })

    it('take no room in a component whose inputs never read them', async () => {
        const {code} = await build({p: pass(wgsl`return vec4f(amount);`)}, {values: {amount: 1, center: {x: 0, y: 0}, dots: []}, props})
        expect(code["pass 'p'"]).not.toContain('dots_at')
    })

    it('take no room for a local that is only named like one', async () => {
        const list = (maxItems: number) => ({default: [], transform: listPropTransform, ui: {type: 'list', item: {value: {kind: 'number', default: 1}}, maxItems}})
        const {code} = await build({p: pass(wgsl`let unusedCount = 0.0; return vec4f(used_value[0].x + unusedCount);`)}, {values: {unused: [], used: []}, props: {unused: list(4000), used: list(128)}})
        expect(code["pass 'p'"]).toContain('used_value: array<vec4f, 128>')
        expect(code["pass 'p'"]).not.toContain('unused_value')
    })

    it('say what to write when the bare list is named', async () => {
        const errors = vi.spyOn(console, 'error').mockImplementation(() => {})
        const {onAuthorError} = await import('@coreroot/gpu/support')
        const heard: string[] = []
        const stop = onAuthorError((m) => heard.push(m))
        await build({p: pass(wgsl`return dots[0];`)}, {props})
        stop()
        expect(heard.join('\n')).toMatch(/dots_<field>\[i\].*dotsCount/)
        errors.mockRestore()
    })
})

describe('pass sizes', () => {
    it('a fixed size, one scale per axis, or one for both', async () => {
        const {sizes} = await build({
            a: pass(wgsl`return vec4f(1.0);`, {size: [1, 1]}),
            b: pass(wgsl`return vec4f(1.0);`, {scale: [1, 0.1]}),
            c: pass(wgsl`return vec4f(1.0);`, {scale: 0.5}),
        })
        expect(sizes).toEqual({'Test:a (pass)': [1, 1], 'Test:b (pass)': [800, 60], 'Test:c (pass)': [400, 300]})
        expect(canvasTextureSize({width: 1000, height: 500}, {scale: [0.5, 1]})).toEqual({width: 500, height: 500})
    })

    it('a size that is no size is ignored with a warning, as every size was before', () => {
        expect(collectAuthorWarnings(() => pass('return vec4f(1.0);', {size: new Array(2)} as never)).result.size).toBeUndefined()
        const lying = Object.assign([NaN, 4], {[Symbol.iterator]: () => [4, 4].values()})
        expect(collectAuthorWarnings(() => pass('return vec4f(1.0);', {size: lying} as never)).result.size).toBeUndefined()
        const {result, warnings} = collectAuthorWarnings(() => pass('return vec4f(1.0);', {size: 0.5} as never))
        expect(result.size).toBeUndefined()
        expect(warnings).toEqual([expect.stringMatching(/`size` is \[width, height\]/)])
    })
})

describe('runWhen: a grid worked out once', () => {
    const grid = (config: Record<string, unknown>) => simulate.grid({resolution: 8, step: [op.kernel(wgsl`return read(cell) + vec4f(1.0);`)], ...config} as never)
    const props = {k: {default: 1}, other: {default: 1}}
    /** Which of the next `n` frames did work. */
    const frames = (steps: () => number, n: number) => Array.from({length: n}, () => steps() > 0)

    it('runs for runFor frames, holds still, and starts over when a listed prop changes', async () => {
        const {steps, values} = await build({g: grid({runWhen: ['k'], runFor: 3})}, {values: {k: 1, other: 1}, props})
        expect(frames(steps, 5)).toEqual([true, true, true, false, false])
        values.other = 2
        expect(frames(steps, 1)).toEqual([false])
        values.k = 2
        expect(frames(steps, 5)).toEqual([true, true, true, false, false])
    })

    it('without it a grid runs every frame', async () => {
        const {steps} = await build({g: grid({})})
        expect(frames(steps, 4)).toEqual([true, true, true, true])
    })

    it('follows the canvas size', async () => {
        const {steps, dimensions} = await build({g: grid({runWhen: ['viewport']})})
        expect(frames(steps, 3)).toEqual([true, false, false])
        dimensions.width = 1024
        expect(frames(steps, 3)).toEqual([true, false, false])
    })

    it('redoes a whole run in one frame when the canvas resizes what it reads', async () => {
        const {steps, resize, values} = await build(
            {soft: pass(wgsl`return vec4f(uv * k, 0.0, 1.0);`), g: grid({runWhen: [], runFor: 6, init: wgsl`return soft(cellUV);`})},
            {values: {k: 1}, props},
        )
        const first = frames(steps, 9)
        expect(first.filter(Boolean)).toHaveLength(6)
        resize(1024, 600)
        // The pass, then the grid's seed and all six frames of steps, all at once
        const [resized, ...after] = Array.from({length: 4}, () => steps())
        expect(resized).toBeGreaterThan(6)
        expect(after).toEqual([0, 0, 0])
        // Anything else that changes still plays out over frames
        values.k = 2
        expect(frames(steps, 8).filter(Boolean)).toHaveLength(6)
    })

    it('waits for the grid it reads, then runs once on its finished state', async () => {
        const {steps} = await build(
            {b: grid({runWhen: [], runFor: 1, init: wgsl`return a(cellUV);`}), a: grid({runWhen: ['k'], runFor: 3})},
            {values: {k: 1}, props},
        )
        const counts = Array.from({length: 6}, () => steps())
        // a: seeds and steps; steps; steps and hands over to b in the same frame (b seeds and steps); rest
        expect(counts[0]).toBeGreaterThan(counts[1]!)
        expect(counts[2]).toBeGreaterThan(counts[1]!)
        expect(counts.slice(3)).toEqual([0, 0, 0])
    })

    it('waits along a chain: nothing starts from a grid that is itself still waiting', async () => {
        const a = () => grid({runWhen: ['k'], runFor: 3})
        const alone = await build({a: a()}, {values: {k: 1}, props})
        const chain = await build(
            {c: grid({runWhen: [], init: wgsl`return b(cellUV);`}), b: grid({runWhen: [], init: wgsl`return a(cellUV);`}), a: a()},
            {values: {k: 1}, props},
        )
        const only = Array.from({length: 4}, () => alone.steps())
        const all = Array.from({length: 4}, () => chain.steps())
        expect(all.slice(0, 2)).toEqual(only.slice(0, 2))
        expect(all[2]).toBeGreaterThan(only[2]!)
        expect(all[3]).toBe(0)
    })

    it('asks each input once a frame, however the grids above it are linked', async () => {
        // Each grid watches the two before it: walking them all again from each one takes 2^n steps
        const count = 22
        const chain = Object.fromEntries(Array.from({length: count}, (_, i) => [`g${i}`, grid({runWhen: i < 2 ? ['k'] : [`g${i - 1}`, `g${i - 2}`]})]))
        const {steps, values} = await build(chain, {values: {k: 1}, props})
        expect(frames(steps, 2)).toEqual([true, false])
        const some = Array.prototype.some
        let asked = 0
        Array.prototype.some = function (this: unknown[], ...args: Parameters<typeof some>) {
            asked++
            return some.apply(this, args)
        } as typeof some
        try {
            steps()
        } finally {
            Array.prototype.some = some
        }
        expect(asked).toBeGreaterThanOrEqual(count)
        expect(asked).toBeLessThan(count * 10)
        values.k = 2
        expect(frames(steps, 2)).toEqual([true, false])
    })

    it('steps a frame again when it failed', async () => {
        const fail = (steps: () => number) => expect(() => reuseScope(() => {
            steps()
            throw new Error('lost')
        })).toThrow('lost')
        const {steps, resize} = await build(
            {soft: pass(wgsl`return vec4f(uv, 0.0, 1.0);`), g: grid({runWhen: [], runFor: 3, init: wgsl`return soft(cellUV);`})},
            {values: {k: 1}, props},
        )
        expect(frames(steps, 1)).toEqual([true])
        fail(steps)
        expect(frames(steps, 3)).toEqual([true, true, false])
        // A resize redoes the run in one frame, also when that frame has to be repeated
        resize(1024, 600)
        fail(steps)
        expect(frames(steps, 2)).toEqual([true, false])
    })

    it('reruns what reads it once it has changed, and lets that rest too', async () => {
        const {steps} = await build({g: grid({runWhen: ['k']}), out: pass(wgsl`return g(uv);`)}, {values: {k: 1}, props})
        frames(steps, 4)
        expect(frames(steps, 3)).toEqual([false, false, false])
    })

    it('warns about a name that is nothing, and about one that never settles', async () => {
        const heard: string[] = []
        const stop = onAuthorWarning((m) => heard.push(m))
        const {steps} = await build(
            {t: pass(wgsl`return vec4f(time);`), g: grid({runWhen: ['kk'], init: wgsl`return t(cellUV);`})},
            {values: {k: 1}, props},
        )
        expect(heard.join('\n')).toMatch(/runWhen lists 'kk'.*did you mean 'k'/)
        frames(steps, 130)
        stop()
        expect(heard.filter((m) => /starts over every frame/.test(m))).toHaveLength(1)
    })
})

describe('a grid body reading a buffer', () => {
    it('binds it read-only in the modules that name it', async () => {
        const Star = struct('Star', {pos: 'vec2f', heat: 'f32'})
        const {code} = await build({
            stars: buffer(Star, 8),
            g: simulate.grid({resolution: 8, init: wgsl`return vec4f(0.0);`, step: [op.kernel(wgsl`return vec4f(stars[0].pos, stars[1].heat, 1.0);`)]} as never),
        })
        expect(code['g: step 0 (kernel)']).toMatch(/var<storage> stars: array<Star>;/)
        expect(code['g: step 0 (kernel)']).toContain('struct Star {')
        expect(code['g: init']).not.toContain('array<Star>')
    })
})

describe('options that do not exist', () => {
    const warned = (make: () => unknown) => collectAuthorWarnings(make).warnings

    it('are named with the likely one, and change nothing else', () => {
        expect(warned(() => pass('return vec4f(1.0);', {resolution: 0.5} as never))).toEqual([expect.stringMatching(/^pass: unknown option 'resolution', ignored; did you mean 'scale'\?/)])
        expect(warned(() => blur(child, {radius: 4, raduis: 5} as never))).toEqual([expect.stringMatching(/did you mean 'radius'/)])
        expect(warned(() => downsample(child, {scale: 0.5, sclae: 1} as never))).toEqual([expect.stringMatching(/did you mean 'scale'/)])
        expect(warned(() => simulate.grid({resolution: 8, step: [], steps: []} as never))).toEqual([expect.stringMatching(/simulate\.grid: unknown option 'steps'.*did you mean 'step'/)])
    })

    it('say nothing about real ones', () => {
        expect(warned(() => [pass('return vec4f(1.0);', {scale: 0.5, format: 'r32float'}), blur(child, {radius: 4}), field({precision: 'full', runWhen: ['k'], runFor: 2})])).toEqual([])
    })
})

describe('surface built-ins', () => {
    it('shapeFieldAt, shapeDepthSlope and shapeIs3D on a flat shape', () => {
        const Mat = defineShader({
            name: 'Mat', props: {},
            helpers: wgsl`fn probe(p: vec2f) -> vec4f { return shapeFieldAt(p); }`,
            surface: wgsl`return probe(shapeUV) + vec4f(shapeDepthSlope, shapeIs3D, shapeAt(shapeUV));`,
        })
        const out = resolve(Mat, {shape: JSON.stringify({type: 'starSDF', sides: 5})})
        expect(out).toMatch(/fn _shapeFieldAtFn\([^)]*p: vec2f\) -> vec4f \{\s*return analyticSdf\w*\(p, /)
        expect(out).toMatch(/matSurface\([^;]*vec2f\(0\.0\)/)
    })

    it("give way to an author's prop or helper of the same name", () => {
        const Own = defineShader({
            name: 'Own', props: {shapeIs3D: {default: 0.25}},
            helpers: wgsl`fn shapeFieldAt(p: vec2f) -> vec4f { return vec4f(p, 0.0, 1.0); }`,
            surface: wgsl`return shapeFieldAt(shapeUV) * shapeIs3D;`,
        })
        const out = resolve(Own, {shape: JSON.stringify({type: 'starSDF', sides: 5})})
        expect(out).not.toContain('_shapeFieldAtFn')
        expect(out).toMatch(/fn shapeFieldAt\(p: vec2f\) -> vec4f/)
        expect(out).toMatch(/\.shapeIs3D/)
    })

    it("give way to an author's struct of the same name", () => {
        const Own = defineShader({
            name: 'OwnStruct', props: {},
            helpers: wgsl`struct shapeFieldAt { at: vec2f }`,
            surface: wgsl`let f = shapeFieldAt(shapeUV); return vec4f(f.at, 0.0, 1.0);`,
        })
        const out = resolve(Own, {shape: JSON.stringify({type: 'starSDF', sides: 5})})
        expect(out).not.toContain('_shapeFieldAtFn')
        expect(out).toMatch(/let f = shapeFieldAt\(/)
    })
})
