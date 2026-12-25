import {beforeAll, describe, it, expect, vi} from 'vitest'
import {defineShader, op, p, simulate, wgsl} from '@coreroot/std'
import {events, pass, text} from '@coreroot/std/inputs'
import {letterStarts} from '@coreroot/std/inputs/text'
import {inputsCompute, planInputs} from '@coreroot/std/inputs/graph'
import {withBuilder, type InputTexture} from '@coreroot/std/inputs/types'
import type {GpuFragmentParams} from '@coreroot/gpu/contract'

/**
 * Inputs do GPU work only when what they hold changes, so a component at rest lets the frame
 * rest too: `events` uploads its slots when a press changes them, `text` says when it was drawn
 * again, a `pass` compares its frame values as the 32-bit floats the GPU reads, and a ping-pong
 * simulation keeps the bind groups it comes back to. A mock device stands in for the GPU.
 */

vi.mock('@coreroot/utilities/fonts', () => ({
    loadGoogleFont: () => Promise.resolve(),
    isFontAvailable: () => true,
}))

beforeAll(() => {
    vi.stubGlobal('GPUShaderStage', {COMPUTE: 4, VERTEX: 1, FRAGMENT: 2})
    vi.stubGlobal('GPUBufferUsage', {UNIFORM: 64, COPY_DST: 8, STORAGE: 128, COPY_SRC: 4})
})

interface Frame {
    pointer?: {x: number; y: number}
    clicks?: readonly {x: number; y: number; time: number}[]
}

function mockParams(values: Record<string, unknown>) {
    /** What each `writeTexture` call carried, as it was when the call was made. */
    const textureUploads: Uint16Array[] = []
    const device = {
        limits: {maxComputeWorkgroupsPerDimension: 65535},
        createBuffer: vi.fn(() => ({destroy: vi.fn()})),
        createSampler: vi.fn(() => ({})),
        createBindGroupLayout: vi.fn(() => ({})),
        createShaderModule: vi.fn(() => ({})),
        createPipelineLayout: vi.fn(() => ({})),
        createComputePipelineAsync: vi.fn(() => Promise.resolve({})),
        createBindGroup: vi.fn(() => ({})),
        createCommandEncoder: vi.fn(() => ({
            beginComputePass: () => ({setPipeline: vi.fn(), setBindGroup: vi.fn(), dispatchWorkgroups: vi.fn(), end: vi.fn()}),
            finish: () => ({}),
        })),
        pushErrorScope: vi.fn(),
        popErrorScope: vi.fn(() => Promise.resolve(null)),
        queue: {
            writeBuffer: vi.fn(),
            // Copied as it arrives: the caller may reuse its array for the next upload
            writeTexture: vi.fn((_destination: unknown, data: Uint16Array) => {
                textureUploads.push(data.slice())
            }),
            submit: vi.fn(),
        },
    }
    const texture = () => {
        const tex = {destroy: vi.fn(), $usage: () => tex, createView: () => ({})}
        return tex
    }
    const root = {
        createTexture: vi.fn(texture),
        createBuffer: vi.fn(() => {
            const b = {$usage: () => b, buffer: {}, write: vi.fn(), destroy: vi.fn()}
            return b
        }),
        // Each texture unwraps to itself, so what is bound can be told apart
        unwrap: (tex: unknown) => tex,
    }
    const mediaWrites = vi.fn()
    const params = {
        gpu: {root, device},
        dimensions: {width: 800, height: 600},
        childNode: {},
        convertToTexture: () => ({key: 'rtt_child'}),
        registerMediaTexture: () => ({key: 'media_0'}),
        createMediaTexture: ({width, height}: {width: number; height: number}) => ({texture: {createView: () => ({})}, width, height, write: mediaWrites, destroy: vi.fn()}),
        onBeforeRender: () => {},
        onCleanup: () => {},
        onResize: () => {},
        getCpuValue: (name: string) => values[name],
    } as unknown as GpuFragmentParams
    return {params, device, mediaWrites, textureUploads}
}

/** Build the inputs, let the pipelines compile, and return a per-frame runner. */
async function build(inputs: Parameters<typeof planInputs>[0], values: Record<string, unknown> = {}, props: Record<string, unknown> = {}) {
    const {params, device, mediaWrites, textureUploads} = mockParams(values)
    const hook = inputsCompute(planInputs(inputs), {name: 'Test', props: props as never, animated: false, helpers: null})
    const node = hook(params)!
    let frame = 0
    /** Collect one frame's steps and run them, as the dispatcher does. Returns how many there were. */
    const run = (extra: Frame = {}): number => {
        frame++
        const steps = node.getComputeNodes!({
            elapsed: frame / 60, frameId: frame, deltaTime: 1 / 60, pointer: {x: 0.5, y: 0.5}, pointerActive: true, ...extra,
        } as never) ?? []
        for (const step of steps) if (typeof step === 'function') step(undefined)
        return steps.length
    }
    // The first frame starts the compile; the pipelines resolve on the next microtask
    run()
    await new Promise((r) => setTimeout(r, 0))
    return {run, values, device, mediaWrites, textureUploads, now: () => frame / 60}
}

describe('events — uploads its slots only when they change', () => {
    it('uploads once at rest, every frame while a press is ageing, and once more when it expires', async () => {
        const {run, device, textureUploads, now} = await build({clicks: events('click', {max: 4, maxAge: 0.1})})
        const uploads = () => device.queue.writeTexture.mock.calls.length
        // The empty queue went up on the first frame; frames at rest add nothing
        expect(uploads()).toBe(1)
        run()
        run()
        expect(uploads()).toBe(1)

        // A press: its age moves every frame, so every frame uploads
        const clicks = [{x: 0.25, y: 0.75, time: now()}]
        run({clicks})
        run({clicks})
        run({clicks})
        expect(uploads()).toBe(4)
        // While it ages the slot holds the press: x 0.25 is 0x3400 and y 0.75 is 0x3a00 as half floats
        expect(Array.from(textureUploads.at(-1)!.subarray(0, 2))).toEqual([0x3400, 0x3a00])

        // Past maxAge (0.1 s is 6 frames) the slot empties: one last upload, then rest again
        for (let i = 0; i < 8; i++) run({clicks})
        const settled = uploads()
        run({clicks})
        run({clicks})
        expect(uploads()).toBe(settled)
        // The texture's last upload is the empty queue (age -1 as a half float is 0xbc00)
        expect(Array.from(textureUploads.at(-1)!.subarray(0, 4))).toEqual([0, 0, 0xbc00, 0])
    })

    it('uploads what the press holds: position, age and seed as half floats', async () => {
        const {run, textureUploads, now} = await build({clicks: events('click', {max: 2, maxAge: 4})})
        run({clicks: [{x: 0.5, y: 0.25, time: now()}]})
        const data = textureUploads.at(-1)!
        // 0.5 → 0x3800, 0.25 → 0x3400; the second slot is empty
        expect(data[0]).toBe(0x3800)
        expect(data[1]).toBe(0x3400)
        expect(Array.from(data.subarray(4, 8))).toEqual([0, 0, 0xbc00, 0])
    })
})

describe('text — says when it was drawn again, so what reads it can rest', () => {
    /** Drop the canvas stub, keeping the GPU constants every suite here needs. */
    function restoreGlobals() {
        vi.unstubAllGlobals()
        vi.stubGlobal('GPUShaderStage', {COMPUTE: 4, VERTEX: 1, FRAGMENT: 2})
        vi.stubGlobal('GPUBufferUsage', {UNIFORM: 64, COPY_DST: 8, STORAGE: 128, COPY_SRC: 4})
    }

    function stubCanvas() {
        const g = {
            clearRect: vi.fn(), fillText: vi.fn(), translate: vi.fn(), rotate: vi.fn(),
            measureText: (s: string) => ({width: s.length * 10, actualBoundingBoxLeft: 0, actualBoundingBoxRight: 10, actualBoundingBoxAscent: 8, actualBoundingBoxDescent: 2}),
            getTransform: () => ({a: 1, b: 0, c: 0, d: 1, e: 0, f: 0}),
        }
        vi.stubGlobal('OffscreenCanvas', class {
            constructor(public width: number, public height: number) {}
            getContext() {
                return g
            }
        })
        return g
    }

    it('moves its version only when the text is drawn again', async () => {
        stubCanvas()
        const label = text({kind: 'prop', name: 'label'} as never, {typography: false})
        let source: InputTexture | null = null
        const probe = withBuilder({kind: 'probe', source: label}, (ctx) => {
            source = ctx.source(label)
            return {outputs: {}, steps: () => []}
        })
        const {run, values, mediaWrites} = await build({label, probe}, {label: 'HELLO'}, {label: {default: 'HELLO'}})
        expect(typeof source!.version).toBe('function')
        // The font "loaded" while the build waited: that draws the text once more
        run()
        const v = source!.version!()
        const drawn = mediaWrites.mock.calls.length
        run()
        run()
        expect(source!.version!()).toBe(v)
        expect(mediaWrites).toHaveBeenCalledTimes(drawn)
        values.label = 'WORLD'
        run()
        expect(source!.version!()).toBe(v + 1)
        expect(mediaWrites).toHaveBeenCalledTimes(drawn + 1)
        restoreGlobals()
    })

    it('lets a pass over a still text skip, and reruns it when the text changes', async () => {
        stubCanvas()
        const label = text({kind: 'prop', name: 'label'} as never, {typography: false})
        const {run, values} = await build(
            {label, glow: pass(wgsl`return label(uv);`)},
            {label: 'HELLO'},
            {label: {default: 'HELLO'}},
        )
        // The pass runs once the text is up (drawn again here as its font arrives)…
        expect(run()).toBe(1)
        // …and a still text leaves it alone
        expect(run()).toBe(0)
        expect(run()).toBe(0)
        values.label = 'WORLD'
        expect(run()).toBe(1)
        expect(run()).toBe(0)
        restoreGlobals()
    })

    // Every select prop of a WGSL component holds its option's index live, so a body can compare it
    // as a number; the canvas still needs the option itself.
    it('draws with the Align and Transform picked in a WGSL component', async () => {
        const Title = defineShader({
            name: 'Title',
            props: {label: {default: 'Ab', ui: {type: 'text', label: 'Text'}}},
            inputs: {word: text(p('label'))},
            paint: wgsl`return vec4f(word(uv).a + textAlign);`,
        })
        const props = Title.props as unknown as Record<string, {default: unknown; transform?: (v: unknown) => unknown}>
        const drawn = async (picked: Record<string, string>) => {
            const g = stubCanvas()
            const values = Object.fromEntries(Object.entries(props).map(([name, cfg]) => {
                const v = picked[name] ?? cfg.default
                return [name, cfg.transform && !['center', 'fontSize'].includes(name) ? cfg.transform(v) : v]
            }))
            values.width = 0.9
            values.center = {x: 0.5, y: 0.5}
            expect(typeof values.textAlign).toBe('number')
            await build({word: text(p('label'))}, values, props)
            const [line, x] = g.fillText.mock.calls.at(-1)! as [string, number]
            return {line, x}
        }
        const left = await drawn({textAlign: 'left'})
        const center = await drawn({textAlign: 'center'})
        const right = await drawn({textAlign: 'right', textTransform: 'uppercase'})
        // 90% of the 800 px canvas, centred: the box starts 360 px left of its middle
        expect(left.x).toBeCloseTo(-360)
        expect(center.x).toBeGreaterThan(left.x)
        expect(right.x).toBeGreaterThan(center.x)
        expect(left.line).toBe('Ab')
        expect(right.line).toBe('AB')
        restoreGlobals()
    })

    it('takes the value itself from a select whose options are numbers', async () => {
        const g = stubCanvas()
        const props = {label: {default: 'Ab'}, fontWeight: {default: 700, ui: {type: 'select', options: [{value: 400, label: 'Regular'}, {value: 700, label: 'Bold'}]}}}
        await build({word: text(p('label'), {typography: ['fontWeight']})}, {label: 'Ab', fontWeight: 700}, props)
        expect((g as unknown as {font: string}).font).toMatch(/\b700\b/)
        restoreGlobals()
    })
})

describe('letterStarts — each letter where the kerned line puts it', () => {
    const advance: Record<string, number> = {T: 60, A: 70, V: 66, ' ': 25}
    const kern: Record<string, number> = {TA: -8, AV: -10}
    /** A canvas that kerns, with `spacing` after every letter, the last one included. */
    const measure = (spacing: number) => (s: string) => {
        const chars = Array.from(s)
        return {width: chars.reduce((w, c, i) => w + advance[c]! + spacing + (kern[(chars[i - 1] ?? '') + c] ?? 0), 0)}
    }

    it('counts the kerning between a letter and the one before it', () => {
        expect(letterStarts('TAV', measure(0)).map((l) => l.start)).toEqual([0, 52, 112])
    })

    it('counts letter spacing once per gap, and skips spaces without losing their width', () => {
        expect(letterStarts('TA V', measure(5)).map((l) => [l.letter, l.start])).toEqual([['T', 0], ['A', 57], ['V', 162]])
    })

    it('measures no further than the letters there is room for', () => {
        const spy = vi.fn(measure(0))
        expect(letterStarts('TAV'.repeat(50), spy, 2).map((l) => l.start)).toEqual([0, 52])
        expect(spy).toHaveBeenCalledTimes(3)
        spy.mockClear()
        expect(letterStarts('TAV', spy, 0)).toEqual([])
        expect(spy).not.toHaveBeenCalled()
    })
})

describe('pass — compares its frame values as the GPU reads them', () => {
    it('rests once the pointer velocity is zero as a 32-bit float', async () => {
        const {run} = await build({wake: pass(wgsl`return vec4f(pointerVelocity, 0.0, 1.0);`)})
        // Move, then hold still: the velocity eases toward zero by a constant factor per frame
        for (let i = 0; i < 6; i++) run({pointer: {x: 0.3 + i * 0.02, y: 0.5}})
        const held = {pointer: {x: 0.4, y: 0.5}}
        expect(run(held)).toBe(1)
        // 0.74^n falls under the smallest 32-bit float after about 350 frames (a 64-bit zero
        // would take about 2,500)
        for (let i = 0; i < 420; i++) run(held)
        expect(run(held)).toBe(0)
        expect(run(held)).toBe(0)
        // Moving again wakes it
        expect(run({pointer: {x: 0.6, y: 0.5}})).toBe(1)
    })
})

describe('compute modules — keep the bind groups a ping-pong comes back to', () => {
    it('stops building bind groups once a simulation has been round its textures', async () => {
        const {run, device} = await build({
            field: simulate.grid({resolution: 32, history: 2, step: [op.wave({damping: 4})]}),
        })
        // A grid with history rotates three textures: after a few frames every set has been seen
        for (let i = 0; i < 12; i++) run()
        const built = device.createBindGroup.mock.calls.length
        expect(built).toBeGreaterThan(0)
        for (let i = 0; i < 30; i++) run()
        expect(device.createBindGroup.mock.calls.length).toBe(built)
        // …and it kept dispatching all the while
        expect(device.queue.submit.mock.calls.length).toBeGreaterThan(30)
    })
})
