import {beforeAll, describe, it, expect, vi} from 'vitest'
import {wgsl} from '@coreroot/std'
import {pass, buffer, struct, directionalBlur, downsample} from '@coreroot/std/inputs'
import {inputsCompute, planInputs} from '@coreroot/std/inputs/graph'
import {withBuilder, type InputTexture} from '@coreroot/std/inputs/types'
import type {GpuFragmentParams} from '@coreroot/gpu/contract'
import {createUniformStore, type FieldHandle} from '@coreroot/gpu/uniformStore'
import {d} from '@coreroot/gpu/kit'
import {transformColor} from '@coreroot/utilities/transformations'

/**
 * `pass`, `downsample` and `directionalBlur` run again only when something they read changes.
 * A mock device stands in for the GPU: what matters here is which frames return work.
 */

beforeAll(() => {
    vi.stubGlobal('GPUShaderStage', {COMPUTE: 4, VERTEX: 1, FRAGMENT: 2})
    vi.stubGlobal('GPUBufferUsage', {UNIFORM: 64, COPY_DST: 8, STORAGE: 128, COPY_SRC: 4})
})

function mockParams(values: Record<string, unknown>) {
    const writes: unknown[] = []
    const device = {
        limits: {maxComputeWorkgroupsPerDimension: 65535},
        createBuffer: vi.fn(() => ({destroy: vi.fn()})),
        createSampler: vi.fn(() => ({})),
        createBindGroupLayout: vi.fn(() => ({})),
        createShaderModule: vi.fn(() => ({})),
        createPipelineLayout: vi.fn(() => ({})),
        createComputePipelineAsync: vi.fn(() => Promise.resolve({})),
        createBindGroup: vi.fn(() => ({})),
        pushErrorScope: vi.fn(),
        popErrorScope: vi.fn(() => Promise.resolve(null)),
        queue: {writeBuffer: vi.fn((...args: unknown[]) => writes.push(args)), submit: vi.fn()},
    }
    const texture = () => {
        const tex = {destroy: vi.fn(), $usage: () => tex}
        return tex
    }
    const root = {
        createTexture: vi.fn(texture),
        createBuffer: vi.fn(() => {
            const b = {$usage: () => b, buffer: {}, write: vi.fn(), destroy: vi.fn()}
            return b
        }),
        unwrap: () => ({createView: () => ({})}),
    }
    const params = {
        gpu: {root, device},
        dimensions: {width: 800, height: 600},
        childNode: {},
        convertToTexture: () => ({key: 'rtt_child'}),
        registerMediaTexture: () => ({key: 'media_0'}),
        onBeforeRender: () => {},
        onCleanup: () => {},
        onResize: () => {},
        getCpuValue: (name: string) => values[name],
    } as unknown as GpuFragmentParams
    return {params, writes}
}

/** Build the inputs, let the pipelines compile, and return a per-frame step counter. */
async function build(inputs: Parameters<typeof planInputs>[0], values: Record<string, unknown> = {}, props: Record<string, unknown> = {}) {
    const {params} = mockParams(values)
    const hook = inputsCompute(planInputs(inputs), {name: 'Test', props: props as never, animated: false, helpers: null})
    const node = hook(params)!
    let frame = 0
    const steps = () => {
        frame++
        return node.getComputeNodes!({elapsed: frame / 60, frameId: frame, deltaTime: 1 / 60, pointer: {x: 0.5, y: 0.5}} as never)?.length ?? 0
    }
    // The first frame starts the compile; the pipelines resolve on the next microtask
    steps()
    await new Promise((r) => setTimeout(r, 0))
    return {steps, values}
}

describe('pass — runs again only when something it reads changes', () => {
    it('runs once, then skips while its props hold, and reruns when one it reads changes', async () => {
        const {steps, values} = await build(
            {glow: pass(wgsl`return vec4f(uv, tint, 1.0);`)},
            {tint: 0.5, other: 1},
            {tint: {default: 0.5}, other: {default: 1}},
        )
        expect(steps()).toBe(1)
        expect(steps()).toBe(0)
        expect(steps()).toBe(0)
        values.tint = 0.75
        expect(steps()).toBe(1)
        expect(steps()).toBe(0)
        // A prop the body never reads changes nothing
        values.other = 2
        expect(steps()).toBe(0)
    })

    it('keys a colour prop by its components: the live field view the renderer hands over', async () => {
        // The composer's getCpuValue returns the field's VectorFieldView, which refers back to its
        // handle (and the handle to it): serialising it whole would throw
        const store = createUniformStore({createBuffer: vi.fn()} as never)
        const {tint} = store.defineNode('n', [{name: 'tint', schema: d.vec3f, initial: [1, 0.5, 0]}]) as unknown as {tint: FieldHandle}
        const {steps} = await build(
            {glow: pass(wgsl`return vec4f(tint, 1.0);`)},
            {tint: tint.value},
            {tint: {default: '#ff8800', transform: transformColor}},
        )
        expect(steps()).toBe(1)
        expect(steps()).toBe(0)
        // The same view, a new colour inside it
        tint.value = [0, 0.5, 1]
        expect(steps()).toBe(1)
        expect(steps()).toBe(0)
    })

        it('runs every frame while it reads the clock', async () => {
        const {steps} = await build({waves: pass(wgsl`return vec4f(sin(time), 0.0, 0.0, 1.0);`)})
        expect(steps()).toBe(1)
        expect(steps()).toBe(1)
        expect(steps()).toBe(1)
    })

    it('runs every frame while it reads a buffer, which can change without saying so', async () => {
        const {steps} = await build({
            dots: buffer(struct('Dot', {pos: 'vec2f'}), 4),
            field: pass(wgsl`return vec4f(dots[0].pos, 0.0, 1.0);`),
        })
        const first = steps()
        expect(first).toBeGreaterThan(0)
        expect(steps()).toBe(first)
    })

    it('reports a version that moves only when it runs, so what reads it can skip too', async () => {
        const base = pass(wgsl`return vec4f(tint);`)
        let source: InputTexture | null = null
        const probe = withBuilder({kind: 'probe', source: base}, (ctx) => {
            source = ctx.source(base)
            return {outputs: {}, steps: () => []}
        })
        const {steps, values} = await build({base, probe}, {tint: 0.5}, {tint: {default: 0.5}})
        steps()
        const v = source!.version!()
        steps()
        expect(source!.version!()).toBe(v)
        values.tint = 0.25
        steps()
        expect(source!.version!()).toBe(v + 1)
    })

    it('downsample and directionalBlur skip while their source and settings hold', async () => {
        const base = pass(wgsl`return vec4f(uv, tint, 1.0);`)
        const small = downsample(base, {scale: 0.5})
        const {steps, values} = await build(
            {base, small, streak: directionalBlur(small, {angle: 0, length: 10})},
            {tint: 0.5},
            {tint: {default: 0.5}},
        )
        // pass + downsample + (args write + directionalBlur)
        expect(steps()).toBe(4)
        expect(steps()).toBe(0)
        // A change at the top runs everything below it in the same frame
        values.tint = 0.25
        expect(steps()).toBe(4)
        expect(steps()).toBe(0)
    })
})
