import {afterEach, describe, expect, it, vi} from 'vitest'
import {collectComputePipelines} from '@coreroot/gpu/compute'
import {createComputeModule, type ModuleContext} from '@coreroot/std/inputs/module'
import {rasterize} from '@coreroot/std/inputs/rasterize'
import {BUILD_INPUT, type InputBuildContext} from '@coreroot/std/inputs/types'

// Raw std inputs start compiling during composition, independently of TypeGPU's render
// pipeline. Their promises must participate in the same first-frame/capture barrier.
function setup() {
    vi.stubGlobal('GPUShaderStage', {COMPUTE: 4, VERTEX: 1})
    vi.stubGlobal('GPUBufferUsage', {UNIFORM: 64, COPY_DST: 8})
    let resolve!: (p: object) => void
    let reject!: (error: Error) => void
    const compile = new Promise<object>((ok, fail) => { resolve = ok; reject = fail })
    const device = {
        pushErrorScope() {}, popErrorScope: async () => null,
        createShaderModule: () => ({}), createBindGroupLayout: () => ({}), createBindGroup: () => ({}),
        createPipelineLayout: () => ({}), createBuffer: () => ({}), limits: {},
        createComputePipelineAsync: vi.fn(() => compile), createRenderPipelineAsync: vi.fn(() => compile),
    }
    const compute = () => createComputeModule({
        device, componentName: 'Test', helpers: null, lib: [], propSlots: [],
    } as unknown as ModuleContext, {label: 'step', segments: [], entry: '', resources: [], workgroup: [1, 1]})
    return {resolve, reject, device, compute}
}

afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
})

describe('input pipeline readiness', () => {
    it('waits for a raw compute pipeline without issuing a second compile', async () => {
        const {resolve, compute, device} = setup()
        const {result, pipelines} = collectComputePipelines(compute)
        expect(pipelines).toHaveLength(1)
        const ready = vi.fn()
        const compiled = pipelines[0].initAsync().then(ready)
        await Promise.resolve()
        expect(ready).not.toHaveBeenCalled()
        expect(result.ready()).toBe(false)
        resolve({})
        await compiled
        expect(result.ready()).toBe(true)
        expect(device.createComputePipelineAsync).toHaveBeenCalledTimes(1)
    })

    it('propagates a failed compile rather than reporting a successful first frame', async () => {
        const {reject, compute} = setup()
        vi.spyOn(console, 'error').mockImplementation(() => {})
        const {result, pipelines} = collectComputePipelines(compute)
        const pending = pipelines[0].initAsync()
        reject(new Error('bad kernel'))
        await expect(pending).rejects.toThrow('bad kernel')
        expect(result.ready()).toBe(false)
    })

    it('includes a grid rasterizer, not just its compute dependencies', async () => {
        const {device, resolve} = setup()
        const root = {createTexture: () => ({$usage: () => ({})})}
        const ctx = {
            device, root, params: {gpu: {root}}, source: () => ({}), canvas: () => ({width: 8, height: 8}),
            onCleanup() {}, onResize() {},
        } as unknown as InputBuildContext
        const {pipelines} = collectComputePipelines(() => rasterize({} as never)[BUILD_INPUT](ctx))
        expect(pipelines).toHaveLength(1)
        resolve({})
        await pipelines[0].initAsync()
        expect(device.createRenderPipelineAsync).toHaveBeenCalledTimes(1)
    })

    it('draws the far layer, and resolves four samples in a pass of its own', async () => {
        const {device, resolve} = setup()
        const root = {createTexture: () => ({$usage: () => ({})})}
        const ctx = {
            device, root, params: {gpu: {root}}, source: () => ({}), canvas: () => ({width: 8, height: 8}),
            onCleanup() {}, onResize() {},
        } as unknown as InputBuildContext
        vi.stubGlobal('GPUShaderStage', {COMPUTE: 4, VERTEX: 1, FRAGMENT: 2})
        const {pipelines} = collectComputePipelines(() => rasterize({} as never, {layer: 'far', samples: 4})[BUILD_INPUT](ctx))
        expect(pipelines).toHaveLength(2)
        resolve({})
        const made = (device.createRenderPipelineAsync as unknown as {mock: {calls: [GPURenderPipelineDescriptor][]}}).mock.calls.map(([d]) => d)
        expect(made[0]!.multisample).toEqual({count: 4})
        expect(made[0]!.depthStencil!.depthCompare).toBe('greater-equal')
        expect(made[1]!.depthStencil).toBeUndefined()
    })
})
