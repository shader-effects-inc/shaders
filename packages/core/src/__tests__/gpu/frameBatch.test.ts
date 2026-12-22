import {describe, it, expect, beforeAll, afterAll} from 'vitest'
import {common} from 'typegpu'
import {tgpu, d} from '@coreroot/gpu/kit'
import {
    beginFrameBatch,
    deviceErrorEpoch,
    endFrameBatch,
    flushFrameBatch,
    frameBatchEncoder,
    frameBatchOpen,
    noteBatchRead,
    readInBatch,
} from '@coreroot/gpu/frameEncoder'
import {trackQueueWrites, uncounted, withFrameScope, writeBufferDirect} from '@coreroot/gpu/queueWrites'
import {createGuardedCompute} from '@coreroot/gpu/compute'
import {resolveRawPipeline} from '@coreroot/gpu/rawPipeline'
import {ownedBufferWriter} from '@coreroot/std/inputs/common'

/**
 * One command encoder and one submit per frame. A frame's compute dispatches and render passes
 * are recorded into a shared encoder, and whatever was recorded is submitted before any queue
 * write or foreign submit, so the GPU sees every operation in the order the frame made it.
 * GPU-free: a fake device that logs what reaches it, with a real TypeGPU root on top where the
 * engine reads TypeGPU's own records (so a TypeGPU release that moves them fails here).
 */

// TypeGPU reads the WebGPU usage flags off the global when it creates a buffer
const WEBGPU_GLOBALS: Record<string, Record<string, number>> = {
    GPUBufferUsage: {MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512},
    GPUShaderStage: {VERTEX: 1, FRAGMENT: 2, COMPUTE: 4},
    GPUMapMode: {READ: 1, WRITE: 2},
}
const savedGlobals: Record<string, unknown> = {}
beforeAll(() => {
    for (const [name, value] of Object.entries(WEBGPU_GLOBALS)) {
        savedGlobals[name] = (globalThis as Record<string, unknown>)[name]
        if (savedGlobals[name] === undefined) (globalThis as Record<string, unknown>)[name] = value
    }
})
afterAll(() => {
    for (const name of Object.keys(WEBGPU_GLOBALS)) {
        if (savedGlobals[name] === undefined) delete (globalThis as Record<string, unknown>)[name]
    }
})

/** A device that logs, in order, everything that reaches the GPU through it. */
function fakeDevice() {
    const log: string[] = []
    let made = 0
    const tagged = (kind: string): {tag: string} => ({tag: `${kind}#${++made}`})
    const listeners: Record<string, (() => void)[]> = {}
    const device = {
        log,
        features: new Set<string>(),
        limits: {maxUniformBufferBindingSize: 65536, maxComputeWorkgroupsPerDimension: 65535},
        addEventListener(type: string, listener: () => void): void {
            ;(listeners[type] ??= []).push(listener)
        },
        fire(type: string): void {
            for (const listener of listeners[type] ?? []) listener()
        },
        createBuffer(desc: {size: number; usage: number; mappedAtCreation?: boolean}) {
            const bytes = new ArrayBuffer(desc.size)
            return {...tagged('buffer'), size: desc.size, usage: desc.usage, getMappedRange: () => bytes, unmap() {}, destroy() {}}
        },
        createShaderModule: () => tagged('module'),
        createBindGroupLayout: () => tagged('bindGroupLayout'),
        createPipelineLayout: () => tagged('pipelineLayout'),
        createBindGroup: () => tagged('bindGroup'),
        createComputePipeline: () => tagged('computePipeline'),
        createRenderPipeline: () => tagged('renderPipeline'),
        createCommandEncoder() {
            const id = ++made
            log.push(`encoder#${id}`)
            return {
                beginComputePass() {
                    log.push(`encoder#${id}.computePass`)
                    return {
                        setPipeline: (p: {tag: string}) => log.push(`setPipeline(${p.tag.split('#')[0]})`),
                        setBindGroup: (index: number, g: {tag: string}) => log.push(`setBindGroup(${index},${g.tag.split('#')[0]})`),
                        dispatchWorkgroups: (...n: number[]) => log.push(`dispatch(${n.join(',')})`),
                        end: () => log.push('end'),
                    }
                },
                finish: () => ({tag: `commands#${id}`}),
            }
        },
        queue: {
            submit: (buffers: {tag: string}[]) => log.push(`submit(${buffers.map((b) => b.tag).join(',')})`),
            writeBuffer: (buffer: {tag: string}) => log.push(`writeBuffer(${buffer.tag.split('#')[0]})`),
            writeTexture: () => log.push('writeTexture'),
            copyExternalImageToTexture: () => log.push('copyExternalImageToTexture'),
        },
    }
    return device
}
type FakeDevice = ReturnType<typeof fakeDevice>
const asDevice = (device: FakeDevice): GPUDevice => device as unknown as GPUDevice

describe('frame batch — one encoder, one submit', () => {
    it('hands out no encoder outside a frame, and one shared encoder inside it', () => {
        const device = fakeDevice()
        trackQueueWrites(device)
        expect(frameBatchOpen(device)).toBe(false)
        expect(frameBatchEncoder(device)).toBeNull()
        expect(beginFrameBatch(device)).toBe(true)
        expect(frameBatchOpen(device)).toBe(true)
        // Nothing is made until something records
        expect(device.log).toEqual([])
        const encoder = frameBatchEncoder(device)
        expect(frameBatchEncoder(device)).toBe(encoder)
        endFrameBatch(device)
        expect(device.log).toEqual(['encoder#1', 'submit(commands#1)'])
        expect(frameBatchOpen(device)).toBe(false)
    })

    it('submits nothing for a frame that recorded nothing', () => {
        const device = fakeDevice()
        trackQueueWrites(device)
        beginFrameBatch(device)
        endFrameBatch(device)
        expect(device.log).toEqual([])
    })

    it('nests: the outermost frame submits', () => {
        const device = fakeDevice()
        trackQueueWrites(device)
        beginFrameBatch(device)
        beginFrameBatch(device)
        frameBatchEncoder(device)
        endFrameBatch(device)
        expect(device.log).toEqual(['encoder#1'])
        endFrameBatch(device)
        expect(device.log).toEqual(['encoder#1', 'submit(commands#1)'])
    })

    it('does not batch on a device whose queue was never wrapped, or that cannot make an encoder', () => {
        expect(beginFrameBatch(fakeDevice())).toBe(false)
        const noEncoder = {queue: {submit() {}, writeBuffer() {}}}
        trackQueueWrites(noEncoder)
        expect(beginFrameBatch(noEncoder)).toBe(false)
        expect(beginFrameBatch(null)).toBe(false)
    })
})

describe('frame batch — order is kept around queue writes and foreign submits', () => {
    it('submits what was recorded before a queue write goes out, then records into a new encoder', () => {
        const device = fakeDevice()
        trackQueueWrites(device)
        beginFrameBatch(device)
        frameBatchEncoder(device)
        device.queue.writeTexture()
        // A second recording after the write gets its own encoder
        frameBatchEncoder(device)
        endFrameBatch(device)
        expect(device.log).toEqual(['encoder#1', 'submit(commands#1)', 'writeTexture', 'encoder#2', 'submit(commands#2)'])
    })

    it('does the same for uncounted writes and for writes made in a frame scope', () => {
        const device = fakeDevice()
        trackQueueWrites(device)
        const buffer = device.createBuffer({size: 16, usage: 64})
        beginFrameBatch(device)
        frameBatchEncoder(device)
        uncounted(() => device.queue.writeBuffer(buffer))
        frameBatchEncoder(device)
        withFrameScope({writes: 0}, () => device.queue.copyExternalImageToTexture())
        endFrameBatch(device)
        expect(device.log).toEqual(['encoder#2', 'submit(commands#2)', 'writeBuffer(buffer)', 'encoder#3', 'submit(commands#3)', 'copyExternalImageToTexture'])
    })

    it('submits what was recorded before a submit made by someone else', () => {
        const device = fakeDevice()
        trackQueueWrites(device)
        beginFrameBatch(device)
        frameBatchEncoder(device)
        device.queue.submit([{tag: 'theirs'}])
        endFrameBatch(device)
        expect(device.log).toEqual(['encoder#1', 'submit(commands#1)', 'submit(theirs)'])
    })

    it('flushFrameBatch submits what is recorded and leaves the frame open', () => {
        const device = fakeDevice()
        trackQueueWrites(device)
        beginFrameBatch(device)
        frameBatchEncoder(device)
        flushFrameBatch(device)
        expect(device.log).toEqual(['encoder#1', 'submit(commands#1)'])
        expect(frameBatchOpen(device)).toBe(true)
        endFrameBatch(device)
        expect(device.log.length).toBe(2)
    })
})

describe('writeBufferDirect — an owner-only buffer', () => {
    it('lands after what was recorded by default, and leaves the encoder open when told nothing recorded reads it', () => {
        const device = fakeDevice()
        trackQueueWrites(device)
        const buffer = device.createBuffer({size: 16, usage: 64})
        const data = new Float32Array(4)
        beginFrameBatch(device)
        frameBatchEncoder(device)
        writeBufferDirect(asDevice(device), buffer as never, 0, data, 0, 4, false)
        expect(device.log).toEqual(['encoder#2', 'writeBuffer(buffer)'])
        writeBufferDirect(asDevice(device), buffer as never, 0, data, 0, 4)
        expect(device.log).toEqual(['encoder#2', 'writeBuffer(buffer)', 'submit(commands#2)', 'writeBuffer(buffer)'])
        endFrameBatch(device)
    })

    it('counts for no frame scope', () => {
        const device = fakeDevice()
        trackQueueWrites(device)
        const buffer = device.createBuffer({size: 16, usage: 64})
        const scope = {writes: 0}
        withFrameScope(scope, () => writeBufferDirect(asDevice(device), buffer as never, 0, new Float32Array(4), 0, 4))
        expect(scope.writes).toBe(0)
    })

    it('falls back to the queue on a device that was never wrapped', () => {
        const device = fakeDevice()
        const buffer = device.createBuffer({size: 16, usage: 64})
        writeBufferDirect(asDevice(device), buffer as never, 0, new Float32Array(4), 0, 4)
        expect(device.log).toEqual(['writeBuffer(buffer)'])
    })
})

describe('batch reads — whether a write has to wait for recorded commands', () => {
    it('knows a buffer was read by commands still unsubmitted, and forgets once they are submitted', () => {
        const device = fakeDevice()
        trackQueueWrites(device)
        const buffer = {}
        expect(readInBatch(device, buffer)).toBe(false)
        beginFrameBatch(device)
        frameBatchEncoder(device)
        expect(readInBatch(device, buffer)).toBe(false)
        noteBatchRead(device, buffer)
        expect(readInBatch(device, buffer)).toBe(true)
        expect(readInBatch(device, {})).toBe(false)
        flushFrameBatch(device)
        expect(readInBatch(device, buffer)).toBe(false)
        // A new encoder in the same frame starts clean
        frameBatchEncoder(device)
        expect(readInBatch(device, buffer)).toBe(false)
        endFrameBatch(device)
    })
})

describe('ownedBufferWriter — an input writing its own arguments', () => {
    it('writes once, then only when the values change', () => {
        const device = fakeDevice()
        trackQueueWrites(device)
        const buffer = device.createBuffer({size: 16, usage: 64})
        const data = new Float32Array([1, 2, 3, 4])
        const send = ownedBufferWriter(asDevice(device), buffer as never, data)
        send()
        send()
        expect(device.log).toEqual(['writeBuffer(buffer)'])
        data[2] = 5
        send()
        expect(device.log.length).toBe(2)
        // Compared as bits: -0 is not 0
        data[2] = 0
        send()
        data[2] = -0
        send()
        expect(device.log.length).toBe(4)
    })

    it('keeps the frame encoder open unless what it recorded reads the buffer', () => {
        const device = fakeDevice()
        trackQueueWrites(device)
        const buffer = device.createBuffer({size: 16, usage: 64})
        const data = new Float32Array([1, 2, 3, 4])
        const send = ownedBufferWriter(asDevice(device), buffer as never, data)
        beginFrameBatch(device)
        frameBatchEncoder(device)
        send()
        // Nothing recorded read it: the write goes straight out and the encoder stays open
        expect(device.log).toEqual(['encoder#2', 'writeBuffer(buffer)'])
        // A dispatch that reads it is recorded; the next change must land after that dispatch
        noteBatchRead(device, buffer)
        data[0] = 9
        send()
        expect(device.log).toEqual(['encoder#2', 'writeBuffer(buffer)', 'submit(commands#2)', 'writeBuffer(buffer)'])
        endFrameBatch(device)
    })

    it('goes through the counted queue write when asked to (a write made while steps are collected)', () => {
        const device = fakeDevice()
        trackQueueWrites(device)
        const buffer = device.createBuffer({size: 16, usage: 64})
        const data = new Uint32Array([1, 2, 3, 4])
        const send = ownedBufferWriter(asDevice(device), buffer as never, data, true)
        const scope = {writes: 0}
        withFrameScope(scope, () => {
            send()
            send()
            data[1] = 7
            send()
        })
        expect(scope.writes).toBe(2)
    })
})

describe('deviceErrorEpoch — moves when the device reports an uncaptured error', () => {
    it('counts uncaptured errors from the first time it is asked', () => {
        const device = fakeDevice()
        expect(deviceErrorEpoch(device)).toBe(0)
        device.fire('uncapturederror')
        device.fire('uncapturederror')
        expect(deviceErrorEpoch(device)).toBe(2)
        expect(deviceErrorEpoch(null)).toBe(0)
    })
})

describe('guarded compute — recorded onto the frame encoder from TypeGPU\'s own records', () => {
    const layout = tgpu.bindGroupLayout({params: {uniform: d.vec4f}})
    const kernel = (x: number, y: number): void => {
        'use gpu'
        const p = layout.$.params
        const sum = p.x + d.f32(x) + d.f32(y)
        if (sum < 0) return
    }

    function setup() {
        const device = fakeDevice()
        trackQueueWrites(device)
        const root = tgpu.initFromDevice({device: asDevice(device)})
        const params = root.createBuffer(d.vec4f).$usage('uniform')
        const group = root.createBindGroup(layout, {params})
        const pass = createGuardedCompute(root, kernel as never, {size: [20, 12], bindGroup: group})
        return {device, pass}
    }

    it('records the dispatch into the shared encoder and submits it once, with the frame', () => {
        const {device, pass} = setup()
        device.log.length = 0
        beginFrameBatch(device)
        pass.dispatch()
        // Everything up to here that reached the queue was a write (the size uniform, the
        // first time): no submit until the frame ends
        expect(device.log.filter((l) => l.startsWith('submit'))).toEqual([])
        pass.dispatch()
        endFrameBatch(device)
        const submits = device.log.filter((l) => l.startsWith('submit'))
        expect(submits.length).toBe(1)
        // Both dispatches are in the encoder that was submitted
        const passes = device.log.filter((l) => l.endsWith('.computePass'))
        expect(passes.length).toBe(2)
        expect(passes[0]).toBe(passes[1])
        expect(submits[0]).toBe(`submit(commands#${passes[0].slice('encoder#'.length).split('.')[0]})`)
        // Each pass: the pipeline TypeGPU built, its bind groups, and the groups for 20×12 threads
        const first = device.log.slice(device.log.indexOf(passes[0]) + 1, device.log.indexOf('end'))
        expect(first[0]).toBe('setPipeline(computePipeline)')
        expect(first.filter((l) => l.startsWith('setBindGroup')).length).toBeGreaterThanOrEqual(2)
        const dispatch = first[first.length - 1]
        expect(dispatch).toMatch(/^dispatch\(\d+,\d+,1\)$/)
        const [gx, gy] = dispatch.slice('dispatch('.length, -1).split(',').map(Number)
        // ceil(threads / workgroup size) on each axis, whatever workgroup size TypeGPU chose
        expect(gx).toBeGreaterThanOrEqual(1)
        expect(gx).toBeLessThanOrEqual(20)
        expect(gy).toBeGreaterThanOrEqual(1)
        expect(gy).toBeLessThanOrEqual(12)
    })

    it('goes through TypeGPU outside a frame (a submit of its own)', () => {
        const {device, pass} = setup()
        device.log.length = 0
        pass.dispatch()
        expect(device.log.filter((l) => l.startsWith('submit')).length).toBe(1)
    })

    it('dispatchAtLeast runs one kernel at several sizes in a frame with one write of the guard\'s size', () => {
        const {device, pass} = setup()
        device.log.length = 0
        beginFrameBatch(device)
        // A blur's levels, largest first, then the largest again: the guard is set once, for the
        // largest, and every later dispatch stays in the same encoder
        pass.dispatchAtLeast(64, 40)
        const afterFirst = device.log.filter((l) => l.startsWith('writeBuffer')).length
        pass.dispatchAtLeast(32, 20)
        pass.dispatchAtLeast(16, 10)
        pass.dispatchAtLeast(64, 40)
        endFrameBatch(device)
        expect(afterFirst).toBe(1)
        expect(device.log.filter((l) => l.startsWith('writeBuffer')).length).toBe(1)
        const passes = device.log.filter((l) => l.endsWith('.computePass'))
        expect(passes.length).toBe(4)
        // The three after the size was written share an encoder and go out in one submit
        expect(new Set(passes.slice(1)).size).toBe(1)
        // Each covers its threads: a smaller level is fewer groups, never more
        const groups = device.log.filter((l) => l.startsWith('dispatch(')).map((l) => l.slice('dispatch('.length, -1).split(',').map(Number))
        expect(groups.length).toBe(4)
        expect(groups[0]).toEqual(groups[3])
        for (const [i, [w, h]] of [[64, 40], [32, 20], [16, 10], [64, 40]].entries()) {
            // ceil(threads / workgroup size), whatever workgroup size TypeGPU chose
            const wgx = Math.ceil(64 / groups[0][0])
            const wgy = Math.ceil(40 / groups[0][1])
            expect(groups[i][0] * wgx).toBeGreaterThanOrEqual(w)
            expect(groups[i][1] * wgy).toBeGreaterThanOrEqual(h)
        }
        expect(groups[1][0]).toBeLessThanOrEqual(groups[0][0])
        expect(groups[2][0]).toBeLessThanOrEqual(groups[1][0])
    })

    it('dispatchAtLeast grows the guard when a larger size comes later', () => {
        const {device, pass} = setup()
        device.log.length = 0
        beginFrameBatch(device)
        pass.dispatchAtLeast(16, 10)
        pass.dispatchAtLeast(64, 40)
        pass.dispatchAtLeast(16, 10)
        endFrameBatch(device)
        expect(device.log.filter((l) => l.startsWith('writeBuffer')).length).toBe(2)
    })

    it('dispatchAtLeast goes through TypeGPU outside a frame', () => {
        const {device, pass} = setup()
        device.log.length = 0
        pass.dispatchAtLeast(16, 10)
        expect(device.log.filter((l) => l.startsWith('submit')).length).toBe(1)
    })
})

describe('raw pipeline replay — a render pass read from TypeGPU\'s own records', () => {
    const uniforms = tgpu.bindGroupLayout({params: {uniform: d.vec4f}}).$idx(0)
    const extras = tgpu.bindGroupLayout({tint: {uniform: d.vec4f}}).$idx(1)
    const fragment = tgpu.fragmentFn({in: {uv: d.vec2f}, out: d.vec4f})((input) => {
        'use gpu'
        return uniforms.$.params.add(extras.$.tint).mul(input.uv.x)
    })

    function setup() {
        const device = fakeDevice()
        trackQueueWrites(device)
        const root = tgpu.initFromDevice({device: asDevice(device)})
        // Built the way the pass manager builds a pass
        const pipeline = root.createRenderPipeline({vertex: common.fullScreenTriangle, fragment, targets: {format: 'rgba8unorm'}} as never)
        const a = root.createBindGroup(uniforms, {params: root.createBuffer(d.vec4f).$usage('uniform')})
        const b = root.createBindGroup(extras, {tint: root.createBuffer(d.vec4f).$usage('uniform')})
        return {root, pipeline, a, b}
    }

    it('gives the GPU pipeline and each bind group at its slot', () => {
        const {root, pipeline, a, b} = setup()
        const parts = resolveRawPipeline<{tag: string}>(root, pipeline.with(a).with(b))
        expect(parts).not.toBeNull()
        expect(parts!.pipeline.tag).toMatch(/^renderPipeline#/)
        expect(parts!.groups.map((g) => g.index)).toEqual([0, 1])
        expect(parts!.groups.map((g) => (g.group as unknown as {tag: string}).tag.split('#')[0])).toEqual(['bindGroup', 'bindGroup'])
        expect(parts!.groups[0].group).toBe(root.unwrap(a))
        expect(parts!.groups[1].group).toBe(root.unwrap(b))
    })

    it('leaves a per-draw group to the caller and says which slot it takes', () => {
        const {root, pipeline, a} = setup()
        const parts = resolveRawPipeline(root, pipeline.with(a), [extras])
        expect(parts).not.toBeNull()
        expect(parts!.groups.map((g) => g.index)).toEqual([0])
        expect(parts!.dynamicIndex).toEqual([1])
    })

    it('is null when a group is missing (the pass then draws through TypeGPU, which reports it)', () => {
        const {root, pipeline, a} = setup()
        expect(resolveRawPipeline(root, pipeline.with(a))).toBeNull()
    })

    it('is null for anything that is not a TypeGPU pipeline', () => {
        const {root} = setup()
        expect(resolveRawPipeline(root, {})).toBeNull()
        expect(resolveRawPipeline(root, null)).toBeNull()
        expect(resolveRawPipeline(root, {with: () => ({})})).toBeNull()
    })
})
