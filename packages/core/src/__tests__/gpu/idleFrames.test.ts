import {describe, it, expect, vi, beforeEach} from 'vitest'
import * as d from 'typegpu/data'
import {createPassManager, reuseScope, textureVersion, type FrameChangeSource} from '@coreroot/gpu/passManager'
import {createGaussianBlurCompute} from '@coreroot/gpu/kit/blur'
import {createUniformStore} from '@coreroot/gpu/uniformStore'
import {SHARED_SAMPLER_LAYOUT} from '@coreroot/gpu/composer'
import type {CompositionIR, FragmentSpec} from '@coreroot/gpu/composer'
import {asyncWriteCount, trackQueueWrites, uncounted, withFrameScope} from '@coreroot/gpu/queueWrites'
import {computeReuse} from '@coreroot/gpu/kit/reuse'
import {inputReuse} from '@coreroot/std/inputs/reuse'
import type {InputTexture} from '@coreroot/std/inputs/types'
import {applySpring} from '@coreroot/gpu/frame'
import {composeNodeTree} from '@coreroot/gpu/composer'
import type {GpuShaderDefinition} from '@coreroot/gpu/contract'
import DotGrid from '@coreroot/shaders/DotGrid/index'
import {buildRegistry, RootContainer} from './_patternHarness'

/**
 * Skipping GPU work that would draw the same pixels: the uniform store reports only real changes,
 * the pass manager skips passes whose inputs didn't change (and the whole frame when none
 * changed), queue writes outside the renderer's own count as new content, and pure computes
 * reuse their last result. GPU-free (mocked root / textures / dispatcher, as in passManager.test).
 */

let calls: string[] = []

function mockPipeline(label: string) {
    const p: {with: () => typeof p; withColorAttachment: (a: {view: {tag: string}}) => typeof p; draw: () => void} = {
        with: () => p,
        withColorAttachment: (a) => {
            ;(p as unknown as {_view: string})._view = a.view.tag
            return p
        },
        draw: () => calls.push(`draw:${label}`),
    }
    return p
}

function mockRoot() {
    return {
        createBindGroup: vi.fn(() => ({tag: 'bindGroup'})),
        createRenderPipeline: vi.fn((desc: {fragment: {label: string}}) => mockPipeline(desc.fragment.label)),
        unwrap: vi.fn(() => ({createView: () => ({tag: 'rttView'})})),
    } as never
}

function mockTextureManager() {
    return {
        samplers: {linearClamp: {}, nearestClamp: {}, linearRepeat: {}, nearestRepeat: {}},
        createRenderTexture: vi.fn(() => ({texture: {tag: 'tex'}, width: 1, height: 1, resize: vi.fn(() => false), destroy: vi.fn()})),
        createExternalTextureBinding: vi.fn(),
        textureCount: 0,
    }
}

function frag(label: string, reads: string[], uniformReads: string[]): FragmentSpec {
    return {
        body: '',
        externals: {},
        entry: {label} as never,
        reads,
        externalReads: [],
        usesSamplers: reads.length > 0,
        textureLayout: reads.length > 0 ? ({entries: reads} as never) : undefined,
        uniformReads,
    }
}

/** A child layer (n_0) rendered to a texture, read by a final pass that also reads n_1 and the image. */
function makeIR(overrides: Partial<CompositionIR> = {}): CompositionIR {
    return {
        computeSteps: [],
        rttPasses: [{textureKey: 'rtt_0', fragment: frag('child', ['media_0'], ['n_0'])}],
        finalPass: frag('final', ['rtt_0'], ['n_1', '_sys.viewportSize']),
        textures: [{key: 'rtt_0', kind: 'rtt'}, {key: 'media_0', kind: 'media', resource: {texture: {}}}],
        externalTextures: [],
        layouts: {uniforms: undefined, samplers: SHARED_SAMPLER_LAYOUT as never},
        onBeforeRender: [],
        onAfterRender: [],
        onResize: [],
        onCleanup: [],
        composedNodeIds: new Set(),
        ...overrides,
    }
}

const still = (members: string[] = [], mediaWritten = false, writesBefore = false): FrameChangeSource => ({
    writesBefore: () => writesBefore,
    read: () => ({force: false, members: new Set(members), mediaWritten}),
})

function setup(ir = makeIR(), media: Record<string, {texture: unknown}> = {media_0: {texture: {id: 'photo'}}}) {
    const dispatcher = {dispatch: vi.fn((steps: unknown[]) => calls.push(`compute:${steps.length}`))}
    const pm = createPassManager(mockRoot(), {textureManager: mockTextureManager() as never, dispatcher})
    pm.setComposition(ir, {tag: 'uniformBG'} as never, {width: 100, height: 80}, media)
    return {pm, dispatcher}
}

beforeEach(() => {
    calls = []
})

describe('uniform store — only real changes', () => {
    it('ignores a write of the same value, and of a value equal at f32', () => {
        const store = createUniformStore({createBuffer: vi.fn()} as never)
        const h = store.defineNode('a', [{name: 'speed', schema: d.f32, initial: 1}])
        store.takeChangedMembers()
        ;(h.speed as {value: unknown}).value = 1
        ;(h.speed as {value: unknown}).value = 1 + 1e-12
        expect([...store.takeChangedMembers()]).toEqual([])
        ;(h.speed as {value: unknown}).value = 2
        expect([...store.takeChangedMembers()]).toEqual(['n_a'])
        // Taken: forgotten until the next change
        expect([...store.takeChangedMembers()]).toEqual([])
    })

    it('reports system values per field, and vectors only when a component changes', () => {
        const store = createUniformStore({createBuffer: vi.fn()} as never)
        const sys = store.defineSystem()
        const pointer = sys.pointer as {value: unknown}
        pointer.value = [0.5, 0.5]
        expect([...store.takeChangedMembers()]).toEqual([])
        pointer.value = [0.25, 0.5]
        ;(sys.time as {value: unknown}).value = 3
        expect([...store.takeChangedMembers()].sort()).toEqual(['_sys.pointer', '_sys.time'])
    })

    it('compares integer fields as integers (f32 rounding would merge them above 2^24)', () => {
        const store = createUniformStore({createBuffer: vi.fn()} as never)
        const h = store.defineNode('a', [{name: 'seed', schema: d.u32, initial: 16777216}]).seed as {value: number}
        store.takeChangedMembers()
        h.value = 16777217
        expect([...store.takeChangedMembers()]).toEqual(['n_a'])
    })

    it('compares integer vector components and integer array elements as integers', () => {
        const store = createUniformStore({createBuffer: vi.fn()} as never)
        const node = store.defineNode('a', [
            {name: 'cell', schema: d.vec2i, initial: [16777216, 0]},
            {name: 'ids', schema: d.arrayOf(d.u32, 4), initial: [16777216, 0, 0, 0]},
        ]) as unknown as {cell: {value: unknown}; ids: {setElement(i: number, v: number): void}}
        store.takeChangedMembers()
        node.cell.value = [16777217, 0]
        expect([...store.takeChangedMembers()]).toEqual(['n_a'])
        node.ids.setElement(0, 16777217)
        expect([...store.takeChangedMembers()]).toEqual(['n_a'])
        // The same integer again is still free
        node.ids.setElement(0, 16777217)
        node.cell.value = [16777217, 0]
        expect([...store.takeChangedMembers()]).toEqual([])
    })

    it('keeps full precision in the mirror while the GPU value holds still', () => {
        const store = createUniformStore({createBuffer: vi.fn()} as never)
        const h = store.defineNode('a', [{name: 't', schema: d.f32, initial: 1000}]).t as {value: number}
        // Steps below f32 precision at 1000 don't change the GPU value, but they accumulate
        for (let i = 0; i < 10; i++) h.value = h.value + 1e-5
        expect(h.value).toBeCloseTo(1000.0001, 6)
        expect([...store.takeChangedMembers()]).toEqual(['n_a'])
    })
})

describe('passManager — skipping unchanged work', () => {
    it('draws everything first, then nothing while nothing changes (the canvas keeps its frame)', () => {
        const {pm} = setup()
        expect(pm.render({tag: 'canvas'}, {}, undefined, undefined, still())).toBe(true)
        expect(calls).toEqual(['draw:child', 'draw:final'])
        calls = []
        expect(pm.render({tag: 'canvas'}, {}, undefined, undefined, still())).toBe(false)
        expect(calls).toEqual([])
    })

    it('redraws only the final pass when a member only it reads changes', () => {
        const {pm} = setup()
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        calls = []
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still(['n_1', '_sys.time']))
        expect(calls).toEqual(['draw:final'])
    })

    it('redraws the child texture and everything that reads it when the child changes', () => {
        const {pm} = setup()
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        calls = []
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still(['n_0']))
        expect(calls).toEqual(['draw:child', 'draw:final'])
    })

    it('treats a swapped or written media texture as new content', () => {
        const media = {media_0: {texture: {id: 'placeholder'} as unknown}}
        const {pm} = setup(makeIR(), media)
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        calls = []
        media.media_0.texture = {id: 'loaded'}
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        expect(calls).toEqual(['draw:child', 'draw:final'])
        calls = []
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still([], true))
        expect(calls).toEqual(['draw:child', 'draw:final'])
    })

    it('redraws readers of a compute output when the compute dispatches, and skips it otherwise', () => {
        let work = true
        const ir = makeIR({
            computeSteps: [{nodeId: 'c', getComputeNodes: () => (work ? [(() => {}) as never] : []), outputKeys: ['compute_0']}],
            finalPass: frag('final', ['rtt_0', 'compute_0'], ['n_1']),
            textures: [{key: 'rtt_0', kind: 'rtt'}, {key: 'compute_0', kind: 'compute', resource: {texture: {}}}],
        })
        const {pm} = setup(ir, {compute_0: {texture: {}}})
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        calls = []
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        expect(calls).toEqual(['compute:1', 'draw:final'])
        calls = []
        work = false
        expect(pm.render({tag: 'canvas'}, {}, undefined, undefined, still())).toBe(false)
        expect(calls).toEqual([])
    })

    it('redraws everything when a compute writes a storage buffer (passes do not list it)', () => {
        const ir = makeIR({computeSteps: [{nodeId: 'c', getComputeNodes: () => [(() => {}) as never], writesBuffers: true}]})
        const {pm} = setup(ir)
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        calls = []
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        expect(calls).toEqual(['compute:1', 'draw:child', 'draw:final'])
    })

    it('draws everything when forced, without changes, and for a spec with unknown reads', () => {
        const {pm} = setup()
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        calls = []
        pm.render({tag: 'canvas'}, {}, undefined, undefined, {writesBefore: () => false, read: () => ({force: true, members: new Set(), mediaWritten: false})})
        expect(calls).toEqual(['draw:child', 'draw:final'])
        calls = []
        pm.render({tag: 'canvas'}, {})
        expect(calls).toEqual(['draw:child', 'draw:final'])

        const unknown = makeIR({finalPass: {...frag('final', ['rtt_0'], []), uniformReads: undefined}})
        const second = setup(unknown).pm
        second.render({tag: 'canvas'}, {}, undefined, undefined, still())
        calls = []
        second.render({tag: 'canvas'}, {}, undefined, undefined, still(['n_9']))
        expect(calls).toEqual(['draw:final'])
    })

    it('redraws every pass after a queue write it can\'t attribute (a buffer a fragment reads)', () => {
        const ir = makeIR({rttPasses: [{textureKey: 'rtt_0', fragment: frag('child', [], ['n_0'])}], textures: [{key: 'rtt_0', kind: 'rtt'}]})
        const {pm} = setup(ir, {})
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        calls = []
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still([], false, true))
        expect(calls).toEqual(['draw:child', 'draw:final'])
        calls = []
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still([], true))
        expect(calls).toEqual(['draw:child', 'draw:final'])
    })

    it('shows a compute this frame\'s image upload before it runs', () => {
        const seen: number[] = []
        const ir = makeIR({computeSteps: [{nodeId: 'c', getComputeNodes: () => (seen.push(textureVersion('media_0')), null)}]})
        const {pm} = setup(ir)
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still([], false, true))
        expect(seen[1]).toBeGreaterThan(seen[0]!)
    })

    it('forgets a guard\'s recorded run when its compute throws, so the next frame runs it', () => {
        const reuse = computeReuse()
        let fail = true
        let ran = 0
        const ir = makeIR({computeSteps: [{nodeId: 'c', getComputeNodes: () => {
            if (reuse.same([{key: 'media_0'}], 1)) return []
            if (fail) throw new Error('collect failed')
            ran++
            return [(() => {}) as never]
        }}]})
        const {pm} = setup(ir)
        expect(() => pm.render({tag: 'canvas'}, {}, undefined, undefined, still())).toThrow('collect failed')
        fail = false
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        expect(ran).toBe(1)
    })

    it('forgets a guard\'s run when a part of the compute fails and the compute carries on', () => {
        // A std input graph reports a failing input and keeps the others: the failed one must run
        // again next frame even though the error never reaches the pass manager
        const reuse = computeReuse()
        let fail = true
        let ran = 0
        const ir = makeIR({computeSteps: [{nodeId: 'c', getComputeNodes: () => {
            try {
                return reuseScope(() => {
                    if (reuse.same([{key: 'media_0'}], 1)) return []
                    if (fail) throw new Error('input failed')
                    ran++
                    return [(() => {}) as never]
                })
            } catch {
                return []
            }
        }}]})
        const {pm} = setup(ir)
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        fail = false
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        expect(ran).toBe(1)
    })

    it('redraws everything after a frame that threw before submitting', () => {
        let fail = false
        const ir = makeIR({computeSteps: [{nodeId: 'c', getComputeNodes: () => {
            if (fail) throw new Error('frame failed')
            return null
        }}]})
        const {pm} = setup(ir)
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        fail = true
        expect(() => pm.render({tag: 'canvas'}, {}, undefined, undefined, still(['n_0']))).toThrow('frame failed')
        fail = false
        calls = []
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        expect(calls).toEqual(['draw:child', 'draw:final'])
    })

    it('exposes texture versions to compute hooks while it renders, and NaN outside', () => {
        const seen: number[] = []
        const ir = makeIR({computeSteps: [{nodeId: 'c', getComputeNodes: () => (seen.push(textureVersion('rtt_0')), null)}]})
        const {pm} = setup(ir)
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still(['n_0']))
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        // Compute runs before the passes: it sees last frame's child (drawn on frames 1 and 3)
        expect(seen).toEqual([0, 1, 1, 2])
        expect(textureVersion('rtt_0')).toBeNaN()
    })
})

describe('queue write tracking', () => {
    function mockDevice() {
        return {queue: {writeBuffer: vi.fn(), writeTexture: vi.fn(), copyExternalImageToTexture: vi.fn()}}
    }

    it('counts writes outside a frame for the device, inside a frame for its scope, and never uncounted ones', () => {
        const device = mockDevice()
        trackQueueWrites(device)
        trackQueueWrites(device) // once per device
        device.queue.writeTexture({}, new Uint8Array(4))
        expect(asyncWriteCount(device)).toBe(1)
        const scope = {writes: 0}
        withFrameScope(scope, () => {
            device.queue.copyExternalImageToTexture({}, {})
            uncounted(() => device.queue.writeTexture({}, new Uint8Array(4)))
        })
        expect(scope.writes).toBe(1)
        expect(asyncWriteCount(device)).toBe(1)
    })

    it('does not count a buffer write of the same bytes as the last one at that place', () => {
        const device = mockDevice()
        const original = device.queue.writeBuffer
        trackQueueWrites(device)
        const buffer = {}
        device.queue.writeBuffer(buffer, 0, new Float32Array([1, 2]))
        device.queue.writeBuffer(buffer, 0, new Float32Array([1, 2]))
        expect(asyncWriteCount(device)).toBe(1)
        // An uncounted write still updates what the buffer holds
        uncounted(() => device.queue.writeBuffer(buffer, 0, new Float32Array([3, 4])))
        device.queue.writeBuffer(buffer, 0, new Float32Array([1, 2]))
        expect(asyncWriteCount(device)).toBe(2)
        // Every write still reaches the GPU
        expect(original).toHaveBeenCalledTimes(4)
    })
})

describe('queue write tracking — overlapping and storage writes', () => {
    it('counts restoring bytes that another write changed in between', () => {
        const device = {queue: {writeBuffer: vi.fn(), writeTexture: vi.fn(), copyExternalImageToTexture: vi.fn()}}
        trackQueueWrites(device)
        const buffer = {}
        device.queue.writeBuffer(buffer, 0, new Float32Array([1, 2]))
        uncounted(() => device.queue.writeBuffer(buffer, 4, new Float32Array([3])))
        device.queue.writeBuffer(buffer, 0, new Float32Array([1, 2]))
        expect(asyncWriteCount(device)).toBe(2)
    })

    it('always counts writes to a storage buffer (a compute may have changed it)', () => {
        const device = {queue: {writeBuffer: vi.fn(), writeTexture: vi.fn(), copyExternalImageToTexture: vi.fn()}}
        trackQueueWrites(device)
        const buffer = {usage: 0x80 | 0x8}
        device.queue.writeBuffer(buffer, 0, new Float32Array([1]))
        device.queue.writeBuffer(buffer, 0, new Float32Array([1]))
        expect(asyncWriteCount(device)).toBe(2)
    })
})

describe('reuse — pure computes skip unchanged inputs', () => {
    it('computeReuse matches only the same texture versions and values, inside a render', () => {
        const reuse = computeReuse()
        // Outside a render there are no versions: never reuse
        expect(reuse.same([{key: 'rtt_0'}], 5)).toBe(false)
        expect(reuse.same([{key: 'rtt_0'}], 5)).toBe(false)

        const results: boolean[] = []
        const ir = makeIR({computeSteps: [{nodeId: 'c', getComputeNodes: () => (results.push(reuse.same([{key: 'rtt_0'}], 5)), null)}]})
        const {pm} = setup(ir)
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        reuse.reset()
        pm.render({tag: 'canvas'}, {}, undefined, undefined, still())
        // Frame 2 sees the child drawn on frame 1; frame 3 matches; a reset runs again
        expect(results).toEqual([false, false, true, false])
    })

    it('inputReuse needs a version, and a swapped texture always runs', () => {
        const reuse = inputReuse()
        let version: number | undefined = 1
        let texture: unknown = {}
        const source = {current: () => texture, version: () => version} as unknown as InputTexture
        expect(reuse.same(source, [8])).toBe(false)
        expect(reuse.same(source, [8])).toBe(true)
        expect(reuse.same(source, [9])).toBe(false)
        texture = {}
        expect(reuse.same(source, [9])).toBe(false)
        version = undefined
        expect(reuse.same(source, [9])).toBe(false)
        expect(reuse.same(source, [9])).toBe(false)
    })
})

describe('applySpring settles', () => {
    it('does not settle while passing the target fast enough to overshoot', () => {
        // Near the target but moving: a soft, bouncy spring would still swing past it
        const [pos, vel] = applySpring(0.99995, 0.005, 1, 1, 1, 1 / 60)
        expect(vel).not.toBe(0)
        expect(pos).not.toBe(1)
    })

    it('lands exactly on the target once it is within the settle band', () => {
        let pos = 0
        let vel = 0
        let frames = 0
        while ((pos !== 1 || vel !== 0) && frames < 2000) {
            ;[pos, vel] = applySpring(pos, vel, 1, 0.5, 0, 1 / 60)
            frames++
        }
        expect(pos).toBe(1)
        expect(vel).toBe(0)
        expect(frames).toBeLessThan(600)
    })
})

describe('clockGates — a still layer stops reading the global clock', () => {
    function finalPass(def: GpuShaderDefinition) {
        const {registry} = buildRegistry([
            {id: 'root', def: RootContainer, parentId: null},
            {id: 'a', def, parentId: 'root', metadata: {renderOrder: 0}},
        ])
        return composeNodeTree(registry).finalPass
    }

    it('reads the layer\'s held clock instead of _sys.time when the definition gates it', () => {
        const pass = finalPass(DotGrid as GpuShaderDefinition)
        expect(pass.body).toMatch(/n_a\._clock/)
        expect(pass.uniformReads).not.toContain('_sys.time')
    })

    it('falls back to _sys.time for the same paint without gates', () => {
        const pass = finalPass({...(DotGrid as GpuShaderDefinition), clockGates: undefined})
        expect(pass.body).not.toMatch(/_clock/)
        expect(pass.uniformReads).toContain('_sys.time')
    })
})

describe('createGaussianBlurCompute — a failed radius write is retried', () => {
    it('writes the weights again when the last write for that radius threw', () => {
        let failNext = false
        const write = vi.fn(() => {
            if (failNext) {
                failNext = false
                throw new Error('write failed')
            }
        })
        const usable = () => {
            const o = {$usage: () => o, write, destroy: vi.fn(), buffer: {}}
            return o
        }
        const pipeline = {with: () => pipeline, dispatchThreads: vi.fn()}
        const root = {
            createTexture: vi.fn(usable),
            createBuffer: vi.fn(usable),
            createUniform: vi.fn(usable),
            createBindGroup: vi.fn(() => ({})),
            createSampler: vi.fn(() => ({})),
            createGuardedComputePipeline: vi.fn(() => pipeline),
        }
        const blur = createGaussianBlurCompute(root as never, null, 1920, 1080, () => {})
        failNext = true
        expect(() => blur.updateRadius(10)).toThrow('write failed')
        const before = write.mock.calls.length
        blur.updateRadius(10)
        expect(write.mock.calls.length).toBeGreaterThan(before)
    })
})
