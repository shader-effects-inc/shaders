import {describe, it, expect, vi, beforeEach, afterEach} from 'vitest'
import {createFrameLoop} from '@coreroot/gpu/frame'
import {createPassManager, type FrameChangeSource} from '@coreroot/gpu/passManager'
import {SHARED_SAMPLER_LAYOUT} from '@coreroot/gpu/composer'
import type {CompositionIR, FragmentSpec} from '@coreroot/gpu/composer'
import {onAsyncWrite, trackQueueWrites, uncounted, withFrameScope} from '@coreroot/gpu/queueWrites'
import {PerformanceTracker} from '@coreroot/performanceTracker'

/**
 * A renderer whose frames have nothing to do stops asking the browser for frames (the loop
 * parks), and starts again when something changes. The pieces: the frame loop's park and wake,
 * the pass manager saying whether a frame had any GPU work, the listener for queue writes made
 * between frames, and the FPS readout leaving the time parked out of its frame intervals.
 * GPU-free.
 */

describe('createFrameLoop — park and wake', () => {
    let scheduled: (FrameRequestCallback | null)[] = []
    let ticks = 0
    /** Run the frame the loop asked for (there must be exactly one pending). */
    const frame = (time = 0): void => {
        const pending = scheduled.map((cb, i) => (cb ? i : -1)).filter((i) => i >= 0)
        expect(pending.length).toBe(1)
        const cb = scheduled[pending[0]]!
        scheduled[pending[0]] = null
        cb(time)
    }
    const pendingFrames = (): number => scheduled.filter(Boolean).length

    beforeEach(() => {
        scheduled = []
        ticks = 0
        vi.useFakeTimers()
        vi.spyOn(globalThis, 'requestAnimationFrame').mockImplementation((cb) => {
            scheduled.push(cb)
            return scheduled.length
        })
        vi.spyOn(globalThis, 'cancelAnimationFrame').mockImplementation((id) => {
            scheduled[id - 1] = null
        })
    })
    afterEach(() => {
        vi.restoreAllMocks()
        vi.useRealTimers()
    })

    it('asks for no frame while parked, and still counts as running', () => {
        const loop = createFrameLoop(() => ticks++)
        loop.start()
        frame()
        expect(pendingFrames()).toBe(1)
        loop.park(250)
        expect(loop.parked).toBe(true)
        expect(loop.running).toBe(true)
        // The frame it had asked for is withdrawn
        expect(pendingFrames()).toBe(0)
        vi.advanceTimersByTime(249)
        expect(pendingFrames()).toBe(0)
        expect(ticks).toBe(1)
    })

    it('ticks once when the park runs out, then carries on unless parked again', () => {
        const loop = createFrameLoop(() => ticks++)
        loop.start()
        frame()
        loop.park(250)
        vi.advanceTimersByTime(250)
        expect(loop.parked).toBe(false)
        frame()
        expect(ticks).toBe(2)
        // Not parked again by the tick: the loop is back to a frame per frame
        expect(pendingFrames()).toBe(1)
    })

    it('stays parked when the tick itself parks (a frame that still has nothing to do)', () => {
        const loop = createFrameLoop(() => {
            ticks++
            loop.park(250)
        })
        loop.start()
        frame()
        expect(loop.parked).toBe(true)
        expect(pendingFrames()).toBe(0)
        vi.advanceTimersByTime(250)
        frame()
        expect(ticks).toBe(2)
        expect(loop.parked).toBe(true)
        expect(pendingFrames()).toBe(0)
    })

    it('wake asks for the next frame straight away, once', () => {
        const loop = createFrameLoop(() => ticks++)
        loop.start()
        frame()
        loop.park(250)
        loop.wake()
        loop.wake() // no-op: no longer parked
        expect(loop.parked).toBe(false)
        expect(pendingFrames()).toBe(1)
        // The park's timer is gone with it
        vi.advanceTimersByTime(1000)
        expect(pendingFrames()).toBe(1)
        frame()
        expect(ticks).toBe(2)
    })

    it('a tick that parks and is woken before it returns asks for one frame, not two', () => {
        const loop = createFrameLoop(() => {
            ticks++
            loop.park(250)
            loop.wake()
        })
        loop.start()
        frame()
        expect(pendingFrames()).toBe(1)
    })

    it('stop ends a park, and nothing ticks afterwards', () => {
        const loop = createFrameLoop(() => ticks++)
        loop.start()
        frame()
        loop.park(250)
        loop.stop()
        expect(loop.running).toBe(false)
        expect(loop.parked).toBe(false)
        vi.advanceTimersByTime(1000)
        expect(pendingFrames()).toBe(0)
        // Starting again begins from a frame, not from the old park
        loop.start()
        expect(loop.parked).toBe(false)
        expect(pendingFrames()).toBe(1)
    })

    it('ignores park and wake while stopped, and a second park while parked', () => {
        const loop = createFrameLoop(() => ticks++)
        loop.park(250)
        loop.wake()
        expect(loop.parked).toBe(false)
        expect(pendingFrames()).toBe(0)
        loop.start()
        frame()
        loop.park(250)
        loop.park(10_000) // the first park's time stands
        vi.advanceTimersByTime(250)
        expect(loop.parked).toBe(false)
        expect(pendingFrames()).toBe(1)
    })

    it('a tick that stops the loop is not followed by another frame', () => {
        const loop = createFrameLoop(() => {
            ticks++
            loop.stop()
        })
        loop.start()
        frame()
        expect(loop.running).toBe(false)
        expect(pendingFrames()).toBe(0)
    })
})

describe('createFrameLoop — a park that checks from its timer', () => {
    let scheduled: (FrameRequestCallback | null)[] = []
    const pendingFrames = (): number => scheduled.filter(Boolean).length
    const frame = (time = 0): void => {
        const index = scheduled.findIndex(Boolean)
        expect(index).toBeGreaterThanOrEqual(0)
        const cb = scheduled[index]!
        scheduled[index] = null
        cb(time)
    }
    let hidden = false

    beforeEach(() => {
        scheduled = []
        hidden = false
        vi.useFakeTimers()
        vi.spyOn(globalThis, 'requestAnimationFrame').mockImplementation((cb) => {
            scheduled.push(cb)
            return scheduled.length
        })
        vi.spyOn(globalThis, 'cancelAnimationFrame').mockImplementation((id) => {
            scheduled[id - 1] = null
        })
        vi.spyOn(document, 'hidden', 'get').mockImplementation(() => hidden)
    })
    afterEach(() => {
        vi.restoreAllMocks()
        vi.useRealTimers()
    })

    it('ticks from the timer without asking the browser for a frame, and parks again from the tick', () => {
        let ticks = 0
        const loop = createFrameLoop(() => {
            ticks++
            // Nothing to do: rest again
            if (ticks > 1) loop.park(250, true)
        })
        loop.start()
        frame()
        loop.park(250, true)
        for (let beat = 0; beat < 5; beat++) {
            vi.advanceTimersByTime(250)
            expect(pendingFrames()).toBe(0)
            expect(loop.parked).toBe(true)
        }
        expect(ticks).toBe(6)
    })

    it('goes back to a frame per frame when the tick does not park again (it had work)', () => {
        let ticks = 0
        const loop = createFrameLoop(() => ticks++)
        loop.start()
        frame()
        loop.park(250, true)
        vi.advanceTimersByTime(250)
        // The tick ran from the timer; the loop then asks for the next frame as usual
        expect(ticks).toBe(2)
        expect(loop.parked).toBe(false)
        expect(pendingFrames()).toBe(1)
        frame()
        expect(ticks).toBe(3)
        expect(pendingFrames()).toBe(1)
    })

    it('hands the tick a current timestamp', () => {
        const times: number[] = []
        const loop = createFrameLoop((t) => times.push(t))
        loop.start()
        frame(16)
        loop.park(250, true)
        const before = performance.now()
        vi.advanceTimersByTime(250)
        expect(times.length).toBe(2)
        expect(times[1]).toBeGreaterThanOrEqual(before)
    })

    it('waits for a real frame on a hidden page (which gets none until it is shown)', () => {
        let ticks = 0
        const loop = createFrameLoop(() => ticks++)
        loop.start()
        frame()
        loop.park(250, true)
        hidden = true
        vi.advanceTimersByTime(250)
        expect(ticks).toBe(1)
        expect(loop.parked).toBe(false)
        expect(pendingFrames()).toBe(1)
        // Shown again: the frame arrives and the loop ticks
        hidden = false
        frame()
        expect(ticks).toBe(2)
    })

    it('wake() during the park asks for a frame and cancels the timer check', () => {
        let ticks = 0
        const loop = createFrameLoop(() => ticks++)
        loop.start()
        frame()
        loop.park(250, true)
        loop.wake()
        expect(pendingFrames()).toBe(1)
        vi.advanceTimersByTime(1000)
        // The timer never ticked on its own
        expect(ticks).toBe(1)
        frame()
        expect(ticks).toBe(2)
    })

    it('stop() during the park cancels the timer check', () => {
        let ticks = 0
        const loop = createFrameLoop(() => ticks++)
        loop.start()
        frame()
        loop.park(250, true)
        loop.stop()
        vi.advanceTimersByTime(1000)
        expect(ticks).toBe(1)
        expect(pendingFrames()).toBe(0)
    })

    it('a tick that stops the loop from the timer leaves nothing scheduled', () => {
        let ticks = 0
        const loop = createFrameLoop(() => {
            ticks++
            if (ticks === 2) loop.stop()
        })
        loop.start()
        frame()
        loop.park(250, true)
        vi.advanceTimersByTime(250)
        expect(ticks).toBe(2)
        expect(loop.running).toBe(false)
        expect(pendingFrames()).toBe(0)
        vi.advanceTimersByTime(1000)
        expect(ticks).toBe(2)
    })
})

describe('passManager — says whether a frame had any GPU work', () => {
    let calls: string[] = []

    function mockPipeline(label: string) {
        const p: {with: () => typeof p; withColorAttachment: () => typeof p; draw: () => void} = {
            with: () => p,
            withColorAttachment: () => p,
            draw: () => calls.push(`draw:${label}`),
        }
        return p
    }
    const mockRoot = () => ({
        createBindGroup: vi.fn(() => ({tag: 'bindGroup'})),
        createRenderPipeline: vi.fn((desc: {fragment: {label: string}}) => mockPipeline(desc.fragment.label)),
        unwrap: vi.fn(() => ({createView: () => ({tag: 'rttView'})})),
    }) as never
    const mockTextureManager = () => ({
        samplers: {linearClamp: {}, nearestClamp: {}, linearRepeat: {}, nearestRepeat: {}},
        createRenderTexture: vi.fn(() => ({texture: {tag: 'tex'}, width: 1, height: 1, resize: vi.fn(() => false), destroy: vi.fn()})),
        createExternalTextureBinding: vi.fn(),
        textureCount: 0,
    })
    const frag = (label: string, reads: string[], uniformReads: string[], externalReads: string[] = []): FragmentSpec => ({
        body: '',
        externals: {},
        entry: {label} as never,
        reads,
        externalReads,
        usesSamplers: reads.length > 0,
        textureLayout: reads.length > 0 ? ({entries: reads} as never) : undefined,
        uniformReads,
    })
    const makeIR = (overrides: Partial<CompositionIR> = {}): CompositionIR => ({
        computeSteps: [],
        rttPasses: [{textureKey: 'rtt_0', fragment: frag('child', [], ['n_0'])}],
        finalPass: frag('final', ['rtt_0'], ['n_1']),
        textures: [{key: 'rtt_0', kind: 'rtt'}],
        externalTextures: [],
        layouts: {uniforms: undefined, samplers: SHARED_SAMPLER_LAYOUT as never},
        onBeforeRender: [],
        onAfterRender: [],
        onResize: [],
        onCleanup: [],
        composedNodeIds: new Set(),
        ...overrides,
    })
    const changes = (members: string[] = [], mediaWritten = false): FrameChangeSource => ({
        writesBefore: () => false,
        read: () => ({force: false, members: new Set(members), mediaWritten}),
    })
    const setup = (ir = makeIR()) => {
        const dispatcher = {dispatch: vi.fn()}
        const pm = createPassManager(mockRoot(), {textureManager: mockTextureManager() as never, dispatcher})
        pm.setComposition(ir, {tag: 'uniformBG'} as never, {width: 100, height: 80})
        return pm
    }

    beforeEach(() => {
        calls = []
    })

    it('is not rested before a frame, nor on the frame that draws', () => {
        const pm = setup()
        expect(pm.rested).toBe(false)
        pm.render({tag: 'canvas'}, {}, undefined, undefined, changes())
        expect(calls).toEqual(['draw:child', 'draw:final'])
        expect(pm.rested).toBe(false)
    })

    it('is rested on a frame where nothing dispatched and no pass needed drawing', () => {
        const pm = setup()
        pm.render({tag: 'canvas'}, {}, undefined, undefined, changes())
        pm.render({tag: 'canvas'}, {}, undefined, undefined, changes())
        expect(pm.rested).toBe(true)
        // A member no pass reads (the clock, in a still picture) changes nothing
        pm.render({tag: 'canvas'}, {}, undefined, undefined, changes(['_sys.time']))
        expect(pm.rested).toBe(true)
    })

    it('is not rested when only an inner layer redrew', () => {
        const pm = setup()
        pm.render({tag: 'canvas'}, {}, undefined, undefined, changes())
        calls = []
        pm.render({tag: 'canvas'}, {}, undefined, undefined, changes(['n_0']))
        expect(calls).toEqual(['draw:child', 'draw:final'])
        expect(pm.rested).toBe(false)
        pm.render({tag: 'canvas'}, {}, undefined, undefined, changes())
        expect(pm.rested).toBe(true)
    })

    it('is not rested while a compute step dispatches, even if no pass reads its output', () => {
        let run = true
        const pm = setup(makeIR({
            computeSteps: [{getComputeNodes: () => (run ? [() => {}] : []), label: 'sim'}] as never,
        }))
        pm.render({tag: 'canvas'}, {}, undefined, undefined, changes())
        pm.render({tag: 'canvas'}, {}, undefined, undefined, changes())
        expect(pm.rested).toBe(false)
        // The step has settled and returns no work
        run = false
        pm.render({tag: 'canvas'}, {}, undefined, undefined, changes())
        expect(pm.rested).toBe(true)
    })

    describe('a pass that samples a video', () => {
        // One layer that samples a video into a texture, and the final pass over it
        let ready = true
        const videoSetup = (getVersion?: () => number) => {
            const dispatcher = {dispatch: vi.fn()}
            const textureManager = mockTextureManager()
            textureManager.createExternalTextureBinding = vi.fn(() => ({update: () => (ready ? {tag: 'externalBG'} : null)}))
            const video = frag('video', [], ['n_0'], ['video_0'])
            video.externalLayout = {entries: ['video_0']} as never
            const pm = createPassManager(mockRoot(), {textureManager: textureManager as never, dispatcher})
            pm.setComposition(makeIR({
                rttPasses: [{textureKey: 'rtt_0', fragment: video}],
                externalTextures: [getVersion ? {key: 'video_0', getSource: () => ({}), getVersion} : {key: 'video_0', getSource: () => ({})}],
            }), {tag: 'uniformBG'} as never, {width: 100, height: 80})
            return pm
        }
        const frame = (pm: ReturnType<typeof videoSetup>): string[] => {
            calls = []
            pm.render({tag: 'canvas'}, {}, undefined, undefined, changes())
            return calls
        }

        beforeEach(() => {
            ready = true
        })

        it('draws every frame when its source does not report frames', () => {
            const pm = videoSetup()
            expect(frame(pm)).toEqual(['draw:video', 'draw:final'])
            expect(frame(pm)).toEqual(['draw:video', 'draw:final'])
            expect(pm.rested).toBe(false)
        })

        it('draws only when the source shows a new frame, and rests in between', () => {
            let version = 1
            const pm = videoSetup(() => version)
            expect(frame(pm)).toEqual(['draw:video', 'draw:final'])
            // The same video frame: nothing to draw (a paused video, or 30 fps on a 60 Hz display)
            expect(frame(pm)).toEqual([])
            expect(pm.rested).toBe(true)
            expect(frame(pm)).toEqual([])
            version = 2
            expect(frame(pm)).toEqual(['draw:video', 'draw:final'])
            expect(pm.rested).toBe(false)
            expect(frame(pm)).toEqual([])
            expect(pm.rested).toBe(true)
        })

        it('still draws for a uniform it reads, whatever the video shows', () => {
            const pm = videoSetup(() => 1)
            frame(pm)
            calls = []
            pm.render({tag: 'canvas'}, {}, undefined, undefined, changes(['n_0']))
            expect(calls).toEqual(['draw:video', 'draw:final'])
        })

        it('draws every frame while the version is unknown (NaN)', () => {
            let version = NaN
            const pm = videoSetup(() => version)
            expect(frame(pm)).toEqual(['draw:video', 'draw:final'])
            expect(frame(pm)).toEqual(['draw:video', 'draw:final'])
            expect(pm.rested).toBe(false)
            // Reports start (or resume): back to one draw per video frame
            version = 7
            expect(frame(pm)).toEqual(['draw:video', 'draw:final'])
            expect(frame(pm)).toEqual([])
        })

        it('waits at rest for a first frame its source will report, then draws it', () => {
            let version = 1
            ready = false
            const pm = videoSetup(() => version)
            // The final pass draws once (over the empty layer); the video has nothing to show yet
            expect(frame(pm)).toEqual(['draw:final'])
            expect(frame(pm)).toEqual([])
            expect(pm.rested).toBe(true)
            ready = true
            version = 2
            expect(frame(pm)).toEqual(['draw:video', 'draw:final'])
        })

        it('tries again after a draw that failed, even when the video still shows the same frame', () => {
            const pm = videoSetup(() => 1)
            expect(frame(pm)).toEqual(['draw:video', 'draw:final'])
            // The source goes away while a uniform the pass reads changes: the draw fails
            ready = false
            calls = []
            pm.render({tag: 'canvas'}, {}, undefined, undefined, changes(['n_0']))
            expect(calls).toEqual([])
            // It comes back on the same video frame, with the uniform change already spent
            ready = true
            expect(frame(pm)).toEqual(['draw:video', 'draw:final'])
            expect(frame(pm)).toEqual([])
            expect(pm.rested).toBe(true)
        })

        it('keeps trying every frame for a first frame nothing will report', () => {
            ready = false
            const pm = videoSetup()
            frame(pm)
            expect(frame(pm)).toEqual([])
            expect(pm.rested).toBe(false)
        })
    })

    it('is not rested on a frame a queue write forced, nor on one that threw', () => {
        const pm = setup()
        pm.render({tag: 'canvas'}, {}, undefined, undefined, changes())
        pm.render({tag: 'canvas'}, {}, undefined, undefined, changes([], true))
        expect(pm.rested).toBe(false)
        pm.render({tag: 'canvas'}, {}, undefined, undefined, changes())
        expect(pm.rested).toBe(true)
        const throwing: FrameChangeSource = {
            writesBefore: () => false,
            read: () => {
                throw new Error('boom')
            },
        }
        expect(() => pm.render({tag: 'canvas'}, {}, undefined, undefined, throwing)).toThrow('boom')
        expect(pm.rested).toBe(false)
    })
})

describe('onAsyncWrite — hears queue writes made between frames', () => {
    const mockDevice = () => ({queue: {writeBuffer: vi.fn(), writeTexture: vi.fn(), copyExternalImageToTexture: vi.fn(), drawElementImageToTexture: vi.fn()}})

    it('is told of a write outside any frame, and not of one inside a frame or an uncounted one', () => {
        const device = mockDevice()
        trackQueueWrites(device)
        const heard = vi.fn()
        onAsyncWrite(device, heard)
        device.queue.writeTexture({}, new Uint8Array(4))
        expect(heard).toHaveBeenCalledTimes(1)
        withFrameScope({writes: 0}, () => device.queue.writeTexture({}, new Uint8Array(4)))
        uncounted(() => device.queue.writeTexture({}, new Uint8Array(4)))
        expect(heard).toHaveBeenCalledTimes(1)
    })

    it('is not told of a buffer write that changes nothing', () => {
        const device = mockDevice()
        trackQueueWrites(device)
        const heard = vi.fn()
        onAsyncWrite(device, heard)
        const buffer = {}
        device.queue.writeBuffer(buffer, 0, new Float32Array([1, 2]))
        device.queue.writeBuffer(buffer, 0, new Float32Array([1, 2]))
        expect(heard).toHaveBeenCalledTimes(1)
    })

    it('stops hearing once unsubscribed, and tells every listener on the device', () => {
        const device = mockDevice()
        trackQueueWrites(device)
        const a = vi.fn()
        const b = vi.fn()
        const stopA = onAsyncWrite(device, a)
        onAsyncWrite(device, b)
        device.queue.copyExternalImageToTexture({}, {})
        stopA()
        device.queue.copyExternalImageToTexture({}, {})
        expect(a).toHaveBeenCalledTimes(1)
        expect(b).toHaveBeenCalledTimes(2)
    })

    it('is a no-op on a device whose queue is not tracked', () => {
        const heard = vi.fn()
        const stop = onAsyncWrite(mockDevice(), heard)
        expect(() => stop()).not.toThrow()
        expect(() => onAsyncWrite(null, heard)()).not.toThrow()
    })

    it("counts html-in-canvas's upload as a write, so the layer that drew it redraws", () => {
        const device = mockDevice()
        const original = device.queue.drawElementImageToTexture
        trackQueueWrites(device)
        const scope = {writes: 0}
        withFrameScope(scope, () => device.queue.drawElementImageToTexture({source: {}}, {texture: {}}))
        expect(scope.writes).toBe(1)
        expect(original).toHaveBeenCalledTimes(1)
    })
})

describe('PerformanceTracker — the time parked is not a frame interval', () => {
    afterEach(() => {
        vi.restoreAllMocks()
    })

    it('keeps its FPS across a rest', () => {
        let now = 1000
        vi.spyOn(performance, 'now').mockImplementation(() => now)
        const tracker = new PerformanceTracker()
        for (let i = 0; i < 30; i++) {
            tracker.recordFrame(1)
            now += 1000 / 60
        }
        const before = tracker.getStats().fps
        expect(before).toBeGreaterThan(55)
        // Parked for five seconds, then a frame: without skipInterval this is a 5 s "frame"
        now += 5000
        tracker.skipInterval()
        tracker.recordFrame(1)
        for (let i = 0; i < 5; i++) {
            now += 1000 / 60
            tracker.recordFrame(1)
        }
        expect(tracker.getStats().fps).toBeCloseTo(before, 0)
    })
})
