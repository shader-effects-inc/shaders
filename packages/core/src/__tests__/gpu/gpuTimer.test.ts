import {describe, it, expect} from 'vitest'
import {canTimeGpu, createGpuFrameTimer, labelledTimer} from '@coreroot/gpu/gpuTimer'
import {createComputeDispatcher, type ComputeStep} from '@coreroot/gpu/compute'

/**
 * GPU pass timing, GPU-free: a mocked root hands out a query set whose read returns the
 * timestamps the test chose, so slot bookkeeping and the per-frame sum are checked directly.
 */
function mockRoot(stamps: bigint[], features: string[] = ['timestamp-query']) {
    const resolved: number[] = []
    const querySet = {
        resolve: () => resolved.push(1),
        read: async () => stamps,
        destroy: () => {},
    }
    return {
        root: {enabledFeatures: new Set(features), createQuerySet: () => querySet} as never,
        resolved,
    }
}

describe('createGpuFrameTimer', () => {
    it('hands each pass its own timestamp pair and sums their spans', async () => {
        const {root, resolved} = mockRoot([1_000_000n, 3_000_000n, 3_500_000n, 4_000_000n])
        const timer = createGpuFrameTimer(root)
        timer.begin()
        const a = timer.next()!
        const b = timer.next()!
        expect([a.beginningOfPassWriteIndex, a.endOfPassWriteIndex]).toEqual([0, 1])
        expect([b.beginningOfPassWriteIndex, b.endOfPassWriteIndex]).toEqual([2, 3])
        // 2ms + 0.5ms of GPU work; the 0.5ms gap between the passes does not count.
        expect(await timer.read()).toEqual({ms: 2.5, passes: 2, untimed: 0, perPass: [{label: 'unnamed pass', ms: 2.5, count: 2}]})
        expect(resolved).toHaveLength(1)
    })

    it('times each labelled pass, summing passes that share a label', async () => {
        const {root} = mockRoot([0n, 2_000_000n, 2_000_000n, 3_000_000n, 3_000_000n, 3_500_000n])
        const timer = createGpuFrameTimer(root)
        timer.begin()
        const galaxy = labelledTimer(timer, 'Galaxy')!
        galaxy.next("pass 'clouds'")
        galaxy.next()
        timer.next('final composite')
        expect(await timer.read()).toEqual({
            ms: 3.5,
            passes: 3,
            untimed: 0,
            perPass: [
                {label: "Galaxy · pass 'clouds'", ms: 2, count: 1},
                {label: 'Galaxy', ms: 1, count: 1},
                {label: 'final composite', ms: 0.5, count: 1},
            ],
        })
    })

    it('starts counting slots again each frame, and reads nothing for a frame with no passes', async () => {
        const {root} = mockRoot([0n, 1_000_000n])
        const timer = createGpuFrameTimer(root)
        timer.begin()
        timer.next()
        timer.begin()
        expect(timer.next()!.beginningOfPassWriteIndex).toBe(0)
        timer.begin()
        expect(await timer.read()).toBeNull()
    })

    it('stops handing out slots once a frame has used them all', () => {
        const {root} = mockRoot([])
        const timer = createGpuFrameTimer(root)
        timer.begin()
        let given = 0
        while (timer.next()) given++
        expect(given).toBe(64)
    })

    it('counts the passes past its slots, so a profile can say it is partial', async () => {
        const {root} = mockRoot(Array.from({length: 128}, (_, i) => BigInt(i)))
        const timer = createGpuFrameTimer(root)
        timer.begin()
        for (let i = 0; i < 66; i++) timer.next()
        expect(await timer.read()).toMatchObject({passes: 64, untimed: 2})
        timer.begin()
        timer.next()
        expect(await timer.read()).toMatchObject({passes: 1, untimed: 0})
    })

    it('reads the metadata of the frame it was called for, not of passes timed during the wait', async () => {
        const {root} = mockRoot(Array.from({length: 128}, (_, i) => BigInt(i)))
        const timer = createGpuFrameTimer(root)
        timer.begin()
        for (let i = 0; i < 64; i++) timer.next('frame')
        const reading = timer.read()
        // Another frame starts and overflows while the readback is pending
        timer.begin()
        for (let i = 0; i < 66; i++) timer.next('other')
        const frame = await reading
        expect(frame).toMatchObject({passes: 64, untimed: 0})
        expect(frame!.perPass.map((p) => p.label)).toEqual(['frame'])
    })

    it('knows when the device cannot time passes', () => {
        expect(canTimeGpu(mockRoot([]).root)).toBe(true)
        expect(canTimeGpu(mockRoot([], []).root)).toBe(false)
    })
})

describe('timed compute dispatch', () => {
    it('gives each pipeline step a timestamp pair, and leaves thunks alone', () => {
        const {root} = mockRoot([])
        const timer = createGpuFrameTimer(root)
        timer.begin()
        const timed: number[] = []
        const step = {
            guarded: {} as never,
            with() { return this },
            withTimestampWrites(writes: {beginningOfPassWriteIndex: number}) {
                timed.push(writes.beginningOfPassWriteIndex)
                return this
            },
            dispatch() {},
            dispatchThreads() {},
        } as unknown as ComputeStep
        createComputeDispatcher({} as never).dispatch([step, () => {}, step], timer)
        expect(timed).toEqual([0, 2])
    })
})
