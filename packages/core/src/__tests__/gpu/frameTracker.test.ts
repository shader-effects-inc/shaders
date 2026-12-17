import {describe, it, expect, vi, afterEach} from 'vitest'
import {createFrameTracker} from '@coreroot/std/inputs/frame'
import {shaderRendererGPU} from '@coreroot/gpu/index'
import type {GpuFragmentParams} from '@coreroot/gpu/contract'

/** The slice of the fragment params the tracker reads. */
const params = (): GpuFragmentParams => ({
    dimensions: {width: 100, height: 100},
    onResize: () => {},
    getCpuValue: () => undefined,
}) as unknown as GpuFragmentParams

const frame = (over: Record<string, unknown>) => ({
    deltaTime: 0,
    pointer: {x: 0.5, y: 0.5},
    pointerActive: true,
    dimensions: {width: 100, height: 100},
    ...over,
}) as never

describe('frame tracker — once per frame', () => {
    it('updates on every new frame even when the clock did not move (zero-step captures)', () => {
        const t = createFrameTracker(params(), false)
        t.update(frame({elapsed: 1, frameId: 1, pointerDown: true}))
        expect(t.values.pointerDown).toBe(1)
        // The second caller in the same frame is a no-op
        t.update(frame({elapsed: 1, frameId: 1, pointerDown: false}))
        expect(t.values.pointerDown).toBe(1)
        // The next frame, same elapsed (renderSyntheticFrame(0)): the release lands
        t.update(frame({elapsed: 1, frameId: 2, pointerDown: false}))
        expect(t.values.pointerDown).toBe(0)
        expect(t.values.frame).toBe(2)
    })

    it('falls back to the clock when the host has no frame counter', () => {
        const t = createFrameTracker(params(), false)
        t.update(frame({elapsed: 1}))
        t.update(frame({elapsed: 1}))
        expect(t.values.frame).toBe(1)
        t.update(frame({elapsed: 2}))
        expect(t.values.frame).toBe(2)
    })
})

describe('frame tracker — pointerPresence', () => {
    it('eases in over ~0.35 s when the pointer arrives and back out when it leaves, at any frame rate', () => {
        const run = (fps: number) => {
            const t = createFrameTracker(params(), false)
            const dt = 1 / fps
            const seen: number[] = []
            let id = 0
            // 0.2 s over the canvas, then 0.5 s away
            for (let s = 0; s < 0.2 - 1e-9; s += dt) {
                t.update(frame({elapsed: ++id * dt, frameId: id, deltaTime: dt}))
                seen.push(t.values.pointerPresence)
            }
            const midway = t.values.pointerPresence
            for (let s = 0; s < 0.5 - 1e-9; s += dt) t.update(frame({elapsed: ++id * dt, frameId: id, deltaTime: dt, pointerActive: false}))
            return {midway, seen, after: t.values.pointerPresence, over: t.values.pointerOver}
        }
        const at60 = run(60)
        const at120 = run(120)
        // Below MAX_DT's 20 fps: the ramp still runs on real time
        const at10 = run(10)
        expect(at60.seen[0]).toBeGreaterThan(0)
        expect(at60.seen[0]).toBeLessThan(0.05)
        expect(at60.midway).toBeGreaterThan(0.4)
        expect(at60.midway).toBeLessThan(1)
        expect(Math.abs(at60.midway - at120.midway)).toBeLessThan(0.02)
        expect(Math.abs(at60.midway - at10.midway)).toBeLessThan(0.02)
        expect(at10.after).toBe(0)
        for (let i = 1; i < at60.seen.length; i++) expect(at60.seen[i]).toBeGreaterThanOrEqual(at60.seen[i - 1])
        expect(at60.over).toBe(0)
        expect(at60.after).toBe(0)
    })

    it('takes real time below 10 fps, where deltaTime is capped at 0.1 s', () => {
        const t = createFrameTracker(params(), false)
        // 2 fps: frames 0.5 s apart, but the host caps deltaTime at 0.1
        t.update(frame({elapsed: 0.5, frameId: 1, deltaTime: 0.1}))
        t.update(frame({elapsed: 1.0, frameId: 2, deltaTime: 0.1}))
        expect(t.values.pointerPresence).toBe(1)
    })

    it('reaches exactly 1 while the pointer stays', () => {
        const t = createFrameTracker(params(), false)
        for (let id = 1; id <= 30; id++) t.update(frame({elapsed: id / 60, frameId: id, deltaTime: 1 / 60}))
        expect(t.values.pointerPresence).toBe(1)
    })
})

describe('frame tracker — pointerPresence through the live renderer at 2 fps', () => {
    afterEach(() => {
        vi.restoreAllMocks()
    })

    it('reaches 1 in real time though the renderer caps deltaTime at 0.1 s', () => {
        const r = shaderRendererGPU()
        const prep = (r as never as {__testing: {prepareFrame(delta: number): Record<string, unknown>}}).__testing.prepareFrame
        let nowMs = 1000
        vi.spyOn(performance, 'now').mockImplementation(() => nowMs)
        const t = createFrameTracker(params(), false)
        const live = (over: Record<string, unknown>) => ({...over, pointer: {x: 0.5, y: 0.5}, pointerActive: true}) as never
        // Frames 0.5 s apart; the frame gate hands prepareFrame its capped 0.1 s delta
        const first = prep(0.1)
        t.update(live(first))
        nowMs += 500
        const second = prep(0.1)
        expect(second.deltaTime).toBe(0.1)
        expect(second.realDeltaTime).toBeCloseTo(0.5, 6)
        t.update(live(second))
        expect(t.values.pointerPresence).toBe(1)
    })
})
