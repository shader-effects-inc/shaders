import {describe, it, expect} from 'vitest'
import {createFrameTracker} from '@coreroot/std/inputs/frame'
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
