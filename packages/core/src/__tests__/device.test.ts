import {afterEach, describe, expect, it, vi} from 'vitest'
import {isMobileGpuViewport, maxPixelRatioForDevice} from '@coreroot/utilities/device'

/**
 * The renderer reads the device class every frame, so the media query behind it is parsed once
 * and its live `matches` read from then on.
 */
describe('isMobileGpuViewport', () => {
    const realMatchMedia = window.matchMedia
    const realWidth = window.innerWidth
    const realHeight = window.innerHeight
    afterEach(() => {
        window.matchMedia = realMatchMedia
        Object.assign(window, {innerWidth: realWidth, innerHeight: realHeight})
    })

    function mockPointer(coarse: boolean) {
        const query = {matches: coarse}
        const matchMedia = vi.fn(() => query)
        window.matchMedia = matchMedia as unknown as typeof window.matchMedia
        return {query, matchMedia}
    }

    it('asks the browser for the query once, however often it is read', () => {
        Object.assign(window, {innerWidth: 390, innerHeight: 844})
        const {matchMedia} = mockPointer(true)
        for (let i = 0; i < 50; i++) expect(isMobileGpuViewport()).toBe(true)
        expect(matchMedia).toHaveBeenCalledTimes(1)
        expect(matchMedia).toHaveBeenCalledWith('(pointer: coarse)')
        expect(maxPixelRatioForDevice()).toBe(1.5)
    })

    it('follows the query as it changes (a pointer plugged in, device emulation)', () => {
        Object.assign(window, {innerWidth: 390, innerHeight: 844})
        const {query} = mockPointer(true)
        expect(isMobileGpuViewport()).toBe(true)
        query.matches = false
        expect(isMobileGpuViewport()).toBe(false)
        expect(maxPixelRatioForDevice()).toBe(2)
    })

    it('follows the viewport, and a replaced matchMedia', () => {
        Object.assign(window, {innerWidth: 390, innerHeight: 844})
        mockPointer(true)
        expect(isMobileGpuViewport()).toBe(true)
        // A touch screen past tablet size counts as a desktop GPU
        Object.assign(window, {innerWidth: 1920, innerHeight: 1080})
        expect(isMobileGpuViewport()).toBe(false)
        Object.assign(window, {innerWidth: 390, innerHeight: 844})
        mockPointer(false)
        expect(isMobileGpuViewport()).toBe(false)
    })

    it('reads as desktop where matchMedia is missing', () => {
        window.matchMedia = undefined as unknown as typeof window.matchMedia
        expect(isMobileGpuViewport()).toBe(false)
    })
})
