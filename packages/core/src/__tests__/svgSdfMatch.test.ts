import {describe, it, expect} from 'vitest'
import {binMatchesRaster} from '../gpu/kit/svgSdfGenerate'

const BIN = 128
const RASTER = 512

/** A `.bin`-style field: negative inside the square [x0, x0 + w) × [y0, y0 + w) (bin texels). */
function binSquare(x0: number, y0: number, w: number): Float32Array {
    const f = new Float32Array(BIN * BIN)
    for (let y = 0; y < BIN; y++) {
        for (let x = 0; x < BIN; x++) {
            const dx = Math.max(x0 - x, x - (x0 + w - 1), 0)
            const dy = Math.max(y0 - y, y - (y0 + w - 1), 0)
            const outside = Math.hypot(dx, dy)
            const inside = Math.min(x - x0, x0 + w - 1 - x, y - y0, y0 + w - 1 - y)
            f[y * BIN + x] = (outside > 0 ? outside : -inside - 0.5) / BIN
        }
    }
    return f
}

/** Raster coverage (RGBA) of the same square, in raster pixels. */
function rasterSquare(x0: number, y0: number, w: number): Uint8ClampedArray {
    const px = new Uint8ClampedArray(RASTER * RASTER * 4)
    const k = RASTER / BIN
    for (let y = y0 * k; y < (y0 + w) * k; y++) {
        for (let x = x0 * k; x < (x0 + w) * k; x++) px[(y * RASTER + x) * 4 + 3] = 255
    }
    return px
}

describe('binMatchesRaster', () => {
    it('matches the same mark', () => {
        expect(binMatchesRaster(binSquare(40, 40, 30), BIN, rasterSquare(40, 40, 30), RASTER)).toBe(true)
    })

    it('rejects two small disjoint marks, however much empty space agrees', () => {
        expect(binMatchesRaster(binSquare(10, 10, 16), BIN, rasterSquare(100, 100, 16), RASTER)).toBe(false)
    })

    it('keeps the .bin when the raster adds a mark outside its bounds, even if the main mark matches', () => {
        const px = rasterSquare(30, 30, 60)
        const k = RASTER / BIN
        for (let y = 120 * k; y < 122 * k; y++) {
            for (let x = 120 * k; x < 122 * k; x++) px[(y * RASTER + x) * 4 + 3] = 255
        }
        expect(binMatchesRaster(binSquare(30, 30, 60), BIN, px, RASTER)).toBe(false)
    })

    it('keeps the .bin when there is too little shape to judge', () => {
        expect(binMatchesRaster(new Float32Array(BIN * BIN).fill(0.5), BIN, new Uint8ClampedArray(RASTER * RASTER * 4), RASTER)).toBe(false)
    })
})
