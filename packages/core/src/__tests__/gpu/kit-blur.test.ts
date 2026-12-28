import {describe, it, expect} from 'vitest'
import {tgpu} from '@coreroot/gpu/kit'
import {
    buildFixedWeights,
    buildTruncatedWeights,
    buildFixedBlurPassPlan,
    buildFixedBlurGraph,
    fixedBlurLevels,
    fixedBlurPassVariance,
    gaussianAxisTaps,
    planFixedBlur,
    type FixedBlurAxis,
    buildVariableBlurGraph,
    variableBlurSpread,
    variableBlurLevel,
    DEFAULT_COMPUTE_WIDTH,
    DEFAULT_COMPUTE_HEIGHT,
    gaussianTapWeights,
    unrolledTapGather,
    mapSourceScalar,
    applyRemapWindow,
    remapWindowValues,
    MAP_SOURCE_DIM_FIELDS,
    REMAP_WINDOW_FIELDS,
    buildBloomExtractGraph,
    buildBloomExtractMapGraph,
    bloomExtractSoftKnee,
    aspectAwareComputeRes,
} from '@coreroot/gpu/kit/blur'

/**
 * B4 kit/blur tests.
 *  1. CPU golden-value: weight generation (fixed + truncated) vs independently hand-computed
 *     values and invariants, for radius 4 and radius 24 (§8.1 layer 3 — mechanical enforcement
 *     of mathematical equivalence for the shared weight math).
 *  2. GPU-free WGSL snapshots of the kernels of both blur variants via `tgpu.resolve` (§8.1
 *     layer 2) — resolves the inner kernel fns, which is the documented GPU-free path since the
 *     guarded pipelines themselves need a device.
 *  3. The fixed blur's plan (level + taps) and a CPU walk of its kernels' arithmetic along one
 *     axis, against a direct Gaussian of the same size.
 */

const HALF = 24 // DEFAULT_HALF_KERNEL

function approx(a: number, b: number, eps = 1e-9) {
    return Math.abs(a - b) < eps
}

describe('buildFixedWeights — full symmetric normalized Gaussian', () => {
    it('radius 4 (9 taps): normalized, symmetric, unimodal', () => {
        const w = buildFixedWeights(4)
        expect(w).toHaveLength(9)
        // sum == 1
        expect(approx(w.reduce((a, b) => a + b, 0), 1, 1e-12)).toBe(true)
        // symmetry
        for (let i = 0; i < 4; i++) expect(approx(w[i], w[8 - i])).toBe(true)
        // center is the max
        expect(w[4]).toBeGreaterThan(w[3])
        // neighbour/center ratio == exp(-1/(2σ²)) with σ = 4/3
        const sigma = 4 / 3
        expect(approx(w[5] / w[4], Math.exp(-1 / (2 * sigma * sigma)), 1e-12)).toBe(true)
    })

    it('radius 24 (49 taps): normalized, symmetric, ratio matches σ = 8', () => {
        const w = buildFixedWeights(24)
        expect(w).toHaveLength(49)
        expect(approx(w.reduce((a, b) => a + b, 0), 1, 1e-12)).toBe(true)
        for (let i = 0; i < 24; i++) expect(approx(w[i], w[48 - i])).toBe(true)
        const sigma = 24 / 3
        expect(approx(w[25] / w[24], Math.exp(-1 / (2 * sigma * sigma)), 1e-12)).toBe(true)
    })
})

describe('buildTruncatedWeights — 3σ active-half truncation + renormalization', () => {
    it('radius 4 → sigma 2.0: activeHalf 6, hand-computed center weight, zero outside window', () => {
        const sigma = 2.0 // sigmaH for pixelRadius 4 (pixelRadius * 0.5)
        const {weights, activeHalf} = buildTruncatedWeights(HALF, sigma)
        expect(weights).toHaveLength(49)
        expect(activeHalf).toBe(6) // ceil(3 * 2.0) = 6, clamped into [1, 24]

        // Independent hand computation of the unnormalized Gaussian over the active window.
        let total = 0
        for (let i = -6; i <= 6; i++) total += Math.exp(-(i * i) / (2 * sigma * sigma))
        const center = 1 / total
        const edge = Math.exp(-(6 * 6) / (2 * sigma * sigma)) / total

        expect(approx(weights[HALF], center, 1e-9)).toBe(true) // index 24 = center
        expect(approx(weights[HALF + 6], edge, 1e-9)).toBe(true) // last active tap
        // Everything beyond the active window is exactly zero.
        for (let i = 7; i <= 24; i++) {
            expect(weights[HALF + i]).toBe(0)
            expect(weights[HALF - i]).toBe(0)
        }
        // Renormalized over the truncated support.
        expect(approx(weights.reduce((a, b) => a + b, 0), 1, 1e-9)).toBe(true)
        // Symmetric within the active window.
        for (let i = 1; i <= 6; i++) expect(approx(weights[HALF + i], weights[HALF - i])).toBe(true)
    })

    it('radius 24 → sigma 12.0: activeHalf clamped to 24 (full kernel), all taps nonzero', () => {
        const sigma = 12.0 // sigmaH for pixelRadius 24
        const {weights, activeHalf} = buildTruncatedWeights(HALF, sigma)
        expect(activeHalf).toBe(24) // ceil(36)=36 clamped to 24
        expect(approx(weights.reduce((a, b) => a + b, 0), 1, 1e-12)).toBe(true)
        for (let i = 0; i < 49; i++) expect(weights[i]).toBeGreaterThan(0)
        // neighbour/center ratio == exp(-1/(2σ²))
        expect(approx(weights[HALF + 1] / weights[HALF], Math.exp(-1 / (2 * sigma * sigma)), 1e-12)).toBe(true)
    })

    it('tiny sigma clamps activeHalf to at least 1', () => {
        const {activeHalf, weights} = buildTruncatedWeights(HALF, 0.001)
        expect(activeHalf).toBe(1)
        expect(approx(weights.reduce((a, b) => a + b, 0), 1, 1e-9)).toBe(true)
    })
})

describe('buildFixedBlurPassPlan — fixed-blur reach in canvas pixels, Gaussian at any radius', () => {
    // The direct pass a radius' size is defined by (see fixedBlurPassVariance): sigma = r/2 canvas
    // px; H plans in input px, V in compute rows (sigma / scaleY). Reach in CANVAS px = activeHalf ×
    // stride (× scaleY).
    const plans = (radius: number, inputHeight: number, computeHeight = DEFAULT_COMPUTE_HEIGHT) => {
        const scaleY = inputHeight / computeHeight
        const sigma = Math.max(radius * 0.5, 0.001)
        const h = buildFixedBlurPassPlan(HALF, sigma)
        const v = buildFixedBlurPassPlan(HALF, Math.max(sigma / scaleY, 0.001))
        return {h, v, reachH: h.activeHalf * h.stride, reachV: v.activeHalf * v.stride * scaleY}
    }

    it('small radius: stride 1 and identical to the truncated weights (unchanged path)', () => {
        const plan = buildFixedBlurPassPlan(HALF, 2.0)
        const ref = buildTruncatedWeights(HALF, 2.0)
        expect(plan.stride).toBe(1)
        expect(plan.activeHalf).toBe(ref.activeHalf)
        expect(plan.weights).toEqual(ref.weights)
    })

    it('large radius on a tall canvas: H and V reach match in canvas pixels (was 24 vs 24·scaleY)', () => {
        for (const [radius, inputHeight] of [[72, 2400], [40, 1600], [72, 640], [72, 320], [30, 3000]]) {
            const {h, v, reachH, reachV} = plans(radius, inputHeight)
            const scaleY = inputHeight / DEFAULT_COMPUTE_HEIGHT
            // Spread kernels reach exactly 3σ (σ = r/2); a stride-1 kernel rounds 3σ up to whole
            // taps, so it may overshoot by under one tap (one compute row = scaleY canvas px).
            expect(reachH).toBeGreaterThanOrEqual(1.5 * radius - 1e-6)
            expect(reachH).toBeLessThan(1.5 * radius + 1)
            expect(reachV).toBeGreaterThanOrEqual(1.5 * radius - 1e-6)
            expect(reachV).toBeLessThan(1.5 * radius + scaleY)
            // The Gaussian itself is the same width on both axes: the tap-unit sigma behind each
            // plan's weights, × stride (× scaleY for compute rows), is σ in canvas pixels.
            const tapSigma = (plan: {weights: number[]}) => {
                let m2 = 0
                for (let i = 0; i < plan.weights.length; i++) m2 += plan.weights[i] * (i - HALF) ** 2
                return Math.sqrt(m2)
            }
            const sigmaH = tapSigma(h) * h.stride
            const sigmaV = tapSigma(v) * v.stride * scaleY
            expect(Math.abs(sigmaV - sigmaH) / sigmaH).toBeLessThan(0.02)
        }
    })

    it('large radius stays Gaussian: full kernel, shape σ = halfKernel/3 in tap units, not a box', () => {
        const plan = buildFixedBlurPassPlan(HALF, 36) // radius 72
        expect(plan.activeHalf).toBe(HALF)
        expect(plan.stride).toBeCloseTo(108 / HALF, 9)
        const shape = buildFixedWeights(HALF)
        for (let i = 0; i < plan.weights.length; i++) expect(approx(plan.weights[i], shape[i], 1e-12)).toBe(true)
        // Gaussian tails: the outermost tap is ~exp(-4.5) of the centre (a box would be ~1).
        expect(plan.weights[0] / plan.weights[HALF]).toBeLessThan(0.02)
        expect(approx(plan.weights.reduce((a, b) => a + b, 0), 1, 1e-9)).toBe(true)
    })

    it('tap budget is fixed: never more than 2·halfKernel + 1 taps, whatever the radius', () => {
        for (const sigma of [0.001, 1, 8, 50, 500]) {
            const plan = buildFixedBlurPassPlan(HALF, sigma)
            expect(plan.activeHalf).toBeLessThanOrEqual(HALF)
            expect(plan.weights).toHaveLength(HALF * 2 + 1)
        }
    })
})

/**
 * The fixed blur runs its Gaussian on a halved copy of the image and brings it back with a
 * smooth upsample (kit/blur.ts, "Fixed blur"). What it must keep is the size a radius has always
 * given, the Gaussian's shape, and the image's edge repeated past its borders. The kernels'
 * arithmetic is walked here on the CPU, along one axis, against a direct Gaussian of the same
 * size over the full-resolution row.
 */
describe('fixed blur — the plan: a level, and what is left for the Gaussian there', () => {
    const LEVEL_MIN_VARIANCE = 2.25
    const defaultLevels = fixedBlurLevels(DEFAULT_COMPUTE_WIDTH, DEFAULT_COMPUTE_HEIGHT)
    const planFor = (pixelRadius: number, inputWidth: number, inputHeight: number, computeWidth = DEFAULT_COMPUTE_WIDTH, computeHeight = DEFAULT_COMPUTE_HEIGHT) =>
        planFixedBlur({
            halfKernel: HALF, inputWidth, inputHeight, computeWidth, computeHeight,
            levelCount: fixedBlurLevels(computeWidth, computeHeight).length, pixelRadius,
        })
    /** Variance of an axis' taps, in level pixels². */
    const tapVariance = (axis: FixedBlurAxis): number => {
        let m2 = 0
        for (const pair of axis.pairs) m2 += 2 * pair.weight * pairSecondMoment(pair)
        return m2
    }
    // A read between texels k and k+1, `f` of the way to the second, weights them (1-f) and f
    const pairSecondMoment = (pair: {offset: number}): number => {
        const k = Math.floor(pair.offset)
        const f = pair.offset - k
        return (1 - f) * k * k + f * (k + 1) * (k + 1)
    }
    /** The whole chain's variance along one axis, in compute pixels². */
    const chainVariance = (axis: FixedBlurAxis, level: number, direct: boolean): number => {
        let variance = direct ? 0 : 1 / 12
        for (let k = 0; k < level; k++) variance += 0.75 * 4 ** k
        variance += tapVariance(axis) * 4 ** level
        if (level > 0) variance += (1 / 3) * 4 ** level
        return variance
    }

    it('levels halve the compute grid, rounding up, until the short edge would pass under four', () => {
        expect(defaultLevels.map((l) => `${l.width}x${l.height}`)).toEqual(['1024x640', '512x320', '256x160', '128x80', '64x40', '32x20', '16x10', '8x5'])
        expect(fixedBlurLevels(1001, 563).slice(0, 4)).toEqual([{width: 1001, height: 563}, {width: 501, height: 282}, {width: 251, height: 141}, {width: 126, height: 71}])
        expect(fixedBlurLevels(6, 6)).toEqual([{width: 6, height: 6}])
    })

    it('axis taps: normalized, the variance asked for, each read between two neighbouring texels', () => {
        for (const variance of [0.02, 0.3, 1, 1.7, 2.25, 4.4, 8.9, 30, 200]) {
            const axis = gaussianAxisTaps(variance)
            const sum = axis.centre + axis.pairs.reduce((a, p) => a + 2 * p.weight, 0)
            expect(sum).toBeCloseTo(1, 12)
            expect(tapVariance(axis)).toBeCloseTo(variance, 6)
            axis.pairs.forEach((pair, i) => {
                expect(pair.offset).toBeGreaterThanOrEqual(2 * i + 1)
                expect(pair.offset).toBeLessThanOrEqual(2 * i + 2)
                expect(pair.weight).toBeGreaterThan(0)
            })
            // 3σ of texels a side, two to a read
            expect(axis.pairs.length).toBe(Math.ceil(Math.ceil(3 * Math.sqrt(variance)) / 2))
        }
        expect(gaussianAxisTaps(0)).toEqual({centre: 1, pairs: []})
    })

    it('axis taps past the cap stay normalized and as wide as the taps can be made', () => {
        const axis = gaussianAxisTaps(1e6)
        expect(axis.pairs.length).toBe(32)
        expect(axis.centre + axis.pairs.reduce((a, p) => a + 2 * p.weight, 0)).toBeCloseTo(1, 12)
        // 64 texels a side at equal weight: variance 64·65/3
        expect(tapVariance(axis)).toBeGreaterThan(0.95 * (64 * 65) / 3)
    })

    it('fixedBlurPassVariance is the size of the direct pass: σ² less its 3σ cut, plus a run per tap once spread', () => {
        // Stride 1: the truncated, renormalized taps (about 3% under σ²)
        for (const sigma of [1, 2, 5, 8]) {
            const v = fixedBlurPassVariance(HALF, sigma)
            expect(v).toBeLessThan(sigma * sigma)
            expect(v).toBeGreaterThan(0.94 * sigma * sigma)
        }
        // Spread out: the comb's variance plus the run each tap stands for
        const plan = buildFixedBlurPassPlan(HALF, 36)
        let comb = 0
        for (let i = -HALF; i <= HALF; i++) comb += plan.weights[i + HALF] * i * i
        expect(fixedBlurPassVariance(HALF, 36)).toBeCloseTo(comb * plan.stride ** 2 + plan.stride ** 2 / 12, 9)
    })

    it('the chain is as wide as the direct pass was, on both axes, at every radius and canvas', () => {
        const canvases: [number, number][] = [[2880, 1800], [1440, 900], [1024, 640], [800, 1600], [3000, 700], [390, 844]]
        for (const [w, h] of canvases) {
            const direct = w === DEFAULT_COMPUTE_WIDTH && h === DEFAULT_COMPUTE_HEIGHT
            for (const radius of [1.5, 3.6, 9, 17, 18, 25, 36, 54, 72, 150, 400]) {
                const plan = planFor(radius, w, h)
                const sigma = radius * 0.5
                const scaleX = w / DEFAULT_COMPUTE_WIDTH
                const scaleY = h / DEFAULT_COMPUTE_HEIGHT
                const targetX = fixedBlurPassVariance(HALF, sigma) / scaleX ** 2
                const targetY = fixedBlurPassVariance(HALF, sigma / scaleY)
                // What the steps around the Gaussian spread on their own: the blur can't be narrower
                const floor = chainVariance({centre: 1, pairs: []}, plan.level, direct)
                expect(chainVariance(plan.x, plan.level, direct)).toBeCloseTo(Math.max(targetX, floor), 5)
                expect(chainVariance(plan.y, plan.level, direct)).toBeCloseTo(Math.max(targetY, floor), 5)
                // The level is the coarsest that leaves the narrower axis wide enough
                const narrow = Math.min(targetX, targetY)
                if (plan.level > 0) expect(narrow / 4 ** plan.level).toBeGreaterThanOrEqual(LEVEL_MIN_VARIANCE)
                if (plan.level < defaultLevels.length - 1) expect(narrow / 4 ** (plan.level + 1)).toBeLessThan(LEVEL_MIN_VARIANCE)
            }
        }
    })

    it('the Gaussian stays a few reads wide: nine texels a side at most on a canvas shaped like the grid', () => {
        for (let radius = 0.5; radius <= 600; radius *= 1.07) {
            const plan = planFor(radius, 2880, 1800)
            expect(plan.x.pairs.length).toBeLessThanOrEqual(5)
            expect(plan.y.pairs.length).toBeLessThanOrEqual(5)
        }
    })

    it('averages each compute pixel\'s whole share of the input, unless the blur is narrower than that', () => {
        // 2880 px across the 1024 px grid: a compute pixel covers 2.8125 input texels a side
        const scale = 2880 / 1024
        for (const radius of [4, 9, 18, 72, 300]) {
            const plan = planFor(radius, 2880, 1800)
            expect(plan.area.x).toBeCloseTo(scale, 10)
            expect(plan.area.y).toBeCloseTo(scale, 10)
        }
        // Radius 1 asks for less than that box spreads by: the box shrinks until its own spread
        // (side² / 12) is the blur's, and the Gaussian has nothing left to do
        const narrow = planFor(1, 2880, 1800)
        expect(narrow.level).toBe(0)
        expect(narrow.x.pairs.length).toBe(0)
        expect(narrow.y.pairs.length).toBe(0)
        expect(narrow.area.x).toBeGreaterThan(1)
        expect(narrow.area.x).toBeLessThan(scale)
        expect(narrow.area.x ** 2 / 12).toBeCloseTo(fixedBlurPassVariance(HALF, 0.5), 9)
        // Rows were never blurred at a radius this small (their pass ran on the compute grid,
        // where it is a fraction of a row): one texel, the row's own
        expect(narrow.area.y).toBe(1)
        // Never under one texel
        const tiny = planFor(0.05, 2880, 1800)
        expect(tiny.area).toEqual({x: 1, y: 1})
        // An input no finer than the grid has nothing to average
        expect(planFor(1, 512, 320).area).toEqual({x: 0.5, y: 0.5})
        expect(planFor(40, 1024, 640).area).toEqual({x: 1, y: 1})
    })

    it('hands the Gaussian exactly what the smaller box left', () => {
        // Radii across the point where the box stops shrinking: box + taps is the pass's spread
        for (const radius of [1.5, 2, 2.5, 3, 3.5, 4, 5, 6]) {
            const plan = planFor(radius, 2880, 2880, 1024, 1024)
            const scale = 2880 / 1024
            const target = fixedBlurPassVariance(HALF, radius * 0.5) / (scale * scale)
            const box = (plan.area.x / scale) ** 2 / 12
            expect(plan.level).toBe(0)
            if (plan.area.x < scale) expect(tapVariance(plan.x)).toBe(0)
            else expect(box + tapVariance(plan.x)).toBeCloseTo(target, 6)
            expect(box + tapVariance(plan.x)).toBeLessThanOrEqual(target + 1e-9)
        }
    })
})

describe('fixed blur — the kernels\' arithmetic along one axis, against a direct Gaussian', () => {
    const PAD = 2
    /** A level: `pad` texels before index 0 of the image, clamped reads past either end. */
    interface Level {values: number[]; pad: number}
    const texel = (level: Level, k: number): number => level.values[Math.min(Math.max(k + level.pad, 0), level.values.length - 1)]
    /** A bilinear read at `x` in the level's texel edges (texel k spans [k, k+1)). */
    const bilinear = (level: Level, x: number): number => {
        const c = x - 0.5
        const k = Math.floor(c)
        const f = c - k
        return texel(level, k) * (1 - f) + texel(level, k + 1) * f
    }
    /** kernelArea: each texel the mean of the source it covers, the padding included. */
    function areaDown(row: number[], scale: number, size: number, box: number = scale): Level {
        const src: Level = {values: row, pad: 0}
        const values: number[] = []
        for (let i = -PAD; i < size + PAD; i++) {
            const lo = (i + 0.5) * scale - box * 0.5
            const hi = lo + box
            const pairs = Math.ceil((Math.ceil(hi) - Math.floor(lo)) * 0.5)
            let sum = 0
            for (let j = 0; j < pairs; j++) {
                const k = Math.floor(lo) + j * 2
                const a = Math.max(Math.min(hi, k + 1) - Math.max(lo, k), 0)
                const b = Math.max(Math.min(hi, k + 2) - Math.max(lo, k + 1), 0)
                const w = a + b
                sum += bilinear(src, k + 0.5 + b / Math.max(w, 1e-6)) * w
            }
            values.push(sum / box)
        }
        return {values, pad: PAD}
    }
    /** kernelHalve: two reads ¾ of a texel either side of the middle of the texel's two source texels. */
    function halve(src: Level, size: number): Level {
        const values: number[] = []
        for (let i = -PAD; i < size + PAD; i++) {
            const u = i * 2 + 1
            values.push((bilinear(src, u - 0.75) + bilinear(src, u + 0.75)) * 0.5)
        }
        return {values, pad: PAD}
    }
    /** kernelGauss: the centre texel, then a read either side per pair. */
    function gauss(src: Level, size: number, axis: FixedBlurAxis, pad: number): Level {
        const values: number[] = []
        for (let i = -pad; i < size + pad; i++) {
            let sum = texel(src, i) * axis.centre
            for (const pair of axis.pairs) sum += (bilinear(src, i + 0.5 + pair.offset) + bilinear(src, i + 0.5 - pair.offset)) * pair.weight
            values.push(sum)
        }
        return {values, pad}
    }
    /** kernelUpsample: the cubic B-spline through two bilinear reads. */
    function upsample(src: Level, size: number, scale: number): number[] {
        const out: number[] = []
        for (let i = 0; i < size; i++) {
            const p = (i + 0.5) * scale - 0.5
            const b = Math.floor(p)
            const f = p - b
            const w0 = (1 - f) ** 3 / 6
            const w1 = (3 * f ** 3 - 6 * f ** 2 + 4) / 6
            const w3 = f ** 3 / 6
            const w2 = 1 - w0 - w1 - w3
            const g0 = w0 + w1
            const g1 = w2 + w3
            out.push(bilinear(src, b - 0.5 + w1 / g0) * g0 + bilinear(src, b + 1.5 + w3 / g1) * g1)
        }
        return out
    }
    /** The blur along one axis, as the compute steps run it. */
    function run(row: number[], computeSize: number, pixelRadius: number): {out: number[]; variance: number; level: number} {
        const scale = row.length / computeSize
        const sizes = [computeSize]
        while (sizes.length < 9 && Math.ceil(sizes[sizes.length - 1] / 2) >= 4) sizes.push(Math.ceil(sizes[sizes.length - 1] / 2))
        // A square image: both axes plan alike
        const plan = planFixedBlur({
            halfKernel: HALF, inputWidth: row.length, inputHeight: row.length, computeWidth: computeSize, computeHeight: computeSize,
            levelCount: sizes.length, pixelRadius,
        })
        let level = areaDown(row, scale, computeSize, plan.area.x)
        for (let k = 1; k <= plan.level; k++) level = halve(level, sizes[k])
        const variance = fixedBlurPassVariance(HALF, pixelRadius * 0.5)
        if (plan.level === 0) return {out: gauss(level, computeSize, plan.x, 0).values, variance, level: 0}
        const blurred = gauss(level, sizes[plan.level], plan.x, PAD)
        return {out: upsample(blurred, computeSize, 1 / 2 ** plan.level), variance, level: plan.level}
    }

    // erf to 1.5e-7 (Abramowitz & Stegun 7.1.26)
    const erf = (x: number): number => {
        const t = 1 / (1 + 0.3275911 * Math.abs(x))
        const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x)
        return x < 0 ? -y : y
    }
    const cdf = (x: number): number => 0.5 * (1 + erf(x / Math.SQRT2))
    /** The row (texels as unit boxes, its ends repeated) under a true Gaussian, read at each compute pixel's centre. */
    function direct(row: number[], computeSize: number, variance: number): number[] {
        const scale = row.length / computeSize
        const sigma = Math.sqrt(variance)
        const reach = Math.ceil(sigma * 6) + 1
        const out: number[] = []
        for (let i = 0; i < computeSize; i++) {
            const x = (i + 0.5) * scale
            const first = Math.floor(x) - reach
            let sum = cdf((first - x) / sigma) * row[Math.min(Math.max(first, 0), row.length - 1)]
            for (let k = first; k <= first + 2 * reach; k++) {
                const weight = cdf((k + 1 - x) / sigma) - cdf((k - x) / sigma)
                sum += weight * row[Math.min(Math.max(k, 0), row.length - 1)]
            }
            sum += (1 - cdf((first + 2 * reach + 1 - x) / sigma)) * row[Math.min(Math.max(first + 2 * reach + 1, 0), row.length - 1)]
            out.push(sum)
        }
        return out
    }
    const worst = (a: number[], b: number[]): number => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0)

    // 1440 texels onto 512 compute pixels: the 2.8125 a 2880-wide canvas has on the default grid
    const SIZE = 1440
    const COMPUTE = 512
    const step = Array.from({length: SIZE}, (_, i) => (i < 613 ? 0.1 : 0.9))
    const ramp = Array.from({length: SIZE}, (_, i) => 0.2 + (0.6 * i) / SIZE)
    // Different ends, so the repeated edge shows: bright on the left, dark on the right
    const lit = Array.from({length: SIZE}, (_, i) => (i < 40 ? 1 : i > SIZE - 9 ? 0 : 0.5 + 0.3 * Math.sin(i * 0.05)))
    const RADII = [9, 17, 18, 30, 47, 72, 150, 300]

    it('uses every level it can for these radii', () => {
        expect(RADII.map((radius) => run(step, COMPUTE, radius).level)).toEqual([0, 0, 1, 1, 2, 3, 4, 5])
    })

    it('keeps a flat row flat and a ramp a ramp (away from the ends)', () => {
        const flat = new Array<number>(SIZE).fill(0.37)
        for (const radius of RADII) {
            for (const v of run(flat, COMPUTE, radius).out) expect(v).toBeCloseTo(0.37, 10)
            const {out, variance} = run(ramp, COMPUTE, radius)
            // Everything the blur reaches from the ends, where the ramp stops being one
            const margin = Math.ceil((6 * Math.sqrt(variance)) / (SIZE / COMPUTE)) + 4
            // The ramp's value at the compute pixel's centre (texel i is the ramp at i + 0.5). To
            // five places: the row is a staircase of texels, which a mean over 2.8 of them follows
            // to within a few millionths.
            const scale = SIZE / COMPUTE
            for (let i = margin; i < COMPUTE - margin; i++) expect(out[i]).toBeCloseTo(0.2 + (0.6 * ((i + 0.5) * scale - 0.5)) / SIZE, 5)
        }
    })

    it('matches a direct Gaussian of the same size across a hard step', () => {
        for (const radius of RADII) {
            const {out, variance} = run(step, COMPUTE, radius)
            // A step of 0.8. Widest of the mark where the Gaussian is narrowest on its level (a
            // radius of 9 on the compute grid itself: 1.2 of an 8-bit level); a third of a level
            // or less from radius 17 up.
            const off = worst(out, direct(step, COMPUTE, variance))
            expect(off).toBeLessThan(1.5 / 255)
            if (radius >= 17) expect(off).toBeLessThan(0.5 / 255)
        }
    })

    it('repeats the row\'s ends past its borders, like a pass over the full-resolution row', () => {
        for (const radius of RADII) {
            const {out, variance} = run(lit, COMPUTE, radius)
            const reference = direct(lit, COMPUTE, variance)
            expect(worst(out, reference)).toBeLessThan(0.75 / 255)
            // Wide enough to pull the end toward the rest of the row, it still starts from the edge value
            if (radius >= 72) {
                expect(out[0]).toBeGreaterThan(0.6)
                expect(out[COMPUTE - 1]).toBeLessThan(0.4)
            }
        }
    })

    it('a radius under one compute pixel is a box about each pixel\'s centre, as wide as the radius asks', () => {
        const scale = SIZE / COMPUTE
        const EDGE = 613
        const hard = Array.from({length: SIZE}, (_, i) => (i < EDGE ? 0 : 1))
        const boxSide = (radius: number): number => Math.min(scale, Math.max(1, Math.sqrt(12 * fixedBlurPassVariance(HALF, radius * 0.5))))
        for (const radius of [0.05, 0.6, 1, 1.4]) {
            const side = boxSide(radius)
            const {out, level} = run(hard, COMPUTE, radius)
            expect(level).toBe(0)
            // Each pixel is the share of its box past the edge: nothing else is mixed in
            for (let i = 0; i < COMPUTE; i++) {
                const centre = (i + 0.5) * scale
                expect(out[i]).toBeCloseTo(Math.min(1, Math.max(0, (centre + side / 2 - EDGE) / side)), 9)
            }
        }
        // The smallest box is one texel: the input read at the pixel's centre
        expect(boxSide(0.05)).toBe(1)
        expect(boxSide(1)).toBeGreaterThan(1.5)
        expect(boxSide(1.4)).toBeLessThan(scale)
    })

    it('an odd level hangs over the edge without shifting the picture', () => {
        // 501 compute pixels: levels 251, 126, 63, each rounding up
        for (const radius of [18, 47, 72, 150]) {
            const {out, variance} = run(lit, 501, radius)
            expect(worst(out, direct(lit, 501, variance))).toBeLessThan(0.75 / 255)
        }
    })
})

describe('WGSL resolve snapshots (GPU-free)', () => {
    it('fixed Gaussian — area average, halve, one axis of the Gaussian, upsample', () => {
        const g = buildFixedBlurGraph()
        expect(tgpu.resolve([g.resampleLayout, g.kernelArea], {names: 'strict'})).toMatchSnapshot('fixed-area')
        expect(tgpu.resolve([g.resampleLayout, g.kernelHalve], {names: 'strict'})).toMatchSnapshot('fixed-halve')
        expect(tgpu.resolve([g.gaussLayout, g.kernelGauss], {names: 'strict'})).toMatchSnapshot('fixed-gauss')
        expect(tgpu.resolve([g.resampleLayout, g.kernelUpsample], {names: 'strict'})).toMatchSnapshot('fixed-upsample')
    })

    it('per-pixel Gaussian — the radius map picks a level per pixel, one gather reads it', () => {
        const g = buildVariableBlurGraph()
        const wgsl = tgpu.resolve([g.layout, g.kernel], {names: 'strict'})
        expect(wgsl).toMatch(/fn variableBlur\(/)
        // Seven levels, each read by the one gather loop handed that level's texture
        expect((wgsl.match(/variableBlurLevel\(level\d, /g) ?? []).length).toBe(7)
        // A texel's weight is the one before it times a running ratio: the loops hold no exp,
        // and one read (two texels) per step
        const loops = wgsl.slice(wgsl.indexOf('for (var jy'), wgsl.indexOf('return (sum'))
        expect(loops).not.toMatch(/exp\(/)
        expect((loops.match(/textureSampleLevel\(/g) ?? []).length).toBe(1)
        // A blur narrower than the grid's own average mixes the input itself back in
        expect(wgsl).toMatch(/textureSampleLevel\(src, samp/)
        // The jitter dial moves the Gaussian's centre (the pixel's own at 0)
        expect(wgsl).toMatch(/\(\*p\)\.jitter\)/)
        expect(wgsl).not.toMatch(/dispersion\)/)
        expect(wgsl).toMatchSnapshot('variable')
    })

    it('per-pixel Gaussian (chromatic) — three gathers, red/blue radii spread by dispersion', () => {
        const g = buildVariableBlurGraph({chromatic: true})
        const wgsl = tgpu.resolve([g.layout, g.kernel], {names: 'strict'})
        expect(wgsl).toMatch(/fn variableBlurChromatic\(/)
        expect(wgsl).toMatch(/\(1f \+ \(\*p\)\.dispersion\)/)
        expect(wgsl).toMatch(/\(1f - \(\*p\)\.dispersion\)/)
        expect((wgsl.match(/variableBlurGather\(at, /g) ?? []).length).toBe(3)
        // Alpha is the widest of the three blurs' coverage, so no channel outgrows it (a red/blue
        // blur spread past green would otherwise blow out when unpremultiplied over transparency).
        expect(wgsl).toMatch(/max\(max\(red\.w, green\.w\), blue\.w\)/)
        expect(wgsl).toMatchSnapshot('variable-chromatic')
    })
})

describe('per-pixel blur — what a radius means, and the level it reads', () => {
    it('a radius spreads as the comb it was measured against did: sigma a third of it, cut at three', () => {
        // A Gaussian with sigma = radius / 3, cut at 3 sigma, has 0.973 of the uncut variance
        expect(variableBlurSpread(24)).toBeCloseTo(0.1082, 3)
        expect(variableBlurSpread(14)).toBeCloseTo(0.1082, 2)
        expect(variableBlurSpread(24)).toBeLessThan(1 / 9)
        // More taps on the comb only refine it
        expect(Math.abs(variableBlurSpread(48) - variableBlurSpread(24))).toBeLessThan(5e-4)
    })

    it('reads the grid for a small radius and a coarser level for every doubling past that', () => {
        const canvas = {halfKernel: 24, inputWidth: 2880, inputHeight: 1800, computeWidth: 1024, computeHeight: 640}
        expect(variableBlurLevel(0, canvas)).toBe(0)
        expect(variableBlurLevel(4, canvas)).toBe(0)
        const levels = [9, 18, 36, 72, 144, 288].map((r) => variableBlurLevel(r, canvas))
        for (let i = 1; i < levels.length; i++) expect(levels[i] - levels[i - 1]).toBe(1)
        // Never past the coarsest of the seven levels the kernel binds
        expect(variableBlurLevel(1e5, canvas)).toBe(6)
        // A small grid has fewer levels than that
        expect(variableBlurLevel(1e5, {...canvas, computeWidth: 64, computeHeight: 40})).toBe(fixedBlurLevels(64, 40).length - 1)
    })

    it('leaves the Gaussian between 0.36 and 2.2 texels² wide on the level it picks', () => {
        const canvas = {halfKernel: 24, inputWidth: 2880, inputHeight: 1800, computeWidth: 1024, computeHeight: 640}
        const scale = 2880 / 1024
        for (let r = 6; r <= 300; r += 0.5) {
            const level = variableBlurLevel(r, canvas)
            const rest = Math.max(r * r * variableBlurSpread(24) / (scale * scale) - 1 / 12, 0)
            const left = (rest + 0.25) / 4 ** level - 0.25
            if (level > 0) expect(left).toBeGreaterThanOrEqual(0.36 - 1e-9)
            expect(left).toBeLessThan(2.2)
        }
    })

    it('a canvas the size of the grid is read in place: no average to allow for', () => {
        const direct = {halfKernel: 24, inputWidth: 1024, inputHeight: 640, computeWidth: 1024, computeHeight: 640}
        const scaled = {...direct, inputWidth: 1025}
        // 2.1 px: variance 0.477 with nothing taken off reaches level... still the grid
        expect(variableBlurLevel(2.1, direct)).toBe(0)
        // The same radius on both: the direct one never reads a finer level than the averaged one
        for (const r of [3, 5, 8, 13, 21, 34]) expect(variableBlurLevel(r, direct)).toBeGreaterThanOrEqual(variableBlurLevel(r, scaled))
    })
})

// ═══════════════════════════════════════════════════════════════════════════════════════
// Phase 11 additions: tap gather, map-radius plumbing, bloom extract.
// ═══════════════════════════════════════════════════════════════════════════════════════

describe('gaussianTapWeights — CPU golden + the bit-exactness contract', () => {
    it('reproduces the hand-written (sigma 0.8, 32 tap) table BIT-for-bit', () => {
        // The three motion blurs shipped this literal expression. The weights are emitted into the
        // WGSL at full double precision, so anything short of bit-equality moves their snapshots.
        const raw = Array.from({length: 32}, (_, i) => {
            const t = (i / 31 - 0.5) * 2
            return Math.exp((-0.5 * t * t) / 0.64)
        })
        const sum = raw.reduce((a, b) => a + b)
        const expected = raw.map((w) => w / sum)
        const actual = gaussianTapWeights(32, 0.8)
        expect(actual).toHaveLength(32)
        for (let i = 0; i < 32; i++) expect(Object.is(actual[i], expected[i])).toBe(true)
    })

    it('normalized, symmetric, peaked at the centre', () => {
        const w = gaussianTapWeights(9, 1)
        expect(approx(w.reduce((a, b) => a + b, 0), 1, 1e-12)).toBe(true)
        for (let i = 0; i < 4; i++) expect(approx(w[i], w[8 - i])).toBe(true)
        expect(w[4]).toBeGreaterThan(w[3])
    })

    it('σ² is rounded to 15 significant digits, so 0.8 divides by exactly 0.64', () => {
        // `0.8 * 0.8` is 0.6400000000000001 — the rounding is what makes the migration Gate A.
        const rounded = gaussianTapWeights(3, 0.8)
        const naive = (() => {
            const raw = [-1, 0, 1].map((t) => Math.exp((-0.5 * t * t) / (0.8 * 0.8)))
            const sum = raw.reduce((a, b) => a + b)
            return raw.map((w) => w / sum)
        })()
        expect(Object.is(rounded[0], naive[0])).toBe(false)
    })
})

describe('unrolledTapGather — flat weighted sum, no control flow', () => {
    /** A minimal Expr stand-in that records the algebra instead of emitting WGSL. */
    type Rec = {readonly s: string; mul(w: number): Rec; add(o: Rec): Rec; member(c: string): Rec}
    const rec = (s: string): Rec => ({
        s,
        mul: (w: number) => rec(`(${s} * ${w})`),
        add: (o: Rec) => rec(`(${s} + ${o.s})`),
        member: (c: string) => rec(`${s}.${c}`),
    })

    it('left-folds in tap order (float addition is not associative)', () => {
        const out = unrolledTapGather({
            weights: [0.25, 0.5, 0.25],
            tapCoord: (i) => rec(`uv${i}`) as never,
            sample: (coord) => rec(`tex(${(coord as unknown as Rec).s})`) as never,
        }) as unknown as Rec
        expect(out.s).toBe('(((tex(uv0) * 0.25) + (tex(uv1) * 0.5)) + (tex(uv2) * 0.25))')
    })

    it('a component selector reduces each tap before weighting (DropShadow alpha path)', () => {
        const out = unrolledTapGather({
            weights: [1, 2],
            tapCoord: (i) => rec(`uv${i}`) as never,
            sample: (coord) => rec(`tex(${(coord as unknown as Rec).s})`) as never,
            component: 'a',
        }) as unknown as Rec
        expect(out.s).toBe('((tex(uv0).a * 1) + (tex(uv1).a * 2))')
    })
})

describe('map-radius plumbing', () => {
    it('the field groups spread in the order the fill kernels declared them', () => {
        expect(Object.keys(MAP_SOURCE_DIM_FIELDS)).toEqual(['inputWidth', 'inputHeight'])
        expect(Object.keys(REMAP_WINDOW_FIELDS)).toEqual(['inputMin', 'inputMax', 'outputMin', 'outputMax', 'curve'])
    })

    it('mapSourceScalar memoizes per channel and emits one distinct fn each', () => {
        const channels = ['luminance', 'luminanceInverted', 'alpha', 'alphaInverted'] as const
        for (const c of channels) expect(mapSourceScalar(c)).toBe(mapSourceScalar(c))
        const wgsl = channels.map((c) => tgpu.resolve([mapSourceScalar(c)], {names: 'strict'}))
        expect(new Set(wgsl).size).toBe(4)
        expect(wgsl[0]).toMatch(/dot\(sample\.xyz/)
        expect(wgsl[2]).toMatch(/sample\.w/)
        // Names are distinct so two channels can coexist in one tree without colliding.
        expect(wgsl[0]).toMatch(/mapSourceScalar_luminance/)
        expect(wgsl[3]).toMatch(/mapSourceScalar_alphaInverted/)
    })

    it('applyRemapWindow is CPU-executable and matches the fragment path', () => {
        const remap = (raw: number, inMin: number, inMax: number, outMin: number, outMax: number, curve: number) => {
            const range = Math.max(inMax - inMin, 0.0001)
            const n = Math.min(1, Math.max(0, (raw - inMin) / range))
            const eased = Math.pow(n, Math.pow(2, -curve * 2))
            return outMin + (outMax - outMin) * eased
        }
        const cases: [number, number, number, number, number, number][] = [
            [0.5, 0, 1, 0, 100, 0],
            [0.25, 0, 1, 10, 50, 1],
            [0.9, 0.2, 0.8, 0, 36, -1],
            [0.5, 0.5, 0.5, 0, 10, 0], // zero-width input window → guarded divide
        ]
        for (const c of cases) {
            expect(applyRemapWindow(...c) as unknown as number).toBeCloseTo(remap(...c), 4)
        }
    })

    it('remapWindowValues carries exactly the five window fields', () => {
        const w = {inputMin: 0.1, inputMax: 0.9, outputMin: 2, outputMax: 8, curve: -0.5}
        expect(remapWindowValues({...w, extra: 1} as never)).toEqual(w)
    })
})

describe('bloom extract graphs (GPU-free)', () => {
    it('uniform-radius extract resolves, names its kernel, writes the bright buffer and no radius map', () => {
        const g = buildBloomExtractGraph(1024, 640, 'testBloomExtract')
        const wgsl = tgpu.resolve([g.layout, g.kernel], {names: 'strict'})
        expect(wgsl).toMatch(/fn testBloomExtract/)
        expect(wgsl).toMatch(/bloomExtractSoftKnee/)
        // One radius for the frame is the fixed blur's, set on the CPU
        expect('blurMap' in g.layout.entries).toBe(false)
        expect((wgsl.match(/textureStore/g) ?? []).length).toBe(1)
        expect(wgsl).toMatchSnapshot('bloom-extract-uniform')
    })

    it('map-driven extract adds the source tap and the shared remap', () => {
        const g = buildBloomExtractMapGraph(1024, 640, 'testBloomExtractMap', 'alpha')
        const wgsl = tgpu.resolve([g.layout, g.kernel], {names: 'strict'})
        expect(wgsl).toMatch(/fn testBloomExtractMap/)
        expect(wgsl).toMatch(/mapSourceScalar_alpha/)
        expect(wgsl).toMatch(/applyRemapWindow/)
        expect(wgsl).toMatchSnapshot('bloom-extract-map')
    })

    it('bloomExtractSoftKnee area-averages a 4×4 footprint and soft-knees the threshold', () => {
        const wgsl = tgpu.resolve([bloomExtractSoftKnee], {names: 'strict'})
        expect((wgsl.match(/for \(/g) ?? []).length).toBe(2) // the 4×4 grid
        expect(wgsl).toMatch(/0\.0625f/) // 1/16, the area average
        expect(wgsl).toMatch(/dot\(sample\.xyz/) // luminance-normalized mask
    })
})

describe('aspectAwareComputeRes', () => {
    it('caps the LONGER edge and derives the other from the aspect', () => {
        expect(aspectAwareComputeRes(1920, 1080)).toEqual({width: 1024, height: 576})
        expect(aspectAwareComputeRes(1080, 1920)).toEqual({width: 576, height: 1024})
        expect(aspectAwareComputeRes(1000, 1000)).toEqual({width: 1024, height: 1024})
    })

    it('never returns a degenerate size (a canvas can initialize at zero height)', () => {
        expect(aspectAwareComputeRes(1, 0).width).toBeGreaterThanOrEqual(8)
        expect(aspectAwareComputeRes(1, 0).height).toBeGreaterThanOrEqual(8)
        expect(aspectAwareComputeRes(1, 100000)).toEqual({width: 8, height: 1024})
    })
})
