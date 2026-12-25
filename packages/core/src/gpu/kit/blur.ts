/**
 * GPU compute-based separable Gaussian blur.
 *
 * Compute resolution is decoupled from canvas resolution: storage textures allocate once at
 * a fixed compute size and never reallocate on resize. The fragment shader bilinear-samples
 * the result at canvas resolution. Resize-time work is one small uniform write (input canvas
 * dimensions) — no pipeline rebuild, no texture realloc, no main-thread freeze regardless of
 * resize speed or scale.
 *
 * This mirrors how real-time bloom shaders in games operate (typically at 0.5× canvas
 * resolution) — the blur smooths over any resolution loss in its own output. Sharp content
 * stays at canvas resolution because the fragment shader composites the canvas-resolution
 * source with the compute-resolution blur.
 *
 * Shared utility used by Glass, Blur, ProgressiveBlur, TiltShift, ChannelBlur, and Glow.
 *
 * ── Implementation notes ──────────────────────────────────────────────────────────────────
 * • 2D guarded dispatch. Dispatch a 2D `(computeWidth, computeHeight)` grid ([16,16] workgroups)
 *   so `(cx, cy)` arrive as clean u32 thread coordinates. A flat `computeWidth*computeHeight`
 *   count with `(cx, cy)` reconstructed via `idx % cw` / `idx / cw` is unsafe because TGSL always
 *   transpiles `/` to FLOAT division. No manual `If(cy < ch)` guard — the guarded pipeline
 *   provides the bounds check.
 * • Weight arrays are READONLY STORAGE buffers, not uniform. WGSL forbids uniform arrays with
 *   element stride < 16 bytes (`array<f32, N>` has stride 4); TypeGPU emits `var<uniform>
 *   array<f32,N>` as-is, which the device rejects at pipeline creation. Storage arrays are
 *   tightly packed and runtime-indexable.
 * • The truncation/renormalization math (`buildTruncatedWeights`) is a pure, exported helper so
 *   it can be golden-tested on the CPU; the per-frame `updateWeights` closure calls it.
 * • Input texture reaches the kernel as a bind-group TEXTURE layout entry (modern
 *   `{ texture: d.texture2d(d.f32) }` form — the legacy `{ texture: 'float' }` string form
 *   collapses the layout's `Entries` generic to the default and types `layout.$.*` as `unknown`),
 *   read via `std.textureLoad`, NOT a slot or fn argument. The layout is a pure schema so the
 *   kernels resolve GPU-free; only the concrete texture view is runtime.
 * • STORAGE-texture reads take NO mip-level arg: `std.textureLoad(storageTex, coords)` (2 args),
 *   unlike SAMPLED-texture reads `std.textureLoad(sampledTex, coords, level)` (3 args). Passing a
 *   level to a storage read emits invalid WGSL (`textureLoad(texture_storage_2d, coords, 0)`) that
 *   a device rejects.
 */
import tgpu, {type TgpuRoot, type TgpuTexture, type TgpuTextureView, type TgpuBindGroupLayout, type TgpuFn} from 'typegpu'
import * as d from 'typegpu/data'
import * as std from 'typegpu/std'
import {createGuardedCompute, type ComputeStep, type KitComputePipeline} from '../compute'
import type {GpuPassTimer} from '../gpuTimer'
import {call, ZERO} from '../composer'
import type {Expr, GpuComputeNode, GpuFragmentParams, GpuMapInfo, GpuMapWindow, KitTexture} from '../contract'
import {unpremultiplyAlpha} from './blend'
import {computeReuse} from './reuse'
import * as constants from './constants'

/** Degrees → radians (module const; `Math.*` inside a `'use gpu'` body is unproven — kit convention). */
const DEG_TO_RAD = constants.DEG_TO_RAD

const DEFAULT_HALF_KERNEL = 24
/**
 * The widest run (in texels) one tap of a spread-out fixed blur area-weights: past it the run
 * stops growing and small gaps open between taps, which the blur's size hides. Bounds a tap at
 * MAX_TAP_SPAN + 1 loads at huge radii.
 */
const MAX_TAP_SPAN = 8

/** Default compute resolution. ~655k pixels — comparable to 0.5× of a 1080p canvas.
 *  Memory per RGBA32F texture: ~10 MB (~5 MB at rgba16float). Heavy presets (Glow with 4
 *  storage textures) total ~30 MB regardless of canvas size. Callers can override for
 *  memory-tight scenarios or higher quality. */
export const DEFAULT_COMPUTE_WIDTH = 1024
export const DEFAULT_COMPUTE_HEIGHT = 640

/** Storage format of the blurs' levels and final output — `sampled` too, so the levels can be
 *  read filtered and the fragment can bilinear-sample the output.
 *  rgba32float is NOT filterable without float32-filterable; rgba16float is filterable by
 *  default and still holds HDR values well above 1.0. */
const OUTPUT_FORMAT = 'rgba16float' as const
/** Storage format of the variable-blur radius map (caller-written). */
export const BLUR_MAP_FORMAT = 'rgba32float' as const

/**
 * Bindable source-texture forms accepted by the blur (the RTT being blurred). A `TgpuTexture`
 * must carry `sampled` usage; callers may also pass a KitTexture's underlying view.
 */
export type BlurInputTexture = TgpuTextureView | TgpuTexture | GPUTextureView

/**
 * Full symmetric Gaussian weights over the whole kernel (no truncation), normalized to 1.
 * Used by the variable-radius blur, whose per-pixel tap spread is scaled at sample time so the
 * weights describe SHAPE only.
 */
export function buildFixedWeights(halfKernel: number): number[] {
    const sigma = halfKernel / 3
    const size = halfKernel * 2 + 1
    const weights: number[] = []
    let sum = 0
    for (let i = -halfKernel; i <= halfKernel; i++) {
        const w = Math.exp(-(i * i) / (2 * sigma * sigma))
        weights.push(w)
        sum += w
    }
    for (let i = 0; i < size; i++) weights[i] /= sum
    return weights
}

/**
 * Truncated + renormalized Gaussian for one pass. Taps beyond ~3σ contribute nothing visible,
 * so the active half-kernel is `clamp(ceil(3σ), 1, halfKernel)`; weights outside it are zero and
 * the remaining support is renormalized to sum to 1. Returns the full-length weight array (zeros
 * padded outside the active window) plus the active half so the kernel loop walks only that far.
 * Pulled out of the per-frame `updateWeights` closure so it can be golden-tested on the CPU.
 */
export function buildTruncatedWeights(halfKernel: number, sigma: number): {weights: number[]; activeHalf: number} {
    const size = halfKernel * 2 + 1
    const activeHalf = Math.max(1, Math.min(halfKernel, Math.ceil(sigma * 3)))
    const weights = new Array<number>(size).fill(0)
    let total = 0
    for (let i = -halfKernel; i <= halfKernel; i++) {
        if (Math.abs(i) <= activeHalf) {
            const w = Math.exp(-(i * i) / (2 * sigma * sigma))
            weights[i + halfKernel] = w
            total += w
        }
    }
    for (let i = 0; i < size; i++) weights[i] /= total
    return {weights, activeHalf}
}

/**
 * One pass of the FIXED blur, planned in that pass's own sample units (input pixels for H,
 * compute rows for V). The kernel's reach is always 3σ: while 3σ fits in `halfKernel` unit-spaced
 * taps the taps sit 1 unit apart (stride 1, active half `ceil(3σ)`); beyond that the SAME
 * `halfKernel` taps spread out (stride = 3σ / halfKernel, fractional — the kernels linearly
 * interpolate between texels) and the weights describe the full Gaussian at tap spacing, so a
 * large radius stays Gaussian instead of truncating into a box. Tap count — and so cost — never
 * exceeds `2·halfKernel + 1`, whatever the radius or canvas size.
 */
export function buildFixedBlurPassPlan(halfKernel: number, sigma: number): {weights: number[]; activeHalf: number; stride: number} {
    const stride = Math.max(1, (sigma * 3) / halfKernel)
    const {weights, activeHalf} = buildTruncatedWeights(halfKernel, sigma / stride)
    return {weights, activeHalf, stride}
}

export interface GaussianBlurComputeResult {
    /**
     * The blur's compute steps, for the compute dispatcher. One step that dispatches whatever
     * the current radius needs (see `planFixedBlur`), so a caller that holds or copies this
     * array always runs the current plan on the currently bound input (`setInputTexture`).
     */
    computeSteps: ComputeStep[]
    /** rgba16float, storage + sampled. The buffer consumers bilinear-sample at canvas resolution. */
    outputTexture: TgpuTexture
    updateRadius: (pixelRadius: number) => void
    /**
     * Set the blur's size as a variance (input pixels², the same on both axes) rather than a
     * radius: for a caller whose own radius means another size than this blur's does.
     */
    updateVariance: (variance: number) => void
    /** Fixed compute resolution — exposed so callers know the buffer's pixel size. */
    computeWidth: number
    computeHeight: number
    /** Update input-canvas dimensions on resize. Doesn't trigger any rebuild. */
    setInputDimensions: (width: number, height: number) => void
    /**
     * blur-run: (re)bind the source texture the blur reads. Needed when the input is an RTT
     * boundary the composition renders — the pass manager allocates that texture AFTER
     * composition, so the consumer defers the input and binds it here once it exists (and rebinds
     * on recompose). Rebuilds only the bind groups that read it.
     */
    setInputTexture: (input: BlurInputTexture) => void
}

export interface VariableBlurComputeResult {
    computeSteps: ComputeStep[]
    outputTexture: TgpuTexture
    /**
     * rgba32float, storage. Stores the desired blur radius (input/canvas pixels) per compute
     * pixel in its .r channel. The CALLER fills it in their own compute pass by binding it to a
     * `{ storageTexture: d.textureStorage2d(BLUR_MAP_FORMAT, 'write-only') }` layout entry.
     */
    blurMapTexture: TgpuTexture
    computeWidth: number
    computeHeight: number
    setInputDimensions: (width: number, height: number) => void
    /** blur-run: (re)bind the source texture the blur reads (see GaussianBlurComputeResult). */
    setInputTexture: (input: BlurInputTexture) => void
    /**
     * Per-frame detail dials: `jitter` (0–1) offsets each pixel's blur by a fine noise;
     * `dispersion` (signed) is the per-channel radius spread, read only by a graph built with
     * `chromatic: true`. Both reach the GPU with the next dispatch.
     */
    setDetail: (jitter: number, dispersion: number) => void
}

// ── Fixed blur ────────────────────────────────────────────────────────────────────────────────
// A Gaussian's cost per pixel grows with its width, so the wide ones are not run where they are
// wide. The input is first averaged down onto the compute grid (every input texel counted once,
// so a thin line can't fall between taps), then halved until the blur is only a few texels wide
// at that level. The Gaussian runs there, two texels per read, and a smooth (cubic B-spline)
// upsample brings it back to the compute grid. Each of those steps blurs a little itself; the
// Gaussian is given exactly what is left of the spread the radius asks for, so the result is the
// same size as one wide pass. Cost: about a dozen reads per output pixel at any radius, where a
// direct pass reads every texel within reach.
//
// Past the image's edge the blur sees the edge pixels repeated, as a direct pass over the input
// does. A coarse level can't get that from clamped reads of its own edge texel, which is an
// average of everything near the edge, so every level carries LEVEL_PAD texels of the repeated
// edge around the image, made by the same kernels as the rest of it (see LEVEL_PAD).

/**
 * The least spread (variance, in a level's own pixels²) the blur may be left with on the level
 * it runs at. Below it the level is too coarse: what the halving folded down from finer detail
 * would show, and the upsample could no longer follow the curve.
 */
const LEVEL_MIN_VARIANCE = 2.25
/** A level whose shorter edge would drop below this is not built. */
const MIN_LEVEL_EDGE = 4
/** Levels past this are never needed: level 8 of the default grid would be 4×2.5 pixels. */
const MAX_LEVELS = 9
/**
 * Texels of the repeated edge kept around the image on every level. Two is what makes clamped
 * reads exact: a halved texel takes in one and a half source texels past its own two, so the
 * first texel outside the image still has some of the image in it, and the second is the first
 * that is the repeated edge alone. Everything further out equals it, which is what a clamped
 * read returns. The upsample reads two texels past the image at most.
 */
const LEVEL_PAD = 2
/**
 * The most texels a side the Gaussian reads on its level. The level is picked for the axis the
 * blur is narrower on (in level pixels), which needs nine at most; the other axis needs as many
 * times that as the canvas is longer that way than the compute grid is. 64 covers a canvas seven
 * times off the grid's shape; past that the long axis' blur turns boxier, at the right size.
 */
const LEVEL_MAX_HALF = 64
/** Reads either side of the centre the Gaussian's tap table holds: two texels a read. */
const LEVEL_PAIRS = LEVEL_MAX_HALF / 2
/** Variance (output pixels²) of averaging the input over one output pixel. */
const AREA_VARIANCE = 1 / 12
/**
 * Variance (source pixels²) one halving step adds along an axis: its two bilinear reads, ¾ of a
 * texel either side of centre, weight four texels 1-3-3-1.
 */
const HALVE_VARIANCE = 0.75
/** Variance (level pixels²) of the cubic B-spline the upsample reconstructs with. */
const BSPLINE_VARIANCE = 1 / 3

/**
 * The spread (variance, in the pass's own sample units²) of one direct pass at `sigma`: the 3σ
 * comb of {@link buildFixedBlurPassPlan}, each tap standing for a run of texels once the comb
 * spreads out. This is the size a radius has always given, and the size the blur is held to.
 */
export function fixedBlurPassVariance(halfKernel: number, sigma: number): number {
    const {weights, activeHalf, stride} = buildFixedBlurPassPlan(halfKernel, sigma)
    let variance = 0
    for (let i = -activeHalf; i <= activeHalf; i++) variance += weights[i + halfKernel] * i * i
    variance *= stride * stride
    if (stride > 1) {
        const run = Math.min(stride, MAX_TAP_SPAN)
        variance += (run * run) / 12
    }
    return variance
}

/**
 * The sizes of the levels a fixed blur can run at: the compute grid, then halves of it. A texel
 * of level k is exactly 2^k compute pixels a side; an odd size rounds up, its last texel
 * hanging over the image's edge (onto the repeated edge).
 */
export function fixedBlurLevels(computeWidth: number, computeHeight: number): {width: number; height: number}[] {
    const levels = [{width: computeWidth, height: computeHeight}]
    while (levels.length < MAX_LEVELS) {
        const last = levels[levels.length - 1]
        const width = Math.ceil(last.width / 2)
        const height = Math.ceil(last.height / 2)
        if (Math.min(width, height) < MIN_LEVEL_EDGE) break
        levels.push({width, height})
    }
    return levels
}

/** One axis of the Gaussian a fixed blur runs at its level. */
export interface FixedBlurAxis {
    /** Weight of the centre texel. */
    centre: number
    /**
     * The texels either side of the centre, two per read: how far from the centre the read sits
     * (texels; between its two texels by their weights, so bilinear filtering splits it between
     * them exactly) and the weight of the read. The same read is made on both sides.
     */
    pairs: {offset: number; weight: number}[]
}

/**
 * A Gaussian over whole texels whose variance is exactly `variance`: truncated at 3σ like every
 * pass of the blur, with σ solved for so the truncated, renormalized taps still spread by what
 * was asked (a plain 3σ cut comes out about 3% narrow). No more than `maxHalf` texels a side.
 */
export function gaussianAxisTaps(variance: number, maxHalf: number = LEVEL_MAX_HALF): FixedBlurAxis {
    if (!(variance > 1e-5)) return {centre: 1, pairs: []}
    const half = Math.max(1, Math.min(maxHalf, Math.ceil(3 * Math.sqrt(variance))))
    const spread = (sigma: number): number => {
        let sum = 1
        let moment = 0
        for (let k = 1; k <= half; k++) {
            const w = Math.exp(-(k * k) / (2 * sigma * sigma))
            sum += 2 * w
            moment += 2 * w * k * k
        }
        return moment / sum
    }
    // The spread grows with sigma, towards the flat kernel's. Past that the taps can do no more.
    let lo = 0.05
    let hi = 4 * half + 1
    if (spread(hi) > variance) {
        for (let i = 0; i < 48; i++) {
            const mid = (lo + hi) / 2
            if (spread(mid) < variance) lo = mid
            else hi = mid
        }
    }
    const sigma = hi
    const raw = (k: number): number => (k > half ? 0 : Math.exp(-(k * k) / (2 * sigma * sigma)))
    let sum = 1
    for (let k = 1; k <= half; k++) sum += 2 * raw(k)
    const pairs: {offset: number; weight: number}[] = []
    for (let k = 1; k <= half; k += 2) {
        const a = raw(k) / sum
        const b = raw(k + 1) / sum
        const weight = a + b
        if (weight > 0) pairs.push({offset: (k * a + (k + 1) * b) / weight, weight})
    }
    return {centre: 1 / sum, pairs}
}

/** What a fixed blur runs for one radius: the level, and the Gaussian along each axis there. */
export interface FixedBlurPlan {
    /** Index into {@link fixedBlurLevels}: 0 is the compute grid itself. */
    level: number
    x: FixedBlurAxis
    y: FixedBlurAxis
    /**
     * How much of the input each compute pixel averages, in input texels a side: all it covers
     * (the scale) once the blur is at least that wide, less for a narrower one, so a small
     * radius is never blurred by more than it asks for.
     */
    area: {x: number; y: number}
}

/**
 * The side (input texels) of the box a compute pixel averages for a blur of `target` variance
 * (compute pixels²): the box whose own variance is the target, between one texel and the whole
 * pixel. An input no finer than the grid has nothing to average.
 */
function areaFootprint(target: number, scale: number): number {
    if (scale <= 1) return scale
    return Math.min(scale, Math.max(1, Math.sqrt(target / AREA_VARIANCE) * scale))
}

/**
 * Plan a fixed blur of `pixelRadius` input pixels (sigma = radius / 2, as it has always been).
 * Picks the coarsest level that still leaves the blur {@link LEVEL_MIN_VARIANCE} wide on both
 * axes, then gives the Gaussian there what the other steps (the area average, each halving, the
 * upsample) have not already spread.
 */
export function planFixedBlur(config: {
    halfKernel: number
    inputWidth: number
    inputHeight: number
    computeWidth: number
    computeHeight: number
    /** How many levels there are (see {@link fixedBlurLevels}). */
    levelCount: number
    pixelRadius: number
    /** The blur's size given directly, as a variance in input pixels² on both axes. Overrides the radius. */
    variance?: number
}): FixedBlurPlan {
    const {halfKernel, inputWidth, inputHeight, computeWidth, computeHeight} = config
    const sigma = Math.max(config.pixelRadius * 0.5, 0.001)
    const scaleX = inputWidth / computeWidth
    const scaleY = inputHeight / computeHeight
    // In compute pixels². The direct blur planned its H pass in input pixels and its V pass in
    // compute rows, and that is how each axis' size is defined.
    const targetX = (config.variance ?? fixedBlurPassVariance(halfKernel, sigma)) / (scaleX * scaleX)
    const targetY = config.variance !== undefined
        ? config.variance / (scaleY * scaleY)
        : fixedBlurPassVariance(halfKernel, Math.max(sigma / scaleY, 0.001))

    let level = 0
    for (let l = config.levelCount - 1; l >= 1; l--) {
        if (Math.min(targetX, targetY) / (4 ** l) >= LEVEL_MIN_VARIANCE) {
            level = l
            break
        }
    }

    const area = {x: areaFootprint(targetX, scaleX), y: areaFootprint(targetY, scaleY)}
    const axis = (target: number, input: number, compute: number, foot: number): FixedBlurAxis => {
        // An input already on the compute grid along this axis is read as it is
        const share = foot / (input / compute)
        let variance = target - (input === compute ? 0 : AREA_VARIANCE * share * share)
        for (let k = 0; k < level; k++) variance -= HALVE_VARIANCE * (4 ** k)
        variance /= 4 ** level
        if (level > 0) variance -= BSPLINE_VARIANCE
        return gaussianAxisTaps(Math.max(variance, 0))
    }
    return {
        level,
        x: axis(targetX, inputWidth, computeWidth, area.x),
        y: axis(targetY, inputHeight, computeHeight, area.y),
        area,
    }
}

// ── Params. `src` and `dst` are a texture's (width, height, padding): the size is the whole
// texture's, padding included, and the padding is how many texels of it lie before the image
// on each axis (LEVEL_PAD for a level, 0 for the input and the output). `scale` is source
// texels per output texel on x and y; the area average also takes the side of the box it
// averages (source texels) in z and w. ───────────────────────────────────────────────────────
function resampleParams() {
    return d.struct({src: d.vec4f, dst: d.vec4f, scale: d.vec4f})
}
function gaussParams() {
    return d.struct({src: d.vec4f, dst: d.vec4f, step: d.vec2f, centre: d.f32, pairs: d.i32})
}

/**
 * GPU-free construction of the fixed-blur node graph: bind-group layouts + kernel fns. No
 * device is touched, so the kernels can be `tgpu.resolve`d for WGSL snapshots. `createGaussian
 * BlurCompute` calls this and then allocates the resources + pipelines.
 *
 * Four kernels, each one size-agnostic (sizes are uniforms), so one pipeline serves every level:
 * `area` (input → compute grid), `halve` (a level → the next), `gauss` (one axis of the blur, at
 * the planned level) and `upsample` (that level → the compute grid). Each checks its own bounds:
 * they are dispatched at whatever size the level has (`dispatchAtLeast`).
 */
export function buildFixedBlurGraph() {
    const ResampleParams = resampleParams()
    const GaussParams = gaussParams()
    const TapArray = d.arrayOf(d.vec4f, LEVEL_PAIRS)

    const resampleLayout = tgpu.bindGroupLayout({
        src: {texture: d.texture2d(d.f32)},
        samp: {sampler: 'filtering'},
        dst: {storageTexture: d.textureStorage2d(OUTPUT_FORMAT, 'write-only')},
        params: {uniform: ResampleParams},
    })
    const gaussLayout = tgpu.bindGroupLayout({
        src: {texture: d.texture2d(d.f32)},
        samp: {sampler: 'filtering'},
        dst: {storageTexture: d.textureStorage2d(OUTPUT_FORMAT, 'write-only')},
        params: {uniform: GaussParams},
        taps: {uniform: TapArray},
    })

    // One bilinear read standing for a pair of source texels under the span [lo, hi): where it
    // sits (texel-edge units) and the length of the span the pair covers. Read there, the two
    // texels split the weight by how much of each the span covers.
    const areaTap = tgpu.fn([d.f32, d.f32, d.i32], d.vec2f)((lo, hi, j) => {
        'use gpu'
        const k = std.floor(lo) + d.f32(j) * 2.0
        const a = std.max(std.min(hi, k + 1.0) - std.max(lo, k), d.f32(0))
        const b = std.max(std.min(hi, k + 2.0) - std.max(lo, k + 1.0), d.f32(0))
        const w = a + b
        return d.vec2f(k + 0.5 + b / std.max(w, 0.000001), w)
    }).$name('blurAreaTap')

    // ── Area average ─────────────────────────────────────────────────────────────────────────
    // Each output texel is the mean of the source under a box around its centre, every texel
    // weighted by its overlap. The box is the texel's whole share of the source (`scale` texels
    // a side) unless the blur is narrower than that (see FixedBlurPlan.area). Any ratio: a box s
    // texels wide takes ceil((ceil(s) + 1) / 2) reads per axis. A texel of the padding covers
    // source past the edge, which the clamped reads return as the edge repeated.
    const kernelArea = tgpu.fn([d.u32, d.u32])((cx, cy) => {
        'use gpu'
        const p = resampleLayout.$.params
        if (d.f32(cx) < p.dst.x && d.f32(cy) < p.dst.y) {
            const x0 = (d.f32(cx) - p.dst.z + 0.5) * p.scale.x - p.scale.z * 0.5
            const y0 = (d.f32(cy) - p.dst.z + 0.5) * p.scale.y - p.scale.w * 0.5
            const x1 = x0 + p.scale.z
            const y1 = y0 + p.scale.w
            const nx = d.i32(std.ceil((std.ceil(x1) - std.floor(x0)) * 0.5))
            const ny = d.i32(std.ceil((std.ceil(y1) - std.floor(y0)) * 0.5))
            let sum = d.vec4f(0, 0, 0, 0)
            for (let jy = 0; jy < ny; jy++) {
                const ty = areaTap(y0, y1, jy)
                for (let jx = 0; jx < nx; jx++) {
                    const tx = areaTap(x0, x1, jx)
                    const uv = d.vec2f((tx.x + p.src.z) / p.src.x, (ty.x + p.src.z) / p.src.y)
                    sum = sum.add(std.textureSampleLevel(resampleLayout.$.src, resampleLayout.$.samp, uv, d.f32(0)).mul(tx.y * ty.y))
                }
            }
            std.textureStore(resampleLayout.$.dst, d.vec2u(cx, cy), sum.mul(1.0 / (p.scale.z * p.scale.w)))
        }
    }).$name('gaussianBlurArea')

    // ── Halve ────────────────────────────────────────────────────────────────────────────────
    // Each texel takes in the two source texels it covers and one more either side: four
    // bilinear reads ¾ of a texel out from its centre weight a 4×4 block 1-3-3-1 along each
    // axis. A plain 2×2 average would do the size, but it lets a third of the detail just under
    // its own limit through as a false coarser pattern; this lets through a thirtieth.
    const kernelHalve = tgpu.fn([d.u32, d.u32])((cx, cy) => {
        'use gpu'
        const p = resampleLayout.$.params
        if (d.f32(cx) < p.dst.x && d.f32(cy) < p.dst.y) {
            // The middle of this texel's two source texels, in the source texture's texel edges
            const u = (d.f32(cx) - p.dst.z) * 2.0 + 1.0 + p.src.z
            const v = (d.f32(cy) - p.dst.z) * 2.0 + 1.0 + p.src.z
            const u0 = (u - 0.75) / p.src.x
            const u1 = (u + 0.75) / p.src.x
            const v0 = (v - 0.75) / p.src.y
            const v1 = (v + 0.75) / p.src.y
            const a = std.textureSampleLevel(resampleLayout.$.src, resampleLayout.$.samp, d.vec2f(u0, v0), d.f32(0))
            const b = std.textureSampleLevel(resampleLayout.$.src, resampleLayout.$.samp, d.vec2f(u1, v0), d.f32(0))
            const c = std.textureSampleLevel(resampleLayout.$.src, resampleLayout.$.samp, d.vec2f(u0, v1), d.f32(0))
            const e = std.textureSampleLevel(resampleLayout.$.src, resampleLayout.$.samp, d.vec2f(u1, v1), d.f32(0))
            std.textureStore(resampleLayout.$.dst, d.vec2u(cx, cy), a.add(b).add(c).add(e).mul(0.25))
        }
    }).$name('gaussianBlurHalve')

    // ── Gaussian, one axis ───────────────────────────────────────────────────────────────────
    // The centre texel, then `pairs` reads either side, each between two texels (see
    // FixedBlurAxis). H and V are this kernel with a different `step`.
    const kernelGauss = tgpu.fn([d.u32, d.u32])((cx, cy) => {
        'use gpu'
        const p = gaussLayout.$.params
        if (d.f32(cx) < p.dst.x && d.f32(cy) < p.dst.y) {
            const uv = d.vec2f(
                (d.f32(cx) - p.dst.z + 0.5 + p.src.z) / p.src.x,
                (d.f32(cy) - p.dst.z + 0.5 + p.src.z) / p.src.y,
            )
            let sum = std.textureSampleLevel(gaussLayout.$.src, gaussLayout.$.samp, uv, d.f32(0)).mul(p.centre)
            for (let i = 0; i < p.pairs; i++) {
                const tap = gaussLayout.$.taps[i]
                const off = p.step.mul(tap.x)
                const a = std.textureSampleLevel(gaussLayout.$.src, gaussLayout.$.samp, uv.add(off), d.f32(0))
                const b = std.textureSampleLevel(gaussLayout.$.src, gaussLayout.$.samp, uv.sub(off), d.f32(0))
                sum = sum.add(a.add(b).mul(tap.y))
            }
            std.textureStore(gaussLayout.$.dst, d.vec2u(cx, cy), sum)
        }
    }).$name('gaussianBlurAxis')

    // ── Upsample ─────────────────────────────────────────────────────────────────────────────
    // Cubic B-spline reconstruction of the level, in four bilinear reads (the sixteen texels'
    // weights factor into two pairs per axis). Smooth where a bilinear enlargement would show
    // the level's grid as facets on a bright spot. `scale` is source texels per output texel.
    const kernelUpsample = tgpu.fn([d.u32, d.u32])((cx, cy) => {
        'use gpu'
        const p = resampleLayout.$.params
        if (d.f32(cx) < p.dst.x && d.f32(cy) < p.dst.y) {
            // This texel's centre in the source image's texel-centre units
            const px = (d.f32(cx) - p.dst.z + 0.5) * p.scale.x - 0.5
            const py = (d.f32(cy) - p.dst.z + 0.5) * p.scale.y - 0.5
            const bx = std.floor(px)
            const by = std.floor(py)
            const fx = px - bx
            const fy = py - by
            const ix = 1.0 - fx
            const iy = 1.0 - fy
            const wx0 = ix * ix * ix / 6.0
            const wx1 = (3.0 * fx * fx * fx - 6.0 * fx * fx + 4.0) / 6.0
            const wx3 = fx * fx * fx / 6.0
            const wx2 = 1.0 - wx0 - wx1 - wx3
            const wy0 = iy * iy * iy / 6.0
            const wy1 = (3.0 * fy * fy * fy - 6.0 * fy * fy + 4.0) / 6.0
            const wy3 = fy * fy * fy / 6.0
            const wy2 = 1.0 - wy0 - wy1 - wy3
            const gx0 = wx0 + wx1
            const gx1 = wx2 + wx3
            const gy0 = wy0 + wy1
            const gy1 = wy2 + wy3
            const u0 = (bx - 0.5 + wx1 / gx0 + p.src.z) / p.src.x
            const u1 = (bx + 1.5 + wx3 / gx1 + p.src.z) / p.src.x
            const v0 = (by - 0.5 + wy1 / gy0 + p.src.z) / p.src.y
            const v1 = (by + 1.5 + wy3 / gy1 + p.src.z) / p.src.y
            const a = std.textureSampleLevel(resampleLayout.$.src, resampleLayout.$.samp, d.vec2f(u0, v0), d.f32(0)).mul(gx0 * gy0)
            const b = std.textureSampleLevel(resampleLayout.$.src, resampleLayout.$.samp, d.vec2f(u1, v0), d.f32(0)).mul(gx1 * gy0)
            const c = std.textureSampleLevel(resampleLayout.$.src, resampleLayout.$.samp, d.vec2f(u0, v1), d.f32(0)).mul(gx0 * gy1)
            const e = std.textureSampleLevel(resampleLayout.$.src, resampleLayout.$.samp, d.vec2f(u1, v1), d.f32(0)).mul(gx1 * gy1)
            std.textureStore(resampleLayout.$.dst, d.vec2u(cx, cy), a.add(b).add(c).add(e))
        }
    }).$name('gaussianBlurUpsample')

    return {resampleLayout, gaussLayout, kernelArea, kernelHalve, kernelGauss, kernelUpsample, ResampleParams, GaussParams, TapArray}
}

/** Dispatch one of a blur's kernels over `size` threads, as a timed pass when the frame is profiled. */
function dispatchLevel(step: KitComputePipeline | undefined, size: {width: number; height: number}, timer?: GpuPassTimer): void {
    if (!step) return
    const writes = timer?.next('compute')
    ;(writes ? step.withTimestampWrites(writes) : step).dispatchAtLeast(size.width, size.height)
}

type FixedBlurGraph = ReturnType<typeof buildFixedBlurGraph>
type BlurSampler = ReturnType<TgpuRoot['createSampler']>
/** A level as the kernels that read it see it: the texture, and its `src` rect (see the params). */
interface BlurPyramidLevel {
    texture: unknown
    rect: d.v4f
}

/**
 * The input averaged onto the compute grid (level 0) and its halvings, each with LEVEL_PAD
 * texels of the repeated edge around it. Shared by the fixed blur, which runs its Gaussian on
 * one level, and the per-pixel blur, which reads whichever level each pixel's radius asks for.
 * Textures are made when a level is first prepared, and never reallocated on resize.
 */
function createBlurPyramid(root: TgpuRoot, graph: FixedBlurGraph, sampler: BlurSampler, config: {
    computeWidth: number
    computeHeight: number
    inputWidth: number
    inputHeight: number
}) {
    const {computeWidth, computeHeight} = config
    const {resampleLayout} = graph
    const levels = fixedBlurLevels(computeWidth, computeHeight)
    type Size = {width: number; height: number}
    const padded = (size: Size): Size => ({width: size.width + 2 * LEVEL_PAD, height: size.height + 2 * LEVEL_PAD})
    /** A level's texture as the kernels' `src`/`dst`: whole size, and the padding before the image. */
    const levelRect = (k: number) => d.vec4f(levels[k].width + 2 * LEVEL_PAD, levels[k].height + 2 * LEVEL_PAD, LEVEL_PAD, 0)
    /** The same for a texture that is the compute grid exactly: the output, an input read in place. */
    const gridRect = d.vec4f(computeWidth, computeHeight, 0, 0)

    const textures: {destroy(): void}[] = []
    const levelTexture = (k: number) => {
        const size = padded(levels[k])
        const texture = root.createTexture({size: [size.width, size.height], format: OUTPUT_FORMAT}).$usage('storage', 'sampled')
        textures.push(texture)
        return texture
    }
    type LevelTexture = ReturnType<typeof levelTexture>
    const held: (LevelTexture | undefined)[] = []

    const areaParams = root.createUniform(graph.ResampleParams)
    const areaPipeline = createGuardedCompute(root, (cx: number, cy: number) => {
        'use gpu'
        graph.kernelArea(cx, cy)
    })
    const halvePipeline = createGuardedCompute(root, (cx: number, cy: number) => {
        'use gpu'
        graph.kernelHalve(cx, cy)
    })

    // The input may be an RTT boundary allocated AFTER composition (blur-run late input, see
    // setInputTexture). An input already the size of the compute grid is read in place as level
    // 0, with no average onto the grid first.
    let input: BlurInputTexture | null = null
    let inputWidth = config.inputWidth
    let inputHeight = config.inputHeight
    const isDirect = () => inputWidth === computeWidth && inputHeight === computeHeight

    // Bound when a level is first needed and again when what it reads changes (`source`)
    interface Bound {step: KitComputePipeline; source?: unknown}
    let areaStep: Bound | undefined
    const halveSteps: (Bound | undefined)[] = []
    const halveParams: ReturnType<typeof makeResampleParams>[] = []
    function makeResampleParams() {
        return root.createUniform(graph.ResampleParams)
    }

    /** Level 0 as the steps that read it see it: the input itself, or its average on the grid. */
    function levelZero(): BlurPyramidLevel | null {
        if (input == null) return null
        if (isDirect()) return {texture: input, rect: gridRect}
        held[0] ??= levelTexture(0)
        if (areaStep?.source !== input) {
            areaStep = {
                source: input,
                step: areaPipeline.with(root.createBindGroup(resampleLayout, {
                    src: input as never, samp: sampler, dst: held[0], params: areaParams.buffer,
                })),
            }
        }
        return {texture: held[0], rect: levelRect(0)}
    }

    /** Bind what building levels 0 to `level` dispatches. Null while there is no input to read. */
    function prepare(level: number): BlurPyramidLevel | null {
        const zero = levelZero()
        if (!zero) return null
        for (let k = 1; k <= level; k++) {
            const src = k === 1 ? zero.texture : held[k - 1]
            if (halveSteps[k]?.source === src) continue
            held[k] ??= levelTexture(k)
            const params = (halveParams[k] ??= makeResampleParams())
            params.write({src: k === 1 ? zero.rect : levelRect(k - 1), dst: levelRect(k), scale: d.vec4f(2, 2, 0, 0)})
            halveSteps[k] = {
                source: src,
                step: halvePipeline.with(root.createBindGroup(resampleLayout, {
                    src: src as never, samp: sampler, dst: held[k]!, params: params.buffer,
                })),
            }
        }
        return zero
    }

    // The box each compute pixel averages (input texels a side): its whole share of the input
    // unless a blur narrower than that asks for less (see FixedBlurPlan.area)
    let footprint: {x: number; y: number} | null = null
    const writeAreaParams = () => {
        const scaleX = inputWidth / computeWidth
        const scaleY = inputHeight / computeHeight
        areaParams.write({
            src: d.vec4f(inputWidth, inputHeight, 0, 0),
            dst: levelRect(0),
            scale: d.vec4f(scaleX, scaleY, footprint?.x ?? scaleX, footprint?.y ?? scaleY),
        })
    }
    writeAreaParams()

    return {
        levels,
        padded,
        levelRect,
        gridRect,
        levelTexture,
        isDirect,
        prepare,
        /** Level `k`'s texture, once `prepare` has reached it (k ≥ 1, or 0 for an averaged input). */
        level: (k: number) => held[k]!,
        /** Dispatch the average onto the grid and the halvings down to `level` (after `prepare`). */
        build(level: number, timer?: GpuPassTimer): void {
            if (!isDirect()) dispatchLevel(areaStep?.step, padded(levels[0]), timer)
            for (let k = 1; k <= level; k++) dispatchLevel(halveSteps[k]?.step, padded(levels[k]), timer)
        },
        inputSize: (): Size => ({width: inputWidth, height: inputHeight}),
        /** The texture being blurred, as it was given. */
        input: (): BlurInputTexture | null => input,
        setInput(next: BlurInputTexture): void {
            input = next
        },
        /** Average a smaller box than each pixel's whole share (see FixedBlurPlan.area). */
        setFootprint(x: number, y: number): void {
            if (footprint && footprint.x === x && footprint.y === y) return
            footprint = {x, y}
            writeAreaParams()
        },
        /** False when the size is the one it already has. */
        setInputDimensions(width: number, height: number): boolean {
            if (width === inputWidth && height === inputHeight) return false
            inputWidth = width
            inputHeight = height
            writeAreaParams()
            return true
        },
        destroy(): void {
            for (const texture of textures) texture.destroy()
        },
    }
}

/**
 * Separable Gaussian blur backed by compute shaders, fixed-resolution output. The fragment
 * shader samples the result at canvas-resolution screenUV (bilinear handles up/downscale).
 *
 * @param root - the TypeGPU root (device).
 * @param inputTexture - source texture view to blur (typically a `convertToTexture` RTT).
 * @param inputWidth/inputHeight - source dimensions (canvas size).
 * @param onCleanup - cleanup callback registration.
 * @param halfKernel - what a radius' size is measured against: the blur is as wide as a direct
 *   pass of this many taps a side would make it (see `fixedBlurPassVariance`). Default 24.
 * @param computeWidth/computeHeight - fixed internal compute resolution (never reallocated).
 */
export function createGaussianBlurCompute(
    root: TgpuRoot,
    inputTexture: BlurInputTexture | null,
    inputWidth: number,
    inputHeight: number,
    onCleanup: (cb: () => void) => void,
    halfKernel: number = DEFAULT_HALF_KERNEL,
    computeWidth: number = DEFAULT_COMPUTE_WIDTH,
    computeHeight: number = DEFAULT_COMPUTE_HEIGHT,
): GaussianBlurComputeResult {
    const graph = buildFixedBlurGraph()
    const {resampleLayout, gaussLayout} = graph
    const sampler = root.createSampler({
        magFilter: 'linear',
        minFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
    })
    // `pyramid.level(k)` is level k of the averaged input and, after the blur ran there, the
    // blurred level; `scratch[k]` is the level between the blur's two passes.
    const pyramid = createBlurPyramid(root, graph, sampler, {computeWidth, computeHeight, inputWidth, inputHeight})
    const {levels, padded, levelRect, gridRect, isDirect} = pyramid
    const scratch: (ReturnType<typeof pyramid.levelTexture> | undefined)[] = []
    const outputTex = root.createTexture({size: [computeWidth, computeHeight], format: OUTPUT_FORMAT}).$usage('storage', 'sampled')

    onCleanup(() => {
        pyramid.destroy()
        outputTex.destroy()
    })

    const paramsH = root.createUniform(graph.GaussParams)
    const paramsV = root.createUniform(graph.GaussParams)
    const tapsH = root.createUniform(graph.TapArray)
    const tapsV = root.createUniform(graph.TapArray)

    const gaussPipeline = createGuardedCompute(root, (cx: number, cy: number) => {
        'use gpu'
        graph.kernelGauss(cx, cy)
    })
    const upsamplePipeline = createGuardedCompute(root, (cx: number, cy: number) => {
        'use gpu'
        graph.kernelUpsample(cx, cy)
    })

    // What a radius runs, bound when a radius first needs it and again when the input it reads
    // changes. `source` records what a step that reads level 0 was bound to.
    interface Bound {step: KitComputePipeline; source?: unknown}
    const gaussHSteps: (Bound | undefined)[] = []
    const gaussVSteps: (Bound | undefined)[] = []
    const upsampleSteps: (Bound | undefined)[] = []

    /** Bind everything the blur at `level` dispatches. False while there is no input to read. */
    function prepare(level: number): boolean {
        const zero = pyramid.prepare(level)
        if (!zero) return false
        const src = level === 0 ? zero.texture : pyramid.level(level)
        if (gaussHSteps[level]?.source !== src) {
            scratch[level] ??= pyramid.levelTexture(level)
            gaussHSteps[level] = {
                source: src,
                step: gaussPipeline.with(root.createBindGroup(gaussLayout, {
                    src: src as never, samp: sampler, dst: scratch[level]!, params: paramsH.buffer, taps: tapsH.buffer,
                })),
            }
        }
        // The second pass writes the output itself at level 0; a coarser level is blurred in
        // place and upsampled.
        gaussVSteps[level] ??= {
            step: gaussPipeline.with(root.createBindGroup(gaussLayout, {
                src: scratch[level]!, samp: sampler, dst: level === 0 ? outputTex : pyramid.level(level), params: paramsV.buffer, taps: tapsV.buffer,
            })),
        }
        if (level > 0 && !upsampleSteps[level]) {
            const params = root.createUniform(graph.ResampleParams)
            const scale = 1 / (2 ** level)
            params.write({src: levelRect(level), dst: gridRect, scale: d.vec4f(scale, scale, 0, 0)})
            upsampleSteps[level] = {
                step: upsamplePipeline.with(root.createBindGroup(resampleLayout, {
                    src: pyramid.level(level), samp: sampler, dst: outputTex, params: params.buffer,
                })),
            }
        }
        return true
    }

    let plan: FixedBlurPlan | null = null
    // One step, so a caller holding (or copying) this array always runs the current plan: which
    // levels are dispatched depends on the radius, and the radius can be set as late as the step
    // before this one.
    const computeSteps: ComputeStep[] = [(timer) => {
        if (!plan || !prepare(plan.level)) return
        const at = plan.level
        pyramid.build(at, timer)
        dispatchLevel(gaussHSteps[at]?.step, padded(levels[at]), timer)
        dispatchLevel(gaussVSteps[at]?.step, at === 0 ? levels[0] : padded(levels[at]), timer)
        if (at > 0) dispatchLevel(upsampleSteps[at]?.step, levels[0], timer)
    }]

    let lastRadius = -1
    /** The blur's size when it was given as a variance (`updateVariance`); a radius clears it. */
    let variance: number | null = null
    const packTaps = (axis: FixedBlurAxis) => {
        const taps = []
        for (let i = 0; i < LEVEL_PAIRS; i++) {
            const pair = axis.pairs[i]
            taps.push(d.vec4f(pair?.offset ?? 0, pair?.weight ?? 0, 0, 0))
        }
        return taps
    }

    // Per-frame plan. Caller passes pixelRadius in INPUT (canvas) pixels; sigma = r/2 in canvas
    // pixels on both axes, whatever the canvas' aspect against the compute grid's.
    function updateWeights() {
        const input = pyramid.inputSize()
        const next = planFixedBlur({
            halfKernel,
            inputWidth: input.width,
            inputHeight: input.height,
            computeWidth,
            computeHeight,
            levelCount: levels.length,
            pixelRadius: lastRadius < 0 ? 4 : lastRadius,
            variance: variance ?? undefined,
        })
        const at = next.level
        const rect = levelRect(at)
        pyramid.setFootprint(next.area.x, next.area.y)
        // Level 0's first pass reads the input in place when it is already on the compute grid;
        // its second writes the output.
        const srcH = at === 0 && isDirect() ? gridRect : rect
        tapsH.write(packTaps(next.x))
        tapsV.write(packTaps(next.y))
        paramsH.write({src: srcH, dst: rect, step: d.vec2f(1 / srcH.x, 0), centre: next.x.centre, pairs: next.x.pairs.length})
        paramsV.write({src: rect, dst: at === 0 ? gridRect : rect, step: d.vec2f(0, 1 / rect.y), centre: next.y.centre, pairs: next.y.pairs.length})
        plan = next
    }

    function updateRadius(pixelRadius: number) {
        if (variance === null && Math.abs(pixelRadius - lastRadius) < 0.01) return
        variance = null
        lastRadius = pixelRadius
        try {
            updateWeights()
        } catch (e) {
            // Not applied: the next call writes again (-1 matches no radius a caller passes)
            lastRadius = -1
            throw e
        }
    }

    function updateVariance(next: number) {
        if (variance !== null && Math.abs(next - variance) <= 1e-4 * Math.max(1, next)) return
        variance = next
        try {
            updateWeights()
        } catch (e) {
            // Not applied: the next call writes again (no variance a caller passes is negative)
            variance = -1
            throw e
        }
    }

    updateRadius(4)
    if (inputTexture != null) pyramid.setInput(inputTexture)

    return {
        computeSteps,
        outputTexture: outputTex,
        updateRadius,
        updateVariance,
        computeWidth,
        computeHeight,
        setInputTexture: (next: BlurInputTexture) => pyramid.setInput(next),
        setInputDimensions: (newW: number, newH: number) => {
            // The same radius is a different share of the compute grid now
            if (pyramid.setInputDimensions(newW, newH)) updateWeights()
        },
    }
}

// ── Per-pixel blur ────────────────────────────────────────────────────────────────────────────
// Each pixel has its own radius (the caller's radius map), so its Gaussian can't be shared
// with its neighbours: it is gathered in one pass, straight from the level of the pyramid on
// which that pixel's blur is about a texel wide. A handful of reads there (two texels each)
// stand for the hundreds of input texels a wide radius covers, and since the level already
// holds every one of them averaged in, nothing falls between taps. The Gaussian is given what
// the pyramid has not already spread, as in the fixed blur.

/** Levels the per-pixel blur can read: the compute grid and six halvings of it. */
const VARIABLE_LEVELS = 7
/**
 * The least spread (variance, level pixels²) a pixel's Gaussian is left with on a coarser
 * level. Narrower than this and its taps, a texel apart, would let the level's grid show.
 */
const VARIABLE_MIN_VARIANCE = 0.36
/** How narrow the Gaussian gets on the grid itself: under this it is the pixel's own texel. */
const VARIABLE_VARIANCE_FLOOR = 0.09
/** The most reads per axis, two texels each (a canvas far off the grid's shape). */
const VARIABLE_MAX_READS = 16
/** A level is picked so `(rest + ¼) / 4^level` stays at or above this (see the gather). */
const VARIABLE_LEVEL_FIT = VARIABLE_MIN_VARIANCE + 0.25

/**
 * Variance per radius² of the per-pixel blur: its taps were a `halfKernel`-a-side comb spread
 * over the radius, weighted as a Gaussian three sigmas wide, and that is the size a radius
 * still gives. (About 0.108: sigma is a third of the radius, less the cut at three sigmas.)
 */
export function variableBlurSpread(halfKernel: number): number {
    const weights = buildFixedWeights(halfKernel)
    let moment = 0
    for (let i = -halfKernel; i <= halfKernel; i++) moment += weights[i + halfKernel] * i * i
    return moment / (halfKernel * halfKernel)
}

/** The level a pixel of `radius` reads (see the gather): the CPU's copy, for tests and tools. */
export function variableBlurLevel(radius: number, config: {
    halfKernel: number
    inputWidth: number
    inputHeight: number
    computeWidth: number
    computeHeight: number
}): number {
    const direct = config.inputWidth === config.computeWidth && config.inputHeight === config.computeHeight
    const variance = radius * radius * variableBlurSpread(config.halfKernel)
    const scaleX = config.inputWidth / config.computeWidth
    const scaleY = config.inputHeight / config.computeHeight
    const base = direct ? 0 : AREA_VARIANCE
    const rest = Math.max(Math.min(variance / (scaleX * scaleX), variance / (scaleY * scaleY)) - base, 0)
    const top = Math.min(fixedBlurLevels(config.computeWidth, config.computeHeight).length, VARIABLE_LEVELS) - 1
    return Math.min(Math.max(Math.floor(0.5 * Math.log2((rest + 0.25) / VARIABLE_LEVEL_FIT)), 0), top)
}

function variableParams() {
    return d.struct({
        /** Input (canvas) pixels per compute pixel, along each axis. */
        scale: d.vec2f,
        /** Variance per radius² (see `variableBlurSpread`). */
        spread: d.f32,
        /** Variance (compute pixels²) the average onto the grid already has: 0 for an input read in place. */
        base: d.f32,
        /** The coarsest level there is to read. */
        maxLevel: d.f32,
        /** Signed per-channel radius spread, read by the chromatic kernel. */
        dispersion: d.f32,
        /** The jitter dial, 0–1 (see the kernel). */
        jitter: d.f32,
        /** One tap spacing of the comb a radius is measured against, as a share of the radius: 1 / halfKernel. */
        tap: d.f32,
        /** One compute pixel as a share of the grid: 1 / its size. */
        texel: d.vec2f,
    })
}

export interface VariableBlurGraphOptions {
    /**
     * Blur red, green and blue by different radii (`radius × (1 ± dispersion)`) for a defocus
     * colour fringe. A build-time variant — three gathers instead of one — so callers only
     * enable it while the dispersion is non-zero.
     */
    chromatic?: boolean
}

/**
 * GPU-free construction of the per-pixel blur's node graph: one kernel that reads the radius
 * map and gathers each pixel's Gaussian from the pyramid's levels. `options.chromatic` selects
 * the three-radius kernel body (comptime), so enabling it changes the emitted WGSL.
 */
export function buildVariableBlurGraph(options: VariableBlurGraphOptions = {}) {
    const chromatic = options.chromatic === true
    const Params = variableParams()
    const Rects = d.arrayOf(d.vec4f, VARIABLE_LEVELS)

    const layout = tgpu.bindGroupLayout({
        blurMap: {storageTexture: d.textureStorage2d(BLUR_MAP_FORMAT, 'read-only')},
        src: {texture: d.texture2d(d.f32)},
        level0: {texture: d.texture2d(d.f32)},
        level1: {texture: d.texture2d(d.f32)},
        level2: {texture: d.texture2d(d.f32)},
        level3: {texture: d.texture2d(d.f32)},
        level4: {texture: d.texture2d(d.f32)},
        level5: {texture: d.texture2d(d.f32)},
        level6: {texture: d.texture2d(d.f32)},
        samp: {sampler: 'filtering'},
        output: {storageTexture: d.textureStorage2d(OUTPUT_FORMAT, 'write-only')},
        rects: {uniform: Rects},
        params: {uniform: Params},
    })

    // One pixel's Gaussian on one level. `f` is the pixel's centre in the level's texel-centre
    // units, `variance` the Gaussian's along each axis in the level's texels². It is a Gaussian
    // over whole texels, centred on the pixel's own position, cut where a texel would be three
    // sigmas out: n reads of two texels each cover the n texels either side. A texel's weight is
    // the one before it times a ratio that itself shrinks by a fixed ratio per texel (the
    // exponent is quadratic), so the loop needs no exp of its own.
    const gatherLevel = tgpu.fn([d.texture2d(d.f32), d.vec4f, d.vec2f, d.vec2f], d.vec4f)((level, rect, f, variance) => {
        'use gpu'
        const ix = std.floor(f.x)
        const iy = std.floor(f.y)
        const nx = d.i32(std.clamp(std.ceil(3.0 * std.sqrt(variance.x)), d.f32(1), d.f32(VARIABLE_MAX_READS)))
        const ny = d.i32(std.clamp(std.ceil(3.0 * std.sqrt(variance.y)), d.f32(1), d.f32(VARIABLE_MAX_READS)))
        const kx = 0.5 / variance.x
        const ky = 0.5 / variance.y
        // The first texel read on each axis: how far it is from the pixel, and its weight
        const x0 = 1.0 - d.f32(nx) - (f.x - ix)
        const y0 = 1.0 - d.f32(ny) - (f.y - iy)
        const wx0 = std.exp(-kx * x0 * x0)
        const wy0 = std.exp(-ky * y0 * y0)
        const rx0 = std.exp(-kx * (2.0 * x0 + 1.0))
        const ry0 = std.exp(-ky * (2.0 * y0 + 1.0))
        const qx = std.exp(-2.0 * kx)
        const qy = std.exp(-2.0 * ky)
        // Texel edges of the first texel read, in the level's texture
        const left = ix + 1.0 - d.f32(nx) + 0.5 + rect.z
        const top = iy + 1.0 - d.f32(ny) + 0.5 + rect.z
        let sum = d.vec4f(0, 0, 0, 0)
        let total = d.f32(0)
        let wy = wy0
        let ry = ry0
        for (let jy = 0; jy < ny; jy++) {
            const wya = wy
            const wyb = wya * ry
            ry = ry * qy
            wy = wyb * ry
            ry = ry * qy
            const rowWeight = wya + wyb
            const v = (top + d.f32(jy) * 2.0 + wyb / std.max(rowWeight, 1e-30)) / rect.y
            let wx = wx0
            let rx = rx0
            for (let jx = 0; jx < nx; jx++) {
                const wxa = wx
                const wxb = wxa * rx
                rx = rx * qx
                wx = wxb * rx
                rx = rx * qx
                const columnWeight = wxa + wxb
                const u = (left + d.f32(jx) * 2.0 + wxb / std.max(columnWeight, 1e-30)) / rect.x
                const w = columnWeight * rowWeight
                sum = sum.add(std.textureSampleLevel(level, layout.$.samp, d.vec2f(u, v), d.f32(0)).mul(w))
                total = total + w
            }
        }
        return sum.mul(1.0 / std.max(total, 1e-30))
    }).$name('variableBlurLevel')

    // One pixel's blur. `at` is the pixel's centre in compute pixels, `radius` its blur in
    // input pixels. The level is the coarsest that leaves the Gaussian VARIABLE_MIN_VARIANCE
    // wide on the axis it is narrower on. A blur narrower than the average onto the grid already
    // is can't come from the levels at all: it is the input itself at the pixel's centre, mixed
    // with the grid's average by how much of that average's spread was asked for.
    const gather = tgpu.fn([d.vec2f, d.f32], d.vec4f)((at, radius) => {
        'use gpu'
        const p = layout.$.params
        const variance = radius * radius * p.spread
        const askX = variance / (p.scale.x * p.scale.x)
        const askY = variance / (p.scale.y * p.scale.y)
        // What the average onto the grid has not already spread, in compute pixels² per axis
        const restX = std.max(askX - p.base, d.f32(0))
        const restY = std.max(askY - p.base, d.f32(0))
        // k halvings add (4^k - 1) / 4, so on level k the Gaussian has (rest + ¼) / 4^k - ¼ left
        const fit = (std.min(restX, restY) + 0.25) / VARIABLE_LEVEL_FIT
        const level = std.clamp(std.floor(0.5 * std.log2(fit)), d.f32(0), p.maxLevel)
        const size = std.exp2(level)
        const left = d.vec2f(
            std.max((restX + 0.25) / (size * size) - 0.25, VARIABLE_VARIANCE_FLOOR),
            std.max((restY + 0.25) / (size * size) - 0.25, VARIABLE_VARIANCE_FLOOR),
        )
        const index = d.i32(level)
        const rect = layout.$.rects[index]
        const f = d.vec2f(at.x / size - 0.5, at.y / size - 0.5)
        let color = d.vec4f(0, 0, 0, 0)
        if (index === 0) {
            color = gatherLevel(layout.$.level0, rect, f, left)
        } else if (index === 1) {
            color = gatherLevel(layout.$.level1, rect, f, left)
        } else if (index === 2) {
            color = gatherLevel(layout.$.level2, rect, f, left)
        } else if (index === 3) {
            color = gatherLevel(layout.$.level3, rect, f, left)
        } else if (index === 4) {
            color = gatherLevel(layout.$.level4, rect, f, left)
        } else if (index === 5) {
            color = gatherLevel(layout.$.level5, rect, f, left)
        } else {
            color = gatherLevel(layout.$.level6, rect, f, left)
        }
        const own = std.max(askX, askY)
        if (own < p.base) {
            const sharp = std.textureSampleLevel(layout.$.src, layout.$.samp, d.vec2f(at.x * p.texel.x, at.y * p.texel.y), d.f32(0))
            const share = own / p.base
            color = sharp.mul(1.0 - share).add(color.mul(share))
        }
        return color
    }).$name('variableBlurGather')

    // The jitter dial: each pixel's Gaussian is centred up to half a tap spacing off the pixel,
    // by interleaved gradient noise (Jimenez 2014). It once hid the banding of a comb of taps;
    // there is no comb now, and what is left of it is its look, a fine grain where the blur is
    // wide. At 0 the centre is the pixel's own.
    const jittered = tgpu.fn([d.u32, d.u32, d.f32], d.vec2f)((cx, cy, radius) => {
        'use gpu'
        const p = layout.$.params
        const nx = std.fract(52.9829189 * std.fract(d.f32(cx) * 0.06711056 + d.f32(cy) * 0.00583715)) - 0.5
        const ny = std.fract(52.9829189 * std.fract(d.f32(cx) * 0.00583715 + d.f32(cy) * 0.06711056)) - 0.5
        const reach = radius * p.jitter * p.tap
        return d.vec2f(d.f32(cx) + 0.5 + nx * reach / p.scale.x, d.f32(cy) + 0.5 + ny * reach / p.scale.y)
    }).$name('variableBlurCentre')

    const kernelPlain = tgpu.fn([d.u32, d.u32])((cx, cy) => {
        'use gpu'
        const radius = std.textureLoad(layout.$.blurMap, d.vec2u(cx, cy)).x
        std.textureStore(layout.$.output, d.vec2u(cx, cy), gather(jittered(cx, cy, radius), radius))
    }).$name('variableBlur')

    // Chromatic variant: red spread by (1 + dispersion), blue by (1 − dispersion), green by the
    // plain radius: three gathers, recombined per channel. Alpha takes the widest of the three,
    // so a channel that spreads past green never outgrows the alpha it is unpremultiplied by
    // (no blown-out fringe over a transparent child).
    const kernelChromatic = tgpu.fn([d.u32, d.u32])((cx, cy) => {
        'use gpu'
        const p = layout.$.params
        const radius = std.textureLoad(layout.$.blurMap, d.vec2u(cx, cy)).x
        const at = jittered(cx, cy, radius)
        const green = gather(at, radius)
        const red = gather(at, radius * (1.0 + p.dispersion))
        const blue = gather(at, radius * (1.0 - p.dispersion))
        const alpha = std.max(std.max(red.w, green.w), blue.w)
        std.textureStore(layout.$.output, d.vec2u(cx, cy), d.vec4f(red.x, green.y, blue.z, alpha))
    }).$name('variableBlurChromatic')

    return {layout, kernel: chromatic ? kernelChromatic : kernelPlain, Params, Rects}
}

/**
 * Variable-radius (per-pixel) Gaussian blur with fixed-resolution output. The blur map texture is
 * at compute resolution and stores the desired blur radius (input/canvas pixels) per compute
 * pixel. The CALLER fills the map in their own compute pass by binding `blurMapTexture` to a
 * write-only storage-texture entry (the `blurMapWriteNode` replacement).
 *
 * @param halfKernel - what a radius' size is measured against (see `variableBlurSpread`).
 * @param options.chromatic - the three-radius (per-channel) kernel variant; baked into the WGSL.
 * @param options.jitter - initial jitter dial (0–1, runtime; `setDetail` changes it per frame).
 */
export function createVariableGaussianBlurCompute(
    root: TgpuRoot,
    inputTexture: BlurInputTexture | null,
    inputWidth: number,
    inputHeight: number,
    onCleanup: (cb: () => void) => void,
    halfKernel: number = DEFAULT_HALF_KERNEL,
    computeWidth: number = DEFAULT_COMPUTE_WIDTH,
    computeHeight: number = DEFAULT_COMPUTE_HEIGHT,
    options?: {chromatic?: boolean; jitter?: number},
): VariableBlurComputeResult {
    const fixed = buildFixedBlurGraph()
    const graph = buildVariableBlurGraph({chromatic: options?.chromatic})
    const sampler = root.createSampler({
        magFilter: 'linear',
        minFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
    })
    const pyramid = createBlurPyramid(root, fixed, sampler, {computeWidth, computeHeight, inputWidth, inputHeight})
    // Every level is built every time: a pixel's radius is only known on the GPU, and the
    // coarse ones are a few thousand texels between them
    const top = Math.min(pyramid.levels.length, VARIABLE_LEVELS) - 1

    const blurMapTex = root.createTexture({size: [computeWidth, computeHeight], format: BLUR_MAP_FORMAT}).$usage('storage')
    const outputTex = root.createTexture({size: [computeWidth, computeHeight], format: OUTPUT_FORMAT}).$usage('storage', 'sampled')
    onCleanup(() => {
        pyramid.destroy()
        blurMapTex.destroy()
        outputTex.destroy()
    })

    const params = root.createUniform(graph.Params)
    const rects = root.createUniform(graph.Rects)
    const spread = variableBlurSpread(halfKernel)
    const detail = {jitter: options?.jitter ?? 0, dispersion: 0}
    // Written by the step, not when a value is set: a queue write made while the frame's steps
    // are being collected counts as new content for every pass
    let paramsStale = true
    const writeParams = () => {
        const input = pyramid.inputSize()
        params.write({
            scale: d.vec2f(input.width / computeWidth, input.height / computeHeight),
            spread,
            base: pyramid.isDirect() ? 0 : AREA_VARIANCE,
            maxLevel: top,
            dispersion: detail.dispersion,
            jitter: detail.jitter,
            tap: 1 / halfKernel,
            texel: d.vec2f(1 / computeWidth, 1 / computeHeight),
        })
        paramsStale = false
    }

    const pipeline: KitComputePipeline = createGuardedCompute(root, (cx: number, cy: number) => {
        'use gpu'
        graph.kernel(cx, cy)
    }, {size: [computeWidth, computeHeight]})

    // Bound when first run, and again when the input is another texture
    let bound: {step: KitComputePipeline; source: unknown} | undefined
    const computeSteps: ComputeStep[] = [(timer) => {
        const zero = pyramid.prepare(top)
        const source = pyramid.input()
        if (!zero || source == null) return
        if (!bound || bound.source !== source) {
            // Slots past the coarsest level repeat it; the kernel never reads past `maxLevel`
            const slot = (k: number) => (Math.min(k, top) === 0 ? zero : {texture: pyramid.level(Math.min(k, top)), rect: pyramid.levelRect(Math.min(k, top))})
            const slots = Array.from({length: VARIABLE_LEVELS}, (_, k) => slot(k))
            rects.write(slots.map((s) => s.rect))
            bound = {
                source,
                step: pipeline.with(root.createBindGroup(graph.layout, {
                    blurMap: blurMapTex,
                    src: source as never,
                    level0: slots[0].texture as never,
                    level1: slots[1].texture as never,
                    level2: slots[2].texture as never,
                    level3: slots[3].texture as never,
                    level4: slots[4].texture as never,
                    level5: slots[5].texture as never,
                    level6: slots[6].texture as never,
                    samp: sampler,
                    output: outputTex,
                    rects: rects.buffer,
                    params: params.buffer,
                })),
            }
        }
        if (paramsStale) writeParams()
        pyramid.build(top, timer)
        const step = bound.step
        const writes = timer?.next('compute')
        ;(writes ? step.withTimestampWrites(writes) : step).dispatch()
    }]
    if (inputTexture != null) pyramid.setInput(inputTexture)

    return {
        computeSteps,
        outputTexture: outputTex,
        blurMapTexture: blurMapTex,
        computeWidth,
        computeHeight,
        setInputTexture: (next: BlurInputTexture) => pyramid.setInput(next),
        setInputDimensions: (newW: number, newH: number) => {
            if (pyramid.setInputDimensions(newW, newH)) paramsStale = true
        },
        setDetail: (jitter: number, dispersion: number) => {
            if (jitter === detail.jitter && dispersion === detail.dispersion) return
            detail.jitter = jitter
            detail.dispersion = dispersion
            paramsStale = true
        },
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
// FRAGMENT-PATH TAP GATHER
//
// The three motion blurs (Angular, Linear, Zoom) are one shader with an interchangeable tap
// coordinate: RTT the child, sample it N times along some path, weight each tap by a Gaussian,
// sum. Only the coordinate differs, so only the coordinate stays per-shader.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/**
 * Normalized Gaussian weights for `count` taps spread over ±1 of a Gaussian with std-dev `sigma`,
 * i.e. tap `i` sits at `t = (i/(count-1) - 0.5) * 2`. Computed on the CPU at build time so the
 * emitted WGSL carries literal weights instead of `exp()` per tap per pixel.
 *
 * σ² is rounded to 15 significant digits before the divide. `0.8 * 0.8` is `0.6400000000000001` in
 * float64, and these weights land in the WGSL as FULL-PRECISION literals — the un-rounded product
 * would move every consumer's snapshot for a one-ULP difference. 15 digits is lossless for any
 * decimal σ an author writes, and reproduces the hand-written `/ 0.64` tables bit-for-bit.
 */
export function gaussianTapWeights(count: number, sigma: number): number[] {
    const variance = Number((sigma * sigma).toPrecision(15))
    const last = count - 1
    const raw = Array.from({length: count}, (_, i) => {
        const t = (i / last - 0.5) * 2
        return Math.exp((-0.5 * t * t) / variance)
    })
    const sum = raw.reduce((a, b) => a + b)
    return raw.map((w) => w / sum)
}

export interface UnrolledTapGatherConfig {
    /** One weight per tap; its length IS the tap count. Typically {@link gaussianTapWeights}. */
    weights: number[]
    /** Sample coordinate for tap `i` (0-based). */
    tapCoord: (tapIndex: number) => Expr
    /** Sample the source at a coordinate — usually `(uv) => texture.sample(uv)`. */
    sample: (coord: Expr) => Expr
    /**
     * Reduce each sample to one channel before weighting (`'a'`, `'r'`, …). Omit to gather the
     * whole vec4. Used by the alpha-silhouette blurs (DropShadow) that only carry one channel.
     */
    component?: string
}

/**
 * Build the weighted sum of N unrolled taps: `Σ sample(tapCoord(i)) * weights[i]`.
 *
 * WHY UNROLLED. `textureSample` is illegal under non-uniform control flow, so a runtime loop over
 * taps is not available in a fragment shader. The builder emits a flat expression tree instead —
 * one `textureSample` per tap, no control flow at all. The tree is left-folded in tap order
 * (`((t0 + t1) + t2) …`) because float addition is not associative: any other grouping is a
 * different result.
 *
 * The caller owns the alpha convention. When the source is a premultiplied RTT (the normal case
 * for a filter) the result is premultiplied — finish with `blend.unpremultiplyAlpha`, or let
 * `defineRttFilter` append that tail.
 */
export function unrolledTapGather(config: UnrolledTapGatherConfig): Expr {
    const {weights, tapCoord, sample, component} = config
    let total: Expr | undefined
    for (let i = 0; i < weights.length; i++) {
        const raw = sample(tapCoord(i))
        const tap = component ? raw.member(component) : raw
        const weighted = tap.mul(weights[i])
        total = total ? total.add(weighted) : weighted
    }
    return total as Expr
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
// MAP-DRIVEN RADIUS PLUMBING
//
// Every blur whose radius prop accepts a `map` driver has to reproduce the FRAGMENT path's map
// resolve inside a compute kernel: sample the map-source RTT at the corresponding canvas pixel,
// reduce it to a scalar via the chosen channel, and push it through the same remap window the
// `_map_<prop>_*` uniforms describe. Six kernels wrote that byte-for-byte (Blur, ProgressiveBlur,
// TiltShift, Glow, BokehBlur, and Blur's own fill graph). It lives here now.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/**
 * The four map-source channels a blur radius can be driven by — the same set the fragment path's
 * `resolveMapForProp` supports. A BUILD-TIME constant at every consumer: the channel selects one
 * of the memoized fns below, so each channel emits its own specialised WGSL.
 */
export type BlurMapChannel = 'luminance' | 'luminanceInverted' | 'alpha' | 'alphaInverted'

/**
 * Struct fields for the map-source canvas dimensions. Spread into a fill kernel's params struct so
 * the kernel can map its compute pixel onto the source's canvas pixel. Spread ORDER is
 * load-bearing (it is the uniform struct's member order) — these go before the remap window, which
 * is the order all six kernels already used.
 */
export const MAP_SOURCE_DIM_FIELDS = {inputWidth: d.f32, inputHeight: d.f32} as const

/** Struct fields for the remap window — the CPU side of these is {@link GpuMapWindow}. */
export const REMAP_WINDOW_FIELDS = {
    inputMin: d.f32,
    inputMax: d.f32,
    outputMin: d.f32,
    outputMax: d.f32,
    curve: d.f32,
} as const

const mapSourceScalarCache = new Map<BlurMapChannel, TgpuFn<(sample: d.Vec4f) => d.F32>>()

/**
 * The driving scalar a map source contributes at one texel, for `channel`. Memoized and `$name`d
 * per channel (C3): a shader picks one at graph-build time and calls it from its kernel body.
 *
 * Deliberately `dot(rgb, vec3(0.2126, 0.7152, 0.0722))` rather than `tone.luma709`, which spells
 * the same weights as a multiply-add chain. Same standard, different instruction sequence — and
 * these kernels are gated byte-identical.
 */
export function mapSourceScalar(channel: BlurMapChannel): TgpuFn<(sample: d.Vec4f) => d.F32> {
    const cached = mapSourceScalarCache.get(channel)
    if (cached) return cached
    const fn = tgpu.fn([d.vec4f], d.f32)((sample) => {
        'use gpu'
        return channel === 'alpha'
            ? sample.w
            : channel === 'alphaInverted'
              ? 1.0 - sample.w
              : channel === 'luminanceInverted'
                ? 1.0 - std.dot(sample.xyz, d.vec3f(0.2126, 0.7152, 0.0722))
                : std.dot(sample.xyz, d.vec3f(0.2126, 0.7152, 0.0722))
    }).$name(`mapSourceScalar_${channel}`)
    mapSourceScalarCache.set(channel, fn)
    return fn
}

/**
 * The map remap window, identical to the fragment path's: normalise `raw` into the input window,
 * apply the curve as an exponent (`2^(-curve·2)`, so 0 is linear and the sign flips the bend), and
 * mix across the output window. The input range is guarded against a zero-width window.
 *
 * Six scalar args rather than a struct (C1's threshold is "about five") because every consumer
 * reads these straight off its own uniform struct — a struct param here would either force a
 * per-kernel uniform-layout change or an inline struct construction, and these kernels are gated
 * byte-identical below the call.
 */
export const applyRemapWindow = tgpu.fn([d.f32, d.f32, d.f32, d.f32, d.f32, d.f32], d.f32)(
    (raw, inputMin, inputMax, outputMin, outputMax, curve) => {
        'use gpu'
        const inputRange = std.max(inputMax - inputMin, 0.0001)
        const normalised = std.clamp((raw - inputMin) / inputRange, 0.0, 1.0)
        const exponent = std.pow(2.0, -curve * 2.0)
        const eased = std.pow(normalised, exponent)
        return std.mix(outputMin, outputMax, eased)
    },
).$name('applyRemapWindow')

/** Spread a live {@link GpuMapWindow} into a fill kernel's params write. */
export function remapWindowValues(window: GpuMapWindow): GpuMapWindow {
    return {
        inputMin: window.inputMin,
        inputMax: window.inputMax,
        outputMin: window.outputMin,
        outputMax: window.outputMax,
        curve: window.curve,
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
// BLOOM PRE-PASS (bright extract + radius fill)
//
// A bloom is: reduce the child to the pixels brighter than a threshold, blur THAT, add it back.
// The extraction runs at compute resolution and doubles as the radius-map fill, so one kernel
// feeds both the variable blur's input and its per-pixel radius. Glow and FilmStock's halation
// are the same pre-pass with different names on it.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/**
 * Bright-pixel extraction for a bloom, at one compute pixel.
 *
 * Two things are happening. First, the canvas-pixel FOOTPRINT of this compute pixel is
 * area-averaged over a 4×4 stratified grid rather than point-sampled: that is energy-preserving, so
 * a hairline or a dither dot contributes in proportion to its coverage instead of shimmering on and
 * off as the grids slide past each other. Second, the threshold has a quadratic soft knee (the
 * Unity / Call-of-Duty bloom curve) so brightness ramps INTO the bloom around the threshold instead
 * of popping, and the mask is luminance-normalised so the extracted color keeps its hue.
 *
 * Returns the extracted (premultiplied) color to store in the bright buffer. The texture arrives
 * as an fn argument per C6.
 */
export const bloomExtractSoftKnee = tgpu.fn(
    [d.texture2d(d.f32), d.u32, d.u32, d.vec2f, d.vec2f, d.f32],
    d.vec4f,
)((childTexture, cx, cy, inputSize, computeSize, threshold) => {
    'use gpu'
    const iw = inputSize.x
    const ih = inputSize.y
    const inputWm1 = d.i32(iw - 1)
    const inputHm1 = d.i32(ih - 1)

    let sample = d.vec4f(0, 0, 0, 0)
    for (let ty = 0; ty < 4; ty++) {
        for (let tx = 0; tx < 4; tx++) {
            const su = (d.f32(cx) + (d.f32(tx) + 0.5) / 4.0) / computeSize.x
            const sv = (d.f32(cy) + (d.f32(ty) + 0.5) / 4.0) / computeSize.y
            const sx = std.clamp(d.i32(su * iw), 0, inputWm1)
            const sy = std.clamp(d.i32(sv * ih), 0, inputHm1)
            sample = sample.add(std.textureLoad(childTexture, d.vec2u(d.u32(sx), d.u32(sy)), 0))
        }
    }
    sample = sample.mul(0.0625)

    const knee = threshold * 0.5 + 1e-4
    const lum = std.dot(sample.xyz, d.vec3f(0.2126, 0.7152, 0.0722))
    const soft = std.clamp(lum - threshold + knee, 0.0, knee * 2.0)
    const softCurve = (soft * soft) / (knee * 4.0)
    const mask = std.max(softCurve, lum - threshold) / std.max(lum, 1e-4)
    return d.vec4f(sample.xyz.mul(mask), sample.w * mask)
}).$name('bloomExtractSoftKnee')

/**
 * A fill graph: the bind-group layout, the kernel that writes the radius map (and, for a bloom, the
 * bright buffer), and the params struct. Built GPU-free so the kernel `tgpu.resolve`s for snapshots.
 */
export interface BlurFillGraph {
    layout: TgpuBindGroupLayout
    kernel: (cx: number, cy: number) => void
    Params: d.AnyWgslStruct
}

/** Bright-buffer storage format for a bloom pre-pass. Filterable (so the blur's H pass can bind it
 *  SAMPLED), a valid write-only storage format (so the pre-pass can `textureStore` into it), and it
 *  holds HDR values above 1.0 — the one format that satisfies all three roles. */
const BRIGHT_FORMAT = 'rgba16float' as const

/**
 * The bloom pre-pass graph with a UNIFORM blur radius: bright-extract the canvas-res child RTT into
 * `brightMap`. It writes no radius map: with one radius for the frame the bloom runs the fixed
 * blur, which takes its size on the CPU.
 *
 * `kernelName` is the emitted WGSL fn name — pass the consumer's existing name so its snapshot
 * doesn't move.
 */
export function buildBloomExtractGraph(computeWidth: number, computeHeight: number, kernelName: string) {
    const Params = d.struct({threshold: d.f32, ...MAP_SOURCE_DIM_FIELDS})
    const layout = tgpu.bindGroupLayout({
        childTexture: {texture: d.texture2d(d.f32)},
        brightMap: {storageTexture: d.textureStorage2d(BRIGHT_FORMAT, 'write-only')},
        params: {uniform: Params},
    })

    const kernel = tgpu.fn([d.u32, d.u32])((cx, cy) => {
        'use gpu'
        const p = layout.$.params
        const bright = bloomExtractSoftKnee(
            layout.$.childTexture, cx, cy,
            d.vec2f(p.inputWidth, p.inputHeight), d.vec2f(computeWidth, computeHeight), p.threshold,
        )
        std.textureStore(layout.$.brightMap, d.vec2u(cx, cy), bright)
    }).$name(kernelName)

    return {layout, kernel, Params}
}

/**
 * The bloom pre-pass graph with a MAP-DRIVEN blur radius. Bright extraction is identical to
 * {@link buildBloomExtractGraph}; the radius comes from a nearest tap on the map SOURCE (a
 * canvas-resolution RTT, bound late) pushed through the shared remap window. No `× 0.36` scaling —
 * a bloom's size prop is already in pixels.
 */
export function buildBloomExtractMapGraph(
    computeWidth: number,
    computeHeight: number,
    kernelName: string,
    channel: BlurMapChannel,
) {
    const Params = d.struct({threshold: d.f32, ...MAP_SOURCE_DIM_FIELDS, ...REMAP_WINDOW_FIELDS})
    const layout = tgpu.bindGroupLayout({
        childTexture: {texture: d.texture2d(d.f32)},
        source: {texture: d.texture2d(d.f32)},
        brightMap: {storageTexture: d.textureStorage2d(BRIGHT_FORMAT, 'write-only')},
        blurMap: {storageTexture: d.textureStorage2d(BLUR_MAP_FORMAT, 'write-only')},
        params: {uniform: Params},
    })
    const channelScalar = mapSourceScalar(channel)

    const kernel = tgpu.fn([d.u32, d.u32])((cx, cy) => {
        'use gpu'
        const p = layout.$.params
        const iw = p.inputWidth
        const ih = p.inputHeight
        const bright = bloomExtractSoftKnee(
            layout.$.childTexture, cx, cy,
            d.vec2f(iw, ih), d.vec2f(computeWidth, computeHeight), p.threshold,
        )
        std.textureStore(layout.$.brightMap, d.vec2u(cx, cy), bright)

        const u = (d.f32(cx) + 0.5) / computeWidth
        const v = (d.f32(cy) + 0.5) / computeHeight
        const srcX = std.clamp(d.i32(std.round(u * iw)), 0, d.i32(iw - 1))
        const srcY = std.clamp(d.i32(std.round(v * ih)), 0, d.i32(ih - 1))
        const mapSample = std.textureLoad(layout.$.source, d.vec2u(d.u32(srcX), d.u32(srcY)), 0)
        const radius = applyRemapWindow(
            channelScalar(mapSample), p.inputMin, p.inputMax, p.outputMin, p.outputMax, p.curve,
        )
        std.textureStore(layout.$.blurMap, d.vec2u(cx, cy), d.vec4f(radius, 0.0, 0.0, 1.0))
    }).$name(kernelName)

    return {layout, kernel, Params}
}

/**
 * Compute resolution for a bloom: cap the LONGER edge at the default long edge and derive the other
 * from the canvas aspect. A fixed 1024×640 grid stretches the glow kernel on any other aspect —
 * the blur works in compute pixels, so non-square compute pixels smear it directionally.
 */
export function aspectAwareComputeRes(canvasWidth: number, canvasHeight: number): {width: number; height: number} {
    const LONG_EDGE = Math.max(DEFAULT_COMPUTE_WIDTH, DEFAULT_COMPUTE_HEIGHT)
    const aspect = canvasHeight > 0 ? canvasWidth / canvasHeight : 1
    return {
        width: Math.max(8, aspect >= 1 ? LONG_EDGE : Math.round(LONG_EDGE * aspect)),
        height: Math.max(8, aspect >= 1 ? Math.round(LONG_EDGE / aspect) : LONG_EDGE),
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
// COMPUTE-HOOK LIFECYCLE
//
// Every compute-backed blur wires the same six things: RTT the child, allocate the blur, publish
// its output as a compute texture, follow resize, bind the child's RTT late (the pass manager
// allocates it AFTER composition), and write per-frame params before dispatching. Only the params
// and the radius policy are per-shader. These wrappers own the rest.
//
// All three return the compute node directly, so a shader's `compute` hook is a one-liner plus its
// own bypasses. They return `null` for "no child" and "no device" — the fragment's
// compute-unavailable fallback covers both (see `composeBlurredOverSharp`).
// ══════════════════════════════════════════════════════════════════════════════════════════════

export {computeReuse, type ComputeReuse} from './reuse'

/** What a `compute` hook returns. */
type BlurComputeNode = NonNullable<ReturnType<GpuComputeNode>>

/** Key the blurred buffer is published under in `outputs` unless overridden. */
const DEFAULT_BLURRED_KEY = 'blurredTexture'

function canvasPixels(dimensions: {width: number; height: number}) {
    return {width: Math.max(1, Math.round(dimensions.width)), height: Math.max(1, Math.round(dimensions.height))}
}

export interface FixedBlurComputeConfig {
    /** Per-frame Gaussian radius in INPUT (canvas) pixels. Read live so mouse/auto drivers pull through. */
    radius: () => number
    halfKernel?: number
    outputKey?: string
}

/**
 * A uniform-radius separable Gaussian over the composed child. Blur's static path and ChannelBlur.
 */
export function withFixedBlurCompute(params: GpuFragmentParams, config: FixedBlurComputeConfig): BlurComputeNode | null {
    const {childNode, gpu, convertToTexture, registerComputeTexture, onCleanup, onResize, dimensions} = params
    if (!childNode) return null
    const root = gpu?.root
    if (!root) return null
    const outputKey = config.outputKey ?? DEFAULT_BLURRED_KEY

    // The composed child, RTT'd once: the blur's input AND the sharp layer the fragment composites.
    const childTexture = convertToTexture(childNode)
    const canvas = canvasPixels(dimensions)
    const gaussian = createGaussianBlurCompute(root, null, canvas.width, canvas.height, onCleanup, config.halfKernel)
    const blurredTexture = registerComputeTexture(gaussian.outputTexture)

    // Same child and radius as the last dispatch: the blurred buffer already holds the result
    const reuse = computeReuse()
    onResize(({width, height}) => {
        const next = canvasPixels({width, height})
        gaussian.setInputDimensions(next.width, next.height)
        reuse.reset()
    })

    return {
        // A blur of what it reads and nothing else: not collected while its layer is faded out
        pure: true,
        outputs: {childTexture, [outputKey]: blurredTexture},
        bindInputs: (resolve) => {
            const src = resolve(childTexture.key)
            if (src) gaussian.setInputTexture(src.texture as never)
            reuse.reset()
        },
        getComputeNodes: () => {
            const radius = config.radius()
            if (reuse.same([childTexture], radius)) return []
            // The radius is written as a step of the dispatch: it's this blur's own buffers, not
            // new content for the frame's passes (the renderer counts other queue writes as
            // content, and would redraw a still child for every step of an animated radius)
            return [() => gaussian.updateRadius(radius), ...gaussian.computeSteps]
        },
    }
}

export interface VariableBlurComputeConfig {
    /**
     * Build the radius-map fill graph at the blur's compute resolution. Its layout MUST bind
     * `blurMap` (write-only, {@link BLUR_MAP_FORMAT}) and `params`; with `source` set it must also
     * bind a `source` sampled texture.
     */
    buildFill: (computeWidth: number, computeHeight: number) => BlurFillGraph
    /**
     * Per-frame values for the fill params. `dims` is the live canvas size in device pixels;
     * `window` is the live remap window, present only on the map-driven path.
     */
    fillValues: (dims: {width: number; height: number}, window?: GpuMapWindow) => Record<string, number>
    /** Map-driven radius: pass `getMapInfo(prop)`. Its source RTT is bound late, like the child. */
    source?: GpuMapInfo
    halfKernel?: number
    /** Build the three-radius (per-channel) kernel variant. Enable only while the dispersion is non-zero. */
    chromatic?: boolean
    /** Per-frame detail dials (see `VariableBlurComputeResult.setDetail`). */
    detail?: () => {jitter: number; dispersion: number}
    outputKey?: string
}

/**
 * A per-pixel-radius Gaussian whose radius map is filled by a caller-supplied kernel each frame.
 * ProgressiveBlur, TiltShift, and Blur's map-driven path.
 */
export function withVariableBlurCompute(params: GpuFragmentParams, config: VariableBlurComputeConfig): BlurComputeNode | null {
    const {childNode, gpu, convertToTexture, registerComputeTexture, onCleanup, onResize, dimensions} = params
    if (!childNode) return null
    const root = gpu?.root
    if (!root) return null
    const outputKey = config.outputKey ?? DEFAULT_BLURRED_KEY
    const source = config.source

    const childTexture = convertToTexture(childNode)
    let canvas = canvasPixels(dimensions)
    const variable = createVariableGaussianBlurCompute(
        root, null, canvas.width, canvas.height, onCleanup, config.halfKernel, undefined, undefined, {chromatic: config.chromatic},
    )
    const blurredTexture = registerComputeTexture(variable.outputTexture)

    const fill = config.buildFill(variable.computeWidth, variable.computeHeight)
    // The fill graph's params struct is opaque here (each shader declares its own geometry fields),
    // so the uniform and its per-frame write are typed through `never` — the shader's `fillValues`
    // return type is what actually keeps the two in step.
    const fillParams = root.createUniform(fill.Params as never)
    // kit types blurMapTexture as a plain TgpuTexture (no StorageFlag in its type) — hence the cast.
    const blurMap = variable.blurMapTexture as never
    // Static fill: nothing late to wait for, so the bind group exists now. Map-driven fill: the
    // source RTT is allocated after composition, so the pipeline stays unbound until `bindInputs`.
    const fillStepOpts = {size: [variable.computeWidth, variable.computeHeight] as [number, number]}
    let fillStep = source
        ? createGuardedCompute(root, (cx: number, cy: number) => {
            'use gpu'
            fill.kernel(cx, cy)
        }, fillStepOpts)
        : createGuardedCompute(root, (cx: number, cy: number) => {
            'use gpu'
            fill.kernel(cx, cy)
        }, {...fillStepOpts, bindGroup: root.createBindGroup(fill.layout as never, {blurMap, params: fillParams.buffer} as never)})

    const reuse = computeReuse()
    // The radius map is made from the fill's values (and the map source), not from the child: a
    // still map under a moving child is filled once
    const mapReuse = computeReuse()
    onResize(({width, height}) => {
        canvas = canvasPixels({width, height})
        variable.setInputDimensions(canvas.width, canvas.height)
        reuse.reset()
        mapReuse.reset()
    })

    return {
        // A blur of what it reads and nothing else: not collected while its layer is faded out
        pure: true,
        outputs: {childTexture, [outputKey]: blurredTexture},
        bindInputs: (resolve) => {
            reuse.reset()
            mapReuse.reset()
            const src = resolve(childTexture.key)
            if (src) variable.setInputTexture(src.texture as never)
            if (!source) return
            const mapSrc = resolve(source.sourceTexture.key)
            if (mapSrc) {
                const bg = root.createBindGroup(fill.layout as never, {
                    source: mapSrc.texture, blurMap, params: fillParams.buffer,
                } as never)
                fillStep = fillStep.with(bg)
            }
        },
        getComputeNodes: () => {
            const values = config.fillValues(canvas, source?.window())
            const dials = config.detail?.()
            // Same child, map source and values as the last dispatch: the result is already there
            if (reuse.same([childTexture, source?.sourceTexture], [values, dials])) return []
            if (dials) variable.setDetail(dials.jitter, dials.dispersion)
            if (mapReuse.same([source?.sourceTexture], values)) return variable.computeSteps
            // The params write is a step of the dispatch: it's this compute's own buffer, not new
            // content for the frame's passes (the renderer counts other queue writes as content).
            // Then fill the radius map; the blur reads it per pixel.
            return [() => fillParams.write(values as never), fillStep, ...variable.computeSteps]
        },
    }
}

export interface BloomComputeConfig {
    /**
     * Build the extract graph at the bloom's compute resolution — normally a one-line delegate to
     * {@link buildBloomExtractGraph} carrying the shader's own kernel name (so its snapshot is
     * stable and its GPU-free resolve test has something to import).
     */
    buildExtract: (computeWidth: number, computeHeight: number) => BlurFillGraph
    /** The map-driven twin, via {@link buildBloomExtractMapGraph}. Required when `mapInfo` is given. */
    buildExtractMap?: (computeWidth: number, computeHeight: number, channel: BlurMapChannel) => BlurFillGraph
    /** Map-driven radius: pass `getMapInfo(sizeProp)`, or null for the uniform path. */
    mapInfo?: GpuMapInfo | null
    /** Per-frame soft-knee threshold in [0, 1]. */
    threshold: () => number
    /** Per-frame uniform bloom radius in canvas pixels (uniform path only). */
    radius: () => number
    /** Key the blurred bright buffer is published under (Glow: default; FilmStock: `halationTexture`). */
    outputKey?: string
}

/**
 * A bloom: bright-extract the child at aspect-aware compute resolution, then blur the extract.
 *
 * The blur's input dimensions ARE its compute dimensions here, so it reads the extract in place
 * and never needs `setInputDimensions` — only the extract kernel's canvas dims change on resize.
 * A bloom with one radius for the frame runs the fixed blur; one whose radius comes from a map
 * runs the per-pixel blur.
 */
export function withBloomCompute(params: GpuFragmentParams, config: BloomComputeConfig): BlurComputeNode | null {
    const {childNode, gpu, convertToTexture, registerComputeTexture, onCleanup, onResize, dimensions} = params
    if (!childNode) return null
    const root = gpu?.root
    if (!root) return null
    const outputKey = config.outputKey ?? DEFAULT_BLURRED_KEY
    const mapInfo = config.mapInfo ?? null

    const childTexture = convertToTexture(childNode)
    let canvas = canvasPixels(dimensions)
    const res = aspectAwareComputeRes(canvas.width, canvas.height)

    // Bright buffer at compute res: written by the extract (storage), sampled by the blur.
    const brightBuffer = root.createTexture({size: [res.width, res.height], format: BRIGHT_FORMAT}).$usage('storage', 'sampled')
    onCleanup(() => brightBuffer.destroy())

    const graph = mapInfo && config.buildExtractMap
        ? config.buildExtractMap(res.width, res.height, mapInfo.channel as BlurMapChannel)
        : config.buildExtract(res.width, res.height)
    // An extract that writes a radius map gives every pixel its own radius. One that doesn't has
    // one radius for the frame, which the fixed blur does in a fraction of the reads.
    const perPixel = 'blurMap' in graph.layout.entries
    const variable = perPixel
        ? createVariableGaussianBlurCompute(root, brightBuffer, res.width, res.height, onCleanup, undefined, res.width, res.height)
        : null
    const uniform = variable ? null : createGaussianBlurCompute(root, brightBuffer, res.width, res.height, onCleanup, undefined, res.width, res.height)
    const blur = (variable ?? uniform)!
    const blurredTexture = registerComputeTexture(blur.outputTexture)
    // A bloom radius has always meant the per-pixel blur's size: the fixed blur is held to it
    const spread = variableBlurSpread(DEFAULT_HALF_KERNEL)

    // Only the extract's child-RTT coord scaling changes on resize; the compute buffers are fixed.
    const reuse = computeReuse()
    onResize(({width, height}) => {
        canvas = canvasPixels({width, height})
        reuse.reset()
    })

    // Opaque params struct (the two variants differ) — see the note in `withVariableBlurCompute`.
    const prepassParams = root.createUniform(graph.Params as never)
    let prepassStep = createGuardedCompute(root, (cx: number, cy: number) => {
        'use gpu'
        graph.kernel(cx, cy)
    }, {size: [res.width, res.height]})

    return {
        // A blur of what it reads and nothing else: not collected while its layer is faded out
        pure: true,
        outputs: {childTexture, [outputKey]: blurredTexture},
        // The child RTT (and the size-map source) are allocated after composition.
        bindInputs: (resolve) => {
            reuse.reset()
            const src = resolve(childTexture.key)
            if (!src) return
            const mapSrc = mapInfo ? resolve(mapInfo.sourceTexture.key) : undefined
            if (mapInfo && !mapSrc) return
            const entries: Record<string, unknown> = {
                childTexture: src.texture,
                brightMap: brightBuffer,
                params: prepassParams.buffer,
            }
            // kit types blurMapTexture as a plain TgpuTexture (no StorageFlag in its type).
            if (variable) entries.blurMap = variable.blurMapTexture
            if (mapSrc) entries.source = mapSrc.texture
            prepassStep = prepassStep.with(root.createBindGroup(graph.layout as never, entries as never))
        },
        getComputeNodes: () => {
            const threshold = config.threshold()
            const radius = mapInfo ? 0 : config.radius()
            const values: Record<string, number> = mapInfo
                ? {threshold, inputWidth: canvas.width, inputHeight: canvas.height, ...remapWindowValues(mapInfo.window())}
                : {threshold, inputWidth: canvas.width, inputHeight: canvas.height}
            // An extract that still fills a radius map from one radius takes it as `size`
            if (variable && !mapInfo) values.size = radius
            if (reuse.same([childTexture, mapInfo?.sourceTexture], [values, radius])) return []
            // Written as steps of the dispatch (see withVariableBlurCompute)
            return [
                () => {
                    prepassParams.write(values as never)
                    uniform?.updateVariance(radius * radius * spread)
                },
                prepassStep,
                ...blur.computeSteps,
            ]
        },
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
// FRAGMENT COMPOSITE
// ══════════════════════════════════════════════════════════════════════════════════════════════

/**
 * The fragment tail every compute-backed blur shares: composite the canvas-resolution SHARP child
 * against the compute-resolution BLURRED buffer, and unpremultiply on the way back into the
 * straight-alpha blend pipeline (both textures hold premultiplied data — the child RTT always does).
 *
 * `compose` receives `(blurred, sharp)` samples at `ctx.uv` and returns the premultiplied result:
 * `blurred` as is for a plain blur (colour and alpha blur together, so edges soften without a dark
 * fringe), a mix by the shader's own blur-amount field for a selective one, a bloom add for a glow.
 * Pairing blurred colour with the sharp alpha darkens the inside of every transparent edge.
 *
 * When compute did not run — no device, or a shader's own bypass returned `null` from its `compute`
 * hook — this falls back to a sharp passthrough of the child RTT. That fallback is what makes the
 * GPU-free resolve gates work, so every consumer needs it and none should write it again.
 */
export function composeBlurredOverSharp(
    params: GpuFragmentParams,
    compose: (blurred: Expr, sharp: Expr) => Expr,
    options?: {blurredKey?: string; sharpKey?: string},
): Expr {
    const {childNode, computeOutputs, ctx, convertToTexture} = params
    if (!childNode) return ZERO
    const blurred = computeOutputs?.[options?.blurredKey ?? DEFAULT_BLURRED_KEY] as KitTexture | undefined
    const sharp = computeOutputs?.[options?.sharpKey ?? 'childTexture'] as KitTexture | undefined
    if (!blurred || !sharp) {
        const tex = convertToTexture(childNode)
        return call(unpremultiplyAlpha, 'unpremultiplyAlpha', [tex.sample(ctx.uv)])
    }
    const sharpSample = sharp.sample(ctx.uv)
    const blurredSample = blurred.sample(ctx.uv)
    return call(unpremultiplyAlpha, 'unpremultiplyAlpha', [compose(blurredSample, sharpSample)])
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
// PER-EFFECT FILL GRAPHS + COMPOSE FNS (behind std/effects/blurs' compute-backed nouns)
//
// Each compute-backed blur contributes two shader-specific pieces on top of the shared lifecycle
// wrappers above: the fill kernel that writes its radius map (its geometry ramp / map resolve) and
// the fragment compose fn that mixes the blurred buffer against the sharp child. They live here so
// the shader files carry no GPU code.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/**
 * Blur intensity (UI 0–200) → Gaussian pixel radius. The separable Gaussian derives its per-pass
 * sigma from this radius (sigmaH = radius × 0.5). The factor is `intensity × 0.36` — shared by
 * Blur, ProgressiveBlur, and TiltShift (their intensity props are all 0–100/0–200 UI scales over
 * the same pixel-radius mapping).
 */
export const INTENSITY_TO_RADIUS = 0.36
export const intensityToRadius = (intensity: number): number => intensity * INTENSITY_TO_RADIUS

/**
 * How far a full `dispersion` of ±1 spreads the per-channel radii of the chromatic variable blur:
 * red at `radius × (1 + 0.5)`, blue at `radius × (1 − 0.5)`.
 */
export const VARIABLE_BLUR_DISPERSION_SPREAD = 0.5

/**
 * ChannelBlur's per-channel UI intensity (0–100) → Gaussian pixel radius via the `× 0.1` factor. A
 * single fixed Gaussian runs at the MAX per-channel radius; the fragment then mixes each channel
 * between the sharp source and that one blurred buffer by `channelRadius / maxRadius` (an
 * approximation that avoids 6 dispatches / 6 storage textures).
 */
export const CHANNEL_INTENSITY_TO_RADIUS = 0.1
export const channelIntensityToRadius = (intensity: number): number => intensity * CHANNEL_INTENSITY_TO_RADIUS

// ── Blur (map-driven fill): canvas dims + the map remap window. ─────────────────────────────
function fillMapParams() {
    return d.struct({...MAP_SOURCE_DIM_FIELDS, ...REMAP_WINDOW_FIELDS})
}

/**
 * Blur's map-driven fill graph: per compute pixel, sample the map-source RTT at the corresponding
 * canvas pixel, extract the driving scalar from a channel, run the SAME remap `resolveMapForProp`
 * uses in the fragment path, scale to a pixel radius (× 0.36), and write it into the variable
 * blur's radius map. GPU-free (resolvable without a device). `channel` is a build-time constant —
 * the channel branch is comptime-folded, so each channel emits its own specialised WGSL.
 */
export function buildFillBlurMapGraph(computeWidth: number, computeHeight: number, channel: BlurMapChannel) {
    const Params = fillMapParams()
    const layout = tgpu.bindGroupLayout({
        source: {texture: d.texture2d(d.f32)},
        blurMap: {storageTexture: d.textureStorage2d(BLUR_MAP_FORMAT, 'write-only')},
        params: {uniform: Params},
    })

    const channelScalar = mapSourceScalar(channel)

    const kernel = tgpu.fn([d.u32, d.u32])((cx, cy) => {
        'use gpu'
        const p = layout.$.params
        // Map this compute pixel's center to the corresponding canvas pixel of the map source.
        const u = (d.f32(cx) + 0.5) / computeWidth
        const v = (d.f32(cy) + 0.5) / computeHeight
        const srcX = std.clamp(d.i32(std.round(u * p.inputWidth)), 0, d.i32(p.inputWidth - 1))
        const srcY = std.clamp(d.i32(std.round(v * p.inputHeight)), 0, d.i32(p.inputHeight - 1))
        const sample = std.textureLoad(layout.$.source, d.vec2u(d.u32(srcX), d.u32(srcY)), 0)

        // The shared channel + remap-window path — the same resolve `resolveMapForProp` runs in the
        // fragment, so a map-driven blur matches its static twin at the same effective intensity.
        const remapped = applyRemapWindow(
            channelScalar(sample), p.inputMin, p.inputMax, p.outputMin, p.outputMax, p.curve,
        )
        // Scale to pixel radius (mirrors the static path: intensity × 0.36).
        const radius = remapped * 0.36
        std.textureStore(layout.$.blurMap, d.vec2u(cx, cy), d.vec4f(radius, 0.0, 0.0, 1.0))
    }).$name('fillBlurMap')

    return {layout, kernel, Params}
}

/**
 * ChannelBlur's fragment composite: per-channel `mix(sharp, blurred, channelRadius / maxRadius)`.
 * The blur ran at `maxRadius = max(r, g, b, 0.01)`, so the max-intensity channel takes the full
 * blur, a zero channel stays exactly sharp, and intermediate channels linearly interpolate. Both
 * inputs are premultiplied, so alpha blurs too: each channel's coverage is the same mix applied to
 * alpha, and the result keeps the widest of the three. Every premultiplied channel then stays
 * within the alpha it is divided by, so a transparent child gets soft coloured fringes, not dark ones.
 */
export const channelBlurCompose = tgpu.fn([d.vec4f, d.vec4f, d.f32, d.f32, d.f32], d.vec4f)(
    (sharp, blurred, redIntensity, greenIntensity, blueIntensity) => {
        'use gpu'
        const redRadius = redIntensity * 0.1
        const greenRadius = greenIntensity * 0.1
        const blueRadius = blueIntensity * 0.1
        const maxRadius = std.max(std.max(std.max(redRadius, greenRadius), blueRadius), 0.01)
        const rMix = redRadius / maxRadius
        const gMix = greenRadius / maxRadius
        const bMix = blueRadius / maxRadius
        const finalR = std.mix(sharp.x, blurred.x, rMix)
        const finalG = std.mix(sharp.y, blurred.y, gMix)
        const finalB = std.mix(sharp.z, blurred.z, bMix)
        const alphaR = std.mix(sharp.w, blurred.w, rMix)
        const alphaG = std.mix(sharp.w, blurred.w, gMix)
        const alphaB = std.mix(sharp.w, blurred.w, bMix)
        return d.vec4f(finalR, finalG, finalB, std.max(std.max(alphaR, alphaG), alphaB))
    },
).$name('channelBlurCompose')

/**
 * ProgressiveBlur's directional blur amount at a UV: project the vector from the center onto the
 * (aspect-corrected) blur direction, clamp to the forward half-plane, and ramp it over `falloff`.
 * `center` is the TRANSFORMED position (transformPosition stores `(x, 1 - y)`), so `1.0 - centerY`
 * recovers the authored y. Pure float; used by the fill kernel to build the per-pixel radius map.
 */
export const progressiveBlurAmount = tgpu.fn([d.f32, d.f32, d.f32, d.f32, d.vec2f, d.f32], d.f32)(
    (angleDeg, centerX, centerY, falloff, uv, aspect) => {
        'use gpu'
        const angleRad = angleDeg * DEG_TO_RAD
        const direction = d.vec2f(std.cos(angleRad) / aspect, std.sin(angleRad))
        const centerPos = d.vec2f(centerX, 1.0 - centerY)
        const centeredUV = uv.sub(centerPos)
        const directionalDist = std.max(0.0, std.dot(centeredUV, direction))
        return std.smoothstep(0.0, falloff, directionalDist)
    },
).$name('progressiveBlurAmount')

// ── ProgressiveBlur fill params: geometry (angle/center/falloff) + aspect + the max radius. ──
function progressiveFillParams() {
    return d.struct({
        angle: d.f32,
        centerX: d.f32,
        centerY: d.f32,
        falloff: d.f32,
        aspect: d.f32,
        maxRadius: d.f32,
    })
}

// ── Map-driven variant: geometry (minus the single maxRadius) + the map-source canvas dims + the
// remap window. The per-pixel maxRadius is sampled from the map source and remapped, then scaled
// by the directional blur amount. ──
function progressiveFillMapParams() {
    return d.struct({
        angle: d.f32,
        centerX: d.f32,
        centerY: d.f32,
        falloff: d.f32,
        aspect: d.f32,
        ...MAP_SOURCE_DIM_FIELDS,
        ...REMAP_WINDOW_FIELDS,
    })
}

/**
 * ProgressiveBlur's fill graph: the kernel writes `blurAmount × maxRadius` (input pixels) into the
 * variable blur's radius map. GPU-free.
 */
export function buildProgressiveBlurFillGraph(computeWidth: number, computeHeight: number) {
    const Params = progressiveFillParams()
    const layout = tgpu.bindGroupLayout({
        blurMap: {storageTexture: d.textureStorage2d(BLUR_MAP_FORMAT, 'write-only')},
        params: {uniform: Params},
    })

    const kernel = tgpu.fn([d.u32, d.u32])((cx, cy) => {
        'use gpu'
        const p = layout.$.params
        // UV is naturally normalized — independent of canvas size (`(cx + 0.5) / computeWidth`).
        const u = (d.f32(cx) + 0.5) / computeWidth
        const v = (d.f32(cy) + 0.5) / computeHeight
        const blurAmount = progressiveBlurAmount(p.angle, p.centerX, p.centerY, p.falloff, d.vec2f(u, v), p.aspect)
        const radius = blurAmount * p.maxRadius
        std.textureStore(layout.$.blurMap, d.vec2u(cx, cy), d.vec4f(radius, 0.0, 0.0, 1.0))
    }).$name('progressiveBlurFillBlurMap')

    return {layout, kernel, Params}
}

/**
 * ProgressiveBlur's MAP-DRIVEN fill graph. The per-pixel max radius is sampled from the map SOURCE
 * (canvas-resolution RTT), remapped through the same window `resolveMapForProp` uses in the
 * fragment path, scaled `× 0.36`, then multiplied by the directional blur amount. Bind-group adds
 * the `source` texture (bound late — its RTT is allocated after composition).
 */
export function buildProgressiveBlurFillMapGraph(computeWidth: number, computeHeight: number, channel: BlurMapChannel) {
    const Params = progressiveFillMapParams()
    const layout = tgpu.bindGroupLayout({
        source: {texture: d.texture2d(d.f32)},
        blurMap: {storageTexture: d.textureStorage2d(BLUR_MAP_FORMAT, 'write-only')},
        params: {uniform: Params},
    })

    const channelScalar = mapSourceScalar(channel)

    const kernel = tgpu.fn([d.u32, d.u32])((cx, cy) => {
        'use gpu'
        const p = layout.$.params
        const u = (d.f32(cx) + 0.5) / computeWidth
        const v = (d.f32(cy) + 0.5) / computeHeight
        const blurAmount = progressiveBlurAmount(p.angle, p.centerX, p.centerY, p.falloff, d.vec2f(u, v), p.aspect)

        // Map this compute pixel's center to the corresponding canvas pixel of the map source, then
        // through the shared channel + remap-window path (identical to the fragment's map resolve).
        const srcX = std.clamp(d.i32(std.round(u * p.inputWidth)), 0, d.i32(p.inputWidth - 1))
        const srcY = std.clamp(d.i32(std.round(v * p.inputHeight)), 0, d.i32(p.inputHeight - 1))
        const sample = std.textureLoad(layout.$.source, d.vec2u(d.u32(srcX), d.u32(srcY)), 0)
        const remapped = applyRemapWindow(
            channelScalar(sample), p.inputMin, p.inputMax, p.outputMin, p.outputMax, p.curve,
        )
        const radius = blurAmount * (remapped * INTENSITY_TO_RADIUS)
        std.textureStore(layout.$.blurMap, d.vec2u(cx, cy), d.vec4f(radius, 0.0, 0.0, 1.0))
    }).$name('progressiveBlurFillBlurMapVariable')

    return {layout, kernel, Params}
}

/**
 * TiltShift's blur amount at a UV: perpendicular distance from the (aspect-corrected) focus line,
 * ramped from the sharp band (`focusWidth = width × 0.5`) out over `falloff`. `center` is the
 * TRANSFORMED position (transformPosition stores `(x, 1 - y)`), so `1.0 - center.y` recovers the
 * authored y. Pure float. Shared by BOTH the fill kernel (to build the per-pixel radius map) AND
 * the fragment (to keep in-focus pixels crisp), so the two can never drift.
 */
export const tiltShiftBlurAmount = tgpu.fn([d.f32, d.vec2f, d.f32, d.f32, d.vec2f, d.f32], d.f32)(
    (angleDeg, center, width, falloff, uv, aspect) => {
        'use gpu'
        const angleRad = angleDeg * DEG_TO_RAD
        const perpVector = d.vec2f(std.sin(angleRad) * -1.0, std.cos(angleRad))
        const centerPos = d.vec2f(center.x, 1.0 - center.y)
        const centeredUV = uv.sub(centerPos)
        const aspectCorrectedUV = d.vec2f(centeredUV.x * aspect, centeredUV.y)
        const distFromLine = std.abs(std.dot(aspectCorrectedUV, perpVector))
        const focusWidth = width * 0.5
        return std.smoothstep(focusWidth, focusWidth + falloff, distFromLine)
    },
).$name('tiltShiftBlurAmount')

// ── TiltShift fill params: geometry (angle/center/width/falloff) + aspect + the max radius. ──
function tiltShiftFillParams() {
    return d.struct({
        angle: d.f32,
        centerX: d.f32,
        centerY: d.f32,
        width: d.f32,
        falloff: d.f32,
        aspect: d.f32,
        maxRadius: d.f32,
    })
}

// ── Map-driven variant: geometry (minus the single maxRadius) + the map-source canvas dims + the
// remap window. ──
function tiltShiftFillMapParams() {
    return d.struct({
        angle: d.f32,
        centerX: d.f32,
        centerY: d.f32,
        width: d.f32,
        falloff: d.f32,
        aspect: d.f32,
        ...MAP_SOURCE_DIM_FIELDS,
        ...REMAP_WINDOW_FIELDS,
    })
}

/**
 * TiltShift's fill graph: the kernel writes `blurAmount × maxRadius` (input pixels) into the
 * variable blur's radius map. GPU-free.
 */
export function buildTiltShiftFillGraph(computeWidth: number, computeHeight: number) {
    const Params = tiltShiftFillParams()
    const layout = tgpu.bindGroupLayout({
        blurMap: {storageTexture: d.textureStorage2d(BLUR_MAP_FORMAT, 'write-only')},
        params: {uniform: Params},
    })

    const kernel = tgpu.fn([d.u32, d.u32])((cx, cy) => {
        'use gpu'
        const p = layout.$.params
        // UV is naturally normalized — independent of canvas size.
        const u = (d.f32(cx) + 0.5) / computeWidth
        const v = (d.f32(cy) + 0.5) / computeHeight
        const blurAmount = tiltShiftBlurAmount(p.angle, d.vec2f(p.centerX, p.centerY), p.width, p.falloff, d.vec2f(u, v), p.aspect)
        const radius = blurAmount * p.maxRadius
        std.textureStore(layout.$.blurMap, d.vec2u(cx, cy), d.vec4f(radius, 0.0, 0.0, 1.0))
    }).$name('tiltShiftFillBlurMap')

    return {layout, kernel, Params}
}

/**
 * TiltShift's MAP-DRIVEN fill graph. The per-pixel max radius is sampled from the map SOURCE,
 * remapped through the fragment path's window, scaled `× 0.36`, then multiplied by the tilt-shift
 * blur amount. Bind-group adds the `source` texture (bound late).
 */
export function buildTiltShiftFillMapGraph(computeWidth: number, computeHeight: number, channel: BlurMapChannel) {
    const Params = tiltShiftFillMapParams()
    const layout = tgpu.bindGroupLayout({
        source: {texture: d.texture2d(d.f32)},
        blurMap: {storageTexture: d.textureStorage2d(BLUR_MAP_FORMAT, 'write-only')},
        params: {uniform: Params},
    })

    const channelScalar = mapSourceScalar(channel)

    const kernel = tgpu.fn([d.u32, d.u32])((cx, cy) => {
        'use gpu'
        const p = layout.$.params
        const u = (d.f32(cx) + 0.5) / computeWidth
        const v = (d.f32(cy) + 0.5) / computeHeight
        const blurAmount = tiltShiftBlurAmount(p.angle, d.vec2f(p.centerX, p.centerY), p.width, p.falloff, d.vec2f(u, v), p.aspect)

        // Map this compute pixel's center to the corresponding canvas pixel of the map source, then
        // through the shared channel + remap-window path (identical to the fragment's map resolve).
        const srcX = std.clamp(d.i32(std.round(u * p.inputWidth)), 0, d.i32(p.inputWidth - 1))
        const srcY = std.clamp(d.i32(std.round(v * p.inputHeight)), 0, d.i32(p.inputHeight - 1))
        const sample = std.textureLoad(layout.$.source, d.vec2u(d.u32(srcX), d.u32(srcY)), 0)
        const remapped = applyRemapWindow(
            channelScalar(sample), p.inputMin, p.inputMax, p.outputMin, p.outputMax, p.curve,
        )
        const radius = blurAmount * (remapped * INTENSITY_TO_RADIUS)
        std.textureStore(layout.$.blurMap, d.vec2u(cx, cy), d.vec4f(radius, 0.0, 0.0, 1.0))
    }).$name('tiltShiftFillBlurMapVariable')

    return {layout, kernel, Params}
}

/**
 * Glow's bloom composite: original color plus the intensity-scaled blurred bloom, with the glow
 * aura extending into transparent areas (composite the blurred coverage OVER the child's alpha so
 * the halo isn't clipped to `original.a`). Pure float.
 */
export const glowCompose = tgpu.fn([d.vec4f, d.vec4f, d.f32], d.vec4f)(
    (original, bloom, intensity) => {
        'use gpu'
        const finalColor = original.xyz.add(bloom.xyz.mul(intensity))
        const glowAlpha = std.clamp(bloom.w * intensity, 0.0, 1.0)
        const finalAlpha = original.w + glowAlpha * (1.0 - original.w)
        return d.vec4f(finalColor, finalAlpha)
    },
).$name('glowCompose')

/** The halo's strength for a size a driver moves: none at 0, all of it from one pixel up. */
export const glowStrength = tgpu.fn([d.f32, d.f32], d.f32)(
    (intensity, size) => {
        'use gpu'
        return intensity * std.clamp(size, 0.0, 1.0)
    },
).$name('glowStrength')

/** Glow's combined bright-extract + blur-map fill pre-pass (uniform static size). GPU-free. */
export const buildGlowPrepassGraph = (computeWidth: number, computeHeight: number) =>
    buildBloomExtractGraph(computeWidth, computeHeight, 'glowExtractAndFill')

/** Glow's MAP-DRIVEN pre-pass: bright extraction is identical; the blur radius per pixel is sampled
 *  from the size-map SOURCE and remapped through the same window the fragment path uses. No
 *  `× 0.36` — Glow's size is already in pixels. */
export const buildGlowPrepassMapGraph = (computeWidth: number, computeHeight: number, channel: BlurMapChannel) =>
    buildBloomExtractMapGraph(computeWidth, computeHeight, 'glowExtractAndFillVariable', channel)


// ═══════════════════════════════════════════════════════════════════════════════════════
// Aperture-table (bokeh) gather. Single-pass scatter-as-gather defocus over a CPU-precomputed
// aperture tap table: tap positions are generated inside the chosen aperture shape (unit-radius
// space) and uploaded as a small uniform; the kernels only rotate + scale them. That makes the
// aperture shape a RUNTIME value (switching shapes rewrites 1.6KB — no recompile) and supports
// shapes a per-angle radius function never could (heart, ring).
// ═══════════════════════════════════════════════════════════════════════════════════════
// ── Fold-time constants (Math.* is unproven inside a `'use gpu'` body — kit convention). ──────────
/** Vogel-spiral golden angle: distributes N taps evenly over a disc with no clumping. */
const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5))
const BOKEH_TWO_PI = Math.PI * 2

/** Radius UI (0–100) → gather radius in input/canvas pixels. Max ~80px disc — creamy but bounded so
 *  the fixed tap comb stays dense enough to keep discs clean. */
export const BOKEH_RADIUS_SCALE = 0.8
export const bokehRadiusToPixels = (radius: number): number => radius * BOKEH_RADIUS_SCALE

/** Soft-knee width for the highlight boost mask (luminance units above threshold). */
const HIGHLIGHT_KNEE = 0.35
/** Rim brightening: real bokeh discs are brighter at the edge ("soap-bubble" aperture). Baked
 *  constants (not props) — a subtle, always-on lens characteristic. Folded into each tap's
 *  precomputed rim weight (`1 + EDGE_BOOST · edgeProximity^EDGE_POWER`), so only taps near the
 *  aperture boundary lift. */
const EDGE_BOOST = 0.6
const EDGE_POWER = 8.0
/** SDF band (unit-aperture units) inside the boundary over which the rim boost ramps in — the
 *  rejection-sampled shapes' analogue of the Vogel path's radial `rNorm^EDGE_POWER` falloff. */
const RIM_BAND = 0.25
/** Below this pixel radius the gather is a sharp single-tap copy (nothing to defocus). */
const PASSTHROUGH_RADIUS = 0.5

/** How far the cat-eye clipping circle shifts at the frame corner with `catEye` 1 (unit-aperture units; 2 would clip everything). */
const BOKEH_CATEYE_SHIFT = 1.4

/** Gathered-buffer format. rgba16float is storage-writable (the kernel `textureStore`s into it),
 *  sampled/filterable (the fragment bilinear-samples it at canvas resolution) AND holds HDR values
 *  above 1.0 — bright highlight discs keep their energy. Mirrors Glow's BRIGHT_FORMAT choice. */
const BOKEH_OUTPUT_FORMAT = 'rgba16float' as const

/** Fixed gather tap count. Bokeh isn't separable (a shaped disc can't split into two 1D passes),
 *  so taps cost linearly — but the gather runs at the kit blurs' capped compute resolution and the
 *  taps carry NO per-tap trig (positions are CPU-precomputed), so 100 taps lands in the same cost
 *  ballpark as the kit's fixed 2×49-tap separable Gaussian. One tier, no quality knob. */
export const BOKEH_TAP_COUNT = 100

// ═══════════════════════════════════════════════════════════════════════════════════════
// CPU tap-table generation — the aperture lives here, not in the kernel.
//
// Tap positions are precomputed on the CPU inside the chosen aperture shape (unit-radius space)
// and uploaded as a small uniform table; the kernel only rotates + scales them. That makes the
// aperture shape a RUNTIME prop (switching shapes rewrites 1.6KB — no recompile) and supports
// shapes a per-angle radius function never could (heart, ring). Shape math mirrors kit/sdf.ts.
// ═══════════════════════════════════════════════════════════════════════════════════════

export interface BokehTap {
    x: number
    y: number
    rim: number
}

export const BOKEH_SHAPES = ['blades', 'circle', 'star', 'heart', 'flower', 'cross', 'ring'] as const
export type BokehShape = (typeof BOKEH_SHAPES)[number]

/** Star/flower point count from the blades slider — below 3 points the shapes degenerate, so fall
 *  back to the classic 5-point look. */
const resolvePoints = (bladeCount: number): number => {
    const n = Math.round(bladeCount)
    return n >= 3 ? n : 5
}

/** Polygon aperture radius along direction `theta` for a regular `sides`-gon inscribed in the unit
 *  circle (vertices at r=1); `sides < 3` → circle. CPU mirror of the old GPU helper. */
export const bokehPolygonRadius = (theta: number, sides: number): number => {
    if (sides < 3) return 1
    const a = BOKEH_TWO_PI / sides
    const m = theta - a * Math.floor(theta / a + 0.5)
    return Math.cos(a * 0.5) / Math.cos(m)
}

// ── CPU mirrors of kit/sdf.ts shapes (unit aperture, y-down screen convention). ──────────────────
const SQRT2_OVER_4 = Math.SQRT2 / 4

/** Heart (iq) fit inside the unit circle, upright in y-down coords (lobes up, point down). */
const sdfHeart = (dx: number, dy: number): number => {
    const S = 1 / 0.75
    const px = Math.abs(dx) / S
    const py = -dy / S + 0.6
    if (px + py > 1) {
        const ax = px - 0.25
        const ay = py - 0.75
        return (Math.hypot(ax, ay) - SQRT2_OVER_4) * S
    }
    const b1y = py - 1
    const dot1 = px * px + b1y * b1y
    const m = Math.max(px + py, 0) * 0.5
    const b2x = px - m
    const b2y = py - m
    return Math.sqrt(Math.min(dot1, b2x * b2x + b2y * b2y)) * Math.sign(px - py) * S
}

/** Exact segment-based star polygon, outer radius 1. Tips at angle 0 / multiples of the sector. */
const sdfStar = (dx: number, dy: number, sides: number, innerRatio: number): number => {
    const len = Math.hypot(dx, dy)
    const angle = Math.atan2(dy, dx)
    const sector = BOKEH_TWO_PI / sides
    const idx = Math.floor(angle / sector + 0.5)
    const bn = angle - idx * sector
    const fpx = Math.abs(len * Math.sin(bn))
    const fpy = len * Math.cos(bn)
    const an = Math.PI / sides
    const ex = innerRatio * Math.sin(an)
    const ey = innerRatio * Math.cos(an) - 1
    const qx = fpx
    const qy = fpy - 1
    const t = Math.min(Math.max((qx * ex + qy * ey) / (ex * ex + ey * ey), 0), 1)
    const nx = fpx - ex * t
    const ny = fpy - (1 + ey * t)
    return Math.hypot(nx, ny) * Math.sign(ex * qy - ey * qx)
}

/** N-petalled flower (triangular radial wave), outer radius 1. Tips at angle 0 / sector multiples. */
const sdfFlower = (dx: number, dy: number, sides: number, innerRatio: number): number => {
    const angle = Math.atan2(dy, dx)
    const len = Math.hypot(dx, dy)
    const tAngle = (angle * sides) / BOKEH_TWO_PI
    const tFrac = tAngle - Math.floor(tAngle)
    const t = Math.abs(tFrac * 2 - 1)
    return len - (innerRatio + (1 - innerRatio) * t)
}

/** Plus-sign cross sized so rounding keeps the extent within the unit circle. */
const CROSS_SIZE = 0.92
const CROSS_THICKNESS = 0.3
const CROSS_ROUNDING = 0.08
const sdfCross = (dx: number, dy: number): number => {
    const px = Math.abs(dx)
    const py = Math.abs(dy)
    const dHoriz = Math.max(px - CROSS_SIZE, py - CROSS_THICKNESS)
    const dVert = Math.max(py - CROSS_SIZE, px - CROSS_THICKNESS)
    return Math.min(dHoriz, dVert) - CROSS_ROUNDING
}

/** Annulus — donut bokeh (mirror-lens look). Outer edge exactly 1. */
const RING_CENTERLINE = 0.72
const RING_HALF_WIDTH = 0.28
const sdfRing = (dx: number, dy: number): number => Math.abs(Math.hypot(dx, dy) - RING_CENTERLINE) - RING_HALF_WIDTH

/** Halton low-discrepancy sequence — deterministic, evenly-spread rejection candidates. */
const halton = (index: number, base: number): number => {
    let f = 1
    let r = 0
    let i = index
    while (i > 0) {
        f /= base
        r += f * (i % base)
        i = Math.floor(i / base)
    }
    return r
}

/** Star/flower tips point up in y-down screen coords: rotate the candidate so screen-up maps to
 *  the SDF's tip direction (angle 0). */
const toTipUp = (x: number, y: number): [number, number] => [-y, x]

/**
 * Aperture shape configs as DATA: the CPU SDF mirror each rejection-sampled shape samples against
 * (unit aperture, `points` from the blades slider where the shape uses it). `blades`/`circle` are
 * NOT here — they take the exact Vogel-spiral + polygon-radius path below, which is also the
 * fallback for unknown values.
 */
const APERTURE_SDF_SHAPES: Record<string, (x: number, y: number, points: number) => number> = {
    star: (x, y, points) => {
        const [rx, ry] = toTipUp(x, y)
        return sdfStar(rx, ry, points, 0.5)
    },
    flower: (x, y, points) => {
        const [rx, ry] = toTipUp(x, y)
        return sdfFlower(rx, ry, points, 0.55)
    },
    heart: (x, y) => sdfHeart(x, y),
    cross: (x, y) => sdfCross(x, y),
    ring: (x, y) => sdfRing(x, y),
}

/**
 * Precompute `tapCount` gather offsets inside the chosen aperture shape (unit-radius space,
 * unrotated) plus each tap's rim-brightening weight. Circle/blades use the exact Vogel-spiral +
 * polygon-radius math the kernel used to run per tap (pixel-identical look); the other shapes
 * rejection-sample a Halton sequence against the CPU SDF mirrors. Offsets are NEGATED so the
 * VISIBLE disc (a bright point spreads to pixels at `point − offset`) matches the shape's screen
 * orientation — hearts upright, star tips up. Deterministic: same inputs → same table.
 */
export function generateBokehTaps(shape: string, bladeCount: number, tapCount: number): BokehTap[] {
    const taps: BokehTap[] = []

    const shapeSdf = APERTURE_SDF_SHAPES[shape]
    if (!shapeSdf) {
        // 'blades' / 'circle' (and any unknown value): Vogel spiral warped by the polygon radius.
        const sides = shape === 'circle' ? 0 : bladeCount
        for (let i = 0; i < tapCount; i++) {
            const t = (i + 0.5) / tapCount
            const rNorm = Math.sqrt(t)
            const theta = i * GOLDEN_ANGLE
            const r = rNorm * bokehPolygonRadius(theta, sides)
            taps.push({
                x: -Math.cos(theta) * r,
                y: -Math.sin(theta) * r,
                rim: 1 + EDGE_BOOST * Math.pow(rNorm, EDGE_POWER),
            })
        }
        return taps
    }

    const points = resolvePoints(bladeCount)
    const sdf = (x: number, y: number): number => shapeSdf(x, y, points)

    // Rejection-sample the Halton(2,3) sequence over the unit square; every accepted point carries
    // its SDF-derived edge proximity as a precomputed rim weight. All shapes fit the unit circle and
    // cover ≥ ~25% of the square, so the candidate cap is never the limiting factor in practice.
    const MAX_CANDIDATES = 20000
    for (let idx = 1; taps.length < tapCount && idx <= MAX_CANDIDATES; idx++) {
        const x = halton(idx, 2) * 2 - 1
        const y = halton(idx, 3) * 2 - 1
        const dist = sdf(x, y)
        if (dist > 0) continue
        const prox = Math.min(Math.max(1 + dist / RIM_BAND, 0), 1)
        taps.push({x: -x, y: -y, rim: 1 + EDGE_BOOST * prox * prox})
    }
    // Degenerate safety nets: cycle-pad a short table; a fully-empty one falls back to a circle.
    if (taps.length === 0) return generateBokehTaps('circle', 0, tapCount)
    for (let i = 0; taps.length < tapCount; i++) taps.push(taps[i % taps.length])
    // Some shape fits overshoot the unit disc a touch (heart scale, cross corner rounding) —
    // normalize back so `radius` means the same disc size for every aperture.
    const maxLen = taps.reduce((max, tap) => Math.max(max, Math.hypot(tap.x, tap.y)), 0)
    if (maxLen > 1) {
        const inv = 1 / maxLen
        for (const tap of taps) {
            tap.x *= inv
            tap.y *= inv
        }
    }
    return taps
}

/** Map-driven channel (the driving scalar the radius-map source contributes per pixel). Same four
 *  channels the fragment map path supports; a build-time constant so the branch is comptime-folded
 *  (Blur's `BlurMapChannel` precedent). */
export type BokehMapChannel = BlurMapChannel

// ── Uniform-radius kernel params: the gather radius (input px) + look controls + input canvas dims.
// The aperture rotation ships as a CPU-computed cos/sin pair — the kernel just rotates taps. ──
function bokehParams() {
    return d.struct({
        radius: d.f32,
        highlightGain: d.f32,
        highlightThreshold: d.f32,
        rotCos: d.f32,
        rotSin: d.f32,
        chromaticFringe: d.f32,
        catEye: d.f32,
        inputWidth: d.f32,
        inputHeight: d.f32,
    })
}

// ── Map-driven kernel params: look controls + input canvas dims + the remap window (the per-pixel
// radius is sampled from the map SOURCE and remapped, then scaled × RADIUS_SCALE). ──
function bokehMapParams() {
    return d.struct({
        highlightGain: d.f32,
        highlightThreshold: d.f32,
        rotCos: d.f32,
        rotSin: d.f32,
        chromaticFringe: d.f32,
        catEye: d.f32,
        ...MAP_SOURCE_DIM_FIELDS,
        ...REMAP_WINDOW_FIELDS,
    })
}

/**
 * Highlight-weighting stage (the bokeh trick): weight bright taps up so they dominate the gather
 * and form discs instead of washing out. Soft-knee smoothstep above `threshold`; `rim` carries the
 * tap's precomputed rim-brightening lift. Separable from the gather (pure per-tap math), shared by
 * the uniform-radius and map-driven kernels.
 */
export const bokehHighlightWeight = tgpu.fn([d.vec4f, d.f32, d.f32, d.f32], d.f32)(
    (base, threshold, gain, rim) => {
        'use gpu'
        const lum = std.dot(base.xyz, d.vec3f(0.2126, 0.7152, 0.0722))
        const hi = std.smoothstep(threshold, threshold + HIGHLIGHT_KNEE, lum)
        return (1.0 + gain * hi * hi) * rim
    },
).$name('bokehHighlightWeight')

/**
 * GPU-free construction of the single-pass bokeh gather node graph (bind-group layout + kernel fn).
 * Bokeh is NOT separable, so unlike the kit's 2-pass Gaussian this scatters-as-gather over the
 * precomputed aperture tap table in ONE pass: for each output pixel it walks `tapCount` taps (unit
 * aperture offsets, rotated by the uniform cos/sin and scaled by the gather radius), boosts bright
 * taps via the highlight-weighting stage, brightens the rim via each tap's precomputed weight, and
 * optionally fringes the R/B channels for a lens look. Mirrors kit/blur's `buildFixedBlurGraph`
 * style (GPU-free, 2D dispatch — no manual bounds guard, SAMPLED `textureLoad` with a mip level
 * for the input, STORAGE `textureStore` for the output).
 *
 * The tap loop itself is an ATOMIC gather core — irreducible: one gather integral whose taps
 * accumulate into shared color/alpha/weight sums, with the chromatic-fringe taps bound to this
 * graph's layout (conditional textureLoads can't leave the kernel) — so the loop does not
 * decompose past the weighting stage above.
 */
export function buildBokehGraph(computeWidth: number, computeHeight: number, tapCount: number) {
    const TAPS = tapCount
    const Params = bokehParams()
    const TapArray = d.arrayOf(d.vec4f, TAPS)
    const layout = tgpu.bindGroupLayout({
        input: {texture: d.texture2d(d.f32)},
        output: {storageTexture: d.textureStorage2d(BOKEH_OUTPUT_FORMAT, 'write-only')},
        params: {uniform: Params},
        taps: {uniform: TapArray},
    })

    const kernel = tgpu.fn([d.u32, d.u32])((cx, cy) => {
        'use gpu'
        const p = layout.$.params
        const radius = p.radius
        // Map this compute pixel's center into input-pixel space (uniform-backed dims → resize pulls
        // through without recompile). Working in input pixels keeps discs perfectly round.
        const inputCx = (d.f32(cx) + 0.5) * p.inputWidth / computeWidth - 0.5
        const inputCy = (d.f32(cy) + 0.5) * p.inputHeight / computeHeight - 0.5
        const inputWm1 = d.i32(p.inputWidth - 1)
        const inputHm1 = d.i32(p.inputHeight - 1)

        if (radius < PASSTHROUGH_RADIUS) {
            const sx = std.clamp(d.i32(std.round(inputCx)), 0, inputWm1)
            const sy = std.clamp(d.i32(std.round(inputCy)), 0, inputHm1)
            const texel = std.textureLoad(layout.$.input, d.vec2u(d.u32(sx), d.u32(sy)), 0)
            std.textureStore(layout.$.output, d.vec2u(cx, cy), texel)
        } else {
            const gain = p.highlightGain
            const threshold = p.highlightThreshold
            const fringe = p.chromaticFringe
            const rotC = p.rotCos
            const rotS = p.rotSin
            // Optical vignetting (cat-eye): a second unit circle, shifted toward the frame edge by
            // `catEye × distance from centre`, clips the aperture into a lens shape that grows
            // toward the corners. At catEye 0 the shift is zero and every tap stays inside it.
            const aspect = p.inputWidth / p.inputHeight
            const vu = ((d.f32(cx) + 0.5) / computeWidth - 0.5) * aspect
            const vv = (d.f32(cy) + 0.5) / computeHeight - 0.5
            const vLen = std.sqrt(vu * vu + vv * vv)
            const vMax = std.sqrt(0.25 * aspect * aspect + 0.25)
            const shift = p.catEye * (vLen / vMax) * BOKEH_CATEYE_SHIFT / std.max(vLen, 0.0001)
            const barrelShift = d.vec2f(vu * shift, vv * shift)
            let accum = d.vec3f(0, 0, 0)
            let alphaAccum = d.f32(0)
            let wSum = d.f32(0)
            for (let i = 0; i < TAPS; i++) {
                // Precomputed unit-aperture tap: xy = offset, z = rim weight. Rotate + scale only.
                const tap = layout.$.taps[i]
                const ox = tap.x * rotC - tap.y * rotS
                const oy = tap.x * rotS + tap.y * rotC
                const off = d.vec2f(ox * radius, oy * radius)

                const sx = std.clamp(d.i32(std.round(inputCx + off.x)), 0, inputWm1)
                const sy = std.clamp(d.i32(std.round(inputCy + off.y)), 0, inputHm1)
                const base = std.textureLoad(layout.$.input, d.vec2u(d.u32(sx), d.u32(sy)), 0)

                // Chromatic fringe: sample R slightly outward, B slightly inward (lens dispersion).
                // Uniform branch (same fringe for all threads) → coherent, and textureLoad has no
                // derivative requirement, so the conditional loads are legal in compute.
                let colR = base.x
                let colB = base.z
                if (fringe > 0.001) {
                    const offR = off.mul(1.0 + fringe * 0.5)
                    const rx = std.clamp(d.i32(std.round(inputCx + offR.x)), 0, inputWm1)
                    const ry = std.clamp(d.i32(std.round(inputCy + offR.y)), 0, inputHm1)
                    colR = std.textureLoad(layout.$.input, d.vec2u(d.u32(rx), d.u32(ry)), 0).x
                    const offB = off.mul(1.0 - fringe * 0.5)
                    const bx = std.clamp(d.i32(std.round(inputCx + offB.x)), 0, inputWm1)
                    const by = std.clamp(d.i32(std.round(inputCy + offB.y)), 0, inputHm1)
                    colB = std.textureLoad(layout.$.input, d.vec2u(d.u32(bx), d.u32(by)), 0).z
                }
                const col = d.vec3f(colR, base.y, colB)

                // Highlight boost — the shared weighting stage (tap.z carries the rim lift).
                const barrel = 1.0 - std.smoothstep(1.02, 1.12, std.length(d.vec2f(ox, oy).add(barrelShift)))
                const w = bokehHighlightWeight(base, threshold, gain, tap.z) * barrel
                accum = accum.add(col.mul(w))
                alphaAccum = alphaAccum + base.w * w
                wSum = wSum + w
            }
            const invW = 1.0 / std.max(wSum, 0.0001)
            std.textureStore(layout.$.output, d.vec2u(cx, cy), d.vec4f(accum.mul(invW), alphaAccum * invW))
        }
    }).$name('bokehGather')

    return {layout, kernel, Params, TapArray}
}

/**
 * GPU-free construction of the MAP-DRIVEN gather graph. Identical gather to `buildBokehGraph`, but the
 * per-pixel radius is sampled from the radius-map SOURCE (canvas-resolution RTT), remapped through the
 * same window `resolveMapForProp` uses in the fragment path, then scaled × RADIUS_SCALE. The `source`
 * texture is bound late (its RTT is allocated after composition). Mirrors Glow's map-prepass remap math.
 */
export function buildBokehMapGraph(computeWidth: number, computeHeight: number, tapCount: number, channel: BokehMapChannel) {
    const TAPS = tapCount
    const Params = bokehMapParams()
    const TapArray = d.arrayOf(d.vec4f, TAPS)
    const channelScalar = mapSourceScalar(channel)
    const layout = tgpu.bindGroupLayout({
        input: {texture: d.texture2d(d.f32)},
        source: {texture: d.texture2d(d.f32)},
        output: {storageTexture: d.textureStorage2d(BOKEH_OUTPUT_FORMAT, 'write-only')},
        params: {uniform: Params},
        taps: {uniform: TapArray},
    })

    const kernel = tgpu.fn([d.u32, d.u32])((cx, cy) => {
        'use gpu'
        const p = layout.$.params
        const inputCx = (d.f32(cx) + 0.5) * p.inputWidth / computeWidth - 0.5
        const inputCy = (d.f32(cy) + 0.5) * p.inputHeight / computeHeight - 0.5
        const inputWm1 = d.i32(p.inputWidth - 1)
        const inputHm1 = d.i32(p.inputHeight - 1)

        // Per-pixel radius from the map source (nearest tap at the corresponding canvas pixel).
        const u = (d.f32(cx) + 0.5) / computeWidth
        const v = (d.f32(cy) + 0.5) / computeHeight
        const srcX = std.clamp(d.i32(std.round(u * p.inputWidth)), 0, inputWm1)
        const srcY = std.clamp(d.i32(std.round(v * p.inputHeight)), 0, inputHm1)
        const mapSample = std.textureLoad(layout.$.source, d.vec2u(d.u32(srcX), d.u32(srcY)), 0)
        // The shared channel + remap-window path — the same resolve the fragment map path runs.
        const remapped = applyRemapWindow(
            channelScalar(mapSample), p.inputMin, p.inputMax, p.outputMin, p.outputMax, p.curve,
        )
        const radius = remapped * BOKEH_RADIUS_SCALE

        if (radius < PASSTHROUGH_RADIUS) {
            const sx = std.clamp(d.i32(std.round(inputCx)), 0, inputWm1)
            const sy = std.clamp(d.i32(std.round(inputCy)), 0, inputHm1)
            const texel = std.textureLoad(layout.$.input, d.vec2u(d.u32(sx), d.u32(sy)), 0)
            std.textureStore(layout.$.output, d.vec2u(cx, cy), texel)
        } else {
            const gain = p.highlightGain
            const threshold = p.highlightThreshold
            const fringe = p.chromaticFringe
            const rotC = p.rotCos
            const rotS = p.rotSin
            // Optical vignetting (cat-eye): a second unit circle, shifted toward the frame edge by
            // `catEye × distance from centre`, clips the aperture into a lens shape that grows
            // toward the corners. At catEye 0 the shift is zero and every tap stays inside it.
            const aspect = p.inputWidth / p.inputHeight
            const vu = ((d.f32(cx) + 0.5) / computeWidth - 0.5) * aspect
            const vv = (d.f32(cy) + 0.5) / computeHeight - 0.5
            const vLen = std.sqrt(vu * vu + vv * vv)
            const vMax = std.sqrt(0.25 * aspect * aspect + 0.25)
            const shift = p.catEye * (vLen / vMax) * BOKEH_CATEYE_SHIFT / std.max(vLen, 0.0001)
            const barrelShift = d.vec2f(vu * shift, vv * shift)
            let accum = d.vec3f(0, 0, 0)
            let alphaAccum = d.f32(0)
            let wSum = d.f32(0)
            for (let i = 0; i < TAPS; i++) {
                const tap = layout.$.taps[i]
                const ox = tap.x * rotC - tap.y * rotS
                const oy = tap.x * rotS + tap.y * rotC
                const off = d.vec2f(ox * radius, oy * radius)

                const sx = std.clamp(d.i32(std.round(inputCx + off.x)), 0, inputWm1)
                const sy = std.clamp(d.i32(std.round(inputCy + off.y)), 0, inputHm1)
                const base = std.textureLoad(layout.$.input, d.vec2u(d.u32(sx), d.u32(sy)), 0)

                let colR = base.x
                let colB = base.z
                if (fringe > 0.001) {
                    const offR = off.mul(1.0 + fringe * 0.5)
                    const rx = std.clamp(d.i32(std.round(inputCx + offR.x)), 0, inputWm1)
                    const ry = std.clamp(d.i32(std.round(inputCy + offR.y)), 0, inputHm1)
                    colR = std.textureLoad(layout.$.input, d.vec2u(d.u32(rx), d.u32(ry)), 0).x
                    const offB = off.mul(1.0 - fringe * 0.5)
                    const bx = std.clamp(d.i32(std.round(inputCx + offB.x)), 0, inputWm1)
                    const by = std.clamp(d.i32(std.round(inputCy + offB.y)), 0, inputHm1)
                    colB = std.textureLoad(layout.$.input, d.vec2u(d.u32(bx), d.u32(by)), 0).z
                }
                const col = d.vec3f(colR, base.y, colB)

                const barrel = 1.0 - std.smoothstep(1.02, 1.12, std.length(d.vec2f(ox, oy).add(barrelShift)))
                const w = bokehHighlightWeight(base, threshold, gain, tap.z) * barrel
                accum = accum.add(col.mul(w))
                alphaAccum = alphaAccum + base.w * w
                wSum = wSum + w
            }
            const invW = 1.0 / std.max(wSum, 0.0001)
            std.textureStore(layout.$.output, d.vec2u(cx, cy), d.vec4f(accum.mul(invW), alphaAccum * invW))
        }
    }).$name('bokehGatherVariable')

    return {layout, kernel, Params, TapArray}
}


/** Storage format of {@link buildBoxPrefilterGraph}'s output (storage-writable, filterable, HDR-safe). */
export const PREFILTER_FORMAT = 'rgba16float' as const

/**
 * GPU-free construction of a BOX PREFILTER graph: a texture (the child RTT), box-filtered down to a
 * gather's compute resolution before the gather reads it. BokehBlur and the compute-backed motion
 * blurs run one ahead of their gathers.
 *
 * A gather scatters or streaks its taps over tens of pixels, so reading them from the
 * canvas-resolution child touches a texture several times larger than the output, with poor
 * locality: that cache traffic, not the arithmetic, is what the gather costs. Reading a copy at
 * the gather's own resolution keeps every tap inside a small, cache-friendly texture, and the box
 * filter means each tap stands for the pixels it covers instead of point-sampling one of them.
 * Four bilinear reads on a ±¼-texel grid average a 2×2 block of compute texels' worth of the
 * child (~4×4 canvas pixels at a 4K canvas, ~2×2 at 1080p). Writes rgba16float (premultiplied in,
 * premultiplied out; HDR-safe).
 */
export function buildBoxPrefilterGraph(computeWidth: number, computeHeight: number) {
    const layout = tgpu.bindGroupLayout({
        input: {texture: d.texture2d(d.f32)},
        samp: {sampler: 'filtering'},
        output: {storageTexture: d.textureStorage2d(PREFILTER_FORMAT, 'write-only')},
    })
    // Fold-time constants: one compute texel, and the ±¼-texel offsets of the four reads, in uv.
    const INV_W = 1 / computeWidth
    const INV_H = 1 / computeHeight
    const QUARTER_U = 0.25 / computeWidth
    const QUARTER_V = 0.25 / computeHeight

    const kernel = tgpu.fn([d.u32, d.u32])((cx, cy) => {
        'use gpu'
        const u = (d.f32(cx) + 0.5) * INV_W
        const v = (d.f32(cy) + 0.5) * INV_H
        const a = std.textureSampleLevel(layout.$.input, layout.$.samp, d.vec2f(u - QUARTER_U, v - QUARTER_V), d.f32(0))
        const b = std.textureSampleLevel(layout.$.input, layout.$.samp, d.vec2f(u + QUARTER_U, v - QUARTER_V), d.f32(0))
        const c = std.textureSampleLevel(layout.$.input, layout.$.samp, d.vec2f(u - QUARTER_U, v + QUARTER_V), d.f32(0))
        const e = std.textureSampleLevel(layout.$.input, layout.$.samp, d.vec2f(u + QUARTER_U, v + QUARTER_V), d.f32(0))
        std.textureStore(layout.$.output, d.vec2u(cx, cy), a.add(b).add(c).add(e).mul(0.25))
    }).$name('boxPrefilter')

    return {layout, kernel}
}


/** BokehBlur's prefilter: the shared box prefilter. */
export const buildBokehPrefilterGraph = buildBoxPrefilterGraph
