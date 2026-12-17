import {afterEach, describe, expect, it, vi} from 'vitest'
import {child, downsample} from '@coreroot/std/inputs'
import {BUILD_INPUT, type InputBuildContext, type InputTexture} from '@coreroot/std/inputs/types'

/**
 * `downsample` is a box filter: each output texel is the average of the source patch it covers,
 * every source texel weighed by its overlap. The WGSL can't run without a GPU, so its `_boxPair`
 * helper is taken from the module the input builds and evaluated here over one row (the filter is
 * separable: a 2D tap's weight is the product of its two axes), with a bilinear read like the
 * sampler's and the entry's loop over pairs.
 */

function downsampleModule(scale: number): string {
    vi.stubGlobal('GPUShaderStage', {COMPUTE: 4, VERTEX: 1})
    vi.stubGlobal('GPUBufferUsage', {UNIFORM: 64, COPY_DST: 8})
    const codes: string[] = []
    const device = {
        pushErrorScope() {}, popErrorScope: async () => null,
        createShaderModule: ({code}: {code: string}) => {
            codes.push(code)
            return {}
        },
        createBindGroupLayout: () => ({}), createBindGroup: () => ({}), createPipelineLayout: () => ({}),
        createBuffer: () => ({destroy() {}}), createSampler: () => ({}), limits: {},
        createComputePipelineAsync: () => new Promise(() => {}),
    }
    const root = {createTexture: () => ({$usage: () => ({})})}
    const src: InputTexture = {current: () => ({}), premultiplied: false, format: 'rgba16float', size: () => ({width: 1000, height: 1000})}
    const ctx = {
        name: 'small', componentName: 'Test', device, root, params: {gpu: {root}, getCpuValue: () => 0}, props: {}, frame: {values: {}},
        lib: [], helpers: null, siblings: () => new Map(), source: () => src, canvas: () => ({width: 1000, height: 1000}),
        onCleanup() {}, onResize() {}, report() {},
    } as unknown as InputBuildContext
    downsample(child, {scale})[BUILD_INPUT](ctx)
    return codes[0]
}

/** `_boxPair` from the generated WGSL, as a JS function (scalar maths only). */
function boxPairFrom(code: string): (i: number, a: number, b: number) => [number, number] {
    const fn = code.match(/fn _boxPair\(i: f32, a: f32, b: f32\) -> vec2f \{([\s\S]*?)\n\}/)
    if (!fn) throw new Error('no _boxPair in the downsample module')
    const body = fn[1].replace(/\blet\b/g, 'const')
    const clamp = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi)
    const vec2f = (x: number, y: number) => [x, y]
    return new Function('clamp', 'min', 'max', 'vec2f', `return (i, a, b) => {${body}\n}`)(clamp, Math.min, Math.max, vec2f)
}

/** One output texel over a row: the entry's loop over pairs, each read bilinearly at its position. */
function filterRow(row: number[], ratio: number, k: number, boxPair: (i: number, a: number, b: number) => [number, number]): number {
    const at = (i: number) => row[Math.min(Math.max(i, 0), row.length - 1)]
    const bilinear = (p: number) => {
        const q = p - 0.5
        const i = Math.floor(q)
        const f = q - i
        return at(i) * (1 - f) + at(i + 1) * f
    }
    const a = k * ratio
    const b = a + ratio
    const first = Math.floor(a)
    const n = Math.ceil((Math.ceil(b) - first) * 0.5)
    // As the entry: past 64 pairs, every `stride`-th pair
    const stride = Math.max(1, Math.floor((n + 63) / 64))
    let c = 0
    let wsum = 0
    for (let i = 0; i < n; i += stride) {
        const [w, p] = boxPair(first + 2 * i, a, b)
        c += bilinear(p) * w
        wsum += w
    }
    // As the entry: only a zero weight is guarded (a floor would dim tiny 2D weights)
    return c / (wsum > 0 ? wsum : 1)
}

afterEach(() => {
    vi.unstubAllGlobals()
})

describe('downsample is a box average at any scale', () => {
    const boxPair = boxPairFrom(downsampleModule(0.2))

    it('an odd ratio (scale 0.2: five texels per texel) weighs each texel 1/5', () => {
        const row = Array.from({length: 20}, (_, i) => (i % 5 === 2 ? 1 : 0))
        for (let k = 0; k < 4; k++) expect(filterRow(row, 5, k, boxPair)).toBeCloseTo(0.2, 6)
    })

    it('an aligned even ratio averages its texels exactly', () => {
        const row = [1, 3, 5, 7, 2, 4, 6, 8]
        expect(filterRow(row, 2, 0, boxPair)).toBeCloseTo(2, 6)
        expect(filterRow(row, 4, 0, boxPair)).toBeCloseTo(4, 6)
        expect(filterRow(row, 4, 1, boxPair)).toBeCloseTo(5, 6)
    })

    it('a fractional ratio counts the texels it covers in part by how much', () => {
        // The lit texel spans [2, 3]; each output texel (2.5 wide) covers half of it
        const row = [0, 0, 1, 0, 0, 0]
        expect(filterRow(row, 2.5, 1, boxPair)).toBeCloseTo(0.5 / 2.5, 6)
        expect(filterRow(row, 2.5, 0, boxPair)).toBeCloseTo(0.5 / 2.5, 6)
    })

    it('a source smaller than the output stays at full brightness', () => {
        // One white texel drawn to 1024 output texels: each footprint weighs 1/1024 per axis
        // (about 1e-6 in 2D, where an epsilon floor on the sum dimmed the whole output)
        const row = [1]
        for (const k of [0, 511, 1023]) expect(filterRow(row, 1 / 1024, k, boxPair)).toBeCloseTo(1, 6)
        const [w] = boxPair(0, 0, 1 / 1024)
        expect(w * w).toBeLessThan(1e-6)
    })

    it('past 64 pairs (ratio over 128) the taps spread out and stay normalised', () => {
        // 130 just past the cap; 512 (stride 4) also catches a loop cut off at 64 iterations, which
        // would cover only the first quarter of the footprint
        for (const ratio of [130, 512]) {
            const flat = Array.from({length: ratio * 2}, () => 0.7)
            const ramp = Array.from({length: ratio * 2}, (_, i) => i / (ratio * 2 - 1))
            for (const k of [0, 1]) {
                expect(filterRow(flat, ratio, k, boxPair)).toBeCloseTo(0.7, 6)
                const exact = ramp.slice(k * ratio, (k + 1) * ratio).reduce((a, v) => a + v, 0) / ratio
                expect(Math.abs(filterRow(ramp, ratio, k, boxPair) - exact)).toBeLessThan(0.01)
            }
        }
        // The entry strides the same way, and its loops run the whole footprint on both axes
        const code = downsampleModule(0.2)
        expect(code).toContain('let stride = max(vec2i(1), (n + vec2i(63)) / vec2i(64));')
        expect(code).toContain('for (var j = 0; j < n.y; j += stride.y) {')
        expect(code).toContain('for (var i = 0; i < n.x; i += stride.x) {')
    })

    it('the module normalises by the weight it read, guarding only zero', () => {
        const code = downsampleModule(0.2)
        expect(code).toContain('c / select(1.0, wsum, wsum > 0.0)')
        expect(code).not.toContain('max(wsum')
    })
})
