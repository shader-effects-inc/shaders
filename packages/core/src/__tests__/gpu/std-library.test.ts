import {describe, expect, it} from 'vitest'
import tgpu from 'typegpu'
import {fragmentOnlyBuiltin, isWgslLibFn, libClosure, libSource, linkLibFns, type WgslLibFn} from '@coreroot/std/wgslLibrary'
import {parseWgslDecls} from '@coreroot/std/wgslSource'
import * as library from '@coreroot/std/library/index'

const all: WgslLibFn[] = Object.values(library).filter(isWgslLibFn)

describe('wgsl library: every public function', () => {
    it('exports each function under its own name, once', () => {
        expect(all.length).toBeGreaterThanOrEqual(75)
        for (const [key, fn] of Object.entries(library)) expect(isWgslLibFn(fn) && fn.name).toBe(key)
        expect(new Set(all.map((f) => f.name)).size).toBe(all.length)
    })

    it('documents each function', () => {
        for (const fn of all) {
            expect(fn.signature.startsWith(`${fn.name}(`), fn.name).toBe(true)
            expect(fn.doc.length, fn.name).toBeGreaterThan(20)
            expect(fn.family, fn.name).toMatch(/^[a-z]+$/)
        }
    })

    it.each(all.map((fn) => [fn.name, fn] as const))('%s links and resolves', (name, fn) => {
        const externals = linkLibFns([fn])
        for (const s of fn.structs) expect(externals[s], `${name} exposes struct ${s}`).toBeDefined()
        const wgsl = tgpu.resolve([externals[name] as never], {names: 'strict'})
        expect(wgsl).toMatch(new RegExp(`fn ${name}\\s*\\(`))
        for (const dep of fn.deps) expect(wgsl).toMatch(new RegExp(`fn ${dep.name}\\s*\\(`))
    })

    it('pastes as one module without duplicate declarations (compute modules)', () => {
        const computeSafe = all.filter((fn) => libClosure([fn]).every((unit) => !fragmentOnlyBuiltin(unit)))
        expect(computeSafe.length).toBeGreaterThan(50)
        const decls = parseWgslDecls(libSource(computeSafe))
        const names = [...decls.fns.map((f) => f.name), ...decls.structs.map((s) => s.name), ...decls.consts.map((c) => c.name)]
        expect(new Set(names).size).toBe(names.length)
    })

    it('refuses a fragment-only function in a compute module, by name', () => {
        const fragmentOnly = all.filter((fn) => fragmentOnlyBuiltin(fn))
        expect(fragmentOnly.length).toBeGreaterThan(0)
        for (const fn of fragmentOnly) expect(() => libSource([fn]), fn.name).toThrow(new RegExp(`${fn.name} calls \\w+, which only exists in the fragment stage`))
    })
})

// ── CPU mirrors: JS ports of the same math, for the functions with checkable numbers ──────────

const f32 = (x: number) => Math.fround(x)

function floatBits(x: number): number {
    const view = new DataView(new ArrayBuffer(4))
    view.setFloat32(0, x === 0 ? 0 : x)
    return view.getUint32(0)
}

/** hash11's lowbias32 pre-mix and PCG round, in u32 arithmetic. */
function mix(v: number): number {
    let x = Math.imul((v ^ (v >>> 16)) >>> 0, 0x7feb352d) >>> 0
    x = Math.imul((x ^ (x >>> 15)) >>> 0, 0x846ca68b) >>> 0
    return (x ^ (x >>> 16)) >>> 0
}
function pcg(v: number): number {
    const state = (Math.imul(v, 747796405) + 2891336453) >>> 0
    const word = Math.imul(((state >>> (((state >>> 28) + 4) >>> 0)) ^ state) >>> 0, 277803737) >>> 0
    return ((word >>> 22) ^ word) >>> 0
}
const hash11Bits = (bits: number) => pcg(mix(bits))
const hash11 = (p: number) => (hash11Bits(floatBits(p)) >>> 8) / 16777216

describe('wgsl library: CPU mirrors', () => {
    it('hash11 is deterministic, in [0, 1), treats -0 as 0, and stays random far from the origin', () => {
        expect(hash11(3)).toBe(hash11(3))
        expect(hash11(-0)).toBe(hash11(0))
        const near = [0, 1, 2, 3, 4, 5, 6, 7].map(hash11)
        const far = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => hash11(1e6 + i))
        for (const v of [...near, ...far]) {
            expect(v).toBeGreaterThanOrEqual(0)
            expect(v).toBeLessThan(1)
        }
        expect(new Set(far).size).toBe(far.length) // adjacent cells far out still differ
        const mean = Array.from({length: 4096}, (_, i) => hash11(i)).reduce((a, b) => a + b, 0) / 4096
        expect(mean).toBeGreaterThan(0.47)
        expect(mean).toBeLessThan(0.53)
    })

    it('hash11 mirror matches the WGSL constants', () => {
        for (const k of ['0x7feb352du', '0x846ca68bu', '747796405u', '2891336453u', '277803737u']) {
            expect(library.hash11.code).toContain(k)
        }
    })

    it('hash11: every input bit reaches every output bit (whole numbers differ only in high bits)', () => {
        // Flip one input bit; each of the 24 output bits should flip about half the time. A single
        // PCG round on the raw float bits missed this by 0.07 at bit 21.
        let seed = 12345
        const next = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0)
        const N = 4000
        for (let bit = 0; bit < 32; bit++) {
            const flips = new Array<number>(32).fill(0)
            for (let i = 0; i < N; i++) {
                const x = next()
                const diff = (hash11Bits(x) ^ hash11Bits((x ^ (1 << bit)) >>> 0)) >>> 0
                for (let o = 8; o < 32; o++) if (diff & (1 << o)) flips[o]++
            }
            for (let o = 8; o < 32; o++) expect(Math.abs(flips[o] / N - 0.5), `in ${bit} -> out ${o}`).toBeLessThan(0.04)
        }
    })

    it('easeInOut hits its endpoints and midpoint, and is continuous at 0.5', () => {
        const easeInOut = (t: number) => {
            const x = Math.min(Math.max(t, 0), 1)
            const y = 2 - 2 * x
            return x < 0.5 ? 4 * x * x * x : 1 - y * y * y * 0.5
        }
        expect(easeInOut(0)).toBe(0)
        expect(easeInOut(1)).toBe(1)
        expect(easeInOut(0.5)).toBeCloseTo(0.5, 6)
        expect(easeInOut(0.4999999)).toBeCloseTo(easeInOut(0.5), 5)
        expect(easeInOut(-1)).toBe(0)
        expect(easeInOut(0.25) + easeInOut(0.75)).toBeCloseTo(1, 6)
    })

    it('toOklab / fromOklab round-trip P3-linear colours, and white is L = 1', () => {
        type V3 = [number, number, number]
        const p3ToSrgb = ([r, g, b]: V3): V3 => [
            r * 1.2249401 - g * 0.2249404,
            r * -0.0420569 + g * 1.0420571,
            r * -0.0196376 - g * 0.0786361 + b * 1.0982735,
        ]
        const srgbToP3 = ([r, g, b]: V3): V3 => [
            r * 0.8224621 + g * 0.177538,
            r * 0.0331941 + g * 0.9668058,
            r * 0.0170826 + g * 0.0723974 + b * 0.9105199,
        ]
        const cbrt = (x: number) => Math.sign(x) * Math.pow(Math.max(Math.abs(x), 1e-12), 1 / 3)
        const toOklab = (rgb: V3): V3 => {
            const [r, g, b] = p3ToSrgb(rgb)
            const l = cbrt(r * 0.4122214708 + g * 0.5363325363 + b * 0.0514459929)
            const m = cbrt(r * 0.2119034982 + g * 0.6806995451 + b * 0.1073969566)
            const s = cbrt(r * 0.0883024619 + g * 0.2817188376 + b * 0.6299787005)
            return [
                l * 0.2104542553 + m * 0.793617785 - s * 0.0040720468,
                l * 1.9779984951 - m * 2.428592205 + s * 0.4505937099,
                l * 0.0259040371 + m * 0.7827717662 - s * 0.808675766,
            ]
        }
        const fromOklab = ([L, a, b]: V3): V3 => {
            const l = (L + a * 0.3963377774 + b * 0.2158037573) ** 3
            const m = (L - a * 0.1055613458 - b * 0.0638541728) ** 3
            const s = (L - a * 0.0894841775 - b * 1.291485548) ** 3
            return srgbToP3([
                l * 4.0767416621 - m * 3.3077115913 + s * 0.2309699292,
                l * -1.2684380046 + m * 2.6097574011 - s * 0.3413193965,
                l * -0.0041960863 - m * 0.7034186147 + s * 1.707614701,
            ])
        }
        const white = toOklab([1, 1, 1])
        expect(white[0]).toBeCloseTo(1, 3)
        expect(Math.hypot(white[1], white[2])).toBeLessThan(1e-3)
        for (const c of [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.2, 0.5, 0.8], [0.01, 0.02, 0.03], [1.5, 0.2, 0]] as V3[]) {
            const back = fromOklab(toOklab(c))
            for (let i = 0; i < 3; i++) expect(back[i]).toBeCloseTo(c[i], 4)
        }
    })

    it('luminance weights are P3 Y and sum to 1', () => {
        expect(f32(0.2289746 + 0.6917385 + 0.0792869)).toBeCloseTo(1, 6)
        expect(library.luminance.code).toContain('0.2289746, 0.6917385, 0.0792869')
    })
})

describe('wgsl library: 2D and 3D hashes pre-mix every component', () => {
    // hash21 / hash22 mirrors: lowbias32 on each component (y with its own seed), then PCG.
    const hash21 = (x: number, y: number) => {
        const mx = mix(floatBits(x))
        const my = mix((floatBits(y) ^ 0x9e3779b9) >>> 0)
        return (pcg((mx + pcg(my)) >>> 0) >>> 8) / 16777216
    }
    const pcg2d = (ux: number, uy: number): [number, number] => {
        let x = (Math.imul(ux, 1664525) + 1013904223) >>> 0
        let y = (Math.imul(uy, 1664525) + 1013904223) >>> 0
        x = (x + Math.imul(y, 1664525)) >>> 0
        y = (y + Math.imul(x, 1664525)) >>> 0
        x = (x ^ (x >>> 16)) >>> 0
        y = (y ^ (y >>> 16)) >>> 0
        x = (x + Math.imul(y, 1664525)) >>> 0
        y = (y + Math.imul(x, 1664525)) >>> 0
        return [(x ^ (x >>> 16)) >>> 0, (y ^ (y >>> 16)) >>> 0]
    }
    const hash22 = (x: number, y: number) => pcg2d(mix(floatBits(x)), mix((floatBits(y) ^ 0x9e3779b9) >>> 0)).map((v) => (v >>> 8) / 16777216)

    /** Pearson correlation of a value with its right and lower neighbour over whole-number cells, negatives included. */
    function neighbourCorrelation(h: (x: number, y: number) => number): number {
        const xs: number[] = []
        const right: number[] = []
        const down: number[] = []
        for (let y = -48; y < 48; y++) for (let x = -48; x < 48; x++) {
            xs.push(h(x, y))
            right.push(h(x + 1, y))
            down.push(h(x, y + 1))
        }
        const corr = (a: number[], b: number[]) => {
            const ma = a.reduce((s, v) => s + v, 0) / a.length
            const mb = b.reduce((s, v) => s + v, 0) / b.length
            let ab = 0, aa = 0, bb = 0
            for (let i = 0; i < a.length; i++) {
                ab += (a[i] - ma) * (b[i] - mb)
                aa += (a[i] - ma) ** 2
                bb += (b[i] - mb) ** 2
            }
            return ab / Math.sqrt(aa * bb)
        }
        return Math.max(Math.abs(corr(xs, right)), Math.abs(corr(xs, down)))
    }

    it('the mirrors match the WGSL constants', () => {
        for (const fn of [library.hash21, library.hash22, library.hash33]) {
            for (const k of ['0x7feb352du', '0x846ca68bu', '0x9e3779b9u']) expect(fn.code, fn.name).toContain(k)
        }
    })

    it('hash21 and hash22 give uncorrelated values for neighbouring whole-number cells, and (a, b) differs from (b, a)', () => {
        expect(neighbourCorrelation(hash21)).toBeLessThan(0.03)
        expect(neighbourCorrelation((x, y) => hash22(x, y)[0])).toBeLessThan(0.03)
        expect(neighbourCorrelation((x, y) => hash22(x, y)[1])).toBeLessThan(0.03)
        for (const [a, b] of [[1, 2], [-3, 7], [0, 5]]) {
            expect(hash21(a, b)).not.toBe(hash21(b, a))
            expect(hash22(a, b)).not.toEqual(hash22(b, a))
        }
        let mean = 0
        for (let i = 0; i < 4096; i++) mean += hash21(i % 64 - 32, Math.floor(i / 64) - 32)
        expect(mean / 4096).toBeGreaterThan(0.47)
        expect(mean / 4096).toBeLessThan(0.53)
    })
})

describe('wgsl library: erf, gaussianSlab and the 3D distances', () => {
    // Mirrors of the WGSL formulas.
    const erf = (x: number) => {
        const ax = Math.abs(x)
        const t = 1 / (1 + 0.3275911 * ax)
        const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
        const y = 1 - poly * Math.exp(-ax * ax)
        return x < 0 ? -y : y
    }
    const gaussianSlab = (f0: number, f1: number, width: number, ds: number) => {
        const w = Math.max(width, 1e-6)
        const df = f1 - f0
        if (Math.abs(df) < 0.01 * w) {
            const fm = (0.5 * (f0 + f1)) / w
            return ds * Math.exp(-fm * fm)
        }
        return Math.max((ds * w * 0.886226925 * (erf(f1 / w) - erf(f0 / w))) / df, 0)
    }
    /** erf by its Taylor series (exact to double precision for |x| < 3). */
    const erfSeries = (x: number) => {
        let sum = 0
        let term = x
        for (let n = 0; n < 80; n++) {
            sum += term / (2 * n + 1)
            term *= (-x * x) / (n + 1)
        }
        return (2 / Math.sqrt(Math.PI)) * sum
    }

    it('the mirrors match the WGSL constants', () => {
        for (const k of ['0.3275911', '0.254829592', '-0.284496736', '1.421413741', '-1.453152027', '1.061405429']) expect(library.erf.code).toContain(k)
        expect(library.gaussianSlab.code).toContain('0.886226925')
        expect(library.gaussianSlab.code).toContain('0.01 * w')
    })

    it('erf is odd and within 2e-7 of the true value', () => {
        for (let x = -3; x <= 3; x += 0.125) {
            expect(Math.abs(erf(x) - erfSeries(x)), `erf(${x})`).toBeLessThan(2e-7)
            if (x !== 0) expect(erf(-x)).toBe(-erf(x))
        }
    })

    it('gaussianSlab is the integral of exp(-(f / w)^2) along the step, through the flat limit', () => {
        const numeric = (f0: number, f1: number, w: number, ds: number) => {
            const n = 2000
            let s = 0
            for (let i = 0; i < n; i++) {
                const f = f0 + (f1 - f0) * ((i + 0.5) / n)
                s += Math.exp(-((f / w) ** 2))
            }
            return (s * ds) / n
        }
        for (const [f0, f1, w, ds] of [[-0.3, 0.4, 0.1, 0.05], [0.2, -0.1, 0.25, 0.02], [0.05, 0.0504, 0.1, 0.01], [0.3, 0.3, 0.1, 0.1], [-2, 2, 0.5, 1]]) {
            const exact = numeric(f0, f1, w, ds)
            expect(Math.abs(gaussianSlab(f0, f1, w, ds) - exact), `${f0}→${f1}`).toBeLessThan(Math.max(1e-6, exact * 1e-4))
        }
    })

    type V3 = [number, number, number]
    const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    const len = (a: V3) => Math.sqrt(dot(a, a))
    const sdCapsule3 = (p: V3, a: V3, b: V3, r: number) => {
        const pa = sub(p, a)
        const ba = sub(b, a)
        const h = Math.min(Math.max(dot(pa, ba) / Math.max(dot(ba, ba), 1e-12), 0), 1)
        return len(sub(pa, [ba[0] * h, ba[1] * h, ba[2] * h])) - r
    }
    const sdRoundCone = (p: V3, a: V3, b: V3, ra: number, rb: number) => {
        const ba = sub(b, a)
        const l2 = Math.max(dot(ba, ba), 1e-12)
        const rr = ra - rb
        const a2 = Math.max(l2 - rr * rr, 0)
        const il2 = 1 / l2
        const pa = sub(p, a)
        const y = dot(pa, ba)
        const z = y - l2
        const xv: V3 = [pa[0] * l2 - ba[0] * y, pa[1] * l2 - ba[1] * y, pa[2] * l2 - ba[2] * y]
        const x2 = dot(xv, xv)
        const y2 = y * y * l2
        const z2 = z * z * l2
        const k = Math.sign(rr) * rr * rr * x2
        if (Math.sign(z) * a2 * z2 > k) return Math.sqrt(x2 + z2) * il2 - rb
        if (Math.sign(y) * a2 * y2 < k) return Math.sqrt(x2 + y2) * il2 - ra
        return (Math.sqrt(x2 * a2 * il2) + y * rr) * il2 - ra
    }

    it('sdRoundCone: equal radii is the capsule; each end cap sits on its sphere', () => {
        expect(library.sdRoundCone.code).toContain('if (sign(z) * a2 * z2 > k)')
        const a: V3 = [0.1, -0.2, 0.3]
        const b: V3 = [-0.4, 0.5, 0.0]
        let seed = 7
        const rnd = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296) * 2 - 1
        for (let i = 0; i < 200; i++) {
            const p: V3 = [rnd(), rnd(), rnd()]
            expect(sdRoundCone(p, a, b, 0.15, 0.15)).toBeCloseTo(sdCapsule3(p, a, b, 0.15), 6)
        }
        const axis = sub(b, a).map((v) => v / len(sub(b, a))) as V3
        expect(sdRoundCone([a[0] - axis[0] * 0.3, a[1] - axis[1] * 0.3, a[2] - axis[2] * 0.3], a, b, 0.3, 0.1)).toBeCloseTo(0, 6)
        expect(sdRoundCone([b[0] + axis[0] * 0.1, b[1] + axis[1] * 0.1, b[2] + axis[2] * 0.1], a, b, 0.3, 0.1)).toBeCloseTo(0, 6)
        expect(sdRoundCone(a, a, b, 0.3, 0.1)).toBeCloseTo(-0.3, 6)
    })

    it('smin is the plain min at k = 0 and never above it', () => {
        const smin = (a: number, b: number, k: number) => {
            const kk = Math.max(k, 1e-6)
            const h = Math.max(kk - Math.abs(a - b), 0) / kk
            return Math.min(a, b) - h * h * h * kk * (1 / 6)
        }
        expect(library.smin.code).toContain('h * h * h * kk * (1.0 / 6.0)')
        expect(smin(0.3, -0.2, 0)).toBeCloseTo(-0.2, 6)
        for (const [a, b] of [[0.1, 0.12], [-0.3, 0.4], [0.5, 0.5]]) {
            expect(smin(a, b, 0.2)).toBeLessThanOrEqual(Math.min(a, b))
            expect(smin(a, b, 0.2)).toBeCloseTo(smin(b, a, 0.2), 12)
        }
    })
})

describe('sphereVoronoi', () => {
    /** The WGSL's own maths, line for line, with any two random numbers per cell. */
    const fract = (x: number) => x - Math.floor(x)
    const rand = (a: number, b: number, c: number) => [fract(Math.sin(a * 127.1 + b * 311.7 + c * 74.7) * 43758.5453), fract(Math.sin(a * 269.5 + b * 183.3 + c * 246.1) * 43758.5453)] as const
    const TAU = Math.PI * 2
    const layout = (around: number, jitter: number) => {
        const rings = Math.max(Math.floor(around * 0.5 + 0.5), 2)
        const cellsIn = (r: number) => Math.max(Math.floor(around * Math.sin((r + 0.5) / rings * Math.PI) + 0.5), 1)
        const twist = (r: number) => rand(r, cellsIn(r), 17)[0]
        const site = (r: number, k: number) => {
            const rnd = rand(k, r, 3).map((v) => (v - 0.5) * jitter * 0.8)
            const lat = (r + 0.5 + rnd[1]!) / rings * Math.PI
            const lon = ((k + 0.5 + rnd[0]! + twist(r)) / cellsIn(r) - 0.5) * TAU
            return [Math.sin(lat) * Math.cos(lon), Math.cos(lat), Math.sin(lat) * Math.sin(lon)]
        }
        return {rings, cellsIn, twist, site}
    }
    const dist = (a: readonly number[], b: readonly number[]) => Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!)

    it.each([[4, 1], [5, 0], [9, 1], [24, 0.5]])('%i cells, jitter %f: finds the two nearest centres everywhere, poles included', (around, jitter) => {
        const {rings, cellsIn, twist, site} = layout(around, jitter)
        const every: number[][] = []
        for (let r = 0; r < rings; r++) for (let k = 0; k < cellsIn(r); k++) every.push(site(r, k))
        for (let i = 0; i < 600; i++) {
            const y = 1 - 2 * (i + 0.5) / 600
            const a = i * 2.399963
            const q = [Math.sqrt(1 - y * y) * Math.cos(a), y, Math.sqrt(1 - y * y) * Math.sin(a)]
            const found: number[] = []
            const ring = Math.floor(Math.acos(y) / Math.PI * rings)
            for (let r = Math.max(0, ring - 2); r <= Math.min(rings - 1, ring + 2); r++) {
                const n = cellsIn(r)
                const at = Math.floor((Math.atan2(q[2]!, q[0]!) / TAU + 0.5) * n - twist(r))
                const span = Math.min(n, 5)
                for (let b = 0; b < span; b++) {
                    const c = at + b - (span >> 1)
                    found.push(dist(q, site(r, c - n * Math.floor(c / n))))
                }
            }
            const near = found.sort((x, z) => x - z)
            const truth = every.map((s) => dist(q, s)).sort((x, z) => x - z)
            expect(near[0]).toBeCloseTo(truth[0]!, 9)
            expect(near[1]).toBeCloseTo(truth[1]!, 9)
        }
    })

    it('walks a ring only as far as it has distinct cells', () => {
        expect(library.sphereVoronoi.code).toMatch(/let span = min\(i32\(n\), 5\)/)
    })
})
