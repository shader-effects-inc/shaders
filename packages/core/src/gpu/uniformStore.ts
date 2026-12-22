/**
 * Packed-uniform system.
 *
 * A composition builds ONE uniform buffer whose schema is a struct of nested per-node
 * structs plus a `_sys` system struct:
 *
 *   d.struct({ n_<sanitizedId>: <PerNodeStruct>, ..., _sys: SystemUniforms })
 *
 * Every GPU-relevant prop becomes a `FieldHandle` (scalar/vector) or `ArrayFieldHandle`
 * (fixed-size arrays, e.g. colorStops). A FieldHandle is the load-bearing abstraction over one
 * field in the packed struct:
 *
 *   - `.value` (get/set) — CPU mirror. Reads return the last-set value; writes convert via
 *     the prop transform (when the raw path is used) and route into a coalesced patch. This
 *     gives driver code, `updateUniformValue`, dimensional re-resolution, and
 *     `getLiveScalarValue` a single write path.
 *   - `.gpuPath` / `.accessorPath` — how the composer references the field on GPU when it
 *     emits glue WGSL (see the "GPU reference contract" note below).
 *
 * Patches accumulate across a frame and flush once (`flush()`). On a real device the store keeps
 * its own byte mirror of the buffer, laid out by the WGSL rules, and a flush is one ranged
 * `queue.writeBuffer` from it (see "Direct writes" below); elsewhere (the GPU-free tests, a field
 * type the mirror doesn't lay out) it is one `buffer.patch(...)` with a merged nested-partial
 * object. `writeAll()` is the whole-buffer write.
 *
 * NOTE (transforms): the setter accepts every value shape a prop transform can produce — a
 * `{ node, data }` pair, a `Vector4`/`Vector2`-like `{ x, y, z, w }`, a `d.vec2f`/`d.vec4f`
 * instance, a plain array, or a number — by duck-typing, so this module never imports the
 * transform functions.
 */
import tgpu, {type TgpuRoot, type TgpuBindGroupLayout, type TgpuBindGroup} from 'typegpu'
import * as d from 'typegpu/data'
import type {AnyWgslData, WgslStruct, WgslArray} from 'typegpu/data'
import {writeBufferDirect} from './queueWrites'
import {GpuUnavailableError} from './support'

// ---------------------------------------------------------------------------------------
// GPU reference contract (consumed by the composer)
// ---------------------------------------------------------------------------------------
//
// The uniform buffer lives in bind group 0 under a SINGLE layout entry named `uniforms`
// (`tgpu.bindGroupLayout({ uniforms: { uniform: <combined struct> } })`). A field's location
// inside the combined struct is its `gpuPath` — e.g. `['n_x3', 'speed']` — and its
// `accessorPath` is the dotted form `'n_x3.speed'`.
//
// So the fully-qualified GPU accessor the composer writes into glue WGSL is
//   `<layoutVar>.$.uniforms.<accessorPath>`   e.g. `layout.$.uniforms.n_x3.speed`
// and a per-node driver-override block is
//   `var p = layout.$.uniforms.n_x3;  p.speed = remap(textureSample(...));`
//
// `store.gpuAccessor(handle, layoutVar?)` builds that string. Note the `.uniforms` segment:
// `tgpu.bindGroupLayout` always keys its entries, so the GPU accessor includes the entry key,
// whereas `buffer.patch({ n_x3: { speed } })` does NOT — the buffer's own schema IS the
// combined struct.

/** The bind-group-layout entry key the combined uniform struct is bound under. */
export const UNIFORM_ENTRY_KEY = 'uniforms' as const

/**
 * Name sanitization — uniform names become WGSL struct member identifiers verbatim, so strip
 * anything WGSL-invalid (dots from `Math.random` ids, hyphens in user ids, …). Node keys are
 * additionally prefixed `n_` so a numeric-leading id can't produce an invalid identifier.
 */
export function sanitizeId(id: string): string {
    return id.replace(/[^a-zA-Z0-9_]/g, '_')
}

// WGSL reserved words / keywords that are INVALID as struct-member identifiers.
// A prop named `loop` (VideoTexture) — or `sampler`/`uniform`/`storage`/`type`/… — would sanitize
// to a bare reserved word and make `d.struct({loop: …})` throw. This is the exact set typegpu
// rejects (`typegpu/nameUtils` `bannedTokens`, copied here so we don't depend on an internal path).
const WGSL_RESERVED = new Set<string>([
    'alias', 'break', 'case', 'const', 'const_assert', 'continue', 'continuing', 'default',
    'diagnostic', 'discard', 'else', 'enable', 'false', 'fn', 'for', 'if', 'let', 'loop',
    'override', 'requires', 'return', 'struct', 'switch', 'true', 'var', 'while', 'NULL', 'Self',
    'abstract', 'active', 'alignas', 'alignof', 'as', 'asm', 'asm_fragment', 'async', 'attribute',
    'auto', 'await', 'become', 'cast', 'catch', 'class', 'co_await', 'co_return', 'co_yield',
    'coherent', 'column_major', 'common', 'compile', 'compile_fragment', 'concept', 'const_cast',
    'consteval', 'constexpr', 'constinit', 'crate', 'debugger', 'decltype', 'delete', 'demote',
    'demote_to_helper', 'do', 'dynamic_cast', 'enum', 'explicit', 'export', 'extends', 'extern',
    'external', 'fallthrough', 'filter', 'final', 'finally', 'friend', 'from', 'fxgroup', 'get',
    'goto', 'groupshared', 'highp', 'impl', 'implements', 'import', 'inline', 'instanceof',
    'interface', 'layout', 'lowp', 'macro', 'macro_rules', 'match', 'mediump', 'meta', 'mod',
    'module', 'move', 'mut', 'mutable', 'namespace', 'new', 'nil', 'noexcept', 'noinline',
    'nointerpolation', 'non_coherent', 'noncoherent', 'noperspective', 'null', 'nullptr', 'of',
    'operator', 'package', 'packoffset', 'partition', 'pass', 'patch', 'pixelfragment', 'precise',
    'precision', 'premerge', 'priv', 'protected', 'pub', 'public', 'readonly', 'ref', 'regardless',
    'register', 'reinterpret_cast', 'require', 'resource', 'restrict', 'self', 'set', 'shared',
    'sizeof', 'smooth', 'snorm', 'static', 'static_assert', 'static_cast', 'std', 'subroutine',
    'super', 'target', 'template', 'this', 'thread_local', 'throw', 'trait', 'try', 'type',
    'typedef', 'typeid', 'typename', 'typeof', 'union', 'unless', 'unorm', 'unsafe', 'unsized',
    'use', 'using', 'varying', 'virtual', 'volatile', 'wgsl', 'where', 'with', 'writeonly', 'yield',
    'sampler', 'uniform', 'storage',
])

/**
 * Sanitize a STRUCT-MEMBER name: strip WGSL-invalid chars, then suffix `_` if the result is a
 * reserved word. Node keys already get an `n_` prefix (never reserved), so only per-field names
 * (props + synthetics) route through here — the accessor path derives from the same handle
 * `gpuPath`, so struct field + accessor stay consistent.
 */
export function sanitizeFieldId(id: string): string {
    const s = sanitizeId(id)
    return WGSL_RESERVED.has(s) ? `${s}_` : s
}

/**
 * A stable text form of a uniform schema: member names, types, array lengths and layout
 * decorations, plus the total size. Two stores with the same signature lay their buffers out
 * byte for byte the same, so one can bind through a layout built for the other.
 */
export function schemaSignature(schema: unknown): string {
    const sig = (t: unknown): string => {
        // TypeGPU structs are callable (a schema is also its own constructor): functions count
        if (!t || (typeof t !== 'object' && typeof t !== 'function')) return String(t)
        const s = t as {type?: string; propTypes?: Record<string, unknown>; elementType?: unknown; elementCount?: number; inner?: unknown; attribs?: unknown[]}
        if (s.type === 'struct' && s.propTypes) return `{${Object.entries(s.propTypes).map(([k, v]) => `${k}:${sig(v)}`).join(',')}}`
        if (s.type === 'array') return `array<${sig(s.elementType)},${s.elementCount}>`
        if (s.type === 'decorated') return `@${JSON.stringify(s.attribs ?? [])}${sig(s.inner)}`
        return s.type ?? '?'
    }
    let size = '?'
    try {
        size = String(d.sizeOf(schema as AnyWgslData))
    } catch {
        /* not sizeable: the member text still differs */
    }
    return `${size}:${sig(schema)}`
}

/** The runtime struct key for a node, e.g. `n_abc123`. */
export function nodeKey(rawId: string): string {
    return `n_${sanitizeId(rawId)}`
}

// ---------------------------------------------------------------------------------------
// Schema kind detection + JS-value → schema mapping
// ---------------------------------------------------------------------------------------

/** A struct's members, kept unbuilt until finalize (see nodeStructs). */
type StructProps = Record<string, AnyWgslData>

type VecKind = 'vec2' | 'vec3' | 'vec4'
type FieldKind = 'scalar' | VecKind

function componentsOf(kind: VecKind): number {
    return kind === 'vec2' ? 2 : kind === 'vec3' ? 3 : 4
}

/** Classify a WGSL data schema into the handle kind this store manages. */
function kindOfSchema(schema: AnyWgslData): FieldKind {
    const t = (schema as {type?: string}).type
    if (t === 'vec2f' || t === 'vec2i' || t === 'vec2u') return 'vec2'
    if (t === 'vec3f' || t === 'vec3i' || t === 'vec3u') return 'vec3'
    if (t === 'vec4f' || t === 'vec4i' || t === 'vec4u') return 'vec4'
    return 'scalar'
}

function isArraySchema(schema: AnyWgslData): schema is WgslArray {
    return (schema as {type?: string}).type === 'array'
}

/**
 * Infer the packed-struct field schema from a JS value (post-transform):
 *   number → f32, boolean → f32 (transforms already encode booleans as ±1),
 *   {x,y}/vec2f → vec2f, {x,y,z}/vec3f → vec3f, color/{x,y,z,w}/vec4f → vec4f,
 *   number[] → arrayOf(f32, length).
 * Strings (urls / shape JSON / origin / compile-time selects) are CPU-only — they never
 * enter the struct; callers mark those `cpu: true` and get a mirror-only FieldHandle.
 *
 * CAUTION (strict uniform layout): `arrayOf(f32, n)` has a 4-byte stride, which is invalid in
 * the uniform address space on browsers without `uniform_buffer_standard_layout` (arrays there
 * need 16-byte strides). No shader hits this inference today — array props (colorStops) pass
 * explicit vec4f/vec3f schemas, whose 16-byte strides are valid everywhere. A new plain
 * `number[]` prop must pack into vec4s (`d.arrayOf(d.vec4f, ceil(n/4))`), not rely on this.
 */
export function inferFieldSchema(value: unknown): AnyWgslData {
    if (typeof value === 'number' || typeof value === 'boolean') return d.f32
    if (value && typeof value === 'object') {
        // Check `.kind` BEFORE Array.isArray — d.vecXf instances are runtime arrays, so the
        // array branch would otherwise swallow them as arrayOf(f32, n).
        const kind = (value as {kind?: string}).kind
        if (typeof kind === 'string') {
            if (kind.startsWith('vec2')) return d.vec2f
            if (kind.startsWith('vec3')) return d.vec3f
            if (kind.startsWith('vec4')) return d.vec4f
        }
        if (Array.isArray(value)) return d.arrayOf(d.f32, value.length || 1)
        const v = value as Record<string, unknown>
        if ('w' in v) return d.vec4f
        if ('z' in v) return d.vec3f
        if ('x' in v && 'y' in v) return d.vec2f
    }
    if (Array.isArray(value)) return d.arrayOf(d.f32, value.length || 1)
    // Fallback (defensive): treat as a scalar rather than crash the composition.
    return d.f32
}

/**
 * Normalize any accepted "vector-ish" input into a plain number[] of length `n`.
 * Accepts: `{ node, data }` (a transform pair — unwraps `.data`), Vector4/Vector2-like
 * `{ x, y, z, w }`, a `d.vecXf` instance, a `VectorFieldView`, a plain array / TypedArray,
 * or a scalar (broadcast to all components, matching `d.vecXf(scalar)`).
 */
function toComponents(input: unknown, n: number): number[] {
    let v: unknown = input
    // transform pair { node, data } → the CPU data half.
    if (v && typeof v === 'object' && 'data' in (v as object) && !('x' in (v as object))) {
        v = (v as {data: unknown}).data
    }
    if (typeof v === 'number') {
        return new Array(n).fill(v)
    }
    if (v instanceof VectorFieldView) {
        return v.toArray().slice(0, n)
    }
    if (Array.isArray(v)) {
        return padTo(v as number[], n)
    }
    if (v && typeof v === 'object') {
        const o = v as Record<string, number> & {length?: number}
        if ('x' in o) {
            const out = [o.x, o.y ?? 0]
            if (n >= 3) out.push(o.z ?? 0)
            if (n >= 4) out.push(o.w ?? 0)
            return out.slice(0, n)
        }
        if (typeof o.length === 'number') {
            // d.vecXf instances are tuple-like (indexable + length); also covers TypedArrays.
            return padTo(Array.from(o as ArrayLike<number>), n)
        }
    }
    throw new Error(`[uniformStore] cannot coerce value to a ${n}-component vector: ${String(input)}`)
}

function padTo(arr: number[], n: number): number[] {
    const out = arr.slice(0, n)
    while (out.length < n) out.push(0)
    return out
}

/** Extract the scalar of a post-transform value ({ node, data } / number / boolean-as-±1). */
function toScalar(input: unknown): number {
    let v: unknown = input
    if (v && typeof v === 'object' && 'data' in (v as object)) v = (v as {data: unknown}).data
    if (typeof v === 'number') return v
    if (typeof v === 'boolean') return v ? 1 : -1
    const n = Number(v)
    return Number.isFinite(n) ? n : 0
}

// ---------------------------------------------------------------------------------------
// Applied-transform result guard
// ---------------------------------------------------------------------------------------
//
// The prop-transform bridge (`gpuTransformFor`) APPLIES every prop transform: color/position
// swap to their GPU equivalents (d.vec*f), and every other transform — shared scalar,
// inline numeric, boolean→float, enum string→number — is called directly to produce the packed
// field value. A pure transform therefore yields a number, boolean, string (→ cpu mirror), a
// vector, or an array. If a shader writes an inline transform that returns anything else
// (a `Color`/`Vector` with no x/y, an arbitrary object), the value silently packs to NaN
// (`inferFieldSchema` falls back to f32, `toScalar` → `Number(obj)` → NaN). This guard surfaces
// that mistake at compose time with a one-time warning per offending transform.
const warnedNonPackableTransforms = new Set<unknown>()

/** True if a (post-transform) value can be packed into a uniform field or held as a cpu mirror. */
function isPackableFieldValue(value: unknown): boolean {
    if (value === null || value === undefined) return true // resolved to a default upstream
    const t = typeof value
    if (t === 'number' || t === 'boolean' || t === 'string') return true
    if (t !== 'object') return false
    if (Array.isArray(value)) return true
    const o = value as Record<string, unknown>
    if (typeof o.kind === 'string' && (o.kind as string).startsWith('vec')) return true // d.vecXf
    if ('x' in o && 'y' in o) return true // Vector-like {x, y[, z[, w]]}
    if (typeof (o as {length?: unknown}).length === 'number') return true // tuple / typed array
    if ('data' in o) return true // { node, data } transform pair (toComponents unwraps .data)
    return false
}

// ---------------------------------------------------------------------------------------
// FieldHandle — one field in the packed struct
// ---------------------------------------------------------------------------------------

/** Whether two values store the same on the GPU. An unset previous value or NaN never matches. */
type SameOnGpu = (a: number | undefined, b: number) => boolean

const sameF32: SameOnGpu = (a, b) => a !== undefined && Math.fround(a) === Math.fround(b)
const sameI32: SameOnGpu = (a, b) => a !== undefined && (a | 0) === (b | 0)
const sameU32: SameOnGpu = (a, b) => a !== undefined && a >>> 0 === b >>> 0
const sameExact: SameOnGpu = (a, b) => a !== undefined && a === b

/**
 * The equality the GPU sees for a field's scalars: f32 rounding for float fields, 32-bit
 * integer conversion for i32/u32 fields (where f32 rounding would merge distinct values above
 * 2^24), exact equality for anything else. f16 fields compare at f32, which only ever counts
 * more writes as changes.
 */
function sameOnGpuFor(schema: unknown): SameOnGpu {
    let s = schema as {type?: string; inner?: unknown; elementType?: unknown} | undefined
    while (s && (s.type === 'decorated' || s.type === 'array')) {
        s = (s.type === 'array' ? s.elementType : s.inner) as typeof s
    }
    const type = s?.type ?? ''
    if (type === 'i32' || /^vec[234]i$/.test(type)) return sameI32
    if (type === 'u32' || /^vec[234]u$/.test(type)) return sameU32
    if (type === 'f32' || type === 'f16' || /^vec[234][fh]$/.test(type) || /^mat[234]x[234]f$/.test(type)) return sameF32
    // No schema (cpu-only handles) or an unknown type: exact
    return schema ? sameExact : sameF32
}

// ---------------------------------------------------------------------------------------
// Direct writes: the store's own byte mirror of the uniform buffer
// ---------------------------------------------------------------------------------------
//
// `buffer.patch` walks the whole schema on every call (every member of every touched struct, a
// closure and a byte copy per field, one `queue.writeBuffer` per run of fields), which made the
// per-frame uniform upload the most expensive step of a simple frame. The store instead lays the
// combined struct out itself (WGSL's layout rules: a member sits at the next multiple of its
// alignment, a struct is as aligned as its widest member and its size a multiple of that, an
// array element takes its size rounded up to its alignment), writes changed fields straight
// into typed-array views at their offsets, and uploads the range that changed in one write.
//
// Only 32-bit scalar and vector fields and arrays of them are laid out (everything the engine
// declares). A schema holding anything else, or whose computed size disagrees with TypeGPU's,
// keeps the `buffer.patch` path, so a layout the mirror doesn't understand can never be written
// wrong.

/** A view over the byte mirror: which one a field writes through follows its scalar type. */
type WordView = Float32Array | Int32Array | Uint32Array

const WORD_F32 = 0
const WORD_I32 = 1
const WORD_U32 = 2

interface WordLayout {
    /** Bytes. */
    size: number
    align: number
    /** WORD_F32 / WORD_I32 / WORD_U32. */
    word: number
    /** 4-byte words between array elements (arrays only). */
    stride: number
}

const WORD_LAYOUTS: Record<string, WordLayout> = (() => {
    const out: Record<string, WordLayout> = {}
    const scalars: [string, string, number][] = [['f32', 'f', WORD_F32], ['i32', 'i', WORD_I32], ['u32', 'u', WORD_U32]]
    for (const [scalar, suffix, word] of scalars) {
        out[scalar] = {size: 4, align: 4, word, stride: 0}
        out[`vec2${suffix}`] = {size: 8, align: 8, word, stride: 0}
        out[`vec3${suffix}`] = {size: 12, align: 16, word, stride: 0}
        out[`vec4${suffix}`] = {size: 16, align: 16, word, stride: 0}
    }
    return out
})()

const roundUpTo = (value: number, multiple: number): number => Math.ceil(value / multiple) * multiple

/** How a struct member is laid out, or null when the mirror doesn't handle its type. */
function wordLayoutOf(schema: AnyWgslData): WordLayout | null {
    const s = schema as {type?: string; elementType?: {type?: string}; elementCount?: number}
    if (s.type === 'array') {
        const element = WORD_LAYOUTS[s.elementType?.type ?? '']
        const count = s.elementCount
        if (!element || typeof count !== 'number' || count <= 0) return null
        const stride = roundUpTo(element.size, element.align)
        return {size: stride * count, align: element.align, word: element.word, stride: stride / 4}
    }
    return WORD_LAYOUTS[s.type ?? ''] ?? null
}

/** The changed-member name of a field: its node's struct key, or `_sys.<field>` for a system value. */
const memberOf = (path: readonly [string, string]): string => (path[0] === '_sys' ? `_sys.${path[1]}` : path[0])

/** Minimal surface the store exposes to its handles for coalesced dirty-tracking. */

interface DirtySink {
    markScalar(handle: FieldHandle): void
    markArray(handle: ArrayFieldHandle, index: number | 'all'): void
}

/**
 * A live view over a vector field's CPU mirror, returned by `FieldHandle.value` for vector
 * fields. Its component accessors and `.copy(...)` / `.set(...)` methods route back into the
 * store's coalesced patch — supporting in-place idioms like `uniform.value.copy(data)` and
 * `smoothedUniform.value.set(x, y)`.
 */
export class VectorFieldView {
    constructor(private readonly handle: FieldHandle) {}

    private get n(): number {
        return this.handle._componentCount
    }
    private component(i: number): number {
        return this.handle._mirror[i] ?? 0
    }
    private write(i: number, value: number): void {
        if (this.handle._assign(i, value)) this.handle._enqueue()
    }

    get x(): number { return this.component(0) }
    set x(v: number) { this.write(0, v) }
    get y(): number { return this.component(1) }
    set y(v: number) { this.write(1, v) }
    get z(): number { return this.component(2) }
    set z(v: number) { this.write(2, v) }
    get w(): number { return this.component(3) }
    set w(v: number) { this.write(3, v) }
    get r(): number { return this.component(0) }
    set r(v: number) { this.write(0, v) }
    get g(): number { return this.component(1) }
    set g(v: number) { this.write(1, v) }
    get b(): number { return this.component(2) }
    set b(v: number) { this.write(2, v) }
    get a(): number { return this.component(3) }
    set a(v: number) { this.write(3, v) }

    /** `Vector.copy(src)` — copy another vector-like's components in-place. */
    copy(src: unknown): this {
        const c = toComponents(src, this.n)
        let changed = false
        for (let i = 0; i < this.n; i++) changed = this.handle._assign(i, c[i]) || changed
        if (changed) this.handle._enqueue()
        return this
    }

    /** `Vector.set(x, y[, z[, w]])`. */
    set(...values: number[]): this {
        let changed = false
        for (let i = 0; i < this.n && i < values.length; i++) changed = this.handle._assign(i, values[i]) || changed
        if (changed) this.handle._enqueue()
        return this
    }

    toArray(): number[] {
        return this.handle._mirror.slice(0, this.n)
    }
}

/**
 * Backed by one field in the packed struct; keeps a CPU mirror for `.value` reads and routes
 * `.value` writes into the store's coalesced patch.
 */
export class FieldHandle {
    /** Struct-relative path, e.g. `['n_x3', 'speed']`. See the GPU reference contract. */
    readonly gpuPath: readonly [string, string]
    /** Dotted struct-relative accessor, e.g. `'n_x3.speed'`. */
    readonly accessorPath: string
    /** The prop transform (if any). */
    readonly transform?: (value: unknown) => unknown
    /** CPU-only props (strings/JSON) have no struct field — mirror-only, never patched. */
    readonly cpu: boolean
    /** The field's WGSL schema (undefined for cpu-only handles). */
    readonly schema?: AnyWgslData

    /** @internal component count (1 for scalar, 2/3/4 for vectors). */
    readonly _componentCount: number
    /** @internal CPU mirror: index 0 for scalar; [x,y,(z),(w)] for vectors; raw value for cpu-only. */
    _mirror: number[]
    /** @internal the member this field reports as changed (see `takeChangedMembers`). */
    readonly _member: string
    /** @internal where the field sits in the store's byte mirror, in 4-byte words (-1: not laid out). */
    _at = -1
    /** @internal the byte-mirror view its components are written through. */
    _words: WordView | null = null
    private _raw: unknown
    private readonly _kind: FieldKind
    /** Equality at the field's GPU type (see sameOnGpuFor). */
    private readonly _same: SameOnGpu
    private readonly _view?: VectorFieldView
    private readonly _sink: DirtySink

    constructor(opts: {
        sink: DirtySink
        gpuPath: [string, string]
        schema?: AnyWgslData
        initial: unknown
        transform?: (value: unknown) => unknown
        cpu?: boolean
    }) {
        this._sink = opts.sink
        this.gpuPath = opts.gpuPath
        this.accessorPath = `${opts.gpuPath[0]}.${opts.gpuPath[1]}`
        this._member = memberOf(opts.gpuPath)
        this.transform = opts.transform
        this.cpu = opts.cpu ?? false
        this.schema = opts.schema
        this._kind = this.cpu || !opts.schema ? 'scalar' : kindOfSchema(opts.schema)
        this._same = sameOnGpuFor(opts.schema)
        this._componentCount = this._kind === 'scalar' ? 1 : componentsOf(this._kind)

        if (this.cpu) {
            this._mirror = []
            this._raw = opts.initial
        } else if (this._kind === 'scalar') {
            this._mirror = [toScalar(opts.initial)]
        } else {
            this._mirror = toComponents(opts.initial, this._componentCount)
            this._view = new VectorFieldView(this)
        }
    }

    /** @internal enqueue this field into the store's coalesced patch. */
    _enqueue(): void {
        if (!this.cpu) this._sink.markScalar(this)
    }

    /**
     * @internal write one mirror component; true when the GPU would see a different value. The
     * mirror always takes the new value (so CPU code that accumulates into it, like a clock, keeps
     * its full precision), but the field is only dirty when the value changes at f32, the
     * precision the GPU reads. Writing an equal value is then free: nothing is patched and the
     * frame isn't counted as changed (see the idle-frame check in passManager).
     */
    _assign(i: number, value: number): boolean {
        const prev = this._mirror[i]
        this._mirror[i] = value
        return !this._same(prev, value)
    }

    /** @internal the value written into a `buffer.patch` for this field. */
    _patchValue(): number | number[] {
        return this._kind === 'scalar' ? this._mirror[0] : this._mirror.slice(0, this._componentCount)
    }

    /**
     * CPU mirror read. Scalars return a number; vectors return a live view whose
     * `.x/.y/.z/.w`, `.copy()`, and `.set()` all patch; cpu-only returns the raw stored value.
     */
    get value(): unknown {
        if (this.cpu) return this._raw
        if (this._kind === 'scalar') return this._mirror[0]
        return this._view
    }

    /**
     * CPU mirror write of a FINAL (post-transform) value. Accepts a number, a Vector-like
     * `{x,y,z,w}`, a `d.vecXf` instance, a `VectorFieldView`, a plain array, or (for cpu-only)
     * any raw value. Routes into the coalesced patch, but only when the value differs from the
     * mirror at f32 precision: an equal write patches nothing (see `_assign`).
     */
    set value(next: unknown) {
        if (this.cpu) {
            this._raw = next
            return
        }
        let changed: boolean
        if (this._kind === 'scalar') {
            changed = this._assign(0, toScalar(next))
        } else {
            const c = toComponents(next, this._componentCount)
            changed = false
            for (let i = 0; i < this._componentCount; i++) changed = this._assign(i, c[i]) || changed
        }
        if (changed) this._enqueue()
    }

    /**
     * Set from a RAW prop value, applying the prop transform first (the `updateUniformValue`
     * path). CPU-only handles store the raw value untouched.
     */
    setFromRaw(raw: unknown): void {
        if (this.cpu) {
            this._raw = raw
            return
        }
        this.value = this.transform ? this.transform(raw) : raw
    }

    /** Direct component write for vectors (`u.setComponents(x, y)`), avoiding the view. */
    setComponents(...values: number[]): void {
        if (this.cpu || this._kind === 'scalar') {
            if (values.length) this.value = values[0]
            return
        }
        let changed = false
        for (let i = 0; i < this._componentCount && i < values.length; i++) changed = this._assign(i, values[i]) || changed
        if (changed) this._enqueue()
    }

    /**
     * Write a number to a scalar field, or the first component of a vector: what
     * `setComponents(v)` does, without building an argument list (the per-frame writers).
     */
    setNumber(value: number): void {
        if (this.cpu) {
            this._raw = value
            return
        }
        if (this._assign(0, value)) this._sink.markScalar(this)
    }

    /** Write the first two components of a vector field (`setComponents(x, y)`, allocation-free). */
    setPair(x: number, y: number): void {
        if (this.cpu || this._kind === 'scalar') {
            this.setNumber(x)
            return
        }
        const a = this._assign(0, x)
        const b = this._assign(1, y)
        if (a || b) this._sink.markScalar(this)
    }
}

// ---------------------------------------------------------------------------------------
// ArrayFieldHandle — fixed-size array fields (colorStops et al.)
// ---------------------------------------------------------------------------------------

/**
 * Wraps one fixed-size `d.arrayOf(...)` struct field. Whole-array writes (`.array = [...]`)
 * mark the field for a full patch; per-element writes (`.setElement(i, v)`) coalesce into a
 * sparse `patch({ n_x: { colors: { 3: v } } })`.
 *
 * Supports the colorStops flow: `const a = def.colorsArray.array; a[i] = …; def.colorsArray.array = a`
 * (read the live mirror, mutate it, re-assign to flush). The `.array` getter returns the live
 * mirror, and the setter always marks dirty even when the same array reference is re-assigned.
 */
export class ArrayFieldHandle {
    readonly gpuPath: readonly [string, string]
    readonly accessorPath: string
    readonly transform?: (value: unknown) => unknown
    readonly schema: WgslArray
    readonly length: number
    /** Element kind — 'scalar' for `arrayOf(f32,…)` (flat float arrays), else a vec kind. */
    readonly elementKind: FieldKind

    private _mirror: number[]
    /**
     * The values last handed to the buffer (a whole-array write or flush), or null before the
     * first. Kept apart from the mirror, which a caller may change in place before re-assigning.
     */
    private _sent: number[] | null = null
    private readonly _sink: DirtySink
    private readonly _same: SameOnGpu
    /** @internal the member this field reports as changed (see `takeChangedMembers`). */
    readonly _member: string
    /** @internal where the array starts in the store's byte mirror, in 4-byte words (-1: not laid out). */
    _at = -1
    /** @internal the byte-mirror view its components are written through. */
    _words: WordView | null = null
    /** @internal 4-byte words from one element to the next in the byte mirror. */
    _stride = 0

    constructor(opts: {
        sink: DirtySink
        gpuPath: [string, string]
        schema: WgslArray
        initial?: number[]
        transform?: (value: unknown) => unknown
    }) {
        this._sink = opts.sink
        this.gpuPath = opts.gpuPath
        this.accessorPath = `${opts.gpuPath[0]}.${opts.gpuPath[1]}`
        this._member = memberOf(opts.gpuPath)
        this.transform = opts.transform
        this.schema = opts.schema
        this._same = sameOnGpuFor(opts.schema)
        this.length = opts.schema.elementCount
        this.elementKind = kindOfSchema(opts.schema.elementType as AnyWgslData)
        this._mirror = opts.initial ? opts.initial.slice() : new Array(this.flatLength).fill(0)
    }

    /** Flat mirror length: `elementCount * componentsPerElement`. */
    private get flatLength(): number {
        return this.length * (this.elementKind === 'scalar' ? 1 : componentsOf(this.elementKind))
    }

    /** The live CPU mirror array. Mutate + re-assign via the setter to flush. */
    get array(): number[] {
        return this._mirror
    }
    set array(next: number[]) {
        // Re-assigning the SAME reference must still flush: it was changed in place.
        if (next !== this._mirror) {
            this._mirror = next.slice()
            // Another array holding what the buffer already holds changes nothing: a list or
            // colour stops packed again from the same values (a host re-sending a prop, a
            // pointer-driven item while the pointer rests) patches nothing and leaves the frame
            // unchanged, as an equal scalar write does (see FieldHandle._assign).
            if (this._holds(next)) return
        }
        this._sink.markArray(this, 'all')
    }

    /** Whether the buffer already holds `next`, compared as the GPU stores it. */
    private _holds(next: number[]): boolean {
        const sent = this._sent
        if (!sent) return false
        const n = this.flatLength
        for (let i = 0; i < n; i++) {
            if (!this._same(sent[i], next[i])) return false
        }
        return true
    }

    /** Coalesced single-element write → sparse patch. */
    setElement(index: number, value: number): void {
        const prev = this._mirror[index]
        this._mirror[index] = value
        if (!this._same(prev, value)) this._sink.markArray(this, index)
    }

    /** @internal a sparse flush handed these mirror values to the buffer. */
    private _noteSent(from: number, to: number): void {
        const sent = this._sent
        if (!sent) return
        for (let i = from; i < to; i++) sent[i] = this._mirror[i]
    }

    /** Components per element (1 for scalar element arrays). */
    get componentsPerElement(): number {
        return this.elementKind === 'scalar' ? 1 : componentsOf(this.elementKind)
    }

    /**
     * @internal whole-array patch payload. typegpu's dataIO serializes vec-element
     * arrays from PER-ELEMENT tuples, not a flat component array — a flat 32-float
     * array for `arrayOf(vec4f, 8)` writes NaN garbage. The flat number[] mirror is the
     * CPU-side surface; chunk it here.
     */
    _wholeArray(): number[] | number[][] {
        const flat = this._mirror.slice(0, this.flatLength)
        this._sent = flat.slice()
        const comps = this.componentsPerElement
        if (comps === 1) return flat
        const out: number[][] = []
        for (let i = 0; i < this.length; i++) out.push(flat.slice(i * comps, (i + 1) * comps))
        return out
    }
    /** @internal single-element patch payload (scalar element arrays; flat index). */
    _elementAt(index: number): number {
        this._noteSent(index, index + 1)
        return this._mirror[index]
    }
    /** @internal element tuple at ELEMENT index (vec element arrays). */
    _elementTuple(elemIndex: number): number[] {
        const comps = this.componentsPerElement
        this._noteSent(elemIndex * comps, (elemIndex + 1) * comps)
        return this._mirror.slice(elemIndex * comps, (elemIndex + 1) * comps)
    }

    /**
     * @internal write the whole array into the store's byte mirror (the direct counterpart of
     * `_wholeArray`); returns the word after its last component.
     */
    _packAll(): number {
        const words = this._words!
        const mirror = this._mirror
        const comps = this.componentsPerElement
        const stride = this._stride
        const flat = this.length * comps
        let sent = this._sent
        if (!sent || sent.length !== flat) sent = this._sent = new Array<number>(flat)
        let at = this._at
        let i = 0
        for (let e = 0; e < this.length; e++) {
            for (let c = 0; c < comps; c++) {
                const v = mirror[i]
                words[at + c] = v
                sent[i++] = v
            }
            at += stride
        }
        return this._at + (this.length - 1) * stride + comps
    }

    /** @internal write one element into the store's byte mirror; returns its first word. */
    _packElement(elemIndex: number): number {
        const words = this._words!
        const comps = this.componentsPerElement
        const from = elemIndex * comps
        const at = this._at + elemIndex * this._stride
        for (let c = 0; c < comps; c++) words[at + c] = this._mirror[from + c]
        this._noteSent(from, from + comps)
        return at
    }
}

// ---------------------------------------------------------------------------------------
// SystemUniforms (_sys) — default shape; kit/coords.ts can supply the canonical one
// ---------------------------------------------------------------------------------------

/**
 * The `_sys` struct default. `kit/coords.ts` owns the canonical shape and can inject its own
 * via `createUniformStore(root, { systemSchema, systemInitial })`. These fields cover the
 * built-ins the renderer feeds every frame (time, viewport, pointer).
 */
export const SystemUniforms = d.struct({
    time: d.f32,
    deltaTime: d.f32,
    frame: d.f32,
    viewportSize: d.vec2f,
    logicalViewportSize: d.vec2f,
    aspect: d.f32,
    pointer: d.vec2f,
    pointerActive: d.f32,
})

const SYSTEM_DEFAULTS: Record<string, unknown> = {
    time: 0,
    deltaTime: 0,
    frame: 0,
    viewportSize: [1, 1],
    logicalViewportSize: [1, 1],
    aspect: 1,
    pointer: [0.5, 0.5],
    pointerActive: 0,
}

// ---------------------------------------------------------------------------------------
// createUniformStore
// ---------------------------------------------------------------------------------------

/** One field to register on a node (or the system struct). */
export interface FieldInit {
    /** WGSL-safe field name (prop name). */
    name: string
    /**
     * The field's WGSL schema (`d.f32`, `d.vec2f`, `d.vec4f`, `d.arrayOf(...)`, …). Omit to
     * infer from `initial` (see `inferFieldSchema`); pass `cpu: true` for string/JSON props
     * that must not enter the struct.
     */
    schema?: AnyWgslData
    /** Initial FINAL value (already transformed) OR raw value if `transform` is given. */
    initial: unknown
    /** Optional prop transform, retained on the handle for `updateUniformValue`-style writes. */
    transform?: (value: unknown) => unknown
    /** Marks a CPU-only prop (string/JSON/origin) — mirror-only, no struct field. */
    cpu?: boolean
}

export interface FinalizeResult {
    schema: WgslStruct
    layout: TgpuBindGroupLayout
    buffer: {patch: (partial: unknown) => void; write: (data: unknown) => void; destroy?: () => void}
    bindGroup: TgpuBindGroup
    uniformEntryKey: string
}

export interface UniformStoreOptions {
    /** Override the `_sys` struct schema (kit/coords supplies the canonical one). */
    systemSchema?: WgslStruct
    /** Initial values for the system fields (defaults cover the built-in shape). */
    systemInitial?: Record<string, unknown>
}

/** Handles for a single node's fields, keyed by prop name. */
export type NodeHandles = Record<string, FieldHandle | ArrayFieldHandle>

export interface UniformStore {
    /** Register a node's GPU-relevant props; returns its FieldHandles keyed by prop name. */
    /**
     * Register a node's fields. `key` names its struct member (default `nodeKey(rawId)`); the
     * renderer passes a POSITIONAL key (`n_0`, `n_1`, … in tree order) so two compositions with
     * the same structure generate identical WGSL whatever their layer ids (shared compile).
     */
    defineNode(rawId: string, fields: FieldInit[], key?: string): NodeHandles
    /** The struct member a node's fields live under (see defineNode). */
    keyOf(rawId: string): string
    /** Register the `_sys` system fields; returns their handles keyed by field name. */
    defineSystem(fields?: FieldInit[]): NodeHandles
    /**
     * Assemble the combined struct, create the uniform buffer + bind group, and write initial
     * values. Idempotent — returns the cached result on subsequent calls.
     */
    finalize(): FinalizeResult
    /** Coalesced flush: one upload for every field touched since the last flush. */
    flush(): void
    /**
     * The struct members whose values changed since the last call (`n_<k>` per node,
     * `_sys.<field>` per system value), then forgets them. An equal write doesn't count. The
     * returned set is the store's own and is reused: read it before the next call.
     */
    takeChangedMembers(): ReadonlySet<string>
    /** Whole-buffer write: every field, from its CPU mirror. */
    writeAll(): void
    /** Build the GPU accessor string for glue WGSL, e.g. `layout.$.uniforms.n_x3.speed`. */
    gpuAccessor(handle: FieldHandle | ArrayFieldHandle, layoutVar?: string): string
    /** The combined struct (available after `finalize`). */
    readonly schema?: WgslStruct
    readonly layout?: TgpuBindGroupLayout
    readonly buffer?: FinalizeResult['buffer']
    readonly bindGroup?: TgpuBindGroup
    /** The `_sys` handles (after `defineSystem`). */
    readonly systemHandles: NodeHandles
    destroy(): void
}

/**
 * Create a per-composition uniform store around a TgpuRoot. Register nodes + system fields,
 * then `finalize()` to build the buffer/layout/bind group. Drives the coalesced per-frame
 * patch (`flush()`).
 */
const EMPTY_MEMBERS: ReadonlySet<string> = new Set()

export function createUniformStore(root: TgpuRoot, options: UniformStoreOptions = {}): UniformStore {
    const systemSchema = options.systemSchema ?? SystemUniforms
    const systemInitial = {...SYSTEM_DEFAULTS, ...(options.systemInitial ?? {})}

    // Per-node struct members + handle collections, in registration order (== struct member order).
    // Members, not built structs: an all-cpu node has none, and typegpu refuses d.struct({}).
    const nodeStructs = new Map<string, StructProps>()
    /** Node id → its struct member name (see defineNode). */
    const keysById = new Map<string, string>()
    const nodeHandles = new Map<string, NodeHandles>()

    let systemHandles: NodeHandles = {}
    let systemStruct: StructProps = systemSchema.propTypes as StructProps
    let systemDefined = false

    // Coalesced dirty tracking.
    const dirtyScalars = new Set<FieldHandle>()
    const dirtyArrays = new Map<ArrayFieldHandle, Set<number> | 'all'>()
    // The struct members whose values changed since the last takeChangedMembers(): `n_<k>` for a
    // node, `_sys.<field>` for a system value (they change at different rates, and most
    // compositions read few of them). Feeds the idle-frame and pass-reuse checks.
    // Two sets, swapped by takeChangedMembers, so a frame that changed something allocates nothing.
    let changedMembers = new Set<string>()
    let takenMembers = new Set<string>()

    // Hidden `_pad*` field names added per struct key at finalize (strict uniform layout).
    // They have no handles; fullTree() writes them as zeros so whole-buffer writes stay clean.
    const padFields = new Map<string, string[]>()

    const sink: DirtySink = {
        markScalar(handle) {
            dirtyScalars.add(handle)
            changedMembers.add(handle._member)
        },
        markArray(handle, index) {
            changedMembers.add(handle._member)
            if (index === 'all') {
                dirtyArrays.set(handle, 'all')
                return
            }
            const cur = dirtyArrays.get(handle)
            if (cur === 'all') return
            if (cur) cur.add(index)
            else dirtyArrays.set(handle, new Set([index]))
        },
    }

    let finalized: FinalizeResult | undefined

    /** The byte mirror and the raw buffer it uploads to; null on the `buffer.patch` path. */
    let direct: {device: GPUDevice; buffer: GPUBuffer; f32: Float32Array} | null = null

    /**
     * Lay the combined struct out in a byte mirror and point every handle at its place in it.
     * Null (the `buffer.patch` path) without a real device, for a field type the mirror doesn't
     * lay out, or if the computed layout disagrees with TypeGPU's sizes.
     */
    function layoutDirect(combined: WgslStruct, buffer: unknown): typeof direct {
        const device = root.device as GPUDevice | undefined
        if (!device || typeof device.queue?.writeBuffer !== 'function' || typeof (root as {unwrap?: unknown}).unwrap !== 'function') return null
        const placed: [FieldHandle | ArrayFieldHandle, number, WordLayout][] = []
        let cursor = 0
        let widest = 4
        for (const [key, struct] of Object.entries(combined.propTypes as Record<string, WgslStruct>)) {
            const members = struct.propTypes as StructProps | undefined
            if ((struct as {type?: string}).type !== 'struct' || !members) return null
            const offsets: Record<string, number> = {}
            const layouts: Record<string, WordLayout> = {}
            let size = 0
            let align = 4
            for (const name of Object.keys(members)) {
                const layout = wordLayoutOf(members[name])
                if (!layout) return null
                size = roundUpTo(size, layout.align)
                offsets[name] = size
                layouts[name] = layout
                size += layout.size
                if (layout.align > align) align = layout.align
            }
            size = roundUpTo(size, align)
            if (size !== d.sizeOf(struct)) return null
            cursor = roundUpTo(cursor, align)
            const handles = key === '_sys' ? systemHandles : nodeHandles.get(key)
            if (handles) {
                for (const h of Object.values(handles)) {
                    if (h instanceof FieldHandle && h.cpu) continue
                    const name = h.gpuPath[1]
                    const layout = layouts[name]
                    if (!layout) return null
                    // A handle writes as many components as its kind has: they must fit the member
                    const components = h instanceof ArrayFieldHandle ? h.componentsPerElement : h._componentCount
                    const room = h instanceof ArrayFieldHandle ? layout.stride : layout.size / 4
                    if (components > room || (h instanceof ArrayFieldHandle) !== layout.stride > 0) return null
                    placed.push([h, cursor + offsets[name], layout])
                }
            }
            cursor += size
            if (align > widest) widest = align
        }
        const total = roundUpTo(cursor, widest)
        if (total === 0 || total !== d.sizeOf(combined)) return null
        let raw: GPUBuffer
        try {
            raw = root.unwrap(buffer as never) as unknown as GPUBuffer
        } catch {
            return null
        }
        if (!raw || typeof raw !== 'object') return null
        const bytes = new ArrayBuffer(total)
        const views: WordView[] = [new Float32Array(bytes), new Int32Array(bytes), new Uint32Array(bytes)]
        for (const [h, offset, layout] of placed) {
            h._at = offset / 4
            h._words = views[layout.word]
            if (h instanceof ArrayFieldHandle) h._stride = layout.stride
        }
        return {device, buffer: raw, f32: views[WORD_F32] as Float32Array}
    }

    /** Write every field into the byte mirror (pads stay zero, as `fullTree` writes them). */
    function packAll(): void {
        const pack = (handles: NodeHandles): void => {
            for (const h of Object.values(handles)) {
                if (h instanceof ArrayFieldHandle) {
                    h._packAll()
                } else if (!h.cpu) {
                    const words = h._words!
                    for (let i = 0; i < h._componentCount; i++) words[h._at + i] = h._mirror[i]
                }
            }
        }
        for (const handles of nodeHandles.values()) pack(handles)
        pack(systemHandles)
    }

    function buildHandles(key: string, fields: FieldInit[]): {handles: NodeHandles; struct: StructProps} {
        const handles: NodeHandles = {}
        const structProps: StructProps = {}
        for (const f of fields) {
            const name = sanitizeFieldId(f.name)
            // Apply the prop transform to the initial value once (so the first frame renders
            // the transformed value).
            const finalInitial = f.transform ? f.transform(f.initial) : f.initial
            const isCpu = f.cpu ?? typeof finalInitial === 'string'
            // An APPLIED transform must yield a packable value. cpu mirrors legitimately
            // hold strings / JSON / ColorStop[], so skip them; warn once for a genuinely wrong transform.
            if (f.transform && !isCpu && !isPackableFieldValue(finalInitial) && !warnedNonPackableTransforms.has(f.transform)) {
                warnedNonPackableTransforms.add(f.transform)
                console.warn(
                    `[gpu] prop transform for "${f.name}" returned a non-packable value — the uniform field will be NaN. ` +
                        `A prop transform must return a number, boolean, vector, or array (or a string for cpu-only props).`,
                    finalInitial,
                )
            }
            if (isCpu) {
                handles[f.name] = new FieldHandle({
                    sink,
                    gpuPath: [key, name],
                    initial: finalInitial,
                    transform: f.transform,
                    cpu: true,
                })
                continue
            }
            // Unwrap the `{ node, data }` transform pair for schema inference.
            const forInfer =
                finalInitial && typeof finalInitial === 'object' && 'data' in (finalInitial as object)
                    ? (finalInitial as {data: unknown}).data
                    : finalInitial
            const schema = f.schema ?? inferFieldSchema(forInfer)
            structProps[name] = schema
            if (isArraySchema(schema)) {
                const h = new ArrayFieldHandle({
                    sink,
                    gpuPath: [key, name],
                    schema,
                    initial: f.initial as number[] | undefined,
                    transform: f.transform,
                })
                handles[f.name] = h
            } else {
                const h = new FieldHandle({
                    sink,
                    gpuPath: [key, name],
                    schema,
                    initial: finalInitial,
                    transform: f.transform,
                })
                handles[f.name] = h
            }
        }
        return {handles, struct: structProps}
    }

    function assertNotFinalized(): void {
        if (finalized) throw new Error('[uniformStore] cannot register fields after finalize()')
    }

    function fullTree(): Record<string, unknown> {
        const tree: Record<string, unknown> = {}
        for (const [key, handles] of nodeHandles) tree[key] = nodeSubtree(handles, key)
        tree._sys = nodeSubtree(systemHandles, '_sys')
        return tree
    }

    function nodeSubtree(handles: NodeHandles, key?: string): Record<string, unknown> {
        const sub: Record<string, unknown> = {}
        for (const h of Object.values(handles)) {
            if (h instanceof ArrayFieldHandle) {
                sub[h.gpuPath[1]] = h._wholeArray()
            } else if (!h.cpu) {
                sub[h.gpuPath[1]] = h._patchValue()
            }
        }
        if (key) for (const pad of padFields.get(key) ?? []) sub[pad] = 0
        return sub
    }

    const store: UniformStore = {
        get schema() {
            return finalized?.schema
        },
        get layout() {
            return finalized?.layout
        },
        get buffer() {
            return finalized?.buffer
        },
        get bindGroup() {
            return finalized?.bindGroup
        },
        get systemHandles() {
            return systemHandles
        },

        defineNode(rawId, fields, explicitKey) {
            assertNotFinalized()
            const key = explicitKey ?? nodeKey(rawId)
            keysById.set(rawId, key)
            const {handles, struct} = buildHandles(key, fields)
            nodeStructs.set(key, struct)
            nodeHandles.set(key, handles)
            return handles
        },

        keyOf(rawId) {
            return keysById.get(rawId) ?? nodeKey(rawId)
        },

        defineSystem(fields) {
            assertNotFinalized()
            if (fields && fields.length) {
                const built = buildHandles('_sys', fields)
                systemHandles = built.handles
                systemStruct = built.struct
            } else {
                // Default: one handle per SystemUniforms member, seeded from SYSTEM_DEFAULTS.
                const defaults: FieldInit[] = Object.entries(systemSchema.propTypes).map(([name, schema]) => ({
                    name,
                    schema: schema as AnyWgslData,
                    initial: systemInitial[name] ?? 0,
                }))
                const built = buildHandles('_sys', defaults)
                systemHandles = built.handles
                systemStruct = built.struct
            }
            systemDefined = true
            return systemHandles
        },

        finalize() {
            if (finalized) return finalized
            if (!systemDefined) this.defineSystem()

            // Strict WGSL uniform layout: without the `uniform_buffer_standard_layout` language
            // extension (Safari, Firefox, Chromium ≲ 150), a struct-typed member of a uniform
            // struct must sit at a 16-byte-aligned offset, with ≥ roundUp(16, sizeOf) bytes
            // before the next member. TypeGPU's natural (storage-style) packing violates that for
            // any node struct whose size isn't a multiple of 16 — pipeline creation fails with
            // "struct member offset must be a multiple of 16 bytes".
            //
            // The fix pads every node struct's SIZE to a multiple of 16 with hidden `_pad*: f32`
            // members, which makes every natural offset a multiple of 16 and the post-struct gap
            // exactly roundUp(16, sizeOf) — valid everywhere, ≤12 pad bytes per node. Padding is
            // deliberately NOT done via `d.align(16, …)`: typegpu's partial-write path
            // (`buffer.patch` → partialIO `collect`) does not unwrap Decorated members, so a
            // decorated node struct degrades to a "leaf" — flush()'s sparse patches then write
            // NaN over sibling fields and crash on vec members ("Cannot read properties of
            // undefined (reading '0')"). Plain padded structs keep the patch path fully sparse.
            const padTo16 = (key: string, members: StructProps): WgslStruct => {
                // A node whose props are ALL cpu-only has no members. An empty struct is
                // invalid WGSL (structs need ≥1 member) and typegpu refuses to build one.
                // Give it a full 16-byte pad block so it is resolvable and keeps the
                // "every member size is a multiple of 16" offset invariant.
                if (Object.keys(members).length === 0) {
                    const names = ['_pad0', '_pad1', '_pad2', '_pad3']
                    padFields.set(key, names)
                    return d.struct(Object.fromEntries(names.map((n) => [n, d.f32])))
                }
                const struct = d.struct(members)
                let padded = struct
                const padNames: string[] = []
                while (d.sizeOf(padded) % 16 !== 0) {
                    // Never collide with a real field — overwriting one would silently
                    // corrupt its schema and zero it on every writeAll.
                    let name = `_pad${padNames.length}`
                    while (name in struct.propTypes) name = `_${name}`
                    padNames.push(name)
                    const props = {...struct.propTypes} as Record<string, AnyWgslData>
                    for (const n of padNames) props[n] = d.f32
                    padded = d.struct(props)
                }
                if (padNames.length) padFields.set(key, padNames)
                return padded
            }
            const combinedProps: Record<string, AnyWgslData> = {}
            for (const [key, struct] of nodeStructs) combinedProps[key] = padTo16(key, struct)
            combinedProps._sys = padTo16('_sys', systemStruct)
            const combined = d.struct(combinedProps)

            // EVERY node's props live in this ONE struct, bound as a single uniform binding, so
            // the composition's total prop footprint is capped by maxUniformBufferBindingSize —
            // 65536 bytes on virtually all hardware (it's the core minimum and almost nobody
            // exceeds it). A composition over that ceiling can't be bound at all, and the raw
            // symptom is a pile of validation errors and a blank canvas that names no cause.
            // Check it up front and say exactly what happened instead.
            const combinedSize = d.sizeOf(combined)
            const bindingCap = root.device?.limits?.maxUniformBufferBindingSize
            const cap = typeof bindingCap === 'number' && bindingCap > 0 ? bindingCap : 65536
            if (combinedSize > cap) {
                throw new GpuUnavailableError(
                    'limit-exceeded',
                    `[gpu] this composition needs ${combinedSize} bytes of uniform data across ${nodeStructs.size} nodes, ` +
                        `but the device caps a uniform binding at ${cap} bytes. Reduce the number of layers.`,
                )
            }

            const buffer = root.createBuffer(combined).$usage('uniform')
            const layout = tgpu.bindGroupLayout({[UNIFORM_ENTRY_KEY]: {uniform: combined}})
            const bindGroup = root.createBindGroup(layout as never, {[UNIFORM_ENTRY_KEY]: buffer} as never)

            finalized = {
                schema: combined,
                layout: layout as TgpuBindGroupLayout,
                buffer: buffer as unknown as FinalizeResult['buffer'],
                bindGroup: bindGroup as TgpuBindGroup,
                uniformEntryKey: UNIFORM_ENTRY_KEY,
            }
            direct = layoutDirect(combined, buffer)
            // Seed the buffer with initial values, then clear the "everything is dirty" state.
            this.writeAll()
            return finalized
        },

        flush() {
            if (!finalized) return
            if (dirtyScalars.size === 0 && dirtyArrays.size === 0) return
            if (direct) {
                // Changed fields go into the byte mirror; the range they span uploads in one
                // write (the bytes between them are the mirror's, which is what the buffer holds)
                let lo = Infinity
                let hi = 0
                for (const h of dirtyScalars) {
                    const at = h._at
                    const words = h._words!
                    const mirror = h._mirror
                    const n = h._componentCount
                    for (let i = 0; i < n; i++) words[at + i] = mirror[i]
                    if (at < lo) lo = at
                    if (at + n > hi) hi = at + n
                }
                for (const [h, idxs] of dirtyArrays) {
                    const comps = h.componentsPerElement
                    if (idxs === 'all') {
                        const end = h._packAll()
                        if (h._at < lo) lo = h._at
                        if (end > hi) hi = end
                        continue
                    }
                    // Flat component indices from setElement: whole elements are written
                    for (const i of idxs) {
                        const element = comps === 1 ? i : Math.floor(i / comps)
                        if (!(element >= 0 && element < h.length) || Math.floor(element) !== element) continue
                        const at = h._packElement(element)
                        if (at < lo) lo = at
                        if (at + comps > hi) hi = at + comps
                    }
                }
                dirtyScalars.clear()
                dirtyArrays.clear()
                if (hi > lo) writeBufferDirect(direct.device, direct.buffer, lo * 4, direct.f32, lo, hi - lo)
                return
            }
            const patch: Record<string, Record<string, unknown>> = {}
            const bucket = (key: string) => (patch[key] ??= {})

            for (const h of dirtyScalars) {
                bucket(h.gpuPath[0])[h.gpuPath[1]] = h._patchValue()
            }
            for (const [h, idxs] of dirtyArrays) {
                const node = bucket(h.gpuPath[0])
                if (idxs === 'all') {
                    node[h.gpuPath[1]] = h._wholeArray()
                } else if (h.componentsPerElement === 1) {
                    const sparse: Record<number, number> = {}
                    for (const i of idxs) sparse[i] = h._elementAt(i)
                    node[h.gpuPath[1]] = sparse
                } else {
                    // Flat component indices from setElement → element-level sparse
                    // tuples: typegpu patches whole elements, never single components.
                    const comps = h.componentsPerElement
                    const sparse: Record<number, number[]> = {}
                    for (const i of idxs) {
                        const el = Math.floor(i / comps)
                        sparse[el] = h._elementTuple(el)
                    }
                    node[h.gpuPath[1]] = sparse
                }
            }

            finalized.buffer.patch(patch)
            dirtyScalars.clear()
            dirtyArrays.clear()
        },

        takeChangedMembers() {
            if (changedMembers.size === 0) return EMPTY_MEMBERS
            const out = changedMembers
            changedMembers = takenMembers
            changedMembers.clear()
            takenMembers = out
            return out
        },

        writeAll() {
            if (!finalized) return
            if (direct) {
                packAll()
                writeBufferDirect(direct.device, direct.buffer, 0, direct.f32, 0, direct.f32.length)
            } else {
                finalized.buffer.write(fullTree())
            }
            dirtyScalars.clear()
            dirtyArrays.clear()
        },

        gpuAccessor(handle, layoutVar = 'layout') {
            return `${layoutVar}.$.${UNIFORM_ENTRY_KEY}.${handle.accessorPath}`
        },

        destroy() {
            finalized?.buffer.destroy?.()
            finalized = undefined
            direct = null
            nodeStructs.clear()
            nodeHandles.clear()
            dirtyScalars.clear()
            dirtyArrays.clear()
            padFields.clear()
        },
    }

    return store
}

/**
 * Applies the prop transform and writes in-place (in-place semantics live inside the store).
 * Array (colorStops) handles are updated through their own path (their transform reshapes the
 * arrays), so callers route those separately; here we set the whole array when a plain array is
 * given.
 */
export function updateFieldValue(handle: FieldHandle | ArrayFieldHandle, rawValue: unknown): void {
    if (handle instanceof ArrayFieldHandle) {
        if (Array.isArray(rawValue)) handle.array = rawValue as number[]
        return
    }
    handle.setFromRaw(rawValue)
}
