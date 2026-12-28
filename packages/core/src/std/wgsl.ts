/**
 * `wgsl` — write the per-pixel math yourself, as one WGSL function body.
 *
 * Everything else stays declared on the definition (props, the layer's clock, blend modes,
 * masks, transforms, drivers, export). The body sits in `paint:` or `effect:`, returns a
 * `vec4f` color, and refers to the definition's props and to `uv`, `time`, `aspect`,
 * `viewport`, `pointer` and the child by name. Nothing is declared: the names the body uses
 * are bound for it.
 */
// Maintainer notes.
//
// Only the identifiers the body actually references become function parameters; a name that
// is neither a prop nor a context value is left for WGSL itself to resolve (a builtin, a
// local, or an error the compiler reports). Context bindings per host: every host gets
// `uv: vec2f` (y = 0 at the top; a generator wrapped by a UV-propagating distortion receives
// the distorted UV), `time: f32` (the node's speed-scaled clock when `animatedTime` is
// declared, else `ctx.time`), `aspect: f32`, `viewport: vec2f` (device pixels; the effective
// viewport for generators) and `pointer: vec2f`. Pointwise filters add `child: vec4f`
// (straight alpha); gather filters add `childTexture` + `childSampler` (PREMULTIPLIED) and
// the species unpremultiplies the returned color unless `alpha: 'straight'`. Species is
// inferred from a `childTexture` reference (in the body or a helper it reaches, `bodyReaches`)
// unless declared.
//
// Prop typing mirrors the uniform bridge (`wgslTypeForProp`): colors vec4f (linear RGB +
// alpha), positions vec2f (flipped back to authored y before the body sees them), numbers and
// booleans f32, select props the transformed numeric value. Images, videos, layers, colour
// stops and lists are bound through wgslResources.ts (textures, callables, lane arrays); the
// `surface` host (a material on a picked shape) adds the shape field. Other CPU-only props
// (free strings, shape objects) are not bindable.
//
// Lowering: the body becomes the string form of a `tgpu.fn` (typed shell + WGSL text) and is
// invoked through `call(...)` like every kit primitive, so it composes at runtime with no
// transpiler: the words the body sits beside are precompiled, and WGSL text needs none.
import {tgpu, d} from '../gpu/kit/index'
import {asLocal, call, expr, floatE, moduleScoped, weakMemo, weakTrie, type WeakTrie} from '../gpu/composer'
import {Expr, type GpuFragmentParams} from '../gpu/contract'
import type {FilterParams} from '../gpu/scaffolds/pointwiseFilter'
import type {RttFilterParams} from '../gpu/scaffolds/rttFilter'
import {animatedTime} from '../gpu/porters'
import {gpuTransformFor} from '../gpu/transforms'
import {inferFieldSchema} from '../gpu/uniformStore'
import {markCustomWgslUsed} from '../gpu/support'
import type {SurfaceFrame} from './paint/materials'
import type {PortableFieldSampler} from '../gpu/kit/sdf3d'
import {arraySchema, isResourceProp, resourcePlan, sampleStraight, type HostCoords, type ResourceCallable} from './wgslResources'
import type {PropConfig} from '../types'
import {transformColor, transformPosition} from '../utilities/transformations'
import {colorStopsTransform} from '../utilities/colorStops'
import {listPropTransform} from '../utilities/listProps'
import {isDimensionalValue} from '../utilities/dimensionalProps'
import {Scalar} from './values'
import {resolveArgIn, type ArgSpec} from './invoke'
import type {CustomWgslRegion, CustomWgslSource, KitTexture} from '../gpu/contract'
import {appendCallArgs, blankComments, callsIn, freeIdentifiersIn, parseWgslDecls, identifiersIn, localsIn, readsIn, replaceMemberValue, topLevelLocalsIn, structSchemas, type WgslDecls, type WgslFnDecl, type WgslStructDecl} from './wgslSource'
import {inlineConsts, linkLibFns, libStructSchemas, orderFns, stringFn} from './wgslLibrary'
import type {InputPlan} from './inputs/graph'
import {frameTracker} from './inputs/frame'
import {premultipliedKeys, selfOutput} from './inputs/self'
import {TEXEL_READS, texelReadWgsl, type TexelRead} from './inputs/texelReads'

// ── Public types ────────────────────────────────────────────────────────────────────────

/** The WGSL types a bound name can have inside a body. */
export type WgslType = 'f32' | 'vec2f' | 'vec3f' | 'vec4f' | 'texture_2d<f32>' | 'texture_external' | 'sampler' | `array<vec4f, ${number}>` | `array<vec3f, ${number}>`

/**
 * One entry of `inputs`: the value to bind under a name — a prop `p('x')`, a context token
 * `ctx.time`, a `Scalar`, or a number — optionally with its WGSL type spelled out as
 * `{value, type}`. A prop takes its own type; a `Scalar` or a number is `f32`.
 */
export type WgslInput = ArgSpec | {readonly value: ArgSpec; readonly type: WgslType}

/** The long form of a body: `wgsl({body, inputs, alpha, name})`. */
export interface WgslSpec {
    /** The WGSL statements. Must `return` a `vec4f` color. */
    readonly body: string
    /** Extra names to bind, on top of the props and context values bound automatically. */
    readonly inputs?: Record<string, WgslInput>
    /**
     * Gather filters only: what alpha the returned color is in. `'premultiplied'` (default)
     * lets the engine unpremultiply it for you; `'straight'` returns it as-is.
     */
    readonly alpha?: 'premultiplied' | 'straight'
    /** A readable name for the generated WGSL function. Defaults to the definition's name. */
    readonly name?: string
}

/** What `wgsl` returns: a body ready to sit in `paint:` or `effect:`. */
export class WgslBody {
    readonly kind = 'wgsl' as const
    readonly spec: WgslSpec
    /** The names the body refers to (comments stripped, member accesses excluded). */
    readonly identifiers: ReadonlySet<string>

    constructor(spec: WgslSpec) {
        if (typeof spec.body !== 'string' || spec.body.trim() === '') {
            throw new Error('wgsl: the body must be a non-empty WGSL string')
        }
        this.spec = spec
        this.identifiers = scanIdentifiers(spec.body)
    }

    /** True when the body's own text samples `childTexture` (helpers aside, see `bodyReaches`). */
    get samplesChild(): boolean {
        return this.identifiers.has('childTexture')
    }
}

/**
 * @internal True when a body reads any of `names`, in its own text or inside a helper it reaches
 * (a helper it calls, or one that helper calls, and so on). Species and child inference go
 * through this: a filter whose only `childTexture` read sits in a helper is still a gather.
 * Helpers that don't parse count as not reading them; lowering reports their error.
 */
export function bodyReaches(body: WgslBody, helpers: string | null | undefined, names: readonly string[]): boolean {
    if (names.some((n) => body.identifiers.has(n))) return true
    if (!helpers) return false
    let decls: WgslDecls
    try {
        decls = parseWgslDecls(helpers)
    } catch {
        return false
    }
    const byName = new Map(decls.fns.map((f) => [f.name, f]))
    // A helper declaring the name itself (a module `const childTexture`) shadows the frame's: its
    // reads are of that const, which lowering substitutes, so they don't make the body a reader.
    const own = new Set([...decls.fns, ...decls.structs, ...decls.consts].map((x) => x.name))
    const seen = new Set<string>()
    const queue = [...callsIn(body.spec.body)]
    while (queue.length) {
        const fn = byName.get(queue.pop()!)
        if (!fn || seen.has(fn.name)) continue
        seen.add(fn.name)
        const free = freeIdentifiersIn(fn.body, fn.params.map((q) => q.name))
        if (names.some((n) => free.has(n) && !own.has(n))) return true
        queue.push(...callsIn(fn.body))
    }
    return false
}

/** Where bodies read from a component file sit in it (kept off the spec, which fingerprints the component). */
const fileLines = new WeakMap<WgslBody, number>()

/**
 * @internal Record the 1-based line of the component file a body's first line sits on, so a
 * compile error names the file's line rather than the body's. Set by the component-file reader.
 */
export function atFileLine(body: WgslBody, line: number): WgslBody {
    fileLines.set(body, line)
    return body
}

/** @internal The file line recorded by `atFileLine`, if any. */
export function fileLineOf(body: WgslBody): number | undefined {
    return fileLines.get(body)
}

/**
 * True when a value came from `wgsl`.
 *
 * @internal
 */
export function isWgslBody(value: unknown): value is WgslBody {
    return value instanceof WgslBody
}

/**
 * Write the per-pixel math by hand, as one WGSL function body that returns a `vec4f` color.
 *
 * Put it in `paint:` for a generator or `effect:` for a filter. Every name the body uses is
 * bound for you. The definition's props come by name: colors as `vec4f` in linear RGB with
 * alpha, positions as `vec2f` in uv, numbers and booleans as `f32`, select props as their
 * numeric value. The context comes as `uv` (0–1 across the canvas, y down), `time` (seconds;
 * the layer's own clock when `animatedTime` is declared, paused at speed 0), `aspect` (width
 * / height), `viewport` (the frame size in device pixels) and `pointer` (the mouse in uv). In
 * an `effect:` body `child` is the color of the layer inside at this pixel. Sample
 * `childTexture` with `childSampler` instead when you need neighbouring pixels (a blur, a
 * displacement): that gives the filter its own render pass and hands you premultiplied
 * color, which is unpremultiplied for you on the way out. Template values (`${OCTAVES}`) are
 * pasted in as text, so a constant can be a loop bound.
 *
 * Use the `{body, inputs, alpha}` form to bind extra names (`inputs: {t: ctx.time, k: 4}`) or
 * to say a gather body already returns straight alpha (`alpha: 'straight'`).
 *
 * @example
 * ```ts
 * paint: wgsl`
 *   let d = length((uv - center) * vec2f(aspect, 1.0)) / radius;
 *   return vec4f(mix(outer.rgb, inner.rgb, 1.0 - smoothstep(0.0, 1.0, d)), 1.0);
 * `
 * ```
 * @example
 * ```ts
 * // A gather filter: the layer inside, sampled at a rippled coordinate.
 * effect: wgsl`
 *   let wave = sin(length(uv - center) * frequency - time * 4.0) * amplitude;
 *   return textureSample(childTexture, childSampler, uv + wave);
 * `
 * ```
 * @tip The names `uv`, `time`, `aspect`, `viewport`, `pointer`, `child`, `childTexture` and `childSampler` belong to the body; a prop spelled the same is not bound, so rename the prop.
 * @see defineShader, ctx, p
 */
// Three spellings: a tagged template (values inlined as text), a plain string, or a
// `WgslSpec` object. A prop named `viewportSize` or `logicalViewportSize` is also skipped
// (those are context token names), see `CTX_TYPES` / `RESERVED` below.
export function wgsl(spec: WgslSpec): WgslBody
export function wgsl(body: string): WgslBody
export function wgsl(strings: TemplateStringsArray, ...values: unknown[]): WgslBody
export function wgsl(first: WgslSpec | string | TemplateStringsArray, ...values: unknown[]): WgslBody {
    if (typeof first === 'string') return new WgslBody({body: first})
    if (isTemplateStrings(first)) {
        let body = ''
        first.forEach((chunk, i) => {
            body += chunk
            if (i < values.length) body += formatInlineValue(values[i])
        })
        return new WgslBody({body})
    }
    return new WgslBody(first)
}

function isTemplateStrings(value: unknown): value is TemplateStringsArray {
    return Array.isArray(value) && 'raw' in (value as object)
}

/**
 * A template value spliced into the body as text. Numbers keep their JS spelling: an integer
 * stays an abstract-int literal (`3`), which WGSL converts to f32 or i32 from context, so it
 * works as a loop bound AND a float operand; a fraction stays a float literal.
 */
function formatInlineValue(value: unknown): string {
    if (value instanceof WgslBody) throw new Error('wgsl: a body cannot be spliced into another body')
    return String(value)
}

// ── Identifier scan ─────────────────────────────────────────────────────────────────────

/**
 * @internal The identifiers a body references. Member accesses (`color.rgb` → `rgb`) are
 * skipped, so a prop named like a swizzle is never bound by accident.
 */
export function scanIdentifiers(source: string): ReadonlySet<string> {
    return identifiersIn(source)
}

// ── Prop typing ─────────────────────────────────────────────────────────────────────────

/**
 * @internal The WGSL type a prop binds as, from its config — mirroring the uniform bridge's
 * packing rules so the parameter type always matches the struct field. `null` for a prop
 * that is CPU-only (never a struct field) or expands to arrays (color stops / lists).
 */
export function wgslTypeForProp(config: PropConfig<unknown>): WgslType | null {
    const transform = config.transform as ((value: unknown) => unknown) | undefined
    if (transform === (transformColor as unknown)) return 'vec4f'
    if (transform === (transformPosition as unknown)) return 'vec2f'
    if (transform === (colorStopsTransform as unknown) || transform === (listPropTransform as unknown)) return null
    const def = config.default
    if (isDimensionalValue(def)) return 'f32'
    const gpuTransform = gpuTransformFor(transform as ((value: never) => unknown) | undefined)
    const cpuOnly =
        !gpuTransform &&
        (typeof def === 'string' || (typeof def === 'object' && def !== null && !Array.isArray(def)))
    if (cpuOnly) return null
    let value: unknown = def
    if (gpuTransform) {
        try {
            value = gpuTransform(def)
        } catch {
            value = def
        }
    }
    if (value && typeof value === 'object' && 'data' in (value as object)) value = (value as {data: unknown}).data
    const schema = inferFieldSchema(value) as {type?: string}
    switch (schema.type) {
        case 'f32':
            return 'f32'
        case 'vec2f':
            return 'vec2f'
        case 'vec3f':
            return 'vec3f'
        case 'vec4f':
            return 'vec4f'
        default:
            return null
    }
}

// ── Lowering ────────────────────────────────────────────────────────────────────────────

/**
 * Where a body runs: a generator's `paint:`, a pointwise or gather filter's `effect:`, or a
 * shape material's `surface:`.
 */
export type WgslHost = 'generator' | 'pointwise' | 'gather' | 'surface'

interface Binding {
    name: string
    type: WgslType
    value: (params: GpuFragmentParams, frame?: SurfaceFrame) => Expr
}

const SCHEMAS: Record<string, unknown> = {
    f32: d.f32,
    vec2f: d.vec2f,
    vec3f: d.vec3f,
    vec4f: d.vec4f,
    'texture_2d<f32>': d.texture2d(d.f32),
    texture_external: d.textureExternal(),
    sampler: d.sampler(),
}

function schemaFor(type: WgslType): unknown {
    const schema = SCHEMAS[type] ?? arraySchema(type)
    if (!schema) throw new Error(`wgsl: no schema for binding type ${type}`)
    return schema
}

/** Names the host owns; a prop spelled the same is not bindable (the context value wins). */
const RESERVED = new Set(['viewport', 'dt', 'frame', 'pointerVelocity', 'pointerDown', 'idle', 'pointerOver', 'pointerPresence', 'child', 'childTexture', 'childSampler', 'shape', 'shapeDistance', 'shapeSlope', 'shapeUV', 'shapeDepth', 'shapeField', 'shapeAt'])

const CTX_TYPES: Record<string, WgslType> = {
    uv: 'vec2f',
    aspect: 'f32',
    time: 'f32',
    viewportSize: 'vec2f',
    logicalViewportSize: 'vec2f',
    pointer: 'vec2f',
}

/** The parameter name a generated function uses for a binding (WGSL-safe). */
function paramName(name: string): string {
    return /^[A-Za-z_][A-Za-z0-9_]*$/.test(name) ? name : name.replace(/[^A-Za-z0-9_]/g, '_')
}

/** `name(` as a call: not a member access, not part of a longer identifier. */
function callPattern(name: string, flags = ''): RegExp {
    return new RegExp(`(?<![\\w.])${name}\\s*\\(`, flags)
}

/** `name` used as a value: an identifier occurrence not followed by `(`. */
function bareUse(name: string): RegExp {
    return new RegExp(`(?<![\\w.])${name}\\b(?!\\s*\\()`)
}

type StringFnShell = (impl: string) => {$uses: (deps: Record<string, unknown>) => unknown}

/**
 * Lower a body for a host. Returns the composition-time builder: it selects the bindings
 * the body references, builds (once per signature) the string-form `tgpu.fn`, and returns
 * the `call(...)` Expr. A `surface` host also takes the shape frame.
 *
 * Props the body calls like functions (`logo(p)`, `ramp(t)`, see wgslResources.ts) are
 * rewritten to calls of library helpers, linked into the body's fn through `$uses`.
 */
export function lowerWgsl(
    body: WgslBody,
    host: WgslHost,
    definition: WgslHostDefinition,
): (params: GpuFragmentParams, frame?: SurfaceFrame) => Expr {
    if (!/\breturn\b/.test(blankComments(body.spec.body))) {
        throw new Error('wgsl: the body must `return` a vec4f color')
    }
    const hint = paramName(body.spec.name ?? lowerFirst(definition.name) + hostSuffix(host))
    const plan = definition.inputs
    // `field.slope(p)` is not WGSL: rewrite named-output calls to plain names first.
    const calls = inputCalls(definition)
    const fixDots = (t: string): string => calls.filter((r) => r.call.includes('.')).reduce((acc, r) => {
        // `field.size` is a value: it reads through a call like the others
        if (r.by === 'size') {
            const [name, ...path] = r.call.split('.')
            return acc.includes('size') ? replaceMemberValue(acc, name!, path.join('.'), `${r.id}()`) : acc
        }
        return acc.replace(new RegExp(`(?<![\\w.])${r.call.split('.').join('\\s*\\.\\s*')}\\s*\\(`, 'g'), `${r.id}(`)
    }, t)
    const helperDecls = definition.helpers ? parseWgslDecls(fixDots(definition.helpers)) : null
    const sourceText = fixDots(body.spec.body)
    const {automatic, callables, bareOnly} = automaticBindings(host, definition, new Set(helperDecls ? [...helperDecls.fns, ...helperDecls.structs, ...helperDecls.consts].map((x) => x.name) : []))
    const explicit = explicitBindings(body.spec.inputs ?? {}, definition.props)
    const allBindings = new Map<string, Binding>()
    for (const b of automatic) allBindings.set(b.name, b)
    for (const b of explicit) allBindings.set(b.name, b)
    const code = blankComments(sourceText)
    const helperCode = helperDecls ? helperDecls.fns.map((f) => blankComments(f.body)).join('\n') : ''
    const called = callables.filter((c) => callPattern(c.name).test(code) || (helperCode && callPattern(c.name).test(helperCode)))
    const calledNames = new Set(called.map((c) => c.name))
    const automaticByName = new Map(automatic.map((b) => [b.name, b]))
    // The names the body takes from outside: a name read only where the body's own declaration
    // shadows it is the body's. A name declared at the top level is the body's everywhere: handing
    // it in as well would be a redeclaration WGSL refuses (old bodies wrote `let dt = …` before
    // `dt` was a built-in, and must keep working).
    const scope = bodyScope(sourceText)
    rejectOwnedInputs(explicit, scope)
    const libExternals = plan?.lib.length ? linkLibFns(plan.lib) : {}

    // Arrays (list lanes, gradient stop arrays) are read where they live, never passed in. WGSL
    // passes arrays by value, and a runtime index into an array parameter makes the driver copy
    // the whole array into every call: a list-heavy component ran ~6x slower on Apple GPUs, and a
    // helper reading a 16-item list crashed the Metal compiler. So the body and its helpers name
    // each array as an external, bound per layer to its uniform field (`moduleScoped`), and no
    // array is a parameter or threaded through helper calls. A name the body or a helper declares
    // itself, anywhere, keeps the parameter path: the external would rewrite its declaration too.
    const helperOwn = new Set(helperDecls ? helperDecls.fns.flatMap((f) => [...f.params.map((p) => p.name), ...localsIn(f.body)]) : [])
    const inPlace = new Set([...allBindings.values()]
        .filter((b) => b.type.startsWith('array<') && paramName(b.name) === b.name
            && !scope.declared.has(b.name) && !helperOwn.has(b.name) && !Object.hasOwn(libExternals, b.name))
        .map((b) => b.name))
    const bindingsPassed = new Map([...allBindings].filter(([name]) => !inPlace.has(name)))

    // Explicit inputs are always passed; automatic ones only when referenced (a callable-only
    // name is not bound as a value), plus the leading arguments of every prop that is called.
    const byName = new Map<string, Binding>()
    for (const b of automatic) {
        if (!scope.free.has(b.name) || scope.owned.has(b.name)) continue
        if (bareOnly.has(b.name) && calledNames.has(b.name) && !bareUse(b.name).test(code)) continue
        byName.set(b.name, b)
    }
    for (const c of called) for (const lead of c.leading) {
        if (callPattern(c.name).test(code)) byName.set(lead, automaticByName.get(lead)!)
    }
    for (const b of explicit) byName.set(b.name, b)

    const rewriteCalls = (t: string): string => {
        let out = t
        for (const c of called) out = out.replace(callPattern(c.name, 'g'), `${c.alias}(${c.leading.map(paramName).join(', ')}, `)
        return out
    }

    // Helpers: the component's own WGSL functions. Each one that reads a bound name (a prop, a
    // built-in, an input) gets it as an extra trailing parameter, threaded through every call.
    // Only the helpers the body calls hand names in (the ones they call are threaded through them).
    // `shapeFieldAt` came after `shapeAt`: a helper, struct, library function or input of that name keeps it
    const fieldAt = !calledNames.has(SHAPE_FIELD_AT) && !Object.hasOwn(libExternals, SHAPE_FIELD_AT) && ![...helperDecls?.fns ?? [], ...helperDecls?.structs ?? []].some((x) => x.name === SHAPE_FIELD_AT)
    const helpers = helperDecls ? planHelpers(helperDecls, rewriteCalls, bindingsPassed, fieldAt) : null
    const bodyCalls = callsIn(sourceText)
    const reached = helpers ? helpers.fns.filter((f) => bodyCalls.has(f.name)) : []
    let text = rewriteCalls(sourceText)
    // The bound values helpers read, by their own names (a built-in threaded under an alias still
    // needs its frame field written).
    const threaded = new Set<string>()
    if (helpers) {
        const thread = threader(scope, takenNames(code, allBindings, helperDecls))
        for (const f of reached) {
            const needs = helpers.needs.get(f.name)!
            if (needs.length === 0) continue
            const args = needs.map(thread)
            text = appendCallArgs(text, f.name, args)
            needs.forEach((n, i) => {
                const b = allBindings.get(n)!
                threaded.add(n)
                byName.set(args[i]!, args[i] === n ? b : {...b, name: args[i]!})
            })
        }
        text = inlineConsts(text, helpers.consts)
    }
    const bindings = [...byName.values()]
    // A shape material may sample its shape anywhere, `shapeAt(p)`, from the body or a helper it
    // calls. The field's inputs depend on the shape path (analytic / SVG / marched 3D), so they are
    // bound per composition below.
    const shapeHelpers = reached.filter((f) => helpers!.shapeAt.has(f.name))
    const callsShapeAt = host === 'surface' && (bodyCalls.has(SHAPE_AT) || (fieldAt && bodyCalls.has(SHAPE_FIELD_AT)) || shapeHelpers.length > 0)
    const libStructs = plan?.lib.length ? libStructSchemas(plan.lib) : new Map<string, unknown>()
    const builtinsUsed = BUILTIN_FIELDS.filter((f) => byName.has(f) || threaded.has(f))
    const recordsSelf = plan?.inputs.some((i) => i.node.kind === 'previousFrame') ?? false
    // Lowered `tgpu.fn`s, one per parameter signature and linked variant. Local to this
    // definition: another definition reusing the same body text links its own helpers.
    // Keyed by the parameter signature and linked variants, then (weakly) by the helpers and the
    // in-place arrays this layer binds, so a dropped renderer's fns are collected with it.
    const fns = new Map<string, WeakTrie>()
    // The arrays the body or a helper reads, bound in place for each composition (see `inPlace`).
    const inPlaceRead = [...inPlace].filter((n) => identifiersIn(code).has(n) || (helperCode !== '' && identifiersIn(helperCode).has(n))).map((n) => allBindings.get(n)!)
    // Where the author's code sits in a lowered fn, so a compile error names their line.
    const slot = host === 'generator' ? 'paint' : host === 'surface' ? 'surface' : 'effect'
    const helperRegions: CustomWgslRegion[] = helpers ? helpers.fns.map((f) => ({
        label: `fn ${f.name}`,
        locate: {fn: f.name},
        insertedLines: Math.max(0, helpers.bodies.get(f.name)!.split('\n').length - f.body.split('\n').length),
        block: 'helpers',
        blockLine: f.bodyLine ?? 1,
        ...(definition.helpersLine !== undefined ? {fileLine: definition.helpersLine} : {}),
    })) : []
    const sources = new WeakMap<object, CustomWgslSource>()
    const bodyLine = fileLineOf(body)
    const sourceFor = (fn: object, emitted: string): CustomWgslSource => {
        let source = sources.get(fn)
        if (!source) {
            source = {
                component: definition.name,
                fn,
                regions: [
                    {label: slot, locate: {body: emitted}, block: slot, blockLine: 1, ...(bodyLine !== undefined ? {fileLine: bodyLine} : {})},
                    ...helperRegions,
                ],
            }
            sources.set(fn, source)
        }
        return source
    }

    return (params: GpuFragmentParams, frame?: SurfaceFrame): Expr => {
        markCustomWgslUsed()
        params.noteCustomWgsl?.()
        if (builtinsUsed.length) writeBuiltins(params, definition, builtinsUsed)
        const linked: {alias: string; key: string; fn: unknown; around?: (e: Expr) => Expr}[] = called.map((c) => ({alias: c.alias, ...c.helper(params)}))
        const scoped = inPlaceRead.map((b) => [b.name, moduleScoped(b.value(params, frame), schemaFor(b.type) as d.AnyWgslData, b.name)] as const)
        let all = bindings.filter((b) => !inPlace.has(b.name))
        let bodyText = text
        let shapeArgs: Binding[] = []
        if (callsShapeAt) {
            const portable = frame?.portable
            if (!portable) throw new Error('wgsl: shapeAt(p) is only available in a shape material')
            const names = portable.args.map((_, i) => `${SHAPE_AT_ARG}${i}`)
            shapeArgs = [
                ...portable.args.map((a, i): Binding => ({name: names[i]!, type: a.type, value: () => a.value})),
                {name: SHAPE_AT_SCALE, type: 'f32', value: (p) => p.uniforms.scale},
            ]
            all = [...all, ...shapeArgs]
            bodyText = rewriteShapeAt(bodyText, shapeArgs, fieldAt)
            for (const f of shapeHelpers) bodyText = appendCallArgs(bodyText, f.name, shapeArgs.map((b) => b.name))
            linked.push({alias: SHAPE_AT_ALIAS, ...shapeAtHelper(portable, names)})
            if (fieldAt) linked.push({alias: SHAPE_FIELD_AT_ALIAS, ...shapeAtHelper(portable, names, true)})
        }
        const header = `(${all.map((b) => `${paramName(b.name)}: ${b.type}`).join(', ')}) -> vec4f`
        const signature = all.map((b) => `${b.name}:${b.type}`).join(',')
        const key = signature + linked.map((l) => `|${l.alias}=${l.key}`).join('') + scoped.map(([name]) => `|${name}@`).join('')
        let trie = fns.get(key)
        if (!trie) fns.set(key, (trie = weakTrie()))
        const fn = weakMemo(trie, [...linked.map((l) => l.fn as object), ...scoped.map(([, s]) => s.value)], () => {
            const linkScope = new Map<string, unknown>([
                ...Object.entries(libExternals),
                ...linked.map((l) => [l.alias, l.fn] as [string, unknown]),
                ...scoped.map(([name, s]) => [name, s.value] as [string, unknown]),
            ])
            const helperFns = helpers ? buildHelpers(helpers, linkScope, libStructs, shapeArgs) : {}
            const shell = (tgpu.fn as unknown as (args: unknown[], ret: unknown) => StringFnShell)(
                all.map((b) => schemaFor(b.type)),
                d.vec4f,
            )
            const made = shell(`${header} {\n${bodyText}\n}`)
            const uses = usedIn(bodyText, {
                ...Object.fromEntries(linked.map((l) => [l.alias, l.fn])),
                ...libExternals,
                ...helperFns,
                ...Object.fromEntries(scoped.map(([name, s]) => [name, s.value])),
            })
            return Object.keys(uses).length ? made.$uses(uses) : made
        })
        params.noteCustomWgsl?.(sourceFor(fn as object, bodyText))
        let color = call(fn, hint, all.map((b) => b.value(params, frame)))
        for (const l of linked) if (l.around) color = l.around(color)
        for (const [, s] of scoped) color = s.around(color)
        if (!recordsSelf) return color
        // The layer reads its own last frame: render the body to a texture, remember the
        // boundary so the history copy finds it, and show that texture.
        const tex = params.convertToTexture(color)
        selfOutput(params).key = tex.key
        return tex.sample(hostCoords(host).uv(params))
    }
}

/**
 * The externals a piece of code reads. TypeGPU links every external whose name appears in the
 * text, a comment or a local of that name included, and would pull a helper meant for another
 * stage into this one (an `fwidth` helper named in a comment of a compute body).
 */
function usedIn(code: string, externals: Record<string, unknown>, bound: readonly string[] = []): Record<string, unknown> {
    const names = readsIn(code, bound)
    return Object.fromEntries(Object.entries(externals).filter(([name]) => names.has(name)))
}

/** What a body's lowering needs from its definition. */
export interface WgslHostDefinition {
    name: string
    props: Record<string, PropConfig<unknown>>
    animatedTime?: {speed: string}
    /** The definition's planned `inputs` (textures it reads by name, library functions). */
    inputs?: InputPlan
    /** The definition's `helpers` WGSL. */
    helpers?: string | null
    /** The 1-based line of the component file the helpers' first line sits on, when known. */
    helpersLine?: number
}

/** One way a body reads an input: the call it writes, and the texture (by its plain read) behind it. */
interface InputCall {
    readonly call: string
    /** The WGSL name `call` is rewritten to: itself, or for `field.slope` one nothing else has. */
    readonly id: string
    readonly by: InputPlan['reads'][number]['by'] | TexelRead
    readonly read: InputPlan['reads'][number]
}

/** Every call a body may make on its inputs: each planned read, and `.cell`, `.size` and `.smooth`
 *  beside a sampled one, unless the input has an output of that name (the author's wins). */
function inputCalls(definition: WgslHostDefinition): InputCall[] {
    const reads = definition.inputs?.reads ?? []
    const taken = new Set(reads.map((r) => r.call))
    const calls = reads.flatMap((read): Omit<InputCall, 'id'>[] => [
        {call: read.call, by: read.by, read},
        ...(read.by === 'uv' ? TEXEL_READS.filter((k) => !taken.has(`${read.call}.${k}`)).map((k) => ({call: `${read.call}.${k}`, by: k, read})) : []),
    ])
    const names = new Set([
        ...(definition.inputs?.inputs ?? []).map((i) => i.name),
        ...(definition.inputs?.lib ?? []).map((f) => f.name),
        ...Object.keys(definition.props),
        ...identifiersIn(definition.helpers ?? ''),
    ])
    return calls.map((c) => {
        let id = c.call
        if (id.includes('.')) {
            id = id.split('.').join('__')
            while (names.has(id)) id += '_'
            names.add(id)
        }
        return {...c, id}
    })
}

// ── Helpers ─────────────────────────────────────────────────────────────────────────────

interface HelperPlan {
    fns: WgslFnDecl[]
    structs: readonly WgslStructDecl[]
    consts: readonly {name: string; value: string}[]
    /** Bound names each helper needs as extra parameters, in a stable order. */
    needs: Map<string, string[]>
    /** The parameter each need arrives as, aligned with `needs` (see `threadedName`). */
    paramNames: Map<string, string[]>
    /** Helper bodies after callable rewriting and call-site threading. */
    bodies: Map<string, string>
    bindings: Map<string, Binding>
    /** Helpers that call `shapeAt` or `shapeFieldAt`, directly or through a helper they call. */
    shapeAt: Set<string>
    /** `shapeFieldAt` is the engine's (nothing of the author's has that name). */
    fieldAt: boolean
}

/** How a block of WGSL scopes its names (see `freeIdentifierRefs`). */
interface NameScope {
    /** Names it reads from outside. */
    free: Set<string>
    /** Names it declares anywhere. */
    declared: Set<string>
    /** Names it declares at its top level, which a parameter of the same name would clash with. */
    owned: Set<string>
}

function bodyScope(text: string, params: readonly string[] = [], topLevel: string = text): NameScope {
    return {free: freeIdentifiersIn(text, params), declared: localsIn(text), owned: topLevelLocalsIn(topLevel)}
}

/**
 * How one function hands bound values on to the helpers it calls: each value under its own name
 * when the function never declares that name (every call then sees the outer value), else under
 * a fresh `_hp_<name>` that nothing in the function spells (a local declared anywhere may shadow
 * the value at some call, even in an inner block). The same value always gets the same name.
 * `taken` is every name the function can see (see `takenNames`); fresh names are added to it.
 */
function threader(scope: NameScope, taken: Set<string>): (name: string) => string {
    const chosen = new Map<string, string>()
    return (name) => {
        if (!scope.owned.has(name) && !scope.declared.has(name)) return name
        let fresh = chosen.get(name)
        if (!fresh) {
            fresh = `_hp_${name}`
            for (let k = 1; taken.has(fresh); k++) fresh = `_hp_${name}_${k}`
            taken.add(fresh)
            chosen.set(name, fresh)
        }
        return fresh
    }
}

/**
 * The names a generated parameter must not reuse in a function: every identifier in its code, the
 * bound values (any of which may become a parameter beside it), and the helper declarations it
 * may call or name.
 */
function takenNames(code: string, bindings: ReadonlyMap<string, Binding>, decls: WgslDecls | null, params: readonly string[] = []): Set<string> {
    return new Set([
        ...identifiersIn(code), ...bindings.keys(), ...params,
        ...(decls ? [...decls.fns, ...decls.structs, ...decls.consts].map((x) => x.name) : []),
    ])
}

/** An explicit input is always a parameter, which a top-level local of the same name would redeclare. */
function rejectOwnedInputs(explicit: readonly Binding[], scope: NameScope): void {
    for (const b of explicit) {
        if (scope.owned.has(b.name)) {
            throw new Error(`wgsl: input '${b.name}' is also declared by the body (let/var/const ${b.name}); rename one of them`)
        }
    }
}

function planHelpers(decls: WgslDecls, rewriteCalls: (t: string) => string, bindings: Map<string, Binding>, fieldAt = false): HelperPlan {
    const fns = orderFns(decls.fns)
    const names = new Set(fns.map((f) => f.name))
    for (const f of fns) {
        if (bindings.has(f.name)) throw new Error(`helpers: fn ${f.name} has the same name as a prop or built-in; rename it`)
    }
    const rewritten = new Map(fns.map((f) => [f.name, rewriteCalls(f.body)]))
    // A helper's own names (parameters and locals in scope) shadow a built-in or prop of the same
    // name, so they never make it a parameter (`var uv` inside a helper is its own uv). The body
    // text keeps its outer braces; its top level is inside them.
    // A parameter is owned like a top-level local: a threaded name can't reuse it.
    const scopes = new Map(fns.map((f) => {
        const body = rewritten.get(f.name)!
        const params = f.params.map((p) => p.name)
        const scope = bodyScope(body, params, body.slice(1, -1))
        for (const p of params) scope.owned.add(p)
        return [f.name, {...scope, calls: callsIn(body)}]
    }))
    // A helper that calls another inherits what the callee needs (fns are ordered callee-first).
    const needs = new Map<string, string[]>()
    const shapeAt = new Set<string>()
    for (const f of fns) {
        const scope = scopes.get(f.name)!
        const set = new Set([...scope.free].filter((id) => bindings.has(id) && !scope.owned.has(id)))
        if (scope.calls.has(SHAPE_AT) || (fieldAt && scope.calls.has(SHAPE_FIELD_AT))) shapeAt.add(f.name)
        for (const callee of scope.calls) {
            if (!names.has(callee) || callee === f.name) continue
            for (const n of needs.get(callee) ?? []) set.add(n)
            if (shapeAt.has(callee)) shapeAt.add(f.name)
        }
        needs.set(f.name, [...set].sort())
    }
    const paramNames = new Map(fns.map((f) => {
        const scope = scopes.get(f.name)!
        const thread = threader(scope, takenNames(rewritten.get(f.name)!, bindings, decls, f.params.map((p) => p.name)))
        return [f.name, needs.get(f.name)!.map(thread)]
    }))
    const bodies = new Map<string, string>()
    for (const f of fns) {
        const own = needs.get(f.name)!
        const ownParams = paramNames.get(f.name)!
        const scope = scopes.get(f.name)!
        let b = rewritten.get(f.name)!
        for (const g of fns) {
            if (g !== f) b = appendCallArgs(b, g.name, needs.get(g.name)!.map((n) => ownParams[own.indexOf(n)]!))
        }
        // A value that arrives under a fresh name but is also read by its own name (outside the
        // block that redeclares it) is bound to that name first.
        const prelude = own
            .map((n, i) => (ownParams[i] !== n && scope.free.has(n) && !scope.owned.has(n) ? `let ${n} = ${ownParams[i]};` : ''))
            .filter(Boolean)
        if (prelude.length) b = `{\n  ${prelude.join('\n  ')}${b.slice(1)}`
        bodies.set(f.name, b)
    }
    return {fns, structs: decls.structs, consts: decls.consts, needs, paramNames, bodies, bindings, shapeAt, fieldAt}
}

function buildHelpers(plan: HelperPlan, scope: Map<string, unknown>, libStructs: Map<string, unknown>, shapeArgs: readonly Binding[] = []): Record<string, unknown> {
    const structs = structSchemas(plan.structs, libStructs)
    const out: Record<string, unknown> = {}
    for (const [name, schema] of structs) if (!libStructs.has(name)) out[name] = schema
    const local = new Map(scope)
    for (const [name, schema] of structs) local.set(name, schema)
    for (const fn of plan.fns) {
        const paramNames = plan.paramNames.get(fn.name)!
        const extra = plan.needs.get(fn.name)!.map((n, i) => {
            const b = plan.bindings.get(n)!
            return {name: paramName(paramNames[i]!), type: b.type, schema: schemaFor(b.type)}
        })
        let body = plan.bodies.get(fn.name)!
        // A helper that samples the shape takes the field's inputs as trailing parameters too, and
        // hands them on to the helpers it calls that sample it.
        if (shapeArgs.length && plan.shapeAt.has(fn.name)) {
            extra.push(...shapeArgs.map((b) => ({name: b.name, type: b.type, schema: schemaFor(b.type)})))
            body = rewriteShapeAt(body, shapeArgs, plan.fieldAt)
            for (const g of plan.fns) {
                if (g !== fn && plan.shapeAt.has(g.name)) body = appendCallArgs(body, g.name, shapeArgs.map((b) => b.name))
            }
        }
        // The planned body (calls rewritten, built-ins appended) with the helper consts inlined:
        // stringFn's own inlining applies to the raw body, which this replaces.
        const bound = [...fn.params.map((p) => p.name), ...extra.map((e) => e.name)]
        const inlined = inlineConsts(body, plan.consts, bound)
        const made = stringFn(fn, plan.consts, structs, new Map(Object.entries(usedIn(inlined, Object.fromEntries(local), bound))), extra, () => inlined)
        local.set(fn.name, made)
        out[fn.name] = made
    }
    return out
}

/** `shapeAt(` and `shapeFieldAt(` rewritten to the per-shape-path helpers, the field's inputs passed ahead of `p`. */
function rewriteShapeAt(text: string, shapeArgs: readonly Binding[], fieldAt: boolean): string {
    const args = shapeArgs.map((b) => b.name).join(', ')
    const out = text.replace(callPattern(SHAPE_AT, 'g'), `${SHAPE_AT_ALIAS}(${args}, `)
    return fieldAt ? out.replace(callPattern(SHAPE_FIELD_AT, 'g'), `${SHAPE_FIELD_AT_ALIAS}(${args}, `) : out
}

// ── Built-ins backed by per-frame fields ─────────────────────────────────────────────────

/** Built-in names a body reads from fields the renderer writes each frame. */
export const BUILTIN_FIELDS = ['dt', 'frame', 'pointerVelocity', 'pointerDown', 'idle', 'pointerOver', 'pointerPresence'] as const
const BUILTIN_TYPES: Record<(typeof BUILTIN_FIELDS)[number], WgslType> = {dt: 'f32', frame: 'f32', pointerVelocity: 'vec2f', pointerDown: 'f32', idle: 'f32', pointerOver: 'f32', pointerPresence: 'f32'}

/** The extra uniform field a built-in is stored in. */
export function builtinField(name: string): string {
    return `_b_${name}`
}

/** The extra fields a definition needs for the built-ins its WGSL reads. */
export function builtinExtraFields(names: readonly string[]): Record<string, {schema: unknown; initial: number | number[]}> {
    const out: Record<string, {schema: unknown; initial: number | number[]}> = {}
    for (const n of names) {
        const type = BUILTIN_TYPES[n as (typeof BUILTIN_FIELDS)[number]]
        if (!type) continue
        out[builtinField(n)] = type === 'vec2f' ? {schema: d.vec2f, initial: [0, 0]} : {schema: d.f32, initial: 0}
    }
    return out
}

const builtinWriters = new WeakSet<object>()
function writeBuiltins(params: GpuFragmentParams, definition: WgslHostDefinition, names: readonly string[]): void {
    if (builtinWriters.has(params)) return
    builtinWriters.add(params)
    const tracker = frameTracker(params, !!definition.animatedTime)
    params.onBeforeRender(() => {
        const v = tracker.values
        for (const n of names) {
            const value = n === 'pointerVelocity' ? v.pointerVelocity : v[n as 'dt' | 'frame' | 'pointerDown' | 'idle' | 'pointerOver' | 'pointerPresence']
            params.setExtraField(builtinField(n), value as number | number[])
        }
    })
}

/** The body's call for the shape field anywhere, and the names its lowering reserves. */
const SHAPE_AT = 'shapeAt'
const SHAPE_AT_ALIAS = '_shapeAtFn'
/** The whole field there: `.x` the distance in `shapeUV` units, `.w` the depth, as `shapeField` has them. */
const SHAPE_FIELD_AT = 'shapeFieldAt'
const SHAPE_FIELD_AT_ALIAS = '_shapeFieldAtFn'
const SHAPE_AT_ARG = '_shapeArg'
const SHAPE_AT_SCALE = '_shapeScale'

/** One `shapeAt` helper per shape path: `(…field inputs, scale, p) -> f32`, the distance at `p` in
 *  `shape` units; with `whole`, `shapeFieldAt`'s: the same inputs, the field's `vec4f`. */
const shapeAtHelpers = new Map<string, unknown>()
function shapeAtHelper(portable: PortableFieldSampler, names: string[], whole = false): {key: string; fn: unknown} {
    const key = `${whole ? 'shapeFieldAt' : 'shapeAt'}:${portable.key}`
    let fn = shapeAtHelpers.get(key)
    if (!fn) {
        const shell = (tgpu.fn as unknown as (args: unknown[], ret: unknown) => StringFnShell)(
            [...portable.args.map((a) => schemaFor(a.type)), d.f32, d.vec2f],
            whole ? d.vec4f : d.f32,
        )
        const paramsText = [...portable.args.map((a, i) => `${names[i]}: ${a.type}`), `${SHAPE_AT_SCALE}: f32`, 'p: vec2f'].join(', ')
        const made = shell(whole
            ? `(${paramsText}) -> vec4f {\n  return ${portable.sample(names, 'p')};\n}`
            : `(${paramsText}) -> f32 {\n  return ${portable.sample(names, 'p')}.x / ${SHAPE_AT_SCALE};\n}`)
        fn = Object.keys(portable.uses).length ? made.$uses(portable.uses) : made
        shapeAtHelpers.set(key, fn)
    }
    return {key, fn}
}

function lowerFirst(name: string): string {
    return name ? name[0].toLowerCase() + name.slice(1) : 'custom'
}

function hostSuffix(host: WgslHost): string {
    return host === 'generator' ? 'Paint' : host === 'surface' ? 'Surface' : 'Filter'
}

/** How the body's `uv` and `viewport` read in a host: a generator follows a parent distortion. */
function hostCoords(host: WgslHost): HostCoords {
    const generator = host === 'generator'
    return {
        uv: (p) => (generator ? (p.uvContext ?? p.ctx.uv) : p.ctx.uv),
        viewport: (p) => (generator ? (p.effectiveViewportSize ?? p.ctx.viewportSize) : p.ctx.viewportSize),
    }
}

/** The shape's screen-aligned slope at this pixel (see the `shapeSlope` binding), hoisted once. */
const surfaceSlopes = new WeakMap<SurfaceFrame, Expr>()
function shapeSlopeAt(p: GpuFragmentParams, frame: SurfaceFrame | undefined): Expr {
    if (!frame?.sdfUV) throw new Error('wgsl: shapeSlope is only available in a surface body')
    let slope = surfaceSlopes.get(frame)
    if (!slope) {
        const at = frame.sdfUV
        const eps = 0.002
        const tap = (dx: number, dy: number): Expr =>
            frame.gradSampler(new Expr((ctx) => `(${at._emit(ctx)} + vec2f(${dx}, ${dy}))`)).member('x')
        const raw = new Expr((ctx) =>
            `(vec2f(${tap(eps, 0)._emit(ctx)} - ${tap(-eps, 0)._emit(ctx)}, ${tap(0, eps)._emit(ctx)} - ${tap(0, -eps)._emit(ctx)}) / ${2 * eps})`)
        slope = asLocal(screenAligned(p, raw), 'shapeSlope')
        surfaceSlopes.set(frame, slope)
    }
    return slope
}

/** A slope measured across the shape's own square, turned by the shape's rotation to match the canvas. */
function screenAligned(p: GpuFragmentParams, slope: Expr): Expr {
    const rot = p.uniforms.rotation
    if (!rot) return slope
    return new Expr((ctx) => {
        const r = `radians(${rot._emit(ctx)})`
        const v = slope._emit(ctx)
        return `vec2f(cos(${r}) * ${v}.x - sin(${r}) * ${v}.y, sin(${r}) * ${v}.x + cos(${r}) * ${v}.y)`
    })
}

/** How fast `shapeDepth` changes across the canvas at this pixel; zero on a flat shape, whose depth is constant. */
const surfaceDepthSlopes = new WeakMap<SurfaceFrame, Expr>()
function shapeDepthSlopeAt(p: GpuFragmentParams, frame: SurfaceFrame | undefined): Expr {
    if (!frame?.sdfUV) throw new Error('wgsl: shapeDepthSlope is only available in a surface body')
    if (!frame.depthSlope) return expr('vec2f(0.0)')
    let slope = surfaceDepthSlopes.get(frame)
    if (!slope) {
        slope = asLocal(screenAligned(p, asLocal(frame.depthSlope(frame.sdfUV), 'depthSlope')), 'shapeDepthSlope')
        surfaceDepthSlopes.set(frame, slope)
    }
    return slope
}

/** The field sample at this pixel, hoisted once per frame (several names read it). */
const surfaceSamples = new WeakMap<SurfaceFrame, Expr>()
function surf0(frame: SurfaceFrame | undefined): Expr {
    if (!frame?.surf0) throw new Error('wgsl: shape values are only available in a surface body')
    let local = surfaceSamples.get(frame)
    if (!local) surfaceSamples.set(frame, (local = asLocal(frame.surf0, 'surf0')))
    return local
}

/** An input's texture this composition, or an empty placeholder when its compute did not run (no GPU). */
function inputTexture(params: GpuFragmentParams, key: string): KitTexture {
    const tex = params.computeOutputs?.[key] as KitTexture | undefined
    if (tex) return tex
    return placeholderFor(params, key)
}
const placeholders = new WeakMap<object, Map<string, KitTexture>>()
function placeholderFor(params: GpuFragmentParams, key: string): KitTexture {
    let m = placeholders.get(params)
    if (!m) placeholders.set(params, (m = new Map()))
    let t = m.get(key)
    if (!t) m.set(key, (t = params.registerMediaTexture(() => null)))
    return t
}

let indexHelper: unknown = null
/** `name(i)` for a slot list (events): texel i of row 0, unfiltered. */
function inputIndexHelper(): {key: string; fn: unknown} {
    if (!indexHelper) {
        const shell = (tgpu.fn as unknown as (args: unknown[], ret: unknown) => StringFnShell)([d.texture2d(d.f32), d.sampler(), d.i32], d.vec4f)
        indexHelper = shell(`(tex: texture_2d<f32>, samp: sampler, i: i32) -> vec4f {
  return textureLoad(tex, vec2i(clamp(i, 0, i32(textureDimensions(tex).x) - 1), 0), 0);
}`).$uses({})
    }
    return {key: 'input:index', fn: indexHelper}
}

let texelHelper: unknown = null
/** `name.out(p)` for an output read texel-exact: the one texel under `p`, never blended (a nearest
 *  point or an index must not mix with its neighbour's). */
function inputTexelHelper(): {key: string; fn: unknown} {
    if (!texelHelper) {
        const shell = (tgpu.fn as unknown as (args: unknown[], ret: unknown) => StringFnShell)([d.texture2d(d.f32), d.sampler(), d.vec2f], d.vec4f)
        texelHelper = shell(`(t: texture_2d<f32>, samp: sampler, p: vec2f) -> vec4f {
  let size = vec2i(textureDimensions(t));
  return textureLoad(t, clamp(vec2i(floor(p * vec2f(size))), vec2i(0), size - vec2i(1)), 0);
}`).$uses({})
    }
    return {key: 'input:texel', fn: texelHelper}
}

let exactHelper: unknown = null
/** `name(p)` for a 32-bit input (a full-precision grid): four exact texels blended by hand, since
 *  a filtering sampler on a float32 texture is not available on every GPU. */
function inputExactHelper(): {key: string; fn: unknown} {
    if (!exactHelper) {
        const shell = (tgpu.fn as unknown as (args: unknown[], ret: unknown) => StringFnShell)([d.texture2d(d.f32), d.sampler(), d.vec2f], d.vec4f)
        exactHelper = shell(`(t: texture_2d<f32>, samp: sampler, p: vec2f) -> vec4f {
  let size = vec2i(textureDimensions(t));
  let q = p * vec2f(size) - 0.5;
  let i = vec2i(floor(q));
  let f = q - floor(q);
  let m = size - vec2i(1);
  let a = textureLoad(t, clamp(i, vec2i(0), m), 0);
  let b = textureLoad(t, clamp(i + vec2i(1, 0), vec2i(0), m), 0);
  let c = textureLoad(t, clamp(i + vec2i(0, 1), vec2i(0), m), 0);
  let e = textureLoad(t, clamp(i + vec2i(1, 1), vec2i(0), m), 0);
  return mix(mix(a, b, f.x), mix(c, e, f.x), f.y);
}`).$uses({})
    }
    return {key: 'input:exact', fn: exactHelper}
}

const inputSampleHelpers = new Map<string, unknown>()
/** `name(p)` for an input: a sample at `p`, straight alpha. */
function inputSampleHelper(premultiplied: boolean): {key: string; fn: unknown} {
    const key = premultiplied ? 'input:pm' : 'input'
    let fn = inputSampleHelpers.get(key)
    if (!fn) {
        const shell = (tgpu.fn as unknown as (args: unknown[], ret: unknown) => StringFnShell)([d.texture2d(d.f32), d.sampler(), d.vec2f], d.vec4f)
        fn = shell(premultiplied
            ? `(tex: texture_2d<f32>, samp: sampler, p: vec2f) -> vec4f {
  let c = textureSampleLevel(tex, samp, p, 0.0);
  return select(vec4f(c.rgb / c.a, c.a), vec4f(0.0), c.a <= 0.0001);
}`
            : `(tex: texture_2d<f32>, samp: sampler, p: vec2f) -> vec4f {
  return textureSampleLevel(tex, samp, p, 0.0);
}`).$uses({})
        inputSampleHelpers.set(key, fn)
    }
    return {key, fn}
}

const texelReadHelpers = new Map<string, unknown>()
/** `name.cell(c)`, `name.size` and `name.smooth(p)` for an input (see inputs/texelReads.ts). */
function inputTexelReadHelper(kind: TexelRead, premultiplied: boolean, unfilterable: boolean): {key: string; fn: unknown} {
    const key = `input:${kind}${premultiplied ? ':pm' : ''}${unfilterable ? ':exact' : ''}`
    let fn = texelReadHelpers.get(key)
    if (!fn) {
        const {params, ret, body} = texelReadWgsl(kind, {premultiplied, unfilterable, bilinear: 'texelBlend'})
        const args = [d.texture2d(d.f32), d.sampler(), ...(kind === 'size' ? [] : [kind === 'cell' ? d.vec2i : d.vec2f])]
        const shell = (tgpu.fn as unknown as (args: unknown[], ret: unknown) => StringFnShell)(args, kind === 'size' ? d.vec2f : d.vec4f)
        // The 32-bit blend takes the sampler it doesn't use, like every read of an input
        const text = unfilterable ? body.replaceAll('texelBlend(t, ', 'texelBlend(t, samp, ') : body
        fn = shell(`(${params}) -> ${ret} {\n${text}\n}`).$uses(unfilterable && kind === 'smooth' ? {texelBlend: inputExactHelper().fn} : {})
        texelReadHelpers.set(key, fn)
    }
    return {key, fn}
}

function automaticBindings(
    host: WgslHost,
    definition: WgslHostDefinition,
    helperNames: ReadonlySet<string> = new Set(),
): {automatic: Binding[]; callables: ResourceCallable[]; bareOnly: Set<string>} {
    const out: Binding[] = []
    const callables: ResourceCallable[] = []
    const bareOnly = new Set<string>()
    const coords = hostCoords(host)
    out.push({name: 'uv', type: 'vec2f', value: coords.uv})
    out.push({
        name: 'time',
        type: 'f32',
        value: (p) => (definition.animatedTime ? animatedTime(p) : p.ctx.time),
    })
    out.push({name: 'aspect', type: 'f32', value: (p) => p.ctx.aspect})
    out.push({name: 'viewport', type: 'vec2f', value: coords.viewport})
    out.push({name: 'pointer', type: 'vec2f', value: (p) => p.ctx.pointer})
    for (const name of BUILTIN_FIELDS) {
        out.push({
            name,
            type: BUILTIN_TYPES[name],
            value: (p) => {
                const accessor = p.uniforms[builtinField(name)]
                if (!accessor) throw new Error(`wgsl: '${name}' needs its frame field; define the shader with defineShader`)
                return accessor
            },
        })
    }
    const calls = inputCalls(definition)
    const textureOf = new Map(calls.filter((c) => c.call === c.read.call).map((c) => [c.read, `_inTex_${c.id}`]))
    for (const [read, name] of textureOf) {
        out.push({
            name,
            type: 'texture_2d<f32>',
            value: (p) => inputTexture(p, read.key).accessor(),
        })
    }
    for (const {id, by, read} of calls) {
        callables.push({
            name: id,
            alias: `_inRead_${id}`,
            leading: [textureOf.get(read)!, '_inSamp'],
            helper: (p) => {
                if (by === 'index') return inputIndexHelper()
                if (by === 'texel') return inputTexelHelper()
                const premultiplied = premultipliedKeys(p).has(read.key)
                if (by !== 'uv') return inputTexelReadHelper(by, premultiplied, !!read.unfilterable)
                return read.unfilterable ? inputExactHelper() : inputSampleHelper(premultiplied)
            },
        })
    }
    if (definition.inputs?.reads.length) out.push({name: '_inSamp', type: 'sampler', value: () => expr('samp.$.linearClamp')})
    if (host === 'pointwise') {
        // When an input reads the child too (`blur(child)`), the layers beneath are already
        // rendered to a texture for it: read `child` back from there (the composer shares one
        // texture per child) instead of evaluating every layer beneath a second time inline.
        const childFromTexture = !!definition.inputs?.readsChild
        out.push({
            name: 'child',
            type: 'vec4f',
            value: (p) => {
                const node = (p as FilterParams).childNode
                return childFromTexture && node ? p.convertToTexture(node).sample(p.ctx.uv) : node
            },
        })
    }
    if (host === 'gather') {
        out.push({name: 'childTexture', type: 'texture_2d<f32>', value: (p) => (p as RttFilterParams).texture.accessor()})
        // `samp.$.<name>` is the composer's raw sampler accessor; the entry builder scans the
        // emitted call site for it and binds the shared sampler layout to this pass.
        out.push({name: 'childSampler', type: 'sampler', value: () => expr('samp.$.linearClamp')})
        // `child` stays available in a gather filter: the pixel beneath at this uv, straight
        // alpha (a body that samples neighbours usually still wants the pixel itself).
        out.push({name: 'child', type: 'vec4f', value: (p) => sampleStraight((p as RttFilterParams).texture, p.ctx.uv)})
    }
    if (host === 'surface') {
        // The shape's field at this pixel: `.x` the signed distance (negative inside, scaled
        // with the shape like the library's materials), `.w` the depth of a 3D shape.
        const shapeDistance = (p: GpuFragmentParams, frame?: SurfaceFrame): Expr =>
            new Expr((ctx) => `(${surf0(frame).member('x')._emit(ctx)} / ${p.uniforms.scale._emit(ctx)})`)
        out.push({name: 'shapeDistance', type: 'f32', value: shapeDistance})
        // `shape` is the earlier name of `shapeDistance`, kept so saved components still bind.
        out.push({name: 'shape', type: 'f32', value: shapeDistance})
        // Which way the distance grows, screen-aligned: a centred difference of the field across
        // the shape's own square, rotated by the shape's rotation. Normalize it for a normal.
        out.push({name: 'shapeSlope', type: 'vec2f', value: (p, frame) => shapeSlopeAt(p, frame)})
        out.push({name: 'shapeDepth', type: 'f32', value: (_p, frame) => surf0(frame).member('w')})
        out.push({name: 'shapeField', type: 'vec4f', value: (_p, frame) => surf0(frame)})
        out.push({name: 'shapeUV', type: 'vec2f', value: (_p, frame) => frame!.sdfUV!})
        // Later built-ins give way to anything of the author's already called that
        const free = (name: string) => !Object.hasOwn(definition.props, name) && !helperNames.has(name)
        if (free('shapeDepthSlope')) out.push({name: 'shapeDepthSlope', type: 'vec2f', value: (p, frame) => shapeDepthSlopeAt(p, frame)})
        if (free('shapeIs3D')) out.push({name: 'shapeIs3D', type: 'f32', value: (_p, frame) => floatE(frame?.volumetric ? 1 : 0)})
        // The layer inside, when the material shades it (premultiplied in the texture; `child` straight).
        out.push({name: 'childTexture', type: 'texture_2d<f32>', value: (_p, frame) => frame!.childTexture!.accessor()})
        out.push({name: 'childSampler', type: 'sampler', value: () => expr('samp.$.linearClamp')})
        out.push({name: 'child', type: 'vec4f', value: (p, frame) => sampleStraight(frame!.childTexture!, p.ctx.uv)})
    }
    for (const [name, config] of Object.entries(definition.props)) {
        if (CTX_TYPES[name] || RESERVED.has(name)) continue
        if (isResourceProp(config)) {
            const plan = resourcePlan(name, config, definition.props, coords)
            if (!plan) continue
            out.push(...plan.bindings)
            callables.push(...plan.callables)
            for (const bare of plan.bareValues) bareOnly.add(bare)
            continue
        }
        const type = wgslTypeForProp(config)
        if (!type) continue
        // A position prop is STORED as `(x, 1 - y)` for the kit's words (the double-flip
        // convention). The body gets it back in `uv` space — authored y, 0 at the top — so
        // `distance(uv, center)` means what it says.
        const isPosition = config.transform === (transformPosition as unknown)
        out.push({
            name,
            type,
            value: (p) => {
                const accessor = p.uniforms[name]
                if (!accessor) throw new Error(`wgsl: prop '${name}' has no GPU uniform (is it CPU-only?)`)
                return isPosition ? new Expr((ctx) => `vec2f(${accessor.member('x')._emit(ctx)}, 1.0 - ${accessor.member('y')._emit(ctx)})`) : accessor
            },
        })
    }
    return {automatic: out, callables, bareOnly}
}

function explicitBindings(inputs: Record<string, WgslInput>, props: Record<string, PropConfig<unknown>>): Binding[] {
    const out: Binding[] = []
    for (const [name, input] of Object.entries(inputs)) {
        const typed = isTypedInput(input)
        const spec = inputSpec(input)
        const inferred = inferArgType(spec, props)
        const type = typed ? input.type : inferred
        // A declared type may only restate what the source IS: a prop's packed type, a context
        // value's type, f32 for a literal or a scalar graph. Anything else would emit a call
        // whose argument and parameter disagree — a WGSL error naming neither.
        if (typed && type !== inferred) {
            throw new Error(`wgsl: input '${name}' is declared ${type} but its source is ${inferred}`)
        }
        out.push({
            name,
            type,
            value: (p) => (typeof spec === 'number' ? floatE(spec) : resolveArgIn(spec, p)),
        })
    }
    return out
}

function isTypedInput(input: WgslInput): input is {readonly value: ArgSpec; readonly type: WgslType} {
    return input !== null && typeof input === 'object' && 'value' in (input as object) && 'type' in (input as object)
}

/** The value an input binds, without its declared type. */
function inputSpec(input: WgslInput): ArgSpec {
    return isTypedInput(input) ? input.value : input
}

function inferArgType(spec: ArgSpec, props: Record<string, PropConfig<unknown>>): WgslType {
    if (typeof spec === 'number' || spec instanceof Scalar) return 'f32'
    if (spec.kind === 'ctx') return CTX_TYPES[spec.name] ?? 'f32'
    if (spec.kind === 'prop') {
        const config = props[spec.name]
        if (!config) throw new Error(`wgsl: input binds unknown prop '${spec.name}'`)
        const type = wgslTypeForProp(config)
        if (!type) throw new Error(`wgsl: prop '${spec.name}' is CPU-only and cannot be bound as a WGSL parameter`)
        return type
    }
    return 'f32'
}

// ── Scalar-slot bodies: a shape's distance, a warp's coordinate ─────────────────────────

/**
 * Lower a body that is a plain function of fixed arguments (a `shape:` body of `p`, a `map:` body
 * of `uv`) to a call builder. Props, `time`, `aspect`, library functions and helpers bind by name,
 * like a pixel body; inputs and the child do not (these bodies run inside the engine's own shape
 * and warp passes).
 */
export function lowerWgslFunction(
    body: WgslBody,
    definition: WgslHostDefinition,
    shape: {name: string; args: readonly {name: string; type: WgslType}[]; ret: 'f32' | 'vec2f'},
): (args: readonly Expr[], value: (name: string) => Expr | null) => Expr {
    if (!/\breturn\b/.test(blankComments(body.spec.body))) {
        throw new Error(`wgsl: the ${shape.name} body must return a ${shape.ret}`)
    }
    const argNames = new Set(shape.args.map((a) => a.name))
    const bindable = new Map<string, Binding>()
    for (const [name, config] of Object.entries(definition.props)) {
        if (argNames.has(name)) continue
        // The body's `time` and `aspect` are the layer's: a prop of that name could never be read.
        if (name === 'time' || name === 'aspect') {
            throw new Error(`wgsl: prop '${name}' has the name of a value the ${shape.name} body is given (the layer's ${name}); rename the prop`)
        }
        const type = wgslTypeForProp(config)
        if (!type) continue
        bindable.set(name, {name, type, value: () => {
            throw new Error('unreachable')
        }})
    }
    if (!argNames.has('time')) bindable.set('time', {name: 'time', type: 'f32', value: () => expr('0.0')})
    if (!argNames.has('aspect')) bindable.set('aspect', {name: 'aspect', type: 'f32', value: () => expr('1.0')})
    // Explicit inputs: bound whether or not the body reads them, like a pixel body's. These bodies
    // run inside the engine's shape and warp passes, so an input resolves through the same reader
    // as a prop: a number, a prop, or `ctx.time` / `ctx.aspect`.
    const explicitValues = new Map<string, (value: (name: string) => Expr | null) => Expr | null>()
    for (const b of explicitBindings(body.spec.inputs ?? {}, definition.props)) {
        if (argNames.has(b.name)) throw new Error(`wgsl: input '${b.name}' has the name of the ${shape.name} body's own argument`)
        const spec = inputSpec(body.spec.inputs![b.name]!)
        if (typeof spec === 'number') explicitValues.set(b.name, () => floatE(spec))
        else if (!(spec instanceof Scalar) && spec.kind === 'prop') explicitValues.set(b.name, (value) => value(spec.name))
        else if (!(spec instanceof Scalar) && spec.kind === 'ctx' && (spec.name === 'time' || spec.name === 'aspect')) explicitValues.set(b.name, (value) => value(spec.name))
        else throw new Error(`wgsl: input '${b.name}' of a ${shape.name} body must be a number, a prop, ctx.time or ctx.aspect`)
        bindable.set(b.name, b)
    }
    const helperDecls = definition.helpers ? parseWgslDecls(definition.helpers) : null
    const helpers = helperDecls ? planHelpers(helperDecls, (t) => t, bindable) : null
    let text = body.spec.body
    // Bind what the body reads from outside: a local of the same name is the body's own.
    const scope = bodyScope(text, [...argNames])
    rejectOwnedInputs([...explicitValues.keys()].map((n) => bindable.get(n)!), scope)
    const used = new Set([...scope.free].filter((id) => bindable.has(id) && !scope.owned.has(id)))
    for (const name of explicitValues.keys()) used.add(name)
    // A threaded parameter under a fresh name carries the value of `<name>`.
    const sourceOf = new Map<string, string>()
    if (helpers) {
        const bodyCalls = callsIn(text)
        const thread = threader(scope, takenNames(text, bindable, helperDecls, [...argNames]))
        for (const f of helpers.fns) {
            const needs = helpers.needs.get(f.name)!
            if (needs.length === 0 || !bodyCalls.has(f.name)) continue
            const args = needs.map(thread)
            text = appendCallArgs(text, f.name, args)
            needs.forEach((n, i) => {
                used.add(args[i]!)
                if (args[i] === n) return
                bindable.set(args[i]!, {...bindable.get(n)!, name: args[i]!})
                sourceOf.set(args[i]!, n)
            })
        }
        text = inlineConsts(text, helpers.consts, argNames)
    }
    const bound = [...used].sort()
    const lib = definition.inputs?.lib ?? []
    const libExternals = lib.length ? linkLibFns(lib) : {}
    const libStructs = lib.length ? libStructSchemas(lib) : new Map<string, unknown>()
    const params = [...shape.args, ...bound.map((n) => ({name: n, type: bindable.get(n)!.type}))]
    let fn: unknown = null
    const make = () => {
        const helperFns = helpers ? buildHelpers(helpers, new Map(Object.entries(libExternals)), libStructs) : {}
        const ret = shape.ret === 'f32' ? d.f32 : d.vec2f
        const made = (tgpu.fn as unknown as (a: unknown[], r: unknown) => StringFnShell)(params.map((p) => schemaFor(p.type)), ret)(
            `(${params.map((p) => `${paramName(p.name)}: ${p.type}`).join(', ')}) -> ${shape.ret} {\n${text}\n}`)
        const uses = usedIn(text, {...libExternals, ...helperFns})
        return Object.keys(uses).length ? made.$uses(uses) : made
    }
    const hint = paramName(lowerFirst(definition.name) + (shape.ret === 'f32' ? 'Distance' : 'Map'))
    return (args, value) => {
        markCustomWgslUsed()
        fn ??= make()
        const values = bound.map((n) => {
            const source = sourceOf.get(n) ?? n
            const v = explicitValues.get(source)?.(value) ?? value(source)
            if (!v) throw new Error(`wgsl: '${source}' cannot be read in a ${shape.name} body`)
            return v
        })
        return call(fn, hint, [...args, ...values])
    }
}
