/**
 * Raw compute modules: the WGSL an input runs on the GPU (an agent's kernel, a pass, a
 * simulation step), assembled with everything a body may name: the frame values, the
 * component's props, the library functions it listed, its helpers, and the textures of the
 * other inputs. The engine owns the bind groups, workgroup sizes, bounds checks and dispatch.
 */
// Maintainer notes. These modules bypass TypeGPU on purpose: the code is runtime WGSL text, and
// raw `device.createComputePipelineAsync` with an explicit layout keeps it simple and lets a
// compile error point at the author's line. Each module binds group 0 as: 0 frame uniform, 1 props
// uniform, 2 linear-clamp sampler, then its own resources from 3. Bare names in the author's code
// (`time`, `pointer`, a prop) are rewritten to their uniform fields; calls to inputs (`soft(p)`,
// `field.slope(p)`) to generated sample helpers. Dispatch is an inline compute step that encodes
// its own pass: onto the frame's shared encoder once it has proven itself (frameEncoder.ts keeps
// it in sequence with every other step and queue write), in its own error scope and submit
// while it is still being validated.
import type {GpuFragmentParams} from '../../gpu/contract'
import {trackInputPipeline, type ComputeStep} from '../../gpu/compute'
import {deviceErrorEpoch, frameBatchEncoder, noteBatchRead} from '../../gpu/frameEncoder'
import {rawTimestampWrites} from '../../gpu/gpuTimer'
import {writeBufferDirect} from '../../gpu/queueWrites'
import type {PropConfig} from '../../types'
import {authorError} from '../../gpu/support'
import {listCountName, listFieldLane, listFieldName, listPropTransform, listSpecOf, type ResolvedListItem} from '../../utilities/listProps'
import {transformPosition} from '../../utilities/transformations'
import {wgslTypeForProp} from '../wgsl'
import {isResourceProp, resourcePlan, type HostCoords} from '../wgslResources'
import {libSource, type WgslLibFn} from '../wgslLibrary'
import {appendCallArgs, blankComments, identifiersIn, parseWgslDecls, readsIn, replaceFreeIdentifiersInCode, replaceMemberValue} from '../wgslSource'

export {appendCallArgs}
import type {FrameTracker} from './frame'
import {texelReadWgsl, type TexelRead} from './texelReads'
import type {InputReadKind, InputTexture} from './types'

// ── Shared per-component context ────────────────────────────────────────────────────────

/** The names every module binds without declaration, and the uniform field each reads. */
export const FRAME_FIELDS = ['time', 'dt', 'frame', 'aspect', 'viewport', 'pointer', 'pointerVelocity', 'pointerDown', 'idle', 'pointerOver', 'pointerPresence'] as const

const FRAME_STRUCT = `struct _Frame {
  time: f32, dt: f32, frame: f32, aspect: f32,
  viewport: vec2f, pointer: vec2f, pointerVelocity: vec2f,
  pointerDown: f32, idle: f32, pointerOver: f32, pointerPresence: f32,
}`
// 14 floats (56 bytes, a multiple of the struct's 8-byte alignment), rounded up to a 16-byte multiple.
const FRAME_BYTES = 64

/** An empty list slot. */
const NO_LANE = [0, 0, 0, 0] as const

interface PropSlot {
    /** What a body calls it: the prop's name, or a list's lane or count (`dots_position`, `dotsCount`). */
    name: string
    type: 'f32' | 'vec2f' | 'vec3f' | 'vec4f' | `array<vec4f, ${number}>`
    offset: number
    position: boolean
    /** Part of a list prop: which prop, and the item field a lane array holds (null for the count). */
    list?: {prop: string; field: string | null; maxItems: number}
}

/**
 * A prop a module can't read: an image, video, layer or gradient. Those are bound only for the
 * paint, effect and surface bodies (wgslResources.ts); `names` are every identifier a body would
 * use for it there (`logo`, `logoTexture`, `ramp`…). A list is here for its bare name, which
 * holds nothing (its lanes are `dots_position`, its count `dotsCount`), or whole when it doesn't
 * fit the props uniform.
 */
export interface UnboundProp {
    name: string
    kind: string
    names: readonly string[]
}

/** One component instance's module plumbing: its frame and props uniforms and shared sampler. */
export interface ModuleContext {
    readonly device: GPUDevice
    readonly params: GpuFragmentParams
    readonly frame: FrameTracker
    readonly componentName: string
    readonly lib: readonly WgslLibFn[]
    readonly helpers: string | null
    readonly propSlots: readonly PropSlot[]
    /** Props a module body can't read, so naming one gives a clear error (see `rewriteForModule`). */
    readonly unboundProps: readonly UnboundProp[]
    readonly frameBuffer: GPUBuffer
    readonly propsBuffer: GPUBuffer
    readonly sampler: GPUSampler
    /** Write the frame and props uniforms for this frame (once per frame, however often called). */
    writeUniforms(): void
}

const contexts = new WeakMap<object, ModuleContext>()

function alignUp(n: number, a: number): number {
    return Math.ceil(n / a) * a
}

/**
 * The list props to lay out, in order, while their lanes fit `maxBytes`. Only those `reads` names
 * a part of (every one, without it): lanes cost up to a kilobyte each in every module's uniform,
 * and a list only the paint body reads is bound there on its own.
 */
function boundLists(props: Readonly<Record<string, PropConfig<unknown>>>, used: number, maxBytes: number, reads?: ReadonlySet<string>): Omit<PropSlot, 'offset'>[] {
    const out: Omit<PropSlot, 'offset'>[] = []
    let bytes = used
    for (const [prop, config] of Object.entries(props)) {
        if (config.transform !== (listPropTransform as unknown)) continue
        const spec = listSpecOf(config)
        if (!spec || !(spec.maxItems > 0)) continue
        const fields = Object.keys(spec.item)
        const names = [listCountName(prop), ...fields.map((f) => listFieldName(prop, f))]
        if (reads && !names.some((n) => reads.has(n))) continue
        const size = 16 + fields.length * spec.maxItems * 16
        if (bytes + size > maxBytes) continue
        bytes += size
        // A prop spelled like a lane is that prop, as in the paint body
        const add = (slot: Omit<PropSlot, 'offset'>) => {
            if (!Object.hasOwn(props, slot.name)) out.push(slot)
        }
        for (const field of fields) add({name: listFieldName(prop, field), type: `array<vec4f, ${spec.maxItems}>`, position: false, list: {prop, field, maxItems: spec.maxItems}})
        add({name: listCountName(prop), type: 'f32', position: false, list: {prop, field: null, maxItems: spec.maxItems}})
    }
    return out
}

function layoutProps(props: Readonly<Record<string, PropConfig<unknown>>>, maxBytes: number, reads?: ReadonlySet<string>): {slots: PropSlot[]; bytes: number} {
    const typed: Omit<PropSlot, 'offset'>[] = []
    for (const [name, config] of Object.entries(props)) {
        const type = wgslTypeForProp(config)
        if (type !== 'f32' && type !== 'vec2f' && type !== 'vec3f' && type !== 'vec4f') continue
        typed.push({name, type, position: config.transform === (transformPosition as unknown)})
    }
    // Widest first keeps the packing tight: vec4/vec3 at 16, vec2 at 8, f32 at 4.
    const order = {vec4f: 0, vec3f: 1, vec2f: 2, f32: 3}
    typed.sort((a, b) => order[a.type as keyof typeof order] - order[b.type as keyof typeof order])
    // Lists after the plain props, whose layout they leave as it was
    typed.push(...boundLists(props, typed.length * 16, maxBytes, reads))
    const slots: PropSlot[] = []
    let offset = 0
    for (const t of typed) {
        const align = t.type === 'f32' ? 4 : t.type === 'vec2f' ? 8 : 16
        if (t.list && t.list.field !== null) {
            offset = alignUp(offset, 16)
            slots.push({...t, offset})
            offset += t.list.maxItems * 16
            continue
        }
        offset = alignUp(offset, align)
        slots.push({...t, offset})
        offset += t.type === 'f32' ? 4 : t.type === 'vec2f' ? 8 : t.type === 'vec3f' ? 12 : 16
    }
    return {slots, bytes: Math.max(16, alignUp(offset, 16))}
}

// Never evaluated: resourcePlan only needs coords to build values, and only the names are read here.
const NO_COORDS: HostCoords = {uv: () => { throw new Error('unreachable') }, viewport: () => { throw new Error('unreachable') }}

function resourceKind(config: PropConfig<unknown>): string {
    const type = Array.isArray(config.ui?.type) ? config.ui?.type[0] : config.ui?.type
    if (type === 'image-upload') return 'an image'
    if (type === 'video-upload') return 'a video'
    if (type === 'layer') return 'a layer'
    if (type === 'list') return 'a list'
    return 'a gradient'
}

/**
 * The resource props of a component and the names a slot body reads each by. A name the
 * component's helpers declare (a fn, struct or const of that name) belongs to the helpers, and
 * one in `bound` (a list's lanes in the props uniform) is read there.
 */
export function unboundPropsOf(props: Readonly<Record<string, PropConfig<unknown>>>, helpers: string | null = null, bound: ReadonlySet<string> = new Set()): UnboundProp[] {
    const decls = helpers ? parseWgslDecls(helpers) : null
    const own = new Set([...(decls?.fns ?? []), ...(decls?.structs ?? []), ...(decls?.consts ?? [])].map((x) => x.name))
    const out: UnboundProp[] = []
    for (const [name, config] of Object.entries(props)) {
        if (!isResourceProp(config)) continue
        const plan = resourcePlan(name, config, props as Record<string, PropConfig<unknown>>, NO_COORDS)
        const names = new Set([name, ...(plan?.bindings.map((b) => b.name) ?? []), ...(plan?.callables.map((c) => c.name) ?? [])])
        const unowned = [...names].filter((n) => !own.has(n) && !bound.has(n))
        if (unowned.length) out.push({name, kind: resourceKind(config), names: unowned})
    }
    return out
}

/**
 * Throw a clear error when a module body names a prop modules don't bind. Without it the author
 * gets the compiler's "unresolved value" or "unresolved call target", which reads like a typo.
 * A name the body declares itself (a `let`, a parameter, a helper fn, a struct field) is its own.
 */
export function assertPropsBound(code: string, unbound: readonly UnboundProp[]): void {
    if (unbound.length === 0) return
    const ids = identifiersIn(code)
    const text = blankComments(code)
    for (const prop of unbound) {
        for (const id of prop.names) {
            if (!ids.has(id)) continue
            const declared = new RegExp(`(?:\\b(?:let|var(?:\\s*<[^>]*>)?|const|override|fn|struct|alias)\\s+${id}\\b)|(?:(?<![\\w.])${id}\\s*:(?!:))`).test(text)
            if (declared) continue
            const what = id === prop.name ? `'${id}' is ${prop.kind} prop` : `'${id}' belongs to '${prop.name}', ${prop.kind} prop`
            if (prop.kind === 'a list' && id === prop.name) throw new Error(`${what}: read its items by field, '${prop.name}_<field>[i]', and their number, '${listCountName(prop.name)}'`)
            if (prop.kind === 'a list') throw new Error(`${what} too large for the uniform an input body reads its props from: lower its maxItems, or read it in the paint, effect or surface body`)
            throw new Error(`${what}, and input bodies (pass, kernel, simulate.*) only get number, colour, position and list props. Read it in the paint, effect or surface body instead`)
        }
    }
}

/** The module context for a component instance (one per fragment params object). */
export function moduleContext(init: {
    device: GPUDevice
    params: GpuFragmentParams
    frame: FrameTracker
    componentName: string
    props: Readonly<Record<string, PropConfig<unknown>>>
    lib: readonly WgslLibFn[]
    helpers: string | null
    /** Every name the component's inputs and helpers use, so only the lists they read are laid out. */
    reads?: ReadonlySet<string>
    onCleanup: (cb: () => void) => void
}): ModuleContext {
    const existing = contexts.get(init.params)
    if (existing) return existing
    const {device, params, frame} = init
    const {slots, bytes} = layoutProps(init.props, device.limits?.maxUniformBufferBindingSize ?? 65536, init.reads)
    const frameBuffer = device.createBuffer({size: FRAME_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: `${init.componentName}:frame`})
    const propsBuffer = device.createBuffer({size: bytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: `${init.componentName}:props`})
    const sampler = device.createSampler({magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge'})
    init.onCleanup(() => {
        frameBuffer.destroy()
        propsBuffer.destroy()
    })
    const frameData = new Float32Array(FRAME_BYTES / 4)
    const propData = new Float32Array(bytes / 4)
    let writtenFrame = -1
    let propsWritten = false
    /** The resolved items each list was last packed from: a new array whenever one changed. */
    const packed = new Map<PropSlot, unknown>()
    const setList = (slot: PropSlot, list: NonNullable<PropSlot['list']>): boolean => {
        const raw = params.getCpuValue(list.prop)
        if (packed.has(slot) && packed.get(slot) === raw) return false
        packed.set(slot, raw)
        const items = (Array.isArray(raw) ? raw : []) as ResolvedListItem[]
        const at = slot.offset / 4
        if (list.field === null) return setProp(at, items.length)
        let moved = false
        for (let i = 0; i < list.maxItems; i++) {
            const value = items[i]?.[list.field]
            const lane = value === undefined ? NO_LANE : listFieldLane(value)
            for (let k = 0; k < 4; k++) if (setProp(at + i * 4 + k, lane[k]!)) moved = true
        }
        return moved
    }
    /** Store one prop component; true when the stored f32 changed. */
    const setProp = (at: number, value: number): boolean => {
        const before = propData[at]
        propData[at] = value
        const after = propData[at]
        // By stored value: two NaNs are the same one, and +0 and -0 are not (a shader can read
        // the sign of zero)
        return !Object.is(before, after)
    }
    const ctx: ModuleContext = {
        device, params, frame,
        componentName: init.componentName,
        lib: init.lib,
        helpers: init.helpers,
        propSlots: slots,
        unboundProps: unboundPropsOf(init.props, init.helpers, new Set(slots.filter((s) => s.list).map((s) => s.name))),
        frameBuffer, propsBuffer, sampler,
        writeUniforms() {
            const v = frame.values
            if (v.frame === writtenFrame) return
            writtenFrame = v.frame
            const f = frameData
            f[0] = v.time
            f[1] = v.dt
            f[2] = v.frame
            f[3] = v.aspect
            f[4] = v.viewport[0]
            f[5] = v.viewport[1]
            f[6] = v.pointer[0]
            f[7] = v.pointer[1]
            f[8] = v.pointerVelocity[0]
            f[9] = v.pointerVelocity[1]
            f[10] = v.pointerDown
            f[11] = v.idle
            f[12] = v.pointerOver
            f[13] = v.pointerPresence
            // Both buffers are this component's own and written before its first dispatch of
            // the frame, so nothing the frame has recorded so far reads them: the writes go
            // straight to the queue without ending the frame's shared encoder
            writeBufferDirect(device, frameBuffer, 0, f, 0, f.length, false)
            let changed = !propsWritten
            for (const slot of slots) {
                if (slot.list) {
                    if (setList(slot, slot.list)) changed = true
                    continue
                }
                const raw = params.getCpuValue(slot.name)
                const at = slot.offset / 4
                if (typeof raw === 'number') {
                    if (setProp(at, raw)) changed = true
                    continue
                }
                const view = raw as {x?: number; y?: number; z?: number; w?: number} | undefined
                const n = slot.type === 'vec2f' ? 2 : slot.type === 'vec3f' ? 3 : slot.type === 'vec4f' ? 4 : 1
                for (let i = 0; i < n; i++) {
                    let c = (i === 0 ? view?.x : i === 1 ? view?.y : i === 2 ? view?.z : view?.w) ?? 0
                    // Positions are stored with y flipped for the library's words; bodies read uv space.
                    if (i === 1 && slot.position) c = 1 - c
                    if (setProp(at + i, c)) changed = true
                }
            }
            // Props rarely change from one frame to the next: no upload when none did
            if (!changed) return
            propsWritten = true
            writeBufferDirect(device, propsBuffer, 0, propData, 0, propData.length, false)
        },
    }
    contexts.set(params, ctx)
    return ctx
}

// ── Rewriting the author's code ─────────────────────────────────────────────────────────

/** A texture a module reads by calling its name: `soft(p)` or `field.slope(p)`. */
export interface ModuleTextureRead {
    /** The name the code calls: `soft`, or `field.slope` for a named output. */
    readonly call: string
    readonly texture: InputTexture
    /**
     * `index` reads slot i of row 0 (`clicks(i)`), `texel` the texel under p exactly; default `uv`.
     * `cell`, `size` and `smooth` are the reads beside it (`field.cell(c)`, `field.size`): the call
     * then carries the accessor (`field.cell`), and shares the plain read's binding.
     */
    readonly by?: InputReadKind | TexelRead
}

function sanitize(name: string): string {
    return name.replace(/[^A-Za-z0-9_]/g, '_')
}

/**
 * The WGSL identifier of each read's helper (`_read_<id>`), unique within one module. Distinct
 * calls can sanitize to the same text (`field.slope` and a sibling named `field_slope`); a later
 * one takes a numbered suffix. Deterministic for a given reads array, so the rewrite of the
 * author's code and the helper declarations agree.
 */
function readIds(reads: readonly ModuleTextureRead[]): Map<ModuleTextureRead, string> {
    const ids = new Map<ModuleTextureRead, string>()
    const used = new Set<string>()
    for (const r of reads) {
        const base = sanitize(r.call)
        let id = base
        for (let n = 1; used.has(id); n++) id = `${base}_${n}`
        used.add(id)
        ids.set(r, id)
    }
    return ids
}

/**
 * The component helpers `code` reaches, directly or through other helpers, and every name that
 * code and those helpers read from outside themselves (`readsIn`: never a local, a parameter or a
 * comment). What a module links and what it reads must come from the same reach: a helper that
 * calls an input (`latest()` reading `clicks(0)`) needs that input bound. Give several bodies as
 * a list, not joined: a `let mark` in one must not hide the `mark(uv)` another reads.
 */
export function helperReach(helpers: string | null, code: string | readonly string[], bound: Iterable<string> = []): {fns: Set<string>; ids: Set<string>; text: string} {
    const pieces = typeof code === 'string' ? [code] : code
    const own = [...bound]
    const ids = new Set<string>()
    for (const piece of pieces) for (const id of readsIn(piece, own)) ids.add(id)
    const fns = new Set<string>()
    const codeText = pieces.join('\n')
    if (!helpers) return {fns, ids, text: codeText}
    const decls = parseWgslDecls(helpers)
    // Every helper struct and const is pasted into every module, so the types and names they use
    // (a library struct as a field type) are reached whatever the code calls.
    for (const st of decls.structs) for (const f of st.fields) for (const id of identifiersIn(f.type)) ids.add(id)
    for (const c of decls.consts) for (const id of identifiersIn(`${c.type ?? ''} ${c.value}`)) ids.add(id)
    const byName = new Map(decls.fns.map((f) => [f.name, f]))
    const visit = (name: string) => {
        const fn = byName.get(name)
        if (!fn || fns.has(name)) return
        fns.add(name)
        for (const id of readsIn(fn.body, fn.params.map((p) => p.name))) {
            ids.add(id)
            visit(id)
        }
        for (const t of [...fn.params.map((p) => p.type), fn.ret ?? '']) for (const id of identifiersIn(t)) ids.add(id)
    }
    for (const id of [...ids]) visit(id)
    const text = [codeText, ...decls.fns.filter((f) => fns.has(f.name)).map((f) => f.text)].join('\n')
    return {fns, ids, text}
}

/**
 * Rewrite an author's WGSL so it compiles inside a module: frame names and props read their
 * uniforms, input calls read their textures, and `textureSample` (no implicit derivatives in
 * compute) becomes `textureSampleLevel(…, 0.0)`. `code` is declarations (a wrapped body, the
 * helpers) or a body. Only free names are rewritten: a parameter, a local in scope or a
 * declaration of the code or the component's helpers that shares a frame or prop name is the
 * author's own, and a call (`name(`) is never a uniform. `names` are extra bare names this module
 * gives the code (a grid's `gridSize` in helpers), with their WGSL.
 */
export function rewriteForModule(
    code: string,
    ctx: Pick<ModuleContext, 'propSlots'> & Partial<Pick<ModuleContext, 'unboundProps' | 'helpers'>>,
    reads: readonly ModuleTextureRead[],
    names?: ReadonlyMap<string, string>,
): string {
    let text = code
    const ids = readIds(reads)
    // Named outputs before plain names: `field.slope(` must not become `field(`.
    const sorted = [...reads].sort((a, b) => b.call.length - a.call.length)
    for (const r of sorted) {
        if (r.by === 'size') {
            // A value, not a call: only where the name is the input's (a local struct has fields too)
            const [name, ...path] = r.call.split('.')
            text = replaceMemberValue(text, name!, path.join('.'), `_read_${ids.get(r)}()`)
            continue
        }
        const re = new RegExp(`(?<![\\w.])${r.call.split('.').join('\\s*\\.\\s*')}\\s*\\(`, 'g')
        text = text.replace(re, `_read_${ids.get(r)}(`)
    }
    // After the input calls are rewritten: a sibling input named like a resource prop (`logo(uv)`)
    // is a texture read, while a bare `logo` still names the prop and is still rejected.
    assertPropsBound(text, ctx.unboundProps ?? [])
    text = appendCallArgs(text, 'textureSample', ['0.0']).replace(/(?<![\w.])textureSample\s*\(/g, 'textureSampleLevel(')
    // Scan each kernel once, not once per field and per prop. Frame names take
    // precedence, as in the previous frame-then-props rewrite.
    const uniforms = new Map<string, string>()
    for (const {name} of ctx.propSlots) uniforms.set(name, `_p.${name}`)
    for (const name of FRAME_FIELDS) uniforms.set(name, `_f.${name}`)
    for (const [name, value] of names ?? []) uniforms.set(name, value)
    return replaceFreeIdentifiersInCode(text, uniforms, {bound: helperDeclNames(ctx.helpers ?? null), skipCalls: true})
}

/** The module-scope names a component's helpers declare (fns, structs, consts). */
function helperDeclNames(helpers: string | null): string[] {
    if (!helpers) return []
    try {
        const decls = parseWgslDecls(helpers)
        return [...decls.fns, ...decls.structs, ...decls.consts].map((x) => x.name)
    } catch {
        return []
    }
}

/** True for a 32-bit float texture, which needs an unfilterable binding and `_bilinear` reads. */
function isUnfilterable(tex: InputTexture): boolean {
    return tex.format === 'rgba32float' || tex.format === 'rg32float' || tex.format === 'r32float'
}

/** Bilinear blend of four texels by textureLoad: smooth reads of a 32-bit texture with no sampler. */
export const BILINEAR_WGSL = `fn _bilinear(t: texture_2d<f32>, p: vec2f) -> vec4f {
  let size = vec2i(textureDimensions(t));
  let q = p * vec2f(size) - 0.5;
  let i = vec2i(floor(q));
  let f = q - floor(q);
  let m = size - vec2i(1);
  let a = textureLoad(t, clamp(i, vec2i(0), m), 0);
  let b = textureLoad(t, clamp(i + vec2i(1, 0), vec2i(0), m), 0);
  let c = textureLoad(t, clamp(i + vec2i(0, 1), vec2i(0), m), 0);
  let d = textureLoad(t, clamp(i + vec2i(1, 1), vec2i(0), m), 0);
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}`

/** The first read of each texture: `field(p)`, `field.cell(c)` and `field.size` share one binding. */
function boundReads(reads: readonly ModuleTextureRead[]): ModuleTextureRead[] {
    const seen = new Set<InputTexture>()
    return reads.filter((r) => !seen.has(r.texture) && !!seen.add(r.texture))
}

/** WGSL for the helpers that sample each input texture a module reads. */
function readHelpers(reads: readonly ModuleTextureRead[], firstBinding: number): {decls: string; bindings: number} {
    let b = firstBinding
    const parts: string[] = []
    const ids = readIds(reads)
    const vars = new Map<InputTexture, string>()
    for (const r of boundReads(reads)) {
        vars.set(r.texture, `_t_${ids.get(r)}`)
        parts.push(`@group(0) @binding(${b++}) var _t_${ids.get(r)}: texture_2d<f32>;`)
    }
    for (const r of reads) {
        const id = ids.get(r)!
        const tex = vars.get(r.texture)!
        if (r.by === 'cell' || r.by === 'size' || r.by === 'smooth') {
            const read = texelReadWgsl(r.by, {premultiplied: r.texture.premultiplied, unfilterable: isUnfilterable(r.texture), bilinear: '_bilinear'})
            const [arg, argType] = r.by === 'cell' ? ['at', 'vec2i'] : ['p', 'vec2f']
            const body = read.body.replace(/\bt\b/g, tex).replace(/\bsamp\b/g, '_samp')
            parts.push(`fn _read_${id}(${r.by === 'size' ? '' : `${arg}: ${argType}`}) -> ${read.ret} {\n${body}\n}`)
            continue
        }
        // 32-bit textures can't use a filtering sampler on every GPU: blend four exact texels.
        const sample = isUnfilterable(r.texture) ? `_bilinear(${tex}, p)` : `textureSampleLevel(${tex}, _samp, p, 0.0)`
        if (r.by === 'index') {
            parts.push(`fn _read_${id}(i: i32) -> vec4f { return textureLoad(${tex}, vec2i(clamp(i, 0, i32(textureDimensions(${tex}).x) - 1), 0), 0); }`)
            continue
        }
        if (r.by === 'texel') {
            parts.push(`fn _read_${id}(p: vec2f) -> vec4f { let s = vec2i(textureDimensions(${tex})); return textureLoad(${tex}, clamp(vec2i(floor(p * vec2f(s))), vec2i(0), s - vec2i(1)), 0); }`)
            continue
        }
        parts.push(r.texture.premultiplied
            ? `fn _read_${id}(p: vec2f) -> vec4f { let c = ${sample}; return select(vec4f(c.rgb / c.a, c.a), vec4f(0.0), c.a <= 0.0001); }`
            : `fn _read_${id}(p: vec2f) -> vec4f { return ${sample}; }`)
    }
    if (reads.some((r) => ((r.by ?? 'uv') === 'uv' || r.by === 'smooth') && isUnfilterable(r.texture))) parts.unshift(BILINEAR_WGSL)
    return {decls: parts.join('\n'), bindings: b}
}

// ── Resources and dispatch ──────────────────────────────────────────────────────────────

export type ModuleResource =
    | {readonly kind: 'uniform'; readonly name: string; readonly type: string; readonly buffer: () => GPUBuffer}
    | {readonly kind: 'storage'; readonly name: string; readonly type: string; readonly access: 'read' | 'read_write'; readonly buffer: () => GPUBuffer}
    | {readonly kind: 'texture'; readonly name: string; readonly texture: () => unknown; readonly unfilterable?: boolean}
    | {readonly kind: 'storageTexture'; readonly name: string; readonly format: GPUTextureFormat; readonly texture: () => unknown}

/** A piece of the author's code inside a module, so a compile error can name it and its line. */
export interface ModuleSegment {
    readonly label: string
    readonly text: string
    /** Lines of generated code at the top of `text` before the author's own first line (a fn header). */
    readonly offset?: number
}

export interface ModuleSpec {
    /** Shown in error messages: `kernel 'step'`, `pass 'nebula'`. */
    readonly label: string
    /** Generated declarations (structs, resource-specific helpers) placed before the author's code. */
    readonly decls?: string
    /** The author's code (helpers, bodies), each already rewritten, in order. */
    readonly segments: readonly ModuleSegment[]
    /** The compute entry's body. `gid` is the global invocation id. */
    readonly entry: string
    readonly resources: readonly ModuleResource[]
    readonly textureReads?: readonly ModuleTextureRead[]
    readonly workgroup: readonly [number, number]
    /** Include the listed library functions and the component's helpers (default true). */
    readonly includeShared?: boolean
    /** Bare names the component's helpers may read in this module, with their WGSL (a grid's `gridSize`). */
    readonly helperNames?: ReadonlyMap<string, string>
}

export interface ComputeModule {
    /** A compute step dispatching `threads` invocations (x, y), bounds left to the entry. */
    step(threads: () => readonly [number, number]): ComputeStep
    /** The assembled WGSL (for tests and error reports). */
    readonly code: string
    /** True once a dispatch would actually run: the pipeline has compiled (asynchronously) and
     *  every texture it binds exists. A step that must run exactly once (a grid's `init`) waits
     *  for this, or its single chance lands before the pipeline does and is lost. */
    ready(): boolean
}

const unwrapCache = new WeakMap<object, GPUTexture>()

function rawTexture(params: GpuFragmentParams, tex: unknown): GPUTexture | null {
    if (!tex) return null
    if (typeof (tex as GPUTexture).createView === 'function' && !(tex as {resourceType?: unknown}).resourceType) return tex as GPUTexture
    const cached = unwrapCache.get(tex as object)
    if (cached) return cached
    const raw = params.gpu.root.unwrap(tex as never) as unknown as GPUTexture
    unwrapCache.set(tex as object, raw)
    return raw
}

/** The helpers and library source a module's code reaches (transitively), rewritten for compute. */
function sharedCode(ctx: ModuleContext, code: readonly string[], reads: readonly ModuleTextureRead[], names?: ReadonlyMap<string, string>): {lib: string; helpers: string} {
    const {fns: keep, ids: reached} = helperReach(ctx.helpers, code)
    let helperText = ''
    if (ctx.helpers) {
        const decls = parseWgslDecls(ctx.helpers)
        const parts = [
            ...decls.structs.map((x) => x.text),
            ...decls.consts.map((x) => x.text),
            ...decls.fns.filter((f) => keep.has(f.name)).map((f) => f.text),
        ]
        helperText = parts.length ? rewriteForModule(parts.join('\n\n'), ctx, reads, names) : ''
    }
    const lib = ctx.lib.filter((f) => reached.has(f.name) || f.structs.some((st) => reached.has(st)))
    return {lib: lib.length ? libSource(lib) : '', helpers: helperText}
}

/** How many sets of resources a module keeps a bind group for (see `ensureBindGroup`). */
const KEPT_BIND_GROUPS = 8
/** Dispatches of a new pipeline, bind group or size that run in their own error scope (see `step`). */
const VALIDATED_DISPATCHES = 3

/** Build a compute module for a component. Compile errors are reported once, with the author's line. */
export function createComputeModule(ctx: ModuleContext, spec: ModuleSpec): ComputeModule {
    const {device} = ctx
    const includeShared = spec.includeShared ?? true
    // Only the helpers and library functions this module's code reaches are pasted in: a fragment-only
    // function (one using `fwidth`, like the anti-aliasing family) would not compile in compute.
    const shared = includeShared ? sharedCode(ctx, [spec.decls ?? '', spec.entry, ...spec.segments.map((x) => x.text)], spec.textureReads ?? [], spec.helperNames) : {lib: '', helpers: ''}
    const {lib, helpers} = shared
    const props = ctx.propSlots.length
        ? `struct _Props {\n${ctx.propSlots.map((s) => `  ${s.name}: ${s.type},`).join('\n')}\n}`
        : 'struct _Props { _unused: f32, }'

    const resourceDecls: string[] = []
    let binding = 3
    const layoutEntries: GPUBindGroupLayoutEntry[] = [
        {binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: {type: 'uniform'}},
        {binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: {type: 'uniform'}},
        {binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: {type: 'filtering'}},
    ]
    const bindingFor: {binding: number; get: () => GPUBindingResource | null; identity: () => unknown}[] = []
    // The input's own uniform blocks (its arguments): their owner writes them between dispatches
    // and asks the frame's batch whether a recorded dispatch still reads one (ownedBufferWriter)
    const ownUniforms: (() => GPUBuffer)[] = []
    for (const r of spec.resources) {
        const b = binding++
        if (r.kind === 'uniform') {
            resourceDecls.push(`@group(0) @binding(${b}) var<uniform> ${r.name}: ${r.type};`)
            layoutEntries.push({binding: b, visibility: GPUShaderStage.COMPUTE, buffer: {type: 'uniform'}})
            bindingFor.push({binding: b, get: () => ({buffer: r.buffer()}), identity: r.buffer})
            ownUniforms.push(r.buffer)
        } else if (r.kind === 'storage') {
            // Read access is the default, left unsaid: a grid's own `fn read` hides the word
            resourceDecls.push(`@group(0) @binding(${b}) var<storage${r.access === 'read' ? '' : `, ${r.access}`}> ${r.name}: ${r.type};`)
            layoutEntries.push({binding: b, visibility: GPUShaderStage.COMPUTE, buffer: {type: r.access === 'read' ? 'read-only-storage' : 'storage'}})
            bindingFor.push({binding: b, get: () => ({buffer: r.buffer()}), identity: r.buffer})
        } else if (r.kind === 'texture') {
            resourceDecls.push(`@group(0) @binding(${b}) var ${r.name}: texture_2d<f32>;`)
            layoutEntries.push({binding: b, visibility: GPUShaderStage.COMPUTE, texture: {sampleType: r.unfilterable ? 'unfilterable-float' : 'float'}})
            bindingFor.push({binding: b, get: () => rawTexture(ctx.params, r.texture())?.createView() ?? null, identity: r.texture})
        } else {
            resourceDecls.push(`@group(0) @binding(${b}) var ${r.name}: texture_storage_2d<${r.format}, write>;`)
            layoutEntries.push({binding: b, visibility: GPUShaderStage.COMPUTE, storageTexture: {access: 'write-only', format: r.format}})
            bindingFor.push({binding: b, get: () => rawTexture(ctx.params, r.texture())?.createView() ?? null, identity: r.texture})
        }
    }
    const reads = spec.textureReads ?? []
    const readDecl = readHelpers(reads, binding)
    for (const r of boundReads(reads)) {
        const b = binding++
        layoutEntries.push({binding: b, visibility: GPUShaderStage.COMPUTE, texture: {sampleType: isUnfilterable(r.texture) ? 'unfilterable-float' : 'float'}})
        bindingFor.push({binding: b, get: () => rawTexture(ctx.params, r.texture.current())?.createView() ?? null, identity: r.texture.current})
    }

    const header = [
        FRAME_STRUCT,
        '@group(0) @binding(0) var<uniform> _f: _Frame;',
        props,
        '@group(0) @binding(1) var<uniform> _p: _Props;',
        '@group(0) @binding(2) var _samp: sampler;',
        resourceDecls.join('\n'),
        readDecl.decls,
        spec.decls ?? '',
        lib,
        helpers,
    ].filter((s) => s.trim().length > 0).join('\n\n')

    // Track where each of the author's segments starts, so a compiler line maps back to theirs.
    const segmentStarts: {label: string; line: number; lines: number}[] = []
    let code = header
    for (const seg of spec.segments) {
        code += '\n\n'
        segmentStarts.push({label: seg.label, line: code.split('\n').length + (seg.offset ?? 0), lines: seg.text.split('\n').length - (seg.offset ?? 0)})
        code += seg.text
    }
    code += `\n\n@compute @workgroup_size(${spec.workgroup[0]}, ${spec.workgroup[1]})\nfn _main(@builtin(global_invocation_id) gid: vec3u) {\n${spec.entry}\n}\n`

    const where = (line: number): string => {
        for (const s of segmentStarts) {
            if (line >= s.line && line < s.line + s.lines) return `${s.label}, line ${line - s.line + 1}`
        }
        return `generated code line ${line}`
    }

    let pipeline: GPUComputePipeline | null = null
    let broken = false
    // Errors are reported to the author (below), never left uncaptured: an uncaptured device
    // error latches the whole renderer.
    device.pushErrorScope('validation')
    const layout = device.createBindGroupLayout({entries: layoutEntries, label: spec.label})
    const module = device.createShaderModule({code, label: `${ctx.componentName}: ${spec.label}`})
    void device.popErrorScope().then((e) => {
        if (e && !broken) {
            broken = true
            authorError(`[shaders] ${ctx.componentName}: ${spec.label}: ${e.message.split('\n')[0]}`)
        }
    }).catch(() => undefined)
    void module.getCompilationInfo?.().then((info) => {
        const errors = info.messages.filter((m) => m.type === 'error')
        if (errors.length === 0) return
        broken = true
        const lines = errors.slice(0, 4).map((m) => `  ${where(m.lineNum)}: ${m.message}`).join('\n')
        authorError(`[shaders] ${ctx.componentName}: ${spec.label} failed to compile:\n${lines}`)
    }).catch(() => undefined)
    device.pushErrorScope('validation')
    const pipelineLayout = device.createPipelineLayout({bindGroupLayouts: [layout]})
    void device.popErrorScope().catch(() => undefined)
    const compiled = device.createComputePipelineAsync({
        layout: pipelineLayout,
        compute: {module, entryPoint: '_main'},
        label: `${ctx.componentName}: ${spec.label}`,
    }).then((p) => {
        pipeline = p
    })
    trackInputPipeline(compiled, (e) => {
        broken = true
        authorError(`[shaders] ${ctx.componentName}: ${spec.label} could not be built: ${e instanceof Error ? e.message : String(e)}`)
    })

    const maxGroups = device.limits?.maxComputeWorkgroupsPerDimension ?? 65535
    let oversized = false
    let bindGroup: GPUBindGroup | null = null
    // Dispatches left to run in an error scope of their own. What can fail a dispatch is fixed by
    // its pipeline, bind group and size, so after a few clean runs of a combination it records
    // onto the frame's shared encoder with no scope (an error scope is a round trip to the GPU
    // process per dispatch, and a submit of its own another). A new bind group, a new size, or
    // any uncaptured error on the device starts the count again.
    let scoped = VALIDATED_DISPATCHES
    let sizeX = -1
    let sizeY = -1
    let errorEpoch = deviceErrorEpoch(device)
    const passDescriptor: GPUComputePassDescriptor = {label: spec.label}
    // A ping-pong input comes back to the same few sets of resources (a fluid's pressure solve
    // swaps its pair on every iteration), so a bind group is kept per set, most recent first,
    // instead of being built again on each swap. A set that stops coming back (its textures
    // were replaced on a resize) falls off the end.
    const bindGroups: {identities: unknown[]; group: GPUBindGroup}[] = []
    // Reused for the lookup, so a dispatch that finds its bind group allocates nothing
    const identitiesNow: unknown[] = new Array(bindingFor.length)
    const ensureBindGroup = (): boolean => {
        const count = bindingFor.length
        for (let i = 0; i < count; i++) {
            const id = bindingFor[i].identity()
            identitiesNow[i] = typeof id === 'function' ? (id as () => unknown)() : id
        }
        for (let at = 0; at < bindGroups.length; at++) {
            const kept = bindGroups[at]
            let same = true
            for (let i = 0; i < count; i++) {
                if (kept.identities[i] !== identitiesNow[i]) {
                    same = false
                    break
                }
            }
            if (!same) continue
            if (at > 0) {
                bindGroups.splice(at, 1)
                bindGroups.unshift(kept)
            }
            bindGroup = kept.group
            return true
        }
        const now = identitiesNow.slice()
        // A new set of resources: its dispatches are validated again (see step)
        scoped = VALIDATED_DISPATCHES
        const entries: GPUBindGroupEntry[] = [
            {binding: 0, resource: {buffer: ctx.frameBuffer}},
            {binding: 1, resource: {buffer: ctx.propsBuffer}},
            {binding: 2, resource: ctx.sampler},
        ]
        for (const b of bindingFor) {
            const res = b.get()
            if (!res) return false // a late-bound texture is not there yet
            entries.push({binding: b.binding, resource: res})
        }
        device.pushErrorScope('validation')
        bindGroup = device.createBindGroup({layout, entries, label: spec.label})
        void device.popErrorScope().then((e) => {
            if (e && !broken) {
                broken = true
                authorError(`[shaders] ${ctx.componentName}: ${spec.label}: ${e.message.split('\n')[0]}`)
            }
        }).catch(() => undefined)
        bindGroups.unshift({identities: now, group: bindGroup})
        if (bindGroups.length > KEPT_BIND_GROUPS) bindGroups.length = KEPT_BIND_GROUPS
        return true
    }

    return {
        code,
        ready: () => !!pipeline && !broken && ensureBindGroup(),
        step(threads) {
            return (timer) => {
                if (!pipeline || broken) return
                ctx.writeUniforms()
                if (!ensureBindGroup()) return
                const [x, y] = threads()
                if (x <= 0 || y <= 0) return
                const gx = Math.ceil(x / spec.workgroup[0])
                const gy = Math.ceil(y / spec.workgroup[1])
                // Past the device's per-axis workgroup limit the dispatch fails validation. Skip
                // this frame and say so once, without switching the pass off: the size may shrink.
                if (gx > maxGroups || gy > maxGroups) {
                    if (!oversized) authorError(`[shaders] ${ctx.componentName}: ${spec.label}: ${x}×${y} invocations is more than this GPU can dispatch at once (${maxGroups * spec.workgroup[0]}×${maxGroups * spec.workgroup[1]})`)
                    oversized = true
                    return
                }
                if (gx !== sizeX || gy !== sizeY) {
                    sizeX = gx
                    sizeY = gy
                    scoped = VALIDATED_DISPATCHES
                }
                const epoch = deviceErrorEpoch(device)
                if (epoch !== errorEpoch) {
                    errorEpoch = epoch
                    scoped = VALIDATED_DISPATCHES
                }
                // Proven: record onto the frame's encoder (no frame open, or a profiled frame
                // timing each pass: its own encoder below)
                const shared = scoped === 0 && !timer ? frameBatchEncoder(device) : null
                if (shared) {
                    const pass = shared.beginComputePass(passDescriptor)
                    pass.setPipeline(pipeline)
                    pass.setBindGroup(0, bindGroup!)
                    pass.dispatchWorkgroups(gx, gy, 1)
                    pass.end()
                    for (let i = 0; i < ownUniforms.length; i++) noteBatchRead(device, ownUniforms[i]())
                    return
                }
                // Scoped, so a failing dispatch switches this pass off and tells the author instead
                // of raising uncaptured errors every frame (which stop the whole renderer).
                const validating = scoped > 0
                if (validating) {
                    scoped--
                    device.pushErrorScope('validation')
                }
                const encoder = device.createCommandEncoder({label: spec.label})
                const pass = encoder.beginComputePass({label: spec.label, timestampWrites: rawTimestampWrites(ctx.params.gpu.root, timer, spec.label)})
                pass.setPipeline(pipeline)
                pass.setBindGroup(0, bindGroup!)
                pass.dispatchWorkgroups(gx, gy, 1)
                pass.end()
                device.queue.submit([encoder.finish()])
                if (!validating) return
                void device.popErrorScope().then((e) => {
                    if (e && !broken) {
                        broken = true
                        authorError(`[shaders] ${ctx.componentName}: ${spec.label}: ${e.message.split('\n')[0]}`)
                    }
                }).catch(() => undefined)
            }
        },
    }
}

/** Create a 2D texture an input writes in compute and the body samples. */
export function createStorageTexture(
    params: GpuFragmentParams,
    size: {width: number; height: number},
    format: GPUTextureFormat,
    label: string,
    extraUsages: readonly ('render')[] = [],
): unknown {
    const root = params.gpu.root as unknown as {createTexture: (props: unknown) => {$usage: (...u: string[]) => unknown}}
    const create = root.createTexture as unknown as (p: unknown) => {$usage: (...u: string[]) => unknown}
    const tex = create.call(root, {size: [Math.max(1, size.width), Math.max(1, size.height)], format, label})
    return tex.$usage('storage', 'sampled', ...extraUsages)
}

/** Destroy a TypeGPU texture made by `createStorageTexture`. */
export function destroyTexture(tex: unknown): void {
    try {
        (tex as {destroy?: () => void})?.destroy?.()
    } catch {
        /* already gone */
    }
}

/** Every identifier-like token the author's code uses, for deciding what a module needs. */
export function namesUsed(code: string): Set<string> {
    const out = new Set<string>()
    for (const m of blankComments(code).matchAll(/(?<![\w.])[A-Za-z_][A-Za-z0-9_]*(?:\s*\.\s*[A-Za-z_][A-Za-z0-9_]*)?/g)) {
        out.add(m[0].replace(/\s+/g, ''))
    }
    return out
}
