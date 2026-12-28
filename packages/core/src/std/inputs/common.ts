/**
 * Shared plumbing for inputs that run raw compute modules: the component's module context, a
 * small per-input uniform block, an output texture that follows the canvas size, and reads of
 * other inputs by the names a body calls.
 */
import {readInBatch} from '../../gpu/frameEncoder'
import {writeBufferDirect} from '../../gpu/queueWrites'
import {authorWarning, closestName} from '../authorWarnings'
import {isWgslBody, type WgslBody} from '../wgsl'
import {blankComments} from '../wgslSource'
import {createStorageTexture, destroyTexture, helperReach, moduleContext, type ModuleContext, type ModuleTextureRead} from './module'
import {TEXEL_READS} from './texelReads'
import type {InputBuildContext, InputTexture} from './types'

/** The module context for the component an input belongs to. */
export function moduleFor(ctx: InputBuildContext): ModuleContext {
    return moduleContext({
        device: ctx.device,
        params: ctx.params,
        frame: ctx.frame,
        componentName: ctx.componentName,
        props: ctx.props,
        lib: ctx.lib,
        helpers: ctx.helpers,
        ...(ctx.codeNames ? {reads: ctx.codeNames} : {}),
        onCleanup: ctx.onCleanup,
    })
}

/**
 * A writer for a small buffer that only its owner writes, whole, from `data`. Each call sends
 * `data` as it stands, unless the buffer already holds exactly those bytes: an input's arguments
 * rarely change from one frame to the next, and a write that changes nothing is still a message
 * to the GPU process.
 *
 * A write made from a dispatch step keeps its place in the frame: when a command the frame has
 * recorded and not submitted reads the buffer (a module bound to it, see `noteBatchRead`), those
 * commands are submitted first. Otherwise the write goes straight to the queue and the frame
 * keeps its one encoder. `counted` is for a write made while steps are collected, which the
 * renderer counts as new content: it goes through the queue's own `writeBuffer`.
 */
export function ownedBufferWriter(device: GPUDevice, buffer: GPUBuffer, data: Float32Array<ArrayBuffer> | Uint32Array<ArrayBuffer>, counted = false): () => void {
    // Compared as words, so -0 and NaN payloads count as the different bytes they are
    const now = new Uint32Array(data.buffer, data.byteOffset, data.byteLength >> 2)
    const sent = new Uint32Array(now.length)
    let written = false
    return () => {
        if (written) {
            let same = true
            for (let i = 0; i < now.length; i++) {
                if (now[i] !== sent[i]) {
                    same = false
                    break
                }
            }
            if (same) return
        }
        if (counted) device.queue.writeBuffer(buffer, 0, data)
        else writeBufferDirect(device, buffer, 0, data, 0, data.length, readInBatch(device, buffer))
        // Recorded once sent: a write that threw is tried again
        sent.set(now)
        written = true
    }
}

/**
 * A uniform block of `count` vec4f an input writes each frame (its own arguments). Call `write`
 * from a dispatch step, never while steps are collected (see {@link ownedBufferWriter}).
 */
export function uniformBlock(ctx: InputBuildContext, count: number, label: string): {buffer: GPUBuffer; write: (values: readonly number[]) => void} {
    const bytes = Math.max(16, count * 16)
    const buffer = ctx.device.createBuffer({size: bytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label})
    ctx.onCleanup(() => buffer.destroy())
    const data = new Float32Array(bytes / 4)
    const send = ownedBufferWriter(ctx.device, buffer, data)
    return {
        buffer,
        write(values) {
            const filled = Math.min(values.length, data.length)
            for (let i = 0; i < filled; i++) data[i] = values[i]
            for (let i = filled; i < data.length; i++) data[i] = 0
            send()
        },
    }
}

/**
 * The size of a texture that follows the canvas: the canvas times `scale` (one number, or one
 * per axis), shrunk evenly (so it
 * keeps its proportions) until neither side passes `max` and its area fits `maxPixels`.
 */
export function canvasTextureSize(
    canvas: {width: number; height: number},
    opts: {scale?: number | readonly [number, number]; max?: number; maxPixels?: number},
): {width: number; height: number} {
    const [sx, sy] = typeof opts.scale === 'object' ? opts.scale : [opts.scale ?? 1, opts.scale ?? 1]
    const w = Math.max(1, canvas.width * sx)
    const h = Math.max(1, canvas.height * sy)
    const max = opts.max ?? 4096
    const fit = Math.min(1, max / Math.max(w, h), opts.maxPixels ? Math.sqrt(opts.maxPixels / (w * h)) : 1)
    // Rounding down when shrunk keeps the result inside both limits. Unshrunk sides round to the
    // nearest pixel, unless both rounding up would carry the area past `maxPixels`.
    const side = (n: number, round: (x: number) => number) => Math.max(1, fit < 1 ? Math.floor(n * fit) : round(n))
    const rounded = {width: side(w, Math.round), height: side(h, Math.round)}
    if (opts.maxPixels && rounded.width * rounded.height > opts.maxPixels) return {width: side(w, Math.floor), height: side(h, Math.floor)}
    return rounded
}

/**
 * A storage + sampled texture sized to the canvas times `scale` (or a fixed size), recreated
 * when the canvas resizes. `current()` always returns the live one. Capping it (`max` per side,
 * `maxPixels` in all) shrinks both sides together, so a texel stays square on the canvas.
 */
export function canvasTexture(
    ctx: InputBuildContext,
    opts: {scale?: number | readonly [number, number]; fixed?: {width: number; height: number}; format?: GPUTextureFormat; label: string; max?: number; maxPixels?: number; render?: boolean},
): InputTexture & {width: () => number; height: () => number} {
    const format = opts.format ?? 'rgba16float'
    const sizeFor = (canvas: {width: number; height: number}) => opts.fixed ?? canvasTextureSize(canvas, opts)
    let size = sizeFor(ctx.canvas())
    const usages = opts.render ? (['render'] as const) : []
    let tex = createStorageTexture(ctx.params, size, format, `${ctx.componentName}:${opts.label}`, usages)
    ctx.onCleanup(() => destroyTexture(tex))
    if (!opts.fixed) {
        ctx.onResize((canvas) => {
            const next = sizeFor(canvas)
            if (next.width === size.width && next.height === size.height) return
            const old = tex
            size = next
            tex = createStorageTexture(ctx.params, size, format, `${ctx.componentName}:${opts.label}`, usages)
            destroyTexture(old)
        })
    }
    return {
        current: () => tex,
        premultiplied: false,
        format,
        size: () => size,
        width: () => size.width,
        height: () => size.height,
    }
}

/** The WGSL text of a body argument (a `wgsl` body or a plain string). */
export function bodyText(body: WgslBody | string): string {
    return isWgslBody(body) ? body.spec.body : String(body)
}

/**
 * Reads of other inputs that this code calls by name (`soft(p)`, `field.slope(p)`), resolved
 * lazily so an input listed later is found once it is built. Several bodies go in as a list (see
 * `helperReach`).
 */
export function siblingReads(ctx: InputBuildContext, code: string | readonly string[]): ModuleTextureRead[] {
    // The helpers the code calls are linked into its module, so their reads count too.
    const {ids, text} = helperReach(ctx.helpers, code)
    const scanned = blankComments(text)
    const reads: ModuleTextureRead[] = []
    for (const [name, inst] of ctx.siblings()) {
        if (name === ctx.name || !ids.has(name)) continue
        for (const [out, tex] of Object.entries(inst.outputs)) {
            const call = out ? `${name}.${out}` : name
            const reached = (path: string) => new RegExp(`(?<![\\w.])${path.split('.').join('\\s*\\.\\s*')}\\b`).test(scanned)
            if (out && !reached(call)) continue
            const by = tex.readBy ?? inst.readBy ?? 'uv'
            reads.push({call, texture: tex, by})
            if (by !== 'uv') continue
            for (const read of TEXEL_READS) {
                // The input's own output of that name is what the author means
                if ((!out && Object.hasOwn(inst.outputs, read)) || !reached(`${call}.${read}`)) continue
                reads.push({call: `${call}.${read}`, texture: tex, by: read})
            }
        }
    }
    return reads
}

/** Bounds-checked uv for the current invocation, given an output texture variable. */
export function texelPrelude(target: string): string {
    return `  let _size = textureDimensions(${target});
  if (gid.x >= _size.x || gid.y >= _size.y) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(_size);`
}

/**
 * A WGSL float literal for a number from the author's options. Negative values come wrapped in
 * parentheses, so `-${lit}` never reads as `--`. Throws for NaN or ±Infinity.
 */
export function floatLiteral(n: number, what: string): string {
    if (!Number.isFinite(n)) throw new Error(`${what} must be a finite number (got ${n})`)
    const s = String(Math.abs(n))
    const lit = /[.eE]/.test(s) ? s : `${s}.0`
    return n < 0 ? `(-${lit})` : lit
}

/** A numeric option, or `fallback` when it is left out. Throws for NaN or ±Infinity. */
export function finiteOption(value: number | undefined, fallback: number, what: string): number {
    if (value === undefined) return fallback
    if (!Number.isFinite(value)) throw new Error(`${what} must be a finite number (got ${value})`)
    return value
}

/**
 * How many source pixels one canvas pixel spans, for radii given in canvas pixels and applied in
 * a source's own pixels. Averages the two axes when a source is stretched unevenly to the canvas.
 */
export function canvasToSource(source: {width: number; height: number}, canvas: {width: number; height: number}): number {
    const sx = source.width / Math.max(1, canvas.width)
    const sy = source.height / Math.max(1, canvas.height)
    return Math.sqrt(sx * sy)
}

/**
 * Warn about options a word doesn't have, naming the likely one: an unknown option is dropped, and
 * the only other sign is that nothing changes. `what` is the word as the author wrote it
 * (`pass`, `simulate.grid`). A warning, never a throw: saved components may carry one.
 */
export function warnUnknownOptions(what: string, opts: object, known: readonly string[]): void {
    if (typeof opts !== 'object' || opts === null) return
    for (const [name, value] of Object.entries(opts)) {
        if (value === undefined || known.includes(name)) continue
        const near = closestName(name, known)
        authorWarning(`${what}: unknown option '${name}', ignored${near ? `; did you mean '${near}'?` : ''} (it takes ${known.join(', ')})`)
    }
}

/** The storage binding size every WebGPU device supports (`maxStorageBufferBindingSize`, 128 MiB). */
export const DEFAULT_BINDING_BYTES = 134_217_728

/** The most bytes one storage buffer binding may hold on this device. */
export function bindableBytes(device: GPUDevice): number {
    return Math.min(device.limits?.maxStorageBufferBindingSize ?? DEFAULT_BINDING_BYTES, device.limits?.maxBufferSize ?? DEFAULT_BINDING_BYTES)
}
