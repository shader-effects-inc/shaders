/**
 * Shared plumbing for inputs that run raw compute modules: the component's module context, a
 * small per-input uniform block, an output texture that follows the canvas size, and reads of
 * other inputs by the names a body calls.
 */
import {isWgslBody, type WgslBody} from '../wgsl'
import {blankComments} from '../wgslSource'
import {createStorageTexture, destroyTexture, helperReach, moduleContext, type ModuleContext, type ModuleTextureRead} from './module'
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
        onCleanup: ctx.onCleanup,
    })
}

/** A uniform block of `count` vec4f an input writes each frame (its own arguments). */
export function uniformBlock(ctx: InputBuildContext, count: number, label: string): {buffer: GPUBuffer; write: (values: number[]) => void} {
    const bytes = Math.max(16, count * 16)
    const buffer = ctx.device.createBuffer({size: bytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label})
    ctx.onCleanup(() => buffer.destroy())
    const data = new Float32Array(bytes / 4)
    return {
        buffer,
        write(values) {
            data.fill(0)
            data.set(values.slice(0, data.length))
            ctx.device.queue.writeBuffer(buffer, 0, data)
        },
    }
}

/**
 * The size of a texture that follows the canvas: the canvas times `scale`, shrunk evenly (so it
 * keeps the canvas's proportions) until neither side passes `max` and its area fits `maxPixels`.
 */
export function canvasTextureSize(
    canvas: {width: number; height: number},
    opts: {scale?: number; max?: number; maxPixels?: number},
): {width: number; height: number} {
    const w = Math.max(1, canvas.width * (opts.scale ?? 1))
    const h = Math.max(1, canvas.height * (opts.scale ?? 1))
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
    opts: {scale?: number; fixed?: {width: number; height: number}; format?: GPUTextureFormat; label: string; max?: number; maxPixels?: number; render?: boolean},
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
 * lazily so an input listed later is found once it is built.
 */
export function siblingReads(ctx: InputBuildContext, code: string): ModuleTextureRead[] {
    // The helpers the code calls are linked into its module, so their reads count too.
    const {ids, text} = helperReach(ctx.helpers, code)
    const scanned = blankComments(text)
    const reads: ModuleTextureRead[] = []
    for (const [name, inst] of ctx.siblings()) {
        if (name === ctx.name || !ids.has(name)) continue
        for (const [out, tex] of Object.entries(inst.outputs)) {
            const call = out ? `${name}.${out}` : name
            if (out && !new RegExp(`(?<![\\w.])${name}\\s*\\.\\s*${out}\\b`).test(scanned)) continue
            reads.push({call, texture: tex, by: tex.readBy ?? inst.readBy ?? 'uv'})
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

/** The storage binding size every WebGPU device supports (`maxStorageBufferBindingSize`, 128 MiB). */
export const DEFAULT_BINDING_BYTES = 134_217_728

/** The most bytes one storage buffer binding may hold on this device. */
export function bindableBytes(device: GPUDevice): number {
    return Math.min(device.limits?.maxStorageBufferBindingSize ?? DEFAULT_BINDING_BYTES, device.limits?.maxBufferSize ?? DEFAULT_BINDING_BYTES)
}
