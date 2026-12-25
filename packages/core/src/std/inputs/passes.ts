/**
 * Full-screen passes as inputs: `pass` runs your own WGSL into a texture (at a reduced
 * resolution if you like), `downsample` makes a cheap low-resolution copy of a source, and
 * `directionalBlur` smears a source along a direction.
 */
import type {WgslBody} from '../wgsl'
import {appendCallArgs, createComputeModule, FRAME_FIELDS, helperReach, rewriteForModule, type ModuleTextureRead} from './module'
import {inputReuse, propSnapshot} from './reuse'
import {bodyText, canvasTexture, finiteOption, moduleFor, siblingReads, texelPrelude, uniformBlock, warnUnknownOptions} from './common'
import {bufferOf, structDecls, type BufferHandle} from './compute'
import {authorWarning} from '../authorWarnings'
import {readsIn} from '../wgslSource'
import {
    scalarValue,
    withBuilder,
    type InputNode,
    type InputSource,
    type ScalarArg,
} from './types'

/** The formats a pass may write. `rgba16float` keeps HDR values; `rgba8unorm` halves the memory. */
export type PassFormat = 'rgba16float' | 'rgba8unorm' | 'r32float'

export interface PassInput extends InputNode {
    readonly kind: 'pass'
    readonly body: string
    readonly scale: number | readonly [number, number]
    /** A fixed size in pixels, whatever the canvas. */
    readonly size?: readonly [number, number]
    readonly format: PassFormat
}

/** The longest side of a pass with a fixed `size`. */
const MAX_PASS_SIDE = 4096

/**
 * Your own WGSL, rendered into a texture before the body runs, read by name: `clouds(uv)`. It
 * runs again only when something it reads changes: the clock or the pointer when it names them,
 * a prop it reads, an input or the `child` it reads, or the canvas size. A pass that reads a
 * buffer, or an input that can't say when it changes, runs every frame. The body is like a `paint:` body (it gets `uv`, `time`, props, other inputs,
 * library functions, and returns a `vec4f`), but it runs in a compute pass: no `dpdx`, `fwidth`
 * or `discard`, and `textureSample` becomes `textureSampleLevel` for you. Reading `child` gives
 * the layer inside at this `uv`. Number, colour, position and list props are bound: feed an image
 * or layer in as another input (`downsample(p('map'), {scale: 1})`) and read that by name.
 *
 * `scale` renders at a fraction of the canvas (0.5 is a quarter of the pixels). Use it for
 * expensive work that is smooth anyway: volumetric clouds, a soft height field. `targetSize`
 * (vec2f) is this pass's own size in pixels; use it, not `viewport`, for anything measured in
 * pixels here (one pixel is `1.0 / targetSize.y` in uv). `scale: [x, y]` sets each axis on its
 * own: `[1, 0.1]` keeps every column and a tenth of the rows, for the wide half of a separable
 * blur or a scan along x.
 *
 * `size: [w, h]` fixes the size in pixels instead (1 to 4096 a side), whatever the canvas: a
 * lookup table, a small field, or `[1, 1]` for values worked out once per frame rather than once
 * per pixel (an orbit's position, a fitted camera). Read one exactly with `name.cell(vec2i(0))`.
 *
 * @example
 * ```ts
 * inputs: {clouds: pass(wgsl`return marchClouds(uv, time);`, {scale: 0.5})},
 * paint: wgsl`return clouds(uv);`,
 * ```
 * @example
 * ```ts
 * // Once per frame, not once per pixel.
 * inputs: {sun: pass(wgsl`return vec4f(solveOrbit(time), 0.0, 1.0);`, {size: [1, 1]})},
 * paint: wgsl`return shade(uv, sun.cell(vec2i(0)).xy);`,
 * ```
 * @see downsample, previousFrame
 */
export function pass(body: WgslBody | string, opts: {scale?: number | readonly [number, number]; size?: readonly [number, number]; format?: PassFormat} = {}): PassInput {
    warnUnknownOptions('pass', opts, ['scale', 'size', 'format'])
    const text = bodyText(body)
    const axis = (n: number | undefined) => Math.min(1, Math.max(0.05, finiteOption(n, 1, 'pass: scale')))
    const scale = Array.isArray(opts.scale) ? ([axis(opts.scale[0]), axis(opts.scale[1])] as const) : axis(opts.scale as number | undefined)
    const size = opts.size === undefined ? undefined : passSize(opts.size)
    if (size && opts.scale !== undefined) authorWarning('pass: `size` fixes the size in pixels, so `scale` is ignored')
    const format = opts.format ?? 'rgba16float'
    // Comments don't count: `// no child needed` must not ask for a nested layer.
    // Nor does a local of that name.
    const readsChild = readsIn(text).has('child')
    const node = {
        kind: 'pass' as const, body: text, scale, format,
        ...(size ? {size} : {}),
        // A 32-bit pass can't go through a filtering sampler: reads load its texels exactly.
        ...(format === 'r32float' ? {unfilterable: true} : {}),
        ...(readsChild ? {readsChild: true} : {}),
    }
    return withBuilder(node, (ctx) => {
        const target = canvasTexture(ctx, {scale, ...(size ? {fixed: {width: size[0], height: size[1]}} : {}), format, label: `${ctx.name} (pass)`})
        const reads: ModuleTextureRead[] = siblingReads(ctx, text)
        let prelude = ''
        if (readsChild) {
            const childTex = ctx.source({kind: 'child'})
            if (!childTex) {
                ctx.report('reads `child` but nothing is nested inside this layer')
                return null
            }
            reads.push({call: '_child', texture: childTex})
            prelude = '  let child = _child(uv);\n'
        }
        const mod = moduleFor(ctx)
        // Buffers the body or its helpers name (`flies[i]`) are bound read-only, with their struct types.
        const {ids} = helperReach(ctx.helpers, text)
        const used = [...ctx.siblings()].filter(([name]) => ids.has(name)).map(([, inst]) => bufferOf(inst)).filter((b): b is BufferHandle => !!b)
        // `targetSize`: this pass's own size in pixels (the canvas times `scale`), for pixel maths.
        const fnText = `fn _pass_${ctx.name.replace(/\W/g, '_')}(uv: vec2f, targetSize: vec2f) -> vec4f {\n${prelude}${text}\n}`
        const module = createComputeModule(mod, {
            label: `pass '${ctx.name}'`,
            decls: structDecls(used),
            segments: [{label: `pass '${ctx.name}'`, text: rewriteForModule(fnText, mod, reads), offset: 1 + (prelude ? 1 : 0)}],
            entry: `${texelPrelude('_out')}\n  textureStore(_out, gid.xy, _pass_${ctx.name.replace(/\W/g, '_')}(uv, vec2f(_size)));`,
            resources: [
                {kind: 'storageTexture', name: '_out', format, texture: target.current},
                ...used.map((b) => ({kind: 'storage' as const, name: b.name, type: `array<${b.type.name}>`, access: 'read' as const, buffer: b.buffer})),
            ],
            textureReads: reads,
            workgroup: [8, 8],
        })
        const step = module.step(() => [target.width(), target.height()])
        // What the body and the helpers it reaches read, for the reuse key
        const frameRead = FRAME_FIELDS.filter((name) => ids.has(name))
        const propsRead = [...new Set(mod.propSlots.filter((slot) => ids.has(slot.name)).map((slot) => slot.list?.prop ?? slot.name))]
        const textures = reads.map((r) => r.texture)
        const reuse = inputReuse()
        let runs = 0
        return {
            outputs: {'': {...target, version: () => runs}},
            steps() {
                // A buffer can change without telling anyone; a module still compiling can't run
                if (used.length || !module.ready()) {
                    reuse.reset()
                    runs++
                    return [step]
                }
                // The module reads these as 32-bit floats, so they are compared as that: a pointer
                // velocity easing to rest is the same picture long before its 64-bit value is zero.
                const frameValues = frameRead.map((name) => {
                    const value = ctx.frame.values[name]
                    return typeof value === 'number' ? Math.fround(value) : value.map((x) => Math.fround(x))
                })
                const propValues = propsRead.map((name) => propSnapshot(mod.params.getCpuValue(name)))
                if (reuse.same(textures, [target.width(), target.height(), frameValues, propValues])) return []
                runs++
                return [step]
            },
        }
    })
}

/** A pass's fixed size: two whole numbers of pixels. Anything else is ignored with a warning, as
 *  every `size` was before the option existed (a saved component may carry one). */
function passSize(size: readonly [number, number]): readonly [number, number] | undefined {
    if (!Array.isArray(size) || size.length !== 2 || ![size[0], size[1]].every((n) => typeof n === 'number' && Number.isFinite(n))) {
        authorWarning('pass: `size` is [width, height] in pixels, ignored; to follow the canvas use `scale` (0.05 to 1)')
        return undefined
    }
    const side = (n: number) => Math.max(1, Math.min(MAX_PASS_SIDE, Math.round(n)))
    return [side(size[0]), side(size[1])]
}

export interface DownsampleInput extends InputNode {
    readonly kind: 'downsample'
    readonly source: InputSource
    readonly scale: number
}

/**
 * A smaller copy of a source, box-filtered so it does not alias. Each texel is the average of the
 * whole patch of source it covers, each source texel weighed by how much of it the patch covers,
 * at any scale. Exact up to 128 source texels per output texel on each axis, which a source the
 * size of the canvas never passes (the scale floor of 0.02 is 50 texels). Past that, from a much
 * larger source, the cost is capped at 64 × 64 taps spread evenly across the patch: still
 * normalised, so flat and smooth sources come out right, but fine repeating detail can alias.
 * Read it by name. Use it to make an expensive read cheap: sample
 * the small copy many times instead of the full one.
 *
 * @example
 * ```ts
 * inputs: {small: downsample(child, {scale: 0.25})},
 * ```
 * @see blur, pass
 */
export function downsample(source: InputSource, opts: {scale: number}): DownsampleInput {
    warnUnknownOptions('downsample', opts, ['scale'])
    const scale = Math.min(1, Math.max(0.02, finiteOption(opts.scale, 1, 'downsample: scale')))
    const node = {kind: 'downsample' as const, source, scale}
    return withBuilder(node, (ctx) => {
        const input = ctx.source(source)
        if (!input) return null
        const target = canvasTexture(ctx, {scale, label: `${ctx.name} (downsample)`})
        const mod = moduleFor(ctx)
        const reads: ModuleTextureRead[] = [{call: '_src', texture: input}]
        const module = createComputeModule(mod, {
            label: `downsample '${ctx.name}'`,
            segments: [],
            // One bilinear tap per 2 × 2 source texels across the output texel's footprint, each
            // placed so its blend weighs every texel by its overlap with the footprint: a true box
            // average for any ratio, odd or fractional too. Past 64 taps a side they spread out
            // (`stride`), a bounded-cost approximation: see the JSDoc above.
            decls: `fn _boxPair(i: f32, a: f32, b: f32) -> vec2f {
  let w0 = clamp(min(b, i + 1.0) - max(a, i), 0.0, 1.0);
  let w1 = clamp(min(b, i + 2.0) - max(a, i + 1.0), 0.0, 1.0);
  let w = w0 + w1;
  return vec2f(w, i + 0.5 + w1 / max(w, 1e-6));
}`,
            entry: `${texelPrelude('_out')}
  let srcSize = vec2f(textureDimensions(_t__src));
  let ratio = srcSize / vec2f(_size);
  let a = vec2f(gid.xy) * ratio;
  let b = a + ratio;
  let first = floor(a);
  let n = vec2i(ceil((ceil(b) - first) * 0.5));
  let stride = max(vec2i(1), (n + vec2i(63)) / vec2i(64));
  var c = vec4f(0.0);
  var wsum = 0.0;
  for (var j = 0; j < n.y; j += stride.y) {
    let ty = _boxPair(first.y + 2.0 * f32(j), a.y, b.y);
    for (var i = 0; i < n.x; i += stride.x) {
      let tx = _boxPair(first.x + 2.0 * f32(i), a.x, b.x);
      let w = tx.x * ty.x;
      c += _read__src(vec2f(tx.y, ty.y) / srcSize) * w;
      wsum += w;
    }
  }
  textureStore(_out, gid.xy, c / select(1.0, wsum, wsum > 0.0));`,
            resources: [{kind: 'storageTexture', name: '_out', format: 'rgba16float', texture: target.current}],
            textureReads: reads,
            workgroup: [8, 8],
            includeShared: false,
        })
        const step = module.step(() => [target.width(), target.height()])
        const reuse = inputReuse()
        let runs = 0
        return {
            outputs: {'': {...target, version: () => runs}},
            steps() {
                if (!input.current()) return []
                if (!module.ready()) reuse.reset()
                else if (reuse.same(input, [target.width(), target.height()])) return []
                runs++
                return [step]
            },
        }
    })
}

export interface DirectionalBlurInput extends InputNode {
    readonly kind: 'directionalBlur'
    readonly source: InputSource
    readonly angle: ScalarArg
    readonly length: ScalarArg
}

/**
 * A source smeared along a direction: `angle` in degrees (0 points right, 90 down), `length` in
 * canvas pixels. 32 weighted taps along the streak, at half resolution.
 *
 * @example
 * ```ts
 * inputs: {streak: directionalBlur(child, {angle: p('angle'), length: 60})},
 * ```
 * @see blur
 */
export function directionalBlur(source: InputSource, opts: {angle: ScalarArg; length: ScalarArg}): DirectionalBlurInput {
    warnUnknownOptions('directionalBlur', opts, ['angle', 'length'])
    const node = {kind: 'directionalBlur' as const, source, angle: opts.angle, length: opts.length}
    return withBuilder(node, (ctx) => {
        const input = ctx.source(source)
        if (!input) return null
        const target = canvasTexture(ctx, {scale: 0.5, label: `${ctx.name} (streak)`})
        const args = uniformBlock(ctx, 1, `${ctx.name}:args`)
        const mod = moduleFor(ctx)
        const module = createComputeModule(mod, {
            label: `directionalBlur '${ctx.name}'`,
            segments: [],
            entry: `${texelPrelude('_out')}
  let dir = vec2f(cos(_args.x), sin(_args.x)) * _args.y / max(_f.viewport, vec2f(1.0));
  var acc = vec4f(0.0);
  var wsum = 0.0;
  for (var i = 0; i < 32; i++) {
    let t = (f32(i) + 0.5) / 32.0 - 0.5;
    let w = exp(-t * t * 8.0);
    acc += _read__src(uv + dir * t) * w;
    wsum += w;
  }
  textureStore(_out, gid.xy, acc / wsum);`,
            resources: [
                {kind: 'storageTexture', name: '_out', format: 'rgba16float', texture: target.current},
                {kind: 'uniform', name: '_args', type: 'vec4f', buffer: () => args.buffer},
            ],
            textureReads: [{call: '_src', texture: input}],
            workgroup: [8, 8],
            includeShared: false,
        })
        const step = module.step(() => [target.width(), target.height()])
        const reuse = inputReuse()
        let runs = 0
        return {
            outputs: {'': {...target, version: () => runs}},
            steps() {
                if (!input.current()) return []
                const angle = (scalarValue(node.angle, ctx.params, 0) * Math.PI) / 180
                const length = scalarValue(node.length, ctx.params, 40)
                if (!module.ready()) reuse.reset()
                else if (reuse.same(input, [target.width(), target.height(), angle, length])) return []
                runs++
                // In the dispatch, not here: a write during collection counts as new content
                return [() => args.write([angle, length]), step]
            },
        }
    })
}

// Re-exported for the body lowering, which rewrites `textureSample` the same way in passes.
export {appendCallArgs}
