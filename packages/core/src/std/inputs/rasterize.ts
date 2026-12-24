/**
 * `rasterize`: draw a grid simulation's cells as a deforming sheet of triangles into an
 * offscreen texture, so a body can read what the sheet shows at each pixel: which part of the
 * sheet (`sheet(uv).xy`), how deep it is (`.z`), whether it covers the pixel (`.w`), and which way
 * it faces (`sheet.normal(uv).xyz`). Cloth, folding paper, peeling layers.
 *
 * The component's own output is still one full-screen quad: the triangles only ever land in this
 * texture. No camera, models or scene.
 */
// Maintainer notes. The grid's cells hold positions: `.xy` in uv (y down), `.z` depth in 0–1
// (0 nearest). Every cell is two triangles; the vertex stage collapses those `holes` leaves out to
// a point, so they cost no pixels. One raw render pass per frame with a depth buffer; the vertex
// stage reads the grid with textureLoad. With `samples: 4` that pass draws into 4-sample targets
// and a second one resolves them by hand: the built-in resolve would average the sheet coordinate
// of a front fold with that of the layer behind it, and read a part of the sheet that is neither. Normals come from the
// neighbouring positions; each fragment flips its interpolated normal to face the viewer.
import type {GridSim} from '../sim'
import {authorWarning} from '../authorWarnings'
import {canvasTexture, finiteOption, ownedBufferWriter, warnUnknownOptions} from './common'
import {trackInputPipeline, type ComputeStep} from '../../gpu/compute'
import {frameBatchEncoder, noteBatchRead} from '../../gpu/frameEncoder'
import {rawTimestampWrites} from '../../gpu/gpuTimer'
import {authorError} from '../../gpu/support'
import {withBuilder, type InputNode} from './types'

export interface RasterizeInput extends InputNode {
    readonly kind: 'rasterize'
    readonly grid: GridSim | InputNode
    readonly scale: number
    readonly holes: string | null
    readonly layer: 'near' | 'far'
    readonly samples: 1 | 4
}

const SHADER = (holes: string | null, samples: 1 | 4) => `
@group(0) @binding(0) var grid: texture_2d<f32>;
@group(0) @binding(1) var<uniform> _view: vec4f; // x: the sheet's aspect (width / height)
struct V { @builtin(position) pos: vec4f, @location(0) ${samples > 1 ? '@interpolate(perspective, centroid) ' : ''}sheetUV: vec2f, @location(1) n: vec3f }
fn at(c: vec2i) -> vec3f {
  let d = vec2i(textureDimensions(grid));
  return textureLoad(grid, clamp(c, vec2i(0), d - vec2i(1)), 0).xyz;
}
fn keepCell(cell: vec2i, cellUV: vec2f) -> bool { ${holes ? holes : 'return true;'} }
@vertex fn vs(@builtin(vertex_index) vi: u32) -> V {
  let d = vec2i(textureDimensions(grid));
  let quads = u32(d.x - 1);
  let q = vi / 6u;
  let k = vi % 6u;
  let cx = i32(q % quads);
  let cy = i32(q / quads);
  var off = vec2i(0, 0);
  if (k == 1u || k == 4u) { off = vec2i(1, 0); }
  if (k == 2u || k == 3u) { off = vec2i(0, 1); }
  if (k == 5u) { off = vec2i(1, 1); }
  if (!keepCell(vec2i(cx, cy), vec2f(f32(cx), f32(cy)) / vec2f(d - vec2i(1)))) {
    // All six corners on one point: no area, so nothing is drawn.
    var none: V;
    none.pos = vec4f(0.0, 0.0, 0.0, 1.0);
    return none;
  }
  let c = vec2i(cx, cy) + off;
  let p = at(c);
  // Tangents in true proportions: uv x is stretched by the aspect, so scale it back.
  let sx = vec3f(_view.x, 1.0, 1.0);
  let tx = (at(c + vec2i(1, 0)) - at(c - vec2i(1, 0))) * sx;
  let ty = (at(c + vec2i(0, 1)) - at(c - vec2i(0, 1))) * sx;
  // Left unflipped: flipping each vertex toward the viewer here would make the corner
  // normals of a triangle across a fold point opposite ways, and their blend cancel to zero.
  // The fragment stage flips the interpolated normal instead.
  let nc = cross(vec3f(tx.xy, -tx.z), vec3f(ty.xy, -ty.z));
  let nl = length(nc);
  let n = select(vec3f(0.0, 0.0, 1.0), nc / max(nl, 1e-20), nl > 1e-20);
  var o: V;
  o.pos = vec4f(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, clamp(p.z, 0.0, 1.0), 1.0);
  o.sheetUV = vec2f(c) / vec2f(d - vec2i(1));
  o.n = n;
  return o;
}
struct Out { @location(0) sheet: vec4f, @location(1) normal: vec4f }
@fragment fn fs(v: V) -> Out {
  var o: Out;
  o.sheet = vec4f(v.sheetUV, v.pos.z, 1.0);
  // Toward the viewer per fragment. The guard covers a sheet creased flat back on itself, where
  // the blend of the corner normals can still be (near) zero.
  let n = select(v.n, -v.n, v.n.z < 0.0);
  let len = length(n);
  o.normal = vec4f(select(vec3f(0.0, 0.0, 1.0), n / max(len, 1e-6), len > 1e-6), 1.0);
  return o;
}`

/**
 * Four samples into one: coverage is the share of them the sheet covers, and everything else comes
 * from the single frontmost (or backmost) one. The result is what a plain sample read across the
 * silhouette gives (values blended with the cleared texture), so bodies read both the same way.
 */
const RESOLVE = (layer: 'near' | 'far') => `
@group(0) @binding(0) var sheet: texture_multisampled_2d<f32>;
@group(0) @binding(1) var normal: texture_multisampled_2d<f32>;
struct Out { @location(0) sheet: vec4f, @location(1) normal: vec4f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> Out {
  let px = vec2i(pos.xy);
  var covered = 0.0;
  var best = -1;
  var piece = vec4f(0.0);
  for (var i = 0; i < 4; i++) {
    let s = textureLoad(sheet, px, i);
    if (s.w < 0.5) { continue; }
    covered += 0.25;
    if (best < 0 || s.z ${layer === 'far' ? '>' : '<'} piece.z) { best = i; piece = s; }
  }
  if (best < 0) { return Out(vec4f(0.0, 0.0, 1.0, 0.0), vec4f(0.0, 0.0, 1.0, 0.0)); }
  let n = textureLoad(normal, px, best).xyz;
  return Out(vec4f(piece.xy * covered, mix(1.0, piece.z, covered), covered), vec4f(mix(vec3f(0.0, 0.0, 1.0), n, covered), covered));
}`

/**
 * Draw a grid's cells as a sheet of triangles into a texture. Each cell of `grid` holds a
 * position: `.xy` in uv, `.z` depth (0 nearest, 1 farthest). Read `name(uv)`: `.xy` the sheet's
 * own coordinate at this pixel (0–1 across the grid: cell `c` sits at `vec2f(c) / vec2f(gridSize - 1)`),
 * `.z` depth, `.w` 1 where the sheet covers the pixel (the texture clears to 0, so where a sample
 * straddles the silhouette `.w` is the sheet's share of it: use it as alpha, and `.xy / .w` gives the
 * sheet coordinate back); and `name.normal(uv).xyz`, the facing
 * direction (toward the viewer, in true proportions on any frame shape). Give the grid
 * `precision: 'full'` when cells hold positions: half precision rounds a cloth's small per-frame
 * moves to nothing. `holes` is WGSL returning
 * false for cells to leave out (tears, cut-outs, or the cells joining separate pieces kept in one
 * grid; it sees `cell` and `cellUV`).
 *
 * `layer: 'far'` keeps the farthest part of the sheet at each pixel instead of the nearest: draw the
 * grid twice, once each way, to see the back of a shape through its front. `samples: 4` smooths the
 * silhouette: `.w` becomes the real share of the pixel the sheet covers, while the coordinate, depth
 * and normal still come from one piece of the sheet, so overlapping folds never mix (read the
 * coordinate as `.xy / .w`, as above). It takes four times the memory, about 100 MB more at
 * 1440x900, so keep it for sheets whose edges show.
 *
 * @example
 * ```ts
 * const cloth = simulate.grid({resolution: [64, 48], history: 2, init: wgsl`return vec4f(cellUV, 0.5, 0.0);`, step: [op.kernel(verlet)]})
 * inputs: {cloth, sheet: rasterize(cloth)},
 * effect: wgsl`
 *   let s = sheet(uv);
 *   let c = textureSample(childTexture, childSampler, s.xy / max(s.w, 1e-4));
 *   return c * s.w;
 * `,
 * ```
 */
export function rasterize(grid: GridSim | InputNode, opts: {scale?: number; holes?: string; layer?: 'near' | 'far'; samples?: 1 | 4} = {}): RasterizeInput {
    warnUnknownOptions('rasterize', opts, ['scale', 'holes', 'layer', 'samples'])
    if (opts.layer !== undefined && opts.layer !== 'near' && opts.layer !== 'far') authorWarning(`rasterize: layer is 'near' or 'far', not '${String(opts.layer)}'; using 'near'`)
    if (opts.samples !== undefined && opts.samples !== 1 && opts.samples !== 4) authorWarning(`rasterize: samples is 1 or 4 (what WebGPU draws with), not ${String(opts.samples)}; using 1`)
    const node = {
        kind: 'rasterize' as const,
        grid,
        scale: Math.min(1, Math.max(0.25, finiteOption(opts.scale, 1, 'rasterize: scale'))),
        holes: opts.holes ?? null,
        layer: opts.layer === 'far' ? 'far' as const : 'near' as const,
        samples: opts.samples === 4 ? 4 as const : 1 as const,
        outputNames: ['normal'],
    }
    return withBuilder(node, (ctx) => {
        const source = ctx.source(grid as InputNode)
        if (!source) {
            ctx.report('rasterize: list the grid in inputs before the sheet')
            return null
        }
        const sheet = canvasTexture(ctx, {scale: node.scale, label: `${ctx.name} (sheet)`, render: true})
        const normal = canvasTexture(ctx, {scale: node.scale, label: `${ctx.name} (normal)`, render: true})
        const far = node.layer === 'far'
        const smooth = node.samples === 4
        // The depth buffer and, with samples, the targets drawn into before the resolve
        let owned: {width: number; height: number; textures: GPUTexture[]; views: GPUTextureView[]; bind: GPUBindGroup | null} | null = null
        const dropOwned = () => owned?.textures.forEach((t) => t.destroy())
        ctx.onCleanup(dropOwned)
        const {device} = ctx
        device.pushErrorScope('validation')
        const module = device.createShaderModule({code: SHADER(node.holes, node.samples), label: `${ctx.componentName}: ${ctx.name} (rasterize)`})
        const layout = device.createBindGroupLayout({entries: [
            {binding: 0, visibility: GPUShaderStage.VERTEX, texture: {sampleType: 'unfilterable-float'}},
            {binding: 1, visibility: GPUShaderStage.VERTEX, buffer: {type: 'uniform'}},
        ]})
        const view = device.createBuffer({size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: `${ctx.componentName}: ${ctx.name} (rasterize view)`})
        ctx.onCleanup(() => view.destroy())
        void device.popErrorScope().then((e) => e && authorError(`[shaders] ${ctx.componentName}: rasterize '${ctx.name}': ${e.message.split('\n')[0]}`))
        let pipeline: GPURenderPipeline | null = null
        const compiled = device.createRenderPipelineAsync({
            layout: device.createPipelineLayout({bindGroupLayouts: [layout]}),
            vertex: {module, entryPoint: 'vs'},
            fragment: {module, entryPoint: 'fs', targets: [{format: 'rgba16float'}, {format: 'rgba16float'}]},
            primitive: {topology: 'triangle-list'},
            // -equal: the depth clears to 1 (0 for the far layer), and a sheet drawn right at it must still land.
            depthStencil: {format: 'depth24plus', depthWriteEnabled: true, depthCompare: far ? 'greater-equal' : 'less-equal'},
            multisample: {count: node.samples},
            label: `${ctx.componentName}: ${ctx.name} (rasterize)`,
        }).then((p) => {
            pipeline = p
        })
        const failed = (e: unknown) => authorError(`[shaders] ${ctx.componentName}: rasterize '${ctx.name}' could not be built: ${e instanceof Error ? e.message : String(e)}`)
        trackInputPipeline(compiled, failed)
        let resolver: GPURenderPipeline | null = null
        const resolveLayout = smooth ? device.createBindGroupLayout({entries: [0, 1].map((binding) => (
            {binding, visibility: GPUShaderStage.FRAGMENT, texture: {sampleType: 'unfilterable-float' as const, multisampled: true}}
        ))}) : null
        if (resolveLayout) {
            const resolveModule = device.createShaderModule({code: RESOLVE(node.layer), label: `${ctx.componentName}: ${ctx.name} (rasterize resolve)`})
            trackInputPipeline(device.createRenderPipelineAsync({
                layout: device.createPipelineLayout({bindGroupLayouts: [resolveLayout]}),
                vertex: {module: resolveModule, entryPoint: 'vs'},
                fragment: {module: resolveModule, entryPoint: 'fs', targets: [{format: 'rgba16float'}, {format: 'rgba16float'}]},
                primitive: {topology: 'triangle-list'},
                label: `${ctx.componentName}: ${ctx.name} (rasterize resolve)`,
            }).then((p) => {
                resolver = p
            }), failed)
        }
        const raw = (t: unknown) => ctx.root.unwrap(t as never) as unknown as GPUTexture
        // A view per attachment texture and a bind group per grid texture, kept for as long as
        // the texture lives: the grid swaps between a few textures and the targets only change
        // on a resize, so a frame makes none of them again.
        const views = new WeakMap<object, GPUTextureView>()
        const viewOf = (texture: unknown): GPUTextureView => {
            let v = views.get(texture as object)
            if (!v) {
                v = raw(texture).createView()
                views.set(texture as object, v)
            }
            return v
        }
        const binds = new WeakMap<object, GPUBindGroup>()
        const bindFor = (gridTex: unknown): GPUBindGroup => {
            let bind = binds.get(gridTex as object)
            if (!bind) {
                bind = device.createBindGroup({layout, entries: [{binding: 0, resource: raw(gridTex).createView()}, {binding: 1, resource: {buffer: view}}]})
                binds.set(gridTex as object, bind)
            }
            return bind
        }
        const viewData = new Float32Array(4)
        const sendView = ownedBufferWriter(device, view, viewData)
        const targetsFor = (width: number, height: number) => {
            if (owned && owned.width === width && owned.height === height) return owned
            dropOwned()
            const make = (format: GPUTextureFormat, usage: number) => device.createTexture({size: [width, height], format, usage, sampleCount: node.samples})
            const textures = [make('depth24plus', GPUTextureUsage.RENDER_ATTACHMENT)]
            if (smooth) for (let i = 0; i < 2; i++) textures.push(make('rgba16float', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING))
            const made = textures.map((t) => t.createView())
            const bind = resolveLayout ? device.createBindGroup({layout: resolveLayout, entries: [{binding: 0, resource: made[1]!}, {binding: 1, resource: made[2]!}]}) : null
            return (owned = {width, height, textures, views: made, bind})
        }
        const label = `${ctx.name} (rasterize)`
        const draw: ComputeStep = (timer) => {
            const gridTex = source.current()
            if (!pipeline || !gridTex || (smooth && !resolver)) return
            const w = sheet.width()
            const h = sheet.height()
            const targets = targetsFor(w, h)
            const g = source.size()
            const quads = Math.max(0, (g.width - 1) * (g.height - 1))
            viewData[0] = w / Math.max(1, h)
            sendView()
            const bind = bindFor(gridTex)
            // On the frame's encoder when one is open (a profiled frame times each pass on an
            // encoder of its own): it runs in sequence with the grid steps recorded before it
            const shared = timer ? null : frameBatchEncoder(device)
            const enc = shared ?? device.createCommandEncoder({label})
            const pass = enc.beginRenderPass({
                colorAttachments: [
                    {view: smooth ? targets.views[1]! : viewOf(sheet.current()), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 1, 0]},
                    {view: smooth ? targets.views[2]! : viewOf(normal.current()), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 1, 0]},
                ],
                depthStencilAttachment: {view: targets.views[0]!, depthLoadOp: 'clear', depthClearValue: far ? 0 : 1, depthStoreOp: 'discard'},
                timestampWrites: rawTimestampWrites(ctx.root, timer, label),
            })
            pass.setPipeline(pipeline)
            pass.setBindGroup(0, bind)
            pass.draw(quads * 6)
            pass.end()
            if (shared) noteBatchRead(device, view)
            else device.queue.submit([enc.finish()])
        }
        const resolve: ComputeStep = (timer) => {
            if (!resolver || !owned?.bind) return
            const shared = timer ? null : frameBatchEncoder(device)
            const enc = shared ?? device.createCommandEncoder({label: `${label} resolve`})
            const pass = enc.beginRenderPass({
                colorAttachments: [sheet, normal].map((t) => ({view: viewOf(t.current()), loadOp: 'clear' as const, storeOp: 'store' as const, clearValue: [0, 0, 1, 0]})),
                timestampWrites: rawTimestampWrites(ctx.root, timer, `${label} resolve`),
            })
            pass.setPipeline(resolver)
            pass.setBindGroup(0, owned.bind)
            pass.draw(3)
            pass.end()
            if (!shared) device.queue.submit([enc.finish()])
        }
        const steps = smooth ? [draw, resolve] : [draw]
        return {
            outputs: {
                '': sheet,
                normal,
            },
            steps() {
                return steps
            },
        }
    })
}
