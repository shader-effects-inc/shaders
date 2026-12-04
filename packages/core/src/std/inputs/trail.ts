/**
 * `pointerTrail`: where the pointer has been, and how recently, as a field. 1 where it is now,
 * fading to 0 behind it. Cursor heat, comet tails, wipe-to-reveal.
 */
import type {GridSimConfig} from '../sim'
import type {PropRef} from '../values'
import {buildGrid} from './grid'
import {isPropRef, withBuilder, type InputNode} from './types'

/** A number, or a prop read live each frame (`p('reach')`). */
type TrailArg = number | PropRef

export interface PointerTrailInput extends InputNode {
    readonly kind: 'pointerTrail'
    readonly decay: TrailArg
    readonly radius: TrailArg
    readonly resolution: number
}

/**
 * The pointer's recent path as a field in `.x` (0–1), read by name: `trail(uv).x`. `decay` is
 * how many seconds a mark takes to halve; `radius` the brush size as a fraction of the height.
 * Both take a number or a prop (`p('reach')`), read live each frame.
 *
 * @example
 * ```ts
 * inputs: {trail: pointerTrail({decay: 0.6, radius: 0.04})},
 * effect: wgsl`return mix(child, vec4f(1.0, 0.4, 0.1, 1.0), trail(uv).x);`,
 * ```
 */
export function pointerTrail(opts: {decay?: number | PropRef; radius?: number | PropRef; resolution?: number} = {}): PointerTrailInput {
    const node = {
        kind: 'pointerTrail' as const,
        decay: isPropRef(opts.decay) ? opts.decay : Math.max(0.01, Number(opts.decay ?? 0.6)),
        radius: isPropRef(opts.radius) ? opts.radius : Math.max(0.002, Number(opts.radius ?? 0.04)),
        resolution: Math.max(32, Math.min(1024, Math.round(opts.resolution ?? 256))),
    }
    return withBuilder(node, (ctx) => {
        // A prop is named bare in the kernel body; the module rewrites it to the live uniform.
        const arg = (a: TrailArg, what: string, min: number): string => {
            if (isPropRef(a)) {
                if (!ctx.props[a.name]) throw new Error(`pointerTrail: ${what}: p('${a.name}') is not a prop of this component`)
                return `max(${a.name}, ${min})`
            }
            const n = Number(a)
            return Number.isInteger(n) ? `${n}.0` : String(n)
        }
        const canvas = ctx.canvas()
        const aspect = canvas.width / Math.max(1, canvas.height)
        const config: GridSimConfig = {
            resolution: aspect >= 1 ? [node.resolution, Math.round(node.resolution / aspect)] : [Math.round(node.resolution * aspect), node.resolution],
            history: 1,
            derive: {},
            step: [{
                kind: 'op.kernel',
                iterations: 1,
                // Every cell keeps last frame's pointer in .zw (and .y = 1 once it's set), so the
                // brush is swept from there to here as a capsule. A single disc per frame left a
                // row of dots behind a fast pointer. A jump longer than a quarter of the frame (the
                // pointer leaving and coming back elsewhere) draws only the disc at the new spot.
                body: `let c = read(cell);
  let a = vec2f(f32(gridSize.x) / f32(gridSize.y), 1.0);
  let moving = select(0.0, 1.0, length(pointerVelocity) > 0.02 || pointerDown > 0.5);
  let prev = select(pointer, c.zw, c.y > 0.5);
  let seg = (pointer - prev) * a;
  let pa = (cellUV - prev) * a;
  let h = select(clamp(dot(pa, seg) / max(dot(seg, seg), 1e-8), 0.0, 1.0), 1.0, length(seg) > 0.25);
  let d = length(pa - seg * h) / ${arg(node.radius, 'radius', 0.002)};
  let mark = (1.0 - smoothstep(0.6, 1.0, d)) * moving;
  return vec4f(max(c.x * exp2(-dt / ${arg(node.decay, 'decay', 0.01)}), mark), 1.0, pointer.x, pointer.y);`,
            }],
        }
        const inst = buildGrid(ctx, config)
        return inst ? {...inst, usesPointer: true} : null
    })
}
