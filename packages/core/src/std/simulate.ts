/**
 * Simulations the engine runs for you. List one in a definition's `inputs` and read it in WGSL by
 * name. The engine owns the state, the frame-to-frame swap, the first-frame seed, the pointer, the
 * clock and the dispatch; you write only what is particular to your effect.
 *
 * - `simulate.grid`: a field of `vec4f` cells advanced by steps (`op.*` or your own kernels).
 * - `simulate.particles`: thousands of points that move, drawn into a texture.
 * - `simulate.fluid`: a real fluid solve carrying coloured dye.
 */
// Maintainer notes. Module namespace (`export * as simulate`), so each simulation's GPU builder
// is only bundled when its word is used. `grid` keeps returning a `GridSim` (CursorRipples'
// `displaceBy` reads `sim.config`), with the input builder attached under the build symbol.
import {GridSim, type GridSimConfig, type GridSimInit} from './sim'
import {withBuilder, type InputNode} from './inputs/types'
import {buildGrid} from './inputs/grid'
import {warnUnknownOptions} from './inputs/common'

import {particlesInput, type ParticlesInput} from './inputs/particles'
import {fluidInput, type FluidInput} from './inputs/fluid'

/**
 * A grid of `vec4f` cells advanced once per frame by `step`, with named outputs in `derive`.
 * Read the grid in WGSL as `name(uv)` (bilinear between cell centres) and an output as
 * `name.output(uv)`.
 *
 * - `resolution`: cells per side of a square grid, or `[width, height]` (it does not follow the
 *   frame's shape: give `[w, h]` in the frame's proportions). Its cost is fixed, whatever the canvas size.
 * - `history: 2` lets steps read last frame's state with `readPrev` (a wave, or Verlet motion).
 * - `precision: 'full'` stores 32-bit cells, for positions and anything that moves by tiny amounts.
 * - `init` seeds every cell once: a WGSL body returning `vec4f` that sees `cell`, `cellUV` (the
 *   cell's centre, 0–1), `gridSize`, props, helpers and library functions.
 * - `step` runs in order every frame: `op.*` steps and your own `op.kernel` bodies. A kernel reads
 *   the grid (`read`, `readPrev`, `readLinear`), the built-ins (`dt` follows the layer's Speed),
 *   props, helpers and other inputs by name (`clicks(i)`, another grid's `field(uv)`).
 *   A buffer's records read as `stars[i]`.
 * - Besides `name(uv)`, read one cell exactly with `name.cell(vec2i(x, y))` (clamped to the edge),
 *   the size in cells with `name.size` (`vec2f`), and a curve through the cells, softened a
 *   little, with `name.smooth(uv)`: use it for a slope or a height field, where `name(uv)` shows
 *   its straight lines between cells. Outputs read the same ways (`name.slope.cell(c)`), as do
 *   other inputs you can sample.
 * - `runWhen: ['photo', 'detail']` works the grid out once and keeps it (a reading of an image, a
 *   distance field, a layout), costing nothing until a listed prop, image, input or the canvas
 *   size (`'viewport'`) changes; then it starts again from `init`. `runFor` is how many frames the
 *   steps run each time (default 1); `op.kernel(body, {iterations})` repeats a step within one.
 *   Another `runWhen` grid the steps read is waited for, and an image, layer, pass or copy they
 *   read counts as listed. A new canvas size starts it again only when `'viewport'` is listed or
 *   something it reads is drawn at the canvas size; the whole run is then redone within one frame.
 * - Revising the component restarts the grid from `init`; a capture continues it.
 *
 * @example
 * ```ts
 * inputs: {
 *   field: simulate.grid({
 *     resolution: 256, history: 2,
 *     step: [op.wave({damping: p('decay')}), op.splat({at: pointer(), amount: pointerSpeed({max: 2}), radius: p('radius')})],
 *     derive: {slope: op.gradient()},
 *   }),
 * },
 * effect: wgsl`return textureSample(childTexture, childSampler, uv + field.slope(uv).xy * intensity);`,
 * ```
 * @example
 * ```ts
 * // A photo's brightness spread out over 24 frames, then kept until the photo changes.
 * inputs: {
 *   small: downsample(p('photo'), {scale: 0.25}),
 *   field: simulate.grid({
 *     resolution: [160, 90], runWhen: ['photo'], runFor: 24,
 *     init: wgsl`return vec4f(dot(small(cellUV).rgb, vec3f(0.2126, 0.7152, 0.0722)), 0.0, 0.0, 1.0);`,
 *     step: [op.diffuse({rate: 0.5})],
 *   }),
 * },
 * ```
 * @see op, displaceBy
 */
export function grid(config: GridSimInit): GridSim & InputNode {
    warnUnknownOptions('simulate.grid', config, ['resolution', 'history', 'precision', 'init', 'step', 'derive', 'rest', 'runWhen', 'runFor'])
    const full: GridSimConfig = {...config, history: config.history ?? 1, derive: config.derive ?? {}}
    if (full.history !== 1 && full.history !== 2) throw new Error('simulate.grid: history must be 1 or 2')
    const sim = new GridSim(full)
    return withBuilder(sim, (ctx) => buildGrid(ctx, full))
}

/**
 * Thousands of moving points drawn into a texture, read by name in WGSL.
 *
 * - `count` (number or prop) up to `max`; `mobile: {max}` caps it on phones.
 * - `forces`: data, e.g. `[{gravity: 0.3}, {drag: 0.5}, {cursor: 1}, {wind: 0.4}]`. Every strength (and
 *   `radius`, `scale`) takes a number or a prop, `{spring: p('pull')}`, read live, so sliders drive the
 *   physics. Forces: `gravity`, `drag` (settling), `spring` (back to the spawn point), `cursor`
 *   (pushed from the pointer while one is over the canvas), `wander` (each particle jiggles on its
 *   own), `wind` (a shared flow), `vortex`, `orbit`, `separate`.
 * - `spawn`: `'scatter'` (default), `'ring'`, `'edge'`, `'atPointer'`, `{fromShape: source}` (a
 *   texture's opaque area, e.g. `samplePoints` or a layer prop), or a WGSL body returning a
 *   `Particle` (it sees `index` and `rand: vec4f`).
 * - `step`: WGSL run per particle per frame with `var p: Particle` in scope (and `index`, `rand`).
 *   Forces are applied before it; after it the engine adds `vel * dt` to `pos` and `dt` to `age`.
 *   A particle is `struct Particle { pos: vec2f, vel: vec2f, home: vec2f, age: f32, life: f32,
 *   seed: f32, alive: f32, data: vec2f, color: vec4f }`: `pos`, `vel` and `home` (where it spawned,
 *   what `spring` pulls back to) in uv, `age` and `life` in seconds, `seed` 0–1, `alive` 0 or 1,
 *   `data` yours. A dead particle, or one older than its `life`, respawns.
 * - `lifetime: {seconds, jitter}` respawns particles as they age out.
 * - `draw`: WGSL returning `Point(pos, sizePx, color)` per particle: `pos` in uv, `sizePx` in pixels
 *   of the texture points land in, `color` a `vec4f` added in (rgb and alpha both summed), e.g.
 *   `return Point(p.pos, 2.0, vec4f(col * b, b));`. It sees `p`, `index` and `targetSize` (vec2f,
 *   that texture's size in pixels): scale sizes by `targetSize.y / 1080.0` so a field looks the
 *   same at every canvas size and in captures. Without a state (no spawn, step or forces) it sees
 *   only `index` and `targetSize`: the formula-driven mode. Without `draw`, each particle is a
 *   2 px point in its own `color`.
 * - `splat`: `'soft'` (default: a round footprint `size` pixels wide, at most 16, fading from the
 *   centre) or `'point'` (1 px). A soft point's `color` is its peak; `normalize: true` keeps its
 *   total light the same at every size.
 * - `resolution` (0.25–1, default 1) sizes the texture points land in, and its resolve, as a share
 *   of the canvas: cheaper, and softer.
 * - Read the result by name, `name(uv)`: `.rgb` the summed colour, `.a` the summed alpha (at most 1).
 * - `neighbors: {radius}` lets `step` read `crowd(p)` and `crowdSlope(p)`: how crowded a spot is.
 *
 * @example
 * ```ts
 * inputs: {
 *   motes: simulate.particles({count: 20000, forces: [{wind: 0.4}, {cursor: 1}, {drag: 0.6}], lifetime: {seconds: 6, jitter: 0.5}, splat: 'soft'}),
 * },
 * paint: wgsl`return motes(uv);`,
 * ```
 */
export function particles(opts: Parameters<typeof particlesInput>[0]): ParticlesInput {
    return particlesInput(opts)
}

/**
 * A fluid solve with coloured dye.
 *
 * - `velocity` / `dye.res`: grid sizes (cells on the long side). 256 / 512 is a good start.
 * - `dye.space: 'oklab'` carries the dye in OKLab, so colours mix cleanly instead of going muddy.
 * - `forces`: WGSL returning a `vec2f` acceleration for this cell (uv per second²). It sees
 *   `cellUV`, `velocity` (this cell's), `dye` (this cell's colour), and everything a body sees.
 * - `inject`: WGSL returning a `vec4f` of dye to add this frame at this cell (premultiplied: the
 *   alpha is how much). It sees `dye`, the cell's dye before this frame's addition (straight
 *   linear colour, alpha how much), so a spout can top up to a set thickness:
 *   `return vec4f(color.rgb, 1.0) * max(target - dye.a, 0.0)`. `isNew(period)` is true on the
 *   first frame of each `period`-second slot: use it to add a drop once instead of every frame.
 * - `init`: WGSL returning the dye's first state at this cell (straight linear colour, alpha how
 *   much), written once when the fluid starts: a pool that's already full.
 * - `stir`, `dissipation` and `drain.floor` take a number or a prop (`stir: p('smear')`), read
 *   live each frame.
 * - `stir`: how hard the pointer pushes the fluid (0 turns it off; default 1). A drag swirls it;
 *   for clicks, read `events('click')` in `inject` and add dye where they land.
 * - `boundary.floor: 'solid'` makes the bottom a wall dye piles up against (paint pooling);
 *   `boundary.walls: 'solid'` does the same at the sides. `drain.floor` removes that much dye per
 *   second near the floor so the canvas never fills.
 * - `dissipation`: how fast the flow's motion dies away (default 0.2; 0 keeps it swirling, higher
 *   feels thicker). The dye itself never fades; `drain` removes it.
 * - `pressureIterations`: solver accuracy (default 20); more keeps swirls tighter, at a cost.
 * - Read the dye as `ink(uv)`: straight-alpha colour, alpha how much dye is there (in OKLab mode it
 *   comes back as ordinary linear colour). `ink.velocity(uv).xy` is the flow, in uv per second.
 *   Shade from the dye's alpha (its slope gives a surface normal) for a thick, glossy look.
 * - The solve runs at a fixed size, so its cost doesn't grow with the canvas; `dt` follows Speed.
 *
 * @example
 * ```ts
 * inputs: {
 *   ink: simulate.fluid({
 *     velocity: 256, dye: {res: 512, space: 'oklab'}, boundary: {floor: 'solid'}, drain: {floor: 0.05},
 *     forces: wgsl`return vec2f(0.0, gravity * dye.a);`,
 *     inject: wgsl`
 *       let id = floor(time * drops);
 *       let at = vec2f(hash11(id), 0.08);
 *       let k = select(0.0, 1.0, isNew(1.0 / drops)) * (1.0 - smoothstep(0.0, 0.03, distance(cellUV, at)));
 *       return colors(hash11(id + 1.0)) * k;
 *     `,
 *   }),
 * },
 * paint: wgsl`return ink(uv);`,
 * ```
 */
export function fluid(opts: Parameters<typeof fluidInput>[0] = {}): FluidInput {
    return fluidInput(opts)
}
