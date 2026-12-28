/**
 * The grid simulation on the GPU: a field of `vec4f` cells advanced once per frame by a list of
 * steps (built-in ops and your own kernels), with named outputs derived from it. Read the field
 * by its input name (`field(uv)`) and each output by `field.slope(uv)`.
 */
// Maintainer notes. State lives in rgba16float textures (filterable, so a body samples the field
// smoothly). Four slots: `hist` (the state at the end of the frame before last: `readPrev`), `cur`
// (the state at the end of last frame, and then the latest step's output: `read`), and two work
// slots the steps ping-pong through, so neither `hist` nor this frame's starting state is
// overwritten mid-frame. At the end of a frame the starting state becomes `hist`. Each step is
// one compute module per op; inline steps move the slot indices between dispatches, so the
// module's resource getters (read at dispatch time) see the right textures. With `runWhen` the steps
// run for `runFor` frames after a watched thing changes and return nothing otherwise, which lets
// the whole frame rest. Ops are data
// (std/ops.ts); their WGSL is generated here, the one place that needs it.
import type {PropConfig} from '../../types'
import type {GridDeriveOp, GridStepOp, OpArg} from '../ops'
import type {GridSimConfig} from '../sim'
import {noteReuseRollback} from '../../gpu/passManager'
import {authorWarning, closestName} from '../authorWarnings'
import {createComputeModule, createStorageTexture, destroyTexture, helperReach, rewriteForModule, type ModuleTextureRead} from './module'
import {bodyText, finiteOption, floatLiteral, moduleFor, siblingReads} from './common'
import {bufferOf, structDecls, type BufferHandle} from './compute'
import {propSnapshot} from './reuse'
import type {ComputeStep} from '../../gpu/compute'
import type {InputBuildContext, InputInstance, InputTexture} from './types'

/** Cell storage: 16-bit floats by default; `precision: 'full'` stores 32-bit (exact positions). */
function stateFormat(config: GridSimConfig): GPUTextureFormat {
    return config.precision === 'full' ? 'rgba32float' : 'rgba16float'
}

function argExpr(arg: OpArg | undefined, props: Readonly<Record<string, PropConfig<unknown>>>, fallback: number, what: string): string {
    if (arg === undefined) return floatLiteral(fallback, what)
    if (typeof arg === 'number') return floatLiteral(arg, what)
    if (!props[arg.name]) throw new Error(`p('${arg.name}') is not a prop of this component`)
    // The uniform itself, not the bare name: the op bodies declare locals (`c`, `r`, `n`…) that
    // would hide a prop of the same name.
    return `_p.${arg.name}`
}

/** A grid step's per-cell WGSL body (returns the cell's new vec4f). */
function stepBody(op: GridStepOp, props: Readonly<Record<string, PropConfig<unknown>>>): string {
    const lap = `(read(cell + vec2i(1, 0)) + read(cell - vec2i(1, 0)) + read(cell + vec2i(0, 1)) + read(cell - vec2i(0, 1)) - 4.0 * read(cell))`
    switch (op.kind) {
        case 'op.wave':
            return `let c = read(cell);
  let avg = (read(cell + vec2i(1, 0)).x + read(cell - vec2i(1, 0)).x + read(cell + vec2i(0, 1)).x + read(cell - vec2i(0, 1)).x) * 0.5;
  let next = (avg - readPrev(cell).x) * (1.0 - clamp(${argExpr(op.damping, props, 10, `${op.kind}: damping`)}, 0.0, 20.0) * 0.004);
  return vec4f(next, c.yzw);`
        case 'op.splat': {
            const max = floatLiteral(op.amount.max ?? 2, 'op.splat: amount.max')
            return `let c = read(cell);
  let aspectFix = vec2f(f32(gridSize.x) / f32(gridSize.y), 1.0);
  let r = max(${argExpr(op.radius, props, 0.5, `${op.kind}: radius`)} * 0.05, 0.001);
  let d = length((cellUV - pointer) * aspectFix) / r;
  let speed = min(length(pointerVelocity) * dt * 20.0, ${max});
  let push = select(0.0, exp(-d * d * 4.0) * speed, d < 3.0);
  return vec4f(c.x + push, c.yzw);`
        }
        case 'op.diffuse':
            return `return read(cell) + ${lap} * clamp(${argExpr(op.rate, props, 0.5, `${op.kind}: rate`)} * dt * 4.0, 0.0, 0.24);`
        case 'op.decay':
            // An infinite half-life is a decay that never fades.
            if (op.halfLife === Infinity) return 'return read(cell);'
            return `return read(cell) * exp2(-dt / max(${argExpr(op.halfLife, props, 1, 'op.decay: halfLife')}, 0.001));`
        case 'op.reactDiffuse':
            return `let c = read(cell);
  let l = ${lap};
  let a = c.x; let b = c.y;
  let k = clamp(${argExpr(op.speed, props, 1, `${op.kind}: speed`)}, 0.0, 4.0);
  let na = a + (1.0 * l.x - a * b * b + ${argExpr(op.feed, props, 0.055, `${op.kind}: feed`)} * (1.0 - a)) * k;
  let nb = b + (0.5 * l.y + a * b * b - (${argExpr(op.kill, props, 0.062, `${op.kind}: kill`)} + ${argExpr(op.feed, props, 0.055, `${op.kind}: feed`)}) * b) * k;
  return vec4f(clamp(na, 0.0, 1.0), clamp(nb, 0.0, 1.0), c.zw);`
        case 'op.automaton': {
            const hit = (list: readonly number[]) => list.length ? list.map((n) => `n == ${Math.round(n)}`).join(' || ') : 'false'
            return `let c = read(cell);
  var n = 0;
  for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
    if (i == 0 && j == 0) { continue; }
    n += select(0, 1, read(cell + vec2i(i, j)).x > 0.5);
  } }
  let alive = c.x > 0.5;
  let next = select(${hit(op.birth)}, ${hit(op.survive)}, alive);
  return vec4f(select(0.0, 1.0, next), c.yzw);`
        }
        case 'op.heat':
            return `let c = read(cell);
  let spread = ${lap}.x * clamp(${argExpr(op.spread, props, 0.3, `${op.kind}: spread`)} * dt * 4.0, 0.0, 0.24);
  return vec4f(max(0.0, (c.x + spread) * exp(-${argExpr(op.cool, props, 0.4, `${op.kind}: cool`)} * dt)), c.yzw);`
        case 'op.growthFront':
            return `let c = read(cell);
  let reverse = ${argExpr(op.reverse, props, 0, `${op.kind}: reverse`)} > 0.5;
  let n = max(max(read(cell + vec2i(1, 0)).x, read(cell - vec2i(1, 0)).x), max(read(cell + vec2i(0, 1)).x, read(cell - vec2i(0, 1)).x));
  let m = min(min(read(cell + vec2i(1, 0)).x, read(cell - vec2i(1, 0)).x), min(read(cell + vec2i(0, 1)).x, read(cell - vec2i(0, 1)).x));
  let h = fract(sin(dot(vec2f(cell) + time * 0.123, vec2f(12.9898, 78.233))) * 43758.5453);
  let rough = mix(1.0, h * 2.0, clamp(${argExpr(op.roughness, props, 0.5, `${op.kind}: roughness`)}, 0.0, 1.0));
  let chance = clamp(${argExpr(op.rate, props, 6, `${op.kind}: rate`)} * dt * rough, 0.0, 1.0);
  let grown = select(c.x, 1.0, !reverse && c.x < 0.5 && n > 0.5 && h < chance);
  let shrunk = select(grown, 0.0, reverse && c.x > 0.5 && m < 0.5 && h < chance);
  return vec4f(shrunk, c.yzw);`
        case 'op.occupancy':
            return `let c = read(cell);
  if (c.w > 0.0) { return c; }
  var claim = 0.0;
  for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
    let w = read(cell + vec2i(i, j)).w;
    claim = select(claim, w, claim == 0.0 && w > 0.0);
  } }
  return vec4f(c.xyz, claim);`
        case 'op.kernel':
            return op.body
    }
}

function deriveBody(op: GridDeriveOp): string {
    if (op.kind === 'op.gradient') {
        return `return vec4f((read(cell + vec2i(1, 0)).x - read(cell - vec2i(1, 0)).x) * 0.5, (read(cell + vec2i(0, 1)).x - read(cell - vec2i(0, 1)).x) * 0.5, 0.0, 1.0);`
    }
    return op.body
}

/** What `gridSize` reads in a helper a grid body calls: the size of the texture the step writes. */
export const GRID_HELPER_NAMES: ReadonlyMap<string, string> = new Map([['gridSize', 'vec2i(textureDimensions(_out))']])

/** The cell-step prelude every grid module gets: read/readPrev/cellUV/gridSize. */
const GRID_DECLS = `fn read(c: vec2i) -> vec4f { return textureLoad(_cur, clamp(c, vec2i(0), vec2i(textureDimensions(_cur)) - vec2i(1)), 0); }
fn readPrev(c: vec2i) -> vec4f { return textureLoad(_prev, clamp(c, vec2i(0), vec2i(textureDimensions(_prev)) - vec2i(1)), 0); }
fn readLinear(p: vec2f) -> vec4f {
  let q = p * vec2f(textureDimensions(_cur)) - 0.5;
  let i = vec2i(floor(q));
  let f = q - floor(q);
  return mix(mix(read(i), read(i + vec2i(1, 0)), f.x), mix(read(i + vec2i(0, 1)), read(i + vec2i(1, 1)), f.x), f.y);
}`

export function gridSize(config: GridSimConfig): {width: number; height: number} {
    const r = config.resolution
    const [w, h] = Array.isArray(r) ? r : [r as number, r as number]
    const clampSide = (n: number) => Math.max(2, Math.min(2048, Math.round(finiteOption(n, 2, 'simulate.grid: resolution'))))
    return {width: clampSide(w), height: clampSide(h)}
}

/** The names a grid body gets as parameters. */
const CELL_PARAMS = ['cell', 'cellUV', 'gridSize'] as const

/** Frames in a row a `runWhen` grid may start over before its author hears that it never settles. */
const RESTARTS_BEFORE_WARNING = 120

/** What a `runWhen` grid waits on: textures by content version, and values by what they hold. */
interface Watch {
    readonly textures: readonly InputTexture[]
    readonly values: () => unknown[]
    /** True when something changed since the last call that returned true. */
    changed(): boolean
}

/**
 * Resolve `runWhen`. Every image, layer, pass, copy or other grid the bodies read is watched as
 * well as what is listed: the picture a grid worked out is only right for the one it read, and
 * one that arrives a few frames late (a pass still compiling) must not leave it stale. Inputs
 * that change on their own and can't say when (events, particles) are read as they stand.
 */
function watchFor(ctx: InputBuildContext, config: GridSimConfig, reads: readonly ModuleTextureRead[]): Watch | null {
    if (!Array.isArray(config.runWhen)) return null
    const textures = new Set<InputTexture>(reads.map((r) => r.texture).filter((t) => t.version))
    const props: string[] = []
    let canvas = false
    const what = `simulate.grid '${ctx.name}': runWhen`
    for (const name of config.runWhen as readonly string[]) {
        const prop = Object.hasOwn(ctx.props, name) ? ctx.props[name] : undefined
        const sibling = ctx.siblings().get(name)
        if (prop) {
            const type = Array.isArray(prop.ui?.type) ? prop.ui?.type[0] : prop.ui?.type
            if (type === 'video-upload') {
                authorWarning(`${what} can't follow the video '${name}', ignored: it changes every frame`)
            } else if (type === 'image-upload' || type === 'layer') {
                const texture = ctx.source({kind: 'prop', name})
                if (texture) textures.add(texture)
            } else props.push(name)
        } else if (sibling) {
            const versioned = Object.values(sibling.outputs).filter((t) => t.version)
            for (const t of versioned) textures.add(t)
            if (!versioned.length) authorWarning(`${what} can't follow the input '${name}', ignored: it changes on its own, without saying when`)
        } else if (name === 'child') {
            const texture = ctx.source({kind: 'child'})
            if (texture) textures.add(texture)
        } else if (name === 'viewport' || name === 'size') canvas = true
        else {
            const near = closestName(String(name), [...Object.keys(ctx.props), ...ctx.siblings().keys(), 'child', 'viewport'])
            authorWarning(`${what} lists '${name}', which is not a prop, an input listed before it, 'child' or 'viewport', ignored${near ? `; did you mean '${near}'?` : ''}`)
        }
    }
    const list = [...textures]
    const values = () => {
        const size = ctx.canvas()
        return [...props.map((name) => propSnapshot(ctx.params.getCpuValue(name))), ...(canvas ? [size.width, size.height] : [])]
    }
    let last: string | null = null
    return {
        textures: list,
        values,
        changed() {
            // By version alone, unlike `inputReuse`: a grid read here swaps its texture after each
            // of its frames, when the version it was read at has already said so.
            const versions = list.map((t) => t.version!())
            const key = versions.some(Number.isNaN) ? null : JSON.stringify([versions, values()])
            if (key !== null && key === last) return false
            last = key
            noteReuseRollback(() => {
                if (last === key) last = null
            })
            return true
        },
    }
}

/** Build a grid simulation input. */
export function buildGrid(ctx: InputBuildContext, config: GridSimConfig): InputInstance | null {
    const size = gridSize(config)
    const STATE_FORMAT = stateFormat(config)
    const unfilterable = config.precision === 'full'
    const slots = [0, 1, 2, 3].map((i) => createStorageTexture(ctx.params, size, STATE_FORMAT, `${ctx.name} state ${i}`))
    ctx.onCleanup(() => slots.forEach(destroyTexture))
    // `prev` is what readPrev() sees (last frame's starting state), `cur` what read() sees.
    let prev = 0
    let cur = 1
    /** True while `init` runs (frame one, slots 0 and 1 being written). */
    let seeding = false
    let start = 1
    let out = 2
    /** The first work slot (one that is neither `prev` nor `start`) other than `skip`. */
    const workSlot = (skip: number): number => {
        for (let i = 0; i < 4; i++) {
            if (i !== prev && i !== start && i !== skip) return i
        }
        return 0
    }
    /** Frame start: the state at the end of last frame is this frame's start; work slots reset. */
    const beginFrame = () => {
        start = cur
        out = workSlot(-1)
    }
    /** After a step: its output is the latest; the next step writes the other work slot. */
    const advance = () => {
        cur = out
        out = workSlot(cur)
    }
    /** Frame end: this frame's start becomes next frame's history. */
    const endFrame = () => {
        prev = start
    }
    const mod = moduleFor(ctx)
    const allCode = [
        ...config.step.map((s) => (s.kind === 'op.kernel' ? s.body : '')),
        ...Object.values(config.derive).map((d) => (d.kind === 'op.kernel' ? d.body : '')),
        config.init ? bodyText(config.init) : '',
    ]
    const reads = siblingReads(ctx, allCode)
    const watch = watchFor(ctx, config, reads)
    const cellModule = (label: string, body: string, target: () => unknown) => {
        // The buffers this body or its helpers name (`stars[i]`), read-only, with their struct types
        const {ids} = helperReach(ctx.helpers, body, CELL_PARAMS)
        const used = [...ctx.siblings()].filter(([name]) => ids.has(name)).map(([, inst]) => bufferOf(inst)).filter((b): b is BufferHandle => !!b)
        const fnName = `_cell_${label.replace(/\W/g, '_')}`
        return createComputeModule(mod, {
            label: `${ctx.name}: ${label}`,
            decls: [structDecls(used), GRID_DECLS].filter(Boolean).join('\n'),
            segments: [{
                label: `${ctx.name} ${label}`,
                text: rewriteForModule(`fn ${fnName}(cell: vec2i, cellUV: vec2f, gridSize: vec2i) -> vec4f {\n  ${body}\n}`, mod, reads),
                offset: 1,
            }],
            entry: `  let gs = vec2i(textureDimensions(_out));
  if (i32(gid.x) >= gs.x || i32(gid.y) >= gs.y) { return; }
  let cell = vec2i(gid.xy);
  let cellUV = (vec2f(gid.xy) + 0.5) / vec2f(gs);
  textureStore(_out, gid.xy, ${fnName}(cell, cellUV, gs));`,
            resources: [
                // While `init` writes the starting slots, reads point at the two work slots instead:
                // a texture can't be bound for reading and writing in the same pass.
                {kind: 'texture', name: '_cur', texture: () => slots[seeding ? 2 : cur], unfilterable},
                {kind: 'texture', name: '_prev', texture: () => slots[seeding ? 3 : prev], unfilterable},
                {kind: 'storageTexture', name: '_out', format: STATE_FORMAT, texture: target},
                ...used.map((b) => ({kind: 'storage' as const, name: b.name, type: `array<${b.type.name}>`, access: 'read' as const, buffer: b.buffer})),
            ],
            textureReads: reads,
            workgroup: [8, 8],
            // A body gets gridSize as a parameter; a helper it calls reads the same size by name.
            helperNames: GRID_HELPER_NAMES,
        })
    }
    const gridThreads = [size.width, size.height] as const
    const threads = () => gridThreads
    const stepPlan: ComputeStep[] = []
    /** Every module the grid runs: a frame waits until all have compiled (see `steps`). */
    const modules: {ready(): boolean}[] = []
    config.step.forEach((op, i) => {
        const module = cellModule(`step ${i} (${op.kind.replace('op.', '')})`, stepBody(op, ctx.props), () => slots[out])
        modules.push(module)
        const step = module.step(threads)
        const times = op.kind === 'op.kernel' ? op.iterations : 1
        for (let k = 0; k < times; k++) stepPlan.push(step, advance)
    })
    // A grid that can start over clears itself first when it has no `init` of its own
    const initBody = config.init ? bodyText(config.init) : watch ? 'return vec4f(0.0);' : null
    const initModule = initBody !== null ? cellModule('init', initBody, () => slots[out]) : null
    if (initModule) modules.push(initModule)
    const initStep = initModule ? initModule.step(threads) : null
    let initialised = false
    let ready = false

    const derived = Object.entries(config.derive).map(([name, op]) => {
        const target = createStorageTexture(ctx.params, size, STATE_FORMAT, `${ctx.name}.${name}`)
        ctx.onCleanup(() => destroyTexture(target))
        const module = cellModule(`derive ${name}`, deriveBody(op), () => target)
        modules.push(module)
        return {name, target, step: module.step(threads)}
    })

    // With `runWhen`: the frames left of this run, and how many frames it has stepped in all
    const runFor = Math.max(1, Math.round(finiteOption(config.runFor, 1, 'simulate.grid: runFor')))
    let left = 0
    let runs = 0
    let restarts = 0
    /** The canvas size the current result was worked out at. */
    let workedOutAt: string | null = null
    /** Whether an input it reads was still working itself out this frame. Kept, so a grid asking its
     *  inputs `busy` never walks everything above them; they are built, and so stepped, before it. */
    let waiting = false
    /** How many of the run's frames to step now. None while an input it reads is still working itself out. */
    const due = (w: Watch): number => {
        waiting = w.textures.some((t) => t.busy?.())
        if (waiting) return 0
        const before = {left, runs, workedOutAt, prev, cur}
        // A frame that fails is stepped again: from the state it began with, which its steps only read
        noteReuseRollback(() => {
            ({left, runs, workedOutAt, prev, cur} = before)
        })
        if (w.changed()) {
            left = runFor
            initialised = false
            // A new canvas size resizes the pictures a grid reads, so it has to be worked out
            // again, but nothing it shows is new: do the whole run at once. Spread over frames, a
            // window being dragged (or a capture at its own size) would only ever see it begin
            const {width, height} = ctx.canvas()
            const at = `${width}x${height}`
            const resized = workedOutAt !== null && workedOutAt !== at
            workedOutAt = at
            if (resized) {
                left = 0
                runs += runFor
                return runFor
            }
            if (++restarts === RESTARTS_BEFORE_WARNING) {
                authorWarning(`simulate.grid '${ctx.name}': something in runWhen, or an input its steps read, changes every frame, so it starts over every frame`)
            }
        } else restarts = 0
        if (left <= 0) return 0
        left--
        runs++
        return 1
    }
    // Only a grid that holds still says when it changed: the others change every frame
    const settling = watch ? {version: () => runs, busy: () => !ready || left > 0 || waiting} : {}
    const field: InputTexture = {current: () => slots[cur], premultiplied: false, format: STATE_FORMAT, size: () => size, ...settling}
    const outputs: Record<string, InputTexture> = {'': field}
    for (const d of derived) outputs[d.name] = {current: () => d.target, premultiplied: false, format: STATE_FORMAT, size: () => size, ...settling}

    return {
        outputs,
        usesPointer: config.step.some((s) => s.kind === 'op.splat'),
        steps() {
            const steps: ComputeStep[] = []
            // Pipelines compile asynchronously. Until every one of the grid's modules can run,
            // hold the simulation still: a step that isn't ready skips its write, but the slots
            // still rotate, so the state would be swapped for an unwritten texture (wiped), and a
            // step that runs once (init) would lose its only chance.
            if (!ready) {
                if (!modules.every((m) => m.ready())) return []
                ready = true
            }
            const frames = watch ? due(watch) : 1
            if (!frames) return []
            if (!initialised) {
                initialised = true
                // Seed both the starting state and the history, so the first frame has no velocity.
                // Back to slots 0 and 1 first: a restart finds them rotated, and the bodies read 2 and 3.
                if (initStep) steps.push(() => { seeding = true; prev = 0; cur = 1; out = prev }, initStep, () => { out = cur }, initStep, () => { seeding = false })
            }
            for (let i = 0; i < frames; i++) steps.push(beginFrame, ...stepPlan, endFrame)
            for (const d of derived) steps.push(d.step)
            return steps
        },
    }
}
