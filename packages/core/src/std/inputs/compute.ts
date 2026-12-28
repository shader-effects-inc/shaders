/**
 * The raw compute tier: records (`struct`), storage buffers of them (`buffer`), and your own
 * compute passes over them (`kernel`). For anything the simulation words do not cover. The
 * engine still owns the bind groups, workgroup sizes, bounds checks and dispatch.
 */
// Maintainer notes. A buffer is an input with no texture outputs; it exposes its GPU buffer to
// sibling kernels, which bind every buffer their code names as `var<storage, read_write>`. A
// kernel runs once per element of the buffer it is `over` (index in `index`), or once per cell of
// a grid size (`cell: vec2i`), every frame, or once (`when: 'init'`, again on resize).
import type {WgslBody} from '../wgsl'
import {createComputeModule, helperReach, rewriteForModule, type ModuleResource} from './module'
import {bindableBytes, bodyText, DEFAULT_BINDING_BYTES, finiteOption, moduleFor, ownedBufferWriter, siblingReads} from './common'
import {scalarValue, withBuilder, type InputBuildContext, type InputInstance, type InputNode, type ScalarArg} from './types'

/** The field types a `struct` may hold. */
export type StructFieldType =
    | 'f32' | 'i32' | 'u32'
    | 'vec2f' | 'vec3f' | 'vec4f'
    | 'vec2i' | 'vec3i' | 'vec4i'
    | 'vec2u' | 'vec3u' | 'vec4u'

/** A record type, by name, for buffers and kernels. */
export interface StructType {
    readonly kind: 'struct'
    readonly name: string
    readonly fields: Readonly<Record<string, StructFieldType>>
}

/**
 * Declare a record type. The engine writes the WGSL `struct` for you and sizes buffers from it,
 * so it is type-checked in TypeScript and identical in every pass that uses it.
 *
 * @example
 * ```ts
 * const Star = struct('Star', {pos: 'vec3f', vel: 'vec3f', heat: 'f32'})
 * ```
 * @see buffer, kernel
 */
export function struct(name: string, fields: Record<string, StructFieldType>): StructType {
    if (!/^[A-Z][A-Za-z0-9_]*$/.test(name)) throw new Error(`struct('${name}'): use a capitalised WGSL type name, e.g. 'Particle'`)
    if (Object.keys(fields).length === 0) throw new Error(`struct('${name}'): give it at least one field`)
    return {kind: 'struct', name, fields}
}

const FIELD_SIZE: Record<StructFieldType, {size: number; align: number}> = {
    f32: {size: 4, align: 4}, i32: {size: 4, align: 4}, u32: {size: 4, align: 4},
    vec2f: {size: 8, align: 8}, vec2i: {size: 8, align: 8}, vec2u: {size: 8, align: 8},
    vec3f: {size: 12, align: 16}, vec3i: {size: 12, align: 16}, vec3u: {size: 12, align: 16},
    vec4f: {size: 16, align: 16}, vec4i: {size: 16, align: 16}, vec4u: {size: 16, align: 16},
}

/** The byte stride of one element in a storage array of this struct. */
export function structStride(type: StructType): number {
    let offset = 0
    let align = 4
    for (const t of Object.values(type.fields)) {
        const f = FIELD_SIZE[t]
        offset = Math.ceil(offset / f.align) * f.align + f.size
        align = Math.max(align, f.align)
    }
    return Math.ceil(offset / align) * align
}

/** The WGSL declaration of a struct type. */
export function structWgsl(type: StructType): string {
    return `struct ${type.name} {\n${Object.entries(type.fields).map(([n, t]) => `  ${n}: ${t},`).join('\n')}\n}`
}

/**
 * The WGSL struct declarations for the buffers a module binds, one per struct name. Two buffers
 * may share a name only with the same fields; otherwise one declaration would shadow the other.
 */
export function structDecls(used: readonly BufferHandle[]): string {
    const seen = new Map<string, {type: StructType; buffer: string}>()
    for (const b of used) {
        const first = seen.get(b.type.name)
        if (!first) seen.set(b.type.name, {type: b.type, buffer: b.name})
        else if (structWgsl(first.type) !== structWgsl(b.type)) {
            throw new Error(`buffers '${first.buffer}' and '${b.name}' use different structs both named '${b.type.name}': give each its own name`)
        }
    }
    return [...seen.values()].map((x) => structWgsl(x.type)).join('\n')
}

export interface BufferInput extends InputNode {
    readonly kind: 'buffer'
    readonly type: StructType
    readonly count: ScalarArg
    readonly max: number
}

/** A storage buffer a sibling kernel can read and write. */
export interface BufferHandle {
    readonly name: string
    readonly type: StructType
    readonly buffer: () => GPUBuffer
    /** How many elements are live this frame (≤ the allocated `max`). */
    readonly count: () => number
}

const buffers = new WeakMap<InputInstance, BufferHandle>()

/** Invocations per workgroup of a kernel over a buffer. */
const BUFFER_WORKGROUP = 64

/** The buffer an input instance owns, if it is a buffer. */
export function bufferOf(instance: InputInstance | undefined): BufferHandle | undefined {
    return instance ? buffers.get(instance) : undefined
}

/**
 * A storage buffer of `count` records of a `struct` type, zero-filled. Kernels name it in their
 * WGSL to read and write it (`stars[index].pos`). `count` may be a prop (with `max` the most it
 * can grow to); only the first `count` records are processed each frame.
 *
 * @example
 * ```ts
 * const Star = struct('Star', {pos: 'vec2f', vel: 'vec2f'})
 * inputs: {
 *   stars: buffer(Star, p('count'), {max: 65536}),
 *   move: kernel(wgsl`stars[index].pos += stars[index].vel * dt;`, {over: 'stars'}),
 * },
 * ```
 * @see kernel, struct
 */
export function buffer(type: StructType, count: ScalarArg, opts: {max?: number} = {}): BufferInput {
    const max = Math.max(1, Math.floor(finiteOption(opts.max ?? (typeof count === 'number' ? finiteOption(count, 65536, 'buffer: count') : undefined), 65536, 'buffer: max')))
    if (max > 1 << 22) throw new Error(`buffer: ${max} records is more than the 4,194,304 a buffer may hold`)
    const stride = structStride(type)
    // Every GPU can bind 128 MiB (the WebGPU default, and all the device asks for).
    if (stride * max > DEFAULT_BINDING_BYTES) {
        throw new Error(`buffer: ${max} ${type.name} records take ${stride * max} bytes, more than the ${DEFAULT_BINDING_BYTES} a buffer may bind (at most ${Math.floor(DEFAULT_BINDING_BYTES / stride)} of them)`)
    }
    const node = {kind: 'buffer' as const, type, count, max}
    return withBuilder(node, (ctx) => {
        // A device handed in from outside may bind less than the default.
        const limit = bindableBytes(ctx.device)
        if (stride * max > limit) {
            ctx.report(`${max} ${type.name} records take ${stride * max} bytes, more than this GPU can bind (${limit})`)
            return null
        }
        const gpu = ctx.device.createBuffer({size: Math.max(16, stride * max), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: `${ctx.componentName}:${ctx.name}`})
        ctx.onCleanup(() => gpu.destroy())
        const instance: InputInstance = {outputs: {}, steps: () => []}
        buffers.set(instance, {
            name: ctx.name,
            type,
            buffer: () => gpu,
            count: () => Math.max(0, Math.min(max, Math.floor(scalarValue(count, ctx.params, max)))),
        })
        return instance
    })
}

export interface KernelInput extends InputNode {
    readonly kind: 'kernel'
    readonly body: string
    /** The buffer (by its `inputs` name) to run once per element of, or a fixed grid size. */
    readonly over: string | readonly [number, number]
    readonly iterations: number
    readonly when: 'frame' | 'init'
}

/** The longest side of a kernel's grid: 65,535 workgroups of 8 (what every GPU can dispatch). */
const MAX_GRID_SIDE = 65535 * 8

/**
 * Your own compute pass. Over a buffer (`over: 'stars'`) it runs once per live element with
 * `index: u32`; over a grid size (`over: [64, 64]`) once per cell with `cell: vec2i`. It reads and
 * writes every buffer it names, reads other inputs by name (`soft(p)`), and sees number, colour and position props,
 * built-ins (`time`, `dt`, `pointer`…), library functions and helpers. `iterations` repeats it
 * within a frame; `when: 'init'` runs it once, to seed a buffer (and again after a resize).
 *
 * @example
 * ```ts
 * move: kernel(wgsl`
 *   var s = stars[index];
 *   s.vel += (pointer - s.pos) * dt;
 *   s.pos += s.vel * dt;
 *   stars[index] = s;
 * `, {over: 'stars'}),
 * ```
 * @tip A kernel has no return value: write your results into a buffer.
 * @see buffer, struct, simulate
 */
export function kernel(
    body: WgslBody | string,
    opts: {over: string | readonly [number, number]; iterations?: number; when?: 'frame' | 'init'},
): KernelInput {
    const text = bodyText(body)
    const iterations = Math.max(1, Math.min(64, Math.round(finiteOption(opts.iterations, 1, 'kernel: iterations'))))
    if (typeof opts.over !== 'string') {
        const [w, h] = opts.over
        if (![w, h].every((n) => Number.isInteger(n) && n > 0 && n <= MAX_GRID_SIDE)) {
            throw new Error(`kernel: over: [${w}, ${h}] must be two whole numbers from 1 to ${MAX_GRID_SIDE}`)
        }
    }
    const node = {kind: 'kernel' as const, body: text, over: opts.over, iterations, when: opts.when ?? 'frame'}
    return withBuilder(node, (ctx) => buildKernel(ctx, node))
}

function buildKernel(ctx: InputBuildContext, node: {body: string; over: string | readonly [number, number]; iterations: number; when: 'frame' | 'init'}): InputInstance | null {
    // Buffers the kernel names, directly or through the helpers it calls (they link in with it).
    const {ids} = helperReach(ctx.helpers, node.body)
    const used: BufferHandle[] = []
    for (const [name, inst] of ctx.siblings()) {
        const handle = bufferOf(inst)
        if (handle && (ids.has(name) || node.over === name)) used.push(handle)
    }
    let over: BufferHandle | null = null
    if (typeof node.over === 'string') {
        over = used.find((b) => b.name === node.over) ?? null
        if (!over) {
            ctx.report(`over: '${node.over}' is not a buffer listed in inputs (list the buffer before the kernel)`)
            return null
        }
    }
    const structs = structDecls(used)
    const reads = siblingReads(ctx, node.body)
    const mod = moduleFor(ctx)
    const resources: ModuleResource[] = used.map((b) => ({
        kind: 'storage' as const,
        name: b.name,
        type: `array<${b.type.name}>`,
        access: 'read_write' as const,
        buffer: b.buffer,
    }))
    const countBuffer = ctx.device.createBuffer({size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: `${ctx.name}:count`})
    ctx.onCleanup(() => countBuffer.destroy())
    resources.push({kind: 'uniform', name: '_k', type: 'vec4u', buffer: () => countBuffer})
    const grid = Array.isArray(node.over) ? (node.over as readonly [number, number]) : null
    const fnName = `_kernel_${ctx.name.replace(/\W/g, '_')}`
    // Over a buffer the records are laid out in rows of `_k.z` invocations, so a count past one
    // row's worth of workgroups (the device's per-axis limit) spills into further rows.
    const entry = over
        ? `  if (gid.x >= _k.z) { return; }\n  let index = gid.y * _k.z + gid.x;\n  if (index >= _k.x) { return; }\n  ${fnName}(index);`
        : `  if (gid.x >= _k.x || gid.y >= _k.y) { return; }\n  ${fnName}(vec2i(gid.xy));`
    const signature = over ? `(index: u32)` : `(cell: vec2i)`
    const module = createComputeModule(mod, {
        label: `kernel '${ctx.name}'`,
        decls: structs,
        segments: [{label: `kernel '${ctx.name}'`, text: rewriteForModule(`fn ${fnName}${signature} {\n${node.body}\n}`, mod, reads), offset: 1}],
        entry,
        resources,
        textureReads: reads,
        workgroup: over ? [BUFFER_WORKGROUP, 1] : [8, 8],
    })
    const rowLength = (ctx.device.limits?.maxComputeWorkgroupsPerDimension ?? 65535) * BUFFER_WORKGROUP
    /** The invocations to dispatch: a buffer's live count in rows of `rowLength`, or the grid. */
    const threads = (): readonly [number, number] => {
        if (!over) return [grid![0], grid![1]]
        const count = over.count()
        return count <= rowLength ? [count, 1] : [rowLength, Math.ceil(count / rowLength)]
    }
    const step = module.step(threads)
    const countData = new Uint32Array(4)
    const sendCount = ownedBufferWriter(ctx.device, countBuffer, countData)
    let initialised = false
    ctx.onResize(() => {
        initialised = false
    })
    const writeCount = () => {
        const [x, y] = threads()
        // Over a buffer: x = live records, z = row length. Over a grid: x, y = its size.
        countData[0] = over ? over.count() : x
        countData[1] = over ? 0 : y
        countData[2] = over ? x : 0
        countData[3] = 0
        sendCount()
    }
    return {
        outputs: {},
        steps() {
            if (node.when === 'init') {
                if (initialised) return []
                // Runs once: wait until the pipeline has compiled, or the one run is lost, and
                // until there is something to seed (a prop-sized buffer may start empty).
                const [x, y] = threads()
                if (x <= 0 || y <= 0 || !module.ready()) return []
                initialised = true
            }
            return [writeCount, ...Array.from({length: node.iterations}, () => step)]
        },
    }
}
