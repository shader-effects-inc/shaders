/**
 * The input graph: a component's `inputs`, ordered, built on the GPU, and merged into the one
 * compute hook the engine runs before the component's body. Also the names the body reads.
 */
// Maintainer notes. `planInputs` is pure (runs at definition time): it splits `inputs` into input
// nodes and library functions, finds inputs nested inside others (`blur(downsample(child))`),
// orders them deps-first, and lists the names a body may call (`soft`, `field.slope`). The
// helpers are only known to the compute hook, which refines that order (`buildOrder`) for inputs
// read through a helper. The hook builds every input once per composition and returns their textures as compute
// outputs keyed `<input>:<output>`, which the body lowering binds (std/wgsl.ts).
import type {GpuComputeNode, GpuFragmentParams, KitTexture} from '../../gpu/contract'
import type {ComputeStep} from '../../gpu/compute'
import type {PropConfig} from '../../types'
import {authorError} from '../../gpu/support'
import {isWgslLibFn, type WgslLibFn} from '../wgslLibrary'
import {imageTexture, layerTexture} from '../wgslResources'
import {frameTracker} from './frame'
import {reuseScope, textureVersion} from '../../gpu/passManager'
import {helperReach} from './module'
import {premultipliedKeys} from './self'
import {
    BUILD_INPUT,
    isChildSource,
    isInputNode,
    isPropRef,
    type InputBuildContext,
    type InputInstance,
    type InputNode,
    type InputSource,
    type InputReadKind,
    type InputTexture,
} from './types'

/** One input in build order. */
export interface PlannedInput {
    readonly name: string
    readonly node: InputNode
    /** True when it was not listed in `inputs` but nested inside an input that was. */
    readonly nested: boolean
}

/** A name a body can call, and the compute output it reads. */
export interface InputRead {
    /** What the body writes: `soft` or `field.slope`. */
    readonly call: string
    /** The compute output key: `soft:` or `field:slope`. */
    readonly key: string
    /** `uv` samples at a position; `texel` reads the texel under it exactly; `index` reads slot i (`clicks(i)`). */
    readonly by: InputReadKind
    /** 32-bit texture: read exactly by textureLoad, blended by hand. */
    readonly unfilterable?: boolean
}

export interface InputPlan {
    readonly inputs: readonly PlannedInput[]
    readonly lib: readonly WgslLibFn[]
    readonly reads: readonly InputRead[]
    readonly readsChild: boolean
    /** Names listed in `inputs` that are neither inputs nor library functions. */
    readonly invalid: readonly string[]
}

/** Output key for an input's output (`''` is the default). */
export function outputKey(input: string, output = ''): string {
    return `${input}:${output}`
}

/**
 * The fields of an input node (or of the steps and outputs inside it) that hold WGSL: pass and
 * kernel bodies, particle spawn/step/draw, fluid forces/inject/init, a grid's init, rasterize holes.
 * Every other string is data (`splat: 'soft'`, `space: 'linear'`, a prop's name, a text literal)
 * and must not be read as code: `soft` would look like a read of an input named `soft`.
 */
const CODE_FIELDS = new Set(['body', 'step', 'draw', 'spawn', 'forces', 'inject', 'init', 'holes'])

/** Fields naming another input outright (a kernel's `over: 'stars'` buffer, a grid's `runWhen`), read as a reference to it. */
const NAME_FIELDS = new Set(['over', 'runWhen'])

/** The names the engine hands each kind of body as parameters: there they are the body's, not an input's. */
const BODY_PARAMS: Readonly<Record<string, readonly string[]>> = {
    pass: ['uv', 'targetSize', 'child'],
    kernel: ['index', 'cell'],
    'simulate.grid': ['cell', 'cellUV', 'gridSize'],
    'simulate.fluid': ['cell', 'cellUV', 'velocity', 'dye'],
    'simulate.particles': ['p', 'index', 'rand', 'targetSize'],
}

/** A lone word is an option (`spawn: 'ring'`), never a WGSL body. */
const BARE_WORD = /^\s*[A-Za-z_]\w*\s*$/

/** All the WGSL text an input node holds (its bodies and kernels), as real multi-line text. */
export function codeIn(node: InputNode): string {
    const {code, names} = partsIn(node)
    return [...code, ...names].join('\n')
}

/**
 * Each piece of WGSL an input node holds on its own (names are scoped to a piece, see `readsIn`),
 * and apart from them the inputs its options name: `over: 'cell'` is the input `cell` even though
 * `cell` inside the body is the parameter.
 */
function partsIn(node: InputNode): {code: string[]; names: string[]} {
    const code: string[] = []
    const names: string[] = []
    const visit = (value: unknown, key: string, depth: number) => {
        if (depth > 6) return
        if (typeof value === 'string') {
            if (NAME_FIELDS.has(key)) names.push(value)
            else if (CODE_FIELDS.has(key) && !BARE_WORD.test(value)) code.push(value)
        } else if (value && typeof value === 'object' && !isInputNode(value)) {
            const spec = (value as {spec?: {body?: unknown}}).spec
            if (spec && typeof spec.body === 'string') {
                // A wgsl`` body: its text is code wherever it sits.
                code.push(spec.body)
                return
            }
            if (Array.isArray(value)) for (const v of value) visit(v, key, depth + 1)
            else for (const [k, v] of Object.entries(value)) visit(v, k, depth + 1)
        }
    }
    for (const [k, v] of Object.entries(node)) visit(v, k, 0)
    return {code, names}
}

/** Every name an input depends on: what its WGSL reads, directly or through `helpers`, and the inputs its options name. */
function dependsOn(node: InputNode, helpers: string | null): Set<string> {
    const {code, names} = partsIn(node)
    return new Set([...helperReach(helpers, code, BODY_PARAMS[node.kind]).ids, ...names])
}

function nestedNodes(node: InputNode): InputNode[] {
    const out: InputNode[] = []
    const visit = (value: unknown, depth: number) => {
        if (depth > 6 || value === null || typeof value !== 'object') return
        if (value !== node && isInputNode(value)) {
            out.push(value)
            return
        }
        if (Array.isArray(value)) {
            for (const v of value) visit(v, depth + 1)
            return
        }
        for (const v of Object.values(value)) visit(v, depth + 1)
    }
    for (const v of Object.values(node)) visit(v, 0)
    return out
}

/** Split and order a definition's `inputs`. Throws for a dependency loop. */
export function planInputs(inputs: Readonly<Record<string, unknown>> | undefined): InputPlan {
    const lib: WgslLibFn[] = []
    const invalid: string[] = []
    const listed = new Map<InputNode, string>()
    for (const [name, value] of Object.entries(inputs ?? {})) {
        if (isWgslLibFn(value)) {
            if (value.name !== name) {
                throw new Error(`inputs: '${name}' is the library function ${value.name}; list it under its own name ({${value.name}})`)
            }
            lib.push(value)
        } else if (isInputNode(value)) {
            if (listed.has(value)) throw new Error(`inputs: '${name}' and '${listed.get(value)}' are the same input; list it once`)
            listed.set(value, name)
        } else {
            invalid.push(name)
        }
    }
    const ordered: PlannedInput[] = []
    const placed = new Map<InputNode, string>()
    let anon = 0
    const byName = new Map([...listed].map(([node, name]) => [name, node]))
    const place = (node: InputNode, stack: Set<InputNode>) => {
        if (placed.has(node)) return
        if (stack.has(node)) throw new Error('inputs: an input reads itself through another input (a loop)')
        stack.add(node)
        for (const dep of nestedNodes(node)) place(dep, stack)
        // Inputs its WGSL calls by name (`soft(p)` inside a pass) are built first too.
        const ids = dependsOn(node, null)
        for (const [name, dep] of byName) if (dep !== node && ids.has(name)) place(dep, stack)
        stack.delete(node)
        // A nested input's generated name skips every listed one (`inputs` may list an `_in0`).
        let name = listed.get(node)
        if (name === undefined) {
            do {
                name = `_in${anon++}`
            } while (byName.has(name))
        }
        placed.set(node, name)
        ordered.push({name, node, nested: !listed.has(node)})
    }
    for (const node of listed.keys()) place(node, new Set())
    const reads: InputRead[] = []
    for (const p of ordered) {
        if (p.nested) continue
        const by = (out: string) => p.node.outputReads?.[out] ?? p.node.readBy ?? 'uv'
        const unfilterable = (out: string) => !!p.node.unfilterable || !!p.node.unfilterableOutputs?.includes(out)
        reads.push({call: p.name, key: outputKey(p.name), by: by(''), unfilterable: unfilterable('')})
        for (const out of p.node.outputNames ?? []) reads.push({call: `${p.name}.${out}`, key: outputKey(p.name, out), by: by(out), unfilterable: unfilterable(out)})
    }
    return {
        inputs: ordered,
        lib,
        reads,
        readsChild: ordered.some((p) => p.node.readsChild || nodeReadsChild(p.node)),
        invalid,
    }
}

function nodeReadsChild(node: InputNode): boolean {
    return Object.values(node).some((v) => isChildSource(v))
}

// ── Building ────────────────────────────────────────────────────────────────────────────

/**
 * The plan's inputs in build order once the component's helpers are known: an input whose code
 * calls a helper that reads another input (`lookup(uv)` calling `producer(uv)`) is built after
 * that input, whichever is listed first. Stable: without such reads it is the plan's own order.
 */
export function buildOrder(inputs: readonly PlannedInput[], helpers: string | null): readonly PlannedInput[] {
    if (!helpers) return inputs
    const byNode = new Map(inputs.map((p) => [p.node, p]))
    const listed = inputs.filter((p) => !p.nested)
    const out: PlannedInput[] = []
    const done = new Set<PlannedInput>()
    const visit = (p: PlannedInput, stack: Set<PlannedInput>) => {
        if (done.has(p)) return
        if (stack.has(p)) throw new Error('inputs: an input reads itself through a helper (a loop)')
        stack.add(p)
        for (const dep of nestedNodes(p.node)) {
            const q = byNode.get(dep)
            if (q) visit(q, stack)
        }
        const ids = dependsOn(p.node, helpers)
        for (const q of listed) if (q !== p && ids.has(q.name)) visit(q, stack)
        stack.delete(p)
        done.add(p)
        out.push(p)
    }
    for (const p of inputs) visit(p, new Set())
    return out
}

/**
 * A texture bound late (the child's RTT, an image or layer prop). It keeps what the pass manager
 * resolved its key to (a RenderTexture, or a media resource whose `texture` getter follows swaps)
 * and reads `.texture` from it on every use, never a snapshot: an image that loads at its native
 * size swaps in a new texture and destroys the placeholder, and an RTT resize recreates its
 * texture. Consumers notice the new identity and rebuild their bind groups.
 */
interface LateTexture {
    key: string
    resource: {texture?: unknown; width?: unknown; height?: unknown} | null
}

/** A late texture's real size: the RenderTexture's, else the texture's own (TypeGPU `props.size`, or a GPUTexture's). */
function lateSize(resource: LateTexture['resource']): {width: number; height: number} | null {
    if (!resource) return null
    if (typeof resource.width === 'number' && typeof resource.height === 'number') return {width: resource.width, height: resource.height}
    const t = resource.texture as {props?: {size?: readonly number[]}; width?: unknown; height?: unknown} | null | undefined
    const size = t?.props?.size
    if (size && typeof size[0] === 'number') return {width: size[0], height: typeof size[1] === 'number' ? size[1] : 1}
    if (t && typeof t.width === 'number' && typeof t.height === 'number') return {width: t.width, height: t.height}
    return null
}

/**
 * The compute hook for a component's inputs, merged with the hook the component already has
 * (a shape material's field bake), whose steps run first.
 */
export function inputsCompute(
    plan: InputPlan,
    component: {
        name: string
        props: Readonly<Record<string, PropConfig<unknown>>>
        animated: boolean
        helpers: string | null
    },
    base?: GpuComputeNode,
): GpuComputeNode {
    return (params: GpuFragmentParams) => {
        const baseNode = base ? base(params) : null
        const root = params.gpu?.root
        const device = params.gpu?.device
        if (!root || !device || plan.inputs.length === 0) return baseNode
        const frame = frameTracker(params, component.animated)
        let order = plan.inputs
        try {
            order = buildOrder(plan.inputs, component.helpers)
        } catch (e) {
            authorError(`[shaders] ${component.name}: ${e instanceof Error ? e.message : String(e)}`)
        }
        // Only what the inputs really read: a local named like a list must not take the list's room
        let codeNames: ReadonlySet<string> | undefined
        try {
            codeNames = new Set(plan.inputs.flatMap((p) => [...dependsOn(p.node, component.helpers)]))
        } catch {
            // Helpers that don't parse are reported where they are used
        }
        const instances = new Map<string, InputInstance>()
        const lates: LateTexture[] = []
        const reported = new Set<string>()
        let childTexture: InputTexture | null = null

        const late = (kit: KitTexture, premultiplied: boolean, format: GPUTextureFormat): InputTexture => {
            const entry: LateTexture = {key: kit.key, resource: null}
            lates.push(entry)
            return {
                current: () => entry.resource?.texture ?? null,
                premultiplied,
                format,
                version: () => textureVersion(kit.key),
                size: () => lateSize(entry.resource) ?? {width: params.dimensions.width, height: params.dimensions.height},
            }
        }

        const sourceOf = (src: InputSource, output = ''): InputTexture | null => {
            if (isChildSource(src)) {
                if (!params.childNode) return null
                childTexture ??= late(params.convertToTexture(params.childNode), true, 'rgba16float')
                return childTexture
            }
            if (isPropRef(src)) {
                const config = component.props[src.name]
                const type = Array.isArray(config?.ui?.type) ? config?.ui?.type[0] : config?.ui?.type
                if (type === 'layer') return late(layerTexture(params, src.name), true, 'rgba16float')
                if (type === 'image-upload') return late(imageTexture(params, src.name), false, 'rgba8unorm')
                throw new Error(`input source p('${src.name}') must be an image or layer prop (video cannot be read by compute)`)
            }
            if (isInputNode(src)) {
                const planned = plan.inputs.find((p) => p.node === src)
                const inst = planned ? instances.get(planned.name) : undefined
                return inst?.outputs[output] ?? null
            }
            return null
        }

        for (const planned of order) {
            const ctx: InputBuildContext = {
                name: planned.name,
                componentName: component.name,
                params,
                root,
                device,
                props: component.props,
                frame,
                lib: plan.lib,
                helpers: component.helpers,
                ...(codeNames ? {codeNames} : {}),
                siblings: () => instances,
                source: sourceOf,
                canvas: () => ({width: params.dimensions.width, height: params.dimensions.height}),
                onCleanup: params.onCleanup,
                onResize: (cb) => params.onResize((size) => cb(size)),
                report: (message) => {
                    if (reported.has(message)) return
                    reported.add(message)
                    authorError(`[shaders] ${component.name}: input '${planned.name}': ${message}`)
                },
            }
            try {
                const inst = planned.node[BUILD_INPUT](ctx)
                if (inst) instances.set(planned.name, inst)
            } catch (e) {
                ctx.report(e instanceof Error ? e.message : String(e))
            }
        }

        const outputs: Record<string, KitTexture> = {}
        for (const [name, inst] of instances) {
            for (const [out, tex] of Object.entries(inst.outputs)) {
                outputs[outputKey(name, out)] = params.registerMediaTexture(() => tex.current(), {unfilterable: tex.format.endsWith('32float')})
                if (tex.premultiplied) premultipliedKeys(params).add(outputKey(name, out))
            }
        }

        return {
            outputs: {...(baseNode?.outputs ?? {}), ...outputs},
            getComputeNodes: (frameParams: unknown) => {
                frame.update(frameParams as never)
                const steps: ComputeStep[] = []
                const before = baseNode?.getComputeNodes(frameParams)
                if (before) steps.push(...before)
                for (const inst of instances.values()) {
                    try {
                        // A failing input is reported and skipped: its guards forget their run
                        steps.push(...reuseScope(() => inst.steps()))
                    } catch (e) {
                        authorError(`[shaders] ${component.name}: ${e instanceof Error ? e.message : String(e)}`)
                    }
                }
                return steps
            },
            bindInputs: (resolve) => {
                baseNode?.bindInputs?.(resolve)
                for (const l of lates) l.resource = (resolve(l.key) as LateTexture['resource'] | undefined) ?? null
                for (const inst of instances.values()) inst.bindLate?.(resolve)
            },
        }
    }
}
