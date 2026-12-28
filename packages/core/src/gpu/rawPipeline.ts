/**
 * The raw WebGPU pipeline and bind groups behind a TypeGPU pipeline, for recording a pass
 * without going through TypeGPU each frame.
 *
 * TypeGPU's `pipeline.with(group)…draw()` builds a new pipeline wrapper per `with`, a wrapped
 * encoder and pass, and a set of lookups per draw. That is the right tool to set a pass up, but a
 * frame replays the same few calls (`setPipeline`, `setBindGroup`, `draw`), and at 60 FPS the
 * replay is most of what the renderer runs. So a pass is resolved once into its raw parts and
 * recorded straight onto the encoder afterwards.
 *
 * The parts come from TypeGPU's own record of the pipeline (its "soul": the raw pipeline, the
 * layouts it uses and the bind group for each, catchall included), filled by the pipeline's
 * `materialize()`. Both live behind symbols TypeGPU doesn't export, found by description like
 * sharedPipelines.ts does. Anything unexpected (a missing symbol, an unbound layout, immediates,
 * vertex buffers) returns null and the caller draws through TypeGPU as before.
 */
import type {TgpuRoot} from 'typegpu'

/** One bind group slot of a resolved pipeline. */
export interface RawGroup {
    index: number
    group: GPUBindGroup
}

export interface RawPipelineParts<TPipeline> {
    pipeline: TPipeline
    /** The bind group for every layout the pipeline uses, except those in `dynamic`. */
    groups: RawGroup[]
    /** Slot index of each layout passed as `dynamic` that the pipeline uses (bound per draw). */
    dynamicIndex: number[]
}

interface Soul {
    raw?: unknown
    usedBindGroupLayouts?: unknown[]
    usedVertexLayouts?: unknown[]
    bindGroups?: [unknown, unknown][]
    usedImmediate?: unknown
}

const symbols = new Map<string, symbol>()

/** A TypeGPU symbol-keyed property of `target`, by the symbol's description suffix. */
export function tgpuSymbolValue<T>(target: unknown, suffix: ':$internal' | ':$soul'): T | undefined {
    if (!target || typeof target !== 'object') return undefined
    let symbol = symbols.get(suffix)
    if (!symbol || !(symbol in (target as object))) {
        symbol = Object.getOwnPropertySymbols(target).find((s) => s.description?.endsWith(suffix))
        if (!symbol) return undefined
        symbols.set(suffix, symbol)
    }
    return (target as Record<symbol, T>)[symbol]
}

/**
 * Resolve a TypeGPU render or compute pipeline, with its bind groups already applied
 * (`pipeline.with(group)`), into raw parts. `dynamic` lists layouts whose bind group changes per
 * draw (an external texture's): they may be unbound, and their slot index is returned instead.
 * Null when the pipeline can't be replayed raw.
 */
export function resolveRawPipeline<TPipeline>(
    root: TgpuRoot,
    pipeline: unknown,
    dynamic: readonly unknown[] = [],
): RawPipelineParts<TPipeline> | null {
    try {
        const internal = tgpuSymbolValue<{materialize?: () => unknown}>(pipeline, ':$internal')
        if (typeof internal?.materialize !== 'function') return null
        const raw = internal.materialize()
        const soul = tgpuSymbolValue<Soul>(pipeline, ':$soul')
        if (!raw || !soul || soul.raw !== raw || soul.usedImmediate !== undefined) return null
        if (soul.usedVertexLayouts && soul.usedVertexLayouts.length > 0) return null
        const layouts = soul.usedBindGroupLayouts
        const pairs = soul.bindGroups
        if (!Array.isArray(layouts) || !Array.isArray(pairs)) return null
        const groups: RawGroup[] = []
        const dynamicIndex: number[] = dynamic.map(() => -1)
        for (let index = 0; index < layouts.length; index++) {
            const layout = layouts[index]
            if (layout === undefined) continue
            const dyn = dynamic.indexOf(layout)
            if (dyn !== -1) {
                dynamicIndex[dyn] = index
                continue
            }
            const pair = pairs.find((p) => p[0] === layout)
            if (!pair || !pair[1]) return null
            const bound = pair[1] as {resourceType?: string}
            const group = bound.resourceType === 'bind-group' ? root.unwrap(bound as never) : bound
            if (!group) return null
            groups.push({index, group: group as GPUBindGroup})
        }
        return {pipeline: raw as TPipeline, groups, dynamicIndex}
    } catch {
        return null
    }
}
