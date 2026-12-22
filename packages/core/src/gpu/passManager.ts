/**
 * `CompositionIR` → ordered GPU passes. Owns the RTT textures (create/resize/destroy,
 * Set-tracked) and executes a composition each frame: compute dispatch → RTT passes
 * (leaves→root) → final pass to the canvas context view.
 *
 * Bind groups (composer-pinned): uniforms = group 0 (shared, from the uniform store),
 * textures = group 1 (PER PASS — only the keys that pass samples, so an RTT pass never binds
 * its own output → no read/write hazard), samplers = group 2 (shared kit layout), external
 * textures = group 3 (per-frame re-import). Every registered RTT boundary is rendered
 * explicitly.
 *
 * GPU-free testable: all device interaction goes through injected `root` / `textureManager` /
 * `dispatcher` deps, which the tests mock (the way uniformStore/compute tests mock the device).
 */
import {common, type TgpuRoot, type TgpuBindGroup, type TgpuRenderPipeline} from 'typegpu'
import type {CompositionIR, FragmentSpec} from './composer'
import {SHARED_SAMPLER_LAYOUT} from './composer'
import type {TextureManager, RenderTexture, ExternalTextureBinding} from './textures'
import type {ComputeDispatcher} from './compute'
import {labelledTimer, type GpuPassTimer} from './gpuTimer'
import type {SharedPass} from './sharedPipelines'

/** The last pass draws every layer that isn't rendered to a texture of its own, so their cost is in it. */
const FINAL_PASS_LABEL = 'final composite (every layer drawn straight to the frame)'
import {debugError, debugWarn} from './support'
import {uncounted} from './queueWrites'
import {beginFrameBatch, endFrameBatch, frameBatchEncoder} from './frameEncoder'
import {resolveRawPipeline, type RawGroup} from './rawPipeline'

/**
 * What changed since the last frame, for skipping passes whose inputs didn't (see `render`).
 * Read once per frame, after compute collection and its uniform flush.
 */
export interface FrameChanges {
    /** Draw every pass: first frame, resize, a synthetic/export frame, a GPU profile. */
    force: boolean
    /** Uniform struct members whose values changed (`n_<k>`, `_sys.<field>`). */
    members: ReadonlySet<string>
    /**
     * Something wrote to the GPU queue during compute collection, outside the uniform flush and
     * the dispatch itself. A write can't be attributed to the passes that read it (a texture
     * re-rastered in place, a buffer a fragment reads), so every pass redraws.
     */
    mediaWritten: boolean
}

/** Where `render` learns what changed: once before compute runs, once after. */
export interface FrameChangeSource {
    /**
     * Before compute: whether anything wrote to the GPU queue since the last frame outside the
     * renderer's own flush and dispatch (an async image upload, a write in onBeforeRender). Media
     * textures then count as new before any compute reads them, and every pass redraws.
     */
    writesBefore(): boolean
    /** After compute and its flush. */
    read(): FrameChanges
}

/** Undo steps for compute guards that recorded a run this frame (see `noteReuseRollback`). */
let reuseRollbacks: (() => void)[] | null = null

/**
 * A compute guard (computeReuse, inputReuse) that just recorded "ran with these inputs" registers
 * how to forget it. If collecting or dispatching that compute then throws, the pass manager runs
 * these, so the next frame runs the work that was never submitted instead of skipping it.
 */
export function noteReuseRollback(rollback: () => void): void {
    reuseRollbacks?.push(rollback)
}

/**
 * Run part of a compute's collection whose failure is caught inside the compute (one std input
 * among several): if `collect` throws, the guards it recorded forget their run before the error
 * goes on, so that part runs again next frame. On success they stay with the enclosing compute.
 */
export function reuseScope<T>(collect: () => T): T {
    const outer = reuseRollbacks
    const mine: (() => void)[] = []
    reuseRollbacks = mine
    try {
        const result = collect()
        outer?.push(...mine)
        return result
    } catch (e) {
        for (const rollback of mine) rollback()
        throw e
    } finally {
        reuseRollbacks = outer
    }
}

/** The pass manager rendering right now, so a compute hook can read texture versions (see textureVersion). */
let rendering: {textureVersion(key: string): number} | null = null

/**
 * The content version of a composition texture, for a compute hook deciding whether its input
 * changed since it last ran. Moves whenever the texture may hold new content: an RTT when its pass
 * draws, a compute output when its compute dispatches, a media texture when it's swapped or written.
 * NaN outside a render, so a guard comparing it never matches and the compute runs.
 */
export function textureVersion(key: string): number {
    return rendering ? rendering.textureVersion(key) : Number.NaN
}

/** A color-attachment target: the canvas context view, or an RTT texture by key. */
type PassTarget = {kind: 'canvas'} | {kind: 'rtt'; key: string}

/** One executable pass: its pipeline + the bind groups it needs + its render target. */
interface ExecutablePass {
    fragment: FragmentSpec
    /** Names the pass in a GPU profile. */
    label?: string
    pipeline: TgpuRenderPipeline
    textureBindGroup?: TgpuBindGroup
    externalBinding?: ExternalTextureBinding
    target: PassTarget
    /** Latched so a "not-ready → skip" transition logs at most once per composition. */
    externalSkipLogged?: boolean
    /**
     * Media/compute read keys this pass samples (a subset of `fragment.reads` present in
     * `mediaResources`). A media shader swaps its backing texture at runtime (image loaded at native
     * size, text re-rastered, DOM resized), so before drawing we compare each key's current backing
     * texture to `mediaSnapshot` and rebuild `textureBindGroup` when one changed. Compute textures are
     * stable so their check is a harmless no-op.
     */
    mediaReads?: string[]
    /** The backing texture identity per media read the current `textureBindGroup` was built with. */
    mediaSnapshot?: Map<string, unknown>
    /** The version of each read when this pass last drew; null until it first draws. */
    drawnVersions: Map<string, number> | null
    /** The frame each external (video) read showed when this pass last drew, in `externalReads` order. */
    drawnExternal?: number[]
    /** `fragment.uniformReads` as a set; null reads everything. */
    uniformReads: ReadonlySet<string> | null
    /** The gate that closes this pass (see resolveGates): nothing samples its output meanwhile. */
    gate?: string
    /**
     * A compute behind the same gate reads this gated pass, itself or through the passes that
     * sample it: on the frame the gate opens it draws ahead of the computes (see renderCurrent).
     */
    feedsCompute?: boolean
    /**
     * The pass resolved for raw replay (see rawPipeline.ts): undefined until first drawn with a
     * real encoder, null when it has to draw through TypeGPU. Reset whenever a bind group is rebuilt.
     */
    raw?: RawPass | null
}

/** A pass's raw WebGPU parts, recorded straight onto the frame's encoder. */
interface RawPass {
    pipeline: GPURenderPipeline
    groups: RawGroup[]
    /** Slot of the external-texture group (re-imported per frame), or -1. */
    externalIndex: number
    /** Reused every frame; only the attachment's view changes. */
    descriptor: GPURenderPassDescriptor
    attachment: GPURenderPassColorAttachment
}

export interface PassManagerOptions {
    /** Injected TextureManager (textures.ts). */
    textureManager: TextureManager
    /** Injected compute dispatcher (compute.ts). */
    dispatcher: ComputeDispatcher
    /** Canvas color format for the final pass target. Default the preferred canvas format. */
    canvasFormat?: GPUTextureFormat
    /** RTT target format. Default `rgba16float`. */
    rttFormat?: GPUTextureFormat
    /**
     * Device sampled-texture-per-stage ceiling (assert + log, never throw). Defaults to the
     * live `maxSampledTexturesPerShaderStage` limit, falling back to 16 — the WebGPU core
     * MINIMUM — when the device doesn't report one.
     */
    maxSampledTextures?: number
    /** Vertex entry for the fullscreen pass. Default `common.fullScreenTriangle`. */
    fullScreenTriangle?: unknown
}

export interface PassManager {
    /**
     * Build the executable passes for a composition: allocate RTT textures, create pipelines,
     * build per-pass bind groups. `uniformBindGroup` is the store's group-0 bind group;
     * `mediaResources` maps shader-owned media/compute texture keys → their bound resource.
     */
    setComposition(
        ir: CompositionIR,
        uniformBindGroup: TgpuBindGroup | undefined,
        size: {width: number; height: number},
        mediaResources?: Record<string, RenderTexture | {texture: unknown}>,
        shared?: readonly SharedPass[],
    ): void
    /**
     * The current composition's passes as shareable pipelines (RTT passes in order, then the
     * final pass), for another renderer with the same structure (see sharedPipelines.ts).
     */
    sharedPasses(): SharedPass[]
    /**
     * Compile the current composition's render pipelines in the background (TypeGPU
     * `initAsync` → `createRenderPipelineAsync`). The WGSL is generated synchronously, here;
     * only the GPU compile moves off the main thread. Resolves once every pipeline is ready;
     * rejects with the first failure, but only after all have settled (a pipeline whose
     * `initAsync` is still in flight throws if drawn). Null when there's nothing to wait for
     * (the GPU-free test mocks).
     */
    compile(): Promise<void> | null
    /**
     * Execute the current composition: compute → RTT passes → final pass to `canvasView`. With
     * `changes`, a pass whose inputs didn't change is skipped, and when no pass needs drawing the
     * canvas isn't touched (it keeps the last frame). Returns whether it drew to the canvas.
     */
    render(canvasView: unknown, frameParams: unknown, afterCompute?: () => void, timer?: GpuPassTimer, changes?: FrameChangeSource): boolean
    /**
     * Whether the last `render` had nothing to do: no compute step dispatched and no pass needed
     * drawing. False for a frame that drew, that tried to and couldn't (a texture not ready yet),
     * or that threw. The renderer stops asking for frames after enough of these in a row.
     */
    readonly rested: boolean
    /** The content version of a texture key (see the exported `textureVersion`). */
    textureVersion(key: string): number
    /**
     * Re-execute only the RTT passes (no compute, no final pass). `resize` recreates every RTT
     * texture zero-initialized, and `render` runs compute FIRST — so a compute step that reads a
     * child RTT (Glass frosted blur, kit/blur consumers) would read black for one frame after a
     * resize. The renderer calls this right after `resize` to repopulate the textures before the
     * next full frame samples them.
     */
    repaintRtt(): void
    /**
     * Resize all RTT textures to the new backing-buffer size. Returns true if any texture was
     * actually destroyed + recreated — the caller uses that to decide whether the warm-up
     * `repaintRtt` is needed at all.
     */
    resize(width: number, height: number): boolean
    /** Live RTT texture count (feeds performanceTracker.textureCount). */
    readonly textureCount: number
    /** Passes-per-frame (RTT + final) — feeds performanceTracker.drawCalls. */
    readonly passCount: number
    /** Destroy all RTT textures + drop pass state. */
    dispose(): void
}

const LABEL = 'passManager'

/** What `execRaw` did with a pass. */
const RAW_DRAWN = 1
const RAW_SKIPPED = 0
const RAW_UNAVAILABLE = -1

export function createPassManager(root: TgpuRoot, options: PassManagerOptions): PassManager {
    const {textureManager, dispatcher} = options
    const canvasFormat = options.canvasFormat ?? preferredCanvasFormat()
    const rttFormat = options.rttFormat ?? 'rgba16float'
    // Read the REAL device ceiling rather than assuming the spec minimum: hardware varies from
    // 16 (baseline) to 64+, so a hardcoded 16 both cried wolf on capable GPUs and told us
    // nothing useful about the one device that matters. 16 stays the fallback because it's the
    // core minimum — the safe assumption when a device reports nothing.
    const deviceMaxSampled = root.device?.limits?.maxSampledTexturesPerShaderStage
    const maxSampled = options.maxSampledTextures ?? (typeof deviceMaxSampled === 'number' && deviceMaxSampled > 0 ? deviceMaxSampled : 16)
    const vertex = options.fullScreenTriangle ?? common.fullScreenTriangle

    // RTT textures for the CURRENT composition, keyed + Set-tracked for lifecycle.
    const rttTextures = new Map<string, RenderTexture>()
    const liveTextures = new Set<RenderTexture>()

    // Content versions per texture key (see `textureVersion`), the backing texture each media key
    // had last frame, and whether the next render must draw everything (resize recreated the RTTs).
    const versions = new Map<string, number>()
    const mediaIdentity = new Map<string, unknown>()
    let forceNext = true
    // The last `render` had no GPU work to do (see PassManager.rested)
    let rested = false
    const bump = (key: string): void => {
        versions.set(key, (versions.get(key) ?? 0) + 1)
    }
    const versionOf = (key: string): number => versions.get(key) ?? 0
    // Per external (video) texture key: reports the frame its source is showing (see externalChanged)
    let externalVersions = new Map<string, () => number>()

    let current: {
        ir: CompositionIR
        uniformBindGroup?: TgpuBindGroup
        samplerBindGroup?: TgpuBindGroup
        computeSteps: CompositionIR['computeSteps']
        /** The gate that closes each pure compute (see resolveGates); absent for the rest. */
        stepGates: Map<CompositionIR['computeSteps'][number], string>
        /** Some gated pass feeds a gated compute (`ExecutablePass.feedsCompute`). */
        gatesFeedCompute: boolean
        rttPasses: ExecutablePass[]
        finalPass: ExecutablePass
        size: {width: number; height: number}
        /** Shader-owned media/compute resources — read live for the swap check (see execPass). */
        mediaResources?: Record<string, RenderTexture | {texture: unknown}>
    } | null = null

    // ── build the shared sampler bind group (group 2) ───────────────────────────────────
    function buildSamplerBindGroup(): TgpuBindGroup | undefined {
        const s = textureManager.samplers
        try {
            return root.createBindGroup(SHARED_SAMPLER_LAYOUT as never, {
                linearClamp: s.linearClamp,
                nearestClamp: s.nearestClamp,
                linearRepeat: s.linearRepeat,
                nearestRepeat: s.nearestRepeat,
            } as never) as TgpuBindGroup
        } catch (e) {
            debugError(`[${LABEL}] failed to build sampler bind group:`, e)
            return undefined
        }
    }

    // ── allocate / reuse RTT textures for a composition ─────────────────────────────────
    function allocateRttTextures(ir: CompositionIR, size: {width: number; height: number}): void {
        const needed = new Set<string>()
        for (const t of ir.textures) {
            if (t.kind !== 'rtt') continue
            needed.add(t.key)
            if (!rttTextures.has(t.key)) {
                const rt = textureManager.createRenderTexture({
                    width: size.width,
                    height: size.height,
                    format: rttFormat,
                    label: `rtt:${t.key}`,
                })
                rttTextures.set(t.key, rt)
                liveTextures.add(rt)
            } else {
                rttTextures.get(t.key)!.resize(size.width, size.height)
            }
        }
        // Drop RTT textures the new composition no longer uses.
        for (const [key, rt] of [...rttTextures]) {
            if (!needed.has(key)) {
                rt.destroy()
                liveTextures.delete(rt)
                rttTextures.delete(key)
            }
        }
    }

    // ── per-pass texture bind group (group 1) ───────────────────────────────────────────
    function buildTextureBindGroup(
        fragment: FragmentSpec,
        mediaResources?: Record<string, RenderTexture | {texture: unknown}>,
    ): TgpuBindGroup | undefined {
        if (!fragment.textureLayout || fragment.reads.length === 0) return undefined
        const entries: Record<string, unknown> = {}
        for (const key of fragment.reads) {
            const rt = rttTextures.get(key)
            const media = mediaResources?.[key]
            const resource = rt ?? media
            if (!resource) {
                debugError(`[${LABEL}] pass "${fragment.entry}" reads unknown texture "${key}"`)
                return undefined
            }
            entries[key] = (resource as {texture: unknown}).texture
        }
        // Assert the sampled-texture ceiling (log-only).
        if (fragment.reads.length > maxSampled) {
            debugWarn(
                `[${LABEL}] pass samples ${fragment.reads.length} textures (> device limit ~${maxSampled}); composition may fail on this device.`,
            )
        }
        try {
            return root.createBindGroup(fragment.textureLayout as never, entries as never) as TgpuBindGroup
        } catch (e) {
            debugError(`[${LABEL}] failed to build texture bind group:`, e)
            return undefined
        }
    }

    function buildPipeline(fragment: FragmentSpec, targetFormat: GPUTextureFormat): TgpuRenderPipeline {
        return root.createRenderPipeline({
            vertex: vertex as never,
            fragment: fragment.entry as never,
            targets: {format: targetFormat} as never,
        } as never) as unknown as TgpuRenderPipeline
    }

    // ── per-pass external-texture binding (group 3) ─────────────────────────────────────
    // A pass that samples an external (video/webcam) texture rebuilds its group-3
    // bind group EVERY frame — external textures expire after the frame/task, so `.update()`
    // re-imports the current source via `root.device.importExternalTexture` and returns a fresh
    // bind group (or null when no source is ready). Single-external passes (the common case —
    // VideoTexture yields one) go through `textureManager.createExternalTextureBinding` (textures.ts);
    // a pass that inlines several external textures imports them all into one group-3 group
    // here (e.g. WebcamTexture).
    function buildExternalBinding(
        fragment: FragmentSpec,
        externalSources: Map<string, () => unknown>,
    ): ExternalTextureBinding | undefined {
        if (!fragment.externalLayout || fragment.externalReads.length === 0) return undefined
        const keys = fragment.externalReads
        if (keys.length === 1) {
            const getSource = externalSources.get(keys[0])
            if (!getSource) {
                debugError(`[${LABEL}] external read "${keys[0]}" has no registered source`)
                return undefined
            }
            return textureManager.createExternalTextureBinding({
                layout: fragment.externalLayout,
                entryKey: keys[0],
                getSource: getSource as () => HTMLVideoElement | VideoFrame | null | undefined,
            })
        }
        // Multi-external pass: import every source into one bind group; null if ANY is unavailable.
        let current: TgpuBindGroup | null = null
        return {
            update() {
                const entries: Record<string, unknown> = {}
                for (const key of keys) {
                    const source = externalSources.get(key)?.()
                    if (!source) {
                        current = null
                        return null
                    }
                    // A source can transiently lose its backing resource — treat an import throw
                    // exactly like "not ready" (skip the pass this frame).
                    try {
                        entries[key] = root.device.importExternalTexture({source: source as HTMLVideoElement})
                    } catch {
                        current = null
                        return null
                    }
                }
                current = root.createBindGroup(fragment.externalLayout as never, entries as never) as TgpuBindGroup
                return current
            },
            get current() {
                return current
            },
            destroy() {
                current = null
            },
        }
    }

    function buildExecutablePass(
        fragment: FragmentSpec,
        target: PassTarget,
        mediaResources: Record<string, RenderTexture | {texture: unknown}> | undefined,
        externalSources: Map<string, () => unknown>,
        shared?: SharedPass,
    ): ExecutablePass {
        // Drawing with another renderer's pipeline: build this pass's bind groups from THAT
        // pipeline's layouts (TypeGPU matches bind groups to a pipeline by layout identity)
        if (shared) fragment = {...fragment, textureLayout: shared.textureLayout as never, externalLayout: shared.externalLayout as never}
        const targetFormat = target.kind === 'canvas' ? canvasFormat : rttFormat
        // Which of this pass's reads are shader-owned media/compute textures (the swappable set),
        // and the backing texture each is bound to right now — so execPass can rebuild on a swap.
        const mediaReads = fragment.reads.filter((k) => mediaResources?.[k])
        const mediaSnapshot = new Map<string, unknown>(
            mediaReads.map((k) => [k, (mediaResources![k] as {texture: unknown}).texture]),
        )
        return {
            fragment,
            pipeline: shared?.pipeline ?? buildPipeline(fragment, targetFormat),
            textureBindGroup: buildTextureBindGroup(fragment, mediaResources),
            externalBinding: buildExternalBinding(fragment, externalSources),
            target,
            mediaReads,
            mediaSnapshot,
            drawnVersions: null,
            uniformReads: fragment.uniformReads ? new Set(fragment.uniformReads) : null,
        }
    }

    function setComposition(
        ir: CompositionIR,
        uniformBindGroup: TgpuBindGroup | undefined,
        size: {width: number; height: number},
        mediaResources?: Record<string, RenderTexture | {texture: unknown}>,
        shared?: readonly SharedPass[],
    ): void {
        allocateRttTextures(ir, size)
        // A compute pass may read a composition RTT boundary as its input (Blur's
        // child). Those textures exist only now (just allocated), so let each compute node build
        // its input bind group here — resolving a texture key to the RTT texture (or a media/compute
        // texture). Runs on every recompose (setComposition), matching how fragment texture bind
        // groups are (re)built. See contract `GpuComputeNode.bindInputs`.
        // The keys each asks for are noted: who reads a texture decides its gate (resolveGates)
        const computeReads = new Map<CompositionIR['computeSteps'][number], Set<string>>()
        for (const spec of ir.computeSteps) {
            if (!spec.bindInputs) continue
            const asked = new Set<string>()
            computeReads.set(spec, asked)
            spec.bindInputs((key) => {
                asked.add(key)
                return rttTextures.get(key) ?? (mediaResources?.[key] as {texture: unknown} | undefined)
            })
        }
        const samplerBindGroup = buildSamplerBindGroup()
        // Key each external (video/webcam) source by its texture key so a pass that
        // reads `ext.$.<key>` can re-import it every frame.
        const externalSources = new Map<string, () => unknown>()
        externalVersions = new Map()
        for (const e of ir.externalTextures) {
            externalSources.set(e.key, e.getSource)
            if (e.getVersion) externalVersions.set(e.key, e.getVersion)
        }
        const rttPasses = ir.rttPasses.map((p, i) => ({
            ...buildExecutablePass(p.fragment, {kind: 'rtt', key: p.textureKey}, mediaResources, externalSources, shared?.[i]),
            label: p.label,
        }))
        const finalPass = buildExecutablePass(ir.finalPass, {kind: 'canvas'}, mediaResources, externalSources, shared?.[ir.rttPasses.length])
        const {stepGates, gatesFeedCompute} = resolveGates(ir, rttPasses, finalPass, computeReads)
        current = {
            ir, uniformBindGroup, samplerBindGroup, computeSteps: ir.computeSteps, stepGates, gatesFeedCompute, rttPasses, finalPass, size, mediaResources,
        }
        // RTT textures can carry over by key from the last composition, with its content: draw
        // everything once (the new passes have never drawn anyway).
        mediaIdentity.clear()
        forceNext = true
    }

    /**
     * Find what a closed gate stops. A gate is a layer that has faded out (`CompositionIR.gates`):
     * while its opacity rests at exactly zero the branch around it is not taken, so a texture
     * sampled only inside that branch is not read at all, and whatever draws that texture can
     * stop. That is an RTT pass, or a compute that says its outputs depend only on what it reads
     * (`pure`: a blur's passes, never a simulation's, whose state must keep moving).
     *
     * Every reader has to be behind the same gate: a pass that samples the texture inside that
     * gate's branch alone (`FragmentSpec.gatedReads`), or a pass or a compute that is itself
     * closed by it.
     *
     * Computes run before the frame's passes, so a gated pass that feeds a gated compute is
     * drawn ahead of the computes on the frame its gate opens (`feedsCompute`, see
     * renderCurrent): the compute never reads what the pass held before the gate closed. Drawn
     * that early, such a pass must not itself sample a compute that has yet to catch up, so a
     * compute it samples is kept running however its readers are gated.
     */
    function resolveGates(
        ir: CompositionIR,
        rttPasses: ExecutablePass[],
        finalPass: ExecutablePass,
        computeReads: ReadonlyMap<CompositionIR['computeSteps'][number], ReadonlySet<string>>,
    ): {stepGates: Map<CompositionIR['computeSteps'][number], string>; gatesFeedCompute: boolean} {
        type Step = CompositionIR['computeSteps'][number]
        const stepGates = new Map<Step, string>()
        const gates = ir.gates
        if (!gates || Object.keys(gates).length === 0) return {stepGates, gatesFeedCompute: false}
        // Who reads each texture: the computes that bind it, the passes that sample it
        const computeReaders = new Map<string, Step[]>()
        for (const [step, keys] of computeReads) {
            for (const key of keys) {
                const list = computeReaders.get(key)
                if (list) list.push(step)
                else computeReaders.set(key, [step])
            }
        }
        const readers = new Map<string, ExecutablePass[]>()
        for (const pass of [...rttPasses, finalPass]) {
            for (const key of pass.fragment.reads) {
                const list = readers.get(key)
                if (list) list.push(pass)
                else readers.set(key, [pass])
            }
        }
        const producers = new Map<string, Step>()
        for (const step of ir.computeSteps) for (const key of step.outputKeys ?? []) producers.set(key, step)
        // Computes kept running whatever gates their readers (a pass drawn ahead samples them)
        const keptOpen = new Set<Step>()

        /** One attempt: whether any gated pass feeds a compute, or null when a compute had to be kept open. */
        const attempt = (): boolean | null => {
            stepGates.clear()
            for (const pass of rttPasses) {
                pass.gate = undefined
                pass.feedsCompute = undefined
            }
            // null: stays open. A pass or compute still being worked out counts as open too, which
            // settles a loop (a compute reading a pass that samples its output) on the safe side.
            const resolved = new Map<ExecutablePass | Step, string | null>()
            const gateOfKeys = (keys: readonly string[]): string | null => {
                let gate: string | null = null
                const behindSame = (behind: string | null): boolean => {
                    if (behind === null || !gates[behind] || (gate !== null && gate !== behind)) return false
                    gate = behind
                    return true
                }
                for (const key of keys) {
                    const sampling = readers.get(key)
                    const binding = computeReaders.get(key)
                    // Nothing reads it: left running, as before
                    if (!sampling?.length && !binding?.length) return null
                    for (const pass of sampling ?? []) if (!behindSame(pass.fragment.gatedReads?.[key] ?? gateOfPass(pass))) return null
                    for (const step of binding ?? []) if (!behindSame(gateOfStep(step))) return null
                }
                return gate
            }
            const gateOfPass = (pass: ExecutablePass): string | null => {
                if (pass.target.kind !== 'rtt') return null
                const known = resolved.get(pass)
                if (known !== undefined) return known
                resolved.set(pass, null)
                const gate = gateOfKeys([pass.target.key])
                resolved.set(pass, gate)
                return gate
            }
            const gateOfStep = (step: Step): string | null => {
                const known = resolved.get(step)
                if (known !== undefined) return known
                resolved.set(step, null)
                const outputs = step.pure && !step.writesBuffers && !keptOpen.has(step) ? step.outputKeys : undefined
                const gate = outputs && outputs.length > 0 ? gateOfKeys(outputs) : null
                resolved.set(step, gate)
                return gate
            }
            for (const step of ir.computeSteps) {
                const gate = gateOfStep(step)
                if (gate !== null) stepGates.set(step, gate)
            }
            for (const pass of rttPasses) {
                const gate = gateOfPass(pass)
                if (gate !== null) pass.gate = gate
            }
            // Root to leaves, so a pass comes after every pass that samples it
            let feeding = false
            let settled = true
            for (let i = rttPasses.length - 1; i >= 0; i--) {
                const pass = rttPasses[i]
                if (pass.gate === undefined) continue
                const key = (pass.target as {key: string}).key
                const bound = computeReaders.get(key)?.some((step) => stepGates.has(step)) ?? false
                if (!bound && !readers.get(key)?.some((reader) => reader.feedsCompute)) continue
                pass.feedsCompute = true
                feeding = true
                for (const read of pass.fragment.reads) {
                    const producer = producers.get(read)
                    if (producer && stepGates.has(producer)) {
                        keptOpen.add(producer)
                        settled = false
                    }
                }
            }
            return settled ? feeding : null
        }
        // Each attempt keeps one more compute open or settles, so this ends
        for (;;) {
            const feeding = attempt()
            if (feeding !== null) return {stepGates, gatesFeedCompute: feeding}
        }
    }

    function sharedPasses(): SharedPass[] {
        if (!current) return []
        return [...current.rttPasses, current.finalPass].map((pass) => ({
            pipeline: pass.pipeline,
            reads: pass.fragment.reads,
            externalReads: pass.fragment.externalReads,
            textureLayout: pass.fragment.textureLayout,
            externalLayout: pass.fragment.externalLayout,
        }))
    }

    function compile(): Promise<void> | null {
        if (!current) return null
        const pending: Promise<void>[] = []
        for (const pass of [...current.rttPasses, current.finalPass]) {
            const pipeline = pass.pipeline as unknown as {initAsync?: () => Promise<void>}
            if (typeof pipeline.initAsync === 'function') pending.push(pipeline.initAsync())
        }
        return pending.length ? settleAll(pending) : null
    }

    // ── execute one pass ────────────────────────────────────────────────────────────────
    /** Draw one pass. False when it couldn't draw (an external texture isn't ready yet). */
    function execPass(pass: ExecutablePass, view: unknown, timer?: GpuPassTimer, label?: string, encoder?: GPUCommandEncoder): boolean {
        // Steady state: replay the pass's raw parts (profiled frames keep TypeGPU's path, which
        // carries the timestamp writes)
        if (encoder && !timer) {
            const drawn = execRaw(pass, view, encoder)
            if (drawn !== RAW_UNAVAILABLE) return drawn === RAW_DRAWN
        }
        let p = pass.pipeline
        // Record into the frame's shared encoder (one submit per frame, see beginFrameEncoder);
        // without one, TypeGPU makes and submits its own per draw
        if (encoder) p = p.with(encoder as never)
        if (current?.uniformBindGroup) p = p.with(current.uniformBindGroup)
        // Rebuild the group-1 bind group if a media shader swapped its backing texture since it
        // was built (ImageTexture load / Text re-raster / HTMLInCanvas resize). Cheap — a bind-group
        // rebuild, no pipeline rebuild, no recompose. Detected by backing-texture identity change.
        if (pass.mediaReads && pass.mediaReads.length > 0 && current?.mediaResources) {
            let swapped = false
            for (const key of pass.mediaReads) {
                const tex = (current.mediaResources[key] as {texture: unknown}).texture
                if (tex !== pass.mediaSnapshot!.get(key)) swapped = true
            }
            if (swapped) refreshMediaBindGroup(pass)
        }
        if (pass.textureBindGroup) p = p.with(pass.textureBindGroup)
        if (pass.fragment.usesSamplers && current?.samplerBindGroup) p = p.with(current.samplerBindGroup)
        // A pass that samples an external texture needs its group-3 binding rebuilt
        // this frame. If no source is ready (getSource → null: video still loading / paused), SKIP
        // the draw — the pipeline layout requires group 3, so drawing without it is invalid. Logged
        // once per composition to avoid per-frame spam; the pass renders normally once a frame lands.
        if (pass.fragment.externalReads.length > 0) {
            const bg = pass.externalBinding?.update() ?? null
            if (!bg) {
                if (!pass.externalSkipLogged) {
                    debugWarn(`[${LABEL}] external texture not ready — skipping pass (${pass.fragment.externalReads.join(', ')})`)
                    pass.externalSkipLogged = true
                }
                return false
            }
            p = p.with(bg)
        }
        const writes = timer?.next(label)
        if (writes) p = p.withTimestampWrites(writes)
        p.withColorAttachment({view} as never).draw(3)
        return true
    }

    /** Rebuild a pass's group-1 bind group after a media texture it reads was swapped. */
    function refreshMediaBindGroup(pass: ExecutablePass): void {
        pass.textureBindGroup = buildTextureBindGroup(pass.fragment, current?.mediaResources)
        pass.raw = undefined
        if (!current?.mediaResources) return
        for (const key of pass.mediaReads ?? []) {
            pass.mediaSnapshot!.set(key, (current.mediaResources[key] as {texture: unknown}).texture)
        }
    }

    /** Resolve a pass into its raw parts, or null when it has to draw through TypeGPU. */
    function resolveRaw(pass: ExecutablePass): RawPass | null {
        let p = pass.pipeline
        if (current?.uniformBindGroup) p = p.with(current.uniformBindGroup)
        if (pass.textureBindGroup) p = p.with(pass.textureBindGroup)
        if (pass.fragment.usesSamplers && current?.samplerBindGroup) p = p.with(current.samplerBindGroup)
        const external = pass.fragment.externalReads.length > 0
        const parts = resolveRawPipeline<GPURenderPipeline>(root, p, external ? [pass.fragment.externalLayout] : [])
        if (!parts || (external && parts.dynamicIndex[0] < 0)) return null
        // TypeGPU's defaults for a color attachment (clear to transparent, store)
        const attachment = {view: undefined as unknown as GPUTextureView, loadOp: 'clear', storeOp: 'store'} as GPURenderPassColorAttachment
        return {
            pipeline: parts.pipeline,
            groups: parts.groups,
            externalIndex: external ? parts.dynamicIndex[0] : -1,
            attachment,
            descriptor: {colorAttachments: [attachment]},
        }
    }

    /**
     * Record a pass straight onto `encoder` from its raw parts: RAW_DRAWN, RAW_SKIPPED (its
     * external texture isn't ready, nothing to draw this frame) or RAW_UNAVAILABLE (the pass
     * can't be replayed raw and the caller draws it through TypeGPU).
     */
    function execRaw(pass: ExecutablePass, view: unknown, encoder: GPUCommandEncoder): number {
        // A media texture swapped since the bind group was built: rebuild it (see execPass)
        if (pass.mediaReads && pass.mediaReads.length > 0 && current?.mediaResources) {
            for (const key of pass.mediaReads) {
                if ((current.mediaResources[key] as {texture: unknown}).texture !== pass.mediaSnapshot!.get(key)) {
                    refreshMediaBindGroup(pass)
                    break
                }
            }
        }
        if (pass.raw === undefined) pass.raw = resolveRaw(pass)
        const raw = pass.raw
        if (!raw) return RAW_UNAVAILABLE
        let externalGroup: GPUBindGroup | undefined
        if (raw.externalIndex >= 0) {
            const bg = pass.externalBinding?.update() ?? null
            if (!bg) {
                if (!pass.externalSkipLogged) {
                    debugWarn(`[${LABEL}] external texture not ready — skipping pass (${pass.fragment.externalReads.join(', ')})`)
                    pass.externalSkipLogged = true
                }
                return RAW_SKIPPED
            }
            externalGroup = root.unwrap(bg)
        }
        // The canvas hands out a new texture each frame; an RTT keeps its view until it's resized
        raw.attachment.view = typeof (view as GPUCanvasContext).getCurrentTexture === 'function'
            ? (view as GPUCanvasContext).getCurrentTexture().createView()
            : (view as GPUTextureView)
        const rp = encoder.beginRenderPass(raw.descriptor)
        rp.setPipeline(raw.pipeline)
        const groups = raw.groups
        for (let i = 0; i < groups.length; i++) rp.setBindGroup(groups[i].index, groups[i].group)
        if (externalGroup) rp.setBindGroup(raw.externalIndex, externalGroup)
        rp.draw(3)
        rp.end()
        return RAW_DRAWN
    }

    /**
     * One command encoder for a frame's render passes, submitted once at the end: each pass as
     * its own submit (TypeGPU's default without an encoder) costs a driver round trip, and in
     * Chrome a message to the GPU process, per pass. Null when the device can't make one (the
     * GPU-free test mocks), in which case passes submit individually as before.
     */
    function beginFrameEncoder(): GPUCommandEncoder | null {
        const device = root.device as GPUDevice | undefined
        return typeof device?.createCommandEncoder === 'function' ? device.createCommandEncoder({label: 'shaders frame'}) : null
    }

    function submitFrameEncoder(encoder: GPUCommandEncoder | null): void {
        if (encoder) root.device.queue.submit([encoder.finish()])
    }

    function render(canvasView: unknown, frameParams: unknown, afterCompute?: () => void, timer?: GpuPassTimer, changes?: FrameChangeSource): boolean {
        rested = false
        if (!current) return false
        const previous = rendering
        rendering = api
        // Everything this frame records (compute dispatches, then passes) goes into one encoder
        // with one submit, in the order it ran (see frameEncoder.ts)
        const device = root.device as GPUDevice | undefined
        const batching = beginFrameBatch(device)
        try {
            return renderCurrent(current, canvasView, frameParams, afterCompute, timer, changes, batching ? device : undefined)
        } catch (error) {
            // The frame took its changes and marked passes drawn, but never submitted them: the
            // next frame redraws everything
            forceNext = true
            throw error
        } finally {
            rendering = previous
            // Also after a throw: what the frame did record ran on the CPU side (a simulation
            // stepped, a guard noted its run), so it is submitted
            if (batching) endFrameBatch(device)
        }
    }

    function renderCurrent(
        comp: NonNullable<typeof current>,
        canvasView: unknown,
        frameParams: unknown,
        afterCompute?: () => void,
        timer?: GpuPassTimer,
        changes?: FrameChangeSource,
        batchDevice?: GPUDevice,
    ): boolean {
        // A media texture swapped (an image loaded at its native size, text re-rastered into a
        // new texture) or written in place has new content. Checked before compute, so a compute
        // reading an image sees this frame's upload, and again after (collection can write too).
        const checkMedia = (written: boolean): void => {
            if (!comp.mediaResources) return
            for (const [key, resource] of Object.entries(comp.mediaResources)) {
                if (rttTextures.has(key)) continue
                const texture = (resource as {texture: unknown}).texture
                if (mediaIdentity.get(key) !== texture) {
                    mediaIdentity.set(key, texture)
                    bump(key)
                } else if (written) {
                    bump(key)
                }
            }
        }
        const writtenBefore = changes?.writesBefore() ?? false
        checkMedia(writtenBefore)

        // 1. Compute passes (registry order). A compute that dispatches has new outputs; one that
        // outputs a storage buffer (which passes don't list as a read) redraws everything.
        let buffersWritten = false
        // Whether this frame had any GPU work to do (see `rested`)
        let worked = false
        const gates = comp.ir.gates
        const closed = (gate: string | undefined): boolean => gate !== undefined && gates?.[gate]?.() === false
        // A gate that opened: its passes hold what they drew before it closed (or nothing yet),
        // and a compute behind the same gate reads them. Those passes draw now, ahead of the
        // computes, in their own order (a later one may sample an earlier one). Step 2 draws
        // them again where something they read changed since (this frame's uniforms, a
        // simulation that stepped): one more pass on the frame a layer fades back in.
        if (comp.gatesFeedCompute) {
            let own: GPUCommandEncoder | null | undefined
            for (const pass of comp.rttPasses) {
                if (!pass.feedsCompute || pass.drawnVersions !== null || closed(pass.gate)) continue
                const key = (pass.target as {key: string}).key
                const rt = rttTextures.get(key)
                if (!rt) continue
                // With a frame batch open the frame's one encoder keeps the order. Without, the
                // computes submit as they dispatch, so these are submitted before them.
                if (!batchDevice && own === undefined) own = beginFrameEncoder()
                const encoder = batchDevice ? frameBatchEncoder(batchDevice) ?? undefined : own ?? undefined
                if (execPass(pass, renderView(rt), timer, `${pass.label ?? 'layer'} · render to texture`, encoder)) {
                    bump(key)
                    markDrawn(pass)
                    worked = true
                }
            }
            if (own) submitFrameEncoder(own)
        }
        for (const step of comp.computeSteps) {
            // Its layer has faded out: nothing samples what it would compute
            if (comp.stepGates.size > 0 && closed(comp.stepGates.get(step))) continue
            reuseRollbacks = []
            try {
                const steps = step.getComputeNodes(frameParams)
                if (steps && steps.length) {
                    // Its own writes (inline uniform steps) are this dispatch, not a media change.
                    uncounted(() => dispatcher.dispatch(steps, labelledTimer(timer, step.label ?? 'compute')))
                    for (const key of step.outputKeys ?? []) bump(key)
                    if (step.writesBuffers) buffersWritten = true
                    worked = true
                }
            } catch (e) {
                // Nothing was submitted for this compute: its guards must not skip it next frame
                for (const rollback of reuseRollbacks) rollback()
                throw e
            } finally {
                reuseRollbacks = null
            }
        }
        // Uniform patches written DURING compute collection (a compute node's setExtraField —
        // e.g. the volumetric field's _vf* sample-domain params on an activeRes bucket crossing)
        // land after the frame's store flush, so without a second flush here the fragment samples
        // the freshly re-marched field with LAST frame's domain params — a one-frame wrong-scale
        // flash on every bucket crossing (scale drags cross buckets constantly). The flush is
        // dirty-coalesced, so this is a no-op on frames where collection patched nothing.
        afterCompute?.()

        // What changed this frame. Without `changes` (tests, hand-driven renders) draw everything.
        // A queue write from outside the renderer can't be traced to the passes that read it (a
        // buffer a fragment reads isn't listed), so it redraws every pass.
        const frame = changes?.read()
        const force = !frame || frame.force || forceNext || buffersWritten || writtenBefore || frame.mediaWritten
        forceNext = false
        checkMedia(frame?.mediaWritten ?? false)
        const needsDraw = (pass: ExecutablePass): boolean => {
            if (force || !pass.drawnVersions) return true
            // A video is drawn again when it shows a new frame, not on every display frame
            if (pass.fragment.externalReads.length > 0 && externalChanged(pass)) return true
            if (frame!.members.size > 0) {
                if (!pass.uniformReads) return true
                for (const member of frame!.members) if (pass.uniformReads.has(member)) return true
            }
            for (const [key, version] of pass.drawnVersions) if (versionOf(key) !== version) return true
            return false
        }

        // 2 + 3 share one encoder and one submit, and with a frame batch open so does compute
        // (the afterCompute flush is a queue write, which submits what was recorded before it).
        // A queue write can end the batch's encoder at any point, so it's asked for per pass.
        let encoder: GPUCommandEncoder | null | undefined
        const encoderFor = (): GPUCommandEncoder | undefined => {
            if (batchDevice) return frameBatchEncoder(batchDevice) ?? undefined
            if (encoder === undefined) encoder = beginFrameEncoder()
            return encoder ?? undefined
        }
        // 2. RTT passes (leaves→root — the IR order is a valid topological order, so a pass sees
        // the versions its inputs got this frame).
        for (const pass of comp.rttPasses) {
            const key = (pass.target as {key: string}).key
            const rt = rttTextures.get(key)
            if (!rt) continue
            if (closed(pass.gate)) {
                // Nothing samples it while its layer is faded out. What it holds goes stale, so
                // it draws again whatever changed in between, as soon as the gate opens.
                pass.drawnVersions = null
                continue
            }
            if (!needsDraw(pass)) continue
            if (execPass(pass, renderView(rt), timer, `${pass.label ?? 'layer'} · render to texture`, encoderFor())) {
                worked = true
                bump(key)
                markDrawn(pass)
            } else {
                // What changed this frame is spent, so a pass that couldn't draw tries again
                // until it can (a video whose source went away and came back on the same frame)
                pass.drawnVersions = null
                if (!waitsOnVideo(pass)) worked = true
            }
        }
        // 3. Final pass → canvas. Skipped when nothing it reads changed: the canvas keeps the last frame.
        let drewCanvas = false
        if (needsDraw(comp.finalPass)) {
            drewCanvas = execPass(comp.finalPass, canvasView, timer, FINAL_PASS_LABEL, encoderFor())
            if (drewCanvas) {
                worked = true
                markDrawn(comp.finalPass)
            } else {
                comp.finalPass.drawnVersions = null
                if (!waitsOnVideo(comp.finalPass)) worked = true
            }
        }
        if (encoder) submitFrameEncoder(encoder)
        rested = !worked
        return drewCanvas
    }

    function encodeRtt(timer?: GpuPassTimer, encoder?: GPUCommandEncoder): void {
        if (!current) return
        for (const pass of current.rttPasses) {
            const key = (pass.target as {key: string}).key
            const rt = rttTextures.get(key)
            if (!rt) continue
            if (execPass(pass, renderView(rt), timer, `${pass.label ?? 'layer'} · render to texture`, encoder)) {
                bump(key)
                markDrawn(pass)
            }
        }
    }

    /** Remember the version of each texture `pass` read as it drew, to tell later whether they changed. */
    function markDrawn(pass: ExecutablePass): void {
        const seen = pass.drawnVersions ?? new Map<string, number>()
        for (const key of pass.fragment.reads) seen.set(key, versionOf(key))
        pass.drawnVersions = seen
        const external = pass.fragment.externalReads
        if (external.length > 0) {
            const drawn = pass.drawnExternal ?? (pass.drawnExternal = [])
            for (let i = 0; i < external.length; i++) drawn[i] = externalVersions.get(external[i])?.() ?? NaN
        }
    }

    /**
     * Whether `pass`, which couldn't draw, is only waiting for a video's first frame and will be
     * told when it comes (every source it samples reports its frames, and with that wakes the
     * frame loop): until then the frame has nothing to do, and the loop may rest.
     */
    function waitsOnVideo(pass: ExecutablePass): boolean {
        const external = pass.fragment.externalReads
        if (external.length === 0) return false
        for (let i = 0; i < external.length; i++) if (!externalVersions.has(external[i])) return false
        return true
    }

    /**
     * Whether a video `pass` samples shows a frame the pass hasn't drawn. A source that doesn't
     * report its frames (no version, or NaN) counts as new every time: the pass draws every frame.
     */
    function externalChanged(pass: ExecutablePass): boolean {
        const external = pass.fragment.externalReads
        const drawn = pass.drawnExternal
        if (!drawn) return true
        for (let i = 0; i < external.length; i++) {
            const version = externalVersions.get(external[i])
            if (!version || version() !== drawn[i]) return true
        }
        return false
    }

    function repaintRtt(timer?: GpuPassTimer): void {
        if (!current || current.rttPasses.length === 0) return
        const encoder = beginFrameEncoder()
        encodeRtt(timer, encoder ?? undefined)
        submitFrameEncoder(encoder)
    }

    // One view per RTT texture, kept until a resize replaces the texture (a new object)
    const rttViews = new WeakMap<object, unknown>()
    function renderView(rt: RenderTexture): unknown {
        // A raw render view over the RTT texture (RENDER_ATTACHMENT usage was flagged at
        // creation). Kept behind this helper so tests can mock `root.unwrap`.
        const texture = rt.texture as unknown
        if (!texture || typeof texture !== 'object') return root.unwrap(rt.texture).createView()
        let view = rttViews.get(texture)
        if (!view) {
            view = root.unwrap(rt.texture).createView()
            rttViews.set(texture, view)
        }
        return view
    }

    // Rebuild every bind group that references an RTT texture after a resize.
    // `buildTextureBindGroup` captures the RTT/media texture identities at build time; `rt.resize`
    // below destroys + recreates the backing GPU texture (a NEW identity), so a pass's cached
    // group-1 bind group — and any compute step's input bind group — now points at a DESTROYED
    // texture. Reusing it in the next submit is exactly the "Destroyed texture used in a submit"
    // validation error, and because WebGPU drops the whole command buffer on validation failure the
    // frame goes blank. Mirror setComposition's post-allocate rebuild so future submits only ever
    // bind live textures. Bind-group rebuild only: pipelines (format/entry unchanged) and external
    // bindings (rebuilt every frame in execPass) don't need it.
    function rebindPassTextures(pass: ExecutablePass): void {
        if (!pass.fragment.textureLayout || pass.fragment.reads.length === 0) return
        pass.textureBindGroup = buildTextureBindGroup(pass.fragment, current?.mediaResources)
        pass.raw = undefined
        if (pass.mediaReads && pass.mediaSnapshot && current?.mediaResources) {
            for (const key of pass.mediaReads) {
                pass.mediaSnapshot.set(key, (current.mediaResources[key] as {texture: unknown}).texture)
            }
        }
    }

    function resize(width: number, height: number): boolean {
        let recreated = false
        for (const rt of rttTextures.values()) {
            if (rt.resize(width, height)) recreated = true
        }
        if (!current) return recreated
        current.size = {width, height}
        // Nothing was destroyed + recreated, so no cached bind group can be stale.
        if (!recreated) return false
        // The recreated textures are empty: everything draws again
        forceNext = true
        // A compute pass may read a composition RTT boundary as input (Blur's child); re-resolve
        // those input bind groups against the recreated textures — same call setComposition makes.
        for (const spec of current.computeSteps) {
            spec.bindInputs?.((key) => rttTextures.get(key) ?? (current!.mediaResources?.[key] as {texture: unknown} | undefined))
        }
        for (const pass of current.rttPasses) rebindPassTextures(pass)
        rebindPassTextures(current.finalPass)
        return true
    }

    const api: PassManager = {
        setComposition,
        sharedPasses,
        compile,
        render,
        get rested() {
            return rested
        },
        textureVersion: versionOf,
        repaintRtt,
        resize,
        get textureCount() {
            return liveTextures.size
        },
        get passCount() {
            return current ? current.rttPasses.length + 1 : 0
        },
        dispose() {
            for (const rt of [...liveTextures]) rt.destroy()
            liveTextures.clear()
            rttTextures.clear()
            versions.clear()
            mediaIdentity.clear()
            current = null
        },
    }
    return api
}

/** Wait for every promise to settle, then reject with the first failure (if any). */
export async function settleAll(pending: Promise<unknown>[]): Promise<void> {
    const results = await Promise.allSettled(pending)
    const failed = results.find((r): r is PromiseRejectedResult => r.status === 'rejected')
    if (failed) throw failed.reason
}

function preferredCanvasFormat(): GPUTextureFormat {
    if (typeof navigator !== 'undefined' && navigator.gpu) return navigator.gpu.getPreferredCanvasFormat()
    return 'bgra8unorm'
}
