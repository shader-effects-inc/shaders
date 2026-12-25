/**
 * GPU pass timing: how long the GPU spent on one renderer's frame, from `timestamp-query`.
 *
 * Every pass the frame encodes (compute dispatches, render-to-texture passes, the final pass)
 * asks for a slot and writes a timestamp at its start and end. The frame's time is the time those
 * spans cover: the GPU's busy time on THIS renderer's work, not wall-clock time, so other
 * renderers sharing the device and the gaps between submissions don't count.
 *
 * Spans overlap: a tile-based GPU (Apple's) stamps a pass's start when its vertex work begins,
 * while its pixels still wait for the pass before. Summing whole spans counts that wait again
 * in every later pass, so each pass is charged only the time past where the passes before it
 * ended (see {@link chargePasses}).
 *
 * Browsers quantize timestamps (Chromium to 100µs by default), so a single cheap pass can read
 * 0 or 0.1ms. Average over many frames.
 */
import type {TgpuQuerySet, TgpuRoot} from 'typegpu'

/** The `withTimestampWrites` options for one pass. */
export interface PassTimestampWrites {
    querySet: TgpuQuerySet<'timestamp'>
    beginningOfPassWriteIndex: number
    endOfPassWriteIndex: number
}

export interface GpuPassTimer {
    /** Timestamp writes for the next pass, or null once this frame's slots are used up. `label`
     *  names the pass in the profile (the component and pass it belongs to). */
    next(label?: string): PassTimestampWrites | null
}

/** One pass's GPU time in a frame. Passes sharing a label are summed. */
export interface PassTime {
    label: string
    ms: number
    /** How many passes share this label (a grid's steps, a blur's two halves). */
    count: number
}

export interface GpuFrameTimer extends GpuPassTimer {
    /** Start a frame: slots count from zero again. */
    begin(): void
    /**
     * The frame's GPU time once its passes finish, or null if it timed no passes. `passes` is
     * how many were timed; `untimed` counts passes past the frame's slots, which `ms` leaves
     * out (the time is then partial). `spanMs` is first start to last end, gaps included.
     */
    read(): Promise<{ms: number; spanMs: number; passes: number; untimed: number; perPass: PassTime[]} | null>
    destroy(): void
}

/**
 * Passes one frame can time; a frame with more leaves the rest untimed. A custom component that
 * reads a photo in many small steps runs well over a hundred, and the passes past the limit are
 * the last ones: its main drawing and the final composite. Two timestamps each stays inside
 * WebGPU's 4096 per query set.
 */
export const MAX_PASSES = 1024

/**
 * What each pass cost, in nanoseconds, from its [start, end] stamps in submission order: the time
 * it kept the GPU busy past the end of every pass before it. The charges add up to the time the
 * passes cover together, however much they overlap; a missing or backwards pair charges 0.
 */
export function chargePasses(stamps: readonly (readonly [bigint, bigint])[]): {charges: bigint[]; span: bigint} {
    let frontier: bigint | null = null
    let first: bigint | null = null
    const charges: bigint[] = []
    for (const [start, end] of stamps) {
        if (end <= start) {
            charges.push(0n)
            continue
        }
        if (first === null || start < first) first = start
        const from: bigint = frontier !== null && frontier > start ? frontier : start
        charges.push(end > from ? end - from : 0n)
        if (frontier === null || end > frontier) frontier = end
    }
    return {charges, span: first !== null && frontier !== null ? frontier - first : 0n}
}

/** Whether this root's device can time passes. */
export function canTimeGpu(root: TgpuRoot): boolean {
    return root.enabledFeatures.has('timestamp-query')
}

export function createGpuFrameTimer(root: TgpuRoot): GpuFrameTimer {
    const querySet = root.createQuerySet('timestamp', MAX_PASSES * 2)
    let used = 0
    let untimed = 0
    const labels: string[] = []
    return {
        begin() {
            used = 0
            untimed = 0
            labels.length = 0
        },
        next(label) {
            if (used >= MAX_PASSES) {
                untimed++
                return null
            }
            const slot = used++
            labels[slot] = label ?? 'unnamed pass'
            return {querySet, beginningOfPassWriteIndex: slot * 2, endOfPassWriteIndex: slot * 2 + 1}
        },
        async read() {
            // This frame's metadata, taken before the readback wait so nothing timed meanwhile
            // can mix into it
            const passes = used
            const frameUntimed = untimed
            const frameLabels = labels.slice(0, passes)
            if (!passes) return null
            querySet.resolve()
            const stamps = await querySet.read()
            const {charges, span} = chargePasses(Array.from({length: passes}, (_, i) => [stamps[i * 2] ?? 0n, stamps[i * 2 + 1] ?? 0n] as const))
            let ns = 0n
            const byLabel = new Map<string, bigint>()
            const counts = new Map<string, number>()
            for (const [i, charge] of charges.entries()) {
                ns += charge
                const label = frameLabels[i] ?? 'unnamed pass'
                byLabel.set(label, (byLabel.get(label) ?? 0n) + charge)
                counts.set(label, (counts.get(label) ?? 0) + 1)
            }
            const perPass = [...byLabel].map(([label, t]) => ({label, ms: Number(t) / 1e6, count: counts.get(label) ?? 1}))
            return {ms: Number(ns) / 1e6, spanMs: Number(span) / 1e6, passes, untimed: frameUntimed, perPass}
        },
        destroy() {
            querySet.destroy()
        },
    }
}

/**
 * The next timestamp slot as raw WebGPU `timestampWrites`, for a pass encoded straight on the
 * device (a raw compute or render pass). Undefined when not profiling or out of slots.
 */
export function rawTimestampWrites(root: TgpuRoot, timer: GpuPassTimer | undefined, label?: string): GPUComputePassTimestampWrites | undefined {
    const writes = timer?.next(label)
    if (!writes) return undefined
    return {
        querySet: root.unwrap(writes.querySet) as unknown as GPUQuerySet,
        beginningOfPassWriteIndex: writes.beginningOfPassWriteIndex,
        endOfPassWriteIndex: writes.endOfPassWriteIndex,
    }
}

/** A timer that names every pass taken through it `<label>` or `<label> · <pass>`. */
export function labelledTimer(timer: GpuPassTimer | undefined, label: string): GpuPassTimer | undefined {
    if (!timer) return undefined
    return {next: (pass) => timer.next(pass ? `${label} · ${pass}` : label)}
}
