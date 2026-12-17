/**
 * Notices GPU queue writes the renderer didn't make itself, so a frame that would look the same
 * can be skipped without missing an in-place texture update.
 *
 * The renderer skips GPU work when nothing a pass reads changed (see passManager). Uniforms and
 * compute dispatches it tracks directly, but textures and buffers can also be written straight
 * to the queue: text re-rastered by a render callback, an image or font that finished loading,
 * an SDF field generated asynchronously. Rather than have every such call site report itself
 * (and every future one remember to), the device's queue is wrapped once: `writeTexture`,
 * `copyExternalImageToTexture` and `writeBuffer` bump a counter.
 *
 * A write made while a renderer's frame is open (`withFrameScope`) counts for that renderer. A
 * write made outside any frame counts for every renderer on the device: it can't be attributed,
 * so they all redraw once. Writes inside `uncounted` (the uniform flush, which the store already
 * reports per member) count for nobody.
 *
 * A small `writeBuffer` whose bytes match the last write at the same buffer and offset doesn't
 * count either: the buffer's content didn't change. Setups that rewrite their params every frame
 * (the 3D shape march params) then don't keep a still frame redrawing. The write itself still
 * goes to the GPU exactly as before.
 */

/** Write counters for one frame scope. */
export interface QueueWriteScope {
    writes: number
}

interface QueueState {
    /** Writes made outside any frame scope. */
    asyncWrites: number
}

const states = new WeakMap<object, QueueState>()
let activeScope: QueueWriteScope | null = null
let uncountedDepth = 0

const WRAPPED = ['writeTexture', 'copyExternalImageToTexture', 'writeBuffer'] as const

/** Writes up to this many bytes are compared with the last write at the same place. */
const COMPARE_BYTES = 4096
/** The last bytes written per buffer, keyed by `offset:length`. */
const lastBytes = new WeakMap<object, Map<string, Uint8Array>>()

/** The bytes a `writeBuffer(buffer, offset, data, dataOffset?, size?)` call writes. */
function bytesOf(data: unknown, dataOffset = 0, size?: number): Uint8Array | null {
    if (ArrayBuffer.isView(data)) {
        const unit = (data as unknown as {BYTES_PER_ELEMENT?: number}).BYTES_PER_ELEMENT ?? 1
        const start = data.byteOffset + dataOffset * unit
        const length = size !== undefined ? size * unit : data.byteLength - dataOffset * unit
        return new Uint8Array(data.buffer, start, Math.max(0, length))
    }
    if (data instanceof ArrayBuffer) return new Uint8Array(data, dataOffset, size ?? data.byteLength - dataOffset)
    return null
}

/** True when this writeBuffer call writes the same bytes as the last one at that place. */
function sameAsLastWrite(args: unknown[]): boolean {
    const [buffer, offset, data, dataOffset, size] = args as [object, number, unknown, number | undefined, number | undefined]
    if (!buffer || typeof buffer !== 'object') return false
    let bytes: Uint8Array | null
    try {
        bytes = bytesOf(data, dataOffset, size)
    } catch {
        return false
    }
    if (!bytes || bytes.byteLength > COMPARE_BYTES) return false
    let perBuffer = lastBytes.get(buffer)
    if (!perBuffer) lastBytes.set(buffer, (perBuffer = new Map()))
    const key = `${offset}:${bytes.byteLength}`
    const previous = perBuffer.get(key)
    if (previous && previous.byteLength === bytes.byteLength && previous.every((b, i) => b === bytes![i])) return true
    perBuffer.set(key, bytes.slice())
    return false
}

/**
 * Wrap the device's queue (once per device; later calls are no-ops). Returns the device's
 * state, or null when the device has no queue to wrap (the GPU-free test mocks).
 */
export function trackQueueWrites(device: unknown): QueueState | null {
    const queue = (device as {queue?: Record<string, unknown>} | null | undefined)?.queue
    if (!queue || typeof queue !== 'object') return null
    const existing = states.get(queue)
    if (existing) return existing
    const state: QueueState = {asyncWrites: 0}
    states.set(queue, state)
    for (const name of WRAPPED) {
        const original = queue[name]
        if (typeof original !== 'function') continue
        // An own property on this queue object only: other devices and the prototype are untouched.
        queue[name] = function (this: unknown, ...args: unknown[]) {
            // Compared (and recorded) on every write, counted or not, so the record always
            // holds what's in the buffer
            const unchanged = name === 'writeBuffer' && sameAsLastWrite(args)
            if (uncountedDepth === 0 && !unchanged) {
                if (activeScope) activeScope.writes++
                else state.asyncWrites++
            }
            return (original as (...a: unknown[]) => unknown).apply(this, args)
        }
    }
    return state
}

/** Writes made outside any frame on this device so far (a running count). */
export function asyncWriteCount(device: unknown): number {
    const queue = (device as {queue?: object} | null | undefined)?.queue
    return (queue && states.get(queue)?.asyncWrites) || 0
}

/** Run `fn` with queue writes counted into `scope`. Nests: the innermost scope wins. */
export function withFrameScope<T>(scope: QueueWriteScope, fn: () => T): T {
    const previous = activeScope
    activeScope = scope
    try {
        return fn()
    } finally {
        activeScope = previous
    }
}

/** Run `fn` without counting its queue writes (the renderer's own, already tracked elsewhere). */
export function uncounted<T>(fn: () => T): T {
    uncountedDepth++
    try {
        return fn()
    } finally {
        uncountedDepth--
    }
}
