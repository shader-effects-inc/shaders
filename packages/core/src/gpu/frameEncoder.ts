/**
 * One command encoder for everything a frame records, submitted once.
 *
 * A submit is a message to the GPU process (and a driver round trip): a frame that dispatched
 * five compute steps and drew three passes used to make six of them. While a frame batch is open
 * on a device, compute dispatches and render passes record into one shared encoder instead, and
 * the frame ends with a single submit.
 *
 * Order is kept exactly. Commands in an encoder run when it is submitted, while queue writes
 * (`writeBuffer`, `writeTexture`, `copyExternalImageToTexture`) and other submits take effect in
 * call order. So anything recorded so far is submitted first whenever one of those is about to
 * happen: the wrapped queue (queueWrites.ts) calls {@link flushFrameBatch} before every write and
 * every submit that isn't the batch's own. A step that writes its params and then dispatches
 * (`write A → dispatch → write B → dispatch`) therefore still runs as written; the batch only
 * merges submits that had nothing between them.
 *
 * Batching needs that wrapped queue, so it is off for a device until {@link enableFrameBatching}
 * (called once the queue is wrapped). Without it, and outside a frame, {@link frameBatchEncoder}
 * returns null and every caller records and submits on its own, as before.
 */

interface FrameBatch {
    /** Open scopes: a frame, plus any render nested inside it. */
    depth: number
    /** Commands recorded and not yet submitted. */
    encoder: GPUCommandEncoder | null
    /** How many times recorded commands were submitted: tells one run of commands from the next. */
    serial: number
}

const batches = new WeakMap<object, FrameBatch>()

/** Allow frame batches on `device`. Returns its batch state (the wrapped queue keeps it at hand). */
export function enableFrameBatching(device: unknown): FrameBatch | null {
    if (!device || typeof device !== 'object') return null
    let batch = batches.get(device)
    if (!batch) {
        batch = {depth: 0, encoder: null, serial: 0}
        batches.set(device, batch)
    }
    return batch
}

/** Submit `batch`'s recorded commands, if any. The scope stays open: the next record starts a new encoder. */
export function submitBatch(device: GPUDevice, batch: FrameBatch): void {
    const encoder = batch.encoder
    if (!encoder) return
    // Cleared first: the submit below goes through the wrapped queue, which flushes the batch
    batch.encoder = null
    batch.serial++
    device.queue.submit([encoder.finish()])
}

/** Open a frame batch. False when the device can't batch (no wrapped queue, a test mock). */
export function beginFrameBatch(device: unknown): boolean {
    const batch = device && typeof device === 'object' ? batches.get(device) : undefined
    if (!batch || typeof (device as GPUDevice).createCommandEncoder !== 'function') return false
    batch.depth++
    return true
}

/** Close a frame batch opened by {@link beginFrameBatch}, submitting what it recorded. */
export function endFrameBatch(device: unknown): void {
    const batch = device && typeof device === 'object' ? batches.get(device) : undefined
    if (!batch || batch.depth === 0) return
    batch.depth--
    if (batch.depth === 0) submitBatch(device as GPUDevice, batch)
}

/** Whether a frame batch is open on `device` (without starting an encoder). */
export function frameBatchOpen(device: unknown): boolean {
    const batch = device && typeof device === 'object' ? batches.get(device) : undefined
    return !!batch && batch.depth > 0
}

/**
 * The encoder to record into while a frame batch is open on `device`, or null when none is:
 * the caller then makes and submits its own.
 */
export function frameBatchEncoder(device: unknown): GPUCommandEncoder | null {
    const batch = device && typeof device === 'object' ? batches.get(device) : undefined
    if (!batch || batch.depth === 0) return null
    return (batch.encoder ??= (device as GPUDevice).createCommandEncoder({label: 'shaders frame'}))
}

/** Submit what the open batch on `device` recorded so far (an ordering barrier, see the file comment). */
export function flushFrameBatch(device: unknown): void {
    const batch = device && typeof device === 'object' ? batches.get(device) : undefined
    if (batch?.encoder) submitBatch(device as GPUDevice, batch)
}

// ── Buffers the recorded commands read ───────────────────────────────────────────────────

/** The run of recorded commands (a batch's serial) that last read each buffer. */
const recordedReads = new WeakMap<object, number>()

/**
 * Note that a command just recorded on `device`'s open batch reads `buffer`. Needed only for a
 * buffer whose owner writes it with {@link readInBatch} deciding whether the write must wait.
 */
export function noteBatchRead(device: unknown, buffer: object): void {
    const batch = device && typeof device === 'object' ? batches.get(device) : undefined
    if (batch) recordedReads.set(buffer, batch.serial)
}

/**
 * Whether commands recorded on `device`'s batch and not submitted yet read `buffer`, as far as
 * {@link noteBatchRead} was told. A write to it has to wait for them (an ordered write, which
 * submits them first); when none do, the write can go straight to the queue and the frame keeps
 * its one encoder.
 */
export function readInBatch(device: unknown, buffer: object): boolean {
    const batch = device && typeof device === 'object' ? batches.get(device) : undefined
    return !!batch?.encoder && recordedReads.get(buffer) === batch.serial
}

// ── Error epochs ─────────────────────────────────────────────────────────────────────────

const errorEpochs = new WeakMap<object, {count: number}>()

/**
 * How many uncaptured errors `device` has raised so far. Work recorded into a frame batch runs
 * without an error scope of its own once it has proven itself (see std/inputs/module.ts); when
 * this count moves, such work validates itself again for a few runs, so a pass that started
 * failing is found and switched off on its own instead of failing the frame it shares.
 */
export function deviceErrorEpoch(device: unknown): number {
    if (!device || typeof device !== 'object') return 0
    let epoch = errorEpochs.get(device)
    if (!epoch) {
        epoch = {count: 0}
        errorEpochs.set(device, epoch)
        const counted = epoch
        const target = device as {addEventListener?: (type: string, listener: () => void) => void}
        if (typeof target.addEventListener === 'function') {
            target.addEventListener('uncapturederror', () => {
                counted.count++
            })
        }
    }
    return epoch.count
}
