/**
 * Warnings for whoever is writing a component: something compiles and runs, but probably not the
 * way it was meant (an option that doesn't exist, a value past a cap). Kept apart from
 * `authorError`, whose messages mean the component is broken.
 */
// Maintainer notes. Words warn while a definition is being made (`pass({resolution})`), so a host
// that evaluates a stored component wraps that in `collectAuthorWarnings` and shows what it gets
// next to its other hints. Nothing is printed on a page that isn't being debugged: the console
// stays quiet unless debugging is on or a hand-written body has been composed.
import {debugError, hasCustomWgsl, isShadersDebug} from '../gpu/support'

const listeners = new Set<(message: string) => void>()

/**
 * Be told about every author warning. The listener gets one line of text, whether or not
 * debugging is on. Returns a function that unsubscribes.
 *
 * @see collectAuthorWarnings
 */
export function onAuthorWarning(listener: (message: string) => void): () => void {
    listeners.add(listener)
    return () => {
        listeners.delete(listener)
    }
}

/** Tell the author something works but probably not as intended. Never marks the component broken. */
export function authorWarning(message: string): void {
    for (const listener of listeners) {
        try {
            listener(message)
        } catch (e) {
            debugError('[shaders] onAuthorWarning listener threw:', e)
        }
    }
    if (isShadersDebug() || hasCustomWgsl()) console.warn(`[shaders] ${message}`)
}

/**
 * Run `make` (evaluating a component, calling `defineShader`) and return its result with the
 * warnings raised while it ran, each once.
 *
 * @example
 * ```ts
 * const {result, warnings} = collectAuthorWarnings(() => evaluateComponentIR(ir))
 * ```
 */
export function collectAuthorWarnings<T>(make: () => T): {result: T; warnings: string[]} {
    const seen = new Set<string>()
    const stop = onAuthorWarning((m) => seen.add(m))
    try {
        return {result: make(), warnings: [...seen]}
    } finally {
        stop()
    }
}

/** Option names other tools use for the same thing, tried before spelling distance. */
const SYNONYMS: Readonly<Record<string, readonly string[]>> = {
    resolution: ['scale', 'size'], scale: ['resolution'], size: ['resolution', 'scale'], res: ['resolution', 'scale'],
    width: ['size', 'resolution'], height: ['size', 'resolution'], steps: ['step'], amount: ['count'], blur: ['radius'],
    strength: ['radius'], samples: ['scale'], outputs: ['derive'],
}

/** Edits between two names: a letter added, dropped, changed, or two neighbours swapped. */
function editDistance(a: string, b: string): number {
    const rows = [Array.from({length: b.length + 1}, (_, i) => i)]
    for (let i = 1; i <= a.length; i++) {
        const row = [i]
        for (let j = 1; j <= b.length; j++) {
            row[j] = Math.min(rows[i - 1]![j]! + 1, row[j - 1]! + 1, rows[i - 1]![j - 1]! + (a[i - 1] === b[j - 1] ? 0 : 1))
            if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) row[j] = Math.min(row[j]!, rows[i - 2]![j - 2]! + 1)
        }
        rows.push(row)
    }
    return rows[a.length]![b.length]!
}

/** The known name closest to what was written, or null when nothing is near. */
export function closestName(name: string, known: readonly string[]): string | null {
    const lower = name.toLowerCase()
    const same = known.find((k) => k.toLowerCase() === lower)
    if (same) return same
    const synonym = Object.hasOwn(SYNONYMS, lower) ? SYNONYMS[lower]!.find((k) => known.includes(k)) : undefined
    if (synonym) return synonym
    let best: string | null = null
    let bestD = Math.max(1, Math.floor(name.length / 3)) + 1
    for (const k of known) {
        const dist = editDistance(lower, k.toLowerCase())
        if (dist < bestD) {
            best = k
            bestD = dist
        }
    }
    return best
}
