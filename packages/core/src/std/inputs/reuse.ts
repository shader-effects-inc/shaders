/**
 * Lets an input whose output depends only on its sources and its values (a blur, a bloom, a
 * `pass` with no clock in it) skip its dispatch while they're unchanged: the output texture
 * already holds the result. The std twin of gpu/kit/reuse.ts, keyed on each InputTexture's
 * `version` instead of a composition key.
 */
import type {InputTexture} from './types'
import {noteReuseRollback} from '../../gpu/passManager'

export interface InputReuse {
    /**
     * True when every source holds the same content and `values` match the last call that
     * returned false. A source with no version (one that can't say when it changes) never matches.
     */
    same(sources: InputTexture | readonly InputTexture[], values: unknown): boolean
    /** Forget the last run, so the next call doesn't match. */
    reset(): void
}

export function inputReuse(): InputReuse {
    let last: string | null = null
    let lastTextures: unknown[] = []
    return {
        same(sources, values) {
            const list: readonly InputTexture[] = Array.isArray(sources) ? sources : [sources as InputTexture]
            const versions: number[] = []
            for (const source of list) {
                const version = source.version?.()
                if (version === undefined || Number.isNaN(version)) {
                    last = null
                    return false
                }
                versions.push(version)
            }
            const textures = list.map((source) => source.current())
            const key = `${versions.join(',')};${JSON.stringify(values)}`
            // A swapped texture (resized, reloaded) has new content whatever its version says
            const same = key === last && textures.length === lastTextures.length && textures.every((t, i) => t === lastTextures[i])
            last = key
            lastTextures = textures
            // If this input's compute then fails to collect or dispatch, forget the run
            if (!same) {
                noteReuseRollback(() => {
                    if (last === key) last = null
                })
            }
            return same
        },
        reset() {
            last = null
        },
    }
}
