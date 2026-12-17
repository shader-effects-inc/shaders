/**
 * Lets an input whose output depends only on its source and its values (a blur, a bloom) skip
 * its dispatch while they're unchanged: the output texture already holds the result. The std
 * twin of gpu/kit/reuse.ts, keyed on an InputTexture's `version` instead of a composition key.
 */
import type {InputTexture} from './types'
import {noteReuseRollback} from '../../gpu/passManager'

export interface InputReuse {
    /**
     * True when `source` holds the same content and `values` match the last call that returned
     * false. A source with no version (one that can't say when it changes) never matches.
     */
    same(source: InputTexture, values: unknown): boolean
}

export function inputReuse(): InputReuse {
    let last: string | null = null
    let lastTexture: unknown = null
    return {
        same(source, values) {
            const version = source.version?.()
            const texture = source.current()
            if (version === undefined || Number.isNaN(version)) {
                last = null
                return false
            }
            const key = `${version},${JSON.stringify(values)}`
            // A swapped texture (resized, reloaded) has new content whatever its version says
            const same = key === last && texture === lastTexture
            last = key
            lastTexture = texture
            // If this input's compute then fails to collect or dispatch, forget the run
            if (!same) {
                noteReuseRollback(() => {
                    if (last === key) last = null
                })
            }
            return same
        },
    }
}
