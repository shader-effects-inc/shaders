/**
 * Lets a compute whose result depends only on its inputs (a blur of its child, a bloom) skip
 * dispatching while they're unchanged, the way the volumetric field and voxels already skip.
 *
 * The engine can't decide this from outside: a blur and a simulation both dispatch every frame,
 * but only the blur would produce the same result from the same inputs. So the compute says so
 * itself: before dispatching it asks `same(textures, values)` with the textures it reads and the
 * values its kernels use, and returns no steps when they match its last dispatch. A texture's
 * content version comes from the pass manager (an RTT's moves when its pass draws). Skipping a
 * dispatch leaves the output texture holding the last result, which is what this frame would
 * have computed. When nothing else changed either, the whole frame is skipped (passManager).
 */
import {noteReuseRollback, textureVersion} from '../passManager'

export interface ComputeReuse {
    /**
     * True when the textures' contents and `values` match the last call that returned false, so
     * the compute can skip dispatching. Records them otherwise. Outside a render (no texture
     * versions) it is always false.
     */
    same(textures: readonly ({key: string} | null | undefined)[], values: unknown): boolean
    /** Forget the last dispatch (an input rebound, a buffer reallocated): the next call runs. */
    reset(): void
}

export function computeReuse(): ComputeReuse {
    let last: string | null = null
    return {
        same(textures, values) {
            let key = ''
            for (const t of textures) {
                if (!t) continue
                const version = textureVersion(t.key)
                if (Number.isNaN(version)) {
                    last = null
                    return false
                }
                key += `${version},`
            }
            key += JSON.stringify(values)
            if (key === last) return true
            last = key
            // If this compute then fails to collect or dispatch, forget the run
            noteReuseRollback(() => {
                if (last === key) last = null
            })
            return false
        },
        reset() {
            last = null
        },
    }
}
