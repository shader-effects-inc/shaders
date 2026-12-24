/**
 * Google Fonts runtime loading.
 *
 * Loads any Google font at runtime by injecting a css2 stylesheet link — no API key needed
 * (the Webfonts API key is only required for enumerating the catalog, which dotcom proxies
 * server-side). Generalizes the inline loader pattern from the Ascii shader.
 */

/** Builds a Google Fonts css2 URL for a single family/weight/italic combination. */
export function googleFontCss2Url(family: string, weight: number = 400, italic: boolean = false, text?: string): string {
    const fam = family.trim().replace(/ /g, '+')
    let url = `https://fonts.googleapis.com/css2?family=${fam}:ital,wght@${italic ? 1 : 0},${weight}&display=swap`
    if (text) url += `&text=${encodeURIComponent(text)}`
    return url
}

// Dedupe: fonts whose face has really arrived, and loads currently in flight. A load that failed is
// in neither, so the next call tries again.
const loadedFonts = new Set<string>()
const pendingLoads = new Map<string, Promise<void>>()

/**
 * Loads a Google font (family + weight + italic) and resolves once the browser has it.
 * Safe to call repeatedly — concurrent and repeat calls share one load. If the requested
 * weight/style isn't published for the family (css2 responds 400), retries at regular 400
 * and lets the browser synthesize bold/oblique. Never rejects: when nothing could be loaded it
 * resolves too, and the caller draws with whatever font the page has.
 */
export function loadGoogleFont(family: string, weight: number = 400, italic: boolean = false): Promise<void> {
    if (typeof document === 'undefined' || !family) return Promise.resolve()

    const key = `${family}|${weight}|${italic}`
    if (loadedFonts.has(key)) return Promise.resolve()
    const pending = pendingLoads.get(key)
    if (pending) return pending

    const promise = loadFontLink(family, weight, italic)
        .then(() => true, async () => {
            // Unavailable weight/style → fall back to regular 400 so the browser can synthesize.
            if (weight === 400 && !italic) return false
            await loadGoogleFont(family, 400, false)
            return loadedFonts.has(`${family}|400|false`)
        })
        .then((arrived) => {
            if (arrived) loadedFonts.add(key)
            pendingLoads.delete(key)
        })
    pendingLoads.set(key, promise)
    return promise
}

function loadFontLink(family: string, weight: number, italic: boolean): Promise<void> {
    const href = googleFontCss2Url(family, weight, italic)

    let added: HTMLLinkElement | null = null
    // The stylesheet is fine but none of its faces holds a space (an emoji or icon font), which is
    // what `fonts.load` looks for: the browser still fetches the right one when a glyph needs it
    let withoutSpace = false

    const linkLoaded = new Promise<void>((resolve, reject) => {
        const failed = () => reject(new Error(`Failed to load font stylesheet: ${family}`))
        const existing = document.querySelector<HTMLLinkElement>(`link[rel~="stylesheet"][href="${href}"]`)
        // Already on the page (another copy of the library, or the host's own tag). Without a sheet
        // it is still on its way, and asking for the face now would find none.
        if (existing?.sheet) {
            resolve()
            return
        }
        const link = existing ?? document.createElement('link')
        link.addEventListener('load', () => resolve(), {once: true})
        link.addEventListener('error', failed, {once: true})
        if (existing) return
        link.rel = 'stylesheet'
        link.href = href
        added = link
        document.head.appendChild(link)
    })

    return linkLoaded.then(async () => {
        if (document.fonts?.load) {
            const spec = `${italic ? 'italic ' : ''}${weight} 12px "${family}"`
            try {
                const faces = await document.fonts.load(spec)
                if (!faces.length) throw new Error(`No font faces loaded for ${spec}`)
            } catch (e) {
                // fonts.load can throw on odd specs; retry the bare form before giving up
                const faces = await document.fonts.load(`12px "${family}"`)
                withoutSpace = !faces.length
                if (withoutSpace) throw e
            }
            // Brief settle so the glyph data is actually usable for canvas raster (Ascii pattern)
            await new Promise(resolve => setTimeout(resolve, 300))
        } else {
            await new Promise(resolve => setTimeout(resolve, 1000))
        }
    }).catch((error: unknown) => {
        // Off the page again, so that another try fetches it afresh: a face that failed to download
        // stays failed for as long as its stylesheet is there
        if (!withoutSpace) added?.remove()
        throw error
    })
}

/** Whether the browser already has this font available (cheap, for cache keying). */
export function isFontAvailable(family: string, weight: number = 400, italic: boolean = false): boolean {
    if (typeof document === 'undefined' || !document.fonts?.check) return false
    try {
        return document.fonts.check(`${italic ? 'italic ' : ''}${weight} 12px "${family}"`)
    } catch {
        return false
    }
}
