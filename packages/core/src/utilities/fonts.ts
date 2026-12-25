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
        // A family no selector or URL can hold (a quote in its name) is one that can't be loaded
        .catch(() => false)
        .then(async (arrived) => {
            // Unavailable weight/style → fall back to regular 400 so the browser can synthesize.
            if (arrived || (weight === 400 && !italic)) return arrived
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

/** The page's own record of a family's faces, whichever stylesheet they came from. */
function facesOf(family: string): FontFace[] {
    const faces: FontFace[] = []
    document.fonts.forEach((face) => {
        if (face.family.replace(/^["']|["']$/g, '') === family) faces.push(face)
    })
    return faces
}

/**
 * Asks the browser for a font and says how that went: its face is here, its download failed, or
 * there is no face to load. `fonts.load` looks for a space, so a family that has none (emoji,
 * icons) is `'none'` too, though its faces load when a glyph needs them.
 */
async function askForFace(family: string, weight: number, italic: boolean): Promise<'ready' | 'failed' | 'none'> {
    let found: 'failed' | 'none' = 'none'
    // `load` can throw on odd specs, so the bare form is tried before giving up
    for (const spec of [`${italic ? 'italic ' : ''}${weight} 12px "${family}"`, `12px "${family}"`]) {
        try {
            if ((await document.fonts.load(spec)).length) return 'ready'
        } catch {
            // One copy of a face that failed rejects the lot, though another may be fine
            const others = facesOf(family).filter((face) => face.status === 'loading' || face.status === 'loaded')
            if (await Promise.any(others.map((face) => face.loaded)).then(() => true, () => false)) return 'ready'
            found = 'failed'
        }
    }
    return found
}

/** Brief settle so the glyph data is actually usable for canvas raster (Ascii pattern) */
const settle = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms))

/** Whether the font arrived. */
async function loadFontLink(family: string, weight: number, italic: boolean): Promise<boolean> {
    const href = googleFontCss2Url(family, weight, italic)
    const canAsk = !!document.fonts?.load

    // Already on the page (the host's own tag, or another copy of the library): used when it has the
    // font. Its sheet alone says little, as a stylesheet that failed has an empty one, and it is
    // never waited on, as one that failed or is switched off would never answer.
    const theirs = document.querySelector<HTMLLinkElement>(`link[rel~="stylesheet"][href="${href}"]`)
    if (theirs?.sheet && canAsk) {
        const found = await askForFace(family, weight, italic)
        if (found === 'ready') {
            await settle(300)
            return true
        }
        if (found === 'none' && facesOf(family).length) return false
    }

    const link = document.createElement('link')
    const loaded = new Promise<boolean>((resolve) => {
        link.addEventListener('load', () => resolve(true), {once: true})
        link.addEventListener('error', () => resolve(false), {once: true})
    })
    link.rel = 'stylesheet'
    link.href = href
    document.head.appendChild(link)

    if (await loaded) {
        if (!canAsk) {
            await settle(1000)
            return true
        }
        const found = await askForFace(family, weight, italic)
        if (found === 'ready') {
            await settle(300)
            return true
        }
        // The stylesheet is fine and its faces load when drawn
        if (found === 'none' && facesOf(family).length) return false
    }
    // Off the page again, so that another try fetches it afresh: a face that failed to download
    // stays failed for as long as its stylesheet is there
    link.remove()
    return false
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
