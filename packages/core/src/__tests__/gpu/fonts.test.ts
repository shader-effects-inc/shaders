import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest'

/**
 * The Google Fonts loader behind Text, Ascii and the overlay labels. What it must never do is call a
 * font loaded before its face is here: the caller draws once more when the load resolves and never
 * again, so an early answer leaves the fallback font up for good.
 */
class FakeLink {
    rel = ''
    href = ''
    sheet: object | null = null
    onload?: () => void
    onerror?: () => void
    private listeners: Record<string, (() => void)[]> = {}
    addEventListener(type: string, listener: () => void) { (this.listeners[type] ??= []).push(listener) }
    remove() { links = links.filter((link) => link !== this) }
    arrive() { this.sheet = {}; this.onload?.(); this.listeners.load?.forEach((listener) => listener()) }
    fail() { this.onerror?.(); this.listeners.error?.forEach((listener) => listener()) }
}
let links: FakeLink[] = []
let requested = 0
/** What `document.fonts.load` finds once a stylesheet is in. */
let face: 'ready' | 'download fails' | 'no space' = 'ready'

const settled = async (promise: Promise<void>): Promise<boolean> => {
    let done = false
    void promise.then(() => { done = true })
    await vi.advanceTimersByTimeAsync(0)
    return done
}
let loadGoogleFont: typeof import('@coreroot/utilities/fonts').loadGoogleFont

beforeEach(async () => {
    vi.useFakeTimers()
    links = []
    requested = 0
    face = 'ready'
    vi.stubGlobal('document', {
        createElement: () => new FakeLink(),
        head: {appendChild: (link: FakeLink) => { links.push(link); requested++ }},
        querySelector: (selector: string) => links.find((link) => selector.includes(`"${link.href}"`)) ?? null,
        fonts: {
            load: async () => {
                if (!links.some((link) => link.sheet) || face === 'no space') return []
                if (face === 'download fails') throw new Error('A network error occurred')
                return [{}]
            },
        },
    })
    vi.resetModules();
    ({loadGoogleFont} = await import('@coreroot/utilities/fonts'))
})
afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
})

describe('loadGoogleFont', () => {
    it('waits for a slow stylesheet, however long it takes', async () => {
        const load = loadGoogleFont('Share Tech Mono')
        await vi.advanceTimersByTimeAsync(20_000)
        expect(await settled(load)).toBe(false)
        links[0].arrive()
        await vi.advanceTimersByTimeAsync(300)
        expect(await settled(load)).toBe(true)
    })

    it('waits for a stylesheet something else put on the page, without adding another', async () => {
        const theirs = new FakeLink()
        theirs.href = 'https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400&display=swap'
        links.push(theirs)
        const load = loadGoogleFont('Space Mono')
        await vi.advanceTimersByTimeAsync(5000)
        expect(await settled(load)).toBe(false)
        theirs.arrive()
        await vi.advanceTimersByTimeAsync(300)
        expect(await settled(load)).toBe(true)
        expect(requested).toBe(0)
    })

    it('loads a font once', async () => {
        const both = Promise.all([loadGoogleFont('VT323'), loadGoogleFont('VT323')])
        links[0].arrive()
        await vi.advanceTimersByTimeAsync(300)
        await both
        await loadGoogleFont('VT323')
        expect(requested).toBe(1)
    })

    it('resolves when the stylesheet fails, and tries again on the next call', async () => {
        const first = loadGoogleFont('Fira Code')
        links[0].fail()
        expect(await settled(first)).toBe(true)
        expect(links).toHaveLength(0)

        const second = loadGoogleFont('Fira Code')
        expect(requested).toBe(2)
        expect(await settled(second)).toBe(false)
        links[0].arrive()
        await vi.advanceTimersByTimeAsync(300)
        expect(await settled(second)).toBe(true)
    })

    it('tries again with a fresh stylesheet when the face itself failed to download', async () => {
        face = 'download fails'
        const first = loadGoogleFont('Nova Mono')
        links[0].arrive()
        expect(await settled(first)).toBe(true)
        expect(links).toHaveLength(0)
        void loadGoogleFont('Nova Mono')
        expect(requested).toBe(2)
    })

    it('keeps the stylesheet of a font without a space glyph: its faces load when drawn', async () => {
        face = 'no space'
        const load = loadGoogleFont('Noto Emoji')
        links[0].arrive()
        expect(await settled(load)).toBe(true)
        expect(links).toHaveLength(1)
    })

    it('falls back to regular 400 when a weight is not published', async () => {
        const load = loadGoogleFont('Silkscreen', 900)
        links[0].fail()
        await vi.advanceTimersByTimeAsync(0)
        expect(links[0].href).toContain('wght@0,400')
        links[0].arrive()
        await vi.advanceTimersByTimeAsync(300)
        expect(await settled(load)).toBe(true)
        await loadGoogleFont('Silkscreen', 900)
        expect(requested).toBe(2)
    })
})
