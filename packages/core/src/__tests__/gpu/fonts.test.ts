import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest'

/**
 * The Google Fonts loader behind Text, Ascii and the overlay labels. What it must never do is call a
 * font loaded before its face is here: the caller draws once more when the load resolves and never
 * again, so an early answer leaves the fallback font up for good.
 */
/** What a stylesheet's font does once it is asked for; a slow one waits for `finish`. */
let face: 'ready' | 'slow' | 'download fails' | 'no space' = 'ready'
/** As a browser's: `loaded` stays pending until the download ends, and rejects when it fails. */
class FakeFace {
    status: 'unloaded' | 'loading' | 'loaded' | 'error' = 'unloaded'
    readonly space = face !== 'no space'
    readonly loaded: Promise<FakeFace>
    private end!: {resolve: (face: FakeFace) => void; reject: (error: Error) => void}
    constructor(readonly family: string) {
        this.loaded = new Promise((resolve, reject) => { this.end = {resolve, reject} })
        this.loaded.catch(() => {})
    }
    load() {
        if (this.status !== 'unloaded') return
        this.status = 'loading'
        if (face !== 'slow') this.finish(face === 'ready')
    }
    finish(ok: boolean) {
        this.status = ok ? 'loaded' : 'error'
        if (ok) this.end.resolve(this)
        else this.end.reject(new Error('A network error occurred'))
    }
}
/** As Chrome has it: a stylesheet that failed has a sheet too, only without any faces in it. */
class FakeLink {
    rel = ''
    href = ''
    sheet: object | null = null
    faces: FakeFace[] = []
    private listeners: Record<string, (() => void)[]> = {}
    addEventListener(type: string, listener: () => void) { (this.listeners[type] ??= []).push(listener) }
    remove() { links = links.filter((link) => link !== this) }
    arrive() {
        this.sheet = {}
        const family = decodeURIComponent(/family=([^:]+)/.exec(this.href)![1]!).replace(/\+/g, ' ')
        this.faces = [new FakeFace(`"${family}"`)]
        this.listeners.load?.forEach((listener) => listener())
    }
    fail() { this.sheet = {}; this.listeners.error?.forEach((listener) => listener()) }
}
let links: FakeLink[] = []
let requested = 0
const faces = () => links.flatMap((link) => link.faces)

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
            forEach: (visit: (f: FakeFace) => void) => faces().forEach(visit),
            load: async (spec: string) => {
                const wanted = faces().filter((f) => f.space && spec.includes(f.family))
                for (const f of wanted) f.load()
                // One that failed rejects the lot at once, whatever the others are still doing
                return Promise.all(wanted.map((f) => f.loaded))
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

    describe('with a stylesheet something else put on the page', () => {
        const theirs = (): FakeLink => {
            const link = new FakeLink()
            link.href = 'https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400&display=swap'
            links.push(link)
            return link
        }

        it('uses it once it has loaded, without adding another', async () => {
            theirs().arrive()
            const load = loadGoogleFont('Space Mono')
            await vi.advanceTimersByTimeAsync(300)
            expect(await settled(load)).toBe(true)
            expect(requested).toBe(0)
        })

        it('brings its own when theirs is still loading or switched off, and never waits on it', async () => {
            const link = theirs()
            const load = loadGoogleFont('Space Mono')
            expect(requested).toBe(1)
            links[1].arrive()
            await vi.advanceTimersByTimeAsync(300)
            expect(await settled(load)).toBe(true)
            expect(link.sheet).toBeNull()
        })

        it('brings its own when theirs failed, and again after that failed too', async () => {
            const link = theirs()
            link.fail()
            const first = loadGoogleFont('Space Mono')
            await vi.advanceTimersByTimeAsync(0)
            expect(requested).toBe(1)
            links[1].fail()
            expect(await settled(first)).toBe(true)
            expect(links).toEqual([link])

            const second = loadGoogleFont('Space Mono')
            await vi.advanceTimersByTimeAsync(0)
            expect(requested).toBe(2)
            links[1].arrive()
            await vi.advanceTimersByTimeAsync(300)
            expect(await settled(second)).toBe(true)
            await loadGoogleFont('Space Mono')
            expect(requested).toBe(2)
        })

        it('brings its own when the font behind theirs failed to download, and leaves theirs alone', async () => {
            const link = theirs()
            link.arrive()
            face = 'download fails'
            const load = loadGoogleFont('Space Mono')
            await vi.advanceTimersByTimeAsync(0)
            expect(requested).toBe(1)
            face = 'ready'
            links[1].arrive()
            await vi.advanceTimersByTimeAsync(300)
            expect(await settled(load)).toBe(true)
            await loadGoogleFont('Space Mono')
            expect(requested).toBe(1)
            expect(links[0]).toBe(link)
        })

        it.each([true, false])('waits for its own copy while theirs has failed, also when that takes long (arrives: %s)', async (arrives) => {
            theirs().arrive()
            face = 'download fails'
            const load = loadGoogleFont('Space Mono')
            await vi.advanceTimersByTimeAsync(0)
            face = 'slow'
            const own = links[1]
            own.arrive()
            await vi.advanceTimersByTimeAsync(5000)
            expect(own.faces[0].status).toBe('loading')
            expect(await settled(load)).toBe(false)

            own.faces[0].finish(arrives)
            await vi.advanceTimersByTimeAsync(300)
            expect(await settled(load)).toBe(true)
            expect(links.includes(own)).toBe(arrives)

            // One that arrived is remembered; after one that failed, the next call fetches it afresh
            face = 'ready'
            const again = loadGoogleFont('Space Mono')
            await vi.advanceTimersByTimeAsync(0)
            expect(requested).toBe(arrives ? 1 : 2)
            if (!arrives) links[1].arrive()
            await vi.advanceTimersByTimeAsync(300)
            expect(await settled(again)).toBe(true)
            await loadGoogleFont('Space Mono')
            expect(requested).toBe(arrives ? 1 : 2)
        })

        it('adds nothing for a font without a space glyph', async () => {
            face = 'no space'
            theirs().arrive()
            expect(await settled(loadGoogleFont('Space Mono'))).toBe(true)
            expect(requested).toBe(0)
        })
    })

    it('resolves for a name that breaks the lookup, every time', async () => {
        vi.spyOn(document, 'querySelector').mockImplementation(() => { throw new SyntaxError('not a valid selector') })
        expect(await settled(loadGoogleFont('Bad"Name'))).toBe(true)
        expect(await settled(loadGoogleFont('Bad"Name', 700))).toBe(true)
    })

    it('waits for a slow font file, not only for its stylesheet', async () => {
        face = 'slow'
        const load = loadGoogleFont('Syne Mono')
        links[0].arrive()
        await vi.advanceTimersByTimeAsync(5000)
        expect(await settled(load)).toBe(false)
        links[0].faces[0].finish(true)
        await vi.advanceTimersByTimeAsync(300)
        expect(await settled(load)).toBe(true)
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
        expect(await settled(loadGoogleFont('Noto Emoji'))).toBe(true)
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
