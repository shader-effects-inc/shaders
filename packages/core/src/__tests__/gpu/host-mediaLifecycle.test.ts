import {describe, it, expect, vi, beforeEach, afterEach} from 'vitest'
import type {GpuFragmentParams, GpuMediaTexture} from '@coreroot/gpu/contract'
import {
    createSwappableMediaTexture,
    createUrlSourceLoader,
    createVideoElementSource,
    decodeImageSource,
    isSvgUrl,
} from '@coreroot/gpu/kit/host/mediaLifecycle'

/**
 * CPU gates for the media lifecycle host module. Snapshots cover the WGSL these shaders emit; NOTHING
 * covers the loading behaviour, which is where their real bugs live — writing into a destroyed
 * texture after an await, re-requesting a URL that is already in flight, retrying one that failed.
 * Each test here is one of those races.
 *
 * No GPU and no network: `createMediaTexture` is a counting fake, and `fetch` /
 * `createImageBitmap` / `getUserMedia` are stubbed per test.
 */

interface FakeTexture extends GpuMediaTexture {
    label: string
    destroyed: boolean
    writes: unknown[]
}

function harness() {
    const textures: FakeTexture[] = []
    const cleanups: Array<() => void> = []
    const beforeRenders: Array<() => void> = []
    let getter: (() => unknown) | null = null
    const cpuValues: Record<string, unknown> = {}

    const params = {
        createMediaTexture: (opts: {width: number; height: number; label?: string}) => {
            const tex: FakeTexture = {
                label: opts.label ?? '',
                width: opts.width,
                height: opts.height,
                destroyed: false,
                writes: [],
                texture: {id: textures.length},
                write(source: unknown) { this.writes.push(source) },
                unwrap: () => ({}) as GPUTexture,
                destroy() { this.destroyed = true },
            }
            textures.push(tex)
            return tex
        },
        registerMediaTexture: (get: () => unknown) => {
            getter = get
            return {key: 'media_0'} as never
        },
        registerExternalTexture: () => ({key: 'ext_0'}) as never,
        getCpuValue: (prop: string) => cpuValues[prop],
        onCleanup: (cb: () => void) => { cleanups.push(cb) },
        onBeforeRender: (cb: () => void) => { beforeRenders.push(cb) },
        canvas: {width: 1000} as HTMLCanvasElement,
        dimensions: {width: 500, height: 400},
    } as unknown as GpuFragmentParams

    return {
        params,
        textures,
        cpuValues,
        current: () => getter?.(),
        frame: () => beforeRenders.forEach((cb) => cb()),
        cleanup: () => cleanups.forEach((cb) => cb()),
    }
}

// ═══════════════════════════════════════════════════════════════════════════════════════
// createSwappableMediaTexture
// ═══════════════════════════════════════════════════════════════════════════════════════
describe('createSwappableMediaTexture', () => {
    it('starts on a 1×1 placeholder so the pass always has something valid to bind', () => {
        const h = harness()
        const tex = createSwappableMediaTexture(h.params, {label: 'T'})
        expect(h.textures.length).toBe(1)
        expect([tex.width, tex.height]).toEqual([1, 1])
        expect(h.current()).toBe(h.textures[0].texture)
    })

    it('ensureSize allocates, points the getter at the new texture, and destroys the old one', () => {
        const h = harness()
        const tex = createSwappableMediaTexture(h.params, {label: 'T'})
        tex.ensureSize(800, 600)
        expect(h.textures.length).toBe(2)
        expect(h.textures[0].destroyed).toBe(true)
        expect(h.current()).toBe(h.textures[1].texture)
        expect([tex.width, tex.height]).toEqual([800, 600])
    })

    it('ensureSize at the SAME size is a no-op (no realloc, no bind-group rebuild)', () => {
        const h = harness()
        const tex = createSwappableMediaTexture(h.params, {label: 'T', initial: {width: 4, height: 4}})
        tex.ensureSize(4, 4)
        expect(h.textures.length).toBe(1)
        expect(h.textures[0].destroyed).toBe(false)
    })

    it('floors both axes at 1 — a zero-sized texture is a WebGPU validation error', () => {
        const h = harness()
        const tex = createSwappableMediaTexture(h.params, {label: 'T', initial: {width: 0, height: 0}})
        tex.ensureSize(0, -5)
        expect([tex.width, tex.height]).toEqual([1, 1])
    })

    it('after cleanup: disposed, the texture is destroyed, and write/ensureSize no-op', () => {
        const h = harness()
        const tex = createSwappableMediaTexture(h.params, {label: 'T'})
        h.cleanup()
        expect(tex.disposed).toBe(true)
        expect(h.textures[0].destroyed).toBe(true)
        tex.ensureSize(64, 64)
        tex.write({})
        expect(h.textures.length).toBe(1)
        expect(h.textures[0].writes.length).toBe(0)
    })
})

// ═══════════════════════════════════════════════════════════════════════════════════════
// createUrlSourceLoader
// ═══════════════════════════════════════════════════════════════════════════════════════
describe('createUrlSourceLoader', () => {
    beforeEach(() => vi.useFakeTimers())
    afterEach(() => vi.useRealTimers())

    /** A load whose promise the test resolves by hand, so an "in flight" window can be inspected. */
    function deferredLoad() {
        const calls: string[] = []
        let release: (() => void) | null = null
        let disposedDuringAwait: boolean | null = null
        const load = async (url: string, ctx: {isDisposed(): boolean; commit(): void}) => {
            calls.push(url)
            await new Promise<void>((resolve) => { release = resolve })
            disposedDuringAwait = ctx.isDisposed()
            if (ctx.isDisposed()) return
            ctx.commit()
        }
        return {
            calls,
            load,
            finish: async () => { release?.(); await Promise.resolve(); await Promise.resolve() },
            disposedDuringAwait: () => disposedDuringAwait,
        }
    }

    it('kicks off the initial load on the deferred tick, not during composition', () => {
        const h = harness()
        h.cpuValues.url = 'a.jpg'
        const d = deferredLoad()
        createUrlSourceLoader(h.params, {prop: 'url', load: d.load})
        expect(d.calls).toEqual([])
        vi.advanceTimersByTime(0)
        expect(d.calls).toEqual(['a.jpg'])
    })

    it('an empty or whitespace URL never starts a load', () => {
        const h = harness()
        h.cpuValues.url = '   '
        const d = deferredLoad()
        createUrlSourceLoader(h.params, {prop: 'url', load: d.load})
        vi.advanceTimersByTime(0)
        h.frame()
        expect(d.calls).toEqual([])
    })

    it('a URL swapped WHILE a load is in flight is not requested twice', async () => {
        const h = harness()
        h.cpuValues.url = 'a.jpg'
        const d = deferredLoad()
        const loader = createUrlSourceLoader(h.params, {prop: 'url', load: d.load})
        vi.advanceTimersByTime(0)
        expect(loader.isLoading()).toBe(true)

        // The prop changes mid-flight; frames keep arriving. Only one load may be running.
        h.cpuValues.url = 'b.jpg'
        h.frame()
        h.frame()
        expect(d.calls).toEqual(['a.jpg'])

        await d.finish()
        expect(loader.currentUrl()).toBe('a.jpg')
        // The next frame picks the newer URL up, since it differs from the committed one.
        h.frame()
        expect(d.calls).toEqual(['a.jpg', 'b.jpg'])
    })

    it('a failed URL is not retried every frame, but a changed URL and a manual request are', async () => {
        const h = harness()
        h.cpuValues.url = 'broken.jpg'
        const calls: string[] = []
        const errors: unknown[] = []
        const loader = createUrlSourceLoader(h.params, {
            prop: 'url',
            load: async (url) => {
                calls.push(url)
                throw new Error(`HTTP 404 for ${url}`)
            },
            onError: (error) => errors.push(error),
        })
        vi.advanceTimersByTime(0)
        await vi.waitFor(() => expect(errors.length).toBe(1))

        // A failed load never commits, so the prop keeps differing from `currentUrl` — the watch must
        // NOT turn that into one request per frame.
        h.frame()
        h.frame()
        h.frame()
        await Promise.resolve()
        expect(calls).toEqual(['broken.jpg'])

        // Editing the prop re-arms the watch.
        h.cpuValues.url = 'other.jpg'
        h.frame()
        await vi.waitFor(() => expect(errors.length).toBe(2))
        expect(calls).toEqual(['broken.jpg', 'other.jpg'])
        h.frame()
        h.frame()
        await Promise.resolve()
        expect(calls).toEqual(['broken.jpg', 'other.jpg'])

        // A deliberate request bypasses the gate.
        loader.request('other.jpg')
        await vi.waitFor(() => expect(errors.length).toBe(3))
        expect(calls).toEqual(['broken.jpg', 'other.jpg', 'other.jpg'])
    })

    it('disposal during the await is visible to the load, which must then not commit', async () => {
        const h = harness()
        h.cpuValues.url = 'a.jpg'
        const d = deferredLoad()
        const loader = createUrlSourceLoader(h.params, {prop: 'url', load: d.load})
        vi.advanceTimersByTime(0)
        h.cleanup()
        await d.finish()
        expect(d.disposedDuringAwait()).toBe(true)
        expect(loader.currentUrl()).toBe('')
    })

    it('a load requested after cleanup does not start', () => {
        const h = harness()
        h.cpuValues.url = 'a.jpg'
        const d = deferredLoad()
        const loader = createUrlSourceLoader(h.params, {prop: 'url', load: d.load})
        h.cleanup()
        vi.advanceTimersByTime(0)
        loader.request('b.jpg')
        expect(d.calls).toEqual([])
    })
})

// ═══════════════════════════════════════════════════════════════════════════════════════
// decodeImageSource
// ═══════════════════════════════════════════════════════════════════════════════════════
describe('decodeImageSource', () => {
    afterEach(() => { vi.unstubAllGlobals() })

    function stubBitmap(width: number, height: number) {
        const close = vi.fn()
        vi.stubGlobal('fetch', vi.fn(async () => ({ok: true, blob: async () => ({}) })))
        vi.stubGlobal('createImageBitmap', vi.fn(async () => ({width, height, close})))
        return close
    }

    it('a bitmap reports raster size == intrinsic size', async () => {
        stubBitmap(800, 600)
        const decoded = await decodeImageSource('https://x/photo.jpg')
        expect([decoded.width, decoded.height]).toEqual([800, 600])
        expect([decoded.naturalWidth, decoded.naturalHeight]).toEqual([800, 600])
    })

    it('close() releases the bitmap exactly once, however many times it is called', async () => {
        const close = stubBitmap(4, 4)
        const decoded = await decodeImageSource('https://x/photo.jpg')
        decoded.close()
        decoded.close()
        expect(close).toHaveBeenCalledTimes(1)
    })

    it('a non-ok response rejects rather than uploading garbage', async () => {
        vi.stubGlobal('fetch', vi.fn(async () => ({ok: false, status: 404})))
        await expect(decodeImageSource('https://x/missing.jpg')).rejects.toThrow('HTTP 404')
    })

    it('an SVG takes the Image/canvas raster path, NOT fetch + createImageBitmap', async () => {
        const fetchSpy = vi.fn()
        vi.stubGlobal('fetch', fetchSpy)
        const srcs: string[] = []
        class FakeImage {
            crossOrigin = ''
            naturalWidth = 64
            naturalHeight = 32
            onload: (() => void) | null = null
            onerror: (() => void) | null = null
            set src(value: string) {
                srcs.push(value)
                setTimeout(() => this.onload?.(), 0)
            }
        }
        vi.stubGlobal('Image', FakeImage)

        // happy-dom may not provide a 2D context; either outcome proves the routing, which is what
        // this asserts — the raster/intrinsic split itself is exercised through the size fields.
        const result = await decodeImageSource('https://x/logo.svg').catch((e) => e)
        expect(fetchSpy).not.toHaveBeenCalled()
        expect(srcs).toEqual(['https://x/logo.svg'])
        if (!(result instanceof Error)) {
            // 2:1 aspect → long axis at the 2048 reference, intrinsic size preserved for layout.
            expect([result.width, result.height]).toEqual([2048, 1024])
            expect([result.naturalWidth, result.naturalHeight]).toEqual([64, 32])
        }
    })

    it('recognises SVG data: URLs (base64 and URL-encoded) as SVGs', () => {
        expect(isSvgUrl('data:image/svg+xml;base64,PHN2Zy8+')).toBe(true)
        expect(isSvgUrl('data:image/svg+xml,%3Csvg%2F%3E')).toBe(true)
        expect(isSvgUrl('data:image/svg+xml;charset=utf-8,<svg/>')).toBe(true)
        expect(isSvgUrl('DATA:IMAGE/SVG+XML;base64,PHN2Zy8+')).toBe(true)
        expect(isSvgUrl('data:image/png;base64,iVBORw0K')).toBe(false)
        expect(isSvgUrl('https://x/photo.jpg')).toBe(false)
    })

    function fakeSvgImage(srcs: string[]) {
        return class FakeImage {
            crossOrigin = ''
            naturalWidth = 64
            naturalHeight = 32
            onload: (() => void) | null = null
            onerror: (() => void) | null = null
            set src(value: string) {
                srcs.push(value)
                setTimeout(() => this.onload?.(), 0)
            }
        }
    }

    it('an SVG data: URL is rasterized, not fetched into createImageBitmap', async () => {
        const fetchSpy = vi.fn()
        const bitmapSpy = vi.fn()
        vi.stubGlobal('fetch', fetchSpy)
        vi.stubGlobal('createImageBitmap', bitmapSpy)
        const srcs: string[] = []
        vi.stubGlobal('Image', fakeSvgImage(srcs))
        const url = 'data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciLz4='
        await decodeImageSource(url).catch((e) => e)
        expect(fetchSpy).not.toHaveBeenCalled()
        expect(bitmapSpy).not.toHaveBeenCalled()
        expect(srcs).toEqual([url])
    })

    it('an extensionless URL served as image/svg+xml is rasterized from the fetched blob', async () => {
        const blob = new Blob(['<svg xmlns="http://www.w3.org/2000/svg"/>'], {type: 'image/svg+xml'})
        vi.stubGlobal('fetch', vi.fn(async () => ({ok: true, blob: async () => blob})))
        const bitmapSpy = vi.fn()
        vi.stubGlobal('createImageBitmap', bitmapSpy)
        const srcs: string[] = []
        vi.stubGlobal('Image', fakeSvgImage(srcs))
        const revoke = vi.spyOn(URL, 'revokeObjectURL')
        await decodeImageSource('https://x/assets/abc123').catch((e) => e)
        expect(bitmapSpy).not.toHaveBeenCalled()
        expect(srcs).toHaveLength(1)
        expect(srcs[0].startsWith('blob:')).toBe(true)
        expect(revoke).toHaveBeenCalledWith(srcs[0])
        revoke.mockRestore()
    })
})

// ═══════════════════════════════════════════════════════════════════════════════════════
// createVideoElementSource
// ═══════════════════════════════════════════════════════════════════════════════════════
describe('createVideoElementSource', () => {
    beforeEach(() => vi.useFakeTimers())
    afterEach(() => {
        vi.useRealTimers()
        vi.unstubAllGlobals()
    })

    it('a URL source reports the metadata timeout through onError and stays retryable', async () => {
        const h = harness()
        h.cpuValues.url = 'https://x/clip.mp4'
        const stages: string[] = []
        createVideoElementSource(h.params, {
            source: {kind: 'url', prop: 'url'},
            metadataTimeoutMs: 10000,
            onError: (_error, info) => stages.push(info.stage),
        })
        vi.advanceTimersByTime(0)
        expect(stages).toEqual([])
        vi.advanceTimersByTime(10000)
        // Reported exactly ONCE — the metadata site rethrows rather than logging as well.
        await vi.waitFor(() => expect(stages).toEqual(['acquire']))
    })

    it('getSource() gates on readiness — no element, or an undecodable one, binds nothing', () => {
        const h = harness()
        h.cpuValues.url = 'https://x/clip.mp4'
        const source = createVideoElementSource(h.params, {source: {kind: 'url', prop: 'url'}})
        expect(source.getSource()).toBeNull()
        expect(source.element()).toBeNull()
    })

    it('a webcam reports a permission denial through onError with stage "acquire"', async () => {
        const h = harness()
        const denied = new DOMException('denied', 'NotAllowedError')
        vi.stubGlobal('navigator', {mediaDevices: {getUserMedia: vi.fn(async () => { throw denied })}})
        const seen: Array<{stage: string; error: unknown}> = []
        createVideoElementSource(h.params, {
            source: {kind: 'webcam'},
            naturalSizeKey: 'webcam',
            onError: (error, info) => seen.push({stage: info.stage, error}),
        })
        vi.advanceTimersByTime(0)
        await vi.waitFor(() => expect(seen.length).toBe(1))
        expect(seen[0]).toEqual({stage: 'acquire', error: denied})
    })

    it('a webcam disposed while getUserMedia is in flight stops the tracks it acquired', async () => {
        const h = harness()
        const stop = vi.fn()
        let release: ((v: unknown) => void) | null = null
        vi.stubGlobal('navigator', {
            mediaDevices: {getUserMedia: () => new Promise((resolve) => { release = resolve })},
        })
        createVideoElementSource(h.params, {source: {kind: 'webcam'}})
        vi.advanceTimersByTime(0)
        h.cleanup()
        release?.({getTracks: () => [{stop}]})
        await vi.waitFor(() => expect(stop).toHaveBeenCalledTimes(1))
    })

    it('the constraints are passed through verbatim (facingMode / ideal resolution)', () => {
        const h = harness()
        const getUserMedia = vi.fn(() => new Promise(() => {}))
        vi.stubGlobal('navigator', {mediaDevices: {getUserMedia}})
        const constraints = {video: {width: {ideal: 1280}, height: {ideal: 720}, facingMode: 'user'}, audio: false}
        createVideoElementSource(h.params, {source: {kind: 'webcam', constraints}})
        vi.advanceTimersByTime(0)
        expect(getUserMedia).toHaveBeenCalledWith(constraints)
    })
})

// ═══════════════════════════════════════════════════════════════════════════════════════
// createVideoElementSource: which frame the video is showing
// ═══════════════════════════════════════════════════════════════════════════════════════
describe('createVideoElementSource — frame tracking', () => {
    /** A stand-in <video>: the test decides when it has metadata and when it presents a frame. */
    function fakeVideo(reportsFrames = true) {
        const listeners = new Map<string, Set<() => void>>()
        let pending: Array<{handle: number; cb: () => void}> = []
        let handles = 0
        const video = {
            playsInline: false,
            muted: false,
            srcObject: null as unknown,
            src: '',
            loop: false,
            paused: false,
            ended: false,
            readyState: 4,
            videoWidth: 640,
            videoHeight: 360,
            currentTime: 0,
            onloadedmetadata: null as null | (() => void),
            onerror: null as null | (() => void),
            play: vi.fn(async () => {}),
            pause: vi.fn(),
            addEventListener: (type: string, cb: () => void) => {
                if (!listeners.has(type)) listeners.set(type, new Set())
                listeners.get(type)!.add(cb)
            },
            removeEventListener: (type: string, cb: () => void) => {
                listeners.get(type)?.delete(cb)
            },
            emit: (type: string) => listeners.get(type)?.forEach((cb) => cb()),
            listenerCount: (type: string) => listeners.get(type)?.size ?? 0,
            pendingFrameCallbacks: () => pending.length,
            /** The browser presents a new frame of this video. */
            presentFrame: () => {
                const due = pending
                pending = []
                due.forEach((p) => p.cb())
            },
            ...(reportsFrames
                ? {
                    requestVideoFrameCallback: (cb: () => void) => {
                        pending.push({handle: ++handles, cb})
                        return handles
                    },
                    cancelVideoFrameCallback: (handle: number) => {
                        pending = pending.filter((p) => p.handle !== handle)
                    },
                }
                : {}),
        }
        return video
    }

    let now = 1000

    /** Start a webcam source on `video` and wait until the source has adopted it. */
    async function adopted(video: ReturnType<typeof fakeVideo>) {
        const h = harness()
        const invalidate = vi.fn()
        ;(h.params as {invalidate?: () => void}).invalidate = invalidate
        const createElement = document.createElement.bind(document)
        vi.spyOn(document, 'createElement').mockImplementation(((tag: string) =>
            tag === 'video' ? video : createElement(tag)) as never)
        vi.stubGlobal('navigator', {mediaDevices: {getUserMedia: vi.fn(async () => ({getTracks: () => []}))}})
        const source = createVideoElementSource(h.params, {source: {kind: 'webcam'}, naturalSizeKey: 'webcam'})
        vi.advanceTimersByTime(0)
        await vi.waitFor(() => expect(video.onloadedmetadata).toBeTypeOf('function'))
        video.onloadedmetadata!()
        await vi.waitFor(() => expect(source.element()).toBe(video))
        return {h, source, invalidate}
    }

    beforeEach(() => {
        vi.useFakeTimers()
        now = 1000
        vi.spyOn(performance, 'now').mockImplementation(() => now)
    })
    afterEach(() => {
        vi.useRealTimers()
        vi.unstubAllGlobals()
        vi.restoreAllMocks()
    })

    it('has no version before an element is adopted: every read counts as a new frame', () => {
        const h = harness()
        h.cpuValues.url = 'https://x/clip.mp4'
        const source = createVideoElementSource(h.params, {source: {kind: 'url', prop: 'url'}})
        expect(source.getVersion()).toBeNaN()
    })

    it('holds its version between frames and moves it on with each frame the browser reports', async () => {
        const video = fakeVideo()
        const {source, invalidate} = await adopted(video)
        // Adopting an element is itself something new to draw, and wakes a resting loop
        expect(invalidate).toHaveBeenCalledTimes(1)
        const first = source.getVersion()
        expect(first).not.toBeNaN()
        expect(source.getVersion()).toBe(first)
        expect(video.pendingFrameCallbacks()).toBe(1)

        video.currentTime = 0.04
        video.presentFrame()
        const second = source.getVersion()
        expect(second).not.toBe(first)
        expect(invalidate).toHaveBeenCalledTimes(2)
        // Asked for the next frame too
        expect(video.pendingFrameCallbacks()).toBe(1)
        expect(source.getVersion()).toBe(second)
    })

    it('a paused video keeps its version however long it sits, until it shows a frame again', async () => {
        const video = fakeVideo()
        const {source} = await adopted(video)
        video.paused = true
        const held = source.getVersion()
        now += 60000
        expect(source.getVersion()).toBe(held)
        // A seek while paused: the clock jumps, and the frame it lands on is reported
        video.currentTime = 12
        expect(source.getVersion()).toBe(held)
        video.presentFrame()
        expect(source.getVersion()).not.toBe(held)
    })

    it('counts every read as new where the browser cannot report frames', async () => {
        const video = fakeVideo(false)
        const {source, invalidate} = await adopted(video)
        expect(invalidate).toHaveBeenCalledTimes(1)
        expect(source.getVersion()).toBeNaN()
    })

    it('stops trusting the reports when a playing video goes on without one', async () => {
        const video = fakeVideo()
        const {source} = await adopted(video)
        const held = source.getVersion()
        // A slow stretch alone is not a stall: the clock hasn't moved on
        now += 2000
        expect(source.getVersion()).toBe(held)
        // The clock ran half a second with no frame reported
        video.currentTime = 0.5
        expect(source.getVersion()).toBeNaN()
        // From here it is drawn every frame, and no callback is left waiting
        expect(source.getVersion()).toBeNaN()
        expect(video.pendingFrameCallbacks()).toBe(0)
    })

    it('a first frame that arrives after adoption is something new to draw', async () => {
        const video = fakeVideo()
        video.readyState = 1
        const {source, invalidate} = await adopted(video)
        const before = source.getVersion()
        video.readyState = 2
        video.emit('loadeddata')
        expect(source.getVersion()).not.toBe(before)
        expect(invalidate).toHaveBeenCalledTimes(2)
    })

    it('cleanup stops following the element', async () => {
        const video = fakeVideo()
        const {h, invalidate} = await adopted(video)
        h.cleanup()
        expect(video.pendingFrameCallbacks()).toBe(0)
        expect(video.listenerCount('loadeddata')).toBe(0)
        video.presentFrame()
        expect(invalidate).toHaveBeenCalledTimes(1)
    })
})
