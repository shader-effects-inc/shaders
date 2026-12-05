// Media a shader uses (images, videos, SVGs, 3D models the user uploaded) is
// stored on shaders.com. Installed code shouldn't load it from there: every
// visitor to the user's site would fetch it from our storage. `install` and
// `update` download each file into the project's public folder and point the
// code at the local copy instead.
//
//   <publicDir>/shaders/<name>-<url hash>.<ext>   served at   /shaders/<name>-<url hash>.<ext>
//
// Planning (where each file goes, and the code pointing there) is separate from downloading, so the
// installer can finish every local-edit check before anything lands in the public folder.
import { createHash } from 'node:crypto'
import { mkdir, open, rename, rm, stat } from 'node:fs/promises'
import path from 'node:path'
import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import type { ReadableStream as WebReadableStream } from 'node:stream/web'
import { consola } from 'consola'
import { stagingPath } from './atomicFile'
import type { ProjectContext } from './project'

/** Public files on shaders.com storage (both hosts it has been served from). */
const HOSTED_MEDIA_RE = /https:\/\/(?:data\.shaders\.com|rgqpsgmnzmniyzelfbfx\.supabase\.co)\/storage\/v1\/object\/public\/[^\s"'`\\)<>]+/g

/** Above this, say so: a file this big ends up in the project's repository. */
const LARGE_FILE_BYTES = 25 * 1024 * 1024

/** Folder inside the public folder that installed media goes in. */
const MEDIA_SUBDIR = 'shaders'

export interface MediaFile {
  file: string
  status: 'installed'
  kind: 'media'
}

/**
 * The folder a framework serves as-is from the site root, relative to the
 * project root. SvelteKit and Gatsby call it `static/`; Next.js, Nuxt, Vite,
 * Astro, Remix / React Router, SolidStart and TanStack Start use `public/`.
 */
export function defaultPublicDir(framework: string | null): string {
  if (framework === 'SvelteKit' || framework === 'Gatsby') return 'static'
  return 'public'
}

/**
 * The file name a URL is stored under: its last path segment, made safe, with a short hash of the
 * whole URL before the extension. The hash ties the file to its URL, so a file already on disk is
 * only reused when it is this URL's own download, never an unrelated file that shares the name.
 */
function fileNameFor(url: string): string {
  const last = new URL(url).pathname.split('/').pop() ?? ''
  let name = last
  try {
    name = decodeURIComponent(last)
  } catch {
    // keep it encoded
  }
  name = name.replace(/[^\w.-]/g, '_').replace(/^\.+/, '') || 'media'
  const ext = path.posix.extname(name)
  const id = createHash('sha256').update(url).digest('hex').slice(0, 8)
  return `${name.slice(0, name.length - ext.length)}-${id}${ext}`
}

async function exists(file: string): Promise<boolean> {
  try {
    await stat(file)
    return true
  } catch {
    return false
  }
}

async function download(url: string, absFile: string): Promise<number> {
  const response = await fetch(url)
  if (!response.ok || !response.body) throw new Error(`HTTP ${response.status}`)
  await mkdir(path.dirname(absFile), { recursive: true })
  // A fresh name created exclusively ('wx' refuses an existing path, symlinks included), so the
  // bytes can only land in a file this call owns; rename then replaces the destination itself.
  const partial = stagingPath(absFile, 'download')
  const handle = await open(partial, 'wx')
  try {
    await pipeline(Readable.fromWeb(response.body as WebReadableStream), handle.createWriteStream())
    await rename(partial, absFile)
  } catch (error) {
    await rm(partial, { force: true })
    throw error
  }
  return (await stat(absFile)).size
}

/** One shaders.com file the code references, and where its local copy goes. */
export interface PlannedMedia {
  url: string
  /** Project-relative path of the local copy */
  relFile: string
  absFile: string
  /** The path the code loads it from once it is local */
  servedAt: string
}

/**
 * Plan localizing every shaders.com media file `code` references: where each local copy goes.
 * Reads and writes nothing; `downloadMedia` fetches the files, `pointAtLocalMedia` rewrites the code.
 */
export function planMedia(ctx: ProjectContext, code: string, resolveFile: (relFile: string) => string): PlannedMedia[] {
  const urls = [...new Set(code.match(HOSTED_MEDIA_RE) ?? [])]
  return urls.map((url) => {
    const name = fileNameFor(url)
    const relFile = path.posix.join(ctx.publicDir.split(path.sep).join('/'), MEDIA_SUBDIR, name)
    return { url, relFile, absFile: resolveFile(relFile), servedAt: `/${MEDIA_SUBDIR}/${name}` }
  })
}

/**
 * `code` with every URL in `local` pointing at its local copy. Whole URLs are matched in one pass,
 * so a URL that is a prefix of another (`clip.png`, `clip.png.webp`) never rewrites the longer one.
 */
export function pointAtLocalMedia(code: string, planned: PlannedMedia[], local: ReadonlySet<string>): string {
  const servedAt = new Map(planned.filter(file => local.has(file.url)).map(file => [file.url, file.servedAt]))
  if (!servedAt.size) return code
  return code.replace(HOSTED_MEDIA_RE, url => servedAt.get(url) ?? url)
}

/**
 * Download the planned files that aren't on disk yet. Stored files never change (each upload gets a
 * new name) and the local name is tied to the URL, so one already on disk is reused. Returns the
 * URLs that now have a local copy and the files written; a file that can't be downloaded is left
 * out (its code keeps the shaders.com URL), with a warning.
 */
export async function downloadMedia(planned: PlannedMedia[]): Promise<{ local: Set<string>, media: MediaFile[] }> {
  const local = new Set<string>()
  const media: MediaFile[] = []
  for (const { url, relFile, absFile } of planned) {
    if (!(await exists(absFile))) {
      try {
        const size = await download(url, absFile)
        media.push({ file: relFile, status: 'installed', kind: 'media' })
        if (size > LARGE_FILE_BYTES) {
          consola.warn(`${relFile} is ${Math.round(size / 1024 / 1024)}MB. It will be committed with your project; consider compressing it.`)
        }
      } catch (error) {
        consola.warn(`Couldn't download ${url} (${error instanceof Error ? error.message : 'unknown error'}). The shader still loads it from shaders.com; run the command again to retry.`)
        continue
      }
    }
    local.add(url)
  }
  return { local, media }
}
