// Media a shader uses (images, videos, SVGs, 3D models the user uploaded) is
// stored on shaders.com. Installed code shouldn't load it from there: every
// visitor to the user's site would fetch it from our storage. `install` and
// `update` download each file into the project's public folder and point the
// code at the local copy instead.
//
//   <publicDir>/shaders/<file>   served at   /shaders/<file>
import { randomBytes } from 'node:crypto'
import { mkdir, open, rename, rm, stat } from 'node:fs/promises'
import path from 'node:path'
import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import type { ReadableStream as WebReadableStream } from 'node:stream/web'
import { consola } from 'consola'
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

/** The file name a URL is stored under: its last path segment, made safe. */
function fileNameFor(url: string): string {
  const last = new URL(url).pathname.split('/').pop() ?? ''
  let name = last
  try {
    name = decodeURIComponent(last)
  } catch {
    // keep it encoded
  }
  name = name.replace(/[^\w.-]/g, '_').replace(/^\.+/, '')
  return name || 'media'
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
  const partial = `${absFile}.${randomBytes(6).toString('hex')}.download`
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

/**
 * Download every shaders.com media file `code` references into the public
 * folder and return the code pointing at the local copies. Stored files never
 * change (each upload gets a new name), so one already on disk is reused. A
 * file that can't be downloaded keeps its shaders.com URL, with a warning.
 */
export async function localizeMedia(
  ctx: ProjectContext,
  code: string,
  resolveFile: (relFile: string) => string
): Promise<{ code: string, media: MediaFile[] }> {
  const urls = [...new Set(code.match(HOSTED_MEDIA_RE) ?? [])]
  if (!urls.length) return { code, media: [] }

  const media: MediaFile[] = []
  let rewritten = code
  for (const url of urls) {
    const name = fileNameFor(url)
    const relFile = path.posix.join(ctx.publicDir.split(path.sep).join('/'), MEDIA_SUBDIR, name)
    const absFile = resolveFile(relFile)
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
    rewritten = rewritten.split(url).join(`/${MEDIA_SUBDIR}/${name}`)
  }
  return { code: rewritten, media }
}
