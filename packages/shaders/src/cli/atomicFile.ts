// Replacing a file the CLI owns (a shader, its companions, shaders.lock.json) without ever leaving
// it truncated: the new bytes are staged in a sibling file and renamed over the destination only
// once they are fully written.
import { randomBytes } from 'node:crypto'
import { mkdir, open, rename, rm, stat } from 'node:fs/promises'
import path from 'node:path'

/**
 * A fresh sibling of `absFile` to stage bytes in: the same folder, so the final rename stays on one
 * filesystem and is atomic, and a random suffix, so it never collides with a real file.
 */
export function stagingPath(absFile: string, suffix: string): string {
  return `${absFile}.${randomBytes(6).toString('hex')}.${suffix}`
}

/**
 * Write `contents` to `absFile` atomically. The staging file is created exclusively ('wx' refuses an
 * existing path, symlinks included), so the bytes only land in a file this call owns. A failed write
 * leaves the destination exactly as it was. An existing file keeps its permissions.
 */
export async function writeFileAtomic(absFile: string, contents: string): Promise<void> {
  await mkdir(path.dirname(absFile), { recursive: true })
  const mode = await stat(absFile).then(s => s.mode & 0o777, () => null)
  const staged = stagingPath(absFile, 'tmp')
  const handle = await open(staged, 'wx')
  try {
    try {
      await handle.writeFile(contents)
      if (mode !== null) await handle.chmod(mode)
    } finally {
      await handle.close()
    }
    await rename(staged, absFile)
  } catch (error) {
    await rm(staged, { force: true })
    throw error
  }
}
