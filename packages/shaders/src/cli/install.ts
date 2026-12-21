// `npx shaders install [<ref>...]` — fetch shader component source from
// shaders.com and write it into the project's outDir.
//
//   <numeric id>   one of your own saved shaders
//   <slug> / uuid  a Pro Library shader (cloned into your project first, or the
//                  watermarked preview when you don't have Pro — see presets.ts)
//   (nothing)      pick from the shaders in the connected project
import { lstatSync, realpathSync } from 'node:fs'
import { readFile, rm } from 'node:fs/promises'
import path from 'node:path'
import { consola } from 'consola'
import { api, ApiError, GoneError, projectGone } from './api'
import { ensureSignedIn, getSignedInState, type Credentials } from './auth'
import { readConfig, setConfigField } from './configFile'
import { cancelled, chooseProject, init, isInteractive, type InitFlags } from './init'
import { writeFileAtomic } from './atomicFile'
import { downloadMedia, planMedia, pointAtLocalMedia } from './media'
import { hashContent, lockFilePath, readLockFile, serializeLockFile, writeLockFile, type ComponentLockEntry, type LockEntry, type LockFile, type LockSource } from './lockFile'
import { clonePreset, ensureProject, isPresetRef, offerPro, presetSource, renderPreviewFile, resolvePreset, type PresetSummary } from './presets'
import { hasProjectConfig, resolveProjectContext, type ProjectContext } from './project'
import type { ShadersFramework } from '../config'

export interface InstallFlags extends InitFlags {
  force: boolean
  /** Install every shader in the project without prompting */
  all: boolean
}

interface ProjectShader {
  id: string
  title: string
  updated_at: string
}

interface ProjectShadersPage {
  project: { id: string, title: string }
  shaders: ProjectShader[]
  has_more: boolean
  next_offset: number | null
}

const ALL = '__all__'
const CANCEL = Symbol.for('cancel')
const PAGE_SIZE = 100
const MAX_SHADERS = 1000

/** A file the shader component imports: a custom component's defineShader definition. */
export interface ExportFile {
  /** Relative to the shader component's folder, e.g. `custom/Halo.ts` */
  path: string
  /** The custom component's layer type, also on the file's `// shaders:type` line */
  type: string
  contents: string
}

export interface CodeResponse {
  id: string
  title: string
  format: ShadersFramework
  code: string
  /** Custom component files the code imports (absent from older servers) */
  files?: ExportFile[]
  import: string
  /** The shader's keyframe animations, shaped for code (absent when it has none, and from older servers) */
  animations?: unknown[]
  kind: 'shader' | 'preset'
  project_id?: string | null
  collection?: string | null
  updated_at?: string | null
}

const EXTENSIONS: Record<ShadersFramework, string> = {
  react: '.tsx',
  solid: '.tsx',
  vue: '.vue',
  svelte: '.svelte'
}

/** "Aurora Hero (v2)" → "AuroraHeroV2"; guaranteed to be a valid identifier. */
export function componentNameFromTitle(title: string, id: string): string {
  const words = title.normalize('NFKD').replace(/[^\w\s-]/g, ' ').split(/[\s_-]+/).filter(Boolean)
  let name = words.map(w => w[0].toUpperCase() + w.slice(1)).join('')
  if (!name) name = `Shader${id.replace(/[^a-zA-Z0-9]/g, '').slice(0, 8)}`
  if (/^\d/.test(name)) name = `Shader${name}`
  return name
}

/** The generators hard-code `ShaderEffect` for React/Solid; SFCs are named by file. */
function applyComponentName(code: string, name: string): string {
  return code.replace(/\bShaderEffect\b/g, name)
}

export function usageHint(ctx: ProjectContext, entry: LockEntry): string {
  const withoutExt = entry.file.replace(/\.[^.]+$/, '')
  if (ctx.detected.framework === 'Nuxt') {
    // Nuxt auto-imports with the directory path as a prefix
    const rel = path.posix.relative('components', path.posix.dirname(entry.file))
    const prefix = rel && !rel.startsWith('..')
      ? rel.split('/').map(s => s ? s[0].toUpperCase() + s.slice(1) : '').join('')
      : ''
    return `<${prefix}${entry.component} />  (auto-imported)`
  }
  if (ctx.detected.framework === 'SvelteKit' && entry.file.startsWith('src/lib/')) {
    return `import ${entry.component} from '$lib/${entry.file.slice('src/lib/'.length)}'`
  }
  const spec = ctx.framework === 'vue' || ctx.framework === 'svelte' ? entry.file : withoutExt
  return `import ${entry.component} from './${spec}'  (relative to the project root)`
}

export async function fetchCode(credentials: Credentials, id: string, framework: ShadersFramework): Promise<CodeResponse> {
  try {
    return await api<CodeResponse>(`/api/plugin/shaders/${encodeURIComponent(id)}/code`, {
      token: credentials.accessToken,
      query: { format: framework }
    })
  } catch (error) {
    if (error instanceof ApiError && error.status === 403 && error.upgradeUrl) {
      throw new Error(`${error.message}\n  ${error.upgradeUrl}`)
    }
    if (error instanceof ApiError && error.isProjectNotFound) throw projectGone(id)
    if (error instanceof ApiError && error.status === 410 && error.code === 'shader_deleted') {
      const title = typeof error.data?.title === 'string' ? error.data.title : `Shader ${id}`
      throw new GoneError(`"${title}" has been deleted from Shaders. Remove it from shaders.lock.json to stop tracking it.`, 'shader')
    }
    if (error instanceof ApiError && error.status === 404) {
      throw new GoneError(`Shader ${id} has been deleted from Shaders (or isn't in your account). IDs are shown in the design editor's Export Code dialog.`, 'shader')
    }
    throw error
  }
}

// ---------------------------------------------------------------------------
// Destination safety
// ---------------------------------------------------------------------------

/**
 * Paths come from shaders.lock.json / shaders.config, which may have been
 * committed by someone else — never let them escape the project root.
 * (The root, not outDir: a user who changes outDir still owns files
 * installed under the old one, and update must keep reaching them.)
 */
export function resolveInsideProject(projectDir: string, relFile: string): string {
  const root = path.resolve(projectDir)
  const abs = path.resolve(root, relFile)
  const inside = (candidate: string, base: string) => candidate === base || candidate.startsWith(base + path.sep)

  // Lexical check first (catches `..` and absolute paths)…
  if (!inside(abs, root)) {
    throw new Error(`Refusing to write outside the project: ${relFile}`)
  }
  // …then follow symlinks: a committed `src/components/shaders -> /elsewhere`
  // link would pass the lexical check while the bytes land outside the
  // project. Resolve the deepest ancestor that exists on disk (the file
  // itself may not yet) and compare real paths.
  // lstat (not exists/stat) so a dangling symlink counts as present — writing
  // through one would create its target, wherever that points.
  const existsNoFollow = (p: string) => { try { lstatSync(p); return true } catch { return false } }
  let probe = abs
  while (!existsNoFollow(probe)) probe = path.dirname(probe)
  let realProbe: string
  try {
    realProbe = realpathSync(probe)
  } catch {
    throw new Error(`Refusing to write through a broken symlink: ${relFile}`)
  }
  if (!inside(realProbe, realpathSync(root))) {
    throw new Error(`Refusing to write outside the project (symlink escapes it): ${relFile}`)
  }
  return abs
}

/** File contents, or null only when it doesn't exist. Other errors propagate. */
export async function readIfExists(file: string): Promise<string | null> {
  try {
    return await readFile(file, 'utf8')
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return null
    throw error
  }
}

// ---------------------------------------------------------------------------
// Writing files
// ---------------------------------------------------------------------------

/**
 * Component name + file for a fresh install. Two different shaders can share
 * a title ("Hero" in two projects), so a name already claimed by another lock
 * entry gets the shader's id appended rather than overwriting that file.
 */
function pickFreeName(ctx: ProjectContext, title: string, id: string, lock: LockFile): { component: string, relFile: string } {
  const outDir = ctx.outDir.split(path.sep).join('/')
  const ext = EXTENSIONS[ctx.framework]
  const taken = new Set(
    Object.entries(lock.shaders).filter(([key]) => key !== id).map(([, e]) => e.file)
  )
  const base = componentNameFromTitle(title, id)
  const idSuffix = id.replace(/[^a-zA-Z0-9]/g, '').slice(0, 8)
  const candidates = [base, `${base}${idSuffix}`]
  for (let n = 2; ; n++) {
    for (const component of candidates) {
      const relFile = path.posix.join(outDir, `${component}${ext}`)
      if (!taken.has(relFile)) return { component, relFile }
    }
    candidates.splice(0, candidates.length, `${base}${idSuffix}${n}`)
  }
}

export interface WriteResult {
  entry: LockEntry
  status: 'installed' | 'updated' | 'unchanged'
  /** Custom component, animations and media files written or removed alongside the shader */
  components: Array<{ file: string, status: 'installed' | 'updated' | 'removed' | 'kept', kind?: 'media' }>
}

interface WriteInput {
  /** Lock key: saved-shader id, or preset id for previews */
  id: string
  title: string
  code: string
  /** Custom component files the code imports */
  files?: ExportFile[]
  /** Keyframe animations, written beside the component as `<Component>.animations.ts` */
  animations?: unknown[]
  updatedAt: string | null
  source?: LockSource
}

// ---------------------------------------------------------------------------
// Custom component files
// ---------------------------------------------------------------------------

const TYPE_LINE = /^\/\/ shaders:type (\S+)$/m

/** The `// shaders:type` a file declares in its header, if any. */
function declaredType(contents: string): string | null {
  return TYPE_LINE.exec(contents.split('\n').slice(0, 5).join('\n'))?.[1] ?? null
}

/** `custom/Halo.ts` → `custom/Halo-2.ts` */
function withSuffix(relFile: string, n: number): string {
  const ext = path.posix.extname(relFile)
  return n === 1 ? relFile : `${relFile.slice(0, -ext.length)}-${n}${ext}`
}

/** The import specifier for `relFile` from a file in `fromDir` (both project-relative). */
function importPath(fromDir: string, relFile: string): string {
  const rel = path.posix.relative(fromDir, relFile).replace(/\.ts$/, '')
  return rel.startsWith('.') ? rel : `./${rel}`
}

/**
 * One file change, planned before anything is written so every local-edit check runs first.
 * `previous` is what is on disk now, kept to restore it if a later write fails.
 */
interface FileOp {
  absFile: string
  previous: string | null
  /** New contents, or null to remove the file */
  next: string | null
}

/**
 * Apply planned file changes in order. Each write is atomic (staged beside the file, then renamed
 * over it), so a failed write leaves its destination untouched. When one fails, the ones already
 * applied are put back (files restored, new files removed), so a shader is never left half-installed.
 */
async function applyFileOps(ops: FileOp[]): Promise<void> {
  const done: FileOp[] = []
  try {
    for (const op of ops) {
      if (op.next === null) await rm(op.absFile, { force: true })
      else await writeFileAtomic(op.absFile, op.next)
      done.push(op)
    }
  } catch (error) {
    for (const op of done.reverse()) {
      try {
        if (op.previous === null) await rm(op.absFile, { force: true })
        else await writeFileAtomic(op.absFile, op.previous)
      } catch {
        // Best effort: the original error is the one worth reporting
      }
    }
    throw error
  }
}

/**
 * Apply `ops` together with the lock file that describes them, as one change: the lock is written
 * last, and if it can't be, the files are put back. `lock` (the in-memory copy later refs build
 * on) takes the staged state only once everything is on disk.
 */
async function commitWithLock(ctx: ProjectContext, ops: FileOp[], lock: LockFile, staged: LockFile): Promise<void> {
  const lockFile = lockFilePath(ctx.detected.dir)
  await applyFileOps([...ops, { absFile: lockFile, previous: await readIfExists(lockFile), next: serializeLockFile(staged) }])
  lock.shaders = staged.shaders
  lock.components = staged.components
}

/** Escape a string for use inside a RegExp. */
function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

/**
 * Rewrite quoted import specifiers in one pass over the original code, so a specifier that was
 * just rewritten is never matched by a later rename (`Halo` → `Halo-2` while `Halo-2` → `Halo-2-2`).
 */
function renameImports(code: string, renamed: Map<string, string>): string {
  if (!renamed.size) return code
  const pattern = new RegExp([...renamed.keys()].map(spec => `'${escapeRegExp(spec)}'`).join('|'), 'g')
  return code.replace(pattern, match => `'${renamed.get(match.slice(1, -1))}'`)
}

interface CustomFilesPlan {
  /** The shader code with any import paths that had to change rewritten */
  code: string
  components: WriteResult['components']
  ops: FileOp[]
  /** The lock's `components` once the plan is applied */
  lockComponents: LockFile['components']
}

/**
 * Plan the custom component files a shader imports, and the lock's `components` that go with
 * them. Reads the disk and throws on local edits, but writes nothing and leaves `lock` as it is:
 * the caller applies the plan once every other check has passed.
 *
 * - A type already installed (by any shader) keeps its file; identical
 *   components are shared.
 * - A new revision of a component this shader used takes over the old file
 *   when no other shader still imports the old one, so git shows an edit.
 * - When the suggested name is taken by a different component or by a
 *   shader's own files (its component, its `.animations.ts`), the file gets
 *   a suffix (`Halo-2.ts`) and the shader's import follows it.
 * - Files this shader no longer imports are removed once nothing uses them,
 *   unless they have local edits.
 */
async function planCustomFiles(ctx: ProjectContext, shaderKey: string, shaderFile: string, code: string, files: ExportFile[], lock: LockFile, force: boolean): Promise<CustomFilesPlan> {
  const shaderDir = path.posix.dirname(shaderFile)
  const components: WriteResult['components'] = []
  const ops: FileOp[] = []
  const next: LockFile['components'] = { ...lock.components }
  const wanted = new Set(files.map(file => file.type))
  const previous = Object.entries(lock.components).filter(([, entry]) => entry.usedBy.includes(shaderKey))
  // Every path the CLI writes is taken: other components' files, and each shader's component and
  // animations file (this one's too, which may not be on disk or in the lock yet)
  const claimed = new Set([
    ...Object.values(lock.components).map(entry => entry.file),
    ...[shaderFile, ...Object.values(lock.shaders).map(entry => entry.file)].flatMap(file => [file, animationsFileFor(file)])
  ])
  const renamed = new Map<string, string>()

  for (const file of files) {
    const contents = file.contents.replace(/\n?$/, '\n')
    const hash = hashContent(contents)
    let entry: ComponentLockEntry | undefined = next[file.type]

    if (!entry) {
      // A revision of a component only this shader used: take over its file
      const slot = previous.find(([type, old]) => !wanted.has(type) && old.suggested === file.path && old.usedBy.every(key => key === shaderKey))
      if (slot) {
        entry = { ...slot[1], usedBy: [] }
        delete next[slot[0]]
      } else {
        entry = { file: await freeComponentFile(ctx, path.posix.join(shaderDir, file.path), file.type, claimed), suggested: file.path, hash: '', usedBy: [] }
      }
      claimed.add(entry.file)
    }

    const absFile = resolveInsideProject(ctx.detected.dir, entry.file)
    const current = await readIfExists(absFile)
    if (current === null || hashContent(current) !== hash) {
      const pristine = current === null || hashContent(current) === entry.hash
      if (!pristine && !force) throw new Error(`${entry.file} has local edits — re-run with --force to overwrite them`)
      ops.push({ absFile, previous: current, next: contents })
      components.push({ file: entry.file, status: current === null ? 'installed' : 'updated' })
    }
    next[file.type] = { ...entry, hash, usedBy: [...new Set([...entry.usedBy, shaderKey])].sort() }

    const expected = importPath(shaderDir, path.posix.join(shaderDir, file.path))
    const actual = importPath(shaderDir, entry.file)
    if (actual !== expected) renamed.set(expected, actual)
  }

  // Components this shader no longer imports
  for (const [type, entry] of previous) {
    if (wanted.has(type) || !next[type]) continue
    const usedBy = entry.usedBy.filter(key => key !== shaderKey)
    if (usedBy.length) {
      next[type] = { ...entry, usedBy }
      continue
    }
    delete next[type]
    const absFile = resolveInsideProject(ctx.detected.dir, entry.file)
    const current = await readIfExists(absFile)
    if (current === null) continue
    if (hashContent(current) === entry.hash) {
      ops.push({ absFile, previous: current, next: null })
      components.push({ file: entry.file, status: 'removed' })
    } else {
      components.push({ file: entry.file, status: 'kept' })
    }
  }

  return { code: renameImports(code, renamed), components, ops, lockComponents: next }
}

/** Where a shader's animations file goes: beside its component, `HeroShader.animations.ts`. */
export function animationsFileFor(shaderFile: string): string {
  return shaderFile.replace(/\.[^./]+$/, '') + '.animations.ts'
}

/** The animations file's contents: the shader's keyframe animations as data, for the site's motion library to play. */
function animationsSource(title: string, animations: unknown[]): string {
  return [
    `// Keyframe animations of the Shaders shader "${title.replace(/[\r\n]/g, ' ')}", written by \`npx shaders\`.`,
    '// Data, not code: `npx shaders update` rewrites this file. Play the animations with your motion',
    '// library (Motion, GSAP, or requestAnimationFrame) by driving the listed props of the layers whose',
    '// `id` is each track\'s `codeId`. Guide: https://shaders.com/docs/guide/animation',
    `export const animations = ${JSON.stringify(animations, null, 2)} as const`,
    ''
  ].join('\n')
}

interface AnimationsPlan {
  /** The file's new hash (undefined when there is no file of ours left) */
  hash: string | undefined
  ops: FileOp[]
  components: WriteResult['components']
}

/**
 * Plan writing, refreshing or removing the animations file beside a shader component. Local
 * edits are kept unless `force`, as for every other file the CLI writes. Writes nothing.
 *
 * `keepModule` is for a component that is being left as it is (it has local edits): it may
 * import the file, so when the animations are gone the file stays, exporting an empty list, and
 * an edited animations file is kept (never an error) unless `force`.
 */
async function planAnimationsFile(ctx: ProjectContext, shaderFile: string, title: string, animations: unknown[] | undefined, existing: LockEntry | null, force: boolean, keepModule = false): Promise<AnimationsPlan> {
  const relFile = animationsFileFor(shaderFile)
  const absFile = resolveInsideProject(ctx.detected.dir, relFile)
  const current = await readIfExists(absFile)
  // `tracked`: the lock says we wrote this file (it may since have been deleted); `ours`: and it's still there
  const tracked = existing?.animationsHash !== undefined
  const ours = current !== null && tracked
  const pristine = current === null || (ours && hashContent(current) === existing!.animationsHash)
  const plan: AnimationsPlan = { hash: undefined, ops: [], components: [] }

  // An edited component kept as it is may still import a module we wrote, even one deleted since:
  // it stays (or comes back) exporting an empty list rather than leaving that import broken
  if (!animations?.length && !(keepModule && tracked)) {
    // Animations removed in the editor: remove the file we wrote, keep one with local edits
    if (ours) {
      if (pristine) {
        plan.ops.push({ absFile, previous: current, next: null })
        plan.components.push({ file: relFile, status: 'removed' })
      } else {
        plan.components.push({ file: relFile, status: 'kept' })
      }
    }
    return plan
  }

  const contents = animationsSource(title, animations ?? [])
  const hash = hashContent(contents)
  if (current !== null && hashContent(current) === hash) return { ...plan, hash }
  if (!pristine && !force) {
    // Installing or updating the component refuses, as for any other edited file. Beside a
    // component left as it is (keepModule), the edited file is left too: the shader is being
    // skipped for its local edits already, and this is one more, not a failure
    if (!keepModule) throw new Error(`${relFile} has local edits — re-run with --force to overwrite them`)
    plan.components.push({ file: relFile, status: 'kept' })
    return { ...plan, hash: existing?.animationsHash }
  }
  plan.ops.push({ absFile, previous: current, next: contents })
  plan.components.push({ file: relFile, status: current === null ? 'installed' : 'updated' })
  return { ...plan, hash }
}

/**
 * Refresh only the animations file of the shader at lock key `id`: `update` does this when the
 * component itself has local edits (often the wiring that plays its animations), so new timings
 * still arrive. Writes the file (or removes it) and the lock entry's new hash together, and returns
 * the files touched. The edited component may import the file, so it is never removed here: with
 * no animations left it exports an empty list.
 */
export async function refreshAnimationsFile(ctx: ProjectContext, response: CodeResponse, id: string, lock: LockFile, force: boolean): Promise<WriteResult['components']> {
  const existing = lock.shaders[id]
  const plan = await planAnimationsFile(ctx, existing.file, response.title, response.animations, existing, force, true)
  const entry: LockEntry = { ...existing }
  if (plan.hash) entry.animationsHash = plan.hash
  else delete entry.animationsHash
  await commitWithLock(ctx, plan.ops, lock, { ...lock, shaders: { ...lock.shaders, [id]: entry } })
  return plan.components
}

/**
 * A free project-relative path for a new component file, starting from the
 * suggested one. A path is free when no lock entry claims it and either
 * nothing is on disk or the file there declares the same type (installed by
 * an agent over MCP, say).
 */
async function freeComponentFile(ctx: ProjectContext, suggested: string, type: string, claimed: Set<string>): Promise<string> {
  for (let n = 1; ; n++) {
    const candidate = withSuffix(suggested, n)
    if (claimed.has(candidate)) continue
    const current = await readIfExists(resolveInsideProject(ctx.detected.dir, candidate))
    if (current === null || declaredType(current) === type) return candidate
  }
}

/**
 * Write (or rewrite) one component file, its companions and its lock entry (under `input.id`),
 * and return the entry. Shared by install and update: `existing` is the current lock entry when
 * refreshing, used to keep the file name stable across title changes. Every local-edit check runs
 * before anything is written: media, config, files and the lock only change once they've passed,
 * and the files and the lock land together (see `commitWithLock`).
 */
export async function writeComponentFile(ctx: ProjectContext, input: WriteInput, existing: LockEntry | null, lock: LockFile, force: boolean): Promise<WriteResult> {
  const { component, relFile } = existing
    ? { component: existing.component, relFile: existing.file }
    : pickFreeName(ctx, input.title, input.id, lock)
  const absFile = resolveInsideProject(ctx.detected.dir, relFile)
  const current = await readIfExists(absFile)

  const pristine = current === null || (existing ? hashContent(current) === existing.hash : false)
  const guard = () => {
    throw new Error(
      existing
        ? `${relFile} has local edits — re-run with --force to overwrite them`
        : `${relFile} already exists — re-run with --force to overwrite it`
    )
  }

  // Plan the companions first (their final paths can change the shader's imports), and the media
  // the shader uses, which is downloaded into the public folder and loaded from there.
  const named = applyComponentName(input.code, component)
  const custom = await planCustomFiles(ctx, input.id, relFile, named, input.files ?? [], lock, force)
  const media = planMedia(ctx, named, file => resolveInsideProject(ctx.detected.dir, file))
  const finalCode = (local: ReadonlySet<string>) => pointAtLocalMedia(custom.code, media, local).replace(/\n?$/, '\n')
  // Keyframe animations: a data file beside the component, refreshed on every update
  const animations = await planAnimationsFile(ctx, relFile, input.title, input.animations, existing, force)
  // An edited shader file may only be replaced when it already matches the final output
  const matches = (code: string) => current !== null && hashContent(current) === hashContent(code)
  if (!pristine && !force && !matches(finalCode(new Set(media.map(file => file.url))))) guard()

  // Every check has passed: fetch the media, then settle the code on what actually arrived (a
  // file that couldn't be downloaded keeps its shaders.com URL)
  const fetched = await downloadMedia(media)
  const code = finalCode(fetched.local)
  if (!pristine && !force && !matches(code)) guard()
  if (fetched.local.size) await rememberPublicDir(ctx)
  const hash = hashContent(code)
  const unchanged = matches(code)

  const entry = makeEntry(existing, component, relFile, ctx.framework, hash, input)
  if (animations.hash) entry.animationsHash = animations.hash
  const ops = [...custom.ops, ...animations.ops]
  if (!unchanged) ops.push({ absFile, previous: current, next: code })
  await commitWithLock(ctx, ops, lock, { ...lock, shaders: { ...lock.shaders, [input.id]: entry }, components: custom.lockComponents })
  return {
    entry,
    status: unchanged ? 'unchanged' : current === null ? 'installed' : 'updated',
    components: [...custom.components, ...animations.components, ...fetched.media]
  }
}

/** Write the public folder into shaders.config the first time media lands in it, so it's visible and editable. */
async function rememberPublicDir(ctx: ProjectContext): Promise<void> {
  if ((await readConfig(ctx.configFile)).publicDir) return
  if (await setConfigField(ctx.configFile, 'publicDir', ctx.publicDir)) {
    consola.info(`Added publicDir: '${ctx.publicDir}' to your shaders config (shader media is saved in ${ctx.publicDir}/shaders/)`)
  }
}

/** Convenience for the common case: a code response from the server. */
export function writeShaderFile(ctx: ProjectContext, response: CodeResponse, existing: LockEntry | null, lock: LockFile, force: boolean, source?: LockSource): Promise<WriteResult> {
  return writeComponentFile(ctx, {
    id: response.id,
    title: response.title,
    code: response.code,
    files: response.files,
    animations: response.animations,
    updatedAt: response.updated_at ?? null,
    source: source ?? existing?.source
  }, existing, lock, force)
}

function makeEntry(existing: LockEntry | null, component: string, file: string, framework: ShadersFramework, hash: string, input: WriteInput): LockEntry {
  const entry: LockEntry = {
    title: input.title,
    component,
    file,
    framework,
    hash,
    updatedAt: input.updatedAt,
    installedAt: existing?.installedAt ?? new Date().toISOString()
  }
  if (input.source) entry.source = input.source
  return entry
}

// ---------------------------------------------------------------------------
// Picking from the connected project
// ---------------------------------------------------------------------------

/** Every shader in the project, following pagination up to MAX_SHADERS. */
export async function listProjectShaders(credentials: Credentials, projectId: string): Promise<{ project: { id: string, title: string }, shaders: ProjectShader[] }> {
  const shaders: ProjectShader[] = []
  let offset: number | null = 0
  let project: { id: string, title: string } | null = null
  while (offset !== null && shaders.length < MAX_SHADERS) {
    let page: ProjectShadersPage
    try {
      page = await api<ProjectShadersPage>(
        `/api/plugin/projects/${encodeURIComponent(projectId)}/shaders`,
        { token: credentials.accessToken, query: { limit: String(PAGE_SIZE), offset: String(offset) } }
      )
    } catch (error) {
      if (error instanceof ApiError && error.isProjectNotFound) throw projectGone(projectId)
      throw error
    }
    project ??= page.project
    shaders.push(...page.shaders)
    offset = page.has_more ? page.next_offset : null
  }
  return { project: project!, shaders }
}

/**
 * No refs given: offer the shaders inside the connected project. Connects one
 * first when the config has no project yet.
 */
async function pickShaders(ctx: ProjectContext, credentials: Credentials, flags: InstallFlags): Promise<string[]> {
  if (!isInteractive(flags) && !flags.all) {
    throw new Error('Usage: npx shaders install <id|slug> [...]  (or --all to install every shader in the connected project)\nYour shaders\' IDs are shown in the design editor\'s Export Code dialog. Pro Library shaders go by their slug: find one with npx shaders search, or at https://shaders.com/pro')
  }

  let projectId = ctx.project
  if (!projectId) {
    consola.info('This codebase isn\'t connected to a Shaders project yet')
    const project = await chooseProject(credentials, ctx.detected, flags)
    if (!project) throw new Error('No project selected. Pass --project <id> or run npx shaders connect')
    projectId = project.id
    if (await setConfigField(ctx.configFile, 'project', projectId)) {
      consola.success(`Connected project "${project.title}"`)
    } else {
      consola.warn(`Couldn't update ${path.basename(ctx.configFile)} automatically — add project: '${projectId}' to it`)
    }
  }

  const { project, shaders } = await listProjectShaders(credentials, projectId)
  if (shaders.length === 0) {
    consola.info(`"${project.title}" has no shaders yet. Run npx shaders open to design some in the Shaders app.`)
    return []
  }
  if (flags.all) return shaders.map(s => s.id)

  const picked = await consola.prompt(`Which shaders from "${project.title}" do you want to install?`, {
    type: 'multiselect',
    options: [
      { value: ALL, label: `All ${shaders.length} shaders` },
      ...shaders.map(s => ({ value: s.id, label: s.title || `Shader ${s.id}`, hint: `id ${s.id}` }))
    ],
    required: true,
    cancel: 'symbol'
  })
  if ((picked as unknown) === CANCEL) cancelled()
  const values = (picked as unknown as Array<string | { value: string }>).map(p => typeof p === 'string' ? p : p.value)
  return values.includes(ALL) ? shaders.map(s => s.id) : values
}

// ---------------------------------------------------------------------------
// Install
// ---------------------------------------------------------------------------

const COMPONENT_VERBS: Record<WriteResult['components'][number]['status'], string> = {
  installed: 'added',
  updated: 'updated',
  removed: 'removed (no longer used)',
  kept: 'no longer used, kept because it has local edits'
}

/** One line per custom component file touched, for the install / update report. */
export function componentLines(components: WriteResult['components']): string {
  return components.map(c => `\n  ${c.kind === 'media' ? 'media' : c.file.endsWith('.animations.ts') ? 'animations' : 'custom component'} ${c.file}: ${COMPONENT_VERBS[c.status]}`).join('')
}

function report(ctx: ProjectContext, title: string, entry: LockEntry, status: WriteResult['status'], extra?: string, components: WriteResult['components'] = []) {
  const verb = status === 'unchanged' ? 'Already up to date' : status === 'updated' ? 'Updated' : 'Installed'
  consola.success(`${verb} "${title}" → ${entry.file}${componentLines(components)}${extra ? `\n  ${extra}` : ''}\n  ${usageHint(ctx, entry)}`)
}

/** One of the user's own saved shaders. */
async function installShader(ctx: ProjectContext, credentials: Credentials, id: string, lock: LockFile, flags: InstallFlags): Promise<void> {
  const response = await fetchCode(credentials, id, ctx.framework)
  const existing = lock.shaders[id] ?? null
  const { entry, status, components } = await writeShaderFile(ctx, response, existing, lock, flags.force)

  if (ctx.project && response.kind === 'shader' && response.project_id && response.project_id !== ctx.project) {
    consola.warn(`"${response.title}" belongs to a different Shaders project than this codebase is connected to`)
  }
  report(ctx, response.title, entry, status, undefined, components)
}

/**
 * Pro: clone the preset into the connected project and install the clone
 * (the lock key becomes the new saved shader's id). Otherwise: offer screen.
 */
async function installPreset(ctx: ProjectContext, ref: string, lock: LockFile, flags: InstallFlags, state: Awaited<ReturnType<typeof getSignedInState>>): Promise<Awaited<ReturnType<typeof getSignedInState>>> {
  const preset = await resolvePreset(ref)

  // Already cloned into the project? Re-running is a refresh of that clone,
  // not a second copy in the user's project. (Pending clones — created but
  // never written — are resumed by upgradeToClone below instead.)
  const cloneKey = Object.keys(lock.shaders).find(k => lock.shaders[k].source?.kind === 'preset' && lock.shaders[k].source?.presetId === preset.id && !lock.shaders[k].pending)
  if (cloneKey) {
    const session = state ?? await ensureSignedIn()
    consola.info(`"${preset.title}" is already in your project as shader ${cloneKey} — refreshing it`)
    await installShader(ctx, session.credentials, cloneKey, lock, flags)
    return session
  }

  // Already installed as a preview? Hand off to the same upgrade path update uses.
  const previewKey = Object.keys(lock.shaders).find(k => lock.shaders[k].source?.kind === 'preview' && lock.shaders[k].source?.presetId === preset.id)

  let session = state
  if (!session?.me.isPro) {
    const outcome = await offerPro(preset, session, flags)
    if (outcome.kind === 'preview') {
      const existing = previewKey ? lock.shaders[previewKey] : null
      const { entry, status } = await writeComponentFile(ctx, {
        id: preset.id,
        title: preset.title,
        code: renderPreviewFile(ctx.framework, existing?.component ?? componentNameFromTitle(preset.title, preset.id), preset),
        updatedAt: null,
        source: presetSource(preset, 'preview')
      }, existing, lock, flags.force)
      report(ctx, preset.title, entry, status, 'Watermarked preview — run `npx shaders update` once you have Pro to swap in the real component')
      return session
    }
    session = { credentials: outcome.credentials, me: outcome.me }
    consola.success(`Signed in${session.me.email ? ` as ${session.me.email}` : ''} — Shaders Pro`)
  }

  const projectId = await ensureProject(ctx, session.credentials, flags)
  await upgradeToClone(ctx, session.credentials, preset, projectId, previewKey ? lock.shaders[previewKey] : null, previewKey, lock, flags.force)
  return session
}

/**
 * Clone `preset` into the project and write the clone's source over
 * `existing` (a preview entry, or nothing). Re-keys the lock from the preset
 * id to the new saved-shader id. Shared with update's preview upgrade.
 *
 * Two phases so a failure between them can't orphan a shader in the user's
 * project: the clone is recorded in the lock as `pending` the moment it
 * exists, and a retry (or `update`) picks that clone up rather than making
 * another. The marker clears only once the file and final entry are written.
 */
export async function upgradeToClone(ctx: ProjectContext, credentials: Credentials, preset: PresetSummary, projectId: string, existing: LockEntry | null, existingKey: string | null | undefined, lock: LockFile, force: boolean): Promise<void> {
  // Phase 1 — find or create the clone, and pin it in the lock immediately.
  let cloneId = Object.keys(lock.shaders).find(k => lock.shaders[k].pending && lock.shaders[k].source?.presetId === preset.id)
  let pending: LockEntry
  if (cloneId) {
    pending = lock.shaders[cloneId]
    consola.info(`Resuming "${pending.title}" — clone ${cloneId} was created earlier but never written`)
  } else {
    const clone = await clonePreset(credentials, preset, projectId)
    cloneId = clone.id
    const placement = existing
      ? { component: existing.component, relFile: existing.file }
      : pickFreeName(ctx, clone.title, clone.id, lock)
    pending = {
      title: clone.title,
      component: placement.component,
      file: placement.relFile,
      framework: ctx.framework,
      // Carry the preview's hash so writeComponentFile's pristine check
      // recognises an untouched preview file — and refuses a hand-edited one
      // unless --force, same as any other update.
      hash: existing?.hash ?? '',
      updatedAt: clone.updated_at,
      installedAt: existing?.installedAt ?? new Date().toISOString(),
      source: presetSource(preset, 'preset'),
      pending: true
    }
    // Pinned on disk before the in-memory lock changes, so a failed write leaves both as they were
    const shaders = { ...lock.shaders, [cloneId]: pending }
    if (existingKey && existingKey !== cloneId) delete shaders[existingKey]
    await writeLockFile(ctx.detected.dir, { ...lock, shaders })
    lock.shaders = shaders
  }

  // Phase 2 — fetch the clone's source and write the component file.
  const response = await fetchCode(credentials, cloneId, ctx.framework)
  const { entry, status, components } = await writeComponentFile(ctx, {
    id: cloneId,
    title: response.title,
    code: response.code,
    files: response.files,
    animations: response.animations,
    updatedAt: response.updated_at ?? pending.updatedAt,
    source: presetSource(preset, 'preset')
  }, pending, lock, force) // writes the entry under cloneId; makeEntry never sets `pending` → marker cleared
  report(ctx, response.title, entry, existing ? 'updated' : status,
    `Added to your project as shader ${cloneId} — edit it with \`npx shaders open\``, components)
}

export async function install(refs: string[], flags: InstallFlags): Promise<void> {
  const cwd = process.cwd()
  const presetFirst = refs.length > 0 && refs.every(isPresetRef)

  // First run in this project: walk through connect, then carry on installing.
  // For a preset-only install, connect runs without the sign-in step so a
  // signed-out visitor reaches the offer screen instead of a login wall.
  if (!(await hasProjectConfig(cwd))) {
    if (!isInteractive(flags)) throw new Error(`No shaders.config found. Run npx shaders connect first.`)
    consola.info('Shaders isn\'t set up in this project yet — running connect first\n')
    await init(presetFirst ? { ...flags, auth: false } : flags)
    consola.log('')
  }

  const ctx = await resolveProjectContext(cwd)
  const lock: LockFile = await readLockFile(ctx.detected.dir)

  // Presets decide about auth themselves; everything else needs a session.
  let state = await getSignedInState()
  const needsSession = refs.length === 0 || refs.some(r => !isPresetRef(r))
  if (needsSession && !state) {
    const signedIn = await ensureSignedIn()
    state = signedIn
  }

  if (refs.length === 0) {
    refs = await pickShaders(ctx, state!.credentials, flags)
    if (refs.length === 0) return
  }

  let failures = 0
  for (const ref of refs) {
    try {
      if (isPresetRef(ref)) {
        state = await installPreset(ctx, ref, lock, flags, state)
      } else {
        await installShader(ctx, state!.credentials, ref, lock, flags)
      }
    } catch (error) {
      failures++
      consola.error(`${ref}: ${error instanceof Error ? error.message : String(error)}`)
    }
  }

  if (failures === refs.length) process.exit(1)
}
