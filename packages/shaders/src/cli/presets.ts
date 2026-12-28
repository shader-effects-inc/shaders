// Pro Library shaders in the CLI: `npx shaders install <slug>` (the address
// of its page at shaders.com/pro/<slug>, or its UUID). Signed-in Pro users get
// the shader cloned into their project and installed from the clone, so the
// file tracks something they can edit in the design editor. Everyone else gets
// the offer screen: get Pro, sign in, or install the watermarked <Preview>
// placeholder that `update` upgrades later. (The library replaced curated
// presets, which is why the code and the lock file still say preset.)
import { consola } from 'consola'
import { api, ApiError, getApiUrl, GoneError, projectGone } from './api'
import { login, openBrowser, type Credentials, type Me } from './auth'
import { setConfigField } from './configFile'
import { cancelled, chooseProject, isInteractive, type InitFlags } from './init'
import type { LockSource } from './lockFile'
import type { ProjectContext } from './project'
import type { ShadersFramework } from '../config'

export interface PresetSummary {
  id: string
  slug: string
  title: string
  thumbnail: string | null
  description: string | null
  /** Its page on shaders.com (absent for a shader from before the library). */
  url?: string
}

type PresetLookup =
  | { kind: 'preset', preset: PresetSummary }
  // A collection from before the library, for lock files made then
  | { kind: 'collection', variants: PresetSummary[] }

const CANCEL = Symbol.for('cancel')

/** Where to find something to install. */
export const LIBRARY_URL = 'https://shaders.com/pro'

/** Saved shaders are numeric ids; anything else is a preset reference. */
export function isPresetRef(ref: string): boolean {
  return !/^\d+$/.test(ref)
}

export function pricingUrl(slug: string | null): string {
  const url = new URL('/pricing', getApiUrl() + '/')
  url.searchParams.set('utm_source', 'cli')
  url.searchParams.set('utm_medium', 'terminal')
  if (slug) url.searchParams.set('utm_campaign', slug)
  return url.toString()
}

/** Public metadata for a Pro Library shader, from its slug or UUID. */
export async function resolvePreset(ref: string): Promise<PresetSummary> {
  let lookup: PresetLookup
  try {
    lookup = await api<PresetLookup>(`/api/plugin/presets/${encodeURIComponent(ref.toLowerCase())}`)
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) {
      throw new GoneError(`Nothing in the Shaders Pro Library is called "${ref}". It may have been removed.\n  Find one with npx shaders search "<what you're making>", or browse ${LIBRARY_URL}`, 'preset')
    }
    throw error
  }
  return lookup.kind === 'preset' ? lookup.preset : lookup.variants[0]
}

export function presetSource(preset: PresetSummary, kind: LockSource['kind']): LockSource {
  return { kind, presetId: preset.id, slug: preset.slug }
}

// ---------------------------------------------------------------------------
// Clone into the user's project
// ---------------------------------------------------------------------------

export interface ClonedShader {
  id: string
  title: string
  project_id: string
  updated_at: string | null
}

/** Make sure the config points at a project, choosing/creating one if needed. */
export async function ensureProject(ctx: ProjectContext, credentials: Credentials, flags: InitFlags): Promise<string> {
  if (ctx.project) return ctx.project
  const project = await chooseProject(credentials, ctx.detected, flags)
  if (!project) throw new Error('A Shaders project is needed to hold the shader. Pass --project <id> or run npx shaders connect')
  if (await setConfigField(ctx.configFile, 'project', project.id)) {
    consola.success(`Connected project "${project.title}"`)
  } else {
    consola.warn(`Couldn't update your shaders config automatically — add project: '${project.id}' to it`)
  }
  ctx.project = project.id
  return project.id
}

export async function clonePreset(credentials: Credentials, preset: PresetSummary, projectId: string): Promise<ClonedShader> {
  try {
    return await api<ClonedShader>(`/api/plugin/presets/${encodeURIComponent(preset.id)}/clone`, {
      method: 'POST',
      token: credentials.accessToken,
      body: { project_id: projectId }
    })
  } catch (error) {
    if (error instanceof ApiError && error.isProjectNotFound) throw projectGone(projectId)
    throw error
  }
}

// ---------------------------------------------------------------------------
// Offer screen (signed out / not Pro)
// ---------------------------------------------------------------------------

export type OfferOutcome =
  | { kind: 'pro', credentials: Credentials, me: Me }
  | { kind: 'preview' }

const sleep = (ms: number) => new Promise(resolve => setTimeout(resolve, ms))

/**
 * "<Shader> requires a Shaders Pro subscription" + the three choices. Loops
 * until the user ends up on Pro, picks the preview, or cancels. `signedIn`
 * hides the sign-in option (they already are) and is refreshed after each
 * sign-in so the loop never offers a dead choice.
 */
export async function offerPro(preset: PresetSummary, signedIn: { credentials: Credentials, me: Me } | null, flags: { yes: boolean }): Promise<OfferOutcome> {
  const heading = `${preset.title} requires a Shaders Pro subscription`
  const pricing = pricingUrl(preset.slug)
  if (preset.url) consola.log(`  See it live: ${preset.url}`)

  if (!isInteractive(flags)) {
    throw new Error(`${heading}.\n  Get Pro: ${pricing}\n  Then run: npx shaders login && npx shaders install ${preset.slug}`)
  }

  let state = signedIn
  for (;;) {
    consola.log('')
    const options = [
      { value: 'pro', label: 'Get Shaders Pro', hint: 'opens the pricing page in your browser' },
      ...(state ? [] : [{ value: 'login', label: 'Sign in to an existing account' }]),
      { value: 'preview', label: 'Install a free watermarked preview instead', hint: '`npx shaders update` swaps in the real thing once you have Pro' }
    ]
    const choice = await consola.prompt(heading, { type: 'select', options, cancel: 'symbol' })
    if ((choice as unknown) === CANCEL) cancelled()

    if (choice === 'preview') return { kind: 'preview' }

    if (choice === 'pro') {
      consola.info(`Opening ${pricing}`)
      openBrowser(pricing)
      const done = await consola.prompt('Press enter here once you\'ve finished in your browser', { type: 'text', placeholder: '', default: '', cancel: 'symbol' })
      if ((done as unknown) === CANCEL) cancelled()
      // Brief pause so a just-completed checkout has propagated before we probe
      await sleep(500)
    }

    // Both remaining paths end in a sign-in (fresh, or re-verifying the current one)
    const credentials = state && choice === 'pro' ? state.credentials : await login()
    let me: Me
    try {
      me = await api<Me>('/api/plugin/me', { token: credentials.accessToken })
    } catch (error) {
      if (error instanceof ApiError && error.status === 401 && state) {
        // Stored token died mid-flow → sign in properly next round
        state = null
        continue
      }
      throw error
    }
    state = { credentials, me }
    if (me.isPro) return { kind: 'pro', credentials, me }
    consola.warn(`Signed in${me.email ? ` as ${me.email}` : ''}, but this account doesn't have Shaders Pro yet`)
  }
}

// ---------------------------------------------------------------------------
// Watermarked preview placeholder
// ---------------------------------------------------------------------------

/**
 * A few lines rendering `<Preview presetId>` from the user's framework
 * package — the same snippets the Pro upgrade dialog hands out. Works signed
 * out (the watermark is injected server-side), and `update` replaces it with
 * real source once the account has Pro.
 */
export function renderPreviewFile(framework: ShadersFramework, component: string, preset: PresetSummary): string {
  const note = [
    `Watermarked preview of "${preset.title}" from Shaders (${preset.slug}).`,
    `Fetches the shader at runtime. Once your account has Shaders Pro, run`,
    `\`npx shaders update\` to replace this file with the full component source.`
  ]
  switch (framework) {
    case 'react':
    case 'solid':
      return [
        `import { Preview } from 'shaders/${framework}'`,
        ``,
        ...note.map(l => `// ${l}`),
        `export default function ${component}() {`,
        `  return <Preview presetId="${preset.id}" />`,
        `}`,
        ``
      ].join('\n')
    case 'vue':
      return [
        `<script setup lang="ts">`,
        ...note.map(l => `// ${l}`),
        `import { Preview } from 'shaders/vue'`,
        `</script>`,
        ``,
        `<template>`,
        `  <Preview preset-id="${preset.id}" />`,
        `</template>`,
        ``
      ].join('\n')
    case 'svelte':
      return [
        `<script lang="ts">`,
        ...note.map(l => `  // ${l}`),
        `  import { Preview } from 'shaders/svelte'`,
        `</script>`,
        ``,
        `<Preview presetId="${preset.id}" />`,
        ``
      ].join('\n')
  }
}
