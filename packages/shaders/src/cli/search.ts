// `npx shaders search <query>` — natural-language search over the Shaders Pro
// Library (the same search as shaders.com/pro and the MCP search-presets tool).
// Public, no sign-in needed. The wizard reuses `searchPresets` + `printResults`
// and adds a picker underneath. Each result has a page on shaders.com showing
// it live in the page it was designed for, and the results link to it.
import { consola } from 'consola'
import { api } from './api'

export interface SearchFlags {
  json: boolean
  limit?: number
}

export interface SearchResult {
  id: string
  slug: string | null
  title: string | null
  similarity: number | null
  thumbnail: string | null
  description: string | null
  /** Its page on shaders.com. */
  url?: string
}

export interface SearchResponse {
  query: string
  fallback: boolean
  results: SearchResult[]
}

const DESCRIPTION_CHARS = 110

function oneLine(text: string | null): string {
  if (!text) return ''
  const flat = text.replace(/\s+/g, ' ').trim()
  return flat.length > DESCRIPTION_CHARS ? `${flat.slice(0, DESCRIPTION_CHARS - 1).trimEnd()}…` : flat
}

export async function searchPresets(query: string, limit?: number): Promise<SearchResponse> {
  const queryParams: Record<string, string> = { q: query }
  if (limit) queryParams.limit = String(limit)
  return api<SearchResponse>('/api/plugin/presets/search', { query: queryParams })
}

/** Two lines per result: name, match and description, then its page. */
export function printResults(results: SearchResult[]): void {
  const width = Math.max(...results.map(r => (r.slug ?? r.id).length))
  consola.log('')
  for (const result of results) {
    const name = (result.slug ?? result.id).padEnd(width)
    const match = result.similarity != null ? `${Math.round(result.similarity * 100)}%`.padStart(4) : '    '
    const description = oneLine(result.description)
    consola.log(`  ${name}  ${match}  ${description}`)
    if (result.url) consola.log(`  ${' '.repeat(width)}        ${result.url}`)
  }
  consola.log('')
}

export async function search(args: string[], flags: SearchFlags): Promise<void> {
  const query = args.join(' ').trim()
  if (!query) throw new Error('What are you looking for? e.g. npx shaders search "liquid chrome hero background"')

  const { results, fallback } = await searchPresets(query, flags.limit)

  if (flags.json) {
    console.log(JSON.stringify({ query, fallback, results }, null, 2))
    return
  }

  if (!results.length) {
    consola.info(`Nothing in the Pro Library matches "${query}". Try describing the look, or what it's for, differently.`)
    return
  }

  printResults(results)
  consola.log(`Install one:   npx shaders install <name>   (the Pro Library comes with Shaders Pro)`)
}
