/**
 * Name the author's line when user-written WGSL fails to compile.
 *
 * A composition carrying a `wgsl` body is one shader module per pass, created inside TypeGPU. When
 * it fails, the validation error the renderer hears is the module's ("Invalid ShaderModule … due
 * to a previous error", or a line number in the composed program), which says nothing an author
 * can act on. So each user-written function the composition lowered is resolved on its own into a
 * small probe module, the compiler is asked about that (`getCompilationInfo`), and every error is
 * mapped back to the block the author wrote (the slot body, a helper) and, when the component came
 * from a file, to the file's line. Input kernels do the same in std/inputs/module.ts.
 */
import tgpu from 'typegpu'
import type {CustomWgslRegion, CustomWgslSource} from './contract'
import {blankComments} from '../std/wgslSource'

/** How long to wait for the compiler's verdict before falling back to the plain message. */
const PROBE_TIMEOUT_MS = 600
/** Errors listed per component, like the input kernels. */
const MAX_ERRORS = 4
/** A source line shown under its error is cut to this many characters. */
const MAX_LINE_TEXT = 140

/** One compiler message, as `GPUCompilationMessage` carries it. */
export interface WgslCompilerMessage {
    readonly type: string
    readonly lineNum: number
    readonly message: string
}

interface PlacedRegion {
    region: CustomWgslRegion
    /** The probe module's 1-based line holding the region's line 1. */
    start: number
    lines: number
}

/** How many lines the function declared on `codeLines[at]` spans, through its closing brace.
 * `codeLines` has its comments blanked, so a brace in a comment doesn't count. */
function fnLines(codeLines: readonly string[], at: number): number {
    let depth = 0
    let opened = false
    for (let i = at; i < codeLines.length; i++) {
        for (const ch of codeLines[i]!) {
            if (ch === '{') {
                depth++
                opened = true
            } else if (ch === '}') depth--
        }
        if (opened && depth <= 0) return i - at + 1
    }
    return codeLines.length - at
}

function lineOfIndex(code: string, index: number): number {
    let line = 1
    for (let i = 0; i < index; i++) if (code.charCodeAt(i) === 10) line++
    return line
}

/**
 * Where each region sits in the probe module's code. A helper is found by its `fn name(` header
 * (a `_N` suffix allowed, for when names had to be made unique) and runs to the next declaration;
 * the slot body by its exact text between `{` and `}`. A region that can't be found is left out.
 */
export function placeRegions(code: string, regions: readonly CustomWgslRegion[]): PlacedRegion[] {
    const codeLines = code.split('\n')
    // Same line count as the code: blankComments keeps every newline
    const braceLines = blankComments(code).split('\n')
    const out: PlacedRegion[] = []
    for (const region of regions) {
        if ('fn' in region.locate) {
            // The exact name first: a helper `tap_1` must not stand in for `tap`. The `_N` form is
            // for a helper whose name had to be made unique.
            const exact = new RegExp(`^fn ${region.locate.fn}\\s*\\(`)
            const renamed = new RegExp(`^fn ${region.locate.fn}_\\d+\\s*\\(`)
            const exactAt = codeLines.findIndex((l) => exact.test(l))
            const at = exactAt >= 0 ? exactAt : codeLines.findIndex((l) => renamed.test(l))
            if (at < 0) continue
            out.push({region, start: at + 1, lines: fnLines(braceLines, at)})
        } else {
            const at = code.indexOf(`{\n${region.locate.body}\n}`)
            if (at < 0) continue
            out.push({region, start: lineOfIndex(code, at) + 1, lines: region.locate.body.split('\n').length})
        }
    }
    return out
}

/** Where a probe-module line is in the author's code: `line 14 (effect)` or `helpers, line 3 (fn tap)`. */
export function describeLine(placed: readonly PlacedRegion[], lineNum: number): string | null {
    for (const {region, start, lines} of placed) {
        if (lineNum < start || lineNum >= start + lines) continue
        const k = lineNum - start + 1
        // Lines the lowering inserted after line 1 belong to line 1; later lines shift back.
        const inserted = region.insertedLines ?? 0
        const own = k <= inserted + 1 ? 1 : k - inserted
        const blockLine = region.blockLine + own - 1
        if (region.fileLine !== undefined) return `line ${region.fileLine + blockLine - 1} (${region.label})`
        return region.label === region.block ? `${region.block}, line ${blockLine}` : `${region.block}, line ${blockLine} (${region.label})`
    }
    return null
}

/**
 * The report for one component's probe: its compiler errors with the author's line and the line's
 * text. Null when none of the errors is in the author's code (none at all, or only in code the probe
 * itself needed): the failure lies elsewhere, so the renderer's own message stands.
 */
export function describeCompileErrors(source: CustomWgslSource, code: string, messages: readonly WgslCompilerMessage[]): string | null {
    const errors = messages.filter((m) => m.type === 'error')
    const placed = placeRegions(code, source.regions)
    const located = errors.map((m) => ({m, where: m.lineNum > 0 ? describeLine(placed, m.lineNum) : null}))
    if (!located.some((e) => e.where !== null)) return null
    const codeLines = code.split('\n')
    // The author's errors first, so generated-code errors can't push them past the limit
    const shown = [...located.filter((e) => e.where !== null), ...located.filter((e) => e.where === null)]
    const lines = shown.slice(0, MAX_ERRORS).map(({m, where: at}) => {
        const where = at ?? 'generated code'
        const text = m.lineNum > 0 ? (codeLines[m.lineNum - 1] ?? '').trim() : ''
        const cut = text.length > MAX_LINE_TEXT ? `${text.slice(0, MAX_LINE_TEXT)}…` : text
        return `  ${where}: ${m.message}${cut ? `\n      ${cut}` : ''}`
    })
    const more = errors.length > MAX_ERRORS ? `\n  (${errors.length - MAX_ERRORS} more)` : ''
    return `[shaders] ${source.component}: the WGSL failed to compile:\n${lines.join('\n')}${more}`
}

/** The probe module's code for one source: its function and what it links, resolved on their own. */
export function probeCode(source: CustomWgslSource): string | null {
    for (const options of [{names: 'strict'}, undefined]) {
        try {
            return (tgpu.resolve as (items: unknown[], opts?: unknown) => string)([source.fn], options)
        } catch {
            // Strict names can clash (two linked functions spelled alike): retry with unique ones.
        }
    }
    return null
}

/**
 * Ask the compiler about each user-written function on its own and describe its errors against the
 * author's lines. Resolves to null when no probe found an error (or the device can't say in time).
 */
export async function explainCustomWgslErrors(device: GPUDevice, sources: readonly CustomWgslSource[], timeoutMs = PROBE_TIMEOUT_MS): Promise<string | null> {
    const reports = await Promise.all(sources.map(async (source) => {
        const code = probeCode(source)
        if (code === null) return null
        // The probe's own validation error is expected; scoped so it never counts as uncaptured.
        device.pushErrorScope('validation')
        const module = device.createShaderModule({code, label: `${source.component}: compile check`})
        void device.popErrorScope().catch(() => undefined)
        if (typeof module.getCompilationInfo !== 'function') return null
        let timer: ReturnType<typeof setTimeout> | undefined
        const timeout = new Promise<null>((resolve) => {
            timer = setTimeout(() => resolve(null), timeoutMs)
        })
        try {
            const info = await Promise.race([module.getCompilationInfo(), timeout])
            return info ? describeCompileErrors(source, code, info.messages) : null
        } catch {
            return null
        } finally {
            clearTimeout(timer)
        }
    }))
    const found = reports.filter((r): r is string => r !== null)
    return found.length ? found.join('\n') : null
}
