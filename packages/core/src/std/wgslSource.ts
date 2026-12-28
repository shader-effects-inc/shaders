/**
 * Reading WGSL source as declarations: the structs, functions and constants in a block of WGSL
 * text, and the TypeGPU schema for a WGSL type spelled as text.
 *
 * This is what lets plain WGSL (a component's `helpers`, the WGSL library, an agent's kernel)
 * join the engine's TypeGPU-built shaders: each declaration becomes a string-form `tgpu.fn` or a
 * `d.struct`, linked to the others by name.
 */
// Maintainer notes. A deliberately small reader: it understands the declaration shapes that
// appear at module scope in hand-written WGSL (`struct`, `fn`, `const`, attributes it skips) and
// leaves bodies as text. Brace matching ignores braces inside comments. It is not a validator:
// WGSL errors surface when the composed module compiles, with the engine's error mapping.
import {d} from '../gpu/kit/index'

/** One `struct Name { field: type, … }` declaration. */
export interface WgslStructDecl {
    readonly name: string
    readonly fields: readonly {readonly name: string; readonly type: string}[]
    readonly text: string
}

/** One `fn name(params) -> ret { body }` declaration. */
export interface WgslFnDecl {
    readonly name: string
    readonly params: readonly {readonly name: string; readonly type: string}[]
    /** The return type as written, or null for a function that returns nothing. */
    readonly ret: string | null
    /** The body including its outer braces. */
    readonly body: string
    readonly text: string
    /** The 1-based line of the block it was read from where the body's `{` sits (compile errors map through it). */
    readonly bodyLine?: number
    /** The offset of the body's `{` in the block it was read from. */
    readonly bodyStart?: number
}

/** One module-scope `const NAME[: type] = value;` declaration. */
export interface WgslConstDecl {
    readonly name: string
    readonly type: string | null
    readonly value: string
    readonly text: string
}

export interface WgslDecls {
    readonly structs: readonly WgslStructDecl[]
    readonly fns: readonly WgslFnDecl[]
    readonly consts: readonly WgslConstDecl[]
}

/** Thrown when a declaration block cannot be read. Carries a 1-based line number into the block. */
export class WgslSourceError extends Error {
    constructor(message: string, readonly line: number) {
        super(`line ${line}: ${message}`)
        this.name = 'WgslSourceError'
    }
}

/**
 * Replace comments with spaces, keeping every newline (and so every offset and line number) true.
 * WGSL block comments nest (an inner block comment does not end the outer one), and a block
 * comment opener inside a line comment opens nothing.
 */
export function blankComments(source: string): string {
    if (!source.includes('//') && !source.includes('/*')) return source
    let out = ''
    let depth = 0
    let i = 0
    while (i < source.length) {
        const two = source.slice(i, i + 2)
        if (depth === 0 && two === '//') {
            const end = source.indexOf('\n', i)
            const stop = end < 0 ? source.length : end
            out += ' '.repeat(stop - i)
            i = stop
        } else if (two === '/*') {
            depth++
            out += '  '
            i += 2
        } else if (depth > 0 && two === '*/') {
            depth--
            out += '  '
            i += 2
        } else {
            const ch = source[i]!
            out += depth > 0 && ch !== '\n' ? ' ' : ch
            i++
        }
    }
    return out
}

function lineAt(source: string, index: number): number {
    let line = 1
    for (let i = 0; i < index && i < source.length; i++) if (source[i] === '\n') line++
    return line
}

/** Index of the brace closing the one at `open` (which must be `{`), comments already blanked. */
function matchBrace(text: string, open: number): number {
    let depth = 0
    for (let i = open; i < text.length; i++) {
        const ch = text[i]
        if (ch === '{') depth++
        else if (ch === '}') {
            depth--
            if (depth === 0) return i
        }
    }
    return -1
}

/** Split `a: T, b: array<U, 4>` on top-level commas (not those inside `<…>` or `(…)`). */
function splitTopLevel(text: string, sep = ','): string[] {
    const out: string[] = []
    let depth = 0
    let start = 0
    for (let i = 0; i < text.length; i++) {
        const ch = text[i]
        if (ch === '<' || ch === '(' || ch === '[') depth++
        else if (ch === '>' || ch === ')' || ch === ']') depth--
        else if (ch === sep && depth === 0) {
            out.push(text.slice(start, i))
            start = i + 1
        }
    }
    out.push(text.slice(start))
    return out.map((s) => s.trim()).filter((s) => s.length > 0)
}

function parseNameType(entry: string, line: number, what: string): {name: string; type: string} {
    // Drop attributes on a parameter or field (`@location(0) uv: vec2f`, `@builtin(…)`).
    const cleaned = entry.replace(/@\w+(\([^)]*\))?\s*/g, '').trim()
    const m = cleaned.match(/^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([\s\S]+)$/)
    if (!m) throw new WgslSourceError(`cannot read ${what} '${entry.trim()}' (expected name: type)`, line)
    return {name: m[1], type: m[2].trim()}
}

/**
 * Read the module-scope declarations in a block of WGSL. Structs, functions and constants are
 * returned in source order. Anything else at module scope (a stray statement, a `var`, an
 * `override`) is an error, because a body or helper block cannot declare resources.
 */
export function parseWgslDecls(source: string): WgslDecls {
    const text = blankComments(source)
    const structs: WgslStructDecl[] = []
    const fns: WgslFnDecl[] = []
    const consts: WgslConstDecl[] = []
    let i = 0
    while (i < text.length) {
        const ws = text.slice(i).match(/^\s+/)
        if (ws) {
            i += ws[0].length
            continue
        }
        const rest = text.slice(i)
        const attr = rest.match(/^@\w+(\([^)]*\))?/)
        if (attr) {
            i += attr[0].length
            continue
        }
        const struct = rest.match(/^struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{/)
        if (struct) {
            const open = i + struct[0].length - 1
            const close = matchBrace(text, open)
            if (close < 0) throw new WgslSourceError(`struct ${struct[1]} has no closing brace`, lineAt(text, i))
            const inner = text.slice(open + 1, close)
            const fields = splitTopLevel(inner).map((f) => parseNameType(f, lineAt(text, open), `field of struct ${struct[1]}`))
            let end = close + 1
            while (end < text.length && /[\s;]/.test(text[end])) {
                if (text[end] === ';') {
                    end++
                    break
                }
                end++
            }
            structs.push({name: struct[1], fields, text: source.slice(i, close + 1)})
            i = end
            continue
        }
        const fn = rest.match(/^fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/)
        if (fn) {
            const parenOpen = i + fn[0].length - 1
            let depth = 0
            let parenClose = -1
            for (let k = parenOpen; k < text.length; k++) {
                if (text[k] === '(') depth++
                else if (text[k] === ')') {
                    depth--
                    if (depth === 0) {
                        parenClose = k
                        break
                    }
                }
            }
            if (parenClose < 0) throw new WgslSourceError(`fn ${fn[1]} has an unclosed parameter list`, lineAt(text, i))
            const params = splitTopLevel(text.slice(parenOpen + 1, parenClose)).map((p) =>
                parseNameType(p, lineAt(text, parenOpen), `parameter of fn ${fn[1]}`))
            const open = text.indexOf('{', parenClose)
            if (open < 0) throw new WgslSourceError(`fn ${fn[1]} has no body`, lineAt(text, i))
            const between = text.slice(parenClose + 1, open).trim()
            let ret: string | null = null
            if (between) {
                const r = between.match(/^->\s*(?:@\w+(?:\([^)]*\))?\s*)*([\s\S]+)$/)
                if (!r) throw new WgslSourceError(`fn ${fn[1]}: cannot read the return type '${between}'`, lineAt(text, parenClose))
                ret = r[1].trim()
            }
            const close = matchBrace(text, open)
            if (close < 0) throw new WgslSourceError(`fn ${fn[1]} has no closing brace`, lineAt(text, open))
            fns.push({name: fn[1], params, ret, body: source.slice(open, close + 1), text: source.slice(i, close + 1), bodyLine: lineAt(text, open), bodyStart: open})
            i = close + 1
            continue
        }
        const constDecl = rest.match(/^const\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*([^=]+?))?\s*=/)
        if (constDecl) {
            const semi = text.indexOf(';', i)
            if (semi < 0) throw new WgslSourceError(`const ${constDecl[1]} has no closing ';'`, lineAt(text, i))
            consts.push({
                name: constDecl[1],
                type: constDecl[2]?.trim() ?? null,
                value: source.slice(i + constDecl[0].length, semi).trim(),
                text: source.slice(i, semi + 1),
            })
            i = semi + 1
            continue
        }
        const word = rest.match(/^[^\s]+/)?.[0] ?? rest.slice(0, 20)
        throw new WgslSourceError(`only struct, fn and const declarations can sit here (found '${word}')`, lineAt(text, i))
    }
    return {structs, fns, consts}
}

// ── Types ───────────────────────────────────────────────────────────────────────────────

const SCALARS = new Map<string, unknown>(Object.entries({
    f32: d.f32, i32: d.i32, u32: d.u32, bool: d.bool, f16: d.f16,
    vec2f: d.vec2f, vec3f: d.vec3f, vec4f: d.vec4f,
    vec2i: d.vec2i, vec3i: d.vec3i, vec4i: d.vec4i,
    vec2u: d.vec2u, vec3u: d.vec3u, vec4u: d.vec4u,
    vec2h: d.vec2h, vec3h: d.vec3h, vec4h: d.vec4h,
    mat2x2f: d.mat2x2f, mat3x3f: d.mat3x3f, mat4x4f: d.mat4x4f,
}))

const GENERIC_VEC: Record<string, Record<string, string>> = {
    vec2: {f32: 'vec2f', i32: 'vec2i', u32: 'vec2u', f16: 'vec2h'},
    vec3: {f32: 'vec3f', i32: 'vec3i', u32: 'vec3u', f16: 'vec3h'},
    vec4: {f32: 'vec4f', i32: 'vec4i', u32: 'vec4u', f16: 'vec4h'},
}

/**
 * The TypeGPU schema for a WGSL type written as text: scalars, vectors (both `vec3f` and
 * `vec3<f32>` spellings), the square float matrices, fixed-size arrays, and the structs named in
 * `structs`. Throws for anything else (pointers, textures, atomics), which a helper function may
 * not take or return.
 */
export function schemaForWgslType(type: string, structs: ReadonlyMap<string, unknown> = new Map()): unknown {
    const t = type.replace(/\s+/g, '')
    const scalar = SCALARS.get(t)
    if (scalar) return scalar
    const generic = t.match(/^(vec[234])<(f32|i32|u32|f16)>$/)
    if (generic) return SCALARS.get(GENERIC_VEC[generic[1]!]![generic[2]!]!)
    const mat = t.match(/^mat([234])x([234])<f32>$/)
    if (mat && mat[1] === mat[2]) return SCALARS.get(`mat${mat[1]}x${mat[2]}f`)
    // The length is a WGSL integer literal: decimal or hex, optionally suffixed `i` or `u`.
    const arr = t.match(/^array<(.+),(0[xX][0-9a-fA-F]+|[1-9][0-9]*)[iu]?>$/)
    if (arr) return d.arrayOf(schemaForWgslType(arr[1]!, structs) as never, Number(arr[2]))
    const named = structs.get(t)
    if (named) return named
    throw new Error(`wgsl: the type '${type}' cannot be passed to or returned from a helper function`)
}

/** TypeGPU struct schemas for parsed struct declarations, in dependency order, keyed by name. */
export function structSchemas(decls: readonly WgslStructDecl[], known: ReadonlyMap<string, unknown> = new Map()): Map<string, unknown> {
    const out = new Map<string, unknown>(known)
    const pending = [...decls]
    let guard = pending.length * pending.length + 1
    while (pending.length > 0 && guard-- > 0) {
        const decl = pending.shift()!
        try {
            const fields: Record<string, unknown> = {}
            for (const f of decl.fields) fields[f.name] = schemaForWgslType(f.type, out)
            out.set(decl.name, (d.struct(fields as never) as unknown as {$name: (n: string) => unknown}).$name(decl.name))
        } catch {
            pending.push(decl) // a field names a struct declared later; retry after it
        }
    }
    if (pending.length > 0) {
        throw new Error(`wgsl: cannot build struct ${pending[0].name} (a field type is unknown or the structs refer to each other in a loop)`)
    }
    return out
}

const IDENTIFIER = /(?<![\w.])[A-Za-z_][A-Za-z0-9_]*/g

/** True when the token before `index` is a `.`, whitespace allowed between (`v . x`). */
function isMemberAt(text: string, index: number): boolean {
    let i = index - 1
    while (i >= 0 && /\s/.test(text[i]!)) i--
    return i >= 0 && text[i] === '.'
}

/** Each bare identifier in already-blanked text, with its offset (member names excluded). */
function identifierTokens(text: string): {name: string; index: number}[] {
    const out: {name: string; index: number}[] = []
    for (const m of text.matchAll(IDENTIFIER)) {
        const index = m.index ?? 0
        if (!isMemberAt(text, index)) out.push({name: m[0], index})
    }
    return out
}

/** Every identifier in a block of WGSL (comments ignored, member accesses excluded). */
export function identifiersIn(source: string): Set<string> {
    return new Set(identifierTokens(blankComments(source)).map((t) => t.name))
}

/** Every name a block calls (`name(`), member accesses excluded. Includes type constructors. */
export function callsIn(source: string): Set<string> {
    const text = blankComments(source)
    const out = new Set<string>()
    for (const t of identifierTokens(text)) {
        if (/^\s*\(/.test(text.slice(t.index + t.name.length))) out.add(t.name)
    }
    return out
}

/** Replace text at each offset (each `length` long) with `replacement`, offsets into `source`. */
function spliceAt(source: string, at: readonly {index: number; length: number; replacement: string}[]): string {
    let out = source
    for (const s of [...at].sort((a, b) => b.index - a.index)) {
        out = out.slice(0, s.index) + s.replacement + out.slice(s.index + s.length)
    }
    return out
}

/** Qualify bare identifiers in source order without re-scanning inserted text. */
export function replaceIdentifiers(source: string, replacements: ReadonlyMap<string, string>): string {
    let out = ''
    let start = 0
    for (const {name, index} of identifierTokens(blankComments(source))) {
        const replacement = replacements.get(name)
        if (replacement === undefined) continue
        out += source.slice(start, index) + replacement
        start = index + name.length
    }
    return out + source.slice(start)
}

/** Replace every bare use of `name` (not a member access, not part of a longer word, not in a comment). */
export function replaceIdentifier(source: string, name: string, replacement: string): string {
    const hits = identifierTokens(blankComments(source)).filter((t) => t.name === name)
    return spliceAt(source, hits.map((t) => ({index: t.index, length: name.length, replacement})))
}

/**
 * Insert `extra` as trailing arguments to every call of `name(` in `text`. Nested calls
 * (`f(f(1))`) each get their own; parentheses in comments are ignored.
 */
export function appendCallArgs(text: string, name: string, extra: readonly string[]): string {
    if (extra.length === 0) return text
    const blank = blankComments(text)
    const inserts: {index: number; length: number; replacement: string}[] = []
    for (const t of identifierTokens(blank)) {
        if (t.name !== name) continue
        const open = blank.slice(t.index + name.length).search(/\S/) + t.index + name.length
        if (blank[open] !== '(') continue
        let depth = 0
        let close = -1
        for (let i = open; i < blank.length; i++) {
            if (blank[i] === '(') depth++
            else if (blank[i] === ')') {
                depth--
                if (depth === 0) {
                    close = i
                    break
                }
            }
        }
        if (close < 0) continue
        // WGSL allows a trailing comma (`f(1,)`): reuse it rather than add a second.
        const inner = blank.slice(open + 1, close).trim()
        const sep = inner === '' ? '' : inner.endsWith(',') ? ' ' : ', '
        inserts.push({index: close, length: 0, replacement: sep + extra.join(', ')})
    }
    return spliceAt(text, inserts)
}

/** Names a body declares itself (`let x`, `var y`, `const z`, `for (var i …)`), comments ignored. */
export function localsIn(body: string): Set<string> {
    const out = new Set<string>()
    for (const m of blankComments(body).matchAll(DECLARATION_G)) out.add(m[1]!)
    return out
}

/** `let x`, `var y`, `var<function> z`, `const k`: group 1 is the declared name. */
const DECLARATION = /\b(?:let|var|const)\b\s*(?:<[^>]*>)?\s*([A-Za-z_][A-Za-z0-9_]*)/y
const DECLARATION_G = new RegExp(DECLARATION.source, 'g')

/**
 * Names a body declares at its own top level (outside every `{}` block and every `for (…)`
 * header): the ones that would clash with a parameter of the same name. A declaration inside a
 * loop, a branch or a loop header shadows legally.
 */
export function topLevelLocalsIn(body: string): Set<string> {
    const text = blankComments(body)
    const out = new Set<string>()
    let braces = 0
    let parens = 0
    for (let i = 0; i < text.length; i++) {
        const ch = text[i]
        if (ch === '{') braces++
        else if (ch === '}') braces = Math.max(0, braces - 1)
        else if (ch === '(') parens++
        else if (ch === ')') parens = Math.max(0, parens - 1)
        else if (braces === 0 && parens === 0 && /[lvc]/.test(ch!) && (i === 0 || !/[A-Za-z0-9_]/.test(text[i - 1]!))) {
            DECLARATION.lastIndex = i
            const m = DECLARATION.exec(text)
            if (m) out.add(m[1]!)
        }
    }
    return out
}

/**
 * Each identifier a block reads that no declaration in scope at that point owns: the names it
 * takes from outside (a prop, a built-in, a module constant). `bound` are names already in scope
 * for the whole block (a function's parameters). Scopes follow WGSL: a declaration owns its name
 * from the end of its statement to the end of the enclosing `{}` block, and a `for (…)` header's
 * declaration to the end of the loop body. Offsets index into `source`.
 */
export function freeIdentifierRefs(source: string, bound: Iterable<string> = []): {name: string; index: number}[] {
    const text = blankComments(source)
    const out: {name: string; index: number}[] = []
    // Each scope: its names, and whether it is a `for` header scope (closed with its loop body).
    const scopes: {names: Set<string>; forHeader: boolean}[] = [{names: new Set(bound), forHeader: false}]
    const owned = (name: string) => scopes.some((s) => s.names.has(name))
    let pending: string[] = []
    let forNext = false
    let forParen = -1
    let parens = 0
    const tokens = /[A-Za-z_][A-Za-z0-9_]*|[{}();]/g
    for (let m = tokens.exec(text); m; m = tokens.exec(text)) {
        const tok = m[0]
        const index = m.index
        if (tok === '{') {
            scopes.push({names: new Set(), forHeader: false})
        } else if (tok === '}') {
            if (scopes.length > 1) scopes.pop()
            while (scopes.length > 1 && scopes[scopes.length - 1]!.forHeader) scopes.pop()
        } else if (tok === '(') {
            parens++
            if (forNext) {
                scopes.push({names: new Set(), forHeader: true})
                forParen = parens
                forNext = false
            }
        } else if (tok === ')') {
            if (parens === forParen) {
                for (const n of pending) scopes[scopes.length - 1]!.names.add(n)
                pending = []
                forParen = -1
            }
            parens = Math.max(0, parens - 1)
        } else if (tok === ';') {
            for (const n of pending) scopes[scopes.length - 1]!.names.add(n)
            pending = []
        } else if (tok === 'for') {
            forNext = true
        } else if (tok === 'let' || tok === 'var' || tok === 'const') {
            if (index > 0 && /[\w.]/.test(text[index - 1]!)) continue
            DECLARATION.lastIndex = index
            const d = DECLARATION.exec(text)
            if (!d) continue
            pending.push(d[1]!)
            tokens.lastIndex = index + d[0].length
        } else if (!(index > 0 && /[\w.]/.test(text[index - 1]!)) && !isMemberAt(text, index) && !owned(tok)) {
            out.push({name: tok, index})
        }
    }
    return out
}

/** The names `freeIdentifierRefs` finds, as a set. */
export function freeIdentifiersIn(source: string, bound: Iterable<string> = []): Set<string> {
    return new Set(freeIdentifierRefs(source, bound).map((r) => r.name))
}

/**
 * The free uses of names (see `freeIdentifierRefs`) in a block of WGSL that is either module-scope
 * declarations or a body (statements). In declarations only function bodies are read, each with
 * its parameters bound; struct fields and const values are not (a module-scope const can't read a
 * uniform anyway). A name the block declares (a fn, struct or const) is its own, as is a name in
 * `bound`. Text that is neither cleanly is read as a body. The one scan behind both reading names
 * (`freeIdentifiersInCode`) and rewriting them (`replaceFreeIdentifiersInCode`), so the two agree.
 */
function freeRefsInCode(source: string, bound: Iterable<string>): {name: string; index: number}[] {
    let decls: WgslDecls | null = null
    try {
        decls = parseWgslDecls(source)
    } catch {
        decls = null
    }
    if (!decls || !(decls.fns.length || decls.structs.length || decls.consts.length)) return freeIdentifierRefs(source, bound)
    const own = new Set(bound)
    for (const x of [...decls.fns, ...decls.structs, ...decls.consts]) own.add(x.name)
    const hits: {name: string; index: number}[] = []
    for (const f of decls.fns) {
        const start = f.bodyStart ?? 0
        for (const r of freeIdentifierRefs(f.body, [...own, ...f.params.map((p) => p.name)])) hits.push({name: r.name, index: r.index + start})
    }
    return hits
}

/**
 * The names a piece of WGSL reads from outside, whether it is a body (statements) or a block of
 * declarations: exactly the names `replaceFreeIdentifiersInCode` would rewrite (see `freeRefsInCode`).
 */
export function freeIdentifiersInCode(source: string): Set<string> {
    return new Set(freeRefsInCode(source, []).map((r) => r.name))
}

/** A call of `name(` or of a member, `name.out(`: the head name is group 1. */
const HEAD_CALL = /(?<![\w.])([A-Za-z_]\w*)\s*(?:\.\s*[A-Za-z_]\w*\s*)*\(/g

/**
 * The names a piece of WGSL uses that are not its own: what deciding "does this code read the
 * input (or helper, or library function) called X" must go by. A body's or a function's own
 * locals and parameters don't count, nor do comments. A call does, always: a local can't be
 * called, so `mark(uv)` reads the input `mark` even where a `let mark` is in scope, and so does
 * `field.slope(uv)`. Types a signature, a struct field or a const names count too. `bound` are
 * names already in scope for the whole piece (the parameters the engine gives a body).
 *
 * Pass one body or one block of declarations at a time: joined, one body's locals would hide the
 * names the next one reads.
 */
export function readsIn(source: string, bound: Iterable<string> = []): Set<string> {
    const text = blankComments(source)
    const out = new Set(freeRefsInCode(source, bound).map((r) => r.name))
    for (const m of text.matchAll(HEAD_CALL)) if (!isMemberAt(text, m.index ?? 0)) out.add(m[1]!)
    let decls: WgslDecls | null = null
    try {
        decls = parseWgslDecls(source)
    } catch {
        return out
    }
    const types = [
        ...decls.fns.flatMap((f) => [...f.params.map((p) => p.type), f.ret ?? '']),
        ...decls.structs.flatMap((s) => s.fields.map((f) => f.type)),
        ...decls.consts.flatMap((c) => [c.type ?? '', c.value]),
    ]
    for (const t of types) for (const id of identifiersIn(t)) out.add(id)
    return out
}

/**
 * Replace each read of the value `name.member` (not a call, and not on a local or parameter
 * called `name`) with `replacement`: how `field.size` becomes WGSL. `member` may be a path (`slope.size`).
 */
export function replaceMemberValue(source: string, name: string, member: string, replacement: string): string {
    const text = blankComments(source)
    const after = new RegExp(`^${member.split('.').map((m) => `\\s*\\.\\s*${m}`).join('')}\\b(?!\\s*\\()`)
    const hits: {index: number; length: number; replacement: string}[] = []
    for (const r of freeRefsInCode(source, [])) {
        if (r.name !== name) continue
        const m = after.exec(text.slice(r.index + name.length))
        if (m) hits.push({index: r.index, length: name.length + m[0].length, replacement})
    }
    return spliceAt(source, hits)
}

/** Replace each free use of a name in `values` (see `freeIdentifierRefs`) with its value. */
export function replaceFreeIdentifiers(source: string, values: ReadonlyMap<string, string>, bound: Iterable<string> = []): string {
    const hits = freeIdentifierRefs(source, bound).filter((r) => values.has(r.name))
    return spliceAt(source, hits.map((r) => ({index: r.index, length: r.name.length, replacement: values.get(r.name)!})))
}

/** True when the next non-space character after `index` opens a call. */
function isCallAt(text: string, index: number): boolean {
    for (let i = index; i < text.length; i++) {
        const ch = text[i]!
        if (/\s/.test(ch)) continue
        return ch === '('
    }
    return false
}

/**
 * Replace each free use of a name in `values` in a block of WGSL that is either module-scope
 * declarations or a body. In declarations only function bodies are read, each with its
 * parameters bound; struct fields and consts are left alone. A name the code declares itself (a
 * parameter, a local in scope, a module-scope fn, struct or const) is its own and is never
 * replaced, nor is a name in `bound` (declared elsewhere in the module). With `skipCalls`, a
 * call (`name(`) is left alone too: for values that are never callable.
 */
export function replaceFreeIdentifiersInCode(
    source: string,
    values: ReadonlyMap<string, string>,
    opts: {bound?: Iterable<string>; skipCalls?: boolean} = {},
): string {
    if (values.size === 0) return source
    const text = blankComments(source)
    const hits = freeRefsInCode(source, opts.bound ?? [])
        .filter((r) => values.has(r.name) && !(opts.skipCalls && isCallAt(text, r.index + r.name.length)))
    return spliceAt(source, hits.map((r) => ({index: r.index, length: r.name.length, replacement: values.get(r.name)!})))
}

// ── Names WGSL keeps ────────────────────────────────────────────────────────────────────

/** WGSL's keywords and reserved words: no declaration may take one of these names. */
export const WGSL_RESERVED = new Set([
    'alias', 'break', 'case', 'const', 'const_assert', 'continue', 'continuing', 'default', 'diagnostic', 'discard',
    'else', 'enable', 'false', 'fn', 'for', 'if', 'let', 'loop', 'override', 'requires', 'return', 'struct', 'switch',
    'true', 'var', 'while',
    'NULL', 'Self', 'abstract', 'active', 'alignas', 'alignof', 'as', 'asm', 'asm_fragment', 'async', 'attribute',
    'auto', 'await', 'become', 'cast', 'catch', 'class', 'co_await', 'co_return', 'co_yield', 'coherent',
    'column_major', 'common', 'compile', 'compile_fragment', 'concept', 'const_cast', 'consteval', 'constexpr',
    'constinit', 'crate', 'debugger', 'decltype', 'delete', 'demote', 'demote_to_helper', 'do', 'dynamic_cast', 'enum',
    'explicit', 'export', 'extends', 'extern', 'external', 'fallthrough', 'filter', 'final', 'finally', 'friend',
    'from', 'fxgroup', 'get', 'goto', 'groupshared', 'highp', 'impl', 'implements', 'import', 'inline', 'instanceof',
    'interface', 'layout', 'lowp', 'macro', 'macro_rules', 'match', 'mediump', 'meta', 'mod', 'module', 'move', 'mut',
    'mutable', 'namespace', 'new', 'nil', 'noexcept', 'noinline', 'nointerpolation', 'non_coherent', 'noncoherent',
    'noperspective', 'null', 'nullptr', 'of', 'operator', 'package', 'packoffset', 'partition', 'pass', 'patch',
    'pixelfragment', 'precise', 'precision', 'premerge', 'priv', 'protected', 'pub', 'public', 'readonly', 'ref',
    'regardless', 'register', 'reinterpret_cast', 'require', 'resource', 'restrict', 'self', 'set', 'shared', 'sizeof',
    'smooth', 'snorm', 'static', 'static_assert', 'static_cast', 'std', 'subroutine', 'super', 'target', 'template',
    'this', 'thread_local', 'throw', 'trait', 'try', 'type', 'typedef', 'typeid', 'typename', 'typeof', 'union',
    'unless', 'unorm', 'unsafe', 'unsized', 'use', 'using', 'varying', 'virtual', 'volatile', 'wgsl', 'where', 'with',
    'writeonly', 'yield',
])

/** WGSL's type names (and the generators `array`, `ptr`, …). */
export const WGSL_TYPE_NAME = /^(bool|f16|f32|i32|u32|vec[234][fhiu]?|mat[234]x[234][fh]?|array|atomic|ptr|sampler|sampler_comparison|texture_\w+)$/

/** WGSL's built-in functions: a value of the same name hides the function from the code around it. */
export const WGSL_BUILTIN_FNS = new Set([
    'abs', 'acos', 'acosh', 'all', 'any', 'arrayLength', 'asin', 'asinh', 'atan', 'atan2', 'atanh', 'bitcast', 'ceil',
    'clamp', 'cos', 'cosh', 'countLeadingZeros', 'countOneBits', 'countTrailingZeros', 'cross', 'degrees', 'determinant',
    'distance', 'dot', 'dot4I8Packed', 'dot4U8Packed', 'dpdx', 'dpdxCoarse', 'dpdxFine', 'dpdy', 'dpdyCoarse', 'dpdyFine',
    'exp', 'exp2', 'extractBits', 'faceForward', 'firstLeadingBit', 'firstTrailingBit', 'floor', 'fma', 'fract', 'frexp',
    'fwidth', 'fwidthCoarse', 'fwidthFine', 'insertBits', 'inverseSqrt', 'ldexp', 'length', 'log', 'log2', 'max', 'min',
    'mix', 'modf', 'normalize', 'pack2x16float', 'pack2x16snorm', 'pack2x16unorm', 'pack4x8snorm', 'pack4x8unorm', 'pow',
    'quantizeToF16', 'radians', 'reflect', 'refract', 'reverseBits', 'round', 'saturate', 'select', 'sign', 'sin', 'sinh',
    'smoothstep', 'sqrt', 'step', 'storageBarrier', 'tan', 'tanh', 'textureBarrier', 'textureDimensions', 'textureGather',
    'textureGatherCompare', 'textureLoad', 'textureNumLayers', 'textureNumLevels', 'textureNumSamples', 'textureSample',
    'textureSampleBaseClampToEdge', 'textureSampleBias', 'textureSampleCompare', 'textureSampleCompareLevel',
    'textureSampleGrad', 'textureSampleLevel', 'textureStore', 'transpose', 'trunc', 'unpack2x16float', 'unpack2x16snorm',
    'unpack2x16unorm', 'unpack4x8snorm', 'unpack4x8unorm', 'workgroupBarrier', 'workgroupUniformLoad',
])
