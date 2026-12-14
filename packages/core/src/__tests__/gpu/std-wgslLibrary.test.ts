import {describe, expect, it} from 'vitest'
import tgpu from 'typegpu'
import {inlineConsts, libFn, libSource, linkLibFns, orderFns} from '@coreroot/std/wgslLibrary'
import {appendCallArgs, blankComments, identifiersIn, parseWgslDecls, replaceIdentifier, schemaForWgslType, structSchemas, topLevelLocalsIn} from '@coreroot/std/wgslSource'
import {simulate, op} from '@coreroot/std'
import {sampleSum} from '@coreroot/std/lists'

const hash = libFn({
    name: 'testHash',
    family: 'test',
    signature: 'testHash(p: vec2f) -> f32',
    doc: 'A hash.',
    code: `
        const K: f32 = 43758.5453;
        fn testHash(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(12.9898, 78.233))) * K); }
    `,
})

const cell = libFn({
    name: 'testCell',
    family: 'test',
    signature: 'testCell(p: vec2f) -> TestCell',
    doc: 'A cell.',
    deps: [hash],
    code: `
        struct TestCell { id: vec2f, value: f32 }
        fn _testCell_floor(p: vec2f) -> vec2f { return floor(p); }
        fn testCell(p: vec2f) -> TestCell {
            let id = _testCell_floor(p);
            return TestCell(id, testHash(id));
        }
    `,
})

describe('wgsl source reader', () => {
    it('reads structs, fns and consts with their types', () => {
        const decls = parseWgslDecls(`
            // a comment { with braces }
            struct A { x: f32, y: array<vec2f, 4>, }
            const N = 3;
            fn f(a: A, @builtin(position) p: vec4f) -> vec3<f32> { if (true) { return vec3f(0.0); } return vec3f(1.0); }
            fn g() { }
        `)
        expect(decls.structs.map((s) => s.name)).toEqual(['A'])
        expect(decls.structs[0].fields).toEqual([{name: 'x', type: 'f32'}, {name: 'y', type: 'array<vec2f, 4>'}])
        expect(decls.consts).toEqual([expect.objectContaining({name: 'N', value: '3'})])
        expect(decls.fns.map((f) => [f.name, f.ret])).toEqual([['f', 'vec3<f32>'], ['g', null]])
        expect(decls.fns[0].params).toEqual([{name: 'a', type: 'A'}, {name: 'p', type: 'vec4f'}])
    })

    it('refuses statements at module scope with a line number', () => {
        expect(() => parseWgslDecls('fn a() {}\nlet x = 1;')).toThrow(/line 2/)
    })

    it('builds schemas for nested structs declared in any order', () => {
        const decls = parseWgslDecls('struct Outer { inner: Inner } struct Inner { v: vec2f }')
        const schemas = structSchemas(decls.structs)
        expect(schemas.has('Outer')).toBe(true)
        expect(() => schemaForWgslType('texture_2d<f32>')).toThrow(/cannot be passed/)
    })
})

describe('wgsl library linking', () => {
    it('pastes dependency-closed source in order for compute modules', () => {
        const src = libSource([cell])
        expect(src.indexOf('fn testHash')).toBeLessThan(src.indexOf('fn testCell'))
    })

    it('links a library fn, its private helper, its dep and its struct into one resolvable fn', () => {
        const externals = linkLibFns([cell])
        expect(Object.keys(externals).sort()).toEqual(['TestCell', 'testCell'])
        const wgsl = tgpu.resolve([externals.testCell as never], {names: 'strict'})
        expect(wgsl).toContain('struct TestCell')
        expect(wgsl).toMatch(/fn testCell/)
        expect(wgsl).toContain('43758.5453') // the module const is inlined into the body
        expect(wgsl).toMatch(/fn _testCell_floor/)
    })

    it('rejects a private helper without the owner prefix', () => {
        expect(() => libFn({name: 'x', family: 't', signature: '', doc: '', code: 'fn x() {} fn helper() {}'})).toThrow(/_x_/)
    })
})

describe('wgsl source reader edge cases', () => {
    it('reads nested block comments as one comment, offsets kept', () => {
        const src = '/* outer /* inner */ ignored */ fn f() -> f32 { return 1.0; } // a /* here opens nothing\nconst K = 2.0;'
        expect(blankComments(src).length).toBe(src.length)
        const decls = parseWgslDecls(src)
        expect(decls.fns.map((f) => f.name)).toEqual(['f'])
        expect(decls.consts.map((c) => c.name)).toEqual(['K'])
    })

    it('inserts trailing arguments into nested calls, ignoring parens in comments', () => {
        expect(appendCallArgs('f(f(1))', 'f', ['ctx'])).toBe('f(f(1, ctx), ctx)')
        expect(appendCallArgs('f(/* ) */ 2)', 'f', ['ctx'])).toBe('f(/* ) */ 2, ctx)')
        expect(appendCallArgs('f(1,)', 'f', ['ctx'])).toBe('f(1, ctx)')
        expect(appendCallArgs('f()', 'f', ['ctx'])).toBe('f(ctx)')
        expect(appendCallArgs('g(f())', 'f', ['a', 'b'])).toBe('g(f(a, b))')
    })

    it('excludes member names even with whitespace before the dot', () => {
        expect(identifiersIn('return value . K;').has('K')).toBe(false)
        expect(replaceIdentifier('return value . K + K;', 'K', '1.0')).toBe('return value . K + 1.0;')
    })

    it('reads scalar names from the scalar table only, and signed array lengths', () => {
        const structs = structSchemas(parseWgslDecls('struct toString { v: f32 }').structs)
        expect(schemaForWgslType('toString', structs)).toBe(structs.get('toString'))
        expect(() => schemaForWgslType('toString')).toThrow(/cannot be passed/)
        expect(() => schemaForWgslType('array<f32, 4i>')).not.toThrow()
        expect(() => schemaForWgslType('array<f32, 4u>')).not.toThrow()
        expect(() => schemaForWgslType('array<f32, 0x4>')).not.toThrow()
    })

    it('ignores declarations in a for header when listing top-level locals', () => {
        expect([...topLevelLocalsIn('let a = 1.0; for (var time = 0; time < 3; time++) { let b = 2.0; }')]).toEqual(['a'])
    })

    it('keeps parameters and locals that shadow a module const', () => {
        const consts = [{name: 'K', value: '1.0'}]
        expect(inlineConsts('{ return K; }', consts, ['K'])).toBe('{ return K; }')
        expect(inlineConsts('{ let a = K; { let K = 3.0; return a + K; } }', consts)).toBe('{ let a = (1.0); { let K = 3.0; return a + K; } }')
    })

    it('orders functions by their calls, not every identifier they mention', () => {
        const decls = parseWgslDecls('fn value(_value_aux: f32) -> f32 { return _value_aux; } fn _value_aux(value: f32) -> f32 { return value; }')
        expect(() => orderFns(decls.fns)).not.toThrow()
        const loop = parseWgslDecls('fn a() -> f32 { return b(); } fn b() -> f32 { return a(); }')
        expect(() => orderFns(loop.fns)).toThrow(/calls itself/)
    })
})

describe('wgsl library linking edge cases', () => {
    it('emits each declaration once in a compute module, and refuses conflicting ones', () => {
        const a = libFn({name: 'twinA', family: 'test', signature: 'twinA() -> f32', doc: 'A twin.', code: 'fn twinA() -> f32 { return 1.0; }'})
        const b = libFn({name: 'twinA', family: 'test', signature: 'twinA() -> f32', doc: 'A twin.', code: 'fn twinA() -> f32 { return 1.0; }'})
        expect(libSource([a, b]).match(/fn twinA/g)).toHaveLength(1)
        const c = libFn({name: 'twinA', family: 'test', signature: 'twinA() -> f32', doc: 'A twin.', code: 'fn twinA() -> f32 { return 2.0; }'})
        expect(() => libSource([a, c])).toThrow(/both declare 'twinA' differently/)
    })

    it('does not reserve names for a unit that failed to link', () => {
        const bad = libFn({name: 'lookupX', family: 'test', signature: 'lookupX(t) -> f32', doc: 'Bad signature.', code: 'fn lookupX(t: texture_2d<f32>) -> f32 { return 0.0; }'})
        expect(() => linkLibFns([bad])).toThrow(/cannot be passed/)
        const good = libFn({name: 'lookupX', family: 'test', signature: 'lookupX(p) -> f32', doc: 'Good signature.', code: 'fn lookupX(p: vec2f) -> f32 { return p.x; }'})
        expect(() => linkLibFns([good])).not.toThrow()
    })

    it('sampleSum and op.kernel refuse counts WGSL cannot hold', () => {
        const body = () => ({s: undefined as never})
        expect(() => sampleSum({count: Number.NaN, sums: {s: 'f32'}}, body)).toThrow(/finite number of samples/)
        expect(() => sampleSum({count: 4294967296, sums: {s: 'f32'}}, body)).toThrow(/finite number of samples/)
        expect(() => sampleSum({count: 8, sums: {s: 'f32'}}, body)).not.toThrow()
        expect(() => op.kernel('return read(cell);', {iterations: Number.NaN})).toThrow(/finite/)
    })

    it('a simulation refuses an inherited name as a derived output', () => {
        const waves = simulate.grid({resolution: 8, history: 2, step: [op.wave({damping: 1})]})
        expect(() => waves.output('toString')).toThrow(/no derived output/)
    })
})
