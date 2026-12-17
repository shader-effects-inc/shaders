import {afterEach, describe, expect, it, vi} from 'vitest'
import {defineShader, op, p, simulate, wgsl} from '@coreroot/std'
import {pass} from '@coreroot/std/inputs'
import {GRID_HELPER_NAMES} from '@coreroot/std/inputs/grid'
import {rewriteForModule} from '@coreroot/std/inputs/module'
import {BUILD_INPUT, type InputBuildContext, type InputNode} from '@coreroot/std/inputs/types'
import {replaceFreeIdentifiersInCode} from '@coreroot/std/wgslSource'

/**
 * Names in custom-component WGSL: the module rewrite reads a frame or prop name as its uniform
 * only where the code doesn't declare that name itself, and a prop whose name the code would read
 * as something else is refused when the component is defined.
 */

const slots = (...names: string[]) => names.map((name, i) => ({name, offset: i * 4, type: 'f32' as const, position: false}))

describe('module rewrite: names the code declares are its own', () => {
    it('leaves fn parameters, let/var/const locals and their uses alone', () => {
        const code = `fn h(dt: f32, seed: f32) -> f32 {
  let aspect = 2.0;
  var pointer = vec2f(0.0);
  const frame = 3.0;
  return dt * seed * aspect + pointer.x + frame;
}`
        const out = rewriteForModule(code, {propSlots: slots('seed')}, [])
        expect(out).toBe(code)
    })

    it('rewrites a name outside the block that declares it, and inside before its declaration', () => {
        const code = `fn h() -> f32 {
  let a = time;
  if (a > 0.0) { let time = 2.0; return time; }
  return time + seed;
}`
        const out = rewriteForModule(code, {propSlots: slots('seed')}, [])
        expect(out).toContain('let a = _f.time;')
        expect(out).toContain('{ let time = 2.0; return time; }')
        expect(out).toContain('return _f.time + _p.seed;')
    })

    it('keeps a wrapped grid body signature whole when a prop shares a parameter name', () => {
        const code = 'fn _cell_step(cell: vec2i, cellUV: vec2f, gridSize: vec2i) -> vec4f {\n  return vec4f(cellUV * vec2f(gridSize), dt, 1.0);\n}'
        const out = rewriteForModule(code, {propSlots: slots('gridSize', 'cellUV')}, [])
        expect(out).toBe(code.replace('dt,', '_f.dt,'))
    })

    it('leaves struct fields, helper declarations and calls alone', () => {
        const helpers = 'struct Drop { time: f32, seed: f32 }\nconst aspect = 1.5;\nfn mk(t: f32) -> Drop { return Drop(t, seed * aspect); }'
        const out = rewriteForModule(helpers, {propSlots: slots('seed'), helpers}, [])
        expect(out).toContain('struct Drop { time: f32, seed: f32 }')
        expect(out).toContain('Drop(t, _p.seed * aspect)')
        // A body using a helper const of a frame name reads the helper's const.
        expect(rewriteForModule('fn b() -> f32 { return aspect; }', {propSlots: [], helpers}, [])).toContain('return aspect;')
        // A prop named like a built-in function never turns its calls into uniform reads.
        expect(rewriteForModule('fn b() -> f32 { return length(vec2f(length)); }', {propSlots: slots('length')}, [])).toContain('return length(vec2f(_p.length));')
    })

    it('rewrites a plain body (statements) by scope too', () => {
        expect(replaceFreeIdentifiersInCode('let x = time; { let time = 1.0; let y = time; }', new Map([['time', '_f.time']])))
            .toBe('let x = _f.time; { let time = 1.0; let y = time; }')
    })

    it('gives a helper extra names for this module', () => {
        const out = rewriteForModule('fn h() -> f32 { return f32(gridSize.x); }', {propSlots: []}, [], GRID_HELPER_NAMES)
        expect(out).toContain(`f32(${GRID_HELPER_NAMES.get('gridSize')}.x)`)
    })
})

// ── A grid built against a stub device: the WGSL each step module compiles ─────────────────

function gridModules(node: InputNode, props: Record<string, unknown>, helpers: string | null): string[] {
    vi.stubGlobal('GPUShaderStage', {COMPUTE: 4, VERTEX: 1})
    vi.stubGlobal('GPUBufferUsage', {UNIFORM: 64, COPY_DST: 8})
    const codes: string[] = []
    const device = {
        pushErrorScope() {}, popErrorScope: async () => null,
        createShaderModule: ({code}: {code: string}) => {
            codes.push(code)
            return {}
        },
        createBindGroupLayout: () => ({}), createBindGroup: () => ({}), createPipelineLayout: () => ({}),
        createBuffer: () => ({destroy() {}}), createSampler: () => ({}), limits: {},
        createComputePipelineAsync: () => new Promise(() => {}),
    }
    const root = {createTexture: () => ({$usage: () => ({})})}
    const ctx = {
        name: 'field', componentName: 'Test', device, root, params: {gpu: {root}, getCpuValue: () => 0}, props, frame: {values: {}},
        lib: [], helpers, siblings: () => new Map(), source: () => null, canvas: () => ({width: 8, height: 8}),
        onCleanup() {}, onResize() {}, report() {},
    } as unknown as InputBuildContext
    node[BUILD_INPUT](ctx)
    return codes
}

afterEach(() => {
    vi.unstubAllGlobals()
})

describe('grid modules', () => {
    it('a helper a kernel calls reads gridSize by name, as the size of the grid', () => {
        const helpers = 'fn texel() -> vec2f { return 1.0 / vec2f(gridSize); }'
        const grid = simulate.grid({resolution: 16, step: [op.kernel(wgsl`return read(cell) + vec4f(texel(), 0.0, 0.0);`)]})
        const [code] = gridModules(grid, {}, helpers)
        expect(code).toContain('fn texel() -> vec2f { return 1.0 / vec2f(vec2i(textureDimensions(_out))); }')
        expect(code).toMatch(/fn _cell_\w+\(cell: vec2i, cellUV: vec2f, gridSize: vec2i\)/)
    })

    it('an op argument reads its prop even where the op body declares a local of the same name', () => {
        const grid = simulate.grid({resolution: 16, step: [op.wave({damping: p('c')})]})
        const [code] = gridModules(grid, {c: {default: 4}}, null)
        expect(code).toContain('let c = read(cell);')
        expect(code).toContain('clamp(_p.c, 0.0, 20.0)')
    })
})

// ── Prop names the code would read as something else ────────────────────────────────────────

describe('prop names a WGSL component cannot use', () => {
    const paint = (props: Record<string, unknown>, body: string) => () => defineShader({name: 'Clash', props: props as never, paint: wgsl(body)})

    it('refuses a WGSL keyword or type name', () => {
        expect(paint({type: {default: 1}}, 'return vec4f(1.0);')).toThrow(/prop 'type' is a WGSL keyword or type name/)
        expect(paint({vec3f: {default: 1}}, 'return vec4f(1.0);')).toThrow(/prop 'vec3f' is a WGSL keyword or type name/)
    })

    it('refuses a built-in function name the code calls, and allows it when the code does not', () => {
        expect(paint({mix: {default: 0.5}}, 'return vec4f(mix(0.0, 1.0, uv.x));')).toThrow(/prop 'mix' has the name of the WGSL built-in mix\(\), which the code calls/)
        expect(paint({distance: {default: 0.5}}, 'return vec4f(distance);')).not.toThrow()
    })

    it('refuses a frame built-in the code reads', () => {
        expect(paint({dt: {default: 0.5}}, 'return vec4f(dt);')).toThrow(/prop 'dt' has the name of the built-in dt, which the code reads/)
        expect(paint({idle: {default: 0.5}}, 'return vec4f(1.0);')).not.toThrow()
    })

    it('reads helpers the way the module rewrite does: fn bodies only, not module-scope const values', () => {
        const define = (helpers: string) => () => defineShader({name: 'Helped', props: {dt: {default: 0.5}} as never, helpers: wgsl(helpers), paint: wgsl`return vec4f(k());`})
        expect(define('const k0 = dt * 2.0;\nfn k() -> f32 { return 1.0; }')).not.toThrow()
        expect(define('fn k() -> f32 { return dt; }')).toThrow(/prop 'dt' has the name of the built-in dt, which the code reads/)
    })

    it('refuses a grid body parameter the code reads, only when there is a grid', () => {
        const grid = simulate.grid({resolution: 16, step: [op.kernel(wgsl`return read(cell) * f32(gridSize.x);`)]})
        expect(() => defineShader({
            name: 'GridClash', props: {gridSize: {default: 4}} as never, inputs: {grid},
            paint: wgsl`return grid(uv);`,
        })).toThrow(/prop 'gridSize' has the name of a grid and fluid body parameter/)
        expect(() => defineShader({
            name: 'NoGrid', props: {gridSize: {default: 4}} as never, inputs: {glow: pass(wgsl`return vec4f(gridSize);`)},
            paint: wgsl`return glow(uv);`,
        })).not.toThrow()
    })
})
