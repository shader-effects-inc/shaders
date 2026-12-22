import {describe, it, expect, vi} from 'vitest'
import {tgpu, d, std} from '@coreroot/gpu/kit'
import {createUniformStore} from '@coreroot/gpu/uniformStore'
import {SystemUniforms} from '@coreroot/gpu/kit/coords'
import {composeNodeTree, expr, vec4, call} from '@coreroot/gpu/composer'
import type {CompositionIR, ComposeOptions} from '@coreroot/gpu/composer'
import {Expr} from '@coreroot/gpu/contract'
import type {GpuShaderDefinition, RegistryView, RegistryNode, GpuFragmentParams, EmitContext, KitTexture} from '@coreroot/gpu/contract'
import type {NodeMetadata} from '@coreroot/types'

/**
 * A call a pass writes more than once is written once. An Expr re-emits its whole subtree at
 * every use, so two members read off one call used to put the call in the WGSL twice, and a
 * compiler that inlines before it looks for repeats then runs it twice (a ray march, a loop).
 * The serialiser writes each pass, finds the calls it repeated, and writes it again with those
 * declared once as a local, wherever nothing can have changed their value in between. GPU-free.
 */

// ── synthetic shaders ─────────────────────────────────────────────────────────────────────
function mockStoreRoot() {
    const buffer = {
        patch: vi.fn(),
        write: vi.fn(),
        destroy: vi.fn(),
        $usage: vi.fn(function (this: unknown) {
            return buffer
        }),
    }
    return {createBuffer: vi.fn(() => buffer), createBindGroup: vi.fn(() => ({}))} as never
}

const genBody = tgpu.fn([d.f32, d.vec2f], d.vec4f)((speed, uv) => {
    'use gpu'
    return d.vec4f(uv.x, uv.y, speed, 1.0)
})
const warp = tgpu.fn([d.vec2f], d.vec2f)((uv) => {
    'use gpu'
    return uv.mul(2.0)
})
const heavyBody = tgpu.fn([d.f32, d.vec2f], d.vec4f)((speed, uv) => {
    'use gpu'
    let acc = d.f32(0)
    for (let i = 0; i < 8; i++) {
        acc = acc + std.sin(uv.x * speed + acc)
    }
    return d.vec4f(acc, uv.y, speed, 1.0)
})
const filterBody = tgpu.fn([d.vec4f, d.f32], d.vec4f)((child, amount) => {
    'use gpu'
    return d.vec4f(child.rgb.mul(amount), child.a)
})

type Build = (params: GpuFragmentParams) => Expr
const layer = (name: string, fragment: Build, extra: Partial<GpuShaderDefinition> = {}): GpuShaderDefinition => ({
    name,
    props: {speed: {default: 1}} as never,
    fragment,
    ...extra,
})
const gen = ({uniforms, ctx}: GpuFragmentParams): Expr => call(genBody, 'genBody', [uniforms.speed, ctx.uv])
const Generator = layer('Generator', gen)
/** Reads two members off one call: the shape that used to write the call twice. */
const TwoMembers = layer('TwoMembers', (params) => {
    const result = gen(params)
    return vec4(result.member('rgb'), result.member('a'))
})
const Root: GpuShaderDefinition = {
    name: 'Root',
    props: {} as never,
    fragment: ({childNode}: GpuFragmentParams): Expr => childNode ?? expr('vec4f(0.0, 0.0, 0.0, 0.0)'),
}

const BBOX = ['centerX', 'centerY', 'halfWidth', 'halfHeight', 'cornerRadius', 'rotation', 'aspectRatio']
const boxFields = BBOX.map((k) => ({name: `_bbox_${k}`, initial: k.startsWith('half') ? 0.25 : k === 'aspectRatio' ? 1 : 0.5}))

interface NodeSpec {
    id: string
    def: GpuShaderDefinition
    metadata?: Partial<NodeMetadata>
    box?: boolean
    customId?: string
}

function buildRegistry(specs: NodeSpec[]): RegistryView {
    const store = createUniformStore(mockStoreRoot(), {systemSchema: SystemUniforms})
    const all: (NodeSpec & {parentId: string | null})[] = [{id: 'root', def: Root, parentId: null}, ...specs.map((s) => ({...s, parentId: 'root'}))]
    const nodes = new Map<string, RegistryNode>()
    const children: RegistryNode[] = []
    const customIdToId = new Map<string, string>()
    all.forEach((s, i) => {
        const def = s.box ? {...s.def, boundingBoxDeclaration: {aspectRatio: null} as never} : s.def
        const propFields = Object.entries(def.props).map(([name, cfg]) => ({name, initial: (cfg as {default: unknown}).default}))
        const fields = [...propFields, {name: '_opacity', initial: s.metadata?.opacity ?? 1}, ...(s.box ? boxFields : [])]
        const handles = store.defineNode(s.id, fields) as never
        const metadata = {blendMode: 'normal', opacity: undefined, renderOrder: i, ...(s.box ? {boundingBox: {}} : {}), ...s.metadata} as NodeMetadata
        const node: RegistryNode = {id: s.id, customId: s.customId, componentName: def.name, parentId: s.parentId, definition: def, metadata, handles}
        nodes.set(s.id, node)
        if (s.customId) customIdToId.set(s.customId, s.id)
        if (s.parentId) children.push(node)
    })
    store.finalize()
    return {
        rootId: 'root',
        getNode: (id) => nodes.get(id),
        getChildren: (parentId) => (parentId === 'root' ? children : []),
        resolveCustomId: (cid) => customIdToId.get(cid) ?? null,
        store,
    }
}

const compose = (specs: NodeSpec[], options: ComposeOptions = {premultiplyAlpha: true}): CompositionIR => composeNodeTree(buildRegistry(specs), options)
const bodyOf = (specs: NodeSpec[], options?: ComposeOptions): string => compose(specs, options).finalPass.body
const count = (text: string, part: string): number => text.split(part).length - 1
/** Every pass still links, with the shared locals in it. */
const resolves = (ir: CompositionIR): void => {
    for (const entry of [...ir.rttPasses.map((p) => p.fragment.entry), ir.finalPass.entry]) {
        expect(() => tgpu.resolve([entry], {names: 'strict'})).not.toThrow()
    }
}
/** Every `<name>_s<n>` is declared exactly once, before it is read. */
const sharedLocalsAreDeclaredFirst = (body: string): void => {
    for (const name of new Set(body.match(/\b\w+_s\d+\b/g) ?? [])) {
        expect(count(body, `let ${name} = `)).toBe(1)
        expect(body.indexOf(name)).toBe(body.indexOf(`let ${name} = `) + 4)
    }
}

describe('a call written more than once in a pass is declared once', () => {
    it('shares the call two members are read off', () => {
        const ir = compose([{id: 'g1', def: TwoMembers}])
        const body = ir.finalPass.body
        expect(body).toMatch(/let (genBody_s0) = genBody\(uni\.\$\.uniforms\.n_g1\.speed, uv\);/)
        expect(body).toMatch(/vec4f\(genBody_s0\.rgb, genBody_s0\.a\)/)
        expect(count(body, 'genBody(')).toBe(1)
        resolves(ir)
    })

    it('leaves a pass that repeats nothing exactly as it was', () => {
        const body = bodyOf([{id: 'g1', def: Generator}, {id: 'g2', def: Generator, metadata: {blendMode: 'multiply'}}])
        expect(body).not.toMatch(/_s\d/)
        // Two layers of one component are two calls: their uniforms differ
        expect(count(body, 'genBody(')).toBe(2)
    })

    it('writes the same body every time', () => {
        const specs = (): NodeSpec[] => [{id: 'g1', def: TwoMembers}, {id: 'g2', def: TwoMembers, metadata: {blendMode: 'screen'}}]
        expect(bodyOf(specs())).toBe(bodyOf(specs()))
    })

    it('shares the outer call, and what it calls only when something else calls that too', () => {
        const Nested = layer('Nested', ({uniforms, ctx}) => {
            const outer = call(genBody, 'genBody', [uniforms.speed, call(warp, 'warp', [ctx.uv])])
            return vec4(outer.member('rgb'), outer.member('a'))
        })
        const nested = bodyOf([{id: 'g1', def: Nested}])
        expect(nested).toMatch(/let genBody_s0 = genBody\(uni\.\$\.uniforms\.n_g1\.speed, warp\(uv\)\);/)
        expect(nested).not.toMatch(/warp_s/)

        const Both = layer('Both', ({uniforms, ctx}) => {
            const inner = call(warp, 'warp', [ctx.uv])
            const outer = call(genBody, 'genBody', [uniforms.speed, inner])
            return vec4(outer.member('rgb'), outer.member('a').mul(inner.member('x')))
        })
        const ir = compose([{id: 'g1', def: Both}])
        const both = ir.finalPass.body
        expect(both).toMatch(/let warp_s0 = warp\(uv\);\s+let genBody_s1 = genBody\(uni\.\$\.uniforms\.n_g1\.speed, warp_s0\);/)
        expect(both).toMatch(/\(genBody_s1\.a \* warp_s0\.x\)/)
        expect(count(both, 'warp(')).toBe(1)
        sharedLocalsAreDeclaredFirst(both)
        resolves(ir)
    })

    it('recognises a call again when the calls inside it have been shared', () => {
        // Each level is read through two members, so each is written `(f(…)).x` the first time
        // round and `local.x` once shared: the outer calls must still be found repeated.
        const Deep = layer('Deep', ({uniforms, ctx}) => {
            const inner = call(warp, 'warp', [ctx.uv])
            const middle = call(genBody, 'genBody', [inner.member('x'), inner.member('yx')])
            const outer = call(filterBody, 'filterBody', [middle, middle.member('a').mul(uniforms.speed)])
            return vec4(outer.member('rgb'), outer.member('a'))
        })
        const ir = compose([{id: 'g1', def: Deep}])
        const body = ir.finalPass.body
        expect(body).toMatch(/let warp_s0 = warp\(uv\);\s+let genBody_s1 = genBody\(warp_s0\.x, warp_s0\.yx\);\s+let filterBody_s2 = filterBody\(genBody_s1, \(genBody_s1\.a \* uni\.\$\.uniforms\.n_g1\.speed\)\);/)
        expect(body).toMatch(/vec4f\(filterBody_s2\.rgb, filterBody_s2\.a\)/)
        for (const fn of ['warp(', 'genBody(', 'filterBody(']) expect(count(body, fn)).toBe(1)
        sharedLocalsAreDeclaredFirst(body)
        resolves(ir)
    })

    it('counts a member read written without parentheses as the same call', () => {
        const Mixed = layer('Mixed', ({ctx}) => new Expr((emit) => {
            const wrapped = call(warp, 'warp', [ctx.uv]).member('x')._emit(emit)
            const bare = `${call(warp, 'warp', [ctx.uv])._emit(emit)}.y`
            return `vec4f(${wrapped}, ${bare}, 0.0, 1.0)`
        }))
        const body = bodyOf([{id: 'g1', def: Mixed}])
        expect(body).toMatch(/let warp_s0 = warp\(uv\);/)
        expect(body).toMatch(/vec4f\(warp_s0\.x, warp_s0\.y, 0\.0, 1\.0\)/)
    })

    it('never gives a shared local the name of something the pass links to', () => {
        // A function whose own name is the first one a shared local of `warp` would take
        const clash = tgpu.fn([d.vec2f], d.vec2f)((uv) => {
            'use gpu'
            return uv.mul(0.5)
        })
        const Clash = layer('Clash', ({ctx}) => {
            const a = call(warp, 'warp', [ctx.uv])
            return vec4(a.member('x'), a.member('y'), call(clash, 'warp_s0', [ctx.uv]).member('x'), 1)
        })
        const ir = compose([{id: 'g1', def: Clash}])
        const body = ir.finalPass.body
        expect(body).toMatch(/let warp_s1 = warp\(uv\);/)
        expect(body).toMatch(/warp_s0\(uv\)/)
        resolves(ir)
    })

    it('evaluates a mask that two layers share once', () => {
        const ir = compose([
            {id: 'g1', def: Generator},
            {id: 'm1', def: Generator, customId: 'maskLayer', metadata: {visible: false}},
            {id: 'g2', def: Generator, metadata: {mask: {source: 'maskLayer', type: 'luminance'} as never}},
            {id: 'g3', def: Generator, metadata: {mask: {source: 'maskLayer', type: 'luminance'} as never}},
        ])
        const body = ir.finalPass.body
        expect(count(body, 'genBody(uni.$.uniforms.n_m1.speed, uv)')).toBe(1)
        expect(count(body, 'mask_luminance(')).toBe(2)
        sharedLocalsAreDeclaredFirst(body)
        resolves(ir)
    })

    it('still lists every uniform and texture the pass reads', () => {
        const ir = compose([{id: 'g1', def: TwoMembers}, {id: 'g2', def: TwoMembers, metadata: {blendMode: 'screen'}}])
        expect(ir.finalPass.uniformReads).toEqual(expect.arrayContaining(['n_g1', 'n_g2']))
        expect(count(ir.finalPass.body, 'genBody(')).toBe(2)
    })
})

describe('a texture read written more than once is one read', () => {
    const Sampler = (read: 'sample' | 'sampleLevel'): GpuShaderDefinition => ({
        name: 'Sampler',
        requiresRTT: true,
        requiresChild: true,
        props: {amount: {default: 0.5}} as never,
        fragment: (params: GpuFragmentParams): Expr => {
            const tex = params.convertToTexture(params.childNode ?? vec4(0, 0, 0, 0))
            const here = tex[read](params.ctx.uv)
            const there = tex[read](call(warp, 'warp', [params.ctx.uv]))
            // Two members off each read; the offset one is read through its members only
            return vec4(here.member('rgb').mul(there.member('r')), here.member('a').mul(there.member('a')))
        },
    })

    it('shares an implicit-LOD read', () => {
        const ir = compose([{id: 'g1', def: Generator}, {id: 's1', def: Sampler('sample')}])
        const body = ir.finalPass.body
        expect(body).toMatch(/let tap_s0 = textureSample\(tex\.\$\.rtt_0, samp\.\$\.linearClamp, uv\);/)
        expect(body).toMatch(/let tap_s1 = textureSample\(tex\.\$\.rtt_0, samp\.\$\.linearClamp, warp\(uv\)\);/)
        expect(count(body, 'textureSample(')).toBe(2)
        // Each read names the texture once: that is what the pass's bindings are built from
        expect(count(body, 'tex.$.rtt_0')).toBe(2)
        sharedLocalsAreDeclaredFirst(body)
        resolves(ir)
    })

    it('shares an explicit-LOD read', () => {
        const body = bodyOf([{id: 'g1', def: Generator}, {id: 's1', def: Sampler('sampleLevel')}])
        expect(count(body, 'textureSampleLevel(')).toBe(2)
        expect(body).toMatch(/let tap_s0 = textureSampleLevel\(tex\.\$\.rtt_0, samp\.\$\.linearClamp, uv, 0\.0\);/)
    })

    it('leaves a read written once where it was', () => {
        const Once: GpuShaderDefinition = {
            name: 'Once',
            requiresRTT: true,
            requiresChild: true,
            props: {} as never,
            fragment: (params: GpuFragmentParams): Expr => params.convertToTexture(params.childNode ?? vec4(0, 0, 0, 0)).sample(params.ctx.uv),
        }
        const body = bodyOf([{id: 'g1', def: Generator}, {id: 's1', def: Once}])
        expect(body).not.toMatch(/_s\d/)
        expect(count(body, 'textureSample(')).toBe(1)
    })
})

describe('a shared call stays inside the block it was written in', () => {
    const Heavy = layer('Heavy', ({uniforms, ctx}) => {
        const warped = call(warp, 'warp', [ctx.uv])
        const result = call(heavyBody, 'heavyBody', [uniforms.speed, warped])
        return vec4(result.member('rgb'), result.member('a').mul(warped.member('x')))
    })
    const Warped = layer('Warped', ({uniforms, ctx}) => call(genBody, 'genBody', [uniforms.speed, call(warp, 'warp', [ctx.uv])]))

    it('declares it inside a branch when the branch is where it is first written', () => {
        // The boxed layer is drawn in a branch on its clip mask; the layer after it calls warp(uv) too
        const ir = compose([{id: 'g1', def: Generator}, {id: 'g2', def: Heavy, box: true}, {id: 'g3', def: Warped, metadata: {blendMode: 'screen'}}])
        const body = ir.finalPass.body
        const open = body.indexOf('if (clip_')
        const close = body.indexOf('\n  }', open)
        expect(open).toBeGreaterThan(0)
        const inside = body.slice(open, close)
        const after = body.slice(close)
        // The branch has its own local; nothing after its closing brace names it
        const local = inside.match(/let (warp_s\d+) = warp\(uv\);/)![1]
        expect(after).not.toMatch(new RegExp(`\\b${local}\\b`))
        expect(after).toMatch(/warp\(uv\)/)
        resolves(ir)
    })

    it('reads the outer local inside a branch written after it', () => {
        const ir = compose([{id: 'g1', def: Heavy}, {id: 'g2', def: Heavy, box: true, metadata: {blendMode: 'screen'}}])
        const body = ir.finalPass.body
        expect(count(body, 'warp(uv)')).toBe(1)
        const open = body.indexOf('if (clip_')
        expect(body.indexOf('let warp_s0 = warp(uv);')).toBeLessThan(open)
        expect(body.slice(open)).toMatch(/heavyBody\(uni\.\$\.uniforms\.n_g2\.speed, warp_s0\)/)
        resolves(ir)
    })

    it('keeps what only a faded-out layer samples behind its gate', () => {
        const BlurLike: GpuShaderDefinition = {
            name: 'BlurLike',
            requiresRTT: true,
            requiresChild: true,
            props: {amount: {default: 0.5}} as never,
            compute: (params: GpuFragmentParams) => {
                const input = params.convertToTexture(params.childNode ?? vec4(0, 0, 0, 0))
                const blurred = params.registerComputeTexture({props: {format: 'rgba16float'}} as never)
                return {outputs: {blurred}, getComputeNodes: () => null, bindInputs: (resolve) => void resolve(input.key), pure: true}
            },
            fragment: ({uniforms, ctx, computeOutputs}: GpuFragmentParams): Expr => {
                const read = call(filterBody, 'filterBody', [(computeOutputs!.blurred as KitTexture).sample(ctx.uv), uniforms.amount])
                return vec4(read.member('rgb'), read.member('a'))
            },
        }
        const ir = compose(
            [{id: 'g1', def: Generator}, {id: 'b1', def: BlurLike, metadata: {opacity: 0.5}}],
            {premultiplyAlpha: true, fades: (id) => id === 'b1'},
        )
        const body = ir.finalPass.body
        const open = body.indexOf('if (uni.$.uniforms.n_b1._opacity != 0.0)')
        expect(open).toBeGreaterThan(0)
        expect(body.indexOf('tex.$.compute_0')).toBeGreaterThan(open)
        expect(count(body, 'tex.$.compute_0')).toBe(1)
        expect(ir.finalPass.gatedReads).toEqual({compute_0: 'b1'})
        resolves(ir)
    })
})

describe('a call is only shared when nothing can change its value', () => {
    const twice = (emit: (ctx: EmitContext) => string): GpuShaderDefinition => layer('Raw', () => new Expr(emit))
    const warpOf = (name: string): Expr => call(warp, 'warp', [expr(name)])

    it('writes it inline when it reads a variable that is assigned in between', () => {
        const body = bodyOf([{id: 'g1', def: twice((ctx) => {
            const at = ctx.freshLocal('at')
            ctx.statement(`var ${at} = uv;`)
            const first = warpOf(at)._emit(ctx)
            ctx.statement(`${at} = ${first};`)
            return `vec4f(${warpOf(at)._emit(ctx)}, 0.0, 1.0)`
        })}])
        expect(count(body, 'warp(at_0)')).toBe(2)
        expect(body).not.toMatch(/_s\d/)
    })

    it('shares it once that variable is settled', () => {
        const body = bodyOf([{id: 'g1', def: twice((ctx) => {
            const at = ctx.freshLocal('at')
            ctx.statement(`var ${at} = uv;`)
            ctx.statement(`${at} = ${at} * 2.0;`)
            ctx.freeze?.(at)
            return `vec4f(${warpOf(at)._emit(ctx)} + ${warpOf(at)._emit(ctx)}, 0.0, 1.0)`
        })}])
        expect(count(body, 'warp(at_0)')).toBe(1)
        expect(body).toMatch(/vec4f\(warp_s0 \+ warp_s0, 0\.0, 1\.0\)/)
    })

    it('shares it when it reads a local declared with let', () => {
        const body = bodyOf([{id: 'g1', def: twice((ctx) => {
            const at = ctx.freshLocal('at')
            ctx.statement(`let ${at} = uv * 2.0;`)
            return `vec4f(${warpOf(at)._emit(ctx)} + ${warpOf(at)._emit(ctx)}, 0.0, 1.0)`
        })}])
        expect(count(body, 'warp(at_0)')).toBe(1)
    })

    it('writes it inline inside a block opened by hand, and shares it again after the block closes', () => {
        const body = bodyOf([{id: 'g1', def: twice((ctx) => {
            const out = ctx.freshLocal('out')
            ctx.statement(`var ${out} = vec2f(0.0);`)
            ctx.statement(`if (uv.x > 0.5) {`)
            ctx.statement(`${out} = ${warpOf('uv')._emit(ctx)} + ${warpOf('uv')._emit(ctx)};`)
            ctx.statement(`}`)
            return `vec4f(${out} + ${warpOf('uv')._emit(ctx)} + ${warpOf('uv')._emit(ctx)}, 0.0, 1.0)`
        })}])
        // A local declared in there would end at the brace, with the memo none the wiser
        expect(body).toMatch(/if \(uv\.x > 0\.5\) \{\s+out_0 = warp\(uv\) \+ warp\(uv\);\s+\}\s+let warp_s0 = warp\(uv\);/)
        expect(body).toMatch(/vec4f\(out_0 \+ warp_s0 \+ warp_s0, 0\.0, 1\.0\)/)
    })

    it('does not count a local declared inside a block opened by hand as settled outside it', () => {
        const body = bodyOf([{id: 'g1', def: twice((ctx) => {
            ctx.statement(`if (uv.x > 0.5) {`)
            ctx.statement(`let inner = uv * 2.0;`)
            ctx.statement(`}`)
            ctx.statement(`var inner = uv;`)
            const first = warpOf('inner')._emit(ctx)
            ctx.statement(`inner = ${first};`)
            return `vec4f(${warpOf('inner')._emit(ctx)}, 0.0, 1.0)`
        })}])
        expect(count(body, 'warp(inner)')).toBe(2)
    })

    it('writes it inline in a loop body written through its own context', () => {
        // How std's list loops emit: the body's statements go into the loop, not the pass
        const body = bodyOf([{id: 'g1', def: twice((ctx) => {
            const inLoop: EmitContext = {
                external: (v, h) => ctx.external(v, h),
                statement: () => {},
                freshLocal: (h) => ctx.freshLocal(h),
                memo: (k, f) => ctx.memo(k, f),
            }
            const term = `${warpOf('uv')._emit(inLoop)} + ${warpOf('uv')._emit(inLoop)}`
            ctx.statement(`var sum = vec2f(0.0);`)
            ctx.statement(`for (var i = 0u; i < 4u; i++) {\n  sum += ${term};\n}`)
            return `vec4f(sum, 0.0, 1.0)`
        })}])
        expect(count(body, 'warp(uv)')).toBe(2)
        expect(body).not.toMatch(/_s\d/)
    })

    it('never shares a call that takes a pointer', () => {
        const body = bodyOf([{id: 'g1', def: twice((ctx) => `vec4f(${warpOf('&uv')._emit(ctx)} + ${warpOf('&uv')._emit(ctx)}, 0.0, 1.0)`)}])
        expect(count(body, 'warp(&uv)')).toBe(2)
    })

    it('does not mistake a longer name, or a method, for the call', () => {
        const longer = tgpu.fn([d.vec2f], d.vec2f)((uv) => {
            'use gpu'
            return uv.mul(3.0)
        })
        const body = bodyOf([{id: 'g1', def: twice((ctx) => {
            // `warp(uv)` is written once; `prewarp(uv)` only ends in the same letters
            const other = call(longer, 'prewarp', [expr('uv')])._emit(ctx)
            return `vec4f(${warpOf('uv')._emit(ctx)} + ${other}, 0.0, 1.0)`
        })}])
        expect(body).not.toMatch(/_s\d/)
        expect(body).toMatch(/vec4f\(warp\(uv\) \+ prewarp\(uv\), 0\.0, 1\.0\)/)
    })
})
