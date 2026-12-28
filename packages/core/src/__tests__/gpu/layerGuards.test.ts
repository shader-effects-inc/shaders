import {describe, it, expect, vi, beforeEach} from 'vitest'
import {tgpu, d, std} from '@coreroot/gpu/kit'
import {createUniformStore} from '@coreroot/gpu/uniformStore'
import {SystemUniforms} from '@coreroot/gpu/kit/coords'
import {composeNodeTree, collectStructuralHashInputs, expr, vec4, call, SHARED_SAMPLER_LAYOUT} from '@coreroot/gpu/composer'
import type {CompositionIR, ComposeOptions, FragmentSpec} from '@coreroot/gpu/composer'
import {structuralHash} from '@coreroot/gpu/pipelineCache'
import {createPassManager, type FrameChangeSource} from '@coreroot/gpu/passManager'
import {shaderRendererGPU} from '@coreroot/gpu/index'
import type {GpuShaderDefinition, RegistryView, RegistryNode, GpuFragmentParams, Expr, KitTexture} from '@coreroot/gpu/contract'
import type {NodeMetadata} from '@coreroot/types'

/**
 * Work that cannot show is not done: a layer clipped to a box or cut by a mask is computed only
 * where it shows (a branch on its coverage), a layer that rests at zero opacity is not computed
 * at all (a branch on its opacity), and the passes only such a branch samples stop with it (a
 * faded-out blur's). Three parts: what the composer emits, what the pass manager stops, and
 * which layers the renderer counts as fading. GPU-free.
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
// A loop: heavy whatever its size
const heavyBody = tgpu.fn([d.f32, d.vec2f], d.vec4f)((speed, uv) => {
    'use gpu'
    let acc = d.f32(0)
    for (let i = 0; i < 8; i++) {
        acc = acc + std.sin(uv.x * speed + acc)
    }
    return d.vec4f(acc, uv.y, speed, 1.0)
})
// A screen-space derivative: not allowed inside a per-pixel branch
const edgeBody = tgpu.fn([d.f32, d.vec2f], d.vec4f)((speed, uv) => {
    'use gpu'
    const w = std.fwidth(uv.x)
    return d.vec4f(uv.x, w, speed, 1.0)
})
const filterBody = tgpu.fn([d.vec4f, d.f32], d.vec4f)((child, amount) => {
    'use gpu'
    return d.vec4f(child.rgb.mul(amount), child.a)
})
const heavyFilterBody = tgpu.fn([d.vec4f, d.f32], d.vec4f)((child, amount) => {
    'use gpu'
    let acc = d.f32(0)
    for (let i = 0; i < 8; i++) {
        acc = acc + std.sin(child.r * amount + acc)
    }
    return d.vec4f(child.rgb.mul(acc), child.a)
})

const generator = (name: string, body: unknown): GpuShaderDefinition => ({
    name,
    props: {speed: {default: 1}} as never,
    fragment: ({uniforms, ctx}: GpuFragmentParams): Expr => call(body as never, name, [uniforms.speed, ctx.uv]),
})
const Generator = generator('genBody', genBody)
const HeavyGen = generator('heavyBody', heavyBody)
const EdgeGen = generator('edgeBody', edgeBody)
const HeavyEdgeGen: GpuShaderDefinition = {
    name: 'HeavyEdge',
    props: {speed: {default: 1}} as never,
    fragment: ({uniforms, ctx}: GpuFragmentParams): Expr =>
        call(heavyBody, 'heavyBody', [call(edgeBody, 'edgeBody', [uniforms.speed, ctx.uv]).member('y'), ctx.uv]),
}
const rttFilter = (name: string, body: unknown): GpuShaderDefinition => ({
    name,
    requiresRTT: true,
    requiresChild: true,
    props: {amount: {default: 0.5}} as never,
    fragment: ({uniforms, childNode, ctx, convertToTexture}: GpuFragmentParams): Expr =>
        call(body as never, name, [convertToTexture(childNode ?? vec4(0, 0, 0, 0)).sample(ctx.uv), uniforms.amount]),
})
const Filter = rttFilter('filterBody', filterBody)
const HeavyFilter = rttFilter('heavyFilterBody', heavyFilterBody)
/** A blur's shape: a pure compute reads the child's RTT, the fragment samples what it wrote. */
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
    fragment: ({uniforms, ctx, computeOutputs}: GpuFragmentParams): Expr =>
        call(filterBody, 'filterBody', [(computeOutputs!.blurred as KitTexture).sample(ctx.uv), uniforms.amount]),
}
const Root: GpuShaderDefinition = {
    name: 'Root',
    props: {} as never,
    fragment: ({childNode}: GpuFragmentParams): Expr => childNode ?? expr('vec4f(0.0, 0.0, 0.0, 0.0)'),
}

const BBOX = ['centerX', 'centerY', 'halfWidth', 'halfHeight', 'cornerRadius', 'rotation', 'aspectRatio']
const boxFields = BBOX.map((k) => ({name: `_bbox_${k}`, initial: k.startsWith('half') ? 0.25 : k === 'aspectRatio' ? 1 : 0.5}))
const boxed = (def: GpuShaderDefinition): GpuShaderDefinition => ({...def, boundingBoxDeclaration: {aspectRatio: null} as never})

interface NodeSpec {
    id: string
    def: GpuShaderDefinition
    parentId?: string | null
    metadata?: Partial<NodeMetadata>
    box?: boolean
    customId?: string
}

function buildRegistry(specs: NodeSpec[]): RegistryView {
    const store = createUniformStore(mockStoreRoot(), {systemSchema: SystemUniforms})
    const all: NodeSpec[] = [{id: 'root', def: Root, parentId: null}, ...specs]
    const nodes = new Map<string, RegistryNode>()
    const childrenByParent = new Map<string, RegistryNode[]>()
    const customIdToId = new Map<string, string>()
    all.forEach((s, i) => {
        const def = s.box ? boxed(s.def) : s.def
        const propFields = Object.entries(def.props).map(([name, cfg]) => ({name, initial: (cfg as {default: unknown}).default}))
        const fields = [...propFields, {name: '_opacity', initial: s.metadata?.opacity ?? 1}, ...(s.box ? boxFields : [])]
        const handles = store.defineNode(s.id, fields) as never
        const parentId = s.parentId === undefined ? 'root' : s.parentId
        const metadata = {blendMode: 'normal', opacity: undefined, renderOrder: i, ...(s.box ? {boundingBox: {}} : {}), ...s.metadata} as NodeMetadata
        const node: RegistryNode = {id: s.id, customId: s.customId, componentName: def.name, parentId, definition: def, metadata, handles}
        nodes.set(s.id, node)
        if (s.customId) customIdToId.set(s.customId, s.id)
        if (parentId) childrenByParent.set(parentId, [...(childrenByParent.get(parentId) ?? []), node])
    })
    store.finalize()
    return {
        rootId: 'root',
        getNode: (id) => nodes.get(id),
        getChildren: (parentId) => childrenByParent.get(parentId) ?? [],
        resolveCustomId: (cid) => customIdToId.get(cid) ?? null,
        store,
    }
}

const FRAME: ComposeOptions = {premultiplyAlpha: true}
const compose = (specs: NodeSpec[], options: ComposeOptions = FRAME): CompositionIR => composeNodeTree(buildRegistry(specs), options)
const fading = (...ids: string[]): ComposeOptions => ({...FRAME, fades: (id) => ids.includes(id)})
/** The whole pass still links (the glue is real WGSL, callees included). */
const resolves = (ir: CompositionIR): void => {
    for (const entry of [...ir.rttPasses.map((p) => p.fragment.entry), ir.finalPass.entry]) {
        expect(() => tgpu.resolve([entry], {names: 'strict'})).not.toThrow()
    }
}

// ═══════════════════════════════════════════════════════════════════════════════════════
// The composer: where a layer is put inside a branch
// ═══════════════════════════════════════════════════════════════════════════════════════
describe('composer: a boxed or masked layer is only computed where it shows', () => {
    it('branches a boxed overlay on its clip mask, and reads the mask once', () => {
        const ir = compose([{id: 'g1', def: Generator}, {id: 'g2', def: Generator, box: true}])
        const body = ir.finalPass.body
        expect(body).toMatch(/let (clip_\d+) = bboxClipMask\(/)
        const clip = body.match(/let (clip_\d+) = bboxClipMask\(/)![1]
        expect(body).toMatch(new RegExp(`var (boxed_\\d+) = vec4f\\(0\\.0, 0\\.0, 0\\.0, 0\\.0\\);\\s+if \\(${clip} > 0\\.0\\) \\{\\s+boxed_\\d+ = genBody\\(uni\\.\\$\\.uniforms\\.n_g2\\.speed, uv\\);`))
        expect(body.match(/bboxClipMask\(/g)!.length).toBe(1)
        // Outside the box the layer is transparent black, and its alpha is still cut by the mask
        expect(body).toMatch(new RegExp(`vec4f\\(boxed_\\d+\\.rgb, \\(boxed_\\d+\\.a \\* ${clip}\\)\\)`))
        resolves(ir)
    })

    it('leaves a layer that takes a screen-space derivative unbranched', () => {
        const ir = compose([{id: 'g1', def: Generator}, {id: 'g2', def: EdgeGen, box: true}])
        expect(ir.finalPass.body).toMatch(/let boxed_\d+ = edgeBody\(/)
        expect(ir.finalPass.body).not.toMatch(/if \(/)
        resolves(ir)
    })

    it('branches the bottom layer only when nothing reads its colour under transparency', () => {
        // Alone under the root: the frame's tail multiplies colour by alpha
        expect(compose([{id: 'g1', def: Generator, box: true}]).finalPass.body).toMatch(/if \(clip_\d+ > 0\.0\)/)
        // Plainly blended over: the base's colour counts by its alpha
        expect(compose([{id: 'g1', def: Generator, box: true}, {id: 'g2', def: Generator}]).finalPass.body).toMatch(/if \(clip_\d+ > 0\.0\)/)
        // Without the premultiplying tail the colour is handed on as it is
        expect(compose([{id: 'g1', def: Generator, box: true}], {}).finalPass.body).not.toMatch(/if \(/)
        // A blend mode that reads the base's colour whatever its alpha
        expect(compose([{id: 'g1', def: Generator, box: true}, {id: 'g2', def: Generator, metadata: {blendMode: 'multiply'}}]).finalPass.body).not.toMatch(/if \(/)
        // A filter consumes it next
        expect(compose([{id: 'g1', def: Generator, box: true}, {id: 'f1', def: Filter}]).rttPasses[0].fragment.body).not.toMatch(/if \(/)
    })

    it('branches a layer behind an alpha mask on the mask, and no other mask type', () => {
        const masked = (type: string): string => compose([
            {id: 'g1', def: Generator},
            {id: 'm1', def: Generator, customId: 'maskLayer', metadata: {visible: false}},
            {id: 'g2', def: Generator, metadata: {mask: {source: 'maskLayer', type} as never}},
        ]).finalPass.body
        expect(masked('alpha')).toMatch(/let (mask_\d+) = genBody\(uni\.\$\.uniforms\.n_m1\.speed, uv\);\s+var masked_\d+ = vec4f\(0\.0, 0\.0, 0\.0, 0\.0\);\s+if \(mask_\d+\.a != 0\.0\) \{/)
        expect(masked('alphaInverted')).toMatch(/if \(mask_\d+\.a != 1\.0\) \{/)
        expect(masked('luminance')).not.toMatch(/if \(/)
    })

    it('branches a boxed filter only when it is heavy, and samples its child at level 0 in there', () => {
        const light = compose([{id: 'g1', def: Generator}, {id: 'f1', def: Filter, box: true}])
        expect(light.finalPass.body).toMatch(/let windowed_\d+ = mix\(/)
        expect(light.finalPass.body).not.toMatch(/if \(/)
        expect(light.finalPass.body).toMatch(/textureSample\(tex\.\$\.rtt_0/)

        const heavy = compose([{id: 'g1', def: Generator}, {id: 'f1', def: HeavyFilter, box: true}])
        const body = heavy.finalPass.body
        expect(body).toMatch(/var windowed_\d+ = vec4f\(0\.0, 0\.0, 0\.0, 0\.0\);\s+if \(clip_\d+ > 0\.0\) \{/)
        // An implicit-LOD sample is not allowed in a per-pixel branch; an RTT has one mip level
        expect(body).toMatch(/textureSampleLevel\(tex\.\$\.rtt_0, samp\.\$\.linearClamp, uv, 0\.0\)/)
        expect(body).not.toMatch(/textureSample\(/)
        // The layers beneath are read inside the window and outside it: one evaluation
        expect(body.match(/genBody\(/g)!.length).toBe(1)
        expect(body).toMatch(/let beneath_\d+ = genBody\(/)
        resolves(heavy)
    })

    it('still lists every uniform a branched pass reads', () => {
        const ir = compose([{id: 'g1', def: Generator}, {id: 'g2', def: HeavyGen, box: true}])
        expect(ir.finalPass.uniformReads).toEqual(expect.arrayContaining(['n_g1', 'n_g2']))
    })
})

describe('composer: a layer that fades is not computed at zero opacity', () => {
    const overlay = (def: GpuShaderDefinition, opacity: number | undefined, options: ComposeOptions): CompositionIR =>
        compose([{id: 'g1', def: Generator}, {id: 'g2', def, metadata: {opacity}}], options)

    it('branches a heavy fading layer on its opacity uniform', () => {
        const ir = overlay(HeavyGen, 0.5, fading('g2'))
        expect(ir.finalPass.body).toMatch(/var (faded_\d+) = vec4f\(0\.0, 0\.0, 0\.0, 0\.0\);\s+if \(uni\.\$\.uniforms\.n_g2\._opacity != 0\.0\) \{\s+faded_\d+ = heavyBody\(/)
        // Whatever blends it in still weighs it by that opacity
        expect(ir.finalPass.body).toMatch(/blend_normal\(genBody\(uni\.\$\.uniforms\.n_g1\.speed, uv\), faded_\d+, uni\.\$\.uniforms\.n_g2\._opacity\)/)
        resolves(ir)
    })

    it('leaves alone a layer not known to fade, one at full opacity, and a light one', () => {
        expect(overlay(HeavyGen, 0.5, FRAME).finalPass.body).not.toMatch(/if \(/)
        expect(overlay(HeavyGen, 0.5, fading('g1')).finalPass.body).not.toMatch(/if \(/)
        expect(overlay(HeavyGen, 1, fading('g2')).finalPass.body).not.toMatch(/if \(/)
        expect(overlay(HeavyGen, undefined, fading('g2')).finalPass.body).not.toMatch(/if \(/)
        // The branch costs more than a light layer saves
        expect(overlay(Generator, 0.5, fading('g2')).finalPass.body).not.toMatch(/if \(/)
    })

    it('keeps derivatives inside the branch: its condition is the same for every pixel', () => {
        const ir = overlay(HeavyEdgeGen, 0.5, fading('g2'))
        expect(ir.finalPass.body).toMatch(/if \(uni\.\$\.uniforms\.n_g2\._opacity != 0\.0\) \{\s+faded_\d+ = heavyBody\(\(edgeBody\(/)
        resolves(ir)
    })

    it('branches the first child when it is blended over the base', () => {
        const ir = compose([{id: 'g1', def: HeavyGen, metadata: {opacity: 0.5}}], fading('g1'))
        expect(ir.finalPass.body).toMatch(/if \(uni\.\$\.uniforms\.n_g1\._opacity != 0\.0\) \{/)
    })

    it('branches a fading filter that samples a compute, however light, and notes what only the branch reads', () => {
        const ir = compose([{id: 'g1', def: Generator}, {id: 'b1', def: BlurLike, metadata: {opacity: 0.5}}], fading('b1'))
        const body = ir.finalPass.body
        expect(body).toMatch(/if \(uni\.\$\.uniforms\.n_b1\._opacity != 0\.0\) \{\s+faded_\d+ = filterBody\(textureSampleLevel\(tex\.\$\.compute_0, samp\.\$\.linearClamp, uv, 0\.0\)/)
        expect(ir.finalPass.gatedReads).toEqual({compute_0: 'b1'})
        expect(ir.computeSteps).toHaveLength(1)
        expect(ir.computeSteps[0].pure).toBe(true)
        expect(ir.computeSteps[0].outputKeys).toEqual(['compute_0'])
        // The single layer beneath stays inline, so the blur's child texture is read by its compute alone
        expect(body).toMatch(/let beneath_\d+ = genBody\(/)
        expect(body).not.toMatch(/rtt_0/)
        resolves(ir)
    })

    it('does not count a texture that is also read outside the branch', () => {
        const ir = compose([
            {id: 'g1', def: Generator},
            {id: 'g2', def: Generator, metadata: {blendMode: 'multiply'}},
            {id: 'f1', def: HeavyFilter, metadata: {opacity: 0.5}},
        ], fading('f1'))
        const body = ir.finalPass.body
        // Read back for the mix outside the branch, and filtered inside it
        expect(body).toMatch(/if \(uni\.\$\.uniforms\.n_f1\._opacity != 0\.0\) \{\s+faded_\d+ = heavyFilterBody\(textureSampleLevel\(tex\.\$\.rtt_0/)
        expect(body).toMatch(/mix\(unpremultiplyAlpha\(textureSample\(tex\.\$\.rtt_0/)
        expect(ir.finalPass.gatedReads).toBeUndefined()
    })

    it('gives each fading layer a gate that follows its opacity as it is now', () => {
        const opacity: Record<string, number> = {g2: 0, b1: 0.5}
        const ir = compose(
            [{id: 'g1', def: Generator}, {id: 'g2', def: HeavyGen, metadata: {opacity: 0.5}}, {id: 'b1', def: BlurLike, metadata: {opacity: 0.5}}],
            {...fading('g2', 'b1'), opacityOf: (id) => opacity[id] ?? 1},
        )
        expect(Object.keys(ir.gates ?? {}).sort()).toEqual(['b1', 'g2'])
        expect(ir.gates!.g2()).toBe(false)
        expect(ir.gates!.b1()).toBe(true)
        opacity.g2 = 0.25
        opacity.b1 = 0
        expect(ir.gates!.g2()).toBe(true)
        expect(ir.gates!.b1()).toBe(false)
        // Nothing fades: no gates at all
        expect(Object.keys(compose([{id: 'g1', def: Generator}, {id: 'g2', def: HeavyGen, metadata: {opacity: 0.5}}]).gates ?? {})).toEqual([])
    })

    it('is part of the structural hash, for layers below full opacity only', () => {
        const hash = (opacity: number | undefined, options: ComposeOptions): string =>
            structuralHash(collectStructuralHashInputs(buildRegistry([{id: 'g1', def: Generator}, {id: 'g2', def: HeavyGen, metadata: {opacity}}]), options))
        expect(hash(0.5, fading('g2'))).not.toBe(hash(0.5, FRAME))
        expect(hash(0.5, fading('g1'))).toBe(hash(0.5, FRAME))
        expect(hash(1, fading('g2'))).toBe(hash(1, FRAME))
        expect(hash(undefined, fading('g2'))).toBe(hash(undefined, FRAME))
        // Its opacity itself is a uniform: zero and a half are one program
        expect(hash(0, fading('g2'))).toBe(hash(0.5, fading('g2')))
    })
})

// ═══════════════════════════════════════════════════════════════════════════════════════
// The pass manager: what a closed gate stops
// ═══════════════════════════════════════════════════════════════════════════════════════
let calls: string[] = []

function mockPipeline(label: string) {
    const p: {with: () => typeof p; withColorAttachment: () => typeof p; draw: () => void} = {
        with: () => p,
        withColorAttachment: () => p,
        draw: () => calls.push(`draw:${label}`),
    }
    return p
}

function mockRoot() {
    return {
        createBindGroup: vi.fn(() => ({tag: 'bindGroup'})),
        createRenderPipeline: vi.fn((desc: {fragment: {label: string}}) => mockPipeline(desc.fragment.label)),
        unwrap: vi.fn(() => ({createView: () => ({tag: 'rttView'})})),
    } as never
}

function mockTextureManager() {
    return {
        samplers: {linearClamp: {}, nearestClamp: {}, linearRepeat: {}, nearestRepeat: {}},
        createRenderTexture: vi.fn(() => ({texture: {tag: 'tex'}, width: 1, height: 1, resize: vi.fn(() => false), destroy: vi.fn()})),
        createExternalTextureBinding: vi.fn(),
        textureCount: 0,
    }
}

function frag(label: string, reads: string[], gatedReads?: Record<string, string>): FragmentSpec {
    return {
        body: '',
        externals: {},
        entry: {label} as never,
        reads,
        externalReads: [],
        usesSamplers: reads.length > 0,
        textureLayout: reads.length > 0 ? ({entries: reads} as never) : undefined,
        uniformReads: [],
        ...(gatedReads ? {gatedReads} : {}),
    }
}

type Step = CompositionIR['computeSteps'][number]
/** A compute that dispatches while `runs` says so, and notes that it was collected. */
function step(nodeId: string, output: string, extra: Partial<Step> = {}, runs: () => boolean = () => true): Step {
    return {
        nodeId,
        label: nodeId,
        getComputeNodes: () => {
            calls.push(`collect:${nodeId}`)
            return runs() ? [(() => {}) as never] : null
        },
        outputKeys: [output],
        ...extra,
    }
}
const reading = (...keys: string[]): Pick<Step, 'bindInputs'> => ({bindInputs: (resolve) => keys.forEach((key) => void resolve(key))})

function makeIR(overrides: Partial<CompositionIR>): CompositionIR {
    return {
        computeSteps: [],
        rttPasses: [],
        finalPass: frag('final', []),
        textures: [],
        externalTextures: [],
        layouts: {uniforms: undefined, samplers: SHARED_SAMPLER_LAYOUT as never},
        onBeforeRender: [],
        onAfterRender: [],
        onResize: [],
        onCleanup: [],
        composedNodeIds: new Set(),
        usesCustomWgsl: false,
        ...overrides,
    } as CompositionIR
}

/** Frames where nothing changed on its own: only a version that moved redraws a pass. */
const still: FrameChangeSource = {writesBefore: () => false, read: () => ({force: false, members: new Set<string>(), mediaWritten: false})}

function setup(ir: CompositionIR) {
    const textures = ir.textures.filter((t) => t.kind === 'rtt').map((t) => t.key)
    const media: Record<string, {texture: unknown}> = {}
    for (const s of ir.computeSteps) for (const key of s.outputKeys ?? []) media[key] = {texture: {id: key}}
    const irWithTextures = {...ir, textures: [...ir.textures, ...Object.keys(media).map((key) => ({key, kind: 'compute' as const, resource: media[key]}))]}
    const dispatcher = {dispatch: vi.fn(() => calls.push('dispatch'))}
    const pm = createPassManager(mockRoot(), {textureManager: mockTextureManager() as never, dispatcher})
    pm.setComposition(irWithTextures as CompositionIR, {tag: 'uniformBG'} as never, {width: 100, height: 80}, media)
    expect(textures.length).toBe(ir.rttPasses.length)
    /** One frame's log. `forced` draws everything, as an export frame does. */
    const frame = (forced = false): string[] => {
        calls = []
        pm.render({tag: 'canvas'}, {}, undefined, undefined, forced ? undefined : still)
        return calls
    }
    return {pm, frame}
}
const rtt = (key: string, reads: string[] = [], gatedReads?: Record<string, string>) => ({textureKey: key, fragment: frag(key, reads, gatedReads)})
const rttTextures = (...keys: string[]) => keys.map((key) => ({key, kind: 'rtt' as const}))

beforeEach(() => {
    calls = []
})

describe('pass manager: a closed gate stops what only its branch samples', () => {
    it('does not collect a pure compute whose output is sampled behind the gate alone', () => {
        let open = false
        const {frame} = setup(makeIR({
            computeSteps: [step('b1', 'compute_0', {pure: true})],
            finalPass: frag('final', ['compute_0'], {compute_0: 'b1'}),
            gates: {b1: () => open},
        }))
        expect(frame()).toEqual(['draw:final'])
        expect(frame()).toEqual([])
        open = true
        expect(frame()).toEqual(['collect:b1', 'dispatch', 'draw:final'])
        open = false
        expect(frame()).toEqual([])
        // An export frame draws everything that shows, and still nothing behind the closed gate
        expect(frame(true)).toEqual(['draw:final'])
    })

    it('keeps a compute running that is not pure, writes a buffer, or is read in the open', () => {
        const closed = {b1: () => false}
        const gated = frag('final', ['compute_0'], {compute_0: 'b1'})
        // A simulation: its state has to keep moving
        expect(setup(makeIR({computeSteps: [step('b1', 'compute_0')], finalPass: gated, gates: closed})).frame()).toEqual(['collect:b1', 'dispatch', 'draw:final'])
        expect(setup(makeIR({computeSteps: [step('b1', 'compute_0', {pure: true, writesBuffers: true})], finalPass: gated, gates: closed})).frame())
            .toEqual(['collect:b1', 'dispatch', 'draw:final'])
        // Sampled outside any branch
        expect(setup(makeIR({computeSteps: [step('b1', 'compute_0', {pure: true})], finalPass: frag('final', ['compute_0']), gates: closed})).frame())
            .toEqual(['collect:b1', 'dispatch', 'draw:final'])
        // Sampled by nothing at all: left as it was
        expect(setup(makeIR({computeSteps: [step('b1', 'compute_0', {pure: true})], finalPass: frag('final', []), gates: closed})).frame())
            .toEqual(['collect:b1', 'dispatch', 'draw:final'])
    })

    it('keeps a texture running that two gates read, or a gate the composition does not have', () => {
        const ir = (gates: CompositionIR['gates']): CompositionIR => makeIR({
            computeSteps: [step('b1', 'compute_0', {pure: true})],
            rttPasses: [rtt('rtt_0', ['compute_0'], {compute_0: 'a'})],
            finalPass: frag('final', ['compute_0', 'rtt_0'], {compute_0: 'b'}),
            textures: rttTextures('rtt_0'),
            gates,
        })
        expect(setup(ir({a: () => false, b: () => false})).frame()).toEqual(['collect:b1', 'dispatch', 'draw:rtt_0', 'draw:final'])
        expect(setup(makeIR({
            computeSteps: [step('b1', 'compute_0', {pure: true})],
            finalPass: frag('final', ['compute_0'], {compute_0: 'gone'}),
            gates: {other: () => false},
        })).frame()).toEqual(['collect:b1', 'dispatch', 'draw:final'])
    })

    it('skips a pass sampled behind the gate alone, and draws it again when the gate opens', () => {
        let open = false
        const {frame} = setup(makeIR({
            rttPasses: [rtt('rtt_0')],
            finalPass: frag('final', ['rtt_0'], {rtt_0: 'f1'}),
            textures: rttTextures('rtt_0'),
            gates: {f1: () => open},
        }))
        expect(frame()).toEqual(['draw:final'])
        open = true
        expect(frame()).toEqual(['draw:rtt_0', 'draw:final'])
        expect(frame()).toEqual([])
        // Closed for a while, then open: what the pass holds is stale whatever else changed
        open = false
        expect(frame()).toEqual([])
        open = true
        expect(frame()).toEqual(['draw:rtt_0', 'draw:final'])
    })

    it('closes a pass with the passes and computes that read it, and no further', () => {
        let open = false
        // A fading filter over a filter over a layer: rtt_0 feeds rtt_1, which the branch samples
        const {frame} = setup(makeIR({
            rttPasses: [rtt('rtt_0'), rtt('rtt_1', ['rtt_0']), rtt('rtt_2')],
            finalPass: frag('final', ['rtt_1', 'rtt_2'], {rtt_1: 'f1'}),
            textures: rttTextures('rtt_0', 'rtt_1', 'rtt_2'),
            gates: {f1: () => open},
        }))
        expect(frame()).toEqual(['draw:rtt_2', 'draw:final'])
        open = true
        expect(frame()).toEqual(['draw:rtt_0', 'draw:rtt_1', 'draw:final'])
    })

    it('draws a gated pass ahead of the gated compute that reads it, on the frame the gate opens', () => {
        let open = false
        let runs = true
        // A fading blur over one layer: the layer's texture is read by the blur's compute alone
        const {frame} = setup(makeIR({
            computeSteps: [step('b1', 'compute_0', {pure: true, ...reading('rtt_0')}, () => runs)],
            rttPasses: [rtt('rtt_0')],
            finalPass: frag('final', ['compute_0'], {compute_0: 'b1'}),
            textures: rttTextures('rtt_0'),
            gates: {b1: () => open},
        }))
        expect(frame()).toEqual(['draw:final'])
        expect(frame()).toEqual([])
        // Computes run before passes: without the early draw the blur would read what the pass
        // held before the gate closed
        open = true
        expect(frame()).toEqual(['draw:rtt_0', 'collect:b1', 'dispatch', 'draw:final'])
        runs = false
        expect(frame()).toEqual(['collect:b1'])
        open = false
        expect(frame()).toEqual([])
        runs = true
        open = true
        expect(frame()).toEqual(['draw:rtt_0', 'collect:b1', 'dispatch', 'draw:final'])
    })

    it('leaves a pass running that the layers beneath are read back from', () => {
        // A fading blur over two layers: the mix outside the branch reads rtt_0 too
        const {frame} = setup(makeIR({
            computeSteps: [step('b1', 'compute_0', {pure: true, ...reading('rtt_0')})],
            rttPasses: [rtt('rtt_0')],
            finalPass: frag('final', ['compute_0', 'rtt_0'], {compute_0: 'b1'}),
            textures: rttTextures('rtt_0'),
            gates: {b1: () => false},
        }))
        expect(frame()).toEqual(['draw:rtt_0', 'draw:final'])
    })

    it('keeps a compute running whose output a pass drawn ahead samples', () => {
        let open = false
        // A fading blur over a blur over a layer. rtt_1 (the inner blur's result) draws ahead of
        // the outer compute when the gate opens, so the inner compute must already be current.
        const {frame} = setup(makeIR({
            computeSteps: [
                step('inner', 'compute_0', {pure: true, ...reading('rtt_0')}),
                step('outer', 'compute_1', {pure: true, ...reading('rtt_1')}),
            ],
            rttPasses: [rtt('rtt_0'), rtt('rtt_1', ['compute_0'])],
            finalPass: frag('final', ['compute_1'], {compute_1: 'f1'}),
            textures: rttTextures('rtt_0', 'rtt_1'),
            gates: {f1: () => open},
        }))
        expect(frame(true)).toEqual(['collect:inner', 'dispatch', 'draw:rtt_0', 'draw:final'])
        open = true
        expect(frame(true)).toEqual(['draw:rtt_1', 'collect:inner', 'dispatch', 'collect:outer', 'dispatch', 'draw:rtt_0', 'draw:rtt_1', 'draw:final'])
    })

    it('stops a compute whose only reader is a gated pass that feeds no compute', () => {
        let open = false
        // A fading filter (no compute of its own) over a blur over a layer
        const {frame} = setup(makeIR({
            computeSteps: [step('inner', 'compute_0', {pure: true, ...reading('rtt_0')})],
            rttPasses: [rtt('rtt_0'), rtt('rtt_1', ['compute_0'])],
            finalPass: frag('final', ['rtt_1'], {rtt_1: 'f1'}),
            textures: rttTextures('rtt_0', 'rtt_1'),
            gates: {f1: () => open},
        }))
        expect(frame()).toEqual(['draw:final'])
        open = true
        // rtt_0 ahead of the compute that reads it; rtt_1 in its place, after that compute
        expect(frame()).toEqual(['draw:rtt_0', 'collect:inner', 'dispatch', 'draw:rtt_1', 'draw:final'])
    })

    it('repaints every pass after a resize, gated or not', () => {
        const {pm, frame} = setup(makeIR({
            rttPasses: [rtt('rtt_0')],
            finalPass: frag('final', ['rtt_0'], {rtt_0: 'f1'}),
            textures: rttTextures('rtt_0'),
            gates: {f1: () => false},
        }))
        calls = []
        pm.repaintRtt()
        expect(calls).toEqual(['draw:rtt_0'])
        // Still closed: the next frame leaves it alone
        expect(frame()).toEqual(['draw:final'])
    })
})

// ═══════════════════════════════════════════════════════════════════════════════════════
// The renderer: which layers count as fading
// ═══════════════════════════════════════════════════════════════════════════════════════
describe('renderer: a layer fades once its opacity has rested at exactly zero', () => {
    const Plain: GpuShaderDefinition = {name: 'Plain', props: {} as never, fragment: (() => ({})) as never}
    const meta = (m: Partial<NodeMetadata> = {}): NodeMetadata => ({blendMode: 'normal', opacity: undefined, ...m}) as NodeMetadata
    const renderer = () => {
        const r = shaderRendererGPU()
        r.__testing.setTestReady({width: 100, height: 100})
        r.registerNode('root', Plain.fragment, null, meta(), {}, Plain)
        return r
    }

    it('counts a layer registered at zero, and one that reaches zero later, for good', () => {
        const never = renderer()
        never.registerNode('a', Plain.fragment, 'root', meta({opacity: 0.5}), {}, Plain)
        const steady = never.__testing.computeStructuralHash()

        const mounted = renderer()
        mounted.registerNode('a', Plain.fragment, 'root', meta({opacity: 0}), {}, Plain)
        const fades = mounted.__testing.computeStructuralHash()
        expect(fades).not.toBe(steady)
        mounted.updateNodeMetadata('a', {opacity: 0.5})
        expect(mounted.__testing.computeStructuralHash()).toBe(fades)

        never.updateNodeMetadata('a', {opacity: 0.25})
        expect(never.__testing.computeStructuralHash()).toBe(steady)
        never.updateNodeMetadata('a', {opacity: 0})
        never.updateNodeMetadata('a', {opacity: 0.5})
        expect(never.__testing.computeStructuralHash()).toBe(fades)
    })

    it('does not rebuild the shader when a layer first reaches zero', () => {
        const r = renderer()
        r.registerNode('a', Plain.fragment, 'root', meta({opacity: 0.5}), {}, Plain)
        r.__testing.clearStructuralDirty()
        r.updateNodeMetadata('a', {opacity: 0})
        expect(r.__testing.isStructuralDirty()).toBe(false)
    })

    it('forgets a layer that is removed', () => {
        const r = renderer()
        r.registerNode('a', Plain.fragment, 'root', meta({opacity: 0.5}), {}, Plain)
        const steady = r.__testing.computeStructuralHash()
        r.updateNodeMetadata('a', {opacity: 0})
        r.removeNode('a')
        r.registerNode('a', Plain.fragment, 'root', meta({opacity: 0.5}), {}, Plain)
        expect(r.__testing.computeStructuralHash()).toBe(steady)
    })
})
