import {describe, expect, it} from 'vitest'
import {tgpu, fields as fieldsKit} from '@coreroot/gpu/kit'
import {arrayExpr, asLocal, callModuleScoped, composeNodeTree, expr, floatE, vec4} from '@coreroot/gpu/composer'
import type {GpuFragmentParams, GpuShaderDefinition, Expr} from '@coreroot/gpu/contract'
import {buildRegistry, RootContainer} from './_patternHarness'

/**
 * `callModuleScoped`: a fn that indexes an array reads it in place through a `tgpu.accessor`
 * instead of taking it as a by-value parameter (which makes the driver copy the whole array into
 * every call). A uniform field is read where it lives; any other array value is written once per
 * pixel to a module-scope private variable the fn reads.
 */

const ANCHORS = fieldsKit.SCATTER_ANCHORS_SCHEMA

function definition(anchors: (params: GpuFragmentParams) => Expr, calls = 1): GpuShaderDefinition {
    return {
        name: 'Anchored',
        props: {} as never,
        extraFields: {anchors: {schema: ANCHORS, initial: new Array(16).fill(0)}},
        fragment: (params: GpuFragmentParams): Expr => {
            let t: Expr = floatE(0)
            for (let i = 0; i < calls; i++) {
                const field = callModuleScoped(fieldsKit.scatterFieldAnchored, 'scatterField',
                    [[fieldsKit.scatterAnchorsAccess, anchors(params), ANCHORS]],
                    [params.ctx.uv, floatE(8), floatE(i), floatE(2)])
                t = t.add(asLocal(field, 'field'))
            }
            return vec4(t, t, t, 1)
        },
    }
}

function resolve(def: GpuShaderDefinition): string {
    const {registry} = buildRegistry([
        {id: 'root', def: RootContainer, parentId: null},
        {id: 'a', def, parentId: 'root', metadata: {renderOrder: 0}},
    ])
    return tgpu.resolve([composeNodeTree(registry).finalPass.entry], {names: 'strict'})
}

describe('callModuleScoped', () => {
    it('lists the array its fn reads from module scope among the pass\'s uniform reads', () => {
        const {registry} = buildRegistry([
            {id: 'root', def: RootContainer, parentId: null},
            {id: 'a', def: definition((params) => params.uniforms.anchors!), parentId: 'root', metadata: {renderOrder: 0}},
        ])
        const pass = composeNodeTree(registry).finalPass
        // The body never names the array (the fn reads it in place), but a change to it must
        // still redraw the pass (see passManager's frame skipping)
        expect(pass.body).not.toMatch(/n_a\.anchors/)
        expect(pass.uniformReads).toContain('n_a')
    })

    it('reads a uniform array where it lives, with no array parameter', () => {
        const wgsl = resolve(definition((params) => params.uniforms.anchors!))
        expect(wgsl).toMatch(/fn scatterField\(q: vec2f, count: f32, seed: f32, power: f32\) -> f32/)
        expect(wgsl).toMatch(/uniforms\.n_a\.anchors\[/)
        expect(wgsl).not.toMatch(/var<private>/)
        expect(wgsl).not.toMatch(/fn \w+\([^)]*array</)
    })

    it('links one specialised fn for every call on the same array', () => {
        const wgsl = resolve(definition((params) => params.uniforms.anchors!, 3))
        expect(wgsl.match(/fn scatterField\w*\(/g)).toHaveLength(1)
        expect(wgsl.match(/scatterField\(uv,/g)).toHaveLength(3)
    })

    it('copies a computed array once per pixel into a private variable the fn reads', () => {
        const computed = () => arrayExpr('vec4f', [0.1, 0.2, 0.3, 0.4].map((v) => expr(`vec4f(${v})`)))
        const wgsl = resolve(definition(computed))
        expect(wgsl).toMatch(/var<private> scatterField_copy: array<vec4f, 4>;/)
        expect(wgsl).toMatch(/scatterField_copy = array<vec4f, 4>\(vec4f\(0\.1\), vec4f\(0\.2\), vec4f\(0\.3\), vec4f\(0\.4\)\);/)
        expect(wgsl).toMatch(/let pair = \(&scatterField_copy\[/)
        expect(wgsl).not.toMatch(/fn \w+\([^)]*array</)
    })
})
