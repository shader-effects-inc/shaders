import {describe, it, expect} from 'vitest'
import {tgpu, d} from '@coreroot/gpu/kit'
import {shapeField} from '@coreroot/std/sim/shapeFields'

describe('shapeField.svgExtruded', () => {
    it('reads the distance texture at its real size, not a fixed 512', () => {
        // A generated SVG field is 2048² on desktop (1024² on phones); the .bin fallback is 512².
        // A fixed texel scale made particles see only the top-left corner of a generated field.
        const simLayout = tgpu.bindGroupLayout({params: {uniform: d.struct({halfDepth: d.f32})}})
        const svgLayout = tgpu.bindGroupLayout({sdfSource: {texture: d.texture2d(d.f32)}})
        const field = shapeField.svgExtruded(simLayout as never, svgLayout)
        const wgsl = tgpu.resolve([field as never], {names: 'strict'})
        expect(wgsl).toContain('fn shapeFieldSvgExtruded')
        expect(wgsl).toContain('textureDimensions(sdfSource)')
        expect(wgsl).not.toMatch(/512/)
    })
})
