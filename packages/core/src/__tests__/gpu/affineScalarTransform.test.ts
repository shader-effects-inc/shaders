import {describe, it, expect} from 'vitest'
import {getAllShaders} from '@coreroot/shaderRegistry'
import {affineScalarTransform, gpuTransformFor} from '@coreroot/gpu/transforms'
import {transformAngle, transformBoolean} from '@coreroot/utilities/transformations'

/**
 * `affineScalarTransform` decides which prop transforms the renderer applies to a driven
 * (map / mouse / auto-animate) value. An affine transform can be applied to the driver's output
 * bounds; anything else must be left alone (a wrap applied to bounds 0..720 would collapse them).
 */

const propTransform = (shader: string, prop: string): unknown => {
    const entry = getAllShaders().find((s) => s.name === shader)
    const cfg = (entry?.definition.props as Record<string, {transform?: (v: never) => unknown}> | undefined)?.[prop]
    return gpuTransformFor(cfg?.transform)
}

describe('affineScalarTransform', () => {
    it('recognises the library\'s numeric scaling transforms', () => {
        const ascii = affineScalarTransform(propTransform('Ascii', 'spacing'))!
        expect(ascii.scale).toBeCloseTo(1.4, 12)
        expect(ascii.offset).toBeCloseTo(0.1, 12)
        expect(affineScalarTransform(propTransform('Glass', 'thickness'))).toEqual({scale: 0.5, offset: 0})
        expect(affineScalarTransform(propTransform('FilmStock', 'halation'))).toEqual({scale: 10, offset: 0})
        expect(affineScalarTransform(propTransform('Neon', 'tubeThickness'))!.scale).toBeCloseTo(0.05, 12)
        expect(affineScalarTransform(propTransform('Repeater', 'instanceRotation'))!.scale).toBeCloseTo(Math.PI / 180, 12)
        expect(affineScalarTransform(propTransform('Repeater', 'hueShift'))!.scale).toBeCloseTo(Math.PI / 180, 12)
    })

    it('rejects wraps, booleans, enum maps, constants and non-functions', () => {
        expect(affineScalarTransform(transformAngle)).toBeNull()
        expect(affineScalarTransform(transformBoolean)).toBeNull()
        expect(affineScalarTransform(propTransform('Repeater', 'mode'))).toBeNull()
        expect(affineScalarTransform(() => 3)).toBeNull()
        expect(affineScalarTransform((v: unknown) => (v as number) * (v as number))).toBeNull()
        expect(affineScalarTransform(undefined)).toBeNull()
        expect(affineScalarTransform(() => { throw new Error('x') })).toBeNull()
        // Affine on the slider range, NaN on the negative probes
        expect(affineScalarTransform((v: unknown) => ((v as number) < 0 ? NaN : 1 + 2 * (v as number)))).toBeNull()
    })
})
