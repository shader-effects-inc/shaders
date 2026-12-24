/**
 * The other ways to read an input you can sample with `name(uv)`: `name.cell(c)` (one exact
 * texel), `name.size` (how many texels) and `name.smooth(uv)` (a curve through them). The WGSL
 * lives here because a body (wgsl.ts) and an input's own code (inputs/module.ts) read alike.
 */
// Maintainer notes. Leaf module: both lowerings import it, and they import each other's types.
// An input's own output of the same name (`derive: {size: …}`) wins; the callers check.

/** The reads every `uv` input gets besides `name(uv)`. */
export const TEXEL_READS = ['cell', 'size', 'smooth'] as const
export type TexelRead = (typeof TEXEL_READS)[number]

const STRAIGHT = 'select(vec4f(c.rgb / c.a, c.a), vec4f(0.0), c.a <= 0.0001)'

// The B-spline's 16 texels as four bilinear taps, each placed so its blend gives two of the weights.
const SPLINE = `  let size = vec2f(textureDimensions(t));
  let q = p * size - 0.5;
  let i = floor(q);
  let f = q - i;
  let g = 1.0 - f;
  let w0 = g * g * g / 6.0;
  let w1 = (4.0 - 6.0 * f * f + 3.0 * f * f * f) / 6.0;
  let w3 = f * f * f / 6.0;
  let a = w0 + w1;
  let b = 1.0 - a;
  let lo = (i - 0.5 + w1 / a) / size;
  let hi = (i + 1.5 + w3 / b) / size;`

/**
 * One read's WGSL function: its signature after the name (`(t: texture_2d<f32>, …) -> vec4f`)
 * and its body. `premultiplied` textures come back with straight alpha; `unfilterable` ones
 * (32-bit) are blended by `bilinear`, the name of a `(texture, uv) -> vec4f` function in scope,
 * instead of a filtering sampler.
 */
export function texelReadWgsl(kind: TexelRead, opts: {premultiplied: boolean; unfilterable: boolean; bilinear: string}): {params: string; ret: string; body: string} {
    const done = (value: string) => (opts.premultiplied ? `  let c = ${value};\n  return ${STRAIGHT};` : `  return ${value};`)
    if (kind === 'size') return {params: 't: texture_2d<f32>, samp: sampler', ret: 'vec2f', body: '  return vec2f(textureDimensions(t));'}
    if (kind === 'cell') {
        return {
            params: 't: texture_2d<f32>, samp: sampler, at: vec2i',
            ret: 'vec4f',
            body: done('textureLoad(t, clamp(at, vec2i(0), vec2i(textureDimensions(t)) - vec2i(1)), 0)'),
        }
    }
    const tap = (at: string) => (opts.unfilterable ? `${opts.bilinear}(t, ${at})` : `textureSampleLevel(t, samp, ${at}, 0.0)`)
    return {
        params: 't: texture_2d<f32>, samp: sampler, p: vec2f',
        ret: 'vec4f',
        body: `${SPLINE}\n${done(`a.y * (a.x * ${tap('lo')} + b.x * ${tap('vec2f(hi.x, lo.y)')}) + b.y * (a.x * ${tap('vec2f(lo.x, hi.y)')} + b.x * ${tap('hi')})`)}`,
    }
}
