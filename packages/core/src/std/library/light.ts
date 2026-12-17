/**
 * Light and volume: diffuse light, fog, scattering, waves, and the gaussian integrals a volume
 * march accumulates. Same direction convention as the surface family: z toward the viewer, light
 * directions point toward the light.
 */
import {libFn} from '../wgslLibrary'

export const directionalLight = libFn({
    name: 'directionalLight',
    family: 'light',
    signature: 'directionalLight(n: vec3f, dir: vec3f, color: vec3f) -> vec3f  // linear light',
    doc: 'Diffuse (Lambert) light from a distant source like the sun: color scaled by how directly the surface faces dir (toward the light), 0 when it faces away. Add an ambient term for the shadow side.',
    code: `
fn directionalLight(n: vec3f, dir: vec3f, color: vec3f) -> vec3f {
    return color * max(dot(normalize(n), normalize(dir)), 0.0);
}
`,
})

export const fog = libFn({
    name: 'fog',
    family: 'light',
    signature: 'fog(color: vec3f, fogColor: vec3f, depth: f32, density: f32) -> vec3f  // linear',
    doc: 'Fade a colour into fogColor with distance (exponential fog): at depth 1 / density about two thirds of the way. Use for depth haze, mist and underwater falloff.',
    code: `
fn fog(color: vec3f, fogColor: vec3f, depth: f32, density: f32) -> vec3f {
    return mix(fogColor, color, exp(-max(depth * density, 0.0)));
}
`,
})

export const phaseHG = libFn({
    name: 'phaseHG',
    family: 'light',
    signature: 'phaseHG(cosTheta: f32, g: f32) -> f32  // >= 0, integrates to 1 over the sphere; g strictly between -1 and 1 (clamped to ±0.999)',
    doc: 'Henyey-Greenstein phase: how much light a hazy medium scatters toward the viewer, given the cosine between the light and view directions. g > 0 favours forward scattering (the bright halo around a sun behind clouds), g < 0 backward, 0 even.',
    code: `
fn phaseHG(cosTheta: f32, g0: f32) -> f32 {
    // g = ±1 is a singular spike (the numerator vanishes): keep g just inside.
    let g = clamp(g0, -0.999, 0.999);
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-6);
    return (1.0 - g2) / (12.5663706 * denom * sqrt(denom));
}
`,
})

export const gerstner = libFn({
    name: 'gerstner',
    family: 'light',
    signature: 'gerstner(p: vec2f, t: f32, dir: vec2f, steepness: f32, wavelength: f32) -> vec3f  // (x, y) sideways shift, z height',
    doc: 'One Gerstner ocean wave at point p and time t (seconds, deep-water speed): the offset to add to the surface, with sharp crests and wide troughs. steepness 0..1 (1 is the sharpest crest); sum a few with different dir and wavelength for water.',
    code: `
fn gerstner(p: vec2f, t: f32, dir: vec2f, steepness: f32, wavelength: f32) -> vec3f {
    let k = 6.28318531 / max(wavelength, 1e-4);
    let speed = sqrt(9.8 / k);
    let dn = normalize(dir);
    let f = k * (dot(dn, p) - speed * t);
    let a = clamp(steepness, 0.0, 1.0) / k;
    let c = cos(f);
    return vec3f(dn * (a * c), a * sin(f));
}
`,
})

export const erf = libFn({
    name: 'erf',
    family: 'light',
    signature: 'erf(x: f32) -> f32  // -1..1, within 1.5e-7 of the true value',
    doc: 'The error function: how much of a bell curve lies left of x, scaled to -1..1 (0 at x = 0). 0.5 + 0.5 * erf(d / (w * 1.41421356)) is the exact coverage of an edge blurred by a gaussian of width w; it is also the integral of gaussian fog (see gaussianSlab).',
    // Abramowitz & Stegun 7.1.26 on |x|, mirrored for negative x.
    code: `
fn erf(x: f32) -> f32 {
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let y = 1.0 - poly * exp(-ax * ax);
    return select(y, -y, x < 0.0);
}
`,
})

export const gaussianSlab = libFn({
    name: 'gaussianSlab',
    family: 'light',
    signature: 'gaussianSlab(f0: f32, f1: f32, width: f32, ds: f32) -> f32  // >= 0, in the units of ds',
    doc: 'The exact amount of a gaussian density exp(-(f / width)^2) crossed in one march step of length ds, where the field f runs linearly from f0 to f1 (e.g. a distance at the step\'s two ends, for a glowing shell around a surface). Accumulate it (times a density) instead of sampling the midpoint, and thin shells never flicker or vanish between steps.',
    deps: [erf],
    // Integral of exp(-(f / w)^2) ds along the step = ds * w * sqrt(pi) / 2 * (erf(f1 / w) - erf(f0 / w)) / (f1 - f0).
    // When f barely changes the erf difference cancels, so the density at the middle stands in
    // (accurate to well under 0.1% at that step size).
    code: `
fn gaussianSlab(f0: f32, f1: f32, width: f32, ds: f32) -> f32 {
    let w = max(width, 1e-6);
    let df = f1 - f0;
    if (abs(df) < 0.01 * w) {
        let fm = 0.5 * (f0 + f1) / w;
        return ds * exp(-fm * fm);
    }
    return max(ds * w * 0.886226925 * (erf(f1 / w) - erf(f0 / w)) / df, 0.0);
}
`,
})
