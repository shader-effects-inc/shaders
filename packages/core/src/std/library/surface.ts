/**
 * Surface: normals and reflectance for shading flat layers as if they had relief. Directions use
 * one convention: x right, y up, z out of the screen toward the viewer; light directions point
 * from the surface TOWARD the light. Vectors need not be normalised.
 */
import {libFn} from '../wgslLibrary'

export const normalFromHeight = libFn({
    name: 'normalFromHeight',
    family: 'surface',
    signature: 'normalFromHeight(slope: vec2f, strength: f32) -> vec3f  // unit normal, z toward the viewer',
    doc: 'The surface normal of a height field from its slope (gradient, e.g. noise2d(p).grad). strength scales how tall the bumps look; 0 is flat (0, 0, 1).',
    code: `
fn normalFromHeight(slope: vec2f, strength: f32) -> vec3f {
    return normalize(vec3f(-slope * strength, 1.0));
}
`,
})

export const fresnel = libFn({
    name: 'fresnel',
    family: 'surface',
    signature: 'fresnel(cosTheta: f32, f0: f32) -> f32  // f0..1; cosTheta = dot(normal, viewDir)',
    doc: 'Schlick\'s Fresnel: how much light a surface reflects at this viewing angle, from f0 head-on (0.04 for glass and plastic, 0.5 to 1 for metals) up to 1 at grazing edges. Brightens rims.',
    code: `
fn fresnel(cosTheta: f32, f0: f32) -> f32 {
    let m = 1.0 - clamp(cosTheta, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (1.0 - f0) * m2 * m2 * m;
}
`,
})

export const specular = libFn({
    name: 'specular',
    family: 'surface',
    signature: 'specular(n: vec3f, l: vec3f, v: vec3f, roughness: f32) -> f32  // >= 0 (can exceed 1); roughness 0..1',
    doc: 'The highlight a light makes on a glossy surface: GGX microfacet distribution with Smith visibility, already multiplied by N.L. n normal, l toward the light, v toward the viewer (vec3f(0.0, 0.0, 1.0) for flat layers). Multiply by fresnel(...) and the light colour. It is physical, so a tighter highlight is also a brighter one: head-on it peaks near 0.08 / roughness^4 (about 0.3 at roughness 0.7, 1.3 at 0.5, 10 at 0.3), which clips a wide area to white unless the colour is tone-mapped or scaled down. For a stylised highlight that stays 0..1 at any size, use highlight(...).',
    code: `
fn specular(n: vec3f, l: vec3f, v: vec3f, roughness: f32) -> f32 {
    let nn = normalize(n);
    let ll = normalize(l);
    let vv = normalize(v);
    let h = normalize(ll + vv + vec3f(0.0, 0.0, 1e-6));
    let ndl = max(dot(nn, ll), 0.0);
    let rawNdv = dot(nn, vv);
    // A viewer behind the surface sees no highlight; the floor only steadies grazing angles.
    if (rawNdv <= 0.0) { return 0.0; }
    let ndv = max(rawNdv, 1e-4);
    let ndh = max(dot(nn, h), 0.0);
    let a = max(roughness * roughness, 1e-3);
    let a2 = a * a;
    let dn = ndh * ndh * (a2 - 1.0) + 1.0;
    let distribution = a2 / (3.14159265 * dn * dn);
    let k = a * 0.5;
    let vis = 1.0 / ((ndl * (1.0 - k) + k) * (ndv * (1.0 - k) + k));
    return distribution * vis * 0.25 * ndl;
}
`,
})

export const highlight = libFn({
    name: 'highlight',
    family: 'surface',
    signature: 'highlight(n: vec3f, l: vec3f, v: vec3f, tightness: f32) -> f32  // 0..1; tightness 0..1',
    doc: 'A stylised highlight that never blows out: 1 where the surface mirrors the light straight at the viewer, fading to 0 around it. tightness only changes its size, never its brightness: 0 is a broad sheen, 0.5 a soft gloss, 1 a pinpoint. n normal, l toward the light, v toward the viewer (vec3f(0.0, 0.0, 1.0) for flat layers). Add it times a light colour; for physically scaled light use specular(...).',
    // Blinn-Phong with the exponent spread evenly over tightness (2 to 1024). The N.L ramp takes
    // the lobe to 0 as the light reaches the horizon, so none shows on a side facing away.
    code: `
fn highlight(n: vec3f, l: vec3f, v: vec3f, tightness: f32) -> f32 {
    let nn = normalize(n);
    let ll = normalize(l);
    let h = normalize(ll + normalize(v) + vec3f(0.0, 0.0, 1e-6));
    let lobe = pow(clamp(dot(nn, h), 0.0, 1.0), exp2(1.0 + 9.0 * clamp(tightness, 0.0, 1.0)));
    return lobe * smoothstep(0.0, 0.2, dot(nn, ll));
}
`,
})

export const thinFilm = libFn({
    name: 'thinFilm',
    family: 'surface',
    signature: 'thinFilm(thicknessNm: f32, cosI: f32, ior: f32) -> vec3f  // linear, each 0..1; cosI = dot(normal, viewDir)',
    doc: 'The colours of a thin clear film over a reflective surface (soap, oil, anodised metal, beetle shells): how strongly red, green and blue interfere for a film this many nanometres thick, seen at this angle. For soap, about 100 is silver, 170 gold, 205 magenta and 240 blue; thinner fades to black, thicker cycles through paler colours and settles to grey past about 1500. ior is the film\'s refractive index (1.33 soap, 1.5 oil, 2.4 titanium oxide). Multiply a reflection by it, and vary thickness slowly across the surface (noise, height) for flowing bands.',
    // Two-beam interference with the half-wave flip at the top face, integrated in closed form
    // over a gaussian sensitivity per channel (centre 610 / 545 / 460 nm, width sigmaK in 1/nm),
    // so high orders fade instead of cycling into a rainbow. Red has a second, violet lobe.
    code: `
fn _thinFilm_band(opd: f32, lambda: f32, sigmaK: f32) -> f32 {
    let spread = opd * sigmaK;
    return 0.5 - 0.5 * cos(6.28318531 * opd / lambda) * exp(-19.7392088 * spread * spread);
}
fn thinFilm(thicknessNm: f32, cosI: f32, ior: f32) -> vec3f {
    let eta = max(ior, 1.0);
    let c = clamp(cosI, 0.0, 1.0);
    let cosT = sqrt(max(1.0 - (1.0 - c * c) / (eta * eta), 0.0));
    let opd = 2.0 * eta * max(thicknessNm, 0.0) * cosT;
    let red = mix(_thinFilm_band(opd, 610.0, 1.15e-4), _thinFilm_band(opd, 440.0, 1.3e-4), 0.12);
    return vec3f(red, _thinFilm_band(opd, 545.0, 1.25e-4), _thinFilm_band(opd, 460.0, 1.45e-4));
}
`,
})

export const envGradient = libFn({
    name: 'envGradient',
    family: 'surface',
    signature: 'envGradient(dir: vec3f, horizon: vec3f, zenith: vec3f, ground: vec3f) -> vec3f  // y up',
    doc: 'A simple sky to reflect: colour seen along dir, blending from horizon (dir level) up to zenith (straight up, +y) and down to ground. Pass reflect(-viewDir, normal) for a cheap chrome or glossy look.',
    code: `
fn envGradient(dir: vec3f, horizon: vec3f, zenith: vec3f, ground: vec3f) -> vec3f {
    let y = normalize(dir).y;
    let sky = mix(horizon, zenith, sqrt(max(y, 0.0)));
    let below = mix(horizon, ground, sqrt(max(-y, 0.0)));
    return select(below, sky, y >= 0.0);
}
`,
})
