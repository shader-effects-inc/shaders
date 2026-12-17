/**
 * 3D signed distance functions, for raymarching your own solids: negative inside, positive
 * outside, zero on the surface, in the units of p. Point first, shape centred on the origin (move
 * it with p - centre). "Exact" means the true Euclidean distance; "bound" means it never
 * overestimates by much, so a sphere march can step by it (approximate offsets). Combine shapes
 * with min / max, or blend them with smin; smoothUnion and the other 2D combiners work on 3D
 * distances too.
 */
// Maintainer notes. Formulas are Inigo Quilez's (iquilezles.org/articles/distfunctions), with
// degenerate inputs guarded (zero-length segments, a point at an ellipsoid's centre) so a march
// never reads NaN. The 3D twins of 2D names carry a 3 (sdBox3, sdRoundBox3, sdCapsule3).
import {libFn} from '../wgslLibrary'

export const sdSphere = libFn({
    name: 'sdSphere',
    family: 'solids',
    signature: 'sdSphere(p: vec3f, r: f32) -> f32  // exact',
    doc: 'Signed distance to a sphere of radius r centred on the origin.',
    code: `
fn sdSphere(p: vec3f, r: f32) -> f32 {
    return length(p) - r;
}
`,
})

export const sdBox3 = libFn({
    name: 'sdBox3',
    family: 'solids',
    signature: 'sdBox3(p: vec3f, b: vec3f) -> f32  // exact; b = half size on each axis',
    doc: 'Signed distance to an axis-aligned box whose half-size is b (so a 2 x 1 x 1 box is b = vec3f(1.0, 0.5, 0.5)). Turn it by turning p the other way.',
    code: `
fn sdBox3(p: vec3f, b: vec3f) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}
`,
})

export const sdRoundBox3 = libFn({
    name: 'sdRoundBox3',
    family: 'solids',
    signature: 'sdRoundBox3(p: vec3f, b: vec3f, r: f32) -> f32  // exact; b = half size, r = edge radius',
    doc: 'Signed distance to a box of half-size b with its edges and corners rounded by r. The outer size stays b, as in sdRoundBox; r is clamped to fit.',
    code: `
fn sdRoundBox3(p: vec3f, b: vec3f, r: f32) -> f32 {
    let rr = clamp(r, 0.0, min(b.x, min(b.y, b.z)));
    let q = abs(p) - b + rr;
    return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - rr;
}
`,
})

export const sdCapsule3 = libFn({
    name: 'sdCapsule3',
    family: 'solids',
    signature: 'sdCapsule3(p: vec3f, a: vec3f, b: vec3f, r: f32) -> f32  // exact',
    doc: 'Signed distance to a capsule: the segment from a to b thickened by radius r, with round ends. A rod, a limb, a pill in any orientation.',
    code: `
fn sdCapsule3(p: vec3f, a: vec3f, b: vec3f, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-12), 0.0, 1.0);
    return length(pa - ba * h) - r;
}
`,
})

export const sdTorus = libFn({
    name: 'sdTorus',
    family: 'solids',
    signature: 'sdTorus(p: vec3f, R: f32, r: f32) -> f32  // exact; R = ring radius, r = tube radius',
    doc: 'Signed distance to a torus (a ring doughnut) around the y axis, lying in the xz plane: seen edge-on from the front. Pass p.xzy to stand it up facing the viewer.',
    code: `
fn sdTorus(p: vec3f, R: f32, r: f32) -> f32 {
    let q = vec2f(length(p.xz) - R, p.y);
    return length(q) - r;
}
`,
})

export const sdRoundCone = libFn({
    name: 'sdRoundCone',
    family: 'solids',
    signature: 'sdRoundCone(p: vec3f, a: vec3f, b: vec3f, ra: f32, rb: f32) -> f32  // exact; needs abs(ra - rb) < distance(a, b)',
    doc: 'Signed distance to a rounded cone: a sphere of radius ra at a joined smoothly to a sphere of radius rb at b, in any orientation. Teardrops, horns, tapered limbs. When one sphere would swallow the other, use sdSphere of the larger.',
    code: `
fn sdRoundCone(p: vec3f, a: vec3f, b: vec3f, ra: f32, rb: f32) -> f32 {
    let ba = b - a;
    let l2 = max(dot(ba, ba), 1e-12);
    let rr = ra - rb;
    let a2 = max(l2 - rr * rr, 0.0);
    let il2 = 1.0 / l2;
    let pa = p - a;
    let y = dot(pa, ba);
    let z = y - l2;
    let xv = pa * l2 - ba * y;
    let x2 = dot(xv, xv);
    let y2 = y * y * l2;
    let z2 = z * z * l2;
    let k = sign(rr) * rr * rr * x2;
    if (sign(z) * a2 * z2 > k) {
        return sqrt(x2 + z2) * il2 - rb;
    }
    if (sign(y) * a2 * y2 < k) {
        return sqrt(x2 + y2) * il2 - ra;
    }
    return (sqrt(x2 * a2 * il2) + y * rr) * il2 - ra;
}
`,
})

export const sdEllipsoid = libFn({
    name: 'sdEllipsoid',
    family: 'solids',
    signature: 'sdEllipsoid(p: vec3f, r: vec3f) -> f32  // bound (close, not exact); r = radius on each axis',
    doc: 'Approximate signed distance to an ellipsoid with radius r.x, r.y, r.z along the axes: an egg, a pebble, a squashed blob. Exact on the surface and close nearby; safe to march, though a very thin ellipsoid may need a smaller step.',
    code: `
fn sdEllipsoid(p: vec3f, r: vec3f) -> f32 {
    let k0 = length(p / r);
    let k1 = length(p / (r * r));
    return select(-min(r.x, min(r.y, r.z)), k0 * (k0 - 1.0) / k1, k1 > 1e-12);
}
`,
})

export const smin = libFn({
    name: 'smin',
    family: 'solids',
    signature: 'smin(a: f32, b: f32, k: f32) -> f32  // bound; k = blend radius (0 = plain min)',
    doc: 'Smooth minimum of two distances: shapes merge with a fillet of about k where they meet. Like smoothUnion, but with a cubic blend whose curvature is continuous too, so lit 3D blends (normals from the distance) show no crease. Works for 2D distances as well.',
    code: `
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let kk = max(k, 1e-6);
    let h = max(kk - abs(a - b), 0.0) / kk;
    return min(a, b) - h * h * h * kk * (1.0 / 6.0);
}
`,
})
