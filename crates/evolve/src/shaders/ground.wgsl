// What the land looks like, shared by the ground (terrain.wgsl) and the blades of grass standing
// on it (grass.wgsl), so the blades are the color of the meadow they grow from.
#define_import_path evolve::ground

#import evolve::env::{env, vnoise, hash_u, grad2}

fn tone(c: vec3<f32>) -> vec3<f32> {
    return pow(c, vec3<f32>(2.2));
}

/// The slope of `gnoise` (d/dx, d/dy), for the price of one look at the noise.
fn gnoise_slope(p: vec2<f32>) -> vec2<f32> {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    let ga = grad2(i);
    let gb = grad2(i + vec2<i32>(1, 0));
    let gc = grad2(i + vec2<i32>(0, 1));
    let gd = grad2(i + vec2<i32>(1, 1));
    let a = dot(ga, f);
    let b = dot(gb, f - vec2<f32>(1.0, 0.0));
    let c = dot(gc, f - vec2<f32>(0.0, 1.0));
    let d = dot(gd, f - vec2<f32>(1.0, 1.0));
    let k = a - b - c + d;
    let turned = ga + u.x * (gb - ga) + u.y * (gc - ga) + u.x * u.y * (ga - gb - gc + gd);
    return 0.75 * (turned + du * (vec2<f32>(b - a, c - a) + k * u.yx));
}

/// Three random numbers for a cell of a grid. One hash cut in three: 10 bits each is plenty here.
fn cell_rand(c: vec2<i32>) -> vec3<f32> {
    let h = hash_u(u32(c.x) * 1597334677u ^ hash_u(u32(c.y) + 0x9e3779b9u));
    return vec3<f32>(f32(h & 1023u), f32((h >> 10u) & 1023u), f32(h >> 22u)) / 1023.0;
}

/// The scattered point nearest to `p`, one to each unit cell: xy the way to it, z how far it is
/// (about 0.45 on average), w a random number of its own.
fn nearest_point(p: vec2<f32>) -> vec4<f32> {
    let c = vec2<i32>(floor(p));
    let f = fract(p);
    var best = vec4<f32>(0.0, 0.0, 9.0, 0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let r = cell_rand(c + vec2<i32>(x, y));
            let to = vec2<f32>(f32(x), f32(y)) + r.xy - f;
            let d2 = dot(to, to);
            if (d2 < best.z) {
                best = vec4<f32>(to, d2, r.z);
            }
        }
    }
    best.z = sqrt(best.z);
    return best;
}

/// A small thing lying somewhere in each unit cell: xy the way to its middle, z a random number.
/// Only `p`'s own cell is looked at, so it must stay within 0.25 of its middle.
fn speck(p: vec2<f32>) -> vec3<f32> {
    let r = cell_rand(vec2<i32>(floor(p)));
    return vec3<f32>(0.25 + 0.5 * r.xy - fract(p), r.z);
}

/// Grass tussocks to the meter.
const TUSSOCKS: f32 = 2.2;

/// The tussock nearest to a spot (see `nearest_point`), pushed about by the noise so they don't
/// fit together like scales.
fn tussock(xz: vec2<f32>, n1: f32, n2: f32) -> vec4<f32> {
    return nearest_point(xz * TUSSOCKS + vec2<f32>(n2 - 0.5, n1 - 0.5) * vec2<f32>(1.5, 2.2));
}

/// How much lighter or darker a tussock is than the grass around: its own shade, and darker in
/// the gaps.
fn tussock_shade(tuft: vec4<f32>) -> f32 {
    return (0.45 - tuft.z) * 0.3 + (tuft.w - 0.5) * 0.16;
}

/// Meadow color at a spot: straw where the soil is poor through fresh green to deep green where
/// it's rich, in soft patches of different grasses. Mostly the soil decides: with much noise in it,
/// or greens and straw far apart, a meadow looks like camouflage from above. Muted, so that
/// creatures stand out. `big` and `n1` are the terrain's broad and meter-sized noise.
fn meadow(xz: vec2<f32>, fertility: f32, big: f32, n1: f32) -> vec3<f32> {
    let straw = tone(vec3<f32>(0.54, 0.51, 0.31));
    let fresh = tone(vec3<f32>(0.40, 0.49, 0.19));
    let lush = tone(vec3<f32>(0.28, 0.43, 0.165));
    let deep = tone(vec3<f32>(0.19, 0.33, 0.14));
    // Patches a few meters across, their edges frayed by the finer noise.
    let patches = vnoise(xz * 0.17 + 41.0) + (n1 - 0.5) * 0.35;
    let l = clamp(fertility * 1.1 + (big - 0.5) * 0.6 + (n1 - 0.5) * 0.15 + (patches - 0.5) * 0.2, 0.0, 1.0);
    var c = mix(straw, fresh, smoothstep(0.0, 0.5, l));
    c = mix(c, lush, smoothstep(0.38, 0.8, l));
    // Darker, bluer grass (sedge, clover) in patches of its own, and drier stands in others.
    c = mix(c, deep, smoothstep(0.52, 0.74, patches) * (0.1 + 0.35 * l));
    c = mix(c, straw, (1.0 - smoothstep(0.2, 0.42, patches)) * 0.2 * (1.0 - 0.6 * l));
    return c;
}

/// Where the ground dips and the growth is rank, 0 to 1: less of the sky's light gets in there, and
/// rain gathers. Broad, or shaded slopes look lumpy, like clipped hedge. Gives the land some shape when no sun does, by night and under storm clouds.
fn dips(big: f32, n1: f32) -> f32 {
    return 1.0 - smoothstep(0.32, 0.66, big + (n1 - 0.5) * 0.12);
}

/// The share of the sky's light that reaches the ground.
fn open_sky(slope: f32, dip: f32) -> f32 {
    return (1.0 - 0.25 * dip) * (1.0 - 0.2 * smoothstep(0.02, 0.35, slope));
}

/// How dark wet ground is, and how rough, given its own roughness when dry: soaked in the dips.
fn wet_shade(wetness: f32, dip: f32) -> f32 {
    return 1.0 - (0.24 + 0.2 * dip) * wetness;
}
fn wet_rough(rough: f32, wetness: f32, dip: f32) -> f32 {
    return mix(rough, 0.62 - 0.22 * dip, wetness);
}

/// Bare rock, 0 to 1: steep slopes and high ground. `height01` is the height as a fraction of
/// the terrain's.
fn rock_cover(slope: f32, height01: f32, big: f32, n1: f32, n2: f32) -> f32 {
    let rough = (n1 - 0.5) * 0.16 + (n2 - 0.5) * 0.07;
    return clamp(
        smoothstep(0.29, 0.37, slope + rough) + smoothstep(0.84, 0.94, height01 + (big - 0.5) * 0.4 + rough * 0.4),
        0.0, 1.0);
}

/// Sand, 0 to 1: a band above the waterline that varies along the coast.
fn sand_cover(above: f32, slope: f32, big: f32, n1: f32, n2: f32) -> f32 {
    let beach_top = 0.6 + 1.0 * big + 0.35 * n1 + 0.25 * (n2 - 0.5);
    return (1.0 - smoothstep(beach_top - 0.16, beach_top + 0.16, above)) * (1.0 - smoothstep(0.3, 0.45, slope));
}
