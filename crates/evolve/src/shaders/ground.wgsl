// What the land looks like, shared by the ground (terrain.wgsl) and the blades of grass standing
// on it (grass.wgsl), so the blades are the color of the meadow they grow from.
#define_import_path evolve::ground

#import evolve::env::{env, vnoise, hash_u}

fn tone(c: vec3<f32>) -> vec3<f32> {
    return pow(c, vec3<f32>(2.2));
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
/// it's rich, in patches of different grasses with visible edges. `big` and `n1` are the
/// terrain's broad and meter-sized noise.
fn meadow(xz: vec2<f32>, fertility: f32, big: f32, n1: f32) -> vec3<f32> {
    let straw = tone(vec3<f32>(0.59, 0.56, 0.30));
    let fresh = tone(vec3<f32>(0.42, 0.50, 0.19));
    let lush = tone(vec3<f32>(0.25, 0.43, 0.14));
    let deep = tone(vec3<f32>(0.16, 0.31, 0.11));
    // Patches a few meters across, their edges frayed by the finer noise.
    let patches = vnoise(xz * 0.17 + 41.0) + (n1 - 0.5) * 0.35;
    let l = clamp(fertility * 1.1 + (big - 0.5) * 1.0 + (n1 - 0.5) * 0.35 + (patches - 0.5) * 0.3, 0.0, 1.0);
    var c = mix(straw, fresh, smoothstep(0.05, 0.42, l));
    c = mix(c, lush, smoothstep(0.38, 0.8, l));
    // Darker, bluer grass (sedge, clover) in patches of its own, and drier stands in others.
    c = mix(c, deep, smoothstep(0.56, 0.66, patches) * (0.12 + 0.38 * l));
    c = mix(c, straw, (1.0 - smoothstep(0.26, 0.36, patches)) * 0.28 * (1.0 - 0.6 * l));
    return c;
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
