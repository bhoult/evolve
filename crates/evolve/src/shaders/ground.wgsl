// What the land looks like, shared by the ground (terrain.wgsl) and the blades of grass standing
// on it (grass.wgsl), so the blades are the color of the meadow they grow from.
#define_import_path evolve::ground

#import evolve::env::{env, vnoise, gnoise, hash_u, grad2}

fn tone(c: vec3<f32>) -> vec3<f32> {
    return pow(c, vec3<f32>(2.2));
}

/// 1 while noise of frequency `f` (per meter) is well resolved, fading to 0 before it aliases.
/// `px` is meters per pixel.
fn band(px: f32, f: f32) -> f32 {
    return 1.0 - smoothstep(0.25 / f, 0.6 / f, px);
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

/// Short blades lying every way, laid over one another, as turf looks from close by: how light it is
/// at a spot, 0.5 on average, dark in the gaps. `p` in blades: one starts in each unit cell.
fn mown(p: vec2<f32>) -> f32 {
    let c = vec2<i32>(floor(p));
    let f = fract(p);
    var light = 0.22;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let r = cell_rand(c + vec2<i32>(x, y));
            let to = f - vec2<f32>(f32(x), f32(y)) - r.xy;
            let way = normalize(vec2<f32>(r.z - 0.5, fract(r.x * 7.3) - 0.48));
            let along = dot(to, way) * 1.25;
            let across = abs(dot(to, vec2<f32>(-way.y, way.x)));
            let wide = 0.19 * (1.0 - along * along);
            let over = 1.0 - smoothstep(wide * 0.6, wide, across);
            // Paler toward the tip.
            light = mix(light, 0.42 + 0.3 * fract(r.y * 5.7) + 0.12 * along, over * step(0.0, wide));
        }
    }
    return light;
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
/// the terrain's. Its edge is frayed at every size: by noise a few meters across (`rock_edge`), seen
/// from any height, and finer from closer by. `soft` is how gradual it is: ROCK_EDGE underfoot.
fn rock_cover(slope: f32, height01: f32, big: f32, edge: f32, n1: f32, n2: f32, soft: f32) -> f32 {
    let rough = (edge - 0.5) * 0.36 + (n1 - 0.5) * 0.26 + (n2 - 0.5) * 0.1;
    // (Not on gentle ground, where the odd spot of it looked like a stain.)
    let steep = slope + rough * smoothstep(0.12, 0.27, slope);
    return clamp(
        smoothstep(0.33 - soft, 0.33 + soft, steep) + smoothstep(0.84, 0.95, height01 + (big - 0.5) * 0.4 + rough * 0.7),
        0.0, 1.0);
}

const ROCK_EDGE: f32 = 0.05;

fn rock_edge(xz: vec2<f32>) -> f32 {
    return gnoise(xz * 0.31 + 17.0);
}

/// Sand, 0 to 1: a band above the waterline that varies along the coast.
fn sand_cover(above: f32, slope: f32, big: f32, n1: f32, n2: f32) -> f32 {
    let beach_top = 0.6 + 1.0 * big + 0.35 * n1 + 0.25 * (n2 - 0.5);
    return (1.0 - smoothstep(beach_top - 0.16, beach_top + 0.16, above)) * (1.0 - smoothstep(0.3, 0.45, slope));
}

/// Texels along a side of the near map of shade. Must match shade.rs.
const SHADE_NEAR: i32 = 512;

/// Three texels of the near map in a row, from the `i`th: they're four to a word, so in two at most.
fn shade_near(i: i32) -> vec3<f32> {
    let here = env.shade[i / 4];
    let next = env.shade[(i + 2) / 4];
    let k = vec3<i32>(i, i + 1, i + 2);
    let word = select(vec3<u32>(here), vec3<u32>(next), k / 4 > vec3<i32>(i / 4));
    return vec3<f32>((word >> (vec3<u32>(k % 4) * 8u)) & vec3<u32>(255u)) / 255.0;
}

fn shade_far(i: i32) -> vec3<f32> {
    return unpack4x8unorm(env.shade[SHADE_NEAR * SHADE_NEAR / 4 + i]).xyz;
}

/// How far inside the near map a spot is, in texels; less than nothing outside or with none.
fn in_near_map(q: vec2<f32>) -> f32 {
    return select(-1.0, min(min(q.x, q.y), f32(SHADE_NEAR) - max(q.x, q.y)) - 2.0, env.shade_near.w > 0.0);
}

/// What stands on the ground around a spot keeps from it (shade.rs), 0 to 1 each: x the sky, by the
/// crowns of trees; y the sky, by low things beside it (bushes, stones, trunks, creatures); z the
/// sun or moon, by the shadows of crowns. `px` is meters per pixel there.
fn standing(xz: vec2<f32>, px: f32) -> vec3<f32> {
    let far = env.shade_far;
    if (far.y < 2.0) {
        return vec3<f32>(0.0);
    }
    let g = clamp((xz - far.x) * far.z - 0.5, vec2<f32>(0.0), vec2<f32>(far.y - 1.001));
    let c = vec2<i32>(g);
    let f = g - vec2<f32>(c);
    let n = i32(far.y);
    let k = c.y * n + c.x;
    var dark = mix(mix(shade_far(k), shade_far(k + 1), f.x), mix(shade_far(k + n), shade_far(k + n + 1), f.x), f.y);
    // Finer near the camera, blending into the far map at its edges.
    let near = env.shade_near;
    let q = (xz - near.xy) * near.z;
    let edge = in_near_map(q);
    if (edge > 0.0) {
        // Quadratic B-spline over 3 by 3 texels: straight between them, close up its squares showed.
        let m = vec2<i32>(q);
        let d = q - vec2<f32>(m) - 0.5;
        let wx = vec3<f32>(0.5 * (0.5 - d.x) * (0.5 - d.x), 0.75 - d.x * d.x, 0.5 * (0.5 + d.x) * (0.5 + d.x));
        let row = m.y * SHADE_NEAR + m.x - 1;
        var low = dot(wx, shade_near(row));
        // (From where a texel is a pixel or so, the row alone does.)
        if (px < 0.1) {
            let wz = vec3<f32>(0.5 * (0.5 - d.y) * (0.5 - d.y), 0.75 - d.y * d.y, 0.5 * (0.5 + d.y) * (0.5 + d.y));
            low = low * wz.y + dot(wx, shade_near(row - SHADE_NEAR)) * wz.x + dot(wx, shade_near(row + SHADE_NEAR)) * wz.z;
        }
        dark.y = mix(dark.y, low, min(edge / 48.0, 1.0) * near.w);
    }
    return dark * env.shade_deep.xyz;
}

/// The same for a blade of grass or a bush, of which there are very many: from the nearest texels.
fn standing_there(xz: vec2<f32>) -> vec3<f32> {
    let far = env.shade_far;
    if (far.y < 2.0) {
        return vec3<f32>(0.0);
    }
    let c = vec2<i32>(clamp((xz - far.x) * far.z, vec2<f32>(0.0), vec2<f32>(far.y - 1.0)));
    var dark = shade_far(c.y * i32(far.y) + c.x);
    let q = (xz - env.shade_near.xy) * env.shade_near.z;
    let edge = in_near_map(q);
    if (edge > 0.0) {
        let i = i32(q.y) * SHADE_NEAR + i32(q.x);
        let low = f32((env.shade[i / 4] >> (u32(i % 4) * 8u)) & 255u) / 255.0;
        dark.y = mix(dark.y, low, min(edge / 48.0, 1.0) * env.shade_near.w);
    }
    return dark * env.shade_deep.xyz;
}

/// The share of the sky's light left at a spot, by its `standing`.
fn sky_left(dark: vec3<f32>) -> f32 {
    return (1.0 - dark.x) * (1.0 - dark.y);
}

/// The share of the sun's light left there. Its real shadows are apart from this: it's what the
/// leaves and bodies close by keep from the ground all round, without which nothing seemed to stand
/// firmly in full sun.
fn sun_left(dark: vec3<f32>) -> f32 {
    return mix(1.0, sky_left(dark), 0.45);
}

/// Meadow grown under trees: thinner, over brown litter and moss.
fn under_trees(meadow: vec3<f32>, dark: vec3<f32>, n1: f32, n2: f32) -> vec3<f32> {
    let k = litter(dark, n1);
    if (k <= 0.0) {
        return meadow;
    }
    let bed = mix(tone(vec3<f32>(0.33, 0.27, 0.15)), tone(vec3<f32>(0.27, 0.32, 0.13)), smoothstep(0.35, 0.65, n2));
    return mix(meadow, bed, k);
}

/// How much of the ground is litter, by how thick the crowns stand over it.
fn litter(dark: vec3<f32>, n1: f32) -> f32 {
    return smoothstep(0.28, 0.62, dark.x + (n1 - 0.5) * 0.25) * env.shade_deep.w;
}

/// The earth where the land is cut off at the side of the map (cut.wgsl): turf and dark
/// topsoil with roots hanging in it, clay with stones, then beds of rock, wet where the sea reaches.
/// `u` is how far along the cut `p` is, `under` how far below the turf, `px` meters per pixel.
fn cut_earth(p: vec3<f32>, u: f32, under: f32, px: f32) -> vec3<f32> {
    let above = p.y - env.world.x;
    let q = vec2<f32>(u, p.y);
    let n1 = gnoise(q * 0.8);
    let n2 = mix(0.5, gnoise(q * 4.3), band(px, 4.3));
    let n3 = mix(0.5, gnoise(q * 13.0), band(px, 13.0));

    // Beds of rock, tilted and folded as the ones on the hills are, each its own shade, a lip of
    // light along its top and a dark seam under it.
    let level = dot(p, vec3<f32>(0.14, 1.0, 0.09)) * 1.3 + (vnoise(p.xz * 0.045 + 7.0) - 0.5) * 6.0 + (n1 - 0.5) * 0.4;
    let s = level + 0.36 * sin(level * 2.3);
    let bed = i32(floor(s));
    let f = fract(s);
    let own = cell_rand(vec2<i32>(bed, 23));
    let along = u * 0.55 + f32(bed) * 0.37 + (n2 - 0.5) * 0.25;
    let block = cell_rand(vec2<i32>(bed, i32(floor(along)) + 100));
    let tint = 0.12 + 0.7 * own.x + (block.x - 0.5) * 0.2 + (n1 - 0.5) * 0.5 + (n2 - 0.5) * 0.4 + (n3 - 0.5) * 0.4;
    var earth = mix(tone(vec3<f32>(0.33, 0.29, 0.25)), tone(vec3<f32>(0.62, 0.55, 0.45)), clamp(tint, 0.0, 1.0));
    earth *= mix(vec3<f32>(1.0), vec3<f32>(1.22, 0.95, 0.70), step(0.6, own.y) * 0.8);
    earth *= 1.0 + 0.10 * sin(s * 27.0 + (n1 - 0.5) * 9.0) * band(px, 7.0) * step(0.4, own.z);
    let joint = smoothstep(0.455, 0.49, abs(fract(along) - 0.5)) * step(0.45, block.y) * band(px, 4.0);
    let seam = (1.0 - smoothstep(0.0, 0.16, f)) * band(px, 1.6);
    earth *= (1.0 - 0.55 * max(seam, joint)) * (1.0 + 0.22 * smoothstep(0.7, 0.95, f) * band(px, 1.6));

    // Clay, thicker here and thinner there, with stones in it, more of them lower down.
    let deep = 0.7 + 1.5 * vnoise(vec2<f32>(u * 0.11, 3.0)) + (n1 - 0.5) * 0.5;
    if (under < deep + 0.4) {
        let down = clamp(under / deep, 0.0, 1.0);
        var soil = mix(tone(vec3<f32>(0.36, 0.26, 0.16)), tone(vec3<f32>(0.52, 0.41, 0.27)), down) * (0.75 + 0.35 * n2 + 0.3 * (n3 - 0.5));
        let stone = nearest_point(q * vec2<f32>(2.0, 2.7));
        let size = 0.16 + 0.2 * fract(stone.w * 7.0);
        let is_stone = (1.0 - smoothstep(size - 0.05, size, stone.z)) * step(mix(0.95, 0.5, down), stone.w) * band(px, 3.0);
        // Lit from above, in shade below.
        soil = mix(soil, tone(vec3<f32>(0.55, 0.51, 0.45)) * (0.85 - 1.6 * stone.y), is_stone);
        soil = mix(soil, tone(vec3<f32>(0.19, 0.13, 0.08)), 1.0 - smoothstep(0.2, 0.55, under + (n2 - 0.5) * 0.3));
        // Roots, tapering as they go down.
        let c = floor(u / 0.9);
        let r = cell_rand(vec2<i32>(i32(c), 5));
        let long = 0.5 + 1.5 * r.y;
        let thick = 0.05 * (1.0 - under / long);
        if (thick > 0.0 && r.z > 0.3) {
            let at = (c + 0.2 + 0.6 * r.x) * 0.9 + (vnoise(vec2<f32>(p.y * 2.3, c * 7.0)) - 0.5) * 0.3;
            let root = 1.0 - smoothstep(thick * 0.6, thick + px, abs(u - at));
            soil = mix(soil, tone(vec3<f32>(0.47, 0.37, 0.25)), root * 0.8 * band(px, 3.0));
        }
        soil = mix(soil, tone(vec3<f32>(0.25, 0.33, 0.13)), 1.0 - smoothstep(0.05, 0.14, under + (n3 - 0.5) * 0.12));
        earth = mix(soil, earth, smoothstep(deep - 0.12, deep + 0.12, under + (n2 - 0.5) * 0.4));
    }

    // Water seeping out over the rock, and the sea's reach, dark and a little green.
    let seep = smoothstep(0.6, 0.75, vnoise(vec2<f32>(u * 0.9, above * 0.3 + 2.0))) * smoothstep(0.8, 1.4, under / deep);
    earth *= 1.0 - 0.18 * seep * band(px, 1.2);
    let reach = 0.55 + 0.9 * env.sea.y + (n1 - 0.5) * 0.4;
    let wet = 1.0 - smoothstep(reach * 0.55, reach, above);
    earth = mix(earth, earth * vec3<f32>(0.42, 0.47, 0.38), wet);
    return earth;
}
