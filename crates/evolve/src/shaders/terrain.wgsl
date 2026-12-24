// Island ground: beaches, wet sand, sea floor with caustics, grass and rock, with noise detail,
// rain wetness and moving cloud shadows. The vertex color's red channel carries fertility, the
// green channel how much creatures have dug or piled the ground there (0 untouched, 1 a lot),
// the blue channel is 1 where it was dug out rather than piled up, and alpha is how trampled it
// is. Water standing or running on the ground (m) and soil moisture come from the surface
// buffer, interpolated smoothly per pixel. The surface of deep water is a second mesh whose UV is
// (depth, -1). Drawn deferred (for ray-traced lighting, raytracing.rs) it only writes what the
// ground is; the lighting is worked out later.
#import evolve::ground::{meadow, rock_cover, sand_cover, tussock, tussock_shade, nearest_point, speck, cell_rand, gnoise_slope, dips, open_sky, wet_shade, wet_rough, TUSSOCKS}
#import bevy_pbr::pbr_fragment::pbr_input_from_standard_material
#ifdef PREPASS_PIPELINE
#import bevy_pbr::{
    prepass_io::{VertexOutput, FragmentOutput},
    pbr_deferred_functions::deferred_output,
}
#else
#import bevy_pbr::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    lighting::F_AB,
    mesh_view_bindings::{lights, view},
}
#endif
#import evolve::env::{env, vnoise, gnoise, fbm, cloud_shadow, sky_clear, sky_over}

// Water depth and soil moisture at each grid point, two half floats per u32 (scene.rs).
@group(#{MATERIAL_BIND_GROUP}) @binding(101) var<storage, read> surface: array<u32>;

// Where creatures stir the water; written each frame by splash.rs (the same list the sea uses).
struct Ripple {
    // x, z, start time (env clock), strength
    a: vec4<f32>,
    // size of what made it (m), foam, how far it reaches right now squared, unused
    b: vec4<f32>,
}
struct Ripples {
    count: vec4<f32>,
    // The box (min x, min z, max x, max z) they all fit in.
    bounds: vec4<f32>,
    list: array<Ripple, 64>,
}
@group(#{MATERIAL_BIND_GROUP}) @binding(102) var<storage, read> ripples: Ripples;
// Must match splash.rs.
const RIPPLE_LIFE: f32 = 2.6;

/// Rings spreading from where creatures move through a lake, pond or stream: the slope they add,
/// and foam where the surface was broken hard. `fw` is meters per pixel. As water.wgsl's.
fn creature_ripples(p: vec2<f32>, t: f32, fw: f32) -> vec3<f32> {
    let rb = ripples.bounds;
    if (ripples.count.x < 0.5 || fw > 0.6 || any(p < rb.xy) || any(p > rb.zw)) {
        return vec3<f32>(0.0);
    }
    var g = vec2<f32>(0.0);
    var foam = 0.0;
    let n = min(u32(ripples.count.x), 64u);
    for (var i = 0u; i < n; i++) {
        let r = ripples.list[i];
        let to = p - r.a.xy;
        let d2 = dot(to, to);
        let age = t - r.a.z;
        if (d2 > r.b.z || age < 0.0 || age > RIPPLE_LIFE) {
            continue;
        }
        let size = r.b.x;
        let lambda = 0.22 + 0.2 * size;
        let front = size * 0.5 + (0.45 + 0.35 * size) * age;
        let d = sqrt(d2);
        let x = d - front;
        let width = select(lambda * (0.9 + 1.3 * age), lambda * 0.45, x > 0.0);
        let shape = exp(-x * x / (width * width));
        let fade = (1.0 - age / RIPPLE_LIFE) * (1.0 - age / RIPPLE_LIFE);
        let spread = inverseSqrt(1.0 + 2.0 * front);
        let resolved = 1.0 - smoothstep(lambda * 0.12, lambda * 0.5, fw);
        let slope = r.a.w * 0.35 * fade * spread * resolved * shape * sin(6.2831853 / lambda * x);
        g += to / max(d, 1e-3) * slope;
        let core = 1.0 - smoothstep(size * 0.2, size * 0.6 + 0.1, d);
        foam = max(foam, r.b.y * (core * exp(-age * 2.5) + 0.5 * exp(-age * 1.6) * exp(-x * x / 0.02)));
    }
    return vec3<f32>(g, foam);
}

/// Two sizes of ripple around a spot, `carried` along with the water: the slope they add. Each
/// fades out before it's fine enough to alias. `size` is how steep the smaller and the larger are.
fn ripples_at(xz: vec2<f32>, carried: vec2<f32>, seen: vec2<f32>, size: vec2<f32>) -> vec2<f32> {
    var g = vec2<f32>(0.0);
    if (seen.x > 0.0) {
        let q = xz * 2.3 - carried;
        g += (vec2<f32>(vnoise(q), vnoise(q + 17.3)) - 0.5) * size.x * seen.x;
    }
    if (seen.y > 0.0) {
        let q = xz * 0.9 - carried * 0.6;
        g += (vec2<f32>(vnoise(q + 5.1), vnoise(q + 23.7)) - 0.5) * size.y * seen.y;
    }
    return g;
}

/// Seconds a set of ripples is carried downstream before it gives way to a fresh one.
const CARRY: f32 = 2.4;

/// Ripples on lakes, ponds and streams: `flow` is how fast and which way the water runs. It
/// differs from spot to spot, so ripples carried for long would be torn to static. Two sets take
/// turns instead, each fading out and starting over while the other shows. Still water needs one.
fn water_ripples(xz: vec2<f32>, flow: vec2<f32>, t: f32, px: f32, size: vec2<f32>) -> vec2<f32> {
    let seen = vec2<f32>(band(px, 2.3), band(px, 0.9));
    let breeze = vec2<f32>(t * 0.05, 0.0);
    if (dot(flow, flow) < 1e-6) {
        return ripples_at(xz, breeze, seen, size);
    }
    let turn = t / CARRY;
    let a = fract(turn);
    let b = fract(turn + 0.5);
    let show = 1.0 - abs(2.0 * a - 1.0);
    // Each time around at another place in the noise, so the same ripples don't come back.
    let place_a = (floor(turn) % 64.0) * vec2<f32>(5.3, 3.7);
    let place_b = (floor(turn + 0.5) % 64.0) * vec2<f32>(5.3, 3.7) + 41.0;
    let g = ripples_at(xz, breeze + flow * (a - 0.5) * CARRY + place_a, seen, size) * show
        + ripples_at(xz, breeze + flow * (b - 0.5) * CARRY + place_b, seen, size) * (1.0 - show);
    // Two sets half and half would even each other out.
    return g / length(vec2<f32>(show, 1.0 - show));
}

fn surface_point(i: i32, j: i32, res: i32) -> vec2<f32> {
    let ii = clamp(i, 0, res - 1);
    let jj = clamp(j, 0, res - 1);
    return unpack2x16float(surface[ii * res + jj]);
}

/// Catmull-Rom weights for the four points around a fraction t of the way between the middle two.
fn catmull_rom(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2);
}

/// Water depth (m) and soil moisture at a spot, interpolated smoothly over the 4x4 grid points
/// around it (bicubic), so stream banks curve instead of following the triangles. Kept within
/// the four nearest points' range, so a stream's edge can't ring below zero or above its depth.
fn surface_at(xz: vec2<f32>) -> vec2<f32> {
    let size = env.world.y;
    let res = i32(env.world.z);
    if (res < 3 || arrayLength(&surface) < u32(res * res)) {
        return vec2<f32>(0.0);
    }
    let n = f32(res - 1);
    let g = clamp((xz / size + 0.5) * n, vec2<f32>(0.0), vec2<f32>(n));
    let j = min(i32(floor(g.x)), res - 2);
    let i = min(i32(floor(g.y)), res - 2);
    let f = g - vec2<f32>(f32(j), f32(i));
    let wx = catmull_rom(f.x);
    let wz = catmull_rom(f.y);
    var acc = vec2<f32>(0.0);
    var lo = vec2<f32>(1e9);
    var hi = vec2<f32>(-1e9);
    for (var a = 0; a < 4; a++) {
        var row = vec2<f32>(0.0);
        for (var b = 0; b < 4; b++) {
            let v = surface_point(i + a - 1, j + b - 1, res);
            row += v * wx[b];
            if (a == 1 || a == 2) && (b == 1 || b == 2) {
                lo = min(lo, v);
                hi = max(hi, v);
            }
        }
        acc += row * wz[a];
    }
    return clamp(acc, lo, hi);
}

fn lin(c: vec3<f32>) -> vec3<f32> {
    return pow(c, vec3<f32>(2.2));
}

fn caustics(p: vec2<f32>, t: f32) -> f32 {
    let a = vnoise(p * 1.4 + vec2<f32>(t * 0.35, t * 0.2));
    let b = vnoise(p * 1.4 * 1.31 + vec2<f32>(-t * 0.27, t * 0.31) + 7.3);
    let line = 1.0 - abs(a - b) * 3.0;
    return pow(clamp(line, 0.0, 1.0), 5.0);
}

/// 1 while noise of frequency `f` (per meter) is well resolved, fading to 0 before it aliases.
fn band(px: f32, f: f32) -> f32 {
    return 1.0 - smoothstep(0.25 / f, 0.6 / f, px);
}

/// Triplanar noise: projected along whichever axes the ground faces, so cliffs don't smear it.
fn ground_noise(p: vec3<f32>, w: vec3<f32>, f: f32) -> f32 {
    var v = 0.0;
    if (w.y > 0.0) {
        v += gnoise(p.xz * f) * w.y;
    }
    if (w.x > 0.0) {
        v += gnoise(p.zy * f + 13.7) * w.x;
    }
    if (w.z > 0.0) {
        v += gnoise(p.xy * f + 31.1) * w.z;
    }
    return v;
}

/// The slope of `ground_noise` in space.
fn ground_noise_slope(p: vec3<f32>, w: vec3<f32>, f: f32) -> vec3<f32> {
    var g = vec3<f32>(0.0);
    if (w.y > 0.0) {
        let s = gnoise_slope(p.xz * f) * w.y;
        g += vec3<f32>(s.x, 0.0, s.y);
    }
    if (w.x > 0.0) {
        let s = gnoise_slope(p.zy * f + 13.7) * w.x;
        g += vec3<f32>(0.0, s.y, s.x);
    }
    if (w.z > 0.0) {
        g += vec3<f32>(gnoise_slope(p.xy * f + 31.1) * w.z, 0.0);
    }
    return g * f;
}

/// `ground_noise` as far off as it can be made out, and its average past that.
fn ground_detail(p: vec3<f32>, w: vec3<f32>, f: f32, seen: f32) -> f32 {
    if (seen <= 0.0) {
        return 0.5;
    }
    return mix(0.5, ground_noise(p, w, f), seen);
}

/// Clods and pebbles of bare earth: a factor on its color.
fn crumbs(xz: vec2<f32>, px: f32) -> f32 {
    let seen = band(px, 9.0);
    if (seen <= 0.0) {
        return 1.0;
    }
    let clod = nearest_point(xz * 6.5);
    let stone = speck(xz * 4.0);
    let pebble = (1.0 - smoothstep(0.1, 0.14, length(stone.xy))) * step(0.8, stone.z);
    return 1.0 + (((0.45 - clod.z) * 0.9 + (clod.w - 0.5) * 0.35) * (1.0 - pebble) + 0.55 * pebble) * seen;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, is_front);
    let p = in.world_position.xyz;
    let n = normalize(in.world_normal);
    let wl = env.world.x;
    let th = max(env.world.w, 1.0);
    let above = p.y - wl;
    let fert = in.color.r;
    let t = env.misc.w;
    let slope = 1.0 - n.y;

    // Meters per pixel: each noise octave fades out before its cells shrink below a few pixels.
    let px = length(fwidth(p));
    let mid = band(px, 0.8);
    let fine = band(px, 4.3);

    // Triplanar weights, sharpened so mostly one projection is sampled: on anything less steep than
    // about 25 degrees only the one from above, which is what the blades of grass go by too.
    var tw = pow(abs(n), vec3<f32>(4.0));
    tw = max(tw / (tw.x + tw.y + tw.z) - 0.05, vec3<f32>(0.0));
    tw = tw / (tw.x + tw.y + tw.z);

    let big = fbm(p.xz * 0.035, 3);
    let n1 = ground_detail(p, tw, 0.8, mid);
    let n2 = ground_detail(p, tw, 4.3, fine);
    let n3 = ground_detail(p, tw, 13.0, band(px, 13.0));

    let sand_dry = lin(vec3<f32>(0.84, 0.77, 0.60));
    let sand_wet = lin(vec3<f32>(0.52, 0.45, 0.34));
    let seabed = lin(vec3<f32>(0.66, 0.62, 0.48));
    let seabed_deep = lin(vec3<f32>(0.30, 0.34, 0.30));
    // Land: grass by fertility in patches and tussocks, rock on steep slopes and high ground.
    let rockiness = rock_cover(slope, above / th, big, n1, n2);
    let sandy = sand_cover(above, slope, big, n1, n2);
    // Close up there's much to work out, and only where grass shows.
    let turf = rockiness < 1.0 && sandy < 1.0;
    var grass = meadow(p.xz, fert, big, n1);
    // The sky's light in the gaps between tussocks.
    var gaps = 1.0;
    grass *= 0.82 + 0.28 * n2 + 0.24 * (n3 - 0.5);
    let tufts = band(px, TUSSOCKS * 1.4);
    if (tufts > 0.0 && turf) {
        let tuft = tussock(p.xz, n1, n2);
        grass *= 1.0 + tussock_shade(tuft) * tufts;
        gaps -= 0.35 * smoothstep(0.3, 0.75, tuft.z) * tufts * (1.0 - rockiness) * (1.0 - sandy);
        // Dead leaves lie about where the growth is rank.
        let leaf = speck(p.xz * 5.0);
        let litter = band(px, 9.0) * smoothstep(0.5, 0.75, fert + (big - 0.5)) * step(0.84, leaf.z);
        if (litter > 0.0) {
            let shape = 1.0 - smoothstep(0.13, 0.19, length(leaf.xy * vec2<f32>(1.0, 1.0 + leaf.z)));
            let brown = mix(lin(vec3<f32>(0.27, 0.23, 0.12)), lin(vec3<f32>(0.46, 0.40, 0.19)), fract(leaf.z * 37.0));
            grass = mix(grass, brown, shape * litter * 0.75);
        }
    }
    // Closer, a grain of blades, coarser and then finer.
    let grain = band(px, 18.0);
    if (grain > 0.0 && turf) {
        let blades = vnoise(p.xz * vec2<f32>(21.0, 13.0)) * 0.5 + vnoise(p.xz * vec2<f32>(11.0, 24.0) + 5.0) * 0.5;
        grass *= 1.0 + (blades - 0.5) * 0.5 * grain;
    }
    let closeup = band(px, 40.0);
    if (closeup > 0.0 && turf) {
        let blades = vnoise(p.xz * vec2<f32>(48.0, 31.0)) * 0.6 + vnoise(p.xz * vec2<f32>(23.0, 61.0)) * 0.4;
        grass *= 1.0 + (blades - 0.5) * 0.6 * closeup;
    }
    // How far the rock's ledges and the sand's ripples tilt the surface; added to the bumps below.
    var relief = vec3<f32>(0.0);
    var col = grass;
    if (rockiness > 0.0) {
        // Beds of rock, gently tilted and folded, of uneven thickness: each its own shade, jutting
        // out at its top and undercut below, with finer layers in it and a slanting crack here and
        // there.
        let bed_up = vec3<f32>(0.14, 1.0, 0.09);
        let level = dot(p, bed_up) * 1.5 + (big - 0.5) * 5.0 + (n1 - 0.5) * 0.45;
        let s = level + 0.36 * sin(level * 2.3);
        let bed = floor(s);
        let f = s - bed;
        let crisp = band(px, 2.6);
        let along = select(p.x, p.z, abs(n.x) > abs(n.z)) * 0.8 + (n2 - 0.5) * 0.5 + bed * 0.37 + f * 0.7;
        let shade = cell_rand(vec2<i32>(i32(bed), 11));
        let block = cell_rand(vec2<i32>(i32(bed), i32(floor(along)) + 100));
        let tone = 0.42 + ((shade.x - 0.5) * 0.7 + (block.x - 0.5) * 0.12) * crisp + (n2 - 0.5) * 0.9 + (n3 - 0.5) * 0.7;
        var rock = mix(lin(vec3<f32>(0.37, 0.35, 0.33)), lin(vec3<f32>(0.63, 0.59, 0.52)), clamp(tone, 0.0, 1.0));
        // Some beds are rusty.
        rock = mix(rock, rock * vec3<f32>(1.22, 0.98, 0.74), step(0.7, shade.y) * 0.8 * crisp);
        // The gap under a bed opens and closes along it.
        let open_here = smoothstep(0.3, 0.62, vnoise(vec2<f32>(along * 1.7, bed * 5.3)));
        let seam = (1.0 - smoothstep(0.0, 0.05 + 0.12 * open_here, f)) * (0.3 + 0.7 * open_here);
        let layers = sin(s * 32.0 + (n1 - 0.5) * 14.0 + (n2 - 0.5) * 3.0) * band(px, 8.0);
        rock *= 1.0 + 0.09 * layers * smoothstep(0.35, 0.65, n1 + shade.z - 0.5);
        let joint_at = abs(fract(along) - 0.5);
        let joint = smoothstep(0.46, 0.49, joint_at) * step(0.72, block.y) * band(px, 7.0);
        rock *= 1.0 - 0.5 * max(seam, joint) * crisp;
        rock *= 1.0 + 0.16 * smoothstep(0.72, 0.95, f) * crisp;
        // Lichen on the faces that get the rain.
        let lichen = smoothstep(0.58, 0.68, n1 + (n3 - 0.5) * 0.3) * smoothstep(0.45, 0.8, n.y);
        rock = mix(rock, lin(vec3<f32>(0.47, 0.49, 0.33)), lichen * 0.45);
        // Bare earth and shade where the turf breaks off at the rock's edge.
        let rim = rockiness * (1.0 - rockiness) * 4.0;
        col = mix(grass, rock, rockiness);
        col = mix(col, lin(vec3<f32>(0.27, 0.21, 0.14)), rim * 0.55 * mid);
        relief += bed_up * (smoothstep(0.6, 1.0, f) - (1.0 - smoothstep(0.0, 0.3, f))) * 0.45 * crisp * rockiness;
    }
    var rough = mix(0.95, 0.82, rockiness);

    // Beach: sand paler where it's drier, blown into ripples, with grit, bits of shell and, above
    // the reach of the waves, a line of weed they left.
    let wash = 0.25 + env.sea.y * 0.7;
    if (sandy > 0.0 && above > -0.3) {
        var sand = sand_dry * (0.86 + 0.14 * n2 + 0.16 * (n3 - 0.5)) * (0.94 + 0.12 * smoothstep(0.3, 1.2, above));
        let blown = band(px, 2.8) * smoothstep(wash, wash + 0.25, above) * sandy
            * smoothstep(0.35, 0.6, vnoise(p.xz * 0.22 + 9.0));
        if (blown > 0.0) {
            let dir = vec2<f32>(0.91, 0.42);
            let a = dot(p.xz, dir) * 17.5 + vnoise(p.xz * 0.55) * 9.0 + (n1 - 0.5) * 3.0;
            // Sharper at the crest than in the trough.
            let wave = sin(a + 0.45 * sin(a));
            sand *= 1.0 + 0.075 * wave * blown;
            relief += vec3<f32>(dir.x, 0.0, dir.y) * cos(a) * 0.17 * blown;
        }
        let grit = speck(p.xz * 6.0);
        let shell = (1.0 - smoothstep(0.08, 0.13, length(grit.xy))) * step(0.86, grit.z) * band(px, 14.0);
        sand = mix(sand, select(lin(vec3<f32>(0.45, 0.40, 0.34)), lin(vec3<f32>(0.93, 0.89, 0.82)), grit.z > 0.94), shell * 0.8);
        let left_at = wash + 0.1 + 0.16 * (vnoise(p.xz * 0.35 + 3.0) - 0.5) + 0.06 * (n1 - 0.5);
        let weed = (1.0 - smoothstep(0.015, 0.07, abs(above - left_at))) * smoothstep(0.4, 0.62, vnoise(p.xz * 1.3) * 0.6 + n2 * 0.4 + (n3 - 0.5) * 0.4);
        sand = mix(sand, lin(vec3<f32>(0.24, 0.20, 0.12)), weed * 0.65 * band(px, 7.0));
        col = mix(col, sand, sandy);
    }
    rough = mix(rough, 0.88, sandy);

    // Wet sand at the waterline, wider when the sea is rough.
    let wet_top = wash + 0.08 * (n1 - 0.5);
    let wet = 1.0 - smoothstep(wet_top * 0.45, wet_top, above);
    col = mix(col, sand_wet * (0.9 + 0.2 * n2), wet * max(sandy, 0.5));
    rough = mix(rough, 0.45, wet);

    // Sea floor: sand turning darker and greener with depth, caustics in the shallows.
    if (above < 0.0) {
        let d = -above;
        let floor_col = mix(seabed, seabed_deep, smoothstep(1.5, 9.0, d + (big - 0.5) * 3.0)) * (0.9 + 0.2 * n2);
        col = mix(col, floor_col, smoothstep(0.0, 0.8, d));
        let c = caustics(p.xz, t) * exp(-d * 0.35) * smoothstep(0.0, 0.5, d) * env.sun.w
            * (1.0 - env.weather.x * 0.7) * smoothstep(0.35, 0.1, slope);
        col *= 1.0 + 1.6 * c * band(px, 2.0);
        rough = 0.9;
    }

    // Earth creatures have dug out or piled up: bare soil, darker in pits than on heaps.
    let moved = in.color.g;
    if (moved > 0.01 && above > -0.2) {
        let pit = 1.0 - 0.3 * in.color.b;
        var soil = lin(vec3<f32>(0.40, 0.30, 0.20)) * (0.85 + 0.25 * n2 + 0.25 * (n3 - 0.5)) * pit;
        soil *= crumbs(p.xz, px);
        col = mix(col, soil, smoothstep(0.0, 0.35, moved) * (1.0 - wet * 0.5));
        rough = mix(rough, 0.97, smoothstep(0.0, 0.35, moved));
    }

    // Feet wear the grass to bare earth along well-used paths, and wet paths turn to mud.
    let worn = in.color.a;
    // None of it shows on the sea floor.
    var wet_here = vec2<f32>(0.0);
    if (above > -0.25) {
        wet_here = surface_at(p.xz);
    }
    let water = wet_here.x;
    let soil_wet = wet_here.y;
    var lake = false;
#ifdef VERTEX_UVS_A
    lake = in.uv.y < -0.5;
    // Debugging the terrain's detail levels (scene.rs, `lod_tint`): ground drawn at a coarser
    // stride carries its level in UV x, tinted green, yellow, orange, red as it doubles.
    if (!lake && in.uv.x > 0.5) {
        let level = i32(in.uv.x + 0.5);
        var tints = array<vec3<f32>, 4>(vec3<f32>(0.55, 1.0, 0.55), vec3<f32>(1.0, 1.0, 0.4), vec3<f32>(1.0, 0.6, 0.25), vec3<f32>(1.0, 0.3, 0.3));
        col *= tints[clamp(level - 1, 0, 3)];
    }
#endif
    let on_land = smoothstep(0.0, 0.25, above);
    let path = smoothstep(0.08, 0.7, worn + (n1 - 0.5) * 0.15) * on_land * (1.0 - 0.7 * rockiness);
    if (path > 0.001) {
        let dirt = lin(vec3<f32>(0.45, 0.37, 0.27)) * (0.85 + 0.25 * n2 + 0.25 * (n3 - 0.5)) * crumbs(p.xz, px);
        col = mix(col, dirt, path * (1.0 - 0.5 * sandy));
        rough = mix(rough, 0.92, path);
        let mud = path * smoothstep(0.3, 0.75, max(soil_wet, env.weather.w));
        let mud_col = lin(vec3<f32>(0.20, 0.14, 0.09)) * (0.85 + 0.3 * n2);
        col = mix(col, mud_col, mud);
        // Slick, with puddles standing in its hollows.
        let puddle = smoothstep(0.55, 0.7, n1 + (n2 - 0.5) * 0.3);
        rough = mix(rough, mix(0.35, 0.08, puddle), mud);
    }

    // Rain darkens dry ground and gives it a soft sheen; soaked soil stays dark after it stops.
    let wetness = max(env.weather.w, soil_wet * 0.8) * smoothstep(-0.2, 0.3, above);
    let dip = dips(big, n1);
    col *= wet_shade(wetness, dip);
    rough = wet_rough(rough, wetness, dip);

    // Water on the ground. Its surface (ground plus depth, both linear across a triangle) has
    // its own slope, found from screen-space derivatives: about level in a pond, falling along a
    // stream. It's constant per triangle, so it only tells ponds from streams; the shading itself
    // follows the smooth ground. (Derivatives need uniform control flow: no branch before.)
    let surf = p.y + water;
    let ax = dpdx(p.xz);
    let ay = dpdy(p.xz);
    let det = ax.x * ay.y - ax.y * ay.x;
    let sx = dpdx(surf);
    let sy = dpdy(surf);
    var grad = vec2<f32>(0.0);
    if (abs(det) > 1e-8) {
        grad = vec2<f32>(ay.y * sx - ax.y * sy, ax.x * sy - ay.x * sx) / det;
    }

    // The surface of deep water: a second mesh over lakes, ponds and deep streams (scene.rs),
    // flagged by a UV of -1. Sky reflections and sun glints over a dark body, see-through
    // where it thins out at the shore. Lakes lie level (their normal is up); streams follow their
    // bed and carry their ripples downstream. See-through, so never drawn deferred.
#ifndef PREPASS_PIPELINE
    if (lake) {
        let fall = length(n.xz);
        let downhill = n.xz / max(fall, 1e-4);
        let ripple = water_ripples(p.xz, downhill * (0.3 * smoothstep(0.0, 0.02, fall) + 5.0 * fall), t, px, vec2<f32>(0.12, 0.08));
        let stirred = creature_ripples(p.xz, t, px);
        let wn_ = normalize(n + vec3<f32>(-ripple.x - stirred.x, 0.0, -ripple.y - stirred.y));
        let v = pbr.V;
        let ndv_ = clamp(dot(wn_, v), 0.0, 1.0);
        let fres = 0.02 + 0.98 * pow(1.0 - ndv_, 5.0);
        var rr = reflect(-v, wn_);
        rr.y = abs(rr.y);
        let incoming = env.ambient.rgb * 1.2 + env.sun_color.rgb * max(env.sun.y, 0.0) * 0.35
            + env.moon_color.rgb * max(env.moon.y, 0.0) * 0.35;
        let body = mix(vec3<f32>(0.03, 0.2, 0.2), vec3<f32>(0.006, 0.04, 0.065), smoothstep(0.3, 4.0, water)) * incoming;
        // The sun glitters off facets that tilt just right, as on the sea (water.wgsl), more
        // spread out where the ripples are too fine to draw.
        let hs = normalize(v + env.sun.xyz);
        let tilt = wn_.xz / max(wn_.y, 0.1) - hs.xz / max(hs.y, 0.05);
        let facets = 0.002 + 0.004 * (1.0 - band(px, 2.3));
        let mirror = 0.02 + 0.98 * pow(1.0 - max(dot(v, hs), 0.0), 5.0);
        let sparkle = mirror * exp(-dot(tilt, tilt) / (2.0 * facets)) / (6.2831853 * facets) / (4.0 * max(v.y, 0.1));
        let glint = sparkle / (1.0 + sparkle / 14.0) * smoothstep(-0.02, 0.03, env.sun.y) * cloud_shadow(p);
        // Clouds show in it, softly.
        let clear = sky_clear(rr, false);
        let mirrored = mix(clear, sky_over(clear, p, rr, 2, false), 0.6);
        // The deeper the water looked through, the less of its bed shows.
        let trans = exp(-water / max(v.y, 0.15) * 0.7);
        let foam = clamp(stirred.z, 0.0, 1.0);
        let through = max(1.0 - trans * (1.0 - fres), 0.05);
        let seen = (body * (1.0 - trans) * (1.0 - fres) + mirrored * fres + env.sun_color.rgb * glint) / through;
        let lake_col = mix(seen, incoming * 0.8, foam * 0.8);
        let alpha = max(smoothstep(0.1, 0.35, water) * min(through, 0.98), foam * 0.9);
        var surface_out: FragmentOutput;
        surface_out.color = main_pass_post_lighting_processing(pbr, vec4<f32>(lake_col, alpha));
        return surface_out;
    }
#endif

    let cover = smoothstep(0.005, 0.05, water) * on_land;
    if (cover > 0.001) {
        // Shallows show their bed through tinted water; a lake metres deep is dark blue-green.
        let deep = smoothstep(0.03, 0.5, water);
        let abyss = smoothstep(0.5, 4.0, water);
        let shallows = mix(col * 0.5, lin(vec3<f32>(0.12, 0.25, 0.27)), deep * 0.7);
        let body = mix(shallows, lin(vec3<f32>(0.03, 0.10, 0.13)), abyss * 0.85);
        col = mix(col, body, cover);
        // Not so smooth that a bend in the bed mirrors the moon as one white blot: the sky it does
        // mirror is added at the end.
        rough = mix(rough, 0.2, cover);
        // A stream lies along its bed and runs down it; a pond lies level.
        let running = smoothstep(0.015, 0.06, length(grad));
        let fall = length(n.xz) * running;
        let downhill = n.xz / max(length(n.xz), 1e-4);
        // Ripples carried downstream, faster where it falls faster; a pond only shivers. Each
        // octave fades out before it's fine enough to alias.
        let ripple = water_ripples(p.xz, downhill * (0.3 * running + 5.0 * fall), t, px, vec2<f32>(0.16, 0.1));
        let surface = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), n, running));
        let stirred = creature_ripples(p.xz, t, px);
        pbr.N = normalize(mix(pbr.N, normalize(surface + vec3<f32>(-ripple.x - stirred.x, 0.0, -ripple.y - stirred.y)), cover));
        col = mix(col, vec3<f32>(0.8), clamp(stirred.z, 0.0, 1.0) * cover * 0.7);
    }

    // Bumps from two octaves of noise, much stronger on rock than on grass or sand. Skipped far
    // away where they would only shimmer.
    // Faces turned from the light keep flat normals, or bumps would catch spots of sun.
    let toward = smoothstep(-0.05, 0.3, dot(n, env.light.xyz));
    let bump = (0.1 + 0.3 * rockiness * (1.0 - sandy)) * band(px, 2.1) * toward * (1.0 - cover);
    if (bump > 0.01) {
        var grad = ground_noise_slope(p, tw, 2.1);
        let fine_bump = band(px, 5.3);
        if (fine_bump > 0.0) {
            grad += ground_noise_slope(p, tw, 5.3) * 0.32 * fine_bump;
        }
        pbr.N = normalize(pbr.N - (grad - n * dot(grad, n)) * bump * 0.3);
    }

    // Ledges and sand ripples, not under water, soil or a path. Kept off faces turned from the light
    // like the bumps.
    let shaped = relief * toward * (1.0 - cover) * (1.0 - path) * smoothstep(0.0, 0.1, above);
    pbr.N = normalize(pbr.N + shaped - n * dot(shaped, n));

    pbr.material.perceptual_roughness = rough;
    // Cloud shadows dim the direct light only. Darkening the base color dims the ambient diffuse
    // too, so that part is added back (Bevy's ambient diffuse term with the albedo lost).
    let shade = cloud_shadow(p);
    pbr.material.base_color = vec4<f32>(col * shade, 1.0);

    pbr.diffuse_occlusion *= mix(open_sky(slope, dip) * gaps, 1.0, max(cover, 1.0 - smoothstep(-0.2, 0.3, above)));

#ifdef PREPASS_PIPELINE
    // Without the ambient put back under cloud shadows or the sky mirrored in wet ground.
    return deferred_output(in, pbr);
#else
    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr);
    let ndv = max(dot(pbr.N, pbr.V), 0.0001);
    let lost = col * (1.0 - shade) * F_AB(1.0, ndv).x * env.ambient.rgb * pbr.diffuse_occlusion;
    out.color = vec4<f32>(out.color.rgb + lost, out.color.a);
    // Water on the ground mirrors the sky, unless it's deep enough to have a surface of its own
    // above (then this is its bed).
    let open = cover * (1.0 - smoothstep(0.1, 0.25, water));
    if (open > 0.001) {
        let wn = clamp(dot(pbr.N, pbr.V), 0.0, 1.0);
        let fresnel = 0.02 + 0.98 * pow(1.0 - wn, 5.0);
        var r = reflect(-pbr.V, pbr.N);
        r.y = abs(r.y);
        out.color = vec4<f32>(mix(out.color.rgb, sky_clear(r, false), fresnel * open), out.color.a);
    }
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    return out;
#endif
}
