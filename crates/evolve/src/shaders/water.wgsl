// Ocean surface: Gerstner waves on a camera-centered polar grid, sky reflection, sun glints,
// depth-tinted transparency and foam. Outputs premultiplied alpha.
#import bevy_pbr::{
    mesh_functions,
    mesh_view_bindings::view,
    view_transformations::position_world_to_clip,
}
#import evolve::env::{env, sky_clear, sky_over, fog_factor, fog_color, vnoise, vnoise_d, fbm, TAU}
#import evolve::heights::terrain_height
#import evolve::ground::cell_rand
#import evolve::inland::{short_waves, heading, glitter, rain_rings}
#import evolve::streams::open_to_sea

// Where creatures stir the surface; written each frame by splash.rs.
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

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
}

struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    // Where this point rests when the sea is flat.
    @location(1) rest: vec2<f32>,
    // Wave height relative to the sea state, for the light through the crests.
    @location(2) crest: f32,
    // How high the waves lift the surface here, m.
    @location(3) lift: f32,
}

// Must match the ring layout in water.rs.
const RING_A: f32 = 12.0;
const RING_B: f32 = 0.033;

fn amp(i: u32) -> f32 {
    return env.wave_amp[i / 4u][i % 4u];
}

/// Waves die down in the shallows, but some swell still reaches the beach. None gets into a pond
/// that isn't joined to the sea (`open`, 0 to 1: see `open_to_sea`).
fn shore_factor(depth: f32, open: f32) -> f32 {
    return (0.2 + 0.8 * smoothstep(0.0, 5.0, depth)) * open;
}

@vertex
fn vertex(v: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let model = mesh_functions::get_world_from_local(v.instance_index);
    let base = (model * vec4<f32>(v.position, 1.0)).xyz;
    let xz = base.xz;
    let depth = env.world.x - terrain_height(xz);
    let shore = shore_factor(depth, open_to_sea(xz));
    // Rings get coarser away from the camera; fade waves too short for the spacing.
    let spacing = RING_B * (length(v.position.xz) + RING_A);
    let chop = env.sea.x;
    var disp = vec3<f32>(0.0);
    var total = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let w = env.waves[i];
        let len = 6.2831853 / w.z;
        let a = amp(i) * shore * (1.0 - smoothstep(len * 0.1, len * 0.22, spacing));
        let th = w.z * dot(w.xy, xz) - w.w;
        disp.y += a * sin(th);
        disp.x += w.x * a * chop * cos(th);
        disp.z += w.y * a * chop * cos(th);
        total += amp(i);
    }
    var world = vec3<f32>(xz.x + disp.x, env.world.x + disp.y, xz.y + disp.z);
    // Waves run up the beach past the water's edge: there the sea's skin lies on the sand, and the
    // fragment shader works out how far up it's wet.
    let ground = terrain_height(world.xz);
    let dry = ground - world.y;
    if (dry > 0.0 && ground < env.world.x + 2.2) {
        world.y = ground;
    }
    out.world = world;
    out.clip = position_world_to_clip(world);
    if (dry > -0.3 && ground < env.world.x + 2.2) {
        // Its triangles don't match the ground's: drawn a little nearer than it is, or the sand
        // would poke through. Only a little, or it would cover the feet of what stands there.
        let to_cam = view.world_position - world;
        let d = length(to_cam);
        let near = position_world_to_clip(world + to_cam / d * min(min(0.05 + 0.005 * d, 0.25) * smoothstep(-0.3, 0.0, dry), 0.5 * d));
        out.clip.z = near.z / near.w * out.clip.w;
    }
    out.lift = disp.y;
    out.rest = xz;
    out.crest = disp.y / max(total, 1e-4);
    return out;
}

/// Rings spreading from where creatures move through the surface: the slope they add, and foam
/// where the surface was broken hard. `fw` is meters per pixel.
fn creature_ripples(p: vec2<f32>, t: f32, fw: f32) -> vec3<f32> {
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
        // Bigger splashes make longer waves, which spread faster. Must match splash.rs.
        let lambda = 0.22 + 0.2 * size;
        let front = size * 0.5 + (0.45 + 0.35 * size) * age;
        let d = sqrt(d2);
        let x = d - front;
        // A short train of crests behind the front, spreading out as it goes; little ahead.
        let width = select(lambda * (0.9 + 1.3 * age), lambda * 0.45, x > 0.0);
        let shape = exp(-x * x / (width * width));
        let fade = (1.0 - age / RIPPLE_LIFE) * (1.0 - age / RIPPLE_LIFE);
        let spread = inverseSqrt(1.0 + 2.0 * front);
        // Rings finer than a few pixels would only shimmer.
        let resolved = 1.0 - smoothstep(lambda * 0.12, lambda * 0.5, fw);
        let slope = r.a.w * 0.35 * fade * spread * resolved * shape * sin(6.2831853 / lambda * x);
        g += to / max(d, 1e-3) * slope;
        // White water where it was broken, then a fading ring of it.
        let core = 1.0 - smoothstep(size * 0.2, size * 0.6 + 0.1, d);
        foam = max(foam, r.b.y * (core * exp(-age * 2.5) + 0.5 * exp(-age * 1.6) * exp(-x * x / 0.02)));
    }
    return vec3<f32>(g, foam);
}

// The small waves: direction from the wind's (cos, sin), wavenumber, and how fast the phase runs.
// From 6 m down to 1 m, close to the wind's way so that their crests run on side by side.
var<private> WAVELETS: array<vec4<f32>, 6> = array<vec4<f32>, 6>(
    vec4<f32>(0.98723, 0.15932, 1.03003, 3.17877),
    vec4<f32>(0.94275, -0.33349, 1.46121, 3.78608),
    vec4<f32>(0.91309, 0.40776, 2.02683, 4.45906),
    vec4<f32>(0.99281, -0.11971, 2.85599, 5.29314),
    vec4<f32>(0.85252, 0.52269, 3.92699, 6.20675),
    vec4<f32>(0.87758, -0.47943, 5.60999, 7.41849),
);

/// The small waves that give the sea its shape near the camera: the slope they add (about 1 at its
/// steepest), what of it is too fine to draw left out. Each has sharp crests and flat troughs, and
/// rides on the slopes of the longer ones, so they crowd and part as real ones do; a plain sum of
/// waves looks like watered silk.
fn wavelets(xz: vec2<f32>, way: vec2<f32>, t: f32, px_x: vec2<f32>, px_y: vec2<f32>) -> vec2<f32> {
    var ways = array<vec3<f32>, 3>(heading(way, 0.0), heading(way, 0.3333), heading(way, 0.6667));
    // Bent crests, so the rows wander.
    var p = xz + vnoise_d(xz * 0.06 + 4.7).yz * 2.2;
    var g = vec2<f32>(0.0);
    for (var i = 0; i < 6; i++) {
        let w = WAVELETS[i];
        let h = ways[i % 3];
        let d = vec2<f32>(h.x * w.x - h.y * w.y, h.y * w.x + h.x * w.y);
        let len = TAU / w.z;
        let across = abs(dot(d, px_x)) + abs(dot(d, px_y));
        let keep = 1.0 - smoothstep(len * 0.12, len * 0.4, across);
        if (keep <= 0.0) {
            break;
        }
        let a = w.z * dot(d, p) - w.w * t + f32(i) * 1.7;
        // Up the back slowly and down the front fast: a height of exp(sin).
        let slope = exp(1.4 * (sin(a) - 1.0)) * cos(a) * 1.4 * h.z;
        g += d * (slope * keep * (1.0 - 0.07 * f32(i)));
        p -= d * (slope * len * 0.055);
    }
    return g;
}

/// Streaks along the wind, 0 to 1: `across` to the meter from one to the next, each `long` times as
/// long as it is wide. Fixed headings again, two blended.
fn streaks(p: vec2<f32>, way: vec2<f32>, across: f32, long: f32) -> f32 {
    let sector = TAU / 12.0;
    let at = atan2(way.y, way.x) / sector;
    var v = array<f32, 2>(0.0, 0.0);
    for (var i = 0; i < 2; i++) {
        let a = (floor(at) + f32(i)) * sector;
        let d = vec2<f32>(cos(a), sin(a));
        v[i] = vnoise(vec2<f32>(dot(p, d) * across / long, dot(p, vec2<f32>(-d.y, d.x)) * across));
    }
    return mix(v[0], v[1], smoothstep(0.25, 0.75, fract(at)));
}

/// A web of threads between cells, a cell to the unit: 1 on the threads, 0 in the middle of a cell.
fn web(p: vec2<f32>) -> f32 {
    let c = vec2<i32>(floor(p));
    let f = fract(p);
    var near = 9.0;
    var next = 9.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let to = vec2<f32>(f32(x), f32(y)) + cell_rand(c + vec2<i32>(x, y)).xy - f;
            let d = dot(to, to);
            if (d < near) {
                next = near;
                near = d;
            } else if (d < next) {
                next = d;
            }
        }
    }
    // (Partly by how far off the middle is, which rounds the corners of the holes.)
    return mix(1.0 - clamp((sqrt(next) - sqrt(near)) * 1.6, 0.0, 1.0), smoothstep(0.1, 0.75, sqrt(near)), 0.4);
}

/// Foam as lace: white all over where `cover` is 1, and as it thins, holes open and grow until only
/// threads between them are left, and those fade. `px` is meters per pixel; too far off to see the
/// holes it's just that much paler.
fn lace(p: vec2<f32>, cover: f32, px: f32) -> f32 {
    let seen = 1.0 - smoothstep(0.08, 0.26, px);
    if (cover <= 0.03 || seen <= 0.0) {
        return cover * cover * 0.9;
    }
    // (Pushed about, or the holes are as even as a honeycomb.)
    let push = vec2<f32>(vnoise(p * 0.9), vnoise(p * 0.9 + 5.3)) - 0.5;
    let bent = p + push * 1.5;
    var last = web(bent * 0.95);
    let fine = 1.0 - smoothstep(0.035, 0.11, px);
    if (fine > 0.0) {
        last = mix(last, last * 0.5 + web(bent * 2.9 + 2.9) * 0.36 + vnoise(p * 9.0) * 0.14, fine);
    }
    let soft = 0.16 + 1.0 * px;
    let edge = 1.0 + soft - cover * (1.0 + 1.6 * soft);
    return mix(cover * cover * 0.9, smoothstep(edge - soft, edge + soft, last) * (0.35 + 0.65 * smoothstep(0.0, 0.6, cover)), seen);
}

/// Froth in a narrow band, as at the water's edge: small round holes, and where it thins it fades.
/// (Eaten away like `lace`, a band narrower than the holes is cut into shards.)
fn froth(p: vec2<f32>, cover: f32, px: f32) -> f32 {
    if (cover <= 0.01) {
        return 0.0;
    }
    return lace(p * 1.9, 0.38 + 0.47 * cover, px * 1.9) * smoothstep(0.0, 0.55, cover);
}

/// How far ahead of the top of a wave it breaks, as a part of its turn.
const SPILL: f32 = 0.45;

/// The white water breaking crests leave on the open sea: how much of it is here (0 to 1), for
/// `lace` to tear up.
///
/// Foam stays on the water where a wave broke while the wave runs on, and the shader keeps nothing
/// from one frame to the next. It needn't: the waves run like clockwork, so for each of the big
/// ones we can work out how long ago its last crest came by here, and how high the whole sea
/// stood here just then. High enough and it broke, and the foam is that old. What's drawn from the
/// moment of breaking (`now - age`) stays put till the next crest.
fn whitecaps(xz: vec2<f32>, shore: f32, t: f32, sea: f32) -> f32 {
    var turn = array<f32, 8>();
    var speed = array<f32, 8>();
    var tallest = 0.0;
    var squares = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let w = env.waves[i];
        turn[i] = w.z * dot(w.xy, xz) - w.w;
        // As env.rs turns them.
        speed[i] = sqrt(9.81 * w.z);
        tallest = max(tallest, amp(i));
        squares += amp(i) * amp(i);
    }
    let usual = max(sqrt(0.5 * squares), 1e-3);
    // The front of a breaker is a ragged line.
    let ragged = (vnoise(xz * 0.26) - 0.5) * 1.1 + (vnoise(xz * 0.8 + 3.1) - 0.5) * 0.5 + (vnoise(xz * 2.7 + 9.4) - 0.5) * 0.26;
    var cover = 0.0;
    for (var i = 0u; i < 4u; i++) {
        // (Faded, not cut: the wind's turning takes waves out and in again.)
        let stands = smoothstep(0.35, 0.5, amp(i) / max(tallest, 1e-4));
        if (stands <= 0.0) {
            continue;
        }
        let gone = fract((1.5707963 + SPILL + ragged - turn[i]) / TAU);
        let age = gone * TAU / speed[i];
        var high = 0.0;
        for (var j = 0u; j < 8u; j++) {
            high += amp(j) * sin(turn[j] + speed[j] * age);
        }
        // Gusts and chance have a say too.
        let when = t - age;
        let luck = 0.65 * vnoise(xz * 0.13 + vec2<f32>(when * 0.31, -when * 0.23)) + 0.35 * vnoise(xz * 0.47 + vec2<f32>(-when * 0.4, 7.7)) - 0.5;
        let broke = smoothstep(0.0, 0.95, high / usual * shore - 1.95 + 0.7 * sea + 2.2 * luck);
        // Torn at the very front, white just behind it, thinning fast and then slowly, gone
        // before the next.
        let left = (0.62 * exp(-age * 6.5) + 0.24 * exp(-age * 1.5) + 0.26 * exp(-age * 0.4)) * (0.55 + 0.45 * smoothstep(0.0, 0.14, age)) * (1.0 - smoothstep(0.7, 1.0, gone));
        cover = max(cover, broke * left * stands);
    }
    return cover;
}

/// Seconds between waves running up the beach.
const SWASH: f32 = 7.0;
/// The part of that time a wave takes to run up; the rest it draws back.
const RUN_UP: f32 = 0.27;

/// The sea at the beach.
struct Surf {
    // White water, 0 to 1.
    foam: f32,
    // How much water there is here, 0 for dry sand to 1.
    film: f32,
    // How wet the sand still shines where a wave has just drawn back.
    sheen: f32,
}

/// Waves on the beach: they break as they come in, run up the sand fast, draw back slowly and leave
/// lace and a shine on it. `over` is how far the water's surface stands above the ground here
/// (below 0 up the beach), `depth` the same at rest, `steep` the ground's slope and `up` the way it
/// rises, `facing` how squarely the waves meet this shore, `open` how much of the open sea's waves
/// gets here, `fw` meters per pixel.
///
/// All of it is worked out from the clock: each wave comes by every depth so long before it gets to
/// the water's edge, so its age says how much of its foam is left.
fn surf(p: vec2<f32>, over: f32, depth: f32, steep: f32, up: vec2<f32>, facing: f32, open: f32, sea: f32, t: f32, fw: f32) -> Surf {
    var out: Surf;
    // Each stretch of shore keeps its own time, and no front is quite straight.
    let turn = t / SWASH + vnoise(p * 0.021) * 1.3 + (vnoise(p * 0.11 + 3.7) - 0.5) * 0.3 + (vnoise(p * 0.45 + 9.1) - 0.5) * 0.11 + (vnoise(p * 1.7 + 2.3) - 0.5) * 0.05;
    let since = fract(turn);
    // Some waves are bigger than others.
    let size = 0.55 + 0.45 * cell_rand(vec2<i32>(i32(floor(turn)), 3)).x;
    let lobes = 0.75 + 0.5 * vnoise(p * 0.7 + vec2<f32>(floor(turn) * 3.7, 0.0));
    let tallest = min((0.22 + 0.42 * sea) * size * lobes * facing * open, steep * (2.2 + 4.0 * sea));
    let back = max(since - RUN_UP, 0.0) / (1.0 - RUN_UP);
    let run = sin(min(since / RUN_UP, 1.0) * 1.5707963) * (1.0 - back * sqrt(back));
    let high = tallest * run + over;
    out.film = smoothstep(0.0, 0.04, high);

    // Its age where it is now: farther out it came by earlier.
    // (Judged a little to one side or the other, or it would come in as straight as the grid the
    // ground is made of.)
    let aside = (vnoise(p * 1.15 + 6.2) - 0.5) * 1.1 + (vnoise(p * 3.1 + 1.4) - 0.5) * 0.35;
    let coming = turn + 0.64 * sqrt(max(depth + aside * steep, 0.0)) * (1.0 / (0.12 * SWASH));
    let age = fract(coming) * SWASH;
    let breaks_at = (0.7 + 0.85 * sea) * (0.5 + 0.5 * facing);
    let strength = (0.5 + 0.5 * cell_rand(vec2<i32>(i32(floor(coming)), 3)).x) * (0.75 + 0.25 * facing) * open
        * (1.0 - smoothstep(breaks_at * 0.55, breaks_at * 1.25, depth));
    let cover = strength * (0.6 * exp(-age * 2.6) + (0.74 - 0.14 * sea) * exp(-age * (0.3 + 0.12 * sea))) * (1.0 - smoothstep(0.75, 1.0, age / SWASH))
        * smoothstep(0.0, 0.22, age);
    // The edge of the water: white as it runs up, a thread as it draws back.
    let from_edge = max(high, 0.0) / max(steep, 0.03);
    let rushing = 1.0 - smoothstep(RUN_UP * 0.8, RUN_UP * 1.7, since);
    let edge = exp(-from_edge / (0.2 + (0.5 + 0.3 * sea) * rushing * facing + 0.4 * fw)) * mix(0.32, 0.95, rushing * facing) * open;
    // The lace rides in and out with the water.
    let ride = up * (min(tallest * run / max(steep, 0.03), 4.0) * exp(-max(depth, 0.0) * 4.0));
    out.foam = max(lace(p - ride, cover, fw), froth(p - ride, edge, fw)) * out.film;

    // Up the sand it left: a line of froth at the highest it got, and a shine that dries.
    if (over < 0.0 && back > 0.0) {
        let below = (tallest + over) / max(steep, 0.03);
        let left = 1.0 - smoothstep(0.35, 0.95, back);
        out.sheen = smoothstep(0.0, 0.25, below) * left * (1.0 - out.film);
        let x = (below - 0.12) / (0.1 + 0.12 * sea + 0.3 * fw);
        out.foam = max(out.foam, froth(p, 0.45 * exp(-x * x) * left, fw) * smoothstep(-0.02, 0.06, below));
    }
    return out;
}

/// The earth on the side of the map, where the land is cut off above the sea. Until its wall is there
/// (cut.rs) the sea would show through under the land; instead what is seen of it that way is
/// painted as the cut: soil on top, layers of rock under it, wet at the bottom. `to` is from the
/// eye to the sea. Returns alpha 0 where the view doesn't pass under the land.
fn cut_side(eye: vec3<f32>, to: vec3<f32>, half: f32) -> vec4<f32> {
    let along = select(to.xz, vec2<f32>(1e-6), abs(to.xz) < vec2<f32>(1e-6));
    let a = (vec2<f32>(-half) - eye.xz) / along;
    let b = (vec2<f32>(half) - eye.xz) / along;
    let near = min(a, b);
    let far = max(a, b);
    let enter = max(near.x, near.y);
    if (enter <= 0.0 || enter >= 1.0 || enter >= min(far.x, far.y)) {
        return vec4<f32>(0.0);
    }
    let p = eye + to * enter;
    let under = terrain_height(clamp(p.xz, vec2<f32>(-half), vec2<f32>(half))) - p.y;
    if (under <= 0.0) {
        return vec4<f32>(0.0);
    }
    let on_x = near.x > near.y;
    let n = select(vec3<f32>(0.0, 0.0, -sign(to.z)), vec3<f32>(-sign(to.x), 0.0, 0.0), on_x);
    let u = select(p.x, p.z, on_x);
    let layers = vnoise(vec2<f32>(u * 0.05, p.y * 1.6 + vnoise(vec2<f32>(u * 0.12, 3.0)) * 2.0));
    let grain = vnoise(vec2<f32>(u * 0.7, p.y * 1.3));
    var earth = mix(vec3<f32>(0.10, 0.075, 0.05), vec3<f32>(0.22, 0.17, 0.115), layers) * (0.8 + 0.4 * grain);
    earth = mix(vec3<f32>(0.055, 0.036, 0.02), earth, smoothstep(0.25, 0.7, under + (grain - 0.5) * 0.4));
    earth *= mix(0.45, 1.0, smoothstep(0.1, 0.7, p.y - env.world.x));
    let light = env.ambient.rgb * 1.2 + env.sun_color.rgb * max(dot(n, env.sun.xyz), 0.0) * 0.35
        + env.moon_color.rgb * max(dot(n, env.moon.xyz), 0.0) * 0.35;
    return vec4<f32>(earth * light, 1.0);
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let xz = in.rest;
    let cam = view.world_position;
    let to_cam = cam - in.world;
    let dist = length(to_cam);
    let V = to_cam / dist;
    let t = env.misc.w;
    // Meters per pixel, to fade detail finer than a pixel. Seen at a slant a pixel covers far
    // more sea along the view than across it, so waves are judged along their own direction.
    let px_x = dpdx(xz);
    let px_y = dpdy(xz);
    let fw = length(abs(px_x) + abs(px_y));
    let fw_least = abs(px_x.x * px_y.y - px_x.y * px_y.x) / max(fw, 1e-5);
    let sea = env.sea.y;

    // Per pixel: far out the grid is too coarse to follow the shoreline. Past the edge of the
    // map the bed is taken to slope away from there, so no straight line shows in the water.
    let half = env.world.y * 0.5 - 0.01;
    let inside = clamp(xz, vec2<f32>(-half), vec2<f32>(half));
    let beyond = length(xz - inside);
    let bed_depth = env.world.x - terrain_height(inside);
    let cut = cut_side(cam, -to_cam, half);
    if (cut.a > 0.0) {
        return vec4<f32>(mix(cut.rgb, fog_color(-V), fog_factor(dist)), 1.0);
    }
    // (Not evenly, or that would show too where the land runs up to the edge.)
    let falls = 0.5 + 0.7 * vnoise(xz * 0.045 + 2.1);
    let water_depth = select(bed_depth, max(bed_depth, 0.0) + falls * beyond, beyond > 0.0);
    var open = 1.0;
    if (beyond <= 0.0) {
        open = open_to_sea(inside);
    }
    let shore = select(shore_factor(bed_depth, open), 1.0, beyond > 0.0);

    // The beach, and the waves on it. `film` also fades the sea in over its first centimeters, so it
    // has no cut edge where it meets the sand.
    var beach: Surf;
    beach.film = 1.0;
    var over = 9.0;
    // The depth no wave breaks beyond; it's a lot of work, so no farther out than that.
    let band = 0.95 + 1.1 * sea;
    if (beyond > 0.0) {
        // Against the side of the map, where the land there stands out of the water.
        if (beyond < 8.0 && bed_depth < 0.0) {
            beach.foam = surf(xz, beyond * 0.3, beyond * 0.3, 0.3, vec2<f32>(0.0), 0.5, 1.0, sea, t, fw).foam * smoothstep(0.0, -0.1, bed_depth);
        }
    } else if (bed_depth < band) {
        let here = clamp(in.world.xz, vec2<f32>(-half), vec2<f32>(half));
        let ground = terrain_height(here);
        over = env.world.x + in.lift - ground;
        // Higher than any wave runs up (see `surf`).
        if (over < -0.3 - 0.53 * sea) {
            return vec4<f32>(0.0);
        }
        // Still water ends where the ground comes out of it.
        beach.film = smoothstep(0.0, 0.04, over);
        if (open < 0.04 && over < 0.0) {
            return vec4<f32>(0.0);
        }
    }
    if (beyond <= 0.0 && bed_depth < band && open >= 0.04) {
        let here = clamp(in.world.xz, vec2<f32>(-half), vec2<f32>(half));
        let ground = terrain_height(here);
        // The lie of the land, over a stride: from one grid point to the next it's all corners.
        let e = max(env.world.y / max(env.world.z - 1.0, 1.0), 0.8);
        let lo = max(here - e, vec2<f32>(-half));
        let hi = min(here + e, vec2<f32>(half));
        let rise = vec2<f32>(
            terrain_height(vec2<f32>(hi.x, here.y)) - terrain_height(vec2<f32>(lo.x, here.y)),
            terrain_height(vec2<f32>(here.x, hi.y)) - terrain_height(vec2<f32>(here.x, lo.y)),
        ) / (hi - lo);
        let steep = length(rise);
        let up = rise / max(steep, 1e-4);
        // Waves come in with the wind, but bend round to every shore.
        let wind_way = env.wind.xy / max(length(env.wind.xy), 0.05);
        let facing = 0.45 + 0.55 * smoothstep(-0.4, 0.7, dot(wind_way, up));
        beach = surf(here, over, env.world.x - ground, steep, up, facing, open, sea, t, fw);
        // Gone by the depth this stops at, or it ends in a cut edge; and a dead level bed has none.
        beach.foam *= (1.0 - smoothstep(0.8 * band, 0.98 * band, bed_depth)) * smoothstep(0.015, 0.06, steep);
        if (over < 0.0) {
            // Only up a beach: not up a cliff, nor in a hollow inland that's as low as one.
            let down = clamp(here - up * ((0.25 - over) / max(steep, 0.04) + 0.6), vec2<f32>(-half), vec2<f32>(half));
            let real = smoothstep(0.03, -0.1, terrain_height(down) - env.world.x) * smoothstep(1.1, 0.6, steep);
            beach.foam *= real;
            beach.film *= real;
            beach.sheen *= real;
            if (max(beach.film, max(beach.foam, beach.sheen)) < 0.004) {
                return vec4<f32>(0.0);
            }
        }
    }

    // Slope of the wave field. What is too fine to draw isn't dropped but counted as roughness,
    // so distance turns waves into a sheen instead of a grid or a mirror.
    var g = vec2<f32>(0.0);
    var rough = 0.0009 + 0.0025 * sea;
    var relief = vec2<f32>(0.0);
    // Sets of waves: which of them stand high varies from place to place, so rows don't repeat.
    // (They drift with the wind by how far it has blown, not by its speed times the clock, or a
    // change of wind would sweep them all across the sea.)
    let sets = vnoise(xz * 0.017 + env.wind.zw * 0.0005);
    // On a calm sea the long rows wander too. In a rough one they must match the shape drawn.
    let swell = xz + vnoise_d(xz * 0.035 + 8.1).yz * 2.6 * (1.0 - smoothstep(0.1, 0.6, sea));
    for (var i = 0u; i < 8u; i++) {
        let w = env.waves[i];
        let len = TAU / w.z;
        let across = abs(dot(w.xy, px_x)) + abs(dot(w.xy, px_y));
        let keep = 1.0 - smoothstep(len * 0.08, len * 0.33, across);
        let high = 0.4 + 1.2 * select(sets, 1.0 - sets, (i & 1u) == 1u);
        let s = amp(i) * shore * w.z * 0.75 * high;
        g += w.xy * (s * keep * cos(w.z * dot(w.xy, swell) - w.w));
        rough += 0.5 * s * s * (1.0 - keep * keep);
    }
    // Short waves for detail, per pixel only, spread around the wind.
    let wind = env.wind.xy;
    let way = select(vec2<f32>(1.0, 0.0), wind / max(length(wind), 1e-4), length(wind) > 0.05);
    // Gusts roughen the water in drifting patches.
    let gusts = vnoise(xz * 0.025 + env.wind.zw * 0.001) * 0.7 + vnoise(xz * 0.07 + 3.3) * 0.3;
    // (In a pond only the short waves of its own breeze.)
    let detail = (0.035 + 0.06 * sea * open) * (0.35 + 1.1 * gusts) * mix(0.35, 1.0, open);
    if (fw_least < 0.9) {
        let small = short_waves(xz, way, t, px_x, px_y, detail * 0.8, 3);
        relief = wavelets(xz, way, t, px_x, px_y) * (0.45 + 0.75 * gusts) * mix(0.25, 1.0, open) * (1.0 - smoothstep(0.5, 0.9, fw_least));
        g += small.xy + relief * (0.05 + 0.09 * sea);
        relief += small.xy * 2.5 * (1.0 - smoothstep(0.015, 0.05, fw));
        rough += small.z;
    } else {
        // What `short_waves` comes to with every one of them too fine to draw.
        rough += 1.52 * detail * detail;
    }
    g *= 1.0 - 0.55 * smoothstep(0.2, 2.0, fw);
    let rain = rain_rings(xz, t, fw);
    g += rain.xy;
    var stirred = vec3<f32>(0.0);
    let rb = ripples.bounds;
    if (ripples.count.x > 0.5 && fw < 0.6 && water_depth > 0.0
        && all(xz >= rb.xy) && all(xz <= rb.zw)) {
        stirred = creature_ripples(xz, t, fw);
        g += stirred.xy;
    }
    // A sheet of water on the sand has no waves of its own.
    g *= smoothstep(-0.05, 0.3, over);
    let N = normalize(vec3<f32>(-g.x, 1.0, -g.y));

    // Reflection of the sky. A rough sea mirrors less at a slant, and mostly from facets leaning
    // toward the eye, which show sky from higher up (the fit is Bruneton's).
    let spread = sqrt(rough);
    let ndv = clamp(dot(N, V), 0.0, 1.0);
    let F = 0.02 + 0.98 * pow(1.0 - ndv, 5.0 * exp(-2.69 * spread)) / (1.0 + 22.7 * rough / sqrt(spread));
    var R = reflect(-V, N);
    R.y = abs(R.y) + 0.6 * spread;
    R = normalize(R);
    let clear = sky_clear(R, false);
    // Waves blur the clouds they reflect: looked up off a calmer surface, or every wave would cut
    // them into scales, and fainter where the sea is rough. An overcast is all there is to see.
    var Rc = reflect(-V, normalize(vec3<f32>(-g.x * 0.35, 1.0, -g.y * 0.35)));
    Rc.y = abs(Rc.y) + spread;
    let cloudy = mix(0.45 - 0.27 * smoothstep(0.03, 0.09, spread), 0.7, smoothstep(0.5, 0.95, env.weather.x));
    let refl = mix(sky_over(clear, in.world, R, 0, false), sky_over(clear, in.world, normalize(Rc), 2, false), cloudy);

    // The sun's and moon's path: broad where the sea is rough, broken into glints.
    var spec = glitter(env.sun.xyz, env.sun_color.rgb, V, g, rough) + glitter(env.moon.xyz, env.moon_color.rgb, V, g, rough);
    // Not through an overcast.
    spec *= 1.0 - smoothstep(0.7, 1.0, env.weather.x);
    if (max(spec.r, max(spec.g, spec.b)) > 0.004) {
        // Patches of sea a few pixels across that catch the light and lose it again. Their size
        // goes up in doublings with distance, each blending into the next, so they stay put.
        let level = log2(max(fw * 2.0, 0.1));
        // (Turned, each its own way, or seen from above they'd line up in rows with the noise's grid.)
        let q0 = xz * exp2(-floor(level));
        let q = vec2<f32>(q0.x * 0.809 - q0.y * 0.588, q0.x * 0.588 + q0.y * 0.809);
        let q2 = vec2<f32>(q0.x * 0.423 + q0.y * 0.906, q0.y * 0.423 - q0.x * 0.906) * 1.37;
        let turn = t * 0.6;
        let small = vnoise(q + vec2<f32>(turn, 3.1)) + vnoise(q2 + vec2<f32>(9.2, -turn));
        let large = vnoise(q * 0.5 + vec2<f32>(turn, 3.1)) + vnoise(q2 * 0.5 + vec2<f32>(9.2, -turn));
        let catches = mix(small, large, fract(level)) - 1.0;
        // Averages about 1.
        spec *= exp(5.0 * catches - 0.75);
    }

    // Water body: turquoise over sand in the shallows, blue farther out, dark where it's deep.
    // The bed lies 10 m down or more before the map ends (terrain.rs), and past the edge there is
    // none: by about that depth it's the open sea, or the map would show from far up as a paler
    // square.
    let depth = max(water_depth, 0.0) + 26.0 * smoothstep(3.0, 11.5, water_depth);
    let deep_col = vec3<f32>(0.004, 0.025, 0.055);
    let mid_col = vec3<f32>(0.006, 0.065, 0.105);
    let shallow_col = vec3<f32>(0.03, 0.26, 0.26);
    var body_albedo = mix(mix(deep_col, mid_col, exp(-depth * 0.09)), shallow_col, exp(-depth * 0.42));
    // Light comes through the tops of the waves, most of all looking toward the sun.
    let toward = max(dot(-V, normalize(vec3<f32>(env.sun.x, 0.15, env.sun.z))), 0.0);
    body_albedo += vec3<f32>(0.008, 0.075, 0.07) * smoothstep(0.15, 0.9, in.crest) * (0.25 + 0.75 * toward * toward)
        * (0.3 + 0.7 * sea) * (1.0 - smoothstep(0.4, 2.0, fw));
    // Waves show by the light in them more than by what they mirror: looked down on, water hardly
    // mirrors. Faces toward the sun are lighter and greener, those turned away deeper; as much in a
    // calm as in a gale, so that a calm sea has shape too. From high up it would be a rash.
    let sunward = normalize(env.light.xz + vec2<f32>(1e-4, 0.0));
    let tilt = clamp(-dot(relief + g, sunward * 0.7 + V.xz * 0.5), -1.2, 1.2) * (1.0 - 0.85 * smoothstep(0.07, 0.35, fw))
        * mix(0.45, 1.0, env.sun_color.w);
    body_albedo *= 1.0 + 0.3 * tilt;
    body_albedo += vec3<f32>(0.0, 0.02, 0.018) * max(tilt, 0.0);
    body_albedo *= mix(1.0, 0.55, env.weather.z);
    let incoming = env.ambient.rgb * 1.2 + env.sun_color.rgb * max(env.sun.y, 0.0) * 0.35
        + env.moon_color.rgb * max(env.moon.y, 0.0) * 0.35;
    let body = body_albedo * incoming;
    // How much of the ground under the water shows through.
    let path = depth / max(V.y, 0.1);
    var trans = exp(-path * mix(0.32, 0.9, max(env.weather.y * 0.6, env.weather.z)));
    // The waves have combed the sand into ripples, which waver under the surface.
    if (trans > 0.02 && beyond <= 0.0 && fw < 0.35) {
        let bed = xz - V.xz * min(path, 4.0) + g * min(depth, 2.0) * 0.9;
        let comb = dot(bed, vec2<f32>(0.77, 0.64)) * 8.5 + vnoise(bed * 0.5) * 9.0 + vnoise(bed * 1.9) * 1.8;
        let ripple = 0.5 + 0.5 * sin(comb + 0.5 * sin(comb));
        trans *= 1.0 - 0.3 * ripple * smoothstep(0.05, 0.35, depth) * (1.0 - smoothstep(0.12, 0.35, fw));
    }

    var foam = beach.foam * (1.0 - smoothstep(1.0, 5.0, fw));
    // Whitecaps: only some crests break, and leave foam behind them that the wind draws out.
    // (Judged by a pixel's size both ways: along the view alone, all but the nearest went missing.)
    let fw_mean = sqrt(fw * fw_least);
    if (sea > 0.3 && fw_mean < 1.6 && open > 0.04) {
        let gust = smoothstep(0.25, 0.8, 0.6 * vnoise(xz * 0.04 + t * 0.01)
            + 0.4 * vnoise(vec2<f32>(xz.x * 0.809 - xz.y * 0.588, xz.x * 0.588 + xz.y * 0.809) * 0.13 - t * 0.02));
        var cover = whitecaps(xz, shore, t, sea) * smoothstep(0.3, 0.6, sea) * open;
        // Old foam gathers in long lines down the wind. Only close by: from afar the holes in it
        // look like netting.
        let lines = streaks(xz + vnoise_d(xz * 0.05).yz * 3.0, way, 0.55, 14.0);
        cover *= 0.72 + 0.56 * lines;
        let old = smoothstep(0.6, 0.95, sea) * smoothstep(0.6, 0.85, lines) * (0.4 + 0.6 * gust) * shore;
        cover = max(cover, 0.34 * old * (1.0 - smoothstep(0.05, 0.14, fw_mean)));
        foam = max(foam, lace(xz, min(cover, 1.0), fw_mean) * (1.0 - smoothstep(0.5, 1.6, fw_mean)) * 0.92);
    }
    if (stirred.z > 0.001) {
        // Broken up, not a disc.
        let churn = smoothstep(0.4, 0.7, fbm(xz * 4.0 + vec2<f32>(t * 0.7, -t * 0.5), 2));
        foam = max(foam, clamp(stirred.z, 0.0, 1.0) * churn * (1.0 - smoothstep(0.2, 0.6, fw)));
    }
    foam = clamp(max(foam, rain.z * beach.film), 0.0, 1.0);
    // Thick foam is lumpy.
    let lumps = mix(0.92, 0.6 + 0.35 * vnoise(xz * 2.3 + 1.7) + 0.3 * vnoise(xz * 6.7 - 4.1), (1.0 - smoothstep(0.05, 0.2, fw)) * smoothstep(0.2, 0.8, foam));
    let foam_col = lumps * (env.ambient.rgb * 1.6 + env.sun_color.rgb * max(env.sun.y, 0.0) * 0.55
        + env.moon_color.rgb * max(env.moon.y, 0.0) * 0.5);

    // Premultiplied: what the water adds, and how much of the background it hides.
    var col = body * (1.0 - trans) * (1.0 - F) + refl * F + spec * (1.0 - foam);
    var a = 1.0 - trans * (1.0 - F);
    if (beyond > 0.0) {
        // No ground is drawn out here: a sandy bed stands in for it.
        col += vec3<f32>(0.34, 0.30, 0.19) * incoming * trans * (1.0 - F);
        a = 1.0;
    }
    col = mix(col * beach.film, foam_col, foam);
    a = mix(a * beach.film, 1.0, foam);
    // Sand just left by a wave mirrors the sky and is darker for being wet.
    col += refl * F * beach.sheen * (1.0 - foam);
    a = max(a, 0.22 * beach.sheen);

    // The ground beneath was already fogged; fog only this layer's own contribution.
    let f = fog_factor(dist);
    col = col * (1.0 - f) + fog_color(-V) * f * a;
    return vec4<f32>(col, a);
}
