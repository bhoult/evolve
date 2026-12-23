// Ocean surface: Gerstner waves on a camera-centered polar grid, sky reflection, sun glints,
// depth-tinted transparency and foam. Outputs premultiplied alpha.
#import bevy_pbr::{
    mesh_functions,
    mesh_view_bindings::view,
    view_transformations::position_world_to_clip,
}
#import evolve::env::{env, sky_clear, sky_over, fog_factor, fog_color, vnoise, vnoise_d, fbm, hash3i, TAU}
#import evolve::heights::terrain_height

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
    // Wave height relative to the sea state, for crest foam.
    @location(2) crest: f32,
}

// Must match the ring layout in water.rs.
const RING_A: f32 = 12.0;
const RING_B: f32 = 0.033;

fn amp(i: u32) -> f32 {
    return env.wave_amp[i / 4u][i % 4u];
}

/// Waves die down in the shallows, but some swell still reaches the beach.
fn shore_factor(depth: f32) -> f32 {
    return 0.2 + 0.8 * smoothstep(0.0, 5.0, depth);
}

@vertex
fn vertex(v: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let model = mesh_functions::get_world_from_local(v.instance_index);
    let base = (model * vec4<f32>(v.position, 1.0)).xyz;
    let xz = base.xz;
    let depth = env.world.x - terrain_height(xz);
    let shore = shore_factor(depth);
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
    let world = vec3<f32>(xz.x + disp.x, env.world.x + disp.y, xz.y + disp.z);
    out.world = world;
    out.clip = position_world_to_clip(world);
    out.rest = xz;
    out.crest = disp.y / max(total, 1e-4);
    return out;
}

fn rain_ripples(p: vec2<f32>, t: f32) -> vec2<f32> {
    var g = vec2<f32>(0.0);
    for (var layer = 0; layer < 2; layer++) {
        let q = p * 1.7 + vec2<f32>(3.7, 1.3) * f32(layer);
        let cell = floor(q);
        let r = hash3i(vec3<i32>(i32(cell.x), i32(cell.y), layer));
        let center = cell + 0.25 + 0.5 * r.xy;
        let phase = fract(t * 0.8 + r.z);
        let to = q - center;
        let d = length(to);
        let x = d - phase * 0.45;
        let ring = sin(x * 45.0) * exp(-x * x * 150.0) * (1.0 - phase) * (1.0 - phase);
        g += to / max(d, 1e-3) * ring;
    }
    return g * 0.35;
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

// The short waves: direction from the wind's (cos, sin), wavenumber, and how fast the phase runs.
// From 2.8 m down, each about a fifth shorter than the last, fanned out by the golden ratio.
var<private> SHORT_WAVES: array<vec4<f32>, 12> = array<vec4<f32>, 12>(
    vec4<f32>(0.16997, -0.98545, 2.63999, 5.08904),
    vec4<f32>(0.94588, 0.32451, 2.94484, 5.37483),
    vec4<f32>(0.73914, -0.67356, 3.33188, 5.71715),
    vec4<f32>(0.54745, 0.83684, 5.09265, 7.06816),
    vec4<f32>(0.99696, -0.07794, 5.71390, 7.48688),
    vec4<f32>(0.41075, -0.91175, 6.49478, 7.98209),
    vec4<f32>(0.83483, 0.55051, 9.84748, 9.82872),
    vec4<f32>(0.88396, -0.46756, 11.10761, 10.43866),
    vec4<f32>(0.32105, 0.94706, 17.06894, 12.94010),
    vec4<f32>(0.98482, 0.17357, 19.08321, 13.68234),
    vec4<f32>(0.62548, -0.78024, 21.63014, 14.56680),
    vec4<f32>(0.67085, 0.74160, 32.95745, 17.98090),
);

/// Light a sun or moon of brightness `light` toward `L` glitters off the sea: how many of the
/// tiny facets in this pixel tilt just right to mirror it here. `g` is the slope of the waves
/// drawn, `var_` the spread of slopes too fine to draw, which widens and dims the glitter.
fn glitter(L: vec3<f32>, light: vec3<f32>, V: vec3<f32>, g: vec2<f32>, var_: f32) -> vec3<f32> {
    let H = normalize(V + L);
    let off = g + H.xz / max(H.y, 0.05);
    // Most facets lie near the slope of the wave; a few stand steeper, and those spread the path
    // wide close by, where the sun is mirrored from far off level.
    let d2 = dot(off, off);
    let steep = 3.0 * var_ + 0.012;
    let facets = 0.8 * exp(-d2 / (2.0 * var_)) / (TAU * var_) + 0.2 * exp(-d2 / (2.0 * steep)) / (TAU * steep);
    let mirror = 0.02 + 0.98 * pow(1.0 - max(dot(V, H), 0.0), 5.0);
    let s = mirror * facets / (4.0 * max(V.y, 0.1));
    // Rolls off instead of blowing out: bloom does the rest.
    return light * (s / (1.0 + s / 14.0)) * smoothstep(-0.02, 0.03, L.y);
}

/// Foam where the sea meets the land. `s` is how far out from the water's edge this is (m), `sea`
/// the sea state, `fw` meters per pixel: a bright line at the very edge, a wash running up and
/// back behind it, and a weaker line rolling in from farther out, all torn into lace.
fn surf(p: vec2<f32>, s: f32, sea: f32, t: f32, fw: f32) -> f32 {
    let reach = 0.9 + 1.7 * sea;
    if (s > reach * 2.6 + fw) {
        return 0.0;
    }
    // The gaps between two drifting noises make threads; from afar they blend into a pale tint.
    let a = vnoise(p * 2.1 + vec2<f32>(t * 0.16, -t * 0.11));
    let b = vnoise(p * 2.9 + vec2<f32>(-t * 0.13, t * 0.17) + 7.3);
    let threads = smoothstep(0.55, 0.95, 1.0 - abs(a - b) * 2.4);
    let lace = mix(threads, 0.4, smoothstep(0.12, 0.6, fw));
    // Each stretch of shore keeps its own time.
    let place = vnoise(p * 0.09) * 9.0;
    let front = reach * (0.5 + 0.32 * sin(t * 0.8 + place)) + (a - 0.5) * 0.35;
    let wide = 0.13 + 0.12 * sea + 0.4 * fw;
    let x = (s - front) / wide;
    let line = exp(-x * x) * (0.12 + 0.68 * lace);
    let wash = (1.0 - smoothstep(front * 0.3, max(front, 0.05), s)) * lace * 0.5;
    let edge = exp(-s / (0.1 + 0.25 * fw)) * (0.45 + 0.4 * lace);
    let u = fract(t * 0.13 + place * 0.5);
    let y = (s - reach * (2.4 - 1.7 * u) - (b - 0.5) * 0.5) / (wide * 1.3);
    let roller = exp(-y * y) * sin(3.14159 * u) * lace * 0.65;
    return max(max(line, wash), max(edge, roller));
}

/// The earth on the side of the map, where the land is cut off above the sea. Nothing is drawn
/// there, so the sea would show through under the land; instead what is seen of it that way is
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
    let water_depth = select(bed_depth, max(bed_depth, 0.0) + 0.5 * beyond, beyond > 0.0);
    let shore = select(shore_factor(bed_depth), 1.0, beyond > 0.0);

    // Slope of the wave field. What is too fine to draw isn't dropped but counted as roughness,
    // so distance turns waves into a sheen instead of a grid or a mirror.
    var g = vec2<f32>(0.0);
    var rough = 0.0009 + 0.0025 * sea;
    // Sets of waves: which of them stand high varies from place to place, so rows don't repeat.
    let sets = vnoise(xz * 0.017 - env.wind.xy * t * 0.002);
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
    let gusts = vnoise(xz * 0.025 - wind * t * 0.004) * 0.7 + vnoise(xz * 0.07 + 3.3) * 0.3;
    let detail = (0.035 + 0.06 * sea) * (0.35 + 1.1 * gusts);
    if (fw_least < 0.9) {
        // Bent crests, so the rows wander.
        let bent = xz + vnoise_d(xz * 0.13 + 4.7).yz * 0.6;
        for (var i = 0; i < 12; i++) {
            let fi = f32(i);
            let w = SHORT_WAVES[i];
            let d = vec2<f32>(way.x * w.x - way.y * w.y, way.y * w.x + way.x * w.y);
            let len = TAU / w.z;
            let across = abs(dot(d, px_x)) + abs(dot(d, px_y));
            let keep = 1.0 - smoothstep(len * 0.08, len * 0.33, across);
            let s = detail * (1.0 - 0.04 * fi);
            if (keep > 0.0) {
                g += d * (s * keep * cos(w.z * dot(d, bent) - w.w * t + fi * 1.7));
            }
            rough += 0.5 * s * s * (1.0 - keep * keep);
        }
    } else {
        rough += 3.9 * detail * detail;
    }
    g *= 1.0 - 0.55 * smoothstep(0.2, 2.0, fw);
    let rain = env.weather.y;
    if (rain > 0.01 && fw < 0.2) {
        g += rain_ripples(xz, t) * rain * (1.0 - smoothstep(0.03, 0.2, fw));
    }
    var stirred = vec3<f32>(0.0);
    let rb = ripples.bounds;
    if (ripples.count.x > 0.5 && fw < 0.6 && water_depth > 0.0
        && all(xz >= rb.xy) && all(xz <= rb.zw)) {
        stirred = creature_ripples(xz, t, fw);
        g += stirred.xy;
    }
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
    if (max(spec.r, max(spec.g, spec.b)) > 0.004) {
        // Patches of sea a few pixels across that catch the light and lose it again. Their size
        // goes up in doublings with distance, each blending into the next, so they stay put.
        let level = log2(max(fw * 2.0, 0.1));
        let q = xz * exp2(-floor(level));
        let turn = t * 0.6;
        let small = vnoise(q + vec2<f32>(turn, 3.1)) + vnoise(q * 1.37 + vec2<f32>(9.2, -turn));
        let large = vnoise(q * 0.5 + vec2<f32>(turn, 3.1)) + vnoise(q * 0.685 + vec2<f32>(9.2, -turn));
        let catches = mix(small, large, fract(level)) - 1.0;
        // Averages about 1.
        spec *= exp(5.0 * catches - 0.75);
    }

    // Water body: turquoise over sand in the shallows, blue farther out, dark where it's deep.
    let depth = max(water_depth, 0.0);
    let deep_col = vec3<f32>(0.004, 0.025, 0.055);
    let mid_col = vec3<f32>(0.006, 0.065, 0.105);
    let shallow_col = vec3<f32>(0.03, 0.26, 0.26);
    var body_albedo = mix(mix(deep_col, mid_col, exp(-depth * 0.09)), shallow_col, exp(-depth * 0.42));
    // Light comes through the tops of the waves, most of all looking toward the sun.
    let toward = max(dot(-V, normalize(vec3<f32>(env.sun.x, 0.15, env.sun.z))), 0.0);
    body_albedo += vec3<f32>(0.008, 0.075, 0.07) * smoothstep(0.15, 0.9, in.crest) * (0.25 + 0.75 * toward * toward)
        * (0.3 + 0.7 * sea) * (1.0 - smoothstep(0.4, 2.0, fw));
    body_albedo *= mix(1.0, 0.55, env.weather.z);
    let incoming = env.ambient.rgb * 1.2 + env.sun_color.rgb * max(env.sun.y, 0.0) * 0.35
        + env.moon_color.rgb * max(env.moon.y, 0.0) * 0.35;
    let body = body_albedo * incoming;
    // How much of the ground under the water shows through.
    let path = depth / max(V.y, 0.1);
    let trans = exp(-path * mix(0.45, 0.9, env.weather.y * 0.5 + env.weather.z * 0.5));

    // Surf along the shore.
    var foam = 0.0;
    // Fades in over the first centimeters, so the sea has no cut edge where it meets the sand.
    var film = 1.0;
    if (beyond > 0.0) {
        // Against the side of the map, where the land there stands out of the water.
        foam = surf(xz, beyond, sea, t, fw) * smoothstep(0.0, -0.1, bed_depth);
    } else if (bed_depth < 2.0) {
        // Depth of the moving water, and how far that puts it from the water's edge: a hand's
        // depth is close in on a steep beach and far out on a flat. A dead level bed has no edge.
        let thick = in.world.y - terrain_height(clamp(in.world.xz, vec2<f32>(-half), vec2<f32>(half)));
        film = smoothstep(0.0, 0.03, thick);
        let e = max(env.world.y / max(env.world.z - 1.0, 1.0), 0.4);
        let lo = max(inside - e, vec2<f32>(-half));
        let hi = min(inside + e, vec2<f32>(half));
        let bed = vec2<f32>(
            terrain_height(vec2<f32>(hi.x, inside.y)) - terrain_height(vec2<f32>(lo.x, inside.y)),
            terrain_height(vec2<f32>(inside.x, hi.y)) - terrain_height(vec2<f32>(inside.x, lo.y)),
        ) / (hi - lo);
        let steep = length(bed);
        foam = surf(xz, max(thick, 0.0) / max(steep, 0.03), sea, t, fw) * smoothstep(0.015, 0.06, steep);
    }
    foam *= 1.0 - smoothstep(1.0, 5.0, fw);
    // Whitecaps: only some crests break, in streaks along the wind.
    if (sea > 0.3 && in.crest > 0.45 && fw < 0.8) {
        let breaking = smoothstep(0.55, 0.75, vnoise(xz * 0.04 + t * 0.01));
        if (breaking > 0.0) {
            let along = vec2<f32>(dot(xz, wind), dot(xz, vec2<f32>(-wind.y, wind.x))) / max(length(wind), 0.1);
            let streak = vnoise(along * vec2<f32>(0.5, 2.2) + t * 0.2);
            let fnoise = fbm(xz * 1.3 + vec2<f32>(t * 0.15, -t * 0.11), 3);
            let caps = smoothstep(0.45, 0.9, in.crest) * smoothstep(0.3, 0.9, sea) * breaking * smoothstep(0.45, 0.7, streak * 0.6 + fnoise * 0.5);
            foam = max(foam, caps * env.sea.z * (1.0 - smoothstep(0.1, 0.8, fw)));
        }
    }
    if (stirred.z > 0.001) {
        // Broken up, not a disc.
        let churn = smoothstep(0.4, 0.7, fbm(xz * 4.0 + vec2<f32>(t * 0.7, -t * 0.5), 2));
        foam = max(foam, clamp(stirred.z, 0.0, 1.0) * churn * (1.0 - smoothstep(0.2, 0.6, fw)));
    }
    foam = clamp(foam, 0.0, 1.0);
    let foam_col = (env.ambient.rgb * 1.6 + env.sun_color.rgb * max(env.sun.y, 0.0) * 0.55
        + env.moon_color.rgb * max(env.moon.y, 0.0) * 0.5) * 0.9;

    // Premultiplied: what the water adds, and how much of the background it hides.
    var col = body * (1.0 - trans) * (1.0 - F) + refl * F + spec * (1.0 - foam);
    var a = 1.0 - trans * (1.0 - F);
    if (beyond > 0.0) {
        // No ground is drawn out here: a sandy bed stands in for it.
        col += vec3<f32>(0.34, 0.30, 0.19) * incoming * trans * (1.0 - F);
        a = 1.0;
    }
    col = mix(col, foam_col, foam) * film;
    a = mix(a, 1.0, foam) * film;

    // The ground beneath was already fogged; fog only this layer's own contribution.
    let f = fog_factor(dist);
    col = col * (1.0 - f) + fog_color(-V) * f * a;
    return vec4<f32>(col, a);
}
