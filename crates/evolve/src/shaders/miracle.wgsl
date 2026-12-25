// What the powers throw up: sparks, fire, smoke, dust, rock, shafts of light, shock rings and the
// great wave, all in one material so fire and smoke can be drawn mixed, back to front. Outputs
// premultiplied alpha: light has none (it adds to what is behind), smoke and rock cover it.
#import bevy_pbr::{
    mesh_functions,
    mesh_view_bindings::view,
    view_transformations::position_world_to_clip,
}
#import evolve::env::{env, sky_clear, fog_factor, fog_color, vnoise, TAU}
#import evolve::heights::terrain_height

/// Soft noise that tiles, for ragged edges; looked up, since smoke covers a lot of the screen.
@group(#{MATERIAL_BIND_GROUP}) @binding(102) var noise_map: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(103) var noise_sampler: sampler;

// Must match `Look` in miracles.rs.
const GLOW: i32 = 0;
const FLAME: i32 = 1;
const SMOKE: i32 = 2;
const ROCK: i32 = 3;
const DROP: i32 = 4;
const SHAFT: i32 = 5;
const RING: i32 = 6;
const WAVE: i32 = 7;

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    // Light from fires near by, falling on smoke. The wave: its slope along its way, in x.
    @location(1) glow: vec3<f32>,
    // Across the sprite, -1..1; a shaft has its length in y (0..1), a ring its way round (turns).
    @location(2) uv: vec2<f32>,
    // Its look plus a seed (0..1), its age (0..1 of its life), its heat, its size in m.
    @location(4) more: vec4<f32>,
    @location(5) color: vec4<f32>,
}

struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) more: vec4<f32>,
    @location(4) glow: vec3<f32>,
    // rgb fog color toward here, w how much of it there is.
    @location(5) fog: vec4<f32>,
    @location(6) @interpolate(flat) look: i32,
    // Height over the ground or the sea, m (by corners: smoke covers too much of the screen to
    // look it up for every pixel).
    @location(7) over: f32,
}

@vertex
fn vertex(v: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let model = mesh_functions::get_world_from_local(v.instance_index);
    var p = v.position;
    out.look = i32(floor(v.more.x));
    out.glow = v.glow;
    if (out.look == WAVE) {
        // The crest stands higher here and lower there, runs ahead and lags, and leans over.
        let t = env.misc.w;
        let lean = p.y / 7.0;
        p.y *= 0.84 + 0.3 * vnoise(vec2<f32>(p.x * 0.05, t * 0.3));
        p.z += (vnoise(vec2<f32>(p.x * 0.035 + 9.0, t * 0.12)) - 0.5) * 5.0 + lean * lean * lean * lean * 1.6;
        out.glow = vec3<f32>(v.glow.x * length(model[1].xyz), 0.0, 0.0);
    }
    out.world = (model * vec4<f32>(p, 1.0)).xyz;
    out.clip = position_world_to_clip(out.world);
    out.over = 1e3;
    if (out.look != WAVE && out.look != ROCK && v.more.w > 0.3) {
        out.over = out.world.y - max(terrain_height(out.world.xz), env.world.x);
    }
    out.uv = v.uv;
    out.color = v.color;
    if (out.look == WAVE) {
        // Which way it runs, and half its length.
        out.color = vec4<f32>(normalize(model[2].xyz), v.color.w);
    }
    out.more = v.more;
    let to = out.world - view.world_position;
    let d = length(to);
    out.fog = vec4<f32>(fog_color(to / max(d, 1e-3)), fog_factor(d));
    return out;
}

fn tex(p: vec2<f32>) -> f32 {
    return textureSampleLevel(noise_map, noise_sampler, p, 0.0).r;
}

/// Night cools and greys the whole picture (see env.rs); what glows keeps its own color, so it is
/// warmed and saturated here by about as much as the grading will take away.
fn ungrade(c: vec3<f32>) -> vec3<f32> {
    let post = view.color_grading.post_saturation;
    let dark = clamp((0.95 - post) / 0.3, 0.0, 1.0);
    let w = c * vec3<f32>(1.0 + 0.375 * dark, 1.0, 1.0 - 0.375 * dark);
    let luma = dot(w, vec3<f32>(0.2126, 0.7152, 0.0722));
    return max(vec3<f32>(luma) + (w - luma) / clamp(post, 0.5, 1.0), vec3<f32>(0.0));
}

/// The glow of burning gas: deep red, then orange, then nearly white.
fn fire(heat: f32) -> vec3<f32> {
    let h = clamp(heat, 0.0, 1.4);
    let h2 = h * h;
    return vec3<f32>(1.0, 0.2, 0.025) * h2 * 4.2 + vec3<f32>(1.0, 0.62, 0.2) * h2 * h2 * 3.6;
}

/// Light falling on something small and dull facing `n`; `open` is how much of the sun gets to it.
fn daylight(n: vec3<f32>, open: f32) -> vec3<f32> {
    let sun = (0.35 + 0.65 * dot(n, env.sun.xyz)) * smoothstep(-0.08, 0.1, env.sun.y);
    let moon = (0.35 + 0.65 * dot(n, env.moon.xyz)) * smoothstep(-0.08, 0.1, env.moon.y);
    return env.ambient.rgb * (0.95 + 0.4 * n.y)
        + (env.sun_color.rgb * max(sun, 0.0) + env.moon_color.rgb * max(moon, 0.0)) * 0.5 * open
        + vec3<f32>(0.75, 0.8, 1.0) * env.ambient.w * 0.5;
}

/// Whether the land hides this point where it is cut off at the edge of the map: no ground is
/// drawn on that side (water.wgsl paints it on the sea), so nothing else would hide it.
fn behind_cut(p: vec3<f32>) -> bool {
    let eye = view.world_position;
    let half = env.world.y * 0.5 - 0.01;
    let to = p - eye;
    let along = select(to.xz, vec2<f32>(1e-6), abs(to.xz) < vec2<f32>(1e-6));
    let a = (vec2<f32>(-half) - eye.xz) / along;
    let b = (vec2<f32>(half) - eye.xz) / along;
    let near = min(a, b);
    let far = max(a, b);
    let enter = max(near.x, near.y);
    if (enter <= 0.0 || enter >= 1.0 || enter >= min(far.x, far.y)) {
        return false;
    }
    let q = eye + to * enter;
    return terrain_height(clamp(q.xz, vec2<f32>(-half), vec2<f32>(half))) > q.y;
}

fn wave(in: VertexOutput) -> vec4<f32> {
    let t = env.misc.w;
    let along = in.uv.x;
    let q = in.uv.y;
    let model_way = in.color.xyz;
    let ground = max(terrain_height(in.world.xz), env.world.x);
    let thick = in.world.y - ground;
    let film = smoothstep(0.0, 0.25, thick);
    if (film <= 0.0 || behind_cut(in.world)) {
        return vec4<f32>(0.0);
    }
    let to_cam = view.world_position - in.world;
    let dist = length(to_cam);
    let V = to_cam / dist;
    // Water is dragged up the face, so its streaks run up it; behind the crest it heaps.
    let run = max(q, -4.0) * 0.02 + min(q + 4.0, 0.0) * 0.05;
    // Too fine to see from afar, where it would only shimmer.
    let rough = 1.0 - 0.8 * smoothstep(60.0, 260.0, dist);
    let a = mix(0.5, tex(vec2<f32>(along * 0.045, run - t * 0.05)), rough);
    let b = mix(0.5, tex(vec2<f32>(along * 0.09 + 0.3, run * 1.7 - t * 0.09)), rough);
    let c = tex(vec2<f32>(along * 0.02 - t * 0.01, q * 0.03 + 0.6));
    let side = vec3<f32>(-model_way.z, 0.0, model_way.x);
    let N = normalize(vec3<f32>(0.0, 1.0, 0.0) - model_way * (in.glow.x + (a - 0.5) * 0.9 * rough) + side * (b - 0.5) * 0.8 * rough);
    let ndv = max(dot(N, V), 0.0);
    let F = 0.02 + 0.98 * pow(1.0 - ndv, 5.0) * 0.75;
    var R = reflect(-V, N);
    R.y = abs(R.y);
    let refl = sky_clear(normalize(R), false);
    // Dark and thick at the foot, green where the light comes through the top.
    let tall = clamp(thick / 6.0, 0.0, 1.0);
    let lip = smoothstep(-7.0, 0.5, q) * smoothstep(0.35, 1.0, tall);
    let through = 0.45 + 0.55 * max(dot(-V, normalize(vec3<f32>(env.sun.x, 0.15, env.sun.z))), 0.0);
    let albedo = mix(vec3<f32>(0.012, 0.085, 0.105), vec3<f32>(0.04, 0.33, 0.29) * (0.6 + 0.8 * through), lip);
    let incoming = env.ambient.rgb * 1.2 + env.sun_color.rgb * max(env.sun.y, 0.0) * 0.35
        + env.moon_color.rgb * max(env.moon.y, 0.0) * 0.35;
    // White along the crest, torn into lace down the face and trailing off behind, and churned
    // where the wave's foot and edges run over the ground.
    let crest = smoothstep(-9.0, -0.5, q) * (1.0 - smoothstep(0.2, 3.6, q));
    let face = smoothstep(0.0, 1.0, q) * 0.24;
    let trail = exp(q / 26.0) * step(q, 0.0) * 0.2;
    // (Not where the flood itself peters out, which would draw a line of foam far behind it.)
    let churn = (1.0 - smoothstep(0.3, 1.6, thick)) * 0.36 * smoothstep(-62.0, -38.0, q);
    let lace = mix(0.6, 1.0 - abs(a - b) * 2.6, rough);
    let foam = smoothstep(0.52, 1.1, lace * 0.42 + c * 0.2 + max(max(crest * 0.55, face), max(trail, churn)));
    let white = (env.ambient.rgb * 1.5 + env.sun_color.rgb * max(env.sun.y, 0.0) * 0.55
        + env.moon_color.rgb * max(env.moon.y, 0.0) * 0.5) * (0.72 + 0.3 * a);
    var col = mix(mix(albedo * incoming, refl, F), white, foam);
    // Behind, the flood thins out over the ground it covers; far to its sides the wave sinks away.
    let ends = 1.0 - smoothstep(0.6, 0.99, abs(along) / in.color.w);
    let alpha = film * mix(0.93 * smoothstep(-78.0, -30.0, q) , 1.0, foam * smoothstep(-78.0, -50.0, q)) * ends;
    col = mix(col, in.fog.rgb, in.fog.w);
    return vec4<f32>(col * alpha, alpha);
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    if (in.look == WAVE) {
        return wave(in);
    }
    let seed = fract(in.more.x);
    let u = in.more.y;
    let uv = in.uv;
    var a = in.color.a;
    var light = vec3<f32>(0.0);
    var cover = 0.0;

    if (in.look == SHAFT) {
        // Soft edges, a bright heart, and rays drifting slowly through it.
        let x2 = uv.x * uv.x;
        let edge = (1.0 - x2) * (1.0 - x2);
        let rays = 0.45 + 1.1 * tex(vec2<f32>(uv.x * 0.16 + seed + u * 0.05, uv.y * 0.05 + u * 0.1));
        light = in.color.rgb * a * edge * (exp(-x2 * 4.0) * rays + 0.4 * exp(-x2 * 30.0));
        // One that stands on the ground melts into it, rather than ending in a straight line.
        light *= mix(1.0, smoothstep(-0.1, clamp(in.more.w * 0.9, 0.4, 2.5), in.over), in.more.z);
        return vec4<f32>(ungrade(light) * (1.0 - 0.6 * in.fog.w), 0.0);
    }
    if (in.look == RING) {
        // A pool of light: a filled round, fading outward.
        if (in.more.z < 0.0) {
            let out = 0.5 + 0.5 * uv.x;
            let soft = 1.0 - out * out;
            return vec4<f32>(ungrade(in.color.rgb) * a * soft * soft, 0.0);
        }
        // Sharp in front, trailing off behind it, and broken along its way round.
        let x = uv.x - 0.55;
        let front = exp(-x * x * select(7.0, 60.0, x > 0.0)) * smoothstep(-1.0, -0.4, uv.x);
        let gaps = 0.35 + 1.3 * tex(vec2<f32>(uv.y * 3.0 + seed, uv.x * 0.07 + seed));
        a = clamp(a * front * gaps, 0.0, 1.0);
        // Heat is how much of it is dust, which covers; the rest is light.
        let dust = in.more.z;
        light = mix(ungrade(in.color.rgb), in.color.rgb * daylight(vec3<f32>(0.0, 1.0, 0.0), 1.0), dust);
        light = mix(light, in.fog.rgb, in.fog.w * dust);
        return vec4<f32>(light * a, a * dust);
    }

    let r2 = dot(uv, uv);
    if (r2 >= 1.0 && in.look != FLAME) {
        return vec4<f32>(0.0);
    }
    // Clouds and fires melt into the ground instead of being cut off by it.
    if (in.more.w > 0.3 && in.look != ROCK) {
        a *= smoothstep(-0.02, 0.5, in.over / min(in.more.w, 3.0));
        if (a < 0.003) {
            return vec4<f32>(0.0);
        }
    }

    switch (in.look) {
        case FLAME: {
            // A tongue licking up: broad low down, a point above, eaten into by rising noise.
            let up = 0.5 + 0.5 * uv.y;
            let sway = (tex(vec2<f32>(seed * 5.0, uv.y * 0.12 - u * 0.5)) - 0.5) * 1.1 * up;
            let x = abs(uv.x + sway);
            let n = tex(vec2<f32>(uv.x * 0.16 + seed * 7.0, uv.y * 0.13 - u * 0.45 + seed * 3.0));
            let wide = mix(0.85, 0.12, smoothstep(0.15, 1.0, up));
            let body = min(1.0 - x / wide, up * 3.5) * (1.0 - up * up);
            let edge = (1.0 - uv.x * uv.x) * (1.0 - uv.y * uv.y);
            let m = clamp(body * 1.1 + (n - 0.5) * 1.5 - u * 0.55, 0.0, 1.0) * smoothstep(0.0, 0.25, edge);
            light = ungrade(fire(sqrt(m) * (1.05 - 0.4 * u)) * in.color.rgb) * a;
            cover = 0.3 * m * a;
        }
        case SMOKE: {
            // Each puff turns as it goes, and frays from its edges inward as it thins.
            let turn = seed * TAU + (seed - 0.5) * 2.4 * u;
            let rot = mat2x2<f32>(cos(turn), sin(turn), -sin(turn), cos(turn));
            let q = rot * uv * 0.17 + vec2<f32>(seed * 7.3, seed * 3.1 - u * 0.05);
            let n1 = tex(q);
            // Too thin here to show, whatever the finer noise says.
            if (1.0 - r2 + (n1 - 0.5) * 0.975 + 0.2625 - 0.45 * u <= 0.0) {
                return vec4<f32>(0.0);
            }
            let n = n1 * 0.65 + tex(q * 2.7 + 0.37) * 0.35;
            let body = 1.0 - r2 + (n - 0.5) * 1.5 - 0.45 * u;
            a *= smoothstep(0.0, 0.7, body);
            if (a < 0.003) {
                return vec4<f32>(0.0);
            }
            // Lit as a ball, its lumps brighter on the side toward the light.
            let right = view.world_from_view[0].xyz;
            let top = view.world_from_view[1].xyz;
            let N = right * uv.x + top * uv.y + view.world_from_view[2].xyz * sqrt(1.0 - r2);
            let toward = vec2<f32>(dot(env.light.xyz, right), dot(env.light.xyz, top));
            let lumps = clamp(0.72 + (n1 - tex(q + rot * toward * 0.045)) * 2.6, 0.25, 1.3);
            let hot = clamp(in.more.z * (0.25 + (n - 0.28) * 2.2), 0.0, 1.2);
            var col = in.color.rgb * (daylight(N, lumps) * (0.55 + 0.45 * lumps) + in.glow);
            col = mix(col, in.fog.rgb, in.fog.w);
            light = (col + ungrade(fire(hot))) * a;
            cover = a;
        }
        case ROCK: {
            // A tumbling lump: a rough outline and a few flat faces.
            let turn = seed * TAU + in.more.z;
            let ang = atan2(uv.y, uv.x) + turn;
            let r = 0.72 + 0.14 * sin(ang * 3.0 + seed * 40.0) + 0.08 * sin(ang * 5.0 + seed * 90.0);
            let r1 = sqrt(r2);
            let fw = clamp(0.001 * length(in.world - view.world_position) / in.more.w, 0.03, 0.4);
            a *= 1.0 - smoothstep(r - fw, r + fw, r1);
            let facet = floor(ang / TAU * 5.0) * TAU / 5.0 - turn;
            let N = normalize(vec3<f32>(cos(facet) * 0.7, 0.55 + sin(facet) * 0.6, 0.35));
            light = mix(in.color.rgb * (daylight(N, 1.0) + in.glow), in.fog.rgb, in.fog.w) * a;
            cover = a;
        }
        case DROP: {
            // Spray: small, soft, white.
            let s = 1.0 - sqrt(r2);
            a = clamp(a * s * s * 1.6, 0.0, 1.0);
            light = mix(in.color.rgb * daylight(vec3<f32>(0.0, 1.0, 0.0), 1.0), in.fog.rgb, in.fog.w) * a;
            cover = a;
        }
        default: {
            // A glowing dot.
            let s = 1.0 - sqrt(r2);
            light = ungrade(in.color.rgb) * a * s * s;
        }
    }
    return vec4<f32>(light, cover);
}
