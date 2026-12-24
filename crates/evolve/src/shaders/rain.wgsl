// Rain streaks falling through a box that wraps around the camera. Each streak is one quad:
// position holds its random seed, uv.x the side (-1, 1; the far layer -2, 2) and uv.y the end (0 top, 1 bottom).
// One that has just reached the ground is a few droplets thrown up there instead.
#import bevy_pbr::mesh_view_bindings::view
#import evolve::env::{env, fog_factor, fog_color, hash_u}
#import evolve::heights::terrain_height

struct Vertex {
    @location(0) position: vec3<f32>,
    @location(2) uv: vec2<f32>,
}

struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) alpha: f32,
    @location(2) color: vec3<f32>,
    // How far along a splash is, 0 to 1; below 0 for a streak.
    @location(3) splash: f32,
}

// Must match RAIN_BOX in weather_fx.rs.
const BOX: vec3<f32> = vec3<f32>(44.0, 26.0, 44.0);
// Must match RAIN_FAR in weather_fx.rs.
const FAR: f32 = 3.0;

fn hidden() -> VertexOutput {
    var out: VertexOutput;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.alpha = 0.0;
    out.color = vec3<f32>(0.0);
    out.splash = -1.0;
    return out;
}

/// Seconds a splash lasts.
const SPLASH: f32 = 0.17;

fn rain_color(to_cam: vec3<f32>, d: f32) -> vec3<f32> {
    let lit = env.ambient.rgb * 1.5 + env.horizon.rgb * 0.8 + env.sun_color.rgb * 0.03
        + vec3<f32>(0.8, 0.85, 1.0) * env.ambient.w * 1.5;
    return mix(lit, fog_color(-to_cam / max(d, 1e-3)), fog_factor(d));
}

@vertex
fn vertex(v: Vertex) -> VertexOutput {
    let seed = v.position;
    let pick = f32(hash_u(u32(seed.x * 65535.0) ^ (u32(seed.z * 65535.0) << 16u))) * (1.0 / 4294967296.0);
    let rain = env.weather.y;
    if (pick > rain) {
        return hidden();
    }
    let storm = env.weather.z;
    // One of eight extra speeds; see RAIN_EXTRA_PERIOD in weather_fx.rs.
    let extra = floor(pick * 8.0) * 0.25;
    let vel = vec3<f32>(env.wind.x * 0.7, -(8.5 + 3.0 * storm + extra), env.wind.y * 0.7);
    let cam = view.world_position;
    let far = abs(v.uv.x) > 1.5;
    let box = BOX * select(1.0, FAR, far);
    // Fall in world space by what the CPU has added up, then wrap into a box around the camera.
    var p = seed * box + env.rain.xyz - vec3<f32>(0.0, extra * env.rain.w, 0.0);
    let center = cam + vec3<f32>(0.0, 4.0, 0.0);
    p = center + (fract((p - center) / box + 0.5) - 0.5) * box;
    let ground = max(terrain_height(p.xz), env.world.x);
    if (p.y < ground) {
        let since = (ground - p.y) / -vel.y;
        if (far || since > SPLASH) {
            return hidden();
        }
        // Back along its way to where it struck. On the sea the water draws its own rings.
        let hit = p.xz - vel.xz * since;
        let foot = vec3<f32>(hit.x, terrain_height(hit) + 0.01, hit.y);
        if (foot.y < env.world.x) {
            return hidden();
        }
        let to_cam = cam - foot;
        let d = length(to_cam);
        let u = since / SPLASH;
        let size = 0.085 * (0.7 + 0.6 * fract(pick * 97.0));
        let across = normalize(vec3<f32>(to_cam.z, 0.0, -to_cam.x) + vec3<f32>(1e-5, 0.0, 0.0));
        let tall = normalize(cross(to_cam, across));
        let world = foot + across * sign(v.uv.x) * size + tall * sign(tall.y) * (1.0 - v.uv.y) * size;
        var out: VertexOutput;
        out.clip = view.clip_from_world * vec4<f32>(world + to_cam / max(d, 1e-3) * 0.05, 1.0);
        out.uv = vec2<f32>(sign(v.uv.x), 1.0 - v.uv.y);
        out.alpha = 0.8 * (1.0 - u * u) * (1.0 - smoothstep(9.0, 20.0, d));
        out.color = rain_color(to_cam, d);
        out.splash = u;
        return out;
    }
    let speed = length(vel);
    let dir = vel / speed;
    let len = speed * select(0.035, 0.08, far);
    let end = p + dir * len * v.uv.y;
    let to_cam = cam - end;
    let d = length(to_cam);
    let side = normalize(cross(dir, to_cam / max(d, 1e-3)));
    // At least about a pixel wide; thinner streaks fade instead of shimmering.
    let width = max(0.005, d * 0.0011);
    let world = end + side * width * sign(v.uv.x);

    var out: VertexOutput;
    out.clip = view.clip_from_world * vec4<f32>(world, 1.0);
    out.uv = vec2<f32>(sign(v.uv.x), v.uv.y);
    // The far layer takes over where the near one fades out.
    let near_fade = select(smoothstep(1.0, 4.0, d), smoothstep(12.0, 22.0, d), far);
    let far_fade = 1.0 - smoothstep(box.x * 0.25, box.x * 0.5, d);
    out.alpha = (0.13 + 0.03 * storm) * select(1.0, 1.8, far) * (0.005 / width * 0.7 + 0.3) * near_fade * far_fade;
    out.color = rain_color(to_cam, d);
    out.splash = -1.0;
    return out;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    if (in.splash >= 0.0) {
        // Out to the sides, up and down again.
        var throws = array<vec2<f32>, 4>(vec2<f32>(-0.95, 0.55), vec2<f32>(-0.3, 0.95), vec2<f32>(0.42, 0.8), vec2<f32>(0.9, 0.4));
        let u = in.splash;
        var b = 0.0;
        for (var i = 0; i < 4; i++) {
            let at = throws[i] * vec2<f32>(0.2 + 0.7 * u, 3.4 * u * (1.1 - u));
            b = max(b, 1.0 - smoothstep(0.07, 0.2, length(in.uv - at)));
        }
        b = clamp(in.alpha * b, 0.0, 1.0);
        return vec4<f32>(in.color * b, b);
    }
    let edge = 1.0 - abs(in.uv.x);
    let along = sin(in.uv.y * 3.14159);
    let a = clamp(in.alpha * edge * along, 0.0, 1.0);
    return vec4<f32>(in.color * a, a);
}
