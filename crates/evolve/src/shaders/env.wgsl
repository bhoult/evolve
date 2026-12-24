// Shared environment for the custom shaders: sun, moon, sky colors, weather, waves, plus noise
// and the sky/cloud model used by the sky dome, water reflections and cloud shadows.
#define_import_path evolve::env

#import bevy_pbr::mesh_view_bindings::view

struct Env {
    // xyz toward the sun, w sun visibility.
    sun: vec4<f32>,
    // rgb sun radiance in display units (after cloud dimming), w daylight.
    sun_color: vec4<f32>,
    // xyz toward the moon, w moon visibility.
    moon: vec4<f32>,
    // rgb moonlight in display units, w night (how much the stars show).
    moon_color: vec4<f32>,
    // xyz toward the light that casts shadows (sun or moon), w how far off they are drawn, m.
    light: vec4<f32>,
    zenith: vec4<f32>,
    // rgb horizon and fog color, w fog density (exponential squared).
    horizon: vec4<f32>,
    // rgb ambient light in display units, averaged over all directions; w lightning flash.
    ambient: vec4<f32>,
    // cloud cover, rain, storm, wetness of the ground.
    weather: vec4<f32>,
    // xy wind m/s, zw cloud scroll offset in meters.
    wind: vec4<f32>,
    // water level, terrain size, terrain resolution, terrain height.
    world: vec4<f32>,
    // wave choppiness, sea state 0..1, foam amount, unused.
    sea: vec4<f32>,
    // xyz star rotation axis, w angle.
    stars: vec4<f32>,
    // xyz toward the latest lightning bolt.
    flash_dir: vec4<f32>,
    // rgb fog glow toward the light, w its exponent.
    fog_sun: vec4<f32>,
    // clouds on, sway on, unused, wall time in seconds (wrapped).
    misc: vec4<f32>,
    // xyz how far the rain has fallen (wrapped to its box), w seconds of rain for the streaks'
    // extra speeds (wrapped).
    rain: vec4<f32>,
    // rgb the glow low in the sky around a rising or setting sun, w how near the sun is to that.
    dusk: vec4<f32>,
    // per wave: direction xy, wavenumber, phase.
    waves: array<vec4<f32>, 8>,
    wave_amp: array<vec4<f32>, 2>,
    // The shade of what stands on the ground (shade.rs; read it with `standing` in ground.wgsl).
    // The near map: its low corner (x, z), texels to the meter, how much it counts.
    shade_near: vec4<f32>,
    // The far map: its low corner (x and z alike), texels along a side, texels to the meter, 1 if
    // crowns cast shadows.
    shade_far: vec4<f32>,
    // How dark the ground gets at most: under crowns, beside low things, in the crowns' shadows;
    // and how much of it under trees is leaf litter.
    shade_deep: vec4<f32>,
    // The near map, a byte a texel, then the far one, four (crowns, low things, shadows, unused).
    shade: array<u32>,
}

@group(#{MATERIAL_BIND_GROUP}) @binding(100) var<storage, read> env: Env;

const CLOUD_Y: f32 = 1500.0;
/// How tall the tallest clouds stand above their flat bases, and how wide they are, m.
const CLOUD_TALL: f32 = 1300.0;
const CLOUD_SCALE: f32 = 2100.0;
const TAU: f32 = 6.2831853;

fn hash_u(x: u32) -> u32 {
    var h = x;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return h ^ (h >> 16u);
}

fn hash2i(p: vec2<i32>) -> f32 {
    let h = hash_u(u32(p.x) * 1597334677u ^ hash_u(u32(p.y) + 0x9e3779b9u));
    return f32(h) * (1.0 / 4294967296.0);
}

fn hash3i(p: vec3<i32>) -> vec3<f32> {
    let a = hash_u(u32(p.x) * 1597334677u ^ hash_u(u32(p.y) * 3812015801u ^ hash_u(u32(p.z) + 0x9e3779b9u)));
    let b = hash_u(a);
    let c = hash_u(b);
    return vec3<f32>(f32(a), f32(b), f32(c)) * (1.0 / 4294967296.0);
}

fn hash12(p: vec2<f32>) -> f32 {
    return hash2i(vec2<i32>(floor(p)));
}

/// Smooth value noise in [0, 1].
fn vnoise(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash2i(i);
    let b = hash2i(i + vec2<i32>(1, 0));
    let c = hash2i(i + vec2<i32>(0, 1));
    let d = hash2i(i + vec2<i32>(1, 1));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

/// Value noise with its gradient: (value, d/dx, d/dy).
fn vnoise_d(p: vec2<f32>) -> vec3<f32> {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let du = 6.0 * f * (1.0 - f);
    let a = hash2i(i);
    let b = hash2i(i + vec2<i32>(1, 0));
    let c = hash2i(i + vec2<i32>(0, 1));
    let d = hash2i(i + vec2<i32>(1, 1));
    let k1 = b - a;
    let k2 = c - a;
    let k4 = a - b - c + d;
    return vec3<f32>(a + k1 * u.x + k2 * u.y + k4 * u.x * u.y, du * vec2<f32>(k1 + k4 * u.y, k2 + k4 * u.x));
}

fn grad2(i: vec2<i32>) -> vec2<f32> {
    let a = hash2i(i) * TAU;
    return vec2<f32>(cos(a), sin(a));
}

/// Gradient noise in about [0, 1]: smoother and less blocky than value noise.
fn gnoise(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = dot(grad2(i), f);
    let b = dot(grad2(i + vec2<i32>(1, 0)), f - vec2<f32>(1.0, 0.0));
    let c = dot(grad2(i + vec2<i32>(0, 1)), f - vec2<f32>(0.0, 1.0));
    let d = dot(grad2(i + vec2<i32>(1, 1)), f - vec2<f32>(1.0, 1.0));
    return 0.5 + 0.75 * mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm(p0: vec2<f32>, octaves: i32) -> f32 {
    var p = p0;
    var sum = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    for (var o = 0; o < octaves; o++) {
        sum += amp * vnoise(p);
        norm += amp;
        p = next_octave(p);
        amp *= 0.5;
    }
    return sum / norm;
}

fn fog_factor(dist: f32) -> f32 {
    let d = dist * env.horizon.w;
    return 1.0 - exp(-d * d);
}

/// Fog color seen along `dir`, including the glow toward the sun.
fn fog_color(dir: vec3<f32>) -> vec3<f32> {
    let s = pow(max(dot(dir, env.light.xyz), 0.0), env.fog_sun.w);
    return env.horizon.rgb + env.fog_sun.rgb * s + dusk_glow(dir);
}

/// The colour at the horizon at dawn and dusk: strong toward the sun, almost none behind.
fn dusk_glow(dir: vec3<f32>) -> vec3<f32> {
    if (env.dusk.w < 0.001) {
        return vec3<f32>(0.0);
    }
    let az = normalize(env.sun.xz + vec2<f32>(1e-4, 0.0));
    let toward = 0.5 + 0.5 * dot(normalize(dir.xz + vec2<f32>(0.0, 1e-4)), az);
    let t2 = toward * toward;
    return env.dusk.rgb * (0.06 + 0.94 * t2 * t2);
}

/// Where a point on the cloud layer falls in the clouds' noise.
fn cloud_coord(p: vec2<f32>) -> vec2<f32> {
    let q = (p + env.wind.zw) * (1.0 / CLOUD_SCALE);
    // Warp the domain a little so the shapes look less like blobs.
    let w = vec2<f32>(vnoise(q * 0.7 + vec2<f32>(3.1, 7.7)), vnoise(q * 0.7 + vec2<f32>(11.4, 2.3)));
    return q + (w - 0.5) * 0.9;
}

/// How high the noise must rise to make a cloud.
fn cloud_threshold() -> f32 {
    return 0.66 - 0.54 * env.weather.x;
}

/// The two broadest octaves of `fbm`, which give a cloud its bulk.
fn cloud_bulk(p: vec2<f32>) -> f32 {
    return 0.5 * vnoise(p) + 0.25 * vnoise(next_octave(p));
}

fn next_octave(p: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(p.x * 1.6 - p.y * 1.2, p.x * 1.2 + p.y * 1.6) + vec2<f32>(17.3, -9.1);
}

/// Cloud cover at a point on the cloud layer (x, 0..1) and how thick it is there (y, 0..1).
fn cloud_field(p: vec2<f32>, octaves: i32) -> vec2<f32> {
    let f = fbm(cloud_coord(p), octaves);
    let cover = env.weather.x;
    let th = cloud_threshold();
    return vec2<f32>(smoothstep(th, th + 0.18 - 0.06 * cover, f), clamp((f - th) * 3.0, 0.0, 1.0));
}

fn cloud_density(p: vec2<f32>, octaves: i32) -> f32 {
    return cloud_field(p, octaves).x;
}

/// Fraction of direct light reaching a world point through the clouds.
fn cloud_shadow(p: vec3<f32>) -> f32 {
    // A light near the horizon would reach the clouds from too far off: their shadows fade out first.
    let high = smoothstep(0.05, 0.14, env.light.y);
    if (env.misc.x < 0.5 || high <= 0.0) {
        return 1.0;
    }
    let l = env.light.xyz;
    let q = p.xz + l.xz / l.y * (CLOUD_Y - p.y);
    let d = cloud_density(q, 3);
    return 1.0 - d * 0.75 * (1.0 - 0.6 * env.weather.x) * high;
}

fn rotate_axis(v: vec3<f32>, axis: vec3<f32>, angle: f32) -> vec3<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return v * c + cross(axis, v) * s + axis * dot(axis, v) * (1.0 - c);
}

fn stars(dir: vec3<f32>, points: bool) -> vec3<f32> {
    let d = rotate_axis(dir, env.stars.xyz, -env.stars.w);
    // Coarse enough that a star's soft disc spans a few pixels: smaller ones twinkle as the view turns.
    let scale = 130.0;
    let p = d * scale;
    let cell = vec3<i32>(floor(p));
    let r = hash3i(cell);
    let center = vec3<f32>(cell) + 0.25 + 0.5 * r;
    let dist = length(p - center);
    let bright = select(0.0, pow(r.x, 7.0), r.y > 0.80 && points);
    let star = bright * (1.0 - smoothstep(0.0, 0.25, dist));
    let tint = mix(vec3<f32>(0.75, 0.85, 1.0), vec3<f32>(1.0, 0.9, 0.75), r.z);
    // A faint band of milky way.
    let across = dot(d, normalize(vec3<f32>(0.3, 0.2, 0.93))) * 4.0;
    let band = exp(-across * across);
    let milky = band * (0.5 + fbm(vec2<f32>(atan2(d.z, d.x), d.y) * 6.0, 3)) * 0.02;
    return tint * star * 3.5 + vec3<f32>(0.75, 0.8, 1.0) * milky;
}

/// The clear sky along `dir` without clouds: gradient, glow around the sun, sun and moon disks,
/// stars at night.
fn sky_clear(dir: vec3<f32>, disks: bool) -> vec3<f32> {
    let up = clamp(dir.y, 0.0, 1.0);
    // Deep overhead, paling gradually on the way down, with a band of haze low over the horizon.
    let low = 1.0 - up;
    let h = 0.75 * low * low * low + 0.25 * exp(-16.0 * up);
    var col = mix(env.zenith.rgb, env.horizon.rgb, h);
    let cs = dot(dir, env.sun.xyz);
    // Glow around the sun, broad near the horizon like the fog's.
    col += env.fog_sun.rgb * pow(max(dot(dir, env.light.xyz), 0.0), env.fog_sun.w) * (0.35 + 0.65 * h);
    col += env.sun_color.rgb * (0.025 * pow(max(cs, 0.0), 64.0) + 0.12 * pow(max(cs, 0.0), 900.0));
    // It hugs the horizon once the sun is down.
    col += dusk_glow(dir) * exp(-mix(12.0, 6.0, smoothstep(-0.13, 0.03, env.sun.y)) * up);
    let night = env.moon_color.w;
    if (night > 0.01) {
        // No single stars in reflections: on moving water they'd be stray sparks.
        col += stars(dir, disks) * night * smoothstep(0.0, 0.15, dir.y);
    }
    if (disks) {
        // A low sun stays orange instead of washing out to white.
        let sun_r = 0.99993;
        let k = mix(1.4, 9.0, smoothstep(0.0, 0.35, env.sun.y));
        col += env.sun_color.rgb * k * smoothstep(sun_r, sun_r + 0.00003, cs) * smoothstep(-0.01, 0.0, dir.y);
        let cm = dot(dir, env.moon.xyz);
        if (env.moon.w > 0.0 && cm > 0.99) {
            let moon_r = 0.99965;
            // Rough maria on the disk.
            let t = normalize(cross(env.moon.xyz, vec3<f32>(0.0, 1.0, 0.0)));
            let b = cross(t, env.moon.xyz);
            let uv = vec2<f32>(dot(dir, t), dot(dir, b)) * 1200.0;
            let maria = 0.75 + 0.25 * fbm(uv * 0.12, 3);
            let disk = smoothstep(moon_r, moon_r + 0.00006, cm);
            col += vec3<f32>(1.0, 0.97, 0.9) * 2.6 * maria * disk * env.moon.w;
            col += env.moon_color.rgb * 0.05 * pow(max(cm, 0.0), 2500.0) * env.moon.w;
        }
        // The moon's glow in the damp air: a close halo and a wide faint one.
        let near_moon = max(cm, 0.0);
        col += env.moon_color.rgb * (0.03 * pow(near_moon, 150.0) + 0.018 * pow(near_moon, 18.0)) * env.moon.w;
    }
    return col;
}

/// Clouds along `dir` from `origin`: premultiplied rgb and coverage. A few steps up through a
/// layer of flat-bottomed heaps, so they show sides and bright tops; only their bulk is looked up
/// at each step, the fine detail once. Unlit (for reflections) takes just two steps.
fn clouds(origin: vec3<f32>, dir: vec3<f32>, octaves: i32, lit: bool) -> vec4<f32> {
    if (env.misc.x < 0.5 || dir.y < 0.003 || octaves <= 0) {
        return vec4<f32>(0.0);
    }
    let t = (CLOUD_Y - origin.y) / dir.y;
    let haze = 1.0 - exp(-t / 22000.0);
    let q = cloud_coord(origin.xz + dir.xz * t);
    let cover = env.weather.x;
    let storm = env.weather.z;
    let warm = env.dusk.w;
    let th = cloud_threshold();

    // Far off, detail squashed flat by the slant would streak and shimmer: it fades to its
    // average, the finest first.
    let sharp = 1.0 - 0.9 * smoothstep(3500.0, 12000.0, t);
    let coarse = 1.0 - 0.45 * smoothstep(5000.0, 14000.0, t);
    var detail = 0.0;
    var amp = 0.125;
    var dq = next_octave(next_octave(q));
    for (var o = 2; o < 5; o++) {
        var v = 0.5;
        if (o < octaves) {
            v = mix(0.5, vnoise(dq), select(sharp, coarse, o == 2));
            dq = next_octave(dq);
        }
        detail += amp * v;
        amp *= 0.5;
    }

    let steps = select(2, 10, lit);
    let inv = 1.0 / f32(steps);
    // Low down, steps so far apart would show as stacked layers: there the clouds stand less tall.
    let along = dir.xz * (CLOUD_TALL / (max(dir.y, 0.2) * CLOUD_SCALE));
    let soft = 0.13 - 0.03 * cover;
    var through = 1.0;
    var height = 0.0;
    var first = 0.0;
    for (var i = 0; i < steps; i++) {
        let h = (f32(i) + 0.5) * inv;
        let f = (cloud_bulk(q + along * h) + detail) / 0.96875;
        if (i == 0) {
            first = f;
        }
        let a = 1.0 - exp(-5.5 * inv * smoothstep(0.0, soft, f - th - 0.2 * h * sqrt(h)));
        height += through * a * h;
        through *= 1.0 - a;
        if (through < 0.02) {
            break;
        }
    }
    let solid = 1.0 - through;
    if (solid < 0.002) {
        return vec4<f32>(0.0);
    }
    let top = smoothstep(0.05, 0.55, height / solid);

    var open = 0.6;
    if (lit) {
        // Light reaching this point from the sun: thinner toward the sun means brighter.
        let l = env.light.xyz;
        let off = l.xz / max(l.y, 0.25) * (260.0 / CLOUD_SCALE);
        let f = (cloud_bulk(q + off) + detail) / 0.96875;
        open = exp(-smoothstep(0.0, 0.3, f - th) * (1.5 + cover));
    }
    // Lit from above by day; a low sun shines in under them and lights their thin edges.
    let by_day = (0.12 + 0.88 * top) * (0.3 + 0.7 * open);
    let by_dusk = 1.3 * (1.0 - 0.75 * smoothstep(0.0, 0.25, first - th)) * (0.4 + 0.6 * open);
    let light = mix(by_day, by_dusk, warm * 0.85);
    // Thick parts of an overcast are darker underneath, so it has shape too.
    let overcast = smoothstep(0.45, 1.0, cover);
    let base = 1.0 - smoothstep(0.35, 0.72, first) * overcast * mix(0.3, 0.72, storm);
    // Thin edges in front of the sun shine.
    let cs = max(dot(dir, env.sun.xyz), 0.0);
    let silver = (pow(cs, 10.0) * through * 0.1 + pow(cs, 60.0) * (1.0 - 0.7 * solid) * 0.12) * (1.0 - 0.4 * warm);
    var col = env.sun_color.rgb * (0.02 + mix(0.20, 0.085, warm) * light + silver);
    let cm = max(dot(dir, env.moon.xyz), 0.0);
    col += env.moon_color.rgb * (0.01 + 0.06 * by_day + pow(cm, 60.0) * (0.10 + 0.2 * through) + 0.5 * pow(cm, 900.0));
    col += (env.ambient.rgb * 0.75 + env.zenith.rgb * 0.35) * (0.6 + 0.5 * top) * mix(1.0, 0.45, storm);
    col *= base;
    // Lightning lights the clouds from inside.
    let flash = env.ambient.w;
    if (flash > 0.0) {
        let fd = max(dot(dir, env.flash_dir.xyz), 0.0);
        // Strongest around the bolt, and through the thin parts more than the thick ones, so the
        // deck's shapes stand out for a moment.
        let glow = 0.25 + 1.6 * pow(fd, 5.0) + 4.0 * pow(fd, 30.0);
        col += vec3<f32>(0.72, 0.78, 1.0) * flash * glow * mix(1.3, 0.35, smoothstep(0.35, 0.75, first)) * solid;
    }
    col = mix(col, fog_color(dir), haze);
    let d = solid * (1.0 - 0.85 * smoothstep(0.6, 1.0, haze));
    return vec4<f32>(col * d, d);
}

/// The full sky along `dir` as seen from `origin`.
fn sky_color(origin: vec3<f32>, dir: vec3<f32>, octaves: i32, lit: bool, disks: bool) -> vec3<f32> {
    return sky_over(sky_clear(dir, disks), origin, dir, octaves, lit);
}

/// The full sky along `dir` from `origin`, given the clear sky there (from `sky_clear`).
fn sky_over(clear: vec3<f32>, origin: vec3<f32>, dir: vec3<f32>, octaves: i32, lit: bool) -> vec3<f32> {
    var col = clear;
    let c = clouds(origin, dir, octaves, lit);
    col = col * (1.0 - c.a) + c.rgb;
    let flash = env.ambient.w;
    col += vec3<f32>(0.5, 0.55, 0.7) * flash * 0.1;
    // Below the horizon the sky is fog.
    let below = smoothstep(0.0, -0.03, dir.y);
    return mix(col, fog_color(dir), below);
}
