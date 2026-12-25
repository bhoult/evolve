// Water small and large: the short waves and the glitter that the sea (water.wgsl) shares with the
// lakes, ponds and streams on the land (terrain.wgsl), and how those are shaded.
#define_import_path evolve::inland

#import evolve::env::{env, sky_clear, sky_over, vnoise, vnoise_d, hash3i, TAU}
#import evolve::ground::nearest_point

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

/// The wind's heading as one group of waves follows it, and how high they stand. A wave can't just
/// turn with the wind: its crests are counted from the middle of the map, so far out a slow turn
/// would sweep them past. Instead each keeps to a fixed heading near the wind's, dies down as the
/// wind turns away from it and rises again on the next. `turn` staggers the groups, so some always
/// stand high. As env.rs does for the big waves.
fn heading(way: vec2<f32>, turn: f32) -> vec3<f32> {
    let sector = TAU / 12.0;
    let at = atan2(way.y, way.x) / sector + turn;
    let x = 2.0 * fract(at) - 1.0;
    let a = (floor(at) + 0.5 - turn) * sector;
    return vec3<f32>(cos(a), sin(a), 1.18 * (1.0 - x * x * x * x));
}

/// The short waves from the `first` one down: the slope they add at `xz`, and the spread of the
/// slopes too fine to draw there. `detail` is how steep they are, `px_x` and `px_y` how far apart
/// neighbouring pixels are.
fn short_waves(xz: vec2<f32>, way: vec2<f32>, t: f32, px_x: vec2<f32>, px_y: vec2<f32>, detail: f32, first: i32) -> vec3<f32> {
    var g = vec2<f32>(0.0);
    var rough = 0.0;
    // Bent crests, so the rows wander.
    let bent = xz + vnoise_d(xz * 0.13 + 4.7).yz * 0.6;
    var ways = array<vec3<f32>, 3>(heading(way, 0.0), heading(way, 0.3333), heading(way, 0.6667));
    for (var i = first; i < 12; i++) {
        let fi = f32(i);
        let w = SHORT_WAVES[i];
        let h = ways[i % 3];
        let d = vec2<f32>(h.x * w.x - h.y * w.y, h.y * w.x + h.x * w.y);
        let len = TAU / w.z;
        let across = abs(dot(d, px_x)) + abs(dot(d, px_y));
        let keep = 1.0 - smoothstep(len * 0.08, len * 0.33, across);
        let s = detail * (1.0 - 0.04 * fi) * h.z;
        if (keep > 0.0) {
            g += d * (s * keep * cos(w.z * dot(d, bent) - w.w * t + fi * 1.7));
        }
        rough += 0.5 * s * s * (1.0 - keep * keep);
    }
    return vec3<f32>(g, rough);
}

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

/// Rain on water: the slope of the rings its drops make (xy), and the white of a drop just struck
/// (z, 0 to 1). `px` is meters per pixel.
fn rain_rings(p: vec2<f32>, t: f32, px: f32) -> vec3<f32> {
    let seen = env.weather.y * (1.0 - smoothstep(0.03, 0.16, px));
    if (seen <= 0.004) {
        return vec3<f32>(0.0);
    }
    var g = vec2<f32>(0.0);
    var struck = 0.0;
    for (var layer = 0; layer < 2; layer++) {
        let q = p * (1.9 + 1.1 * f32(layer)) + vec2<f32>(3.7, 1.3) * f32(layer);
        let cell = floor(q);
        // Each cell is struck at a time of its own, and each time somewhere else in it.
        let clock = t * 0.9 + hash3i(vec3<i32>(i32(cell.x), i32(cell.y), layer)).z;
        let r = hash3i(vec3<i32>(i32(cell.x), i32(cell.y), layer + 2 * i32(floor(clock)) + 2));
        // In a light rain many aren't.
        if (r.z > 0.25 + 0.75 * env.weather.y) {
            continue;
        }
        let u = fract(clock);
        let to = q - (cell + 0.3 + 0.4 * r.xy);
        let d = length(to);
        let x = d - u * 0.42;
        g += to / max(d, 1e-3) * (sin(x * 34.0) * exp(-x * x * 150.0) * (1.0 - u) * (1.0 - u));
        struck = max(struck, (1.0 - smoothstep(0.015, 0.05, d)) * (1.0 - smoothstep(0.04, 0.12, u)));
    }
    return vec3<f32>(g * 1.2 * seen, struck * 0.45 * seen);
}

/// Ripples carried along by water running at `flow` m/s: their slope (xy), and a pattern for foam
/// to break up by (z, about 0 to 1). The pattern rides with the water for a couple of seconds and
/// starts over, two of them taking turns: carried on forever, the different speeds from place to
/// place would shear it to shreds.
fn carried(p: vec2<f32>, flow: vec2<f32>, t: f32, px: f32) -> vec3<f32> {
    let coarse = 1.0 - smoothstep(0.25, 0.65, px);
    let fine = 1.0 - smoothstep(0.08, 0.22, px);
    var sum = vec3<f32>(0.0, 0.0, 0.5);
    if (coarse <= 0.0) {
        return sum;
    }
    // Neighbouring stretches start over at different times, or the whole stream
    // would pulse; not much different, or the stagger itself would fold the pattern.
    let when = t * 0.45 + vnoise(p * 0.04);
    sum.z = 0.0;
    for (var k = 0; k < 2; k++) {
        let turn = when + 0.5 * f32(k);
        let u = fract(turn);
        let q = p - flow * ((u - 0.5) / 0.45) + vec2<f32>(17.3, 5.1) * f32(k);
        let big = vnoise_d(q * 1.1);
        // (Each turned from the last, or their grids line up into squares.)
        let q2 = vec2<f32>(q.x * 0.809 - q.y * 0.588, q.x * 0.588 + q.y * 0.809) * 3.1;
        let little = vnoise_d(q2 + 9.4);
        let turned = vec2<f32>(little.y * 0.809 + little.z * 0.588, little.z * 0.809 - little.y * 0.588);
        let w = 1.0 - abs(2.0 * u - 1.0);
        var foam = big.x * 0.45 + little.x * 0.55;
        if (fine > 0.0) {
            foam = mix(foam, big.x * 0.2 + little.x * 0.4 + vnoise(vec2<f32>(q.x * 0.423 + q.y * 0.906, q.y * 0.423 - q.x * 0.906) * 8.3) * 0.4, fine);
        }
        sum += w * vec3<f32>((big.yz * 0.6 * coarse + turned * fine) * 0.09, mix(0.5, foam, coarse));
    }
    return sum;
}

/// What still or running water on the land mirrors along `r`: the sky with its clouds, and low
/// down the banks and trees around it, which it is too costly to look up.
fn inland_mirror(p: vec3<f32>, r: vec3<f32>, incoming: vec3<f32>, clouds: bool) -> vec3<f32> {
    let clear = sky_clear(r, false);
    var sky = clear;
    if (clouds) {
        sky = mix(clear, sky_over(clear, p, r, 2, false), 0.6);
    }
    return mix(vec3<f32>(0.045, 0.075, 0.03) * incoming, sky, 0.45 + 0.55 * smoothstep(0.04, 0.3, r.y));
}

/// The light falling on water, for what is seen in it.
fn water_light() -> vec3<f32> {
    return env.ambient.rgb * 1.2 + env.sun_color.rgb * max(env.sun.y, 0.0) * 0.35
        + env.moon_color.rgb * max(env.moon.y, 0.0) * 0.35;
}

/// How fast water runs down ground with this normal, m/s.
fn running_flow(n: vec3<f32>) -> vec2<f32> {
    let fall = length(n.xz);
    return n.xz / max(fall, 1e-4) * min(3.0 * sqrt(fall), 2.2) * smoothstep(0.01, 0.05, fall);
}

/// The surface of water deep enough to have one of its own: color and opacity. `n` is its normal
/// (straight up on a lake), `depth` how deep it is, `stirred` the rings creatures make in it and
/// `open` how much of the sun or moon the clouds let through.
fn lake_surface(p: vec3<f32>, n: vec3<f32>, v: vec3<f32>, depth: f32, stirred: vec3<f32>, open: f32,
    px_x: vec2<f32>, px_y: vec2<f32>) -> vec4<f32> {
    let t = env.misc.w;
    let px = length(abs(px_x) + abs(px_y));
    let wind = env.wind.xy;
    let blow = length(wind);
    let way = select(vec2<f32>(1.0, 0.0), wind / max(blow, 1e-4), blow > 0.05);
    // Cat's paws: gusts darken patches of a lake and leave others smooth. Sheltered at the shore.
    let gusts = smoothstep(0.25, 0.8, vnoise(p.xz * 0.09 + env.wind.zw * 0.004));
    let detail = (0.008 + 0.05 * smoothstep(0.0, 16.0, blow)) * (0.25 + 1.1 * gusts) * (0.35 + 0.65 * smoothstep(0.2, 1.5, depth));
    let waves = short_waves(p.xz, way, t, px_x, px_y, detail, 3);
    let flow = running_flow(n);
    let ripple = carried(p.xz, flow, t, px).xy * smoothstep(0.0, 0.5, length(flow));
    let rain = rain_rings(p.xz, t, px);
    let g = n.xz / max(n.y, 0.1) * vec2<f32>(-1.0) + waves.xy + ripple + stirred.xy + rain.xy;
    let N = normalize(vec3<f32>(-g.x, 1.0, -g.y));
    let rough = 0.0012 + waves.z + 0.004 * smoothstep(0.0, 1.0, length(flow));

    let ndv = clamp(dot(N, v), 0.0, 1.0);
    let F = 0.02 + 0.98 * pow(1.0 - ndv, 5.0 * exp(-2.69 * sqrt(rough)));
    var r = reflect(-v, N);
    r.y = abs(r.y);
    let light = water_light();
    let body = mix(vec3<f32>(0.03, 0.17, 0.15), vec3<f32>(0.006, 0.045, 0.06), smoothstep(0.3, 4.0, depth)) * light;
    let glint = (glitter(env.sun.xyz, env.sun_color.rgb, v, g, rough) + glitter(env.moon.xyz, env.moon_color.rgb, v, g, rough)) * open;
    // The deeper the water looked through, the less of its bed shows.
    let trans = exp(-depth / max(v.y, 0.15) * 0.7);
    let foam = clamp(max(stirred.z, rain.z), 0.0, 1.0);
    let through = max(1.0 - trans * (1.0 - F), 0.05);
    let seen = (body * (1.0 - trans) * (1.0 - F) + inland_mirror(p, r, light, true) * F + glint) / through;
    let alpha = max(smoothstep(0.1, 0.35, depth) * min(through, 0.98), foam * 0.9);
    return vec4<f32>(mix(seen, light * 0.8, foam * 0.8), alpha);
}

/// Water lying on the ground or running over it, as the lit ground is to show it.
struct Shallows {
    color: vec3<f32>,
    // How far its ripples tilt the surface.
    slope: vec2<f32>,
    // How much of the ground it covers.
    cover: f32,
}

/// `ground` is the color of the ground under it, `n` its normal, `running` 0 for a pond to 1 for a
/// stream, `lumps` a noise that makes its edge uneven, `px` meters per pixel.
fn shallows(xz: vec2<f32>, ground: vec3<f32>, n: vec3<f32>, depth: f32, running: f32, lumps: f32, px: f32) -> Shallows {
    var out: Shallows;
    // The depth fades out over a metre or two of bank. Shown like that it was a smear on the grass:
    // instead the water ends where it's a finger deep, at a line a pixel or so soft.
    let edge = 0.015 + 0.012 * (lumps - 0.5);
    let soft = clamp(0.004 + 0.03 * px, 0.004, 0.014);
    out.cover = smoothstep(edge - soft, edge + soft, depth);
    // Past it, a rim of soaked earth.
    let rim = smoothstep(0.006, 0.016, depth);
    out.color = ground * (1.0 - 0.5 * rim);
    if (out.cover <= 0.0) {
        return out;
    }
    let flow = running_flow(n) * running;
    let c = carried(xz, flow, env.misc.w, px);
    let rain = rain_rings(xz, env.misc.w, px) * smoothstep(0.02, 0.05, depth);
    out.slope = c.xy * (0.35 + 0.65 * running) + rain.xy;
    // Washed gravel on a stream's bed, silt in a pond, sinking into green dark as it deepens.
    var bed = mix(vec3<f32>(0.05, 0.055, 0.03), vec3<f32>(0.085, 0.08, 0.05), running) * (0.75 + 0.5 * lumps);
    let seen = 1.0 - smoothstep(0.03, 0.1, px);
    if (seen > 0.0) {
        // Looked at through ripples, the stones waver. Pushed about so they aren't round, a few of them big, the rest lost in the gravel.
        let q = (xz + c.xy * depth * 0.6) * 5.5;
        let stone = nearest_point(q + (vec2<f32>(vnoise(q * 1.7), vnoise(q * 1.7 + 8.3)) - 0.5) * 0.55);
        let size = 0.16 + 0.42 * stone.w * stone.w;
        let pebble = 1.0 - smoothstep(size * 0.7, size, stone.z);
        let tone = 0.72 + 0.5 * fract(stone.w * 7.3) * pebble - 0.14 * (1.0 - pebble);
        bed *= mix(1.0, tone + 0.25, seen * mix(0.4, 1.0, running));
    }
    // (Bluer than so little water is: gravel alone under a grey sky passed for a road.)
    let water = mix(bed, mix(vec3<f32>(0.02, 0.105, 0.125), vec3<f32>(0.01, 0.05, 0.06), smoothstep(0.2, 1.0, depth)), 1.0 - 0.7 * exp(-depth * 9.0));
    out.color = mix(out.color, water, out.cover);
    // White water where it tumbles down steeply, in threads that ride along with it.
    let steep = smoothstep(0.2, 0.5, length(n.xz)) * running * smoothstep(0.03, 0.08, depth);
    let threads = mix(0.35, smoothstep(0.5, 0.64, c.z), 1.0 - smoothstep(0.04, 0.3, px));
    out.color = mix(out.color, vec3<f32>(0.75, 0.8, 0.8), max(steep * threads * 0.75, rain.z * 0.7));
    return out;
}
