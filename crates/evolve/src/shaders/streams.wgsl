// Where water runs over the land and which water joins the open sea, from the network that streams.rs
// keeps on the GPU: a few words for each point of the grid the simulation works water out on.
#define_import_path evolve::streams

#import evolve::env::{env, vnoise, vnoise_d}
#import evolve::ground::{band, nearest_point}
#import evolve::inland::rain_rings

struct Net {
    // Points along a side, 0 until there's a world.
    res: u32,
    // Env clock when it was sent.
    since: f32,
    spare: vec2<u32>,
    // Three to a point, as `Net::pack` has them. First: which neighbour its water runs to (3 bits),
    // whether a stream begins there and whether it soaks away in the ground ahead, how open to the sea
    // it is to be (4 bits), and where it lay and is to lie off its grid point (10 bits each). Then the
    // flow it had and is to have (8 bits each), how steeply it fell and is to (6 bits each), and how
    // open it was. Then for the cell it's the first corner of: which of the points around begin
    // stretches of stream that come into it (`around` in streams.rs).
    points: array<u32>,
}
@group(#{MATERIAL_BIND_GROUP}) @binding(103) var<storage, read> net: Net;

// These must match streams.rs.
const EASE: f32 = 1.2;
const STRAY: f32 = 0.4;
const STEEPEST: f32 = 1.575;
var<private> TO: array<vec2<i32>, 8> = array<vec2<i32>, 8>(
    vec2<i32>(-1, -1), vec2<i32>(0, -1), vec2<i32>(1, -1), vec2<i32>(-1, 0),
    vec2<i32>(1, 0), vec2<i32>(-1, 1), vec2<i32>(0, 1), vec2<i32>(1, 1),
);

/// How far the network has got from what it was to what it is to be, 0 to 1.
fn eased() -> f32 {
    let gone = env.misc.w - net.since;
    // (The clock starts over now and then.)
    return select(smoothstep(0.0, EASE, gone), 1.0, gone < 0.0);
}

fn point(k: i32) -> vec2<u32> {
    return vec2<u32>(net.points[3 * k], net.points[3 * k + 1]);
}

fn open_point(k: i32, done: f32) -> f32 {
    let w = point(k);
    return mix(f32(w.y >> 28u), f32((w.x >> 5u) & 15u), done) / 15.0;
}

/// How much of the open sea's waves the water at a spot gets: 1 on any coast, 0 in a pond that only
/// happens to lie as low as the sea. On land, what the nearest water has.
fn open_to_sea(xz: vec2<f32>) -> f32 {
    let n = i32(net.res);
    let g = (xz / env.world.y + 0.5) * f32(n - 1);
    if (n < 2 || any(g < vec2<f32>(0.0)) || any(g > vec2<f32>(f32(n - 1)))) {
        return 1.0;
    }
    let c = min(vec2<i32>(g), vec2<i32>(n - 2));
    let f = g - vec2<f32>(c);
    let k = c.y * n + c.x;
    let done = eased();
    return mix(
        mix(open_point(k, done), open_point(k + 1, done), f.x),
        mix(open_point(k + n, done), open_point(k + n + 1, done), f.x),
        f.y,
    );
}

/// The stretch of stream nearest to a spot.
struct Stream {
    // Meters from its edge, below 0 in the water; 9 if there's none near.
    edge: f32,
    // Half its width, m.
    half: f32,
    // The way it runs, and the way out from its middle to here.
    way: vec2<f32>,
    out: vec2<f32>,
    // How steeply it falls (m per m), and what flows in it (m² of hillside).
    fall: f32,
    flow: f32,
}

fn flow_of(q: u32) -> f32 {
    return select(4.0 * exp2((f32(q) - 1.0) / 16.0), 0.0, q == 0u);
}

fn half_width(flow: f32) -> f32 {
    let r = sqrt(flow);
    return min(min(0.025 * r, 0.6 + 0.005 * r), 1.0);
}

/// Half its width where it springs from the ground or soaks away.
fn tip(half: f32) -> f32 {
    return half * (0.15 + 0.5 * smoothstep(0.12, 0.5, half));
}

/// Where a point of the network lies, in cells.
fn place(at: vec2<i32>, w: vec2<u32>, done: f32) -> vec2<f32> {
    let was = vec2<f32>(f32((w.x >> 9u) & 31u), f32((w.x >> 14u) & 31u));
    let now = vec2<f32>(f32((w.x >> 19u) & 31u), f32((w.x >> 24u) & 31u));
    return vec2<f32>(at) + (mix(was, now, done) / 31.0 - 0.5) * 2.0 * STRAY;
}

fn point_flow(w: vec2<u32>, done: f32) -> f32 {
    return mix(flow_of(w.y & 255u), flow_of((w.y >> 8u) & 255u), done);
}

fn point_fall(w: vec2<u32>, done: f32) -> f32 {
    return mix(f32((w.y >> 16u) & 63u), f32((w.y >> 22u) & 63u), done) / 63.0 * STEEPEST;
}

/// The stream at a spot. Each point's water runs along a curve from halfway to the next point to
/// halfway to the one after, bent toward the one between, so the curves join without a kink. The one
/// whose edge is nearest wins; the way it runs is blended, or it would jump where two streams meet.
/// `px` is meters per pixel.
fn stream_at(xz: vec2<f32>, px: f32) -> Stream {
    var s: Stream;
    s.edge = 9.0;
    s.half = 0.05;
    s.way = vec2<f32>(1.0, 0.0);
    s.out = vec2<f32>(0.0);
    let n = i32(net.res);
    let g = (xz / env.world.y + 0.5) * f32(n - 1);
    if (n < 4 || any(g < vec2<f32>(0.0)) || any(g > vec2<f32>(f32(n - 1)))) {
        return s;
    }
    let here = min(vec2<i32>(g), vec2<i32>(n - 2));
    var left = net.points[3 * (here.y * n + here.x) + 2];
    if (left == 0u) {
        return s;
    }
    let done = eased();
    let cell = env.world.y / f32(n - 1);
    // It wanders, or it would show the eight ways the grid has. Must match `bend` in streams.rs.
    var bent = xz + vnoise_d(xz * 0.75).yz * 0.1;
    if (px < 0.1) {
        bent += vnoise_d(xz * 2.3 + 3.0).yz * 0.035;
    }
    let p = (bent / env.world.y + 0.5) * f32(n - 1);
    var way = vec2<f32>(0.0);
    var fall = 0.0;
    var flow = 0.0;
    var sum = 1e-9;
    while (left != 0u) {
        // (Counted over the 6 x 6 points around, row by row, without the corners.)
        let bit = firstTrailingBit(left);
        left &= left - 1u;
        let k = i32(bit + 1u + select(0u, 1u, bit > 3u) + select(0u, 1u, bit > 27u));
        let a_at = here + vec2<i32>(k % 6, k / 6) - 2;
        let a = point(a_at.y * n + a_at.x);
        // (Dried up since.)
        let flow_a = point_flow(a, done);
        if (flow_a <= 0.0) {
            continue;
        }
        let b_at = a_at + TO[a.x & 7u];
        let b = point(b_at.y * n + b_at.x);
        let on = (b.y & 0xffffu) != 0u;
        let pa = place(a_at, a, done);
        let pb = place(b_at, b, done);
        var pd = pb;
        if (on) {
            let d_at = b_at + TO[b.x & 7u];
            pd = place(d_at, point(d_at.y * n + d_at.x), done);
        }
        let springs = (a.x & 8u) != 0u;
        let begin = select((pa + pb) * 0.5, pa, springs);
        let end = (pb + pd) * 0.5;
        let middle = 0.25 * begin + 0.5 * pb + 0.25 * end;
        let flow_b = select(flow_a, max(point_flow(b, done), flow_a), on);
        let fall_a = point_fall(a, done);
        let fall_b = select(fall_a, point_fall(b, done), on);
        var half_a = half_width(flow_a);
        var half_b = half_width(flow_b);
        if (springs) {
            half_a = tip(half_a);
        }
        if ((a.x & 16u) != 0u) {
            half_b = tip(half_b);
        }
        for (var part = 0; part < 2; part++) {
            let u = select(begin, middle, part == 1);
            let v = select(middle, end, part == 1);
            let along = v - u;
            let long2 = dot(along, along) + 1e-6;
            let t = clamp(dot(p - u, along) / long2, 0.0, 1.0);
            let off = (p - u - along * t) * cell;
            let d = length(off);
            let q = (f32(part) + t) * 0.5;
            let wide = mix(half_a, half_b, q);
            let edge = d - wide;
            let w = exp(-9.0 * max(edge, -wide)) * min(flow_a * 0.1, 1.0);
            way += along * (w / sqrt(long2));
            fall += w * mix(fall_a, fall_b, q);
            flow += w * mix(flow_a, flow_b, q);
            sum += w;
            if (edge < s.edge) {
                s.edge = edge;
                s.half = wide;
                s.out = off / max(d, 1e-3);
            }
        }
    }
    s.way = way / max(length(way), 1e-6);
    s.fall = fall / sum;
    s.flow = flow / sum;
    return s;
}

/// Noise drawn out along the way a stream runs and carried down it at `speed`: how light it is (x,
/// about 0.5), and its slope. Two patterns take turns, as in `inland::carried`. `f` is how many of
/// its threads there are to the meter, `reach` how far it's drawn out.
fn run_by(xz: vec2<f32>, way: vec2<f32>, speed: f32, f: f32, reach: f32) -> vec3<f32> {
    let when = env.misc.w * 0.45 + vnoise(xz * 0.04);
    var sum = vec3<f32>(0.0);
    for (var k = 0; k < 2; k++) {
        let u = fract(when + 0.5 * f32(k));
        let q = xz - way * (speed * (u - 0.5) / 0.45) + vec2<f32>(17.3, 5.1) * f32(k);
        let w = 1.0 - abs(2.0 * u - 1.0);
        sum += w * 0.18 * vnoise_d((q - way * 1.5 * reach) * f);
        sum += w * 0.32 * vnoise_d((q - way * 0.5 * reach) * f);
        sum += w * 0.32 * vnoise_d((q + way * 0.5 * reach) * f);
        sum += w * 0.18 * vnoise_d((q + way * 1.5 * reach) * f);
    }
    return sum;
}

/// A stream on the ground, for the ground to be lit with.
struct Brook {
    color: vec3<f32>,
    // How far its ripples tilt its surface.
    slope: vec2<f32>,
    // How much of the ground its water covers, how much of that is white, and how far its bank dips
    // down to it.
    cover: f32,
    white: f32,
    dip: f32,
}

/// Farther than this from its edge a stream leaves the ground as it is, m.
fn bank_reach(half: f32) -> f32 {
    return 0.12 + 0.4 * half;
}

/// `ground` is the color of the ground, `above` how high it lies over the sea, `pond` how deep one
/// stands there, `n2` and `n3` the ground's noise, `px` meters per pixel.
fn brook(xz: vec2<f32>, ground: vec3<f32>, s: Stream, above: f32, pond: f32, n2: f32, n3: f32, px: f32) -> Brook {
    var out: Brook;
    // The smallest threads fade away in the grass, and a stream ends in the sea or a pond.
    let shown = smoothstep(8.0, 24.0, s.flow) * smoothstep(-0.02, 0.18, above) * (1.0 - smoothstep(0.05, 0.16, pond));
    let big = smoothstep(0.4, 0.85, s.half);
    // Here the bank is worn, there it's grown over.
    let worn = smoothstep(0.32, 0.72, vnoise(xz * 1.3 + 7.7) * 0.65 + n2 * 0.35);
    let edge = s.edge + (n2 - 0.5) * min(0.5 * s.half, 0.1);
    // A big stream doesn't fill its bed: bars of gravel lie bare along its sides.
    let shore = edge + big * (0.05 + 0.3 * worn);
    let soft = max(0.01, 0.55 * px);
    let narrow = min(2.0 * s.half / max(px, 1e-3), 1.0);
    out.cover = (1.0 - smoothstep(-soft, soft, shore)) * narrow * shown;

    // Earth on the banks where they're worn. (Evenly dark all along, it looked like the shadow of
    // something laid on the grass.)
    let reach = (0.05 + 0.24 * s.half) * (0.15 + 1.45 * worn);
    let damp = (1.0 - smoothstep(0.0, reach, edge + (n3 - 0.5) * 0.06)) * narrow * shown;
    let earth = vec3<f32>(0.115, 0.083, 0.050) * (0.65 + 0.7 * n2);
    out.color = mix(ground, earth, damp * (0.2 + 0.6 * worn));
    out.dip = damp * (1.0 - out.cover) * 0.5 * smoothstep(0.02, 0.12, s.half);
    if (shore - soft > 0.0 && edge > 0.0) {
        return out;
    }

    // Its depth: a hollow across, with shallows at the sides of the big ones.
    let u = clamp(1.0 + shore / max(s.half, 0.02), 0.0, 1.0);
    let deep = clamp(0.01 * sqrt(s.flow) - 0.02, 0.004, 0.6);
    let depth = deep * 1.4 * (1.0 - u * u) * mix(1.0, 1.0 - 0.6 * u, big) + 0.004;
    let speed = clamp(pow(deep, 0.6667) * sqrt(max(s.fall, 0.003)) / 0.035, 0.15, 2.4);
    let rush = smoothstep(0.1, 0.6, s.fall) * smoothstep(0.01, 0.06, deep);

    // What runs by: threads of light and dark, which tilt its surface too.
    let seen = 1.0 - smoothstep(0.05, 0.22, px);
    let fine = 1.0 - smoothstep(0.03, 0.1, px);
    var light = 0.5;
    if (seen > 0.0) {
        // (Drawn out in steps no longer than the noise is fine, or it's rungs of a ladder.)
        var run = run_by(xz, s.way, speed, 7.0, 0.1 + 0.04 * rush);
        if (fine > 0.0) {
            let little = run_by(xz, s.way, speed, 16.0, 0.05 + 0.01 * rush);
            run = vec3<f32>(mix(run.x, 0.5 * run.x + 0.5 * little.x, fine), run.yz + little.yz * 0.8 * fine);
        }
        light = clamp((run.x - 0.5) * 1.7 + 0.5, 0.0, 1.0);
        out.slope = run.yz * (0.04 + 0.13 * smoothstep(0.15, 1.4, speed)) * seen;
    }
    let rain = rain_rings(xz, env.misc.w, px) * smoothstep(0.01, 0.05, depth);

    // Its bed of washed gravel and stones, some of them standing out of the water.
    let gravel = vec3<f32>(0.115, 0.092, 0.058);
    var tone = 1.0;
    var stands = 0.0;
    let near = 1.0 - smoothstep(0.02, 0.08, px);
    if (near > 0.0) {
        let q = (xz + out.slope * depth * 2.0) * 8.0;
        let stone = nearest_point(q + (vec2<f32>(vnoise(q * 1.7), vnoise(q * 1.7 + 8.3)) - 0.5) * 0.6);
        let size = 0.16 + 0.4 * stone.w * stone.w;
        let pebble = 1.0 - smoothstep(size * 0.75, size, stone.z);
        tone = mix(1.0, mix(0.8, 0.88 + 0.45 * fract(stone.w * 7.3), pebble), near);
        stands = pebble * smoothstep(0.8, 0.9, stone.w) * smoothstep(0.3, 0.65, u) * near * (1.0 - smoothstep(0.1, 0.2, depth));
    }
    let bed = mix(gravel, ground * 0.5, 0.25) * tone;

    // Clear water: the bed shows through, greener and darker the deeper it lies.
    // (More than so little water would do: gravel alone, under a grey sky, passed for a road.)
    let through = exp(-(depth * 1.5 + 0.03) * vec3<f32>(11.0, 4.6, 4.4));
    var water = bed * through + vec3<f32>(0.010, 0.066, 0.072) * (1.0 - through);
    // The current shows by the light in it, as on the sea.
    let tilt = clamp(-dot(out.slope, env.light.xz) * 9.0, -1.0, 1.0);
    water *= (1.0 + 0.45 * tilt) * (0.86 + 0.28 * light);
    water += vec3<f32>(0.025, 0.045, 0.05) * (smoothstep(0.62, 0.8, light) * smoothstep(0.12, 0.9, speed) * seen);
    // Streaks drift along in it, crisp on one side.
    let streak = smoothstep(0.55, 0.62, light) * (1.0 - smoothstep(0.62, 0.9, light));
    water += vec3<f32>(0.05, 0.075, 0.075) * (streak * smoothstep(0.1, 0.6, speed) * seen);
    // White where it tumbles, in threads, and where it rubs along its banks.
    let least = 0.76 - 0.2 * rush;
    let threads = smoothstep(least, least + 0.16, light) * smoothstep(0.0, 0.35, rush);
    let rubs = smoothstep(0.55, 0.95, u) * rush * 0.35 * smoothstep(0.45, 0.6, light);
    out.white = max(clamp(mix(0.16 * rush, max(threads, rubs), seen), 0.0, 1.0) * 0.8, rain.z * 0.7);
    water = mix(water, vec3<f32>(0.72, 0.78, 0.79), out.white);
    water = mix(water, gravel * 1.25 * (0.8 + 0.5 * n2), stands);
    out.slope += rain.xy;
    out.cover *= 1.0 - stands;

    let bare = (1.0 - smoothstep(-soft, soft, edge)) * narrow * shown * big;
    out.color = mix(out.color, gravel * 1.5 * (tone - 0.1) * (0.8 + 0.4 * n3), bare);
    out.color = mix(out.color, water, (1.0 - smoothstep(-soft, soft, shore)) * narrow * shown);
    return out;
}
