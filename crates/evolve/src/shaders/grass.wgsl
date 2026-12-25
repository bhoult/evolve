// Blades of grass around the camera (grass.rs). Each vertex works out where its blade stands, from
// a window of the terrain kept in a buffer: on what ground, how high, how bent by the wind, and
// how far away. Blades thin out with distance while those left grow wider, so the meadow stays as
// full, then sink into the ground, which is painted the same color.
#import bevy_pbr::{
    mesh_functions,
    view_transformations::position_world_to_clip,
    forward_io::{Vertex, VertexOutput, FragmentOutput},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    lighting::F_AB,
    mesh_view_bindings::{lights, view},
}
#import evolve::env::{env, vnoise, gnoise, fbm, cloud_shadow}
#import evolve::streams::stream_at
#import evolve::ground::{meadow, rock_cover, rock_edge, ROCK_EDGE, sand_cover, tussock, tussock_shade, dips, open_sky, wet_shade, wet_rough, standing_there, sky_left, sun_left, under_trees, litter}

// Must match grass.rs.
struct Patch {
    // Where the first point is (x, z), meters between points, points along a side.
    grid: vec4<f32>,
    // Per point: height (f32 bits), and packed 0..1: fertility, how bare feet and digging have
    // left it, the depth of a pond, soil moisture.
    points: array<vec2<u32>>,
}
@group(#{MATERIAL_BIND_GROUP}) @binding(101) var<storage, read> ground: Patch;

/// Blades are at their thickest within this far of the camera, m; past it they thin out.
const FULL: f32 = 5.0;
/// They start to shrink here, and are gone by REACH (as grass.rs).
const SHRINK: f32 = 20.0;
const REACH: f32 = 36.0;

/// Terrain height at a spot, on the triangles the ground is drawn with.
fn height_at(xz: vec2<f32>) -> f32 {
    let n = i32(ground.grid.w);
    let g = clamp((xz - ground.grid.xy) / ground.grid.z, vec2<f32>(0.0), vec2<f32>(f32(n) - 1.001));
    let c = vec2<i32>(floor(g));
    let f = g - vec2<f32>(c);
    let k = c.y * n + c.x;
    let h01 = bitcast<f32>(ground.points[k + 1].x);
    let h10 = bitcast<f32>(ground.points[k + n].x);
    if (f.x + f.y <= 1.0) {
        let h00 = bitcast<f32>(ground.points[k].x);
        return h00 + f.x * (h01 - h00) + f.y * (h10 - h00);
    }
    let h11 = bitcast<f32>(ground.points[k + n + 1].x);
    return h11 + (1.0 - f.x) * (h10 - h11) + (1.0 - f.y) * (h01 - h11);
}

/// Fertility, bareness, water and moisture at a spot.
fn soil_at(xz: vec2<f32>) -> vec4<f32> {
    let n = i32(ground.grid.w);
    let g = clamp((xz - ground.grid.xy) / ground.grid.z, vec2<f32>(0.0), vec2<f32>(f32(n) - 1.001));
    let c = vec2<i32>(floor(g));
    let f = g - vec2<f32>(c);
    let k = c.y * n + c.x;
    let a = mix(unpack4x8unorm(ground.points[k].y), unpack4x8unorm(ground.points[k + 1].y), f.x);
    let b = mix(unpack4x8unorm(ground.points[k + n].y), unpack4x8unorm(ground.points[k + n + 1].y), f.x);
    return mix(a, b, f.y);
}

fn hidden() -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    return out;
}

@vertex
fn vertex(v: Vertex) -> VertexOutput {
    // The mesh: position is the blade's root (x, z) and how far up the blade (y, 0..1), uv the
    // side (-1..1) and the blade's rank (0..1: high ranks go first), normal three random numbers.
    let model = mesh_functions::get_world_from_local(v.instance_index);
    let root = (model * vec4<f32>(v.position.x, 0.0, v.position.z, 1.0)).xz;
    let up = v.position.y;
    let r = v.normal;
    let rank = v.uv.y;

    let size = ground.grid.z * (ground.grid.w - 1.0);
    if (any(root <= ground.grid.xy) || any(root >= ground.grid.xy + size)) {
        return hidden();
    }
    let base = height_at(root);
    let d = distance(vec3<f32>(root.x, base, root.y), view.world_position);
    // Must match `kept` in grass.rs.
    let kept = pow(min(1.0, FULL / d), 1.15);
    let above = base - env.world.x;
    if (rank > kept || d > REACH || above < 0.1) {
        return hidden();
    }

    // Nor any outside the picture: a tile is 8 m wide, and much of one may be.
    let at = position_world_to_clip(vec3<f32>(root.x, base, root.y));
    if (at.w < -1.0 || any(abs(at.xy) > vec2<f32>(at.w + 1.5))) {
        return hidden();
    }

    // The same noise as terrain.wgsl, so grass stops where the ground's color does.
    let big = fbm(root * 0.035, 3);
    let n1 = gnoise(root * 0.8);
    let n2 = gnoise(root * 4.3);
    let e = ground.grid.z * 0.5;
    let n = normalize(vec3<f32>(
        height_at(root - vec2<f32>(e, 0.0)) - height_at(root + vec2<f32>(e, 0.0)),
        2.0 * e,
        height_at(root - vec2<f32>(0.0, e)) - height_at(root + vec2<f32>(0.0, e)),
    ));
    let slope = 1.0 - n.y;
    let soil = soil_at(root);
    let rock = rock_cover(slope, above / max(env.world.w, 1.0), big, rock_edge(root), n1, n2, ROCK_EDGE);
    let sand = sand_cover(above, slope, big, n1, n2);
    // None in a stream, nor where it has worn its bank; a little ranker beyond.
    let stream = stream_at(root, 0.0);
    let bank = stream.edge / (0.04 + 0.22 * stream.half);
    let beside = smoothstep(8.0, 24.0, stream.flow);
    var grows = (1.0 - smoothstep(0.1, 0.5, rock)) * (1.0 - smoothstep(0.15, 0.7, sand))
        * (1.0 - smoothstep(0.1, 0.4, soil.y + (n1 - 0.5) * 0.15)) * (1.0 - smoothstep(0.04, 0.3, soil.z))
        * mix(1.0, smoothstep(0.2, 1.1, bank + (n2 - 0.5) * 0.8), beside);
    // Thinner on poor soil, in clumps where the ground shows its tussocks.
    let tuft = tussock(root, n1, n2);
    let clump = 1.0 - smoothstep(0.3, 0.75, tuft.z);
    // And under trees.
    let stood = standing_there(root);
    let cover = grows * mix(0.6, 1.0, clamp(soil.x + clump * 0.5, 0.0, 1.0)) * (1.0 - 0.6 * litter(stood, n1));
    // The last blades to stay at any distance shrink away rather than vanish.
    let room = kept * cover;
    let stands = smoothstep(0.0, 0.25, (room - rank) / max(kept, 0.01));
    if (stands <= 0.0) {
        return hidden();
    }

    var tall = (0.09 + 0.08 * clamp(soil.x + (big - 0.5) * 0.6, 0.0, 1.0)) * (0.65 + 0.7 * r.x) * (0.7 + 0.55 * clump);
    tall *= 1.0 + 0.45 * beside * (1.0 - smoothstep(1.5, 4.0, bank));
    tall *= stands * (0.5 + 0.5 * grows) * (1.0 - smoothstep(SHRINK, REACH, d)) * smoothstep(0.4, 1.2, d);
    // As wide as makes up for the blades gone, and never much under a pixel.
    let wide = 0.0072 * (0.75 + 0.5 * r.z) * pow(kept, -0.8) * (0.6 + 0.4 * stands) + 0.0004 * d;

    // Leaning out of its tussock and whichever way it grew, then bent by the wind as the trees are.
    let turn = r.y * 6.2831853;
    let face = vec2<f32>(cos(turn), sin(turn));
    var lean = face * (0.25 + 0.35 * r.z) - tuft.xy * 0.45;
    let wind = env.wind.xy;
    let speed = length(wind);
    let dir = select(vec2<f32>(1.0, 0.0), wind / max(speed, 1e-3), speed > 0.01);
    let t = env.misc.w;
    let phase = dot(root, dir) * 0.55 + vnoise(root * 0.25) * 5.0;
    let gust = 0.5 + 0.32 * sin(t * 1.7 - phase) + 0.18 * sin(t * 4.1 - phase * 2.3 + r.x * 3.0);
    lean += dir * (0.05 + 0.07 * speed) * gust * env.misc.y;
    // Bent over, not stretched.
    let bow = length(lean);
    let arc = up * up;
    var wp = vec3<f32>(root.x, base - 0.01, root.y);
    let reach = lean / sqrt(1.0 + bow * bow) * arc * tall;
    wp += vec3<f32>(reach.x, up * tall / sqrt(1.0 + bow * bow * arc), reach.y);
    // Turned partly to the camera, or half the blades would be seen edge-on.
    let to_cam = view.world_position.xz - root;
    let across = normalize(vec2<f32>(-to_cam.y, to_cam.x) / max(length(to_cam), 0.01) + face * 0.6);
    let side = v.uv.x * wide * (1.0 - 0.45 * up);
    wp += vec3<f32>(across.x, 0.0, across.y) * side;

    // The ground's color there, in its tussocks' shades; darker at the root, paler at the tip.
    // Far off it closes on the ground's own.
    let near = 1.0 - smoothstep(10.0, REACH * 0.9, d);
    var c = under_trees(meadow(root, soil.x, big, n1), stood, n1, n2) * (0.82 + 0.28 * n2) * (0.87 + 0.26 * rock_edge(root)) * (1.0 + tussock_shade(tuft));
    c *= mix(1.0, mix(0.68, 1.4, up) * (0.82 + 0.36 * r.z), 0.35 + 0.65 * near);
    // Some blades have gone to straw.
    let dry = step(0.9, r.y) * (1.0 - 0.6 * soil.x) * near;
    c = mix(c, vec3<f32>(0.33, 0.33, 0.08) * mix(0.6, 1.2, up), dry * 0.5);
    let wetness = max(env.weather.w, soil.w * 0.8);
    let dip = dips(big, n1);
    c *= wet_shade(wetness, dip);

    var out: VertexOutput;
    out.world_position = vec4<f32>(wp, 1.0);
    out.position = position_world_to_clip(wp);
    // Lit as the ground is, with a little of the blade's own roundness.
    out.world_normal = normalize(n + vec3<f32>(across.x, 0.0, across.y) * v.uv.x * 0.35 * near);
    // How rough (wet blades shine as the wet ground does), and how much sun the clouds let through:
    // it hardly changes along a blade, and there are far fewer corners than pixels.
    out.uv = vec2<f32>(wet_rough(0.95, wetness, dip), cloud_shadow(wp) * sun_left(stood));
    out.color = vec4<f32>(c, open_sky(slope, dip) * sky_left(stood));
#ifdef VERTEX_OUTPUT_INSTANCE_INDEX
    out.instance_index = v.instance_index;
#endif
    return out;
}

@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, true);
    pbr.N = normalize(in.world_normal);
    pbr.world_normal = pbr.N;
    pbr.material.perceptual_roughness = in.uv.x;
    // Under cloud shadows, as terrain.wgsl does it.
    let col = in.color.rgb;
    let shade = in.uv.y;
    pbr.material.base_color = vec4<f32>(col * shade, 1.0);
    pbr.diffuse_occlusion *= in.color.a;
    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr);
    let ndv = max(dot(pbr.N, pbr.V), 0.0001);
    let lost = col * (1.0 - shade) * F_AB(1.0, ndv).x * env.ambient.rgb * pbr.diffuse_occlusion;
    out.color = vec4<f32>(out.color.rgb + lost, 1.0);
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    return out;
}
