// Plants: bend with the wind above the base, each turned its own way and with a little color
// variety, and lit softly, with sunlight coming through the leaves. Vertex color alpha marks
// foliage (1) versus wood and flowers (0). (The fragment shader gets it halved, and in the
// lower half how much of the sky's light the woods around leave.) Also the prepass vertex shader,
// so shadows sway too.
#import bevy_pbr::{
    mesh_functions,
    view_transformations::position_world_to_clip,
}
#ifdef PREPASS_PIPELINE
#import bevy_pbr::prepass_io::{Vertex, VertexOutput}
#else
#import bevy_pbr::{
    forward_io::{Vertex, VertexOutput, FragmentOutput},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
}
#endif
#import evolve::env::{env, hash3i}
#import evolve::ground::standing_there

/// Per-plant random numbers, from where the plant's foot stands: a falling tree's stays put.
fn plant_hash(model: mat4x4<f32>) -> vec3<f32> {
    let foot = (model * vec4<f32>(0.0, -0.45, 0.0, 1.0)).xz;
    return hash3i(vec3<i32>(vec2<i32>(floor(foot * 16.0)), 7));
}

/// `v` turned about the trunk, so plants sharing a mesh don't all face the same way.
fn turned(v: vec3<f32>, turn: f32) -> vec3<f32> {
    let c = cos(turn * 6.2831853);
    let s = sin(turn * 6.2831853);
    return vec3<f32>(c * v.x + s * v.z, v.y, c * v.z - s * v.x);
}

/// Where a vertex of the plant at `model` ends up, bent by the wind. `r` is its `plant_hash`.
fn swayed(model: mat4x4<f32>, position: vec3<f32>, r: vec3<f32>) -> vec3<f32> {
    let root = model[3].xyz;
    let scale = length(model[1].xyz);
    var wp = (model * vec4<f32>(position, 1.0)).xyz;

    // Height above the base, 0..1; the mesh spans y = -0.45..0.45.
    let h = clamp((position.y + 0.45) / 0.9, 0.0, 1.0);
    let wind = env.wind.xy;
    let speed = length(wind);
    let dir = select(vec2<f32>(1.0, 0.0), wind / max(speed, 1e-3), speed > 0.01);
    let t = env.misc.w;
    let phase = r.x * 40.0 + dot(root.xz, dir) * 0.35;
    let gust = 0.55 + 0.3 * sin(t * (1.1 + 0.3 * r.y) - phase) + 0.15 * sin(t * 3.3 + phase * 1.7);
    // A toppled tree lies still.
    let upright = clamp(model[1].y / scale, 0.0, 1.0);
    let bend = upright * h * h * scale * (0.01 + 0.011 * speed) * gust * env.misc.y;
    wp.x += dir.x * bend;
    wp.z += dir.y * bend;
    // Leaves flutter.
    let flutter = sin(t * 7.0 + position.x * 9.0 + position.z * 7.0 + phase) * 0.004 * speed * h * scale * env.misc.y * upright;
    wp.y += flutter;
    return wp;
}

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let model = mesh_functions::get_world_from_local(vertex.instance_index);
    let r = plant_hash(model);
#ifdef DEFERRED_PREPASS
    // Drawn deferred (ray-traced lighting, raytracing.rs) they stand still: the rays see a still
    // copy of each, and a swaying one would ripple in and out of its own shadow.
    let turn = 0.0;
    let wp = (model * vec4<f32>(vertex.position, 1.0)).xyz;
#else
    let turn = r.z;
    var wp = swayed(model, turned(vertex.position, turn), r);
#ifdef PREPASS_PIPELINE
    // This is the shadow pass. The crown casts from a little farther from the light than it is:
    // its shadow falls in the same place, but leaves don't speckle the ones right behind them.
    // Not the foot of the trunk, which would come away from its shadow.
    var back = smoothstep(0.02, 0.2, vertex.position.y + 0.45);
#ifdef VERTEX_COLORS
    back = max(back, vertex.color.a);
#endif
    wp -= env.light.xyz * 0.05 * length(model[1].xyz) * back;
#endif
#endif

    out.world_position = vec4<f32>(wp, 1.0);
    out.position = position_world_to_clip(wp);
#ifdef PREPASS_PIPELINE
#ifdef UNCLIPPED_DEPTH_ORTHO_EMULATION
    out.unclipped_depth = out.position.z;
    out.position.z = min(out.position.z, 1.0);
#endif
#ifdef NORMAL_PREPASS_OR_DEFERRED_PREPASS
#ifdef VERTEX_NORMALS
    out.world_normal = mesh_functions::mesh_normal_local_to_world(turned(vertex.normal, turn), vertex.instance_index);
#endif
#endif
#ifdef MOTION_VECTOR_PREPASS
    out.previous_world_position = out.world_position;
#endif
#else
#ifdef VERTEX_NORMALS
    out.world_normal = mesh_functions::mesh_normal_local_to_world(turned(vertex.normal, turn), vertex.instance_index);
#endif
#endif
#ifdef VERTEX_UVS_A
    out.uv = vertex.uv;
#endif
#ifdef VERTEX_COLORS
    // Some plants yellower, some bluer, some paler.
    let hue = mix(vec3<f32>(0.84, 0.95, 0.98), vec3<f32>(1.20, 1.03, 0.80), r.y);
    let tint = hue * (0.76 + 0.38 * r.x);
    var c = vec4<f32>(vertex.color.rgb * mix(vec3<f32>(1.0), tint, vertex.color.a), vertex.color.a);
#ifdef PREPASS_PIPELINE
    c.a = 1.0;
#else
    // The crowns overhead shade a bush as they do the ground (shade.rs), and the lower part of a
    // tree, whose own crown's shade is in its mesh already.
    let up = vertex.position.y + 0.45;
    let tree = smoothstep(1.0, 1.4, length(model[1].xyz));
    let over = standing_there((model * vec4<f32>(0.0, -0.45, 0.0, 1.0)).xz).x;
    let gloom = max(over - 0.3 * tree, 0.0) * (1.0 - tree * smoothstep(0.15, 0.6, up));
    c.a = 0.5 * vertex.color.a + 0.49 * (1.0 - gloom);
#endif
    out.color = c;
#endif
#ifdef VERTEX_OUTPUT_INSTANCE_INDEX
    out.instance_index = vertex.instance_index;
#endif
#ifdef VISIBILITY_RANGE_DITHER
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(vertex.instance_index, model[3]);
#endif
    return out;
}

#ifndef PREPASS_PIPELINE
@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, is_front);
    let leaf = step(0.5, in.color.a);
    pbr.diffuse_occlusion *= (in.color.a - 0.5 * leaf) / 0.49;
    let n = pbr.N;
    // The underside of a leaf is in its own shade.
    let back = select(0.5 * leaf, 0.0, is_front);
    let col = in.color.rgb * (1.0 - back);
    pbr.material.base_color = vec4<f32>(col, 1.0);
    // Leaves face every way, so a crown darkens only gradually away from the light.
    pbr.N = normalize(n + env.light.xyz * 0.2 * leaf);

    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr);
    // Sunlight through the leaves: a little on the side away from the sun, more round the thin
    // edge of a crown seen against it. A low sun comes through other trees first, so it fades.
    let sun = env.sun.xyz;
    let away = clamp(0.5 - 0.5 * dot(n, sun), 0.0, 1.0);
    let toward = pow(clamp(dot(-pbr.V, sun), 0.0, 1.0), 5.0);
    let edge = 1.0 - clamp(dot(n, pbr.V), 0.0, 1.0);
    let through = leaf * (0.02 * away + 0.1 * toward * edge * edge) * smoothstep(0.0, 0.3, sun.y);
    let glow = in.color.rgb * vec3<f32>(1.35, 1.2, 0.5) * env.sun_color.rgb * through;
    out.color = vec4<f32>(out.color.rgb + glow, 1.0);
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    return out;
}
#endif
