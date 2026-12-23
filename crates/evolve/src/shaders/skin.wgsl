// Creature skin on top of the standard material: a paler belly, stripes or spots, darker limb
// ends, and a soft rim of light. The material's own colour (what the "Color by" menu picks) stays
// the main one. Only the colour going into the lighting changes, plus the rim after it.
#import bevy_pbr::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::alpha_discard,
    mesh_bindings::mesh,
    mesh_functions,
}
#ifdef PREPASS_PIPELINE
#import bevy_pbr::{
    prepass_io::{VertexOutput, FragmentOutput},
    pbr_deferred_functions::deferred_output,
}
#else
#import bevy_pbr::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
}
#endif

// Mirrors `SkinUniform` in skin.rs.
struct Skin {
    // How strong the stripes and the spots are, how fine, and an offset of the creature's own.
    pattern: vec4<f32>,
}

#ifdef BINDLESS
struct SkinIndices {
    material: u32,
}
@group(#{MATERIAL_BIND_GROUP}) @binding(100) var<storage> skin_indices: array<SkinIndices>;
@group(#{MATERIAL_BIND_GROUP}) @binding(101) var<storage> skins: array<Skin>;
#else
@group(#{MATERIAL_BIND_GROUP}) @binding(50) var<uniform> skin: Skin;
#endif

fn hash3(p: vec3<i32>) -> f32 {
    var h = u32(p.x) * 1597334677u ^ u32(p.y) * 3812015801u ^ u32(p.z) * 2798796415u;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = h ^ (h >> 15u);
    return f32(h & 0xffffffu) * (1.0 / 16777216.0);
}

/// Smooth value noise in [0, 1].
fn noise3(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let o = vec2<i32>(0, 1);
    let a = mix(hash3(i), hash3(i + o.yxx), u.x);
    let b = mix(hash3(i + o.xyx), hash3(i + o.yyx), u.x);
    let c = mix(hash3(i + o.xxy), hash3(i + o.yxy), u.x);
    let d = mix(hash3(i + o.xyy), hash3(i + o.yyy), u.x);
    return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, is_front);

#ifdef BINDLESS
    let slot = mesh[in.instance_index].material_and_lightmap_bind_group_slot & 0xffffu;
    let pattern = skins[skin_indices[slot].material].pattern;
#else
    let pattern = skin.pattern;
#endif

    // Where this is on the body part, in meters from its middle, so the pattern moves with it.
    let model = mesh_functions::get_world_from_local(in.instance_index);
    let local = (mesh_functions::get_local_from_world(in.instance_index) * in.world_position).xyz;
    let size = vec3<f32>(length(model[0].xyz), length(model[1].xyz), length(model[2].xyz));
    let p = local * size;
#ifdef VERTEX_UVS_A
    // 1 on limbs, and how far along the limb from its joint.
    let limb = in.uv.x;
    let along = in.uv.y;
#else
    let limb = 0.0;
    let along = 0.5;
#endif

    // Too far to make out, the pattern fades to its average instead of shimmering.
    let q = p * pattern.z;
    let coarse = max(max(fwidth(q.x), fwidth(q.y)), fwidth(q.z));
    let near = 1.0 - smoothstep(0.25, 0.8, coarse);
    let n = mix(0.5, noise3(q * 1.3 + pattern.w), near);
    let trunk_axis = mix(q.x, q.y, limb);
    let stripes = smoothstep(0.1, 0.55, sin(trunk_axis * 3.2 + (n - 0.5) * 3.5 + pattern.w));
    let spots = smoothstep(0.56, 0.63, n);
    let marks = mix(0.3, max(stripes * pattern.x, spots * pattern.y), near);

    // Body parts of the trunk know up from down; limbs swing about and don't.
    let belly = (1.0 - limb) * (1.0 - smoothstep(-0.38, 0.05, local.y));
    let back = (1.0 - limb) * smoothstep(0.1, 0.5, local.y);
    let tip = limb * smoothstep(0.45, 1.0, along);

    var c = pbr.material.base_color.rgb;
    let own = c;
    c *= 1.0 - 0.62 * marks * (1.0 - belly) * (1.0 - 0.5 * tip);
    c *= 1.0 - 0.12 * back;
    c *= 1.0 - 0.6 * tip;
    let light = dot(own, vec3<f32>(0.3, 0.59, 0.11));
    // Paler in proportion to the body, so a dark one (starving, coloured by energy) stays dark.
    c = mix(c, mix(own, vec3<f32>(1.0, 0.94, 0.82) * min(1.6 * light, 0.9), 0.6), belly * 0.85);
    c *= 0.93 + 0.14 * n;
    pbr.material.base_color = vec4<f32>(c, pbr.material.base_color.a);

    // The underside gets less light from the sky.
    pbr.diffuse_occlusion *= 0.62 + 0.38 * smoothstep(-1.0, 0.6, pbr.N.y);

    // A glowing creature (attacking, mating, drowning, blessed) glows most round its edges, so
    // its body still shows.
    let edge = 1.0 - clamp(dot(pbr.N, pbr.V), 0.0, 1.0);
    let glow = pbr.material.emissive.rgb * (0.6 + 1.4 * edge * edge);
    pbr.material.emissive = vec4<f32>(glow, pbr.material.emissive.a);

    pbr.material.base_color = alpha_discard(pbr.material, pbr.material.base_color);
#ifdef PREPASS_PIPELINE
    return deferred_output(in, pbr);
#else
    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr);
    // In proportion to the light it's in, so it doesn't glow in the dark.
    out.color = vec4<f32>(out.color.rgb * (1.0 + 0.9 * edge * edge * edge), out.color.a);
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    return out;
#endif
}
