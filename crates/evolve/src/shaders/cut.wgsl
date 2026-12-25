// The cut sides of the island (cut.rs): beds of rock under soil and turf (`cut_earth`). The UVs say
// how far along the side a spot is and how far under the ground, m.

#ifdef PREPASS_PIPELINE
#import bevy_pbr::{
    prepass_io::{VertexOutput, FragmentOutput},
    pbr_deferred_functions::deferred_output,
}
#else
#import bevy_pbr::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    lighting::F_AB,
}
#endif
#import bevy_pbr::pbr_fragment::pbr_input_from_standard_material
#import evolve::env::{env, cloud_shadow}
#import evolve::ground::cut_earth

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, is_front);
    let p = in.world_position.xyz;
    let col = cut_earth(p, in.uv.x, in.uv.y, length(fwidth(p)));
    // Under cloud shadows, as terrain.wgsl does it.
    let shade = cloud_shadow(p);
    pbr.material.base_color = vec4<f32>(col * shade, 1.0);
#ifdef PREPASS_PIPELINE
    return deferred_output(in, pbr);
#else
    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr);
    let lost = col * (1.0 - shade) * F_AB(1.0, max(dot(pbr.N, pbr.V), 0.0001)).x * env.ambient.rgb;
    out.color = vec4<f32>(out.color.rgb + lost, 1.0);
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    return out;
#endif
}
