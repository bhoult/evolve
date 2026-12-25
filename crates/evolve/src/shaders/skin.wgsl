// Creature skin on top of the standard material: a paler belly, stripes or spots over broad
// darker patches, darker limb ends, a mouth, wounds, a wet sheen, and a soft rim of light. The
// material's own colour (what the "Color by" menu picks) stays the main one. Only what goes into
// the lighting changes, plus the rim after it.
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
    mesh_view_bindings::globals,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
}
#endif

// Mirrors `SkinUniform` in skin.rs.
struct Skin {
    // How strong the stripes and the spots are, how fine, and an offset of the creature's own.
    pattern: vec4<f32>,
    // How wounded it is, how wet, how strongly to draw the markings, and how often its glow
    // beats a second (0: it's steady).
    state: vec4<f32>,
    // How open its mouth is, 0 to 1, and how much its glow colours its body.
    face: vec4<f32>,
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

/// Round spots of uneven size in [0, 1], one to a cell, `soft` cells blurrier than they are near by.
fn spots3(p: vec3<f32>, soft: f32) -> f32 {
    let base = vec3<i32>(floor(p - 0.5));
    var m = 0.0;
    for (var k = 0; k < 8; k++) {
        let cell = base + vec3<i32>(k & 1, (k >> 1u) & 1, k >> 2u);
        let h = hash3(cell);
        let h4 = fract(h * vec4<f32>(1.0, 16.0, 256.0, 4096.0));
        let middle = vec3<f32>(cell) + 0.5 + (h4.xyz - 0.5) * 0.6;
        let r = 0.26 + 0.19 * h4.w;
        m = max(m, 1.0 - smoothstep(r - 0.05 - soft, r + 0.03 + soft, distance(p, middle)));
    }
    return m;
}

/// Turns the grid the noise is made on, so its cells don't line up with the body's own faces.
const TURN = mat3x3<f32>(0.0, 0.8, 0.6, -0.8, 0.36, -0.48, -0.6, -0.48, 0.64);

/// How much a mouth on the front of the head covers this spot, and how far into it (0 at the lips'
/// edge): `at` is the place on the face (up, sideways, -0.5..0.5), `hunter` 0..1, `blur` a pixel.
fn mouth(at: vec2<f32>, hunter: f32, open: f32, blur: f32) -> vec2<f32> {
    let half_width = mix(0.17, 0.3, hunter);
    let along = at.y / half_width;
    let gape = mix(0.025, 0.045, hunter) + 0.09 * open;
    let middle = -0.17 + 0.05 * along * along;
    let tall = gape * (1.0 - along * along);
    let inside = tall - abs(at.x - middle);
    return vec2<f32>(smoothstep(-blur, blur, inside), inside / gape);
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, is_front);

#ifdef BINDLESS
    let slot = mesh[in.instance_index].material_and_lightmap_bind_group_slot & 0xffffu;
    let me = skins[skin_indices[slot].material];
#else
    let me = skin;
#endif
    let pattern = me.pattern;
    let hurt = me.state.x;
    let wet = me.state.y;
    let bold = me.state.z;
    let beat = me.state.w;

    // Where this is on the body part, in meters from its middle, so the pattern moves with it.
    let model = mesh_functions::get_world_from_local(in.instance_index);
    let local = (mesh_functions::get_local_from_world(in.instance_index) * in.world_position).xyz;
    let size = vec3<f32>(length(model[0].xyz), length(model[1].xyz), length(model[2].xyz));
    let p = local * size;
#ifdef VERTEX_UVS_A
    // 1 on limbs (-1 on the head), and how far along the limb from its joint.
    let limb = max(in.uv.x, 0.0);
    let head = max(-in.uv.x, 0.0);
    let along = in.uv.y;
#else
    let limb = 0.0;
    let head = 0.0;
    let along = 0.5;
#endif

    // Too far to make out, each kind of mark fades to its average instead of shimmering: the
    // small ones first, the broad patches several times farther off, so a creature at a middling
    // distance is still more than one flat colour.
    let texel = max(max(fwidth(p.x), fwidth(p.y)), fwidth(p.z));
    let turning = max(length(dpdx(in.world_normal)), length(dpdy(in.world_normal)));
    let turned = TURN * p;
    let fine = pattern.z;
    let n = mix(0.5, noise3(turned * fine * 1.3 + pattern.w), 1.0 - smoothstep(0.2, 0.6, texel * fine));
    let broad_scale = fine * 0.24;
    let broad = mix(0.4, smoothstep(0.42, 0.62, noise3(turned * broad_scale + pattern.w * 1.7)),
        1.0 - smoothstep(0.25, 0.7, texel * broad_scale));

    var stripes = 0.0;
    if pattern.x > 0.0 {
        let trunk_axis = mix(p.x, p.y, limb) * fine * 3.2;
        let turn = texel * fine * 3.2;
        let wave = sin(trunk_axis + (n - 0.5) * 3.5 + pattern.w);
        stripes = mix(0.38, smoothstep(0.1 - turn * 0.3, 0.5 + turn * 0.3, wave), 1.0 - smoothstep(0.9, 2.4, turn));
    }
    var spots = 0.0;
    if pattern.y > 0.0 {
        let cells = fine * 0.65;
        let blur = texel * cells;
        spots = mix(0.24, spots3(turned * cells + pattern.w, blur * 0.5), 1.0 - smoothstep(0.3, 0.8, blur));
    }
    let small = max(stripes * pattern.x, spots * pattern.y);
    let marks = (1.0 - (1.0 - 0.95 * small) * (1.0 - 0.5 * broad)) * bold;

    // Body parts of the trunk know up from down; limbs swing about and don't.
    let belly = (1.0 - limb) * (1.0 - smoothstep(-0.38, 0.05, local.y));
    let back = (1.0 - limb) * smoothstep(0.1, 0.5, local.y);
    let tip = limb * smoothstep(0.3, 0.8, along);

    var c = pbr.material.base_color.rgb;
    let own = c;
    // The markings are the body's own colour, deeper: darker and richer rather than greyer. Much
    // darker than they end up, as sunlight and tone mapping bring the two close together.
    let peak = max(max(own.r, own.g), max(own.b, 0.02));
    let deep = mix(own, own * own / peak, 0.65) * 0.08;
    // The rest is lifted a little, so the creature is no darker on the whole and easy to spot.
    c *= 1.0 + 0.3 * bold;
    c = mix(c, deep, marks * (1.0 - belly) * (1.0 - 0.5 * tip));
    c = mix(c, deep, 0.25 * back * bold);
    c = mix(c, deep, 0.72 * tip * mix(0.6, 1.0, bold));
    let light = dot(own, vec3<f32>(0.3, 0.59, 0.11));
    // Paler in proportion to the body, so a dark one (starving, coloured by energy) stays dark.
    c = mix(c, mix(own, vec3<f32>(1.0, 0.94, 0.82) * min(1.6 * light, 0.9), 0.6), belly * 0.85);
    c *= 0.93 + 0.14 * n;

    // Wounds: raw patches that spread as its health goes, and the colour drains from the rest.
    // Faint when the colour stands for a number, or red wounds would read as part of it.
    if hurt > 0.0 {
        let scale = 9.0;
        // Longer one way than the other, like gashes.
        let sore = noise3(turned.zxy * vec3<f32>(0.6, 1.9, 1.3) * scale + pattern.w * 2.3);
        let level = 0.9 - 0.24 * hurt;
        let seen = 1.0 - smoothstep(0.25, 0.8, texel * scale * 1.9);
        let raw = mix(0.2 * hurt, smoothstep(level - 0.02, level + 0.06, sore), seen);
        let bruise = seen * smoothstep(level - 0.14, level, sore);
        c = mix(c, vec3<f32>(dot(c, vec3<f32>(0.3, 0.59, 0.11))) * 0.8, 0.45 * hurt * bold);
        c = mix(c * (1.0 - 0.55 * bruise), vec3<f32>(0.13, 0.006, 0.006), raw * 0.95 * bold * bold);
    }

    // Wet skin shines, and is only a little darker: they must be easy to spot in the rain too.
    c *= 1.0 - 0.12 * wet;
    pbr.material.perceptual_roughness = mix(pbr.material.perceptual_roughness, 0.18, wet);
    // Where the skin turns a long way within a pixel, its highlight is spread as wide: a thin one
    // on a distant limb would break into glittering dots.
    let bend = min(0.5 * turning * turning, 0.25);
    pbr.material.perceptual_roughness = pow(pow(pbr.material.perceptual_roughness, 4.0) + bend, 0.25);

    // A mouth across the front of the head: a hunter's is wide and toothed.
    if head > 0.5 {
        let hunter = pattern.x / max(pattern.x + pattern.y, 0.01);
        let m = mouth(local.yz, hunter, me.face.x, texel / size.y);
        let front = smoothstep(0.28, 0.4, local.x);
        let teeth = abs(fract(local.z * 16.0) - 0.5) * 2.0;
        let bite = smoothstep(0.45, 0.65, m.y + 0.55 * teeth);
        let inside = mix(vec3<f32>(0.75, 0.72, 0.62), vec3<f32>(0.035, 0.006, 0.008), bite);
        c = mix(c, select(vec3<f32>(0.035, 0.006, 0.008), inside, hunter > 0.3), m.x * front);
    }

    // The underside gets less light from the sky.
    pbr.diffuse_occlusion *= 0.55 + 0.45 * smoothstep(-1.0, 0.6, pbr.N.y);

    // A glowing creature (attacking, mating, drowning, blessed) glows most round its edges, and
    // takes on some of the glow's colour, so its body still shows.
    let edge = 1.0 - clamp(dot(pbr.N, pbr.V), 0.0, 1.0);
    var glow = pbr.material.emissive.rgb;
    let strength = max(max(glow.r, glow.g), glow.b);
    if strength > 0.0 {
        c = mix(c, glow / strength * max(light, 0.12), me.face.y);
        // The less it colours the body, the closer it keeps to the rim.
        let rim = edge * edge;
        glow *= 0.35 * me.face.y + 2.0 * rim * mix(rim, 1.0, min(2.5 * me.face.y, 1.0));
#ifndef PREPASS_PIPELINE
        glow *= 1.0 - 0.45 * (0.5 + 0.5 * cos(globals.time * beat * 6.2831853)) * step(0.01, beat);
#endif
    }
    pbr.material.emissive = vec4<f32>(glow, pbr.material.emissive.a);
    pbr.material.base_color = vec4<f32>(c, pbr.material.base_color.a);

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
