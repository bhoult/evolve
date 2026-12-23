//! How creatures and loose things look up close: the creatures' skin material, and the shapes
//! that sync.rs and the zoo's preview draw bodies, eyes, meat, fruit and stones with. Every shape
//! stays inside the physics shape it stands for.

use bevy::ecs::system::SystemParam;
use bevy::mesh::{Indices, PrimitiveTopology, VertexAttributeValues};
use bevy::pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin};
use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderType};
use bevy::shader::ShaderRef;

use crate::env::shader;

pub struct SkinPlugin;

impl Plugin for SkinPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(MaterialPlugin::<SkinMaterial>::default());
    }
}

/// A creature's markings. Bindless like the standard material it extends, so creatures still
/// draw together in a few calls rather than one or more each.
#[derive(Asset, TypePath, AsBindGroup, Clone)]
#[data(50, SkinUniform, binding_array(101))]
#[bindless(index_table(range(50..51), binding(100)))]
pub struct SkinExt {
    /// How strong its stripes and its spots are, how fine they are, and an offset of its own.
    pattern: Vec4,
}

/// Mirrored in skin.wgsl.
#[derive(Clone, Default, ShaderType)]
struct SkinUniform {
    pattern: Vec4,
}

impl From<&SkinExt> for SkinUniform {
    fn from(s: &SkinExt) -> Self {
        Self { pattern: s.pattern }
    }
}

impl MaterialExtension for SkinExt {
    fn fragment_shader() -> ShaderRef {
        shader("skin.wgsl")
    }

    fn deferred_fragment_shader() -> ShaderRef {
        shader("skin.wgsl")
    }
}

pub type SkinMaterial = ExtendedMaterial<StandardMaterial, SkinExt>;

impl SkinExt {
    /// The markings of a creature, from what it inherits, so relatives look alike: hunters are
    /// striped and grazers spotted, and the family colour decides how boldly and how finely. `id`
    /// only shifts where the marks fall.
    pub fn new(color: [f32; 3], diet: f32, id: u64) -> Self {
        let hue = Hsva::from(Color::srgb(color[0], color[1], color[2])).hue / 360.0;
        let wave = |k: f32| 0.5 + 0.5 * (hue * std::f32::consts::TAU * k).sin();
        let hunter = ((diet - 0.15) / 0.12).clamp(0.0, 1.0);
        let bold = 0.75 + 0.25 * wave(5.0);
        Self {
            pattern: Vec4::new(bold * hunter, bold * (1.0 - hunter), 8.0 + 5.0 * wave(3.0), pick(id, 1000) as f32 * 0.037),
        }
    }
}

/// A stable choice out of `n` for the thing with this id.
pub fn pick(id: u64, n: usize) -> usize {
    (id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize % n
}

/// One creature's material. Ray-traced lighting (raytracing.rs) only follows plain materials, so
/// there creatures wear one of those, without markings.
#[derive(Clone)]
pub enum Hide {
    Skin(Handle<SkinMaterial>),
    Plain(Handle<StandardMaterial>),
}

impl Hide {
    /// Puts the material on an entity.
    pub fn dress(&self, e: &mut EntityCommands) {
        match self {
            Hide::Skin(h) => e.insert(MeshMaterial3d(h.clone())),
            Hide::Plain(h) => e.insert(MeshMaterial3d(h.clone())),
        };
    }
}

/// Makes and changes `Hide`s.
#[derive(SystemParam)]
pub struct Hides<'w> {
    skins: ResMut<'w, Assets<SkinMaterial>>,
    pub plain: ResMut<'w, Assets<StandardMaterial>>,
    args: Res<'w, crate::Args>,
}

impl Hides<'_> {
    pub fn add(&mut self, color: [f32; 3], emissive: [f32; 3], markings: SkinExt) -> Hide {
        let base = StandardMaterial {
            base_color: Color::srgb(color[0], color[1], color[2]),
            emissive: LinearRgba::rgb(emissive[0], emissive[1], emissive[2]),
            perceptual_roughness: 0.48,
            ..default()
        };
        if self.args.raytracing {
            Hide::Plain(self.plain.add(base))
        } else {
            Hide::Skin(self.skins.add(ExtendedMaterial { base, extension: markings }))
        }
    }

    /// The part of the material that carries the creature's colour, glow and fading.
    pub fn get_mut(&mut self, hide: &Hide) -> Option<&mut StandardMaterial> {
        match hide {
            Hide::Skin(h) => self.skins.get_mut(h).map(|m| &mut m.base),
            Hide::Plain(h) => self.plain.get_mut(h),
        }
    }

    pub fn remove(&mut self, hide: &Hide) {
        match hide {
            Hide::Skin(h) => drop(self.skins.remove(h)),
            Hide::Plain(h) => drop(self.plain.remove(h)),
        }
    }
}

/// How much of a box's half width its rounded edges take.
const ROUND: f32 = 0.5;

/// A box 1 m on a side with rounded edges, to be scaled to size: positions, normals and triangles.
/// `cuts` is how many steps each edge turns in.
fn rounded_box(cuts: usize, round: f32) -> (Vec<Vec3>, Vec<Vec3>, Vec<u32>) {
    let (r, inner) = (0.5 * round, 0.5 - 0.5 * round);
    // Grid lines across a face: along one edge's curve, over the flat middle, along the other's.
    let mut lines = Vec::new();
    for k in 0..=cuts {
        let turn = std::f32::consts::FRAC_PI_4 * (1.0 - k as f32 / cuts as f32);
        lines.push(-inner - r * turn.tan());
    }
    let mirrored: Vec<f32> = lines.iter().rev().map(|x| -x).collect();
    lines.extend(mirrored);
    let n = lines.len();
    let (mut at, mut normals, mut tris) = (Vec::new(), Vec::new(), Vec::new());
    for axis in 0..3 {
        for side in [-0.5f32, 0.5] {
            let first = at.len() as u32;
            for &a in &lines {
                for &b in &lines {
                    let mut p = Vec3::ZERO;
                    p[axis] = side;
                    p[(axis + 1) % 3] = a;
                    p[(axis + 2) % 3] = b;
                    let core = p.clamp(Vec3::splat(-inner), Vec3::splat(inner));
                    let out = (p - core).normalize();
                    at.push(core + out * r);
                    // Shaded a little rounder than it is, so the flat middles swell like flesh.
                    normals.push((out + p * 0.7).normalize());
                }
            }
            for i in 0..n as u32 - 1 {
                for j in 0..n as u32 - 1 {
                    let v = first + i * n as u32 + j;
                    let (a, b, c, d) = (v, v + n as u32, v + n as u32 + 1, v + 1);
                    if side > 0.0 {
                        tris.extend([a, b, c, a, c, d]);
                    } else {
                        tris.extend([a, c, b, a, d, c]);
                    }
                }
            }
        }
    }
    (at, normals, tris)
}

fn mesh(at: Vec<Vec3>, normals: Vec<Vec3>, tris: Vec<u32>) -> Mesh {
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, at.iter().map(|p| p.to_array()).collect::<Vec<_>>())
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals.iter().map(|p| p.to_array()).collect::<Vec<_>>())
        .with_inserted_indices(Indices::U32(tris))
}

/// Tells the skin shader what each point is part of: (1 on a limb, how far along it from the
/// joint), in the texture coordinates, which nothing else uses.
fn mark(mut m: Mesh, f: impl Fn(Vec3) -> [f32; 2]) -> Mesh {
    let uv: Vec<[f32; 2]> = points(&m).into_iter().map(f).collect();
    m.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
    m
}

fn points(m: &Mesh) -> Vec<Vec3> {
    match m.attribute(Mesh::ATTRIBUTE_POSITION) {
        Some(VertexAttributeValues::Float32x3(ps)) => ps.iter().map(|&p| Vec3::from_array(p)).collect(),
        _ => Vec::new(),
    }
}

/// The torso and the spine's segments: a unit box, scaled to size.
pub fn trunk_mesh() -> Mesh {
    let (p, n, t) = rounded_box(3, ROUND);
    mark(mesh(p, n, t), |p| [0.0, p.x + 0.5])
}

/// A limb's flat oar blade: a unit box, scaled to size, its tip toward +y.
pub fn paddle_mesh() -> Mesh {
    let (p, n, t) = rounded_box(3, ROUND);
    mark(mesh(p, n, t), |p| [1.0, p.y + 0.5])
}

/// Whether a box part is an oar blade rather than a piece of the trunk (blades are thin; see
/// `body::body_plan`).
pub fn is_paddle(part: usize, half: [f32; 3]) -> bool {
    part > 0 && half[2] < 0.3 * half[0] && half[2] < half[1]
}

/// A limb segment, its far end toward +y.
pub fn limb_mesh(radius: f32, half_height: f32) -> Mesh {
    let whole = 2.0 * (half_height + radius);
    let m = Capsule3d::new(radius, half_height * 2.0).mesh().longitudes(20).latitudes(8).build();
    mark(m, |p| [1.0, p.y / whole + 0.5])
}

/// How far the selected creature's rim reaches past its body: about three pixels whatever the
/// distance.
pub fn rim_width(distance: f32) -> f32 {
    (distance * 0.0027).clamp(0.006, 0.35)
}

/// The size of a copy of a body part `w` bigger all round, as a scale on the part's own mesh.
pub fn grown(shape: evolve_sim::body::PartShape, w: f32) -> Vec3 {
    use evolve_sim::body::PartShape;
    match shape {
        PartShape::Box { half } => Vec3::from_array(half) * 2.0 + 2.0 * w,
        PartShape::Capsule { half_height, radius } => {
            let across = (radius + w) / radius;
            Vec3::new(across, (half_height + radius + w) / (half_height + radius), across)
        }
    }
}

/// Where a creature's eye sits on its torso (`side` is -1 or 1), looking ahead, a little
/// outward and up. `open` is 1, less while it blinks.
pub fn eye_transform(half: [f32; 3], side: f32, open: f32) -> Transform {
    let h = Vec3::from_array(half);
    let r = (h.y.min(h.z) * 0.46).clamp(0.035, 0.11);
    Transform::from_xyz(h.x - 0.15 * r, h.y * 0.4, side * h.z * 0.45)
        .with_rotation(Quat::from_rotation_y(-side * 0.45) * Quat::from_rotation_z(0.22))
        .with_scale(Vec3::new(r, r * open, r))
}

/// How open the eyes of creature `id` are, 0.1..1: shut for a moment every few seconds, each
/// creature to its own rhythm.
pub fn eyes_open(id: u64, now: f64) -> f32 {
    let every = 3.0 + pick(id, 97) as f64 * 0.04;
    let t = (now + pick(id, 1009) as f64).rem_euclid(every);
    const BLINK: f64 = 0.16;
    if t >= BLINK {
        return 1.0;
    }
    ((t / BLINK * 2.0 - 1.0).abs() as f32).max(0.1)
}

fn lin(r: f32, g: f32, b: f32) -> Vec3 {
    let c = Color::srgb(r, g, b).to_linear();
    Vec3::new(c.red, c.green, c.blue)
}

/// An eyeball of radius 1 looking along +x: white, iris, pupil and a glint, one for each eye
/// colour.
pub fn eye_meshes() -> Vec<Mesh> {
    [lin(0.95, 0.62, 0.10), lin(0.35, 0.72, 0.25), lin(0.25, 0.60, 0.90), lin(0.60, 0.30, 0.12)].map(eye_mesh).into()
}

fn eye_mesh(iris: Vec3) -> Mesh {
    const ROUND: u32 = 18;
    let (white, black) = (lin(0.95, 0.94, 0.90), lin(0.02, 0.02, 0.025));
    // Rings out from the middle of the pupil: degrees off +x and colour. Two at the same angle
    // make a sharp edge.
    let rings = [
        (0.0, black),
        (26.0, black),
        (26.0, iris * 1.25),
        (44.0, iris * 0.7),
        (44.0, black),
        (50.0, black),
        (50.0, white),
        (75.0, white),
        (105.0, white * 0.85),
        (140.0, white * 0.7),
        (180.0, white * 0.7),
    ];
    let (mut at, mut normals, mut colors, mut tris) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut lathe = |rings: &[(f32, Vec3)], r: f32, turn: Quat| {
        let first = at.len() as u32;
        for &(deg, c) in rings {
            for k in 0..ROUND {
                let (s, around) = (f32::to_radians(deg).sin(), k as f32 * std::f32::consts::TAU / ROUND as f32);
                let d = turn * Vec3::new(f32::to_radians(deg).cos(), s * around.cos(), s * around.sin());
                at.push(d * r);
                normals.push(d);
                colors.push([c.x, c.y, c.z, 1.0]);
            }
        }
        for i in 0..rings.len() as u32 - 1 {
            for k in 0..ROUND {
                let next = (k + 1) % ROUND;
                let (a, b) = (first + i * ROUND + k, first + (i + 1) * ROUND + k);
                let (c, d) = (first + (i + 1) * ROUND + next, first + i * ROUND + next);
                tris.extend([a, b, c, a, c, d]);
            }
        }
    };
    lathe(&rings, 1.0, Quat::IDENTITY);
    let glint = Vec3::splat(1.6);
    lathe(&[(0.0, glint), (11.0, glint)], 1.02, Quat::from_rotation_y(0.18) * Quat::from_rotation_z(0.42));
    mesh(at, normals, tris).with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
}

/// Bumps for lumpy things, about -1..1, smooth over a unit-sized shape.
fn lumps(p: Vec3, seed: f32) -> f32 {
    let a = (p.x * 5.1 + seed).sin() * (p.y * 4.3 + seed * 1.7).cos();
    let b = (p.z * 6.7 - seed * 2.3).sin() * (p.x * 3.9 + p.y * 5.3 + seed).cos();
    0.6 * a + 0.4 * b
}

/// A primitive moved into place and painted. Colours multiply the material's own, so they're
/// given relative to `base`: the material alone (all that ray-traced lighting bounces off) is
/// still about right.
fn painted(m: Mesh, tf: Transform, base: Vec3, color: impl Fn(Vec3) -> Vec3) -> Mesh {
    let mut m = m.transformed_by(tf);
    m.remove_attribute(Mesh::ATTRIBUTE_UV_0);
    let colors: Vec<[f32; 4]> = points(&m).into_iter().map(|p| (color(p) / base).extend(1.0).to_array()).collect();
    m.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    m
}

fn merge(parts: Vec<Mesh>) -> Mesh {
    let mut it = parts.into_iter();
    let mut out = it.next().expect("something to merge");
    for p in it {
        out.merge(&p).expect("painted parts share attributes");
    }
    out
}

/// Moves each point of a shape in or out along its direction from the middle, by a factor.
fn reshaped(mut m: Mesh, f: impl Fn(Vec3) -> f32) -> Mesh {
    let at: Vec<[f32; 3]> = points(&m).into_iter().map(|p| (p * f(p)).to_array()).collect();
    m.insert_attribute(Mesh::ATTRIBUTE_POSITION, at);
    m.compute_smooth_normals();
    m
}

pub const MEAT: Color = Color::srgb(0.55, 0.12, 0.10);
pub const FRUIT: Color = Color::srgb(0.92, 0.42, 0.12);

fn of(c: Color) -> Vec3 {
    let c = c.to_linear();
    Vec3::new(c.red, c.green, c.blue)
}

/// Chunks of meat about 1 across: lean and streaked with fat, some with a bone through them.
pub fn meat_meshes() -> Vec<Mesh> {
    let base = of(MEAT);
    let (lean, dark, fat) = (lin(0.70, 0.16, 0.13), lin(0.42, 0.07, 0.07), lin(0.93, 0.74, 0.62));
    let bone = lin(0.93, 0.89, 0.78);
    let chunk = |seed: f32| {
        let m = reshaped(Sphere::new(0.5).mesh().ico(4).unwrap(), |p| 0.92 + 0.13 * lumps(p, seed));
        painted(m, Transform::IDENTITY, base, move |p| {
            let red = dark.lerp(lean, (0.55 + p.y * 1.3).clamp(0.0, 1.0));
            // Streaks of fat bent through the flesh.
            let streak = (p.x * 19.0 + 2.6 * lumps(p * 1.4, seed + 4.0) + p.z * 6.0).sin();
            red.lerp(fat, ((streak - 0.8) / 0.18).clamp(0.0, 1.0) * 0.6)
        })
    };
    let bone_through = |tilt: f32| {
        let turn = Quat::from_rotation_y(tilt) * Quat::from_rotation_z(0.18);
        let place = |at: Vec3| Transform::from_translation(turn * at).with_rotation(turn);
        let paint = move |_: Vec3| bone;
        let mut parts = vec![painted(
            Cylinder::new(0.06, 1.16).mesh().resolution(10).build(),
            place(Vec3::ZERO) * Transform::from_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
            base,
            paint,
        )];
        for (x, z) in [(0.6, 0.055), (0.6, -0.055), (-0.6, 0.055), (-0.6, -0.055)] {
            parts.push(painted(Sphere::new(0.085).mesh().ico(1).unwrap(), place(Vec3::new(x, 0.0, z)), base, paint));
        }
        parts
    };
    let with_bone = |seed: f32, tilt: f32| {
        let mut parts = vec![chunk(seed)];
        parts.extend(bone_through(tilt));
        merge(parts)
    };
    vec![chunk(0.7), with_bone(2.9, 0.3), chunk(5.2)]
}

/// A round fruit 1 across, blushing on one side, dimpled at the top, with a stalk and a leaf.
pub fn fruit_mesh() -> Mesh {
    let base = of(FRUIT);
    let (ripe, blush, pale) = (lin(0.95, 0.50, 0.12), lin(0.86, 0.18, 0.10), lin(0.98, 0.74, 0.25));
    let body = reshaped(Sphere::new(0.48).mesh().ico(3).unwrap(), |p| {
        let up = (p.y / 0.48).max(0.0);
        1.0 - 0.22 * up.powi(10)
    });
    let body = painted(body, Transform::IDENTITY, base, |p| {
        let side = (0.5 + p.x * 1.1 + 0.15 * lumps(p, 1.0)).clamp(0.0, 1.0);
        ripe.lerp(blush, side).lerp(pale, ((p.y - 0.28) * 4.0).clamp(0.0, 0.7))
    });
    let stalk = painted(
        Cylinder::new(0.03, 0.24).mesh().resolution(6).build(),
        Transform::from_xyz(0.02, 0.46, 0.0).with_rotation(Quat::from_rotation_z(-0.2)),
        base,
        |_| lin(0.36, 0.24, 0.13),
    );
    let leaf = painted(
        Sphere::new(1.0).mesh().ico(1).unwrap(),
        Transform::from_xyz(0.16, 0.5, 0.03)
            .with_rotation(Quat::from_rotation_z(0.35))
            .with_scale(Vec3::new(0.17, 0.02, 0.08)),
        base,
        |_| lin(0.30, 0.58, 0.18),
    );
    merge(vec![body, stalk, leaf])
}

/// Turns a shape into flat facets, each a slightly different shade, as if it had been hewn.
fn hewn(m: Mesh, seed: f32) -> Mesh {
    let mut m = m;
    m.remove_attribute(Mesh::ATTRIBUTE_UV_0);
    m.duplicate_vertices();
    m.compute_flat_normals();
    let at = points(&m);
    let colors: Vec<[f32; 4]> = at
        .chunks(3)
        .flat_map(|t| {
            let mid = t.iter().sum::<Vec3>() / t.len() as f32;
            let k = 0.98 + 0.16 * lumps(mid * 2.3, seed * 3.1) + 0.05 * (mid.dot(Vec3::new(91.0, 57.0, 73.0))).sin();
            vec![[k, k, k * 0.985, 1.0]; t.len()]
        })
        .collect();
    m.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    m
}

const ROCK_SEEDS: [f32; 4] = [0.4, 1.9, 3.3, 5.8];

/// Boxy stones 1 on a side, corners worn off and faces chipped (inward only, so they still
/// stack).
pub fn stone_meshes() -> Vec<Mesh> {
    ROCK_SEEDS
        .map(|seed| {
            let (at, normals, tris) = rounded_box(1, 0.42);
            let m = reshaped(mesh(at, normals, tris), |p| 0.955 + 0.045 * lumps(p * 1.7, seed));
            hewn(m, seed)
        })
        .into()
}

/// Round boulders 1 across.
pub fn boulder_meshes() -> Vec<Mesh> {
    ROCK_SEEDS
        .map(|seed| hewn(reshaped(Sphere::new(0.5).mesh().ico(4).unwrap(), |p| 0.95 + 0.05 * lumps(p * 2.0, seed)), seed))
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reach(m: &Mesh) -> Vec3 {
        points(m).into_iter().fold(Vec3::ZERO, |a, p| a.max(p.abs()))
    }

    /// Triangles wound to face outward, or they'd be culled.
    fn faces_out(m: &Mesh) -> bool {
        let p = points(m);
        let i: Vec<usize> = match m.indices() {
            Some(i) => i.iter().collect(),
            None => (0..p.len()).collect(),
        };
        i.chunks(3).all(|t| {
            let (a, b, c) = (p[t[0]], p[t[1]], p[t[2]]);
            (b - a).cross(c - a).dot(a + b + c) >= -1e-6
        })
    }

    #[test]
    fn shapes_fill_but_never_leave_the_physics_shape() {
        for m in [trunk_mesh(), paddle_mesh()] {
            assert!((reach(&m) - 0.5).abs().max_element() < 1e-4, "{}", reach(&m));
            assert!(faces_out(&m));
        }
        for m in stone_meshes().iter().chain(&boulder_meshes()) {
            let r = reach(m);
            assert!(r.max_element() <= 0.5001 && r.min_element() > 0.42, "{r}");
            assert!(faces_out(m));
        }
        let limb = reach(&limb_mesh(0.1, 0.3));
        assert!((limb - Vec3::new(0.1, 0.4, 0.1)).abs().max_element() < 1e-3, "{limb}");
        assert!(eye_meshes().iter().all(faces_out));
    }

    #[test]
    fn eyes_are_mostly_open_and_do_shut() {
        let open: Vec<f32> = (0..2000).map(|k| eyes_open(42, k as f64 * 0.01)).collect();
        assert!(open.iter().filter(|&&o| o == 1.0).count() > 1800);
        assert!(open.iter().any(|&o| o < 0.3));
    }

    #[test]
    fn relatives_are_marked_alike() {
        let a = SkinExt::new([0.8, 0.3, 0.2], 0.05, 1).pattern;
        let b = SkinExt::new([0.8, 0.31, 0.2], 0.06, 1).pattern;
        assert!((a - b).abs().max_element() < 0.5, "{a} {b}");
    }
}
