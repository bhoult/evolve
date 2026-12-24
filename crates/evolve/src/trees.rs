//! Plants drawn as trees and bushes instead of cones, bending in the wind: grass as low bushes and
//! tufts, tree seedlings and trees as conifers, broadleaves and poplars (which, by the plant's id),
//! at the size sync.rs gives them. sync.rs owns the plant entities; this swaps their mesh and
//! material as they appear.
//!
//! The leaves are real little faces, not a see-through texture: shadows stay cheap and nothing
//! needs sorting. They are shaded by the crown they sit on, not each its own way, so a crown reads
//! as one soft mass, and the shade inside and under it is worked out once here and kept in the
//! vertex colors.
//!
//! Each plant is grown at three levels of detail (`Detail`), from the same random numbers so that
//! they are the same plant: from close by every spray of leaves is several leaves, from far off
//! there are fewer and larger sprays. `refit` swaps them as the camera moves, which is what keeps
//! both the picture and the shadows of a forest cheap.

use bevy::asset::RenderAssetUsages;
use bevy::mesh::{Indices, PrimitiveTopology, VertexAttributeValues};
use bevy::pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin};
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, Buffer};
use bevy::shader::ShaderRef;

use std::collections::HashMap;
use std::f32::consts::TAU;

use evolve_sim::forest::FALLEN_FOR;
use evolve_sim::sim::TICKS_PER_SECOND;
use evolve_sim::snapshot::{FruitView, Snapshot, TreeView};
use evolve_sim::terrain::Terrain;

use crate::camera::MainCamera;
use crate::env::{EnvGpu, shader};
use crate::sync::{PlantLook, PlantOf};

pub struct TreesPlugin;

#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub struct TreeExt {
    #[storage(100, read_only, buffer)]
    env: Buffer,
}

impl MaterialExtension for TreeExt {
    fn vertex_shader() -> ShaderRef {
        shader("tree.wgsl")
    }

    // Drawn deferred, the plain material's own fragment shader does.
    fn fragment_shader() -> ShaderRef {
        shader("tree.wgsl")
    }

    // Shadows are drawn with the prepass pipeline; without this they wouldn't sway.
    fn prepass_vertex_shader() -> ShaderRef {
        shader("tree.wgsl")
    }

    // Used only when the scene is drawn deferred (ray-traced lighting, see raytracing.rs).
    fn deferred_vertex_shader() -> ShaderRef {
        shader("tree.wgsl")
    }
}

pub type TreeMaterial = ExtendedMaterial<StandardMaterial, TreeExt>;

#[derive(Resource)]
struct TreeAssets {
    /// `plant_meshes` at each `Detail`.
    meshes: [Vec<Handle<Mesh>>; 3],
    material: Handle<TreeMaterial>,
}

impl Plugin for TreesPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(HungFruit::new())
            .add_plugins(MaterialPlugin::<TreeMaterial>::default())
            .add_systems(Startup, setup)
            .add_systems(PostUpdate, (dress_plants, refit).chain());
    }
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<TreeMaterial>>,
    gpu: Res<EnvGpu>,
) {
    let handles = DETAILS.map(|d| plant_meshes(d).into_iter().map(|m| meshes.add(m)).collect());
    let material = materials.add(ExtendedMaterial {
        base: StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 0.95,
            reflectance: 0.12,
            // Leaves are seen from both sides.
            cull_mode: None,
            ..default()
        },
        extension: TreeExt { env: gpu.buffer.clone() },
    });
    commands.insert_resource(TreeAssets {
        meshes: handles,
        material,
    });
}

/// Meshes of each tree shape, each grown a little differently.
const VARIANTS: usize = 3;
/// The tree shapes, in the order of their meshes; the bushes come after them.
const SHAPES: [TreeShape; 3] = [TreeShape::Conifer, TreeShape::Broadleaf, TreeShape::Poplar];
const BUSHES: usize = 4;

/// How finely a plant is drawn, by how large it is on the screen.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Detail {
    Near,
    Mid,
    Far,
}

const DETAILS: [Detail; 3] = [Detail::Near, Detail::Mid, Detail::Far];

/// Which detail suits a plant `away` m from the camera, drawn at `scale` (its height is 0.9 of
/// it). It keeps the one it has a little past where it would change, so a camera swaying on the
/// line doesn't have it flicker.
fn detail_at(away: f32, scale: f32, bush: bool, had: Option<Detail>) -> Detail {
    // In plant sizes: a full-grown tree is Near within 40 m or so and Far beyond 150.
    let (near, far) = if bush { (12.0, 65.0) } else { (3.6, 13.0) };
    let away = away / scale.max(1e-3);
    let near = if had == Some(Detail::Near) { near * 1.1 } else { near };
    let far = if had == Some(Detail::Far) { far * 0.9 } else { far };
    if away < near {
        Detail::Near
    } else if away < far {
        Detail::Mid
    } else {
        Detail::Far
    }
}

/// Every plant mesh: `VARIANTS` of each of `SHAPES`, then `BUSHES`.
fn plant_meshes(detail: Detail) -> Vec<Mesh> {
    let mut out = Vec::new();
    for shape in SHAPES {
        for v in 0..VARIANTS {
            out.push(match shape {
                TreeShape::Conifer => conifer(v, detail),
                TreeShape::Broadleaf => broadleaf(v, detail),
                TreeShape::Poplar => poplar(v, detail),
            });
        }
    }
    let (pink, cream, yellow) = ([0.95, 0.70, 0.82], [0.96, 0.93, 0.80], [0.96, 0.80, 0.30]);
    out.extend([
        shrub(1, pink, detail),
        tuft(2, cream, detail),
        shrub(3, cream, detail),
        tuft(4, yellow, detail),
    ]);
    out
}

/// Which of its kind's meshes a plant or tree is drawn with.
fn pick(id: u64) -> usize {
    (id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize
}

/// The shapes trees are drawn in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TreeShape {
    Conifer,
    Broadleaf,
    Poplar,
}

/// The shape the tree with this id is drawn in.
pub fn tree_shape(id: u64) -> TreeShape {
    SHAPES[pick(id) % SHAPES.len()]
}

/// Where a tree is drawn. The simulation leaves standing trees at the height they had when the
/// ground wears away or heals under them, by meters in an old world. They are drawn standing on
/// the ground: a little taller or shorter, so the crown stays where the simulation has it, and
/// past what would show in their shape, moved up or down.
///
/// A tree that died topples over about three seconds, away from where its id points, about the
/// foot of its trunk, and comes to rest on the lie of the land. At the end of its time it sinks
/// away. `tick` is the world's.
pub fn tree_transform(t: &TreeView, ground: &Terrain, tick: u64) -> Transform {
    let floor = |p: Vec3| ground.height_at(p.x, p.z);
    let pos = Vec3::from_array(t.pos);
    let foot = pos.with_y(floor(pos));
    let longer = (pos.y - foot.y).clamp(-0.12 * t.height, 0.12 * t.height);
    let tall = t.height + longer;
    let wide = t.height / 0.9;
    let base = foot - Vec3::Y * 0.1;
    let scale = Vec3::new(wide, tall / 0.9, wide);
    if t.fallen <= 0.0 {
        return Transform::from_translation(base + Vec3::Y * 0.5 * tall).with_scale(scale);
    }
    // The simulation counts whole seconds, in the step before the tick after each; between them
    // the ticks do.
    let fallen = (t.fallen - 1.0).max(0.0) + ((tick + TICKS_PER_SECOND - 1) % TICKS_PER_SECOND) as f32 / TICKS_PER_SECOND as f32;
    let fall = (fallen / 3.0).clamp(0.0, 1.0);
    let turn = (t.id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32 * 0.001;
    let axis = Vec3::new(turn.cos(), 0.0, turn.sin());
    // It lies on its crown, whose middle is held a little off the ground.
    let out = 0.6 * tall;
    let rise = floor(foot + axis.cross(Vec3::Y) * out) + 0.12 * tall - base.y;
    let lying = std::f32::consts::FRAC_PI_2 - rise.atan2(out);
    let rot = Quat::from_axis_angle(axis, fall * fall * lying);
    let sunk = ((fallen - FALLEN_FOR + 8.0) / 8.0).clamp(0.0, 1.0);
    let base = base - Vec3::Y * sunk * sunk * 0.5 * tall;
    Transform::from_translation(base + rot * (Vec3::Y * 0.5 * tall)).with_rotation(rot).with_scale(scale)
}

/// How far out a tree's leaves reach at each height, in mesh units: from its lowest leaves (the
/// first number) up to its top.
struct Reach(f32, [f32; 12]);

impl Reach {
    fn of(tree: &Mesh) -> Self {
        let (Some(VertexAttributeValues::Float32x3(at)), Some(VertexAttributeValues::Float32x4(colors))) =
            (tree.attribute(Mesh::ATTRIBUTE_POSITION), tree.attribute(Mesh::ATTRIBUTE_COLOR))
        else {
            return Self(-0.45, [0.0; 12]);
        };
        let leaves: Vec<Vec3> = at.iter().zip(colors).filter(|(_, c)| c[3] > 0.5).map(|(p, _)| Vec3::from(*p)).collect();
        let low = leaves.iter().map(|p| p.y).fold(0.45, f32::min);
        let mut out = [0.0; 12];
        for (k, reach) in out.iter_mut().enumerate() {
            let band = low + (0.45 - low) * k as f32 / 11.0;
            let mut near: Vec<f32> = leaves.iter().filter(|p| (p.y - band).abs() < 0.045).map(|p| p.xz().length()).collect();
            near.sort_by(f32::total_cmp);
            // Among the outer leaves, not at the tip of the longest.
            *reach = near.get(near.len() * 7 / 10).copied().unwrap_or(0.0);
        }
        Self(low, out)
    }

    fn at(&self, y: f32) -> f32 {
        let k = ((y - self.0) / (0.45 - self.0) * 11.0).clamp(0.0, 10.999);
        let i = k as usize;
        self.1[i] + (self.1[i + 1] - self.1[i]) * k.fract()
    }
}

/// Where hanging fruit is drawn. The simulation hangs it as if every crown were as wide as a
/// broadleaf's from low down to near the top, which left it in mid-air beside poplars and the
/// tops of conifers; what would hang outside the leaves is drawn at the edge of them.
#[derive(Resource)]
pub struct HungFruit {
    /// Of each tree mesh.
    reach: Vec<Reach>,
    /// Where each piece hangs in the simulation, and where it is drawn.
    places: HashMap<u64, ([f32; 3], [f32; 3])>,
}

impl HungFruit {
    fn new() -> Self {
        let trees = SHAPES.len() * VARIANTS;
        Self {
            reach: plant_meshes(Detail::Far).iter().take(trees).map(Reach::of).collect(),
            places: HashMap::new(),
        }
    }

    /// Where to draw a piece of hanging fruit. Worked out once for each.
    pub fn place(&mut self, f: &FruitView, snap: &Snapshot) -> [f32; 3] {
        if let Some((hangs, drawn)) = self.places.get(&f.id)
            && *hangs == f.pos
        {
            return *drawn;
        }
        let drawn = self.in_leaves(f.pos, snap).unwrap_or(f.pos);
        self.places.insert(f.id, (f.pos, drawn));
        drawn
    }

    /// Forgets the fruit that's gone.
    pub fn retain(&mut self, alive: impl Fn(&u64) -> bool) {
        self.places.retain(|id, _| alive(id));
    }

    fn in_leaves(&self, pos: [f32; 3], snap: &Snapshot) -> Option<[f32; 3]> {
        let pos = Vec3::from_array(pos);
        let off = |t: &TreeView| (pos.xz() - Vec3::from_array(t.pos).xz()).length() / t.height;
        // The snapshot doesn't say whose fruit it is: the nearest tree's, for its size.
        let tree = snap
            .trees
            .iter()
            .filter(|t| t.fallen <= 0.0 && off(t) < 0.36 && (0.2..0.9).contains(&((pos.y - t.pos[1]) / t.height)))
            .min_by(|a, b| off(a).total_cmp(&off(b)))?;
        let on = tree_transform(tree, &snap.terrain, snap.tick);
        let reach = &self.reach[tree_mesh(tree.id)];
        // Where it hangs in the tree as the simulation has it, wherever that is drawn.
        let mut at = (pos - Vec3::from_array(tree.pos)) * 0.9 / tree.height - Vec3::Y * 0.45;
        at.y = at.y.max(reach.0 + 0.05);
        let out = at.xz().length();
        let within = (reach.at(at.y) / out.max(1e-3)).min(1.0);
        Some((on.translation + Vec3::new(at.x * within, at.y, at.z * within) * on.scale).to_array())
    }
}

/// Which of `plant_meshes` the tree with this id is drawn with.
fn tree_mesh(id: u64) -> usize {
    let n = pick(id);
    (n % SHAPES.len()) * VARIANTS + n / SHAPES.len() % VARIANTS
}

/// The mesh a plant wears: its place among `plant_meshes`, and the detail.
#[derive(Component)]
struct Dressed {
    mesh: usize,
    detail: Detail,
}

impl Dressed {
    fn bush(&self) -> bool {
        self.mesh >= SHAPES.len() * VARIANTS
    }
}

fn dress_plants(
    mut commands: Commands,
    added: Query<(Entity, &PlantOf, &PlantLook, &Transform), Added<PlantOf>>,
    camera: Single<&Transform, With<MainCamera>>,
    assets: Res<TreeAssets>,
) {
    let _cost = crate::FrameCost::start("dress_plants");
    for (e, p, look, at) in &added {
        let bush = *look == PlantLook::Grass;
        let mesh = if bush { SHAPES.len() * VARIANTS + pick(p.0) % BUSHES } else { tree_mesh(p.0) };
        let detail = if SWAPS {
            detail_at(camera.translation.distance(at.translation), at.scale.x, bush, None)
        } else {
            Detail::Mid
        };
        commands
            .entity(e)
            .remove::<MeshMaterial3d<StandardMaterial>>()
            .insert((
                Mesh3d(assets.meshes[detail as usize][mesh].clone()),
                MeshMaterial3d(assets.material.clone()),
                Dressed { mesh, detail },
            ));
    }
}

/// Whether plants change detail with distance. Not in builds with ray tracing: it copies every
/// new mesh an entity wears to trace rays through (see raytracing.rs).
const SWAPS: bool = !cfg!(feature = "raytracing");
/// Most plants given another mesh in one frame: a camera cut changes thousands at once.
const SWAPS_AT_ONCE: usize = 500;

/// Gives plants the detail that suits how far off they are.
fn refit(
    mut plants: Query<(&Transform, &mut Dressed, &mut Mesh3d)>,
    camera: Single<&Transform, With<MainCamera>>,
    assets: Res<TreeAssets>,
) {
    if !SWAPS {
        return;
    }
    let _cost = crate::FrameCost::start("refit_plants");
    let mut left = SWAPS_AT_ONCE;
    for (at, mut dressed, mut mesh) in &mut plants {
        let away = camera.translation.distance(at.translation);
        let detail = detail_at(away, at.scale.x, dressed.bush(), Some(dressed.detail));
        if detail != dressed.detail {
            dressed.detail = detail;
            mesh.0 = assets.meshes[detail as usize][dressed.mesh].clone();
            left -= 1;
            if left == 0 {
                break;
            }
        }
    }
}

fn lin(c: [f32; 3]) -> Vec3 {
    let c = Color::srgb(c[0], c[1], c[2]).to_linear();
    Vec3::new(c.red, c.green, c.blue)
}

/// Repeatable random numbers, so every run grows the same plants (splitmix64).
struct Rng(u64);

impl Rng {
    /// 0..1
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.unit()
    }

    fn direction(&mut self) -> Vec3 {
        let y = self.range(-1.0, 1.0);
        let a = self.range(0.0, TAU);
        let r = (1.0 - y * y).sqrt();
        Vec3::new(a.cos() * r, y, a.sin() * r)
    }
}

/// A ball of leaves: its middle and radius.
type Ball = (Vec3, f32);

/// How much skylight reaches a point facing `n` on or in a crown, 0..1: looks out in every
/// direction and counts the leaves in the way. Open sky counts for more than the ground below.
fn daylight(p: Vec3, n: Vec3, crown: &[Ball]) -> f32 {
    const LOOKS: usize = 32;
    let toward = n * 0.5 + Vec3::Y * 0.6;
    let (mut seen, mut all) = (0.0, 0.0);
    for i in 0..LOOKS {
        let y = 1.0 - (i as f32 + 0.5) * 2.0 / LOOKS as f32;
        let r = (1.0 - y * y).sqrt();
        let a = i as f32 * 2.399_963;
        let d = Vec3::new(a.cos() * r, y, a.sin() * r);
        let w = d.dot(toward).max(0.0);
        let mut leaves = 0.0;
        for &(c, r) in crown {
            let m = (c - p).dot(d);
            let inside = (r * 0.9).powi(2) - (c - p).length_squared() + m * m;
            if inside > 0.0 {
                let half = inside.sqrt();
                leaves += ((m + half).max(0.0) - (m - half).max(0.0)).max(0.0);
            }
        }
        seen += w * (-7.0 * leaves).exp();
        all += w;
    }
    seen / all.max(1e-6)
}

/// A plant mesh in the making. Alpha 1 marks foliage, which the shader tints per plant and lets
/// light through; 0 marks wood and flowers. Leaves face (wind counterclockwise) outward: the
/// shader darkens their backs.
#[derive(Default)]
struct Plant {
    at: Vec<Vec3>,
    normals: Vec<Vec3>,
    colors: Vec<[f32; 4]>,
    faces: Vec<u32>,
}

impl Plant {
    fn vertex(&mut self, at: Vec3, normal: Vec3, color: Vec3, foliage: bool) -> u32 {
        self.at.push(at);
        self.normals.push(normal.normalize_or(Vec3::Y));
        self.colors.push([color.x, color.y, color.z, foliage as u32 as f32]);
        self.at.len() as u32 - 1
    }

    /// A trunk through `rings`, its foot spreading into roots, with an end to it below the
    /// ground, for when it falls.
    fn trunk(&mut self, rings: &[Ball], detail: Detail, color: Vec3, crown: &[Ball], rng: &mut Rng) {
        let sides = [14, 8, 5][detail as usize];
        let first = self.at.len();
        // Below the ground, so a slope doesn't show the underside of it.
        let (foot, r) = rings[0];
        let mut all = vec![(foot - Vec3::Y * 0.045, r * 1.12)];
        all.extend(rings);
        self.limb(&all, sides, color, crown, rng);
        for i in first..self.at.len() {
            let low = ((-0.38 - self.at[i].y) / 0.07).clamp(0.0, 1.0);
            let middle = all[(i - first) / sides as usize].0;
            let out = self.at[i] - middle;
            let a = out.z.atan2(out.x);
            self.at[i] = middle + out * (1.0 + 0.16 * low * (a * 5.0 + r * 900.0).sin());
        }
        let end = self.vertex(foot - Vec3::Y * 0.045, -Vec3::Y, color * 0.5, false);
        for k in 0..sides {
            self.faces.extend([end, first as u32 + k, first as u32 + (k + 1) % sides]);
        }
    }

    /// A tapering limb through `rings` (middle and radius of each), shaded by the crown over it.
    fn limb(&mut self, rings: &[Ball], sides: u32, color: Vec3, crown: &[Ball], rng: &mut Rng) {
        let first = self.at.len() as u32;
        // Lighter and darker strips of bark run the length of it.
        let bark: Vec<f32> = (0..sides).map(|_| rng.range(0.8, 1.2)).collect();
        for &(c, r) in rings {
            for (k, strip) in bark.iter().enumerate() {
                let a = k as f32 * TAU / sides as f32;
                let n = Vec3::new(a.cos(), 0.0, a.sin());
                let p = c + n * r;
                let light = 0.4 + 0.7 * daylight(p, n, crown);
                self.vertex(p, n, color * *strip * light, false);
            }
        }
        for ring in 0..rings.len() as u32 - 1 {
            for k in 0..sides {
                let (a, b) = (first + ring * sides + k, first + ring * sides + (k + 1) % sides);
                self.faces.extend([a, a + sides, b, b, a + sides, b + sides]);
            }
        }
    }

    /// The dark, lumpy inside of a crown, that shows between its leaves. `detail` is how finely
    /// the balls are split. Faces buried in another ball are left out.
    fn core(&mut self, crown: &[Ball], detail: u32, color: Vec3, rng: &mut Rng) {
        for (i, &(c, r)) in crown.iter().enumerate() {
            let ball = Sphere::new(1.0).mesh().ico(detail).expect("few enough faces");
            let Some(VertexAttributeValues::Float32x3(ds)) = ball.attribute(Mesh::ATTRIBUTE_POSITION) else {
                continue;
            };
            let at: Vec<Vec3> = ds.iter().map(|d| c + Vec3::from(*d) * r * rng.range(0.84, 0.95)).collect();
            let buried = |p: Vec3| crown.iter().enumerate().any(|(j, &(o, q))| j != i && p.distance(o) < q * 0.8);
            let corners: Vec<usize> = ball.indices().expect("a ball has indices").iter().collect();
            let mut used = vec![None; at.len()];
            for f in corners.chunks_exact(3) {
                if f.iter().all(|&k| buried(at[k])) {
                    continue;
                }
                for &k in f {
                    let v = *used[k].get_or_insert_with(|| {
                        let n = at[k] - c;
                        let light = daylight(at[k], n.normalize_or(Vec3::Y), crown);
                        self.vertex(at[k], n, color * (0.12 + 0.5 * light), true)
                    });
                    self.faces.push(v);
                }
            }
        }
    }

    /// Scatters `n` sprays of leaves, `size` long and wide, over the outside of a crown. `lean`
    /// is the way they point: up for a poplar, drooping for a broadleaf.
    ///
    /// The nearer `detail` makes each spray a sprig of leaves; the farther keeps one in two,
    /// larger.
    #[allow(clippy::too_many_arguments)]
    fn leaves(&mut self, crown: &[Ball], n: usize, size: Vec2, lean: f32, color: Vec3, detail: Detail, rng: &mut Rng) {
        let middle = crown.iter().map(|b| b.0 * b.1).sum::<Vec3>() / crown.iter().map(|b| b.1).sum::<f32>();
        let area: f32 = crown.iter().map(|b| b.1 * b.1).sum();
        let mut left = n;
        for _ in 0..n * 12 {
            if left == 0 {
                break;
            }
            let mut pick = rng.range(0.0, area);
            let &(c, r) = crown.iter().find(|b| { pick -= b.1 * b.1; pick <= 0.0 }).unwrap_or(&crown[0]);
            let out = rng.direction();
            let p = c + out * r * rng.range(0.9, 1.05);
            if p.y < -0.42 || crown.iter().any(|&(o, q)| o != c && p.distance(o) < q * 0.92) {
                continue;
            }
            left -= 1;
            // Along the surface, the tip standing off it so the outline is ragged.
            let along = (rng.direction() + Vec3::Y * lean).reject_from_normalized(out).normalize_or(out.any_orthonormal_vector());
            let along = (along + out * rng.range(0.1, 0.6)).normalize();
            let side = out.cross(along).normalize_or(Vec3::X);
            let grown = rng.range(0.75, 1.2);
            let (long, wide) = (along * size.x * grown, side * size.y * grown * 0.5);
            let normal = out * 0.6 + (p - middle).normalize_or(out) * 0.45 + rng.direction() * 0.16;
            let light = daylight(p, normal.normalize_or(out), crown);
            // Now and then a yellower or a bluer spray.
            let hue = rng.range(-1.0, 1.0);
            let c = color * Vec3::new(1.0 + 0.12 * hue, 1.0 + 0.03 * hue, 1.0 - 0.1 * hue);
            let c = c * (0.16 + 0.9 * light) * rng.range(0.88, 1.12);
            match detail {
                Detail::Near => {
                    self.sprig(p, long, wide * 2.0, normal, c, &mut Rng(left as u64 + 7000));
                    continue;
                }
                Detail::Far if !left.is_multiple_of(2) => continue,
                _ => {}
            }
            let (long, wide) = if detail == Detail::Far { (long * 1.42, wide * 1.42) } else { (long, wide) };
            let sag = out * size.y * 0.2;
            let v = [
                self.vertex(p - long * 0.45, normal, c * 0.72, true),
                self.vertex(p - wide - sag, normal - side * 0.15, c * 0.95, true),
                self.vertex(p + long * 0.55, normal, c * 1.16, true),
                self.vertex(p + wide - sag, normal + side * 0.15, c * 0.95, true),
            ];
            self.faces.extend([v[0], v[1], v[2], v[0], v[2], v[3]]);
        }
    }

    /// A spray of leaves seen from close by: pairs of leaves along a twig and one at its end,
    /// about filling the one large leaf it is drawn as from farther off (`long` and `wide`, its
    /// whole length and width).
    fn sprig(&mut self, p: Vec3, long: Vec3, wide: Vec3, normal: Vec3, color: Vec3, rng: &mut Rng) {
        let out = long.cross(wide).normalize_or(normal);
        let out = if out.dot(normal) < 0.0 { -out } else { out };
        let (length, across) = (long.length(), wide.length());
        let (ahead, side) = (long / length, wide / across);
        // Where on the twig each leaf grows (0 at its foot), which way it turns, its length.
        for (at, turn, l) in [(0.0, 0.95, 0.5), (0.08, -0.95, 0.5), (0.34, 0.75, 0.5), (0.4, -0.75, 0.5), (0.5, 0.0, 0.56)] {
            let turn: f32 = turn + rng.range(-0.25, 0.25);
            let l = l * length * rng.range(0.85, 1.15);
            let lift = rng.range(-0.25, 0.35);
            let along = (ahead * turn.cos() + side * turn.sin() + out * lift).normalize();
            let edge = out.cross(along).normalize_or(side);
            let half = edge * across * 0.27 * rng.range(0.85, 1.15);
            let foot = p + long * (at - 0.45) + out * rng.range(-0.1, 0.1) * across;
            let face = normal + edge * rng.range(-0.18, 0.18) * normal.length();
            let c = color * rng.range(0.88, 1.12);
            let fold = out * across * 0.05;
            let mut put = |t: f32, w: f32, bright: f32| {
                let droop = out * (-0.12 * t * t * l);
                self.vertex(foot + along * l * t + half * w + fold * w.abs() + droop, face + edge * w * 0.12, c * bright, true)
            };
            let v = [
                put(0.0, 0.0, 0.74),
                put(0.32, -1.0, 0.94),
                put(0.70, -0.72, 1.04),
                put(1.0, 0.0, 1.16),
                put(0.70, 0.72, 1.04),
                put(0.32, 1.0, 0.94),
            ];
            // Wound to face outward, like the large leaves.
            for k in 1..5 {
                self.faces.extend([v[0], v[k], v[k + 1]]);
            }
        }
    }

    /// A small flat flower facing `out`: five petals round a yellow eye, or a plain square from
    /// farther off.
    fn flower(&mut self, at: Vec3, out: Vec3, r: f32, color: Vec3, detail: Detail) {
        let u = out.any_orthonormal_vector();
        let w = out.cross(u);
        if detail == Detail::Near {
            let up = out + Vec3::Y * 0.5;
            let eye = self.vertex(at, up, lin([0.93, 0.66, 0.16]), false);
            for k in 0..5 {
                let toward = |a: f32| {
                    let a = (k as f32 + a) * TAU / 5.0;
                    u * a.cos() + w * a.sin()
                };
                let v = [(-0.36, 0.75, 0.9), (-0.16, 1.2, 1.0), (0.16, 1.2, 1.0), (0.36, 0.75, 0.9)]
                    .map(|(a, far, bright)| self.vertex(at + (toward(a) * far + out * far * 0.2) * r, up, color * bright, false));
                self.faces.extend([eye, v[0], v[1], eye, v[1], v[2], eye, v[2], v[3]]);
            }
            return;
        }
        let v = [u, w, -u, -w].map(|d| self.vertex(at + d * r, out + Vec3::Y * 0.5, color, false));
        self.faces.extend([v[0], v[1], v[2], v[0], v[2], v[3]]);
    }

    /// Fits it to the outline director.rs keeps clear of (its `tree_parts`): as tall as a plant
    /// mesh is, and no wider than `reach` from the trunk.
    fn finish(mut self, reach: f32) -> Mesh {
        let top = self.at.iter().map(|p| p.y).fold(f32::MIN, f32::max);
        let wide = self.at.iter().map(|p| p.xz().length()).fold(0.0, f32::max);
        let (sy, sxz) = (0.9 / (top + 0.45), (reach / wide).min(1.0));
        for p in &mut self.at {
            *p = Vec3::new(p.x * sxz, (p.y + 0.45) * sy - 0.45, p.z * sxz);
        }
        self.mesh()
    }

    fn mesh(self) -> Mesh {
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.at)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors)
            .with_inserted_indices(Indices::U32(self.faces))
    }
}

/// Drooping boughs in rings up a straight trunk, each ring shorter than the one below.
fn conifer(variant: usize, detail: Detail) -> Mesh {
    let mut rng = Rng(100 + variant as u64);
    let green = lin([[0.19, 0.38, 0.20], [0.18, 0.36, 0.23], [0.24, 0.39, 0.18]][variant % 3]);
    let mut plant = Plant::default();
    let trunk = [
        (Vec3::new(0.0, -0.45, 0.0), 0.042),
        (Vec3::new(0.0, -0.40, 0.0), 0.030),
        (Vec3::new(0.0, 0.0, 0.0), 0.02),
    ];
    let shade = [(Vec3::new(0.0, -0.12, 0.0), 0.2)];
    plant.trunk(&trunk, detail, lin([0.36, 0.26, 0.18]), &shade, &mut Rng(150 + variant as u64));
    // The dark inside, so there's no seeing through between the boughs.
    let dark = green * 0.3;
    let first = plant.at.len() as u32;
    for (y, r) in [(-0.27, 0.15), (0.05, 0.085), (0.45, 0.002)] {
        for k in 0..7 {
            let a = k as f32 * TAU / 7.0;
            let n = Vec3::new(a.cos(), 0.35, a.sin());
            plant.vertex(Vec3::new(a.cos() * r, y, a.sin() * r), n, dark, true);
        }
    }
    for ring in 0..2 {
        for k in 0..7 {
            let (a, b) = (first + ring * 7 + k, first + ring * 7 + (k + 1) % 7);
            plant.faces.extend([a, a + 7, b, b, a + 7, b + 7]);
        }
    }
    let rings = [12, 14, 11][variant % 3];
    for ring in 0..rings {
        let t = ring as f32 / (rings - 1) as f32;
        let y = -0.25 + 0.63 * t.powf(0.92);
        let reach = 0.03 + 0.30 * (1.0 - t).powf(0.85);
        let boughs = (18.0 - 12.0 * t).round() as usize;
        let start = rng.range(0.0, TAU);
        for k in 0..boughs {
            let a = start + (k as f32 + rng.range(-0.25, 0.25)) * TAU / boughs as f32;
            let r = reach * rng.range(0.82, 1.08);
            let out = Vec3::new(a.cos(), 0.0, a.sin());
            let side = Vec3::new(-a.sin(), 0.0, a.cos());
            let half = TAU * reach / boughs as f32 * 0.62;
            let y = y + rng.range(-0.012, 0.012);
            let droop = 0.02 + r * rng.range(0.28, 0.42);
            // Along the bough (0 at the trunk, 1 at the tip), how far to its side, and its light.
            let outline = [
                (0.08, 0.0, 0.35),
                (0.48, 1.0, 0.72),
                (0.58, 0.55, 0.78),
                (0.78, 0.72, 0.95),
                (1.0, 0.0, 1.25),
                (0.78, -0.72, 0.95),
                (0.58, -0.55, 0.78),
                (0.48, -1.0, 0.72),
            ];
            let color = green * rng.range(0.85, 1.15) * (0.8 + 0.3 * t);
            let mut place = |s: f32, w: f32, light: f32| {
                let fall = 0.055 * (1.0 - s) - droop * s * s - w.abs() * half * 0.35;
                let normal = out * (0.45 + 0.35 * s) + Vec3::Y * 0.6 + side * w * 0.3;
                // The young tips are paler.
                let c = color * light * Vec3::new(1.0 + 0.12 * s, 1.0, 1.0);
                plant.vertex(out * r * s + side * w * half + Vec3::Y * (y + fall), normal, c, true)
            };
            if detail == Detail::Near {
                // A frond of twigs, as wide as the plain bough.
                const TWIGS: usize = 6;
                let width = |s: f32| ((s - 0.02) / 0.4).min(1.0) * ((1.0 - s) / 0.55).min(1.0).powf(0.8);
                let step = |k: usize| 0.08 + 0.92 * k as f32 / TWIGS as f32;
                let bright = |s: f32| 0.3 + 0.75 * s;
                let ridge: [u32; TWIGS + 1] = std::array::from_fn(|k| place(step(k), 0.0, bright(step(k)) + 0.08));
                let mut faces = Vec::new();
                for side in [1.0, -1.0] {
                    let mut notch = place(step(0), 0.0, bright(0.0));
                    for k in 0..TWIGS {
                        let (s, next) = (step(k), step(k + 1));
                        let tip_at = s + 0.2;
                        let after = if k + 1 == TWIGS { ridge[TWIGS] } else { place(next, side * width(next) * 0.55, bright(next) - 0.06) };
                        let mut parts = vec![[ridge[k], notch, after], [ridge[k], after, ridge[k + 1]]];
                        // The bough itself ends in a point, without a twig on either side of it.
                        if k + 1 < TWIGS {
                            let tip = place(tip_at, side * width(s + 0.08) * 1.22, bright(tip_at) + 0.18);
                            parts.push([notch, tip, after]);
                        }
                        for [a, b, c] in parts {
                            faces.extend(if side > 0.0 { [a, b, c] } else { [a, c, b] });
                        }
                        notch = after;
                    }
                }
                plant.faces.extend(faces);
                continue;
            }
            if detail == Detail::Far {
                let v = [0, 1, 4, 7].map(|k| outline[k]).map(|(s, w, light)| place(s, w, light));
                plant.faces.extend([v[0], v[1], v[2], v[0], v[2], v[3]]);
                continue;
            }
            let ridge = place(0.55, 0.0, 0.9);
            let edge = outline.map(|(s, w, light)| place(s, w, light));
            for i in 0..8 {
                plant.faces.extend([ridge, edge[i], edge[(i + 1) % 8]]);
            }
        }
    }
    plant.finish(0.333)
}

/// A crown of billowing balls of leaves on a trunk that forks into them.
fn broadleaf(variant: usize, detail: Detail) -> Mesh {
    let mut rng = Rng(200 + variant as u64);
    let green = lin([[0.32, 0.51, 0.19], [0.37, 0.52, 0.19], [0.28, 0.48, 0.20]][variant % 3]);
    // Round, spreading and flat-topped, and tall.
    let (around, wide, low, high) = [(6, 0.165, 0.0, 0.10), (7, 0.185, 0.05, 0.11), (6, 0.14, -0.01, 0.17)][variant % 3];
    let mut crown: Vec<Ball> = vec![(Vec3::new(0.0, 0.11, 0.0), 0.19)];
    for k in 0..around {
        let a = (k as f32 + rng.range(-0.2, 0.2)) * TAU / around as f32;
        let d = wide * rng.range(0.85, 1.08);
        let y = if k % 2 == 0 { low } else { high } + rng.range(-0.02, 0.02);
        crown.push((Vec3::new(a.cos() * d, y, a.sin() * d), rng.range(0.105, 0.14)));
    }
    crown.push((Vec3::new(rng.range(-0.05, 0.05), 0.27, rng.range(-0.05, 0.05)), 0.14));
    crown.push((Vec3::new(rng.range(-0.09, 0.09), 0.21, rng.range(-0.09, 0.09)), 0.14));

    let mut plant = Plant::default();
    let bark = lin([0.40, 0.29, 0.20]);
    let bend = Vec3::new(rng.range(-0.025, 0.025), 0.0, rng.range(-0.025, 0.025));
    let fork = Vec3::new(0.0, -0.19, 0.0) + bend;
    let trunk = [
        (Vec3::new(0.0, -0.45, 0.0), 0.056),
        (Vec3::new(0.0, -0.41, 0.0), 0.039),
        (Vec3::new(0.0, -0.31, 0.0) + bend * 0.4, 0.032),
        (fork, 0.029),
        (Vec3::new(0.0, 0.08, 0.0), 0.014),
    ];
    plant.trunk(&trunk, detail, bark, &crown, &mut Rng(250 + variant as u64));
    for k in [1, 3, 5] {
        let to = crown[k].0;
        let knee = fork.lerp(to, 0.5) + Vec3::Y * -0.015;
        plant.limb(&[(fork - Vec3::Y * 0.02, 0.017), (knee, 0.013), (to, 0.006)], if detail == Detail::Far { 3 } else { 5 }, bark, &crown, &mut Rng(260 + k as u64));
    }
    // With fewer leaves over it, from far off, more of the inside shows: it is less dark.
    let (fine, inside) = if detail == Detail::Far { (0, green * 1.5) } else { (1, green) };
    plant.core(&crown, fine, inside, &mut Rng(270 + variant as u64));
    plant.leaves(&crown, 420, Vec2::new(0.080, 0.058), -0.35, green, detail, &mut rng);
    plant.finish(0.324)
}

/// A tall, narrow crown with its leaves pointing up, on a pale trunk.
fn poplar(variant: usize, detail: Detail) -> Mesh {
    let mut rng = Rng(300 + variant as u64);
    let green = lin([[0.42, 0.54, 0.22], [0.38, 0.53, 0.23], [0.46, 0.54, 0.22]][variant % 3]);
    let mut crown: Vec<Ball> = Vec::new();
    const BALLS: usize = 7;
    // Fullest low down, near the middle, or nearer the top.
    let full = [0.35, 0.45, 0.28][variant % 3];
    for k in 0..BALLS {
        let t = k as f32 / (BALLS - 1) as f32;
        let r = 0.14 - 0.095 * ((t - full) / (1.0 - full)).max(0.0).powf(1.6) - 0.05 * ((full - t) / full).max(0.0).powi(2);
        let a = k as f32 * 2.4 + rng.range(-0.4, 0.4);
        let d = 0.032 * (1.0 - t * 0.7);
        crown.push((Vec3::new(a.cos() * d, -0.04 + 0.42 * t, a.sin() * d), r));
    }
    let mut plant = Plant::default();
    let trunk = [
        (Vec3::new(0.0, -0.45, 0.0), 0.040),
        (Vec3::new(0.0, -0.41, 0.0), 0.027),
        (Vec3::new(0.0, -0.25, 0.0), 0.022),
        (Vec3::new(0.0, 0.05, 0.0), 0.012),
    ];
    plant.trunk(&trunk, detail, lin([0.56, 0.50, 0.41]), &crown, &mut Rng(350 + variant as u64));
    // With fewer leaves over it, from far off, more of the inside shows: it is less dark.
    let (fine, inside) = if detail == Detail::Far { (0, green * 1.5) } else { (1, green) };
    plant.core(&crown, fine, inside, &mut Rng(370 + variant as u64));
    plant.leaves(&crown, 320, Vec2::new(0.070, 0.043), 1.1, green, detail, &mut rng);
    plant.finish(0.18)
}

/// A low leafy bush with a few flowers. There are thousands of bushes and tufts: they get by on
/// few vertices.
fn shrub(seed: u64, flower: [f32; 3], detail: Detail) -> Mesh {
    let mut rng = Rng(400 + seed);
    let green = lin([0.25, 0.46, 0.17]);
    let mut crown: Vec<Ball> = vec![(Vec3::new(0.0, -0.17, 0.0), 0.21)];
    for k in 0..3 {
        let a = (k as f32 + rng.range(-0.2, 0.2)) * TAU / 3.0;
        crown.push((Vec3::new(a.cos() * 0.15, rng.range(-0.31, -0.26), a.sin() * 0.15), rng.range(0.13, 0.16)));
    }
    let mut plant = Plant::default();
    plant.core(&crown, 0, green, &mut Rng(470 + seed));
    plant.leaves(&crown, 42, Vec2::new(0.19, 0.13), 0.5, green, detail, &mut rng);
    for k in 0..6 {
        let a = k as f32 * 2.4;
        let up = rng.range(0.35, 1.2);
        let out = Vec3::new(a.cos(), up, a.sin()).normalize();
        let (c, r) = crown[0];
        plant.flower(c + out * (r + 0.045), out, 0.036, lin(flower), detail);
    }
    plant.mesh()
}

/// A tuft of long arching blades with a few flower heads.
fn tuft(seed: u64, flower: [f32; 3], detail: Detail) -> Mesh {
    let mut rng = Rng(400 + seed);
    let green = lin([0.23, 0.44, 0.15]);
    let mut plant = Plant::default();
    const BLADES: usize = 34;
    for k in 0..BLADES {
        let a = k as f32 * 2.399_963 + rng.range(-0.3, 0.3);
        let out = Vec3::new(a.cos(), 0.0, a.sin());
        let side = Vec3::new(-a.sin(), 0.0, a.cos());
        // The outer blades lie lower and wider.
        let outer = (k as f32 / BLADES as f32).sqrt();
        let foot = out * 0.07 * outer + Vec3::Y * -0.45;
        let tall = rng.range(0.38, 0.56) * (1.0 - 0.35 * outer);
        let far = 0.08 + 0.25 * outer * rng.range(0.8, 1.1);
        let half = side * rng.range(0.044, 0.060);
        let normal = Vec3::Y * 0.8 + out * 0.5;
        let c = green * rng.range(0.82, 1.18);
        let mid = foot + out * far * 0.4 + Vec3::Y * tall * 0.8;
        let tip = foot + out * far + Vec3::Y * tall * rng.range(0.75, 1.0);
        if detail == Detail::Far {
            // One blade in two, as a plain spike.
            if k % 2 == 0 {
                let v = [
                    plant.vertex(foot - half * 1.6, normal, c * 0.4, true),
                    plant.vertex(tip, normal, c * 1.1, true),
                    plant.vertex(foot + half * 1.6, normal, c * 0.4, true),
                ];
                plant.faces.extend(v);
            }
            continue;
        }
        let v = [
            plant.vertex(foot - half * 0.8, normal, c * 0.32, true),
            plant.vertex(foot + half * 0.8, normal, c * 0.32, true),
            plant.vertex(mid - half, normal, c * 0.85, true),
            plant.vertex(mid + half, normal, c * 0.85, true),
            plant.vertex(tip, normal, c * 1.2, true),
        ];
        plant.faces.extend([v[0], v[2], v[1], v[1], v[2], v[3], v[2], v[4], v[3]]);
    }
    for k in 0..4 {
        let a = k as f32 * 1.9 + 0.4;
        let at = Vec3::new(a.cos() * 0.1, rng.range(0.0, 0.09), a.sin() * 0.1);
        plant.flower(at, Vec3::new(a.cos() * 0.5, 1.0, a.sin() * 0.5).normalize(), 0.036, lin(flower), detail);
    }
    plant.mesh()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn positions(m: &Mesh) -> Vec<Vec3> {
        match m.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(VertexAttributeValues::Float32x3(ps)) => ps.iter().map(|p| Vec3::from(*p)).collect(),
            _ => panic!("no positions"),
        }
    }

    #[test]
    fn plants_keep_to_their_outline_and_few_vertices() {
        for detail in DETAILS {
            let meshes = plant_meshes(detail);
            assert_eq!(meshes.len(), SHAPES.len() * VARIANTS + BUSHES);
            for (i, m) in meshes.iter().enumerate() {
                let ps = positions(m);
                println!("plant {i} {detail:?}: {} vertices, {} faces", ps.len(), m.indices().unwrap().len() / 3);
                let reach = ps.iter().map(|p| p.xz().length()).fold(0.0, f32::max);
                // As director.rs has them (`tree_parts`), in mesh units: 0.9 to a tree's height.
                let (widest, most) = match SHAPES.get(i / VARIANTS) {
                    Some(TreeShape::Conifer) => (0.334, [6500, 1700, 800]),
                    Some(TreeShape::Broadleaf) => (0.325, [13500, 2250, 1100]),
                    Some(TreeShape::Poplar) => (0.181, [10500, 1700, 850]),
                    None => (0.42, [1500, 250, 170]),
                };
                assert!(reach <= widest, "plant {i} {detail:?} reaches {reach}");
                assert!(ps.len() <= most[detail as usize], "plant {i} {detail:?} has {} vertices", ps.len());
                let boxed = |p: &Vec3| p.is_finite() && p.y >= -0.6 && p.y <= 0.451;
                assert!(ps.iter().all(boxed), "plant {i} {detail:?} is out of its box");
                assert!(m.indices().unwrap().iter().all(|k| k < ps.len()));
            }
        }
    }

    #[test]
    fn plants_grow_the_same_every_run() {
        for (a, b) in plant_meshes(Detail::Mid).iter().zip(&plant_meshes(Detail::Mid)) {
            assert_eq!(positions(a), positions(b));
        }
    }

    #[test]
    fn detail_falls_with_distance_and_does_not_flicker() {
        let mut had = None;
        for away in [5.0, 60.0, 300.0] {
            let d = detail_at(away, 11.0, false, had);
            assert_eq!(d, DETAILS[[5.0, 60.0, 300.0].iter().position(|a| *a == away).unwrap()]);
            had = Some(d);
        }
        // At either line, whichever it has stays.
        for (away, both) in [(3.6 * 1.05, [Detail::Near, Detail::Mid]), (13.0 * 0.95, [Detail::Mid, Detail::Far])] {
            for d in both {
                assert_eq!(detail_at(away, 1.0, false, Some(d)), d);
            }
        }
    }

    #[test]
    fn hanging_fruit_is_in_the_leaves() {
        let params = evolve_sim::params::SimParams { seed: 2, ..Default::default() };
        let sim = evolve_sim::sim::Sim::new(params);
        let mut snap = Snapshot { terrain: std::sync::Arc::new(sim.terrain), ..Default::default() };
        let y = snap.terrain.height_at(12.0, 30.0);
        let mut hung = HungFruit::new();
        for id in 0..12 {
            snap.trees = vec![TreeView { id, pos: [12.0, y, 30.0], height: 10.0, fallen: 0.0 }];
            // As the simulation hangs it: low and high, close in and far out.
            for (r, up) in [(1.4, 3.5), (3.2, 3.5), (1.4, 8.0), (3.2, 8.0)] {
                let f = FruitView { id: (id << 8) + (r * 10.0 + up) as u64, pos: [12.0 + r, y + up, 30.0], energy: 1.0, hanging: true };
                let at = hung.place(&f, &snap);
                assert!(at[0] >= 12.0 && at[0] <= f.pos[0] + 1e-3 && (at[1] - f.pos[1]).abs() < 1.8, "{:?} {at:?}", tree_shape(id));
                if tree_shape(id) == TreeShape::Poplar {
                    assert!(at[0] < 14.1, "{at:?} is beside the poplar");
                }
                assert_eq!(at, hung.place(&f, &snap));
            }
        }
    }

    #[test]
    fn trees_stand_on_the_ground_and_fall_onto_it() {
        let params = evolve_sim::params::SimParams { seed: 2, ..Default::default() };
        let ground = evolve_sim::sim::Sim::new(params).terrain;
        let foot = |t: &Transform| t.transform_point(Vec3::Y * -0.45);
        let top = |t: &Transform| t.transform_point(Vec3::Y * 0.45);
        let y = ground.height_at(12.0, 30.0);
        for left_at in [0.0, 1.0, -1.0, 4.0] {
            let mut t = TreeView { id: 9, pos: [12.0, y + left_at, 30.0], height: 10.0, fallen: 0.0 };
            let up = tree_transform(&t, &ground, 5);
            assert!((foot(&up).y - (y - 0.1)).abs() < 1e-3);
            if left_at.abs() < 1.2 {
                assert!((top(&up).y - (y + left_at + 9.9)).abs() < 1e-3, "its top stays where it is");
            }
            // Nothing jumps as the whole seconds go by.
            let mut was = top(&up);
            for k in 61..300 {
                // As the simulation does it: a second is counted, then the tick.
                t.fallen = ((k - 1) / 60) as f32;
                let now = tree_transform(&t, &ground, k);
                assert!((foot(&now).y - (y - 0.1)).abs() < 1e-3);
                assert!(top(&now).distance(was) < 0.35, "step {k}");
                was = top(&now);
            }
            assert!((was.y - ground.height_at(was.x, was.z)).abs() < 5.0);
        }
    }
}
