//! Plants drawn as trees and bushes instead of cones, bending in the wind: grass as low bushes and
//! tufts, tree seedlings and trees as conifers, broadleaves and poplars (which, by the plant's id),
//! at the size sync.rs gives them. sync.rs owns the plant entities; this swaps their mesh and
//! material as they appear.
//!
//! The leaves are real little faces, not a see-through texture: shadows stay cheap and nothing
//! needs sorting. They are shaded by the crown they sit on, not each its own way, so a crown reads
//! as one soft mass, and the shade inside and under it is worked out once here and kept in the
//! vertex colors.

use bevy::asset::RenderAssetUsages;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin};
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, Buffer};
use bevy::shader::ShaderRef;

use std::f32::consts::TAU;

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
    meshes: Vec<Handle<Mesh>>,
    material: Handle<TreeMaterial>,
}

impl Plugin for TreesPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(MaterialPlugin::<TreeMaterial>::default())
            .add_systems(Startup, setup)
            .add_systems(PostUpdate, dress_plants);
    }
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<TreeMaterial>>,
    gpu: Res<EnvGpu>,
) {
    let handles = plant_meshes().into_iter().map(|m| meshes.add(m)).collect();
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

/// Every plant mesh: `VARIANTS` of each of `SHAPES`, then `BUSHES`.
fn plant_meshes() -> Vec<Mesh> {
    let mut out = Vec::new();
    for shape in SHAPES {
        for v in 0..VARIANTS {
            out.push(match shape {
                TreeShape::Conifer => conifer(v),
                TreeShape::Broadleaf => broadleaf(v),
                TreeShape::Poplar => poplar(v),
            });
        }
    }
    let (pink, cream, yellow) = ([0.95, 0.70, 0.82], [0.96, 0.93, 0.80], [0.96, 0.80, 0.30]);
    out.extend([shrub(1, pink), tuft(2, cream), shrub(3, cream), tuft(4, yellow)]);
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

fn dress_plants(mut commands: Commands, added: Query<(Entity, &PlantOf, &PlantLook), Added<PlantOf>>, assets: Res<TreeAssets>) {
    let _cost = crate::FrameCost::start("dress_plants");
    for (e, p, look) in &added {
        let n = pick(p.0);
        let mesh = if *look == PlantLook::Grass {
            SHAPES.len() * VARIANTS + n % BUSHES
        } else {
            (n % SHAPES.len()) * VARIANTS + n / SHAPES.len() % VARIANTS
        };
        let mesh = assets.meshes[mesh].clone();
        commands
            .entity(e)
            .remove::<MeshMaterial3d<StandardMaterial>>()
            .insert((Mesh3d(mesh), MeshMaterial3d(assets.material.clone())));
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
            let Some(bevy::mesh::VertexAttributeValues::Float32x3(ds)) = ball.attribute(Mesh::ATTRIBUTE_POSITION) else {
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
    fn leaves(&mut self, crown: &[Ball], n: usize, size: Vec2, lean: f32, color: Vec3, rng: &mut Rng) {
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

    /// A small flat flower facing `out`.
    fn flower(&mut self, at: Vec3, out: Vec3, r: f32, color: Vec3) {
        let u = out.any_orthonormal_vector();
        let w = out.cross(u);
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
fn conifer(variant: usize) -> Mesh {
    let mut rng = Rng(100 + variant as u64);
    let green = lin([[0.19, 0.38, 0.20], [0.18, 0.36, 0.23], [0.24, 0.39, 0.18]][variant % 3]);
    let mut plant = Plant::default();
    let trunk = [
        (Vec3::new(0.0, -0.45, 0.0), 0.042),
        (Vec3::new(0.0, -0.40, 0.0), 0.030),
        (Vec3::new(0.0, 0.0, 0.0), 0.02),
    ];
    let shade = [(Vec3::new(0.0, -0.12, 0.0), 0.2)];
    plant.limb(&trunk, 7, lin([0.36, 0.26, 0.18]), &shade, &mut rng);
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
fn broadleaf(variant: usize) -> Mesh {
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
    plant.limb(&trunk, 8, bark, &crown, &mut rng);
    for k in [1, 3, 5] {
        let to = crown[k].0;
        let knee = fork.lerp(to, 0.5) + Vec3::Y * -0.015;
        plant.limb(&[(fork - Vec3::Y * 0.02, 0.017), (knee, 0.013), (to, 0.006)], 5, bark, &crown, &mut rng);
    }
    plant.core(&crown, 1, green, &mut rng);
    plant.leaves(&crown, 720, Vec2::new(0.068, 0.050), -0.35, green, &mut rng);
    plant.finish(0.324)
}

/// A tall, narrow crown with its leaves pointing up, on a pale trunk.
fn poplar(variant: usize) -> Mesh {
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
    plant.limb(&trunk, 7, lin([0.56, 0.50, 0.41]), &crown, &mut rng);
    plant.core(&crown, 1, green, &mut rng);
    plant.leaves(&crown, 540, Vec2::new(0.060, 0.036), 1.1, green, &mut rng);
    plant.finish(0.18)
}

/// A low leafy bush with a few flowers. There are thousands of bushes and tufts: they get by on
/// few vertices.
fn shrub(seed: u64, flower: [f32; 3]) -> Mesh {
    let mut rng = Rng(400 + seed);
    let green = lin([0.25, 0.46, 0.17]);
    let mut crown: Vec<Ball> = vec![(Vec3::new(0.0, -0.17, 0.0), 0.21)];
    for k in 0..3 {
        let a = (k as f32 + rng.range(-0.2, 0.2)) * TAU / 3.0;
        crown.push((Vec3::new(a.cos() * 0.15, rng.range(-0.31, -0.26), a.sin() * 0.15), rng.range(0.13, 0.16)));
    }
    let mut plant = Plant::default();
    plant.core(&crown, 0, green, &mut rng);
    plant.leaves(&crown, 42, Vec2::new(0.19, 0.13), 0.5, green, &mut rng);
    for k in 0..6 {
        let a = k as f32 * 2.4;
        let up = rng.range(0.35, 1.2);
        let out = Vec3::new(a.cos(), up, a.sin()).normalize();
        let (c, r) = crown[0];
        plant.flower(c + out * (r + 0.045), out, 0.036, lin(flower));
    }
    plant.mesh()
}

/// A tuft of long arching blades with a few flower heads.
fn tuft(seed: u64, flower: [f32; 3]) -> Mesh {
    let mut rng = Rng(400 + seed);
    let green = lin([0.32, 0.50, 0.17]);
    let mut plant = Plant::default();
    const BLADES: usize = 34;
    for k in 0..BLADES {
        let a = k as f32 * 2.399_963 + rng.range(-0.3, 0.3);
        let out = Vec3::new(a.cos(), 0.0, a.sin());
        let side = Vec3::new(-a.sin(), 0.0, a.cos());
        // The outer blades lie lower and wider.
        let outer = (k as f32 / BLADES as f32).sqrt();
        let foot = out * 0.07 * outer + Vec3::Y * -0.45;
        let tall = rng.range(0.38, 0.56) * (1.0 - 0.45 * outer);
        let far = 0.06 + 0.24 * outer * rng.range(0.8, 1.1);
        let half = side * rng.range(0.036, 0.050);
        let normal = Vec3::Y * 0.8 + out * 0.5;
        let c = green * rng.range(0.82, 1.18);
        let mid = foot + out * far * 0.4 + Vec3::Y * tall * 0.8;
        let v = [
            plant.vertex(foot - half * 0.8, normal, c * 0.32, true),
            plant.vertex(foot + half * 0.8, normal, c * 0.32, true),
            plant.vertex(mid - half, normal, c * 0.85, true),
            plant.vertex(mid + half, normal, c * 0.85, true),
            plant.vertex(foot + out * far + Vec3::Y * tall * rng.range(0.75, 1.0), normal, c * 1.2, true),
        ];
        plant.faces.extend([v[0], v[2], v[1], v[1], v[2], v[3], v[2], v[4], v[3]]);
    }
    for k in 0..4 {
        let a = k as f32 * 1.9 + 0.4;
        let at = Vec3::new(a.cos() * 0.1, rng.range(0.0, 0.09), a.sin() * 0.1);
        plant.flower(at, Vec3::new(a.cos() * 0.5, 1.0, a.sin() * 0.5).normalize(), 0.036, lin(flower));
    }
    plant.mesh()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::mesh::VertexAttributeValues;

    fn positions(m: &Mesh) -> Vec<Vec3> {
        match m.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(VertexAttributeValues::Float32x3(ps)) => ps.iter().map(|p| Vec3::from(*p)).collect(),
            _ => panic!("no positions"),
        }
    }

    #[test]
    fn plants_keep_to_their_outline_and_few_vertices() {
        let meshes = plant_meshes();
        assert_eq!(meshes.len(), SHAPES.len() * VARIANTS + BUSHES);
        for (i, m) in meshes.iter().enumerate() {
            let ps = positions(m);
            println!("plant {i}: {} vertices, {} faces", ps.len(), m.indices().unwrap().len() / 3);
            let reach = ps.iter().map(|p| p.xz().length()).fold(0.0, f32::max);
            // As director.rs has them (`tree_parts`), in mesh units: 0.9 to a tree's height.
            let (widest, most) = match SHAPES.get(i / VARIANTS) {
                Some(TreeShape::Conifer) => (0.334, 1700),
                Some(TreeShape::Broadleaf) => (0.325, 3500),
                Some(TreeShape::Poplar) => (0.181, 2600),
                None => (0.4, 250),
            };
            assert!(reach <= widest, "plant {i} reaches {reach}");
            assert!(ps.len() <= most, "plant {i} has {} vertices", ps.len());
            assert!(ps.iter().all(|p| p.is_finite() && p.y >= -0.52 && p.y <= 0.451), "plant {i} is out of its box");
            assert!(m.indices().unwrap().iter().all(|k| k < ps.len()));
        }
    }

    #[test]
    fn plants_grow_the_same_every_run() {
        for (a, b) in plant_meshes().iter().zip(&plant_meshes()) {
            assert_eq!(positions(a), positions(b));
        }
    }
}
