//! Miracles and acts of god. When the hand of god (you) touches a creature, it shows: feeding it
//! is a blessing (a shaft of golden light from the sky, a halo, rising motes and a choir), killing
//! it a smite (lightning out of a clear sky, then fire and smoke where it fell), removing it takes
//! it up (a white shaft and a rush of light upward). A meteor called down streaks in trailing fire
//! and smoke, and its impact throws up a fireball that rolls up into a mushroom of smoke, a shock
//! ring over the ground, dust and smoking rock, then burns. Drawn as one mesh of camera-facing
//! sprites and ribbons (see shaders/miracle.wgsl), sorted back to front so fire shows through
//! smoke, with a real light at each.

use bevy::asset::{RenderAssetUsages, embedded_asset};
use bevy::camera::visibility::NoFrustumCulling;
use bevy::image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor};
use bevy::light::{NotShadowCaster, NotShadowReceiver};
use bevy::mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology, VertexAttributeValues};
use bevy::pbr::{Material, MaterialPipeline, MaterialPipelineKey, MaterialPlugin};
use bevy::prelude::*;
use bevy::render::render_resource::{
    AsBindGroup, Buffer, Extent3d, RenderPipelineDescriptor, SpecializedMeshPipelineError, TextureDimension, TextureFormat,
};
use bevy::render::view::{ColorGrading, ColorGradingGlobal};
use bevy::shader::ShaderRef;
use evolve_sim::acts::TotemKind;
use evolve_sim::body::PartShape;
use evolve_sim::snapshot::HighlightKind;
use evolve_sim::terrain::Terrain;

use crate::audio::{PlaySound, Sfx};
use crate::camera::{MainCamera, OrbitCam};
use crate::env::{Env, EnvGpu, EnvSystems, shader};
use crate::playback::{Playback, Pose};
use crate::tools::{Tool, ToolState};
use crate::water::{Heights, WaterSystems};
use crate::weather_fx::CallLightning;
use crate::{SimLink, Snap};

pub struct MiraclesPlugin;

impl Plugin for MiraclesPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "shaders/miracle.wgsl");
        app.add_plugins(MaterialPlugin::<MiracleMaterial>::default())
            .add_systems(Startup, setup)
            .add_systems(Update, (watch, animate, kick_up, draw).chain().after(EnvSystems))
            .add_systems(Update, follow_heights.after(WaterSystems))
            .add_systems(Update, scripted);
    }
}

/// What the sprites, the ribbons and the great wave are drawn with.
#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub struct MiracleMaterial {
    #[storage(100, read_only, buffer)]
    env: Buffer,
    #[storage(101, read_only, buffer)]
    heights: Buffer,
    #[texture(102)]
    #[sampler(103)]
    noise: Handle<Image>,
    /// Drawn over see-through things with less of it, however near they are: the sea lies all
    /// around the camera, and the wave stands on it.
    over: f32,
}

impl Material for MiracleMaterial {
    fn vertex_shader() -> ShaderRef {
        shader("miracle.wgsl")
    }

    fn fragment_shader() -> ShaderRef {
        shader("miracle.wgsl")
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Premultiplied
    }

    fn depth_bias(&self) -> f32 {
        self.over
    }

    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }

    fn specialize(
        _: &MaterialPipeline,
        desc: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        _: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        desc.primitive.cull_mode = None;
        Ok(())
    }
}

/// Most sprites in the air at once.
const MAX_SPARKS: usize = 2500;

/// What a sprite looks like. Must match miracle.wgsl.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Look {
    /// A dot of light.
    Glow = 0,
    Flame = 1,
    /// Smoke or dust, or (hot) a rolling ball of fire.
    Smoke = 2,
    Rock = 3,
    /// A drop or froth of water.
    Drop = 4,
    /// A shaft or streak of light (a ribbon).
    Shaft = 5,
    /// A ring spreading over the ground (a ribbon).
    Ring = 6,
    Wave = 7,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Blessing,
    Smite,
    Ascension,
    /// A meteor's impact (`size` is how far its blast reached).
    Impact,
    /// A chunk of land landing (`size` is its radius).
    Landfall,
    /// Manna falling (`size` is how wide).
    Manna,
}

impl Kind {
    fn length(self) -> f32 {
        match self {
            Kind::Blessing => 4.5,
            Kind::Smite => 6.0,
            Kind::Ascension => 3.5,
            Kind::Impact => 10.0,
            Kind::Landfall => 4.0,
            Kind::Manna => 4.0,
        }
    }
}

/// A bit of a whirlwind's funnel: dust (or a scrap of debris) circling its axis and rising.
struct Swirl {
    /// The whirlwind it belongs to (its seed), where that is and how strong: still where it was
    /// when it's over, for its last dust to fall back.
    whirl: u32,
    axis: [f32; 2],
    strength: f32,
    angle: f32,
    height: f32,
    /// Its distance from the axis, relative to the funnel's width at its height.
    out: f32,
    rise: f32,
    age: f32,
    life: f32,
    size: f32,
    seed: f32,
    look: Look,
    color: Vec4,
}

/// How wide a whirlwind's funnel is at a height, m: narrow at the ground, opening upward.
fn funnel(height: f32) -> f32 {
    1.2 + 0.22 * height
}

/// Seconds a meteor takes to come down.
const FALL: f32 = 1.8;

/// Seconds a chunk of land takes to come down, and how long it still shows where it fell, while the
/// ground rises to take its place under the dust.
const LAND_FALL: f32 = 2.4;
const LAND_LINGER: f32 = 0.25;

/// A meteor, or a chunk of land (with its mesh), on its way down.
struct Flight {
    from: Vec3,
    to: Vec3,
    t0: f64,
    /// A meteor's glow (a chunk of land has none).
    light: Option<Entity>,
    chunk: Option<Entity>,
    /// Whether the sim has been told it landed, and when it showed that it had: a slow world takes
    /// a while, and nothing may be missing meanwhile.
    landed: bool,
    hit: Option<f64>,
}

/// The longest a flight that has landed waits for the sim to show it, s; and how long a meteor's
/// streak takes to die out in the sky.
const LAND_WAIT: f32 = 2.0;
const STREAK: f32 = 0.35;

impl Flight {
    fn length(&self) -> f32 {
        if self.chunk.is_some() { LAND_FALL } else { FALL }
    }

    /// Where it is, `u` (0..1) of its way down: faster as it falls.
    fn at(&self, u: f32) -> Vec3 {
        self.from.lerp(self.to, u.powf(1.3))
    }
}

struct Miracle {
    kind: Kind,
    subject: u64,
    /// Where it is (it follows the creature while the creature lives).
    at: Vec3,
    /// The creature's size (its bounding radius), m.
    size: f32,
    /// Wall time it began.
    t0: f64,
    /// Sparks owed to the emitters (fractions carried over between frames).
    owed: [f32; 3],
    /// Whether its opening burst has gone off.
    burst: bool,
    /// Its light (a landfall gives none).
    light: Option<Entity>,
    /// The light its fire throws on the smoke around it, and how far that reaches, m.
    glow: Vec3,
    reach: f32,
    /// A smite's lightning: the bolt from the ground up, then its branches.
    bolt: Vec<Vec<Vec3>>,
}

/// Something in the air, or a flame. The colors are linear, with alpha.
#[derive(Clone, Copy)]
struct Spark {
    look: Look,
    pos: Vec3,
    vel: Vec3,
    /// Upward acceleration (negative falls).
    lift: f32,
    /// Fraction of velocity kept per second.
    drag: f32,
    age: f32,
    life: f32,
    size: [f32; 2],
    color: [Vec4; 2],
    /// Smoke's fire: how hot it is at birth (1 is flame), and the seconds it takes to cool.
    heat: f32,
    cool: f32,
    /// How long a streak it draws, in seconds of its flight.
    trail: f32,
    /// Smoke it gives off on its way, puffs a second.
    sheds: f32,
    seed: f32,
}

/// The defaults of each kind of sprite.
const LIGHT: Spark = Spark {
    look: Look::Glow,
    pos: Vec3::ZERO,
    vel: Vec3::ZERO,
    lift: 0.0,
    drag: 1.0,
    age: 0.0,
    life: 1.0,
    size: [0.1, 0.05],
    color: [Vec4::ONE, Vec4::ZERO],
    heat: 0.0,
    cool: 1.0,
    trail: 0.0,
    sheds: 0.0,
    seed: 0.0,
};
const FLAME: Spark = Spark { look: Look::Flame, lift: 1.5, drag: 0.8, color: [Vec4::ONE, Vec4::new(0.9, 0.8, 0.7, 0.5)], ..LIGHT };
const SMOKE: Spark = Spark { look: Look::Smoke, lift: 0.3, drag: 0.5, ..LIGHT };
const ROCK: Spark = Spark { look: Look::Rock, lift: -9.8, drag: 0.9, color: [EARTH, EARTH], ..LIGHT };
const DROP: Spark = Spark { look: Look::Drop, lift: -9.8, drag: 0.9, ..LIGHT };

const EARTH: Vec4 = Vec4::new(0.14, 0.1, 0.07, 1.0);

/// Smoke or dust of one color, as thick as `alpha` at first.
fn haze(r: f32, g: f32, b: f32, alpha: f32) -> [Vec4; 2] {
    [Vec4::new(r, g, b, alpha), Vec4::new(r * 1.15, g * 1.15, b * 1.15, 0.0)]
}

/// Dust off the ground.
fn dust(alpha: f32) -> [Vec4; 2] {
    haze(0.36, 0.295, 0.21, alpha)
}

/// A light's color fading to another as it dies.
fn embers(a: [f32; 3], b: [f32; 3]) -> [Vec4; 2] {
    [Vec3::from_array(a).extend(1.0), Vec3::from_array(b).extend(0.0)]
}

#[derive(Resource)]
struct Miracles {
    epoch: u64,
    last_seq: u64,
    miracles: Vec<Miracle>,
    flights: Vec<Flight>,
    swirls: Vec<Swirl>,
    /// Funnel bits owed to each whirlwind (by seed), carried between frames.
    swirl_owed: std::collections::HashMap<u32, f32>,
    /// Everything in the air.
    sparks: Vec<Spark>,
    rng: u64,
    mesh: Handle<Mesh>,
    material: Handle<MiracleMaterial>,
    /// A chunk of land: earth below, grass on top.
    chunk: (Handle<Mesh>, Handle<StandardMaterial>),
    /// Bubbles owed to the springs, carried between frames.
    spring_owed: f32,
    /// The tsunami's wall of water (shaped as it comes up; moved, turned and scaled each frame).
    wave: Option<Entity>,
    wave_look: Handle<MiracleMaterial>,
    /// The totems standing, and those going down.
    totems: Vec<Totem>,
    /// Pole and its paint, then a head and its glow for each kind (love, war, fear).
    totem_look: (Handle<Mesh>, Handle<StandardMaterial>, [(Handle<Mesh>, Handle<StandardMaterial>); 3]),
}

/// A totem's glow: love pink, war red, fear violet.
fn totem_color(kind: TotemKind) -> Vec3 {
    match kind {
        TotemKind::Love => Vec3::new(1.0, 0.35, 0.65),
        TotemKind::War => Vec3::new(1.0, 0.2, 0.08),
        TotemKind::Fear => Vec3::new(0.55, 0.25, 1.0),
    }
}

impl Miracles {
    fn rand(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 40) as f32 / (1u64 << 24) as f32
    }

    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.rand()
    }

    /// How many to give off this frame at `rate` a second: on average the rate, whatever the
    /// frame rate.
    fn count(&mut self, rate: f32, dt: f32) -> usize {
        (rate * dt + self.rand()).floor() as usize
    }

    /// Drops everything under way (the world was replaced): the totems and the wave go too, and
    /// come back from the new world's snapshot if it has them.
    fn clear(&mut self, commands: &mut Commands) {
        for f in self.flights.drain(..) {
            for e in f.light.into_iter().chain(f.chunk) {
                commands.entity(e).despawn();
            }
        }
        for m in self.miracles.drain(..) {
            if let Some(e) = m.light {
                commands.entity(e).despawn();
            }
        }
        for t in self.totems.drain(..) {
            for e in t.ents {
                commands.entity(e).despawn();
            }
        }
        if let Some(e) = self.wave.take() {
            commands.entity(e).despawn();
        }
        self.sparks.clear();
        self.swirls.clear();
        self.swirl_owed.clear();
        self.spring_owed = 0.0;
    }

    /// A random point in a disc of radius `r` around `at`.
    fn around(&mut self, at: Vec3, r: f32) -> Vec3 {
        let a = self.range(0.0, std::f32::consts::TAU);
        let d = r * self.rand().sqrt();
        at + Vec3::new(a.cos() * d, 0.0, a.sin() * d)
    }

    fn spark(&mut self, s: Spark) {
        if self.sparks.len() < MAX_SPARKS {
            let seed = self.rand();
            self.sparks.push(Spark { seed, ..s });
        }
    }

    /// Where a random way along the ground points.
    fn outward(&mut self) -> Vec3 {
        let a = self.range(0.0, std::f32::consts::TAU);
        Vec3::new(a.cos(), 0.0, a.sin())
    }

    /// A bolt of lightning onto `foot` out of the sky, with branches: each a jagged line, starting
    /// at the ground (or where it forks) with bends the finer the lower they are, so it holds up
    /// from close by as well as from across the island.
    fn bolt(&mut self, foot: Vec3) -> Vec<Vec<Vec3>> {
        let top = foot + Vec3::new(self.range(-60.0, 60.0), 500.0, self.range(-60.0, 60.0));
        let mut main = vec![foot];
        self.jag(foot, top, foot, &mut main);
        let mut all = vec![main];
        for k in 0..7 {
            let main = &all[0];
            let height = 7.0 * 1.75f32.powi(k);
            let i = main.iter().position(|p| p.y - foot.y > height).unwrap_or(main.len() - 1);
            let from = main[i];
            let away = self.outward() * self.range(0.4, 1.0) * height * 0.7;
            let to = from + away - Vec3::Y * height * self.range(0.3, 0.65);
            let mut branch = vec![from];
            self.jag(from, to, foot, &mut branch);
            all.push(branch);
        }
        all
    }

    /// Adds the way from `a` to `b`, bent and bent again.
    fn jag(&mut self, a: Vec3, b: Vec3, foot: Vec3, out: &mut Vec<Vec3>) {
        let long = a.distance(b);
        let mid = (a + b) * 0.5;
        if long < 0.35 + 0.09 * mid.distance(foot) {
            out.push(b);
            return;
        }
        let bend = Vec3::new(self.range(-1.0, 1.0), self.range(-0.5, 0.5), self.range(-1.0, 1.0)) * long * 0.17;
        self.jag(a, mid + bend, foot, out);
        self.jag(mid + bend, b, foot, out);
    }

    /// A random direction, at least `min_up` upward (0 level, 1 straight up).
    fn direction(&mut self, min_up: f32) -> Vec3 {
        let a = self.range(0.0, std::f32::consts::TAU);
        let y = self.range(min_up, 1.0);
        let r = (1.0 - y * y).max(0.0).sqrt();
        Vec3::new(a.cos() * r, y, a.sin() * r)
    }
}

#[derive(Component)]
struct MiracleMesh;

/// How long the wall of water is across its front, m, in a world of this size: more than its
/// diagonal, as it runs right across the island.
fn wave_span(world: f32) -> f32 {
    (world * 1.7).max(420.0)
}

/// The tsunami's water as a sheet, in its own frame: x along its crest, z the way it travels
/// (0 at the crest), y its height at full strength; its normals hold only its slope. Close rows on
/// the face, ever wider ones over the flood behind.
fn wave_mesh(span: f32) -> Mesh {
    use evolve_sim::acts::{TSUNAMI_BACK, TSUNAMI_HEIGHT, tsunami_profile};
    let cols = (span / 2.4).min(1200.0) as usize;
    let behind = (0..=22).map(|k| -TSUNAMI_BACK * (1.0 - k as f32 / 22.0).powf(2.4));
    let rows: Vec<f32> = behind.chain((1..=12).map(|k| k as f32 * 0.5)).collect();
    let mut buf = Buf::default();
    for &q in &rows {
        let slope = TSUNAMI_HEIGHT * (tsunami_profile((q + 0.4).min(6.0)) - tsunami_profile(q - 0.4)) / 0.8;
        for i in 0..=cols {
            let x = (i as f32 / cols as f32 - 0.5) * span;
            buf.vertex(Vec3::new(x, TSUNAMI_HEIGHT * tsunami_profile(q), q), Vec4::splat(span * 0.5), [x, q], [Look::Wave as i32 as f32, 0.0, 0.0, 0.0], Vec3::X * slope);
        }
    }
    buf.grid(0, rows.len() as u32, cols as u32 + 1);
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    buf.write(&mut mesh);
    mesh
}

/// A clod of earth torn out of the ground, as wide as 1 and lying at its middle: a rough cone of
/// soil and rock below, a grassy top.
fn chunk_mesh() -> Mesh {
    let mut mesh = Sphere::new(1.0).mesh().ico(5).expect("a small icosphere");
    let lump = |p: Vec3| {
        let wave = |f: f32, o: f32| ((p.x * f + o).sin() + (p.y * f * 1.3 + o * 2.0).sin() + (p.z * f * 0.9 + o * 3.0).sin()) / 3.0;
        wave(3.1, 1.0) * 0.5 + wave(7.3, 4.0) * 0.3 + wave(15.0, 2.0) * 0.2
    };
    let mut colors: Vec<[f32; 4]> = Vec::new();
    if let Some(VertexAttributeValues::Float32x3(at)) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION) {
        for p in at.iter_mut() {
            let v = Vec3::from_array(*p);
            let n = lump(v);
            let top = v.y > 0.12;
            let flat = if top { Vec3::new(v.x, 0.14 + 0.05 * n + 0.03 * v.y, v.z) } else { v };
            // Narrowing to a ragged root below.
            let deep = (-v.y).max(0.0);
            let wide = if top { 1.0 + 0.05 * n } else { (1.0 - 0.45 * deep) * (1.0 + 0.22 * n) };
            *p = [flat.x * wide, flat.y * if top { 1.0 } else { 1.0 + 0.35 * n }, flat.z * wide];
            let layers = 0.75 + 0.35 * (v.y * 14.0 + n * 3.0).sin().abs();
            let c = if top {
                Vec3::new(0.075, 0.15, 0.035) * (1.0 + 0.5 * n)
            } else if v.y > 0.0 {
                Vec3::new(0.055, 0.036, 0.02)
            } else {
                Vec3::new(0.16, 0.115, 0.075) * layers
            };
            colors.push(c.extend(1.0).to_array());
        }
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.compute_smooth_normals();
    mesh
}

/// How tall a totem's pole is, and where the middle of its head is, m.
const POLE: f32 = 4.0;
const HEAD: f32 = 4.65;

/// Seconds a totem takes to rise out of the ground.
const RAISE: f32 = 1.1;

/// Seconds a totem taken down takes to go.
const RAZE: f32 = 1.3;

/// A totem's light at its full.
const TOTEM_LIGHT: f32 = 250_000.0;

struct Totem {
    pos: Vec3,
    kind: TotemKind,
    /// Its pole, head and light.
    ents: [Entity; 3],
    /// When it came up, and when it was taken down.
    born: f64,
    razed: Option<f64>,
}

impl Totem {
    /// How far it is in the ground, m, and how bright it glows (0..1).
    fn state(&self, now: f64) -> (f32, f32) {
        let all = HEAD + 1.4;
        let left = 1.0 - (since(now, self.born) / RAISE).clamp(0.0, 1.0);
        let gone = self.razed.map_or(0.0, |t| (since(now, t) / RAZE).clamp(0.0, 1.0));
        // It gives way, then drops; its light goes out first.
        let sunk = (all * left * left).max(all * gone * gone);
        (sunk, (1.0 - left) * (1.0 - (gone / 0.7).min(1.0)))
    }
}

/// Seconds from one time of the app's clock to another. (The clock itself in f32 goes in steps you can
/// see after a day.)
fn since(now: f64, then: f64) -> f32 {
    (now - then) as f32
}

/// What swaying and flickering go by: starts over where every whole number of tenths of a radian a
/// second comes round.
fn sway(now: f64) -> f32 {
    (now % (20.0 * std::f64::consts::PI)) as f32
}

/// A totem's pole, its foot at 0 (and some more below, for slopes): three faces carved one above
/// the other, looking both ways, their brows, eyes and mouths painted.
fn totem_pole() -> Mesh {
    use std::f32::consts::{FRAC_PI_2, PI, TAU};
    const AROUND: u32 = 40;
    const ROWS: u32 = 96;
    let bump = |x: f32, at: f32, wide: f32| (-((x - at) / wide).powi(2)).exp();
    let (mut at, mut colors, mut indices) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..=ROWS {
        let y = -0.8 + (POLE + 0.8) * r as f32 / ROWS as f32;
        let tier = (y * 3.0 / POLE).clamp(0.0, 2.999);
        let v = if y < 0.0 { 0.0 } else { tier.fract() };
        let paint = [Vec3::new(0.42, 0.09, 0.04), Vec3::new(0.05, 0.22, 0.24), Vec3::new(0.5, 0.29, 0.05)][tier as usize];
        for i in 0..=AROUND {
            let a = i as f32 / AROUND as f32 * TAU;
            // How far round from the middle of the nearer face.
            let f = (a + FRAC_PI_2).rem_euclid(PI) - FRAC_PI_2;
            let side = f.abs();
            let brow = bump(v, 0.8, 0.07) * bump(side, 0.35, 0.55);
            let nose = bump(side, 0.0, 0.2) * bump(v, 0.52, 0.14);
            let eye = bump(side, 0.52, 0.2) * bump(v, 0.64, 0.075);
            let mouth = bump(side, 0.0, 0.6) * bump(v, 0.24, 0.06);
            let groove = bump(v, 0.0, 0.035) + bump(v, 1.0, 0.035);
            let wide = 0.36 - 0.02 * y + 0.12 * brow + 0.15 * nose - 0.05 * eye - 0.09 * mouth - 0.07 * groove;
            at.push([a.sin() * wide, y, a.cos() * wide]);
            let grain = 0.85 + 0.15 * (a * 9.0 + (y * 2.0).sin()).sin();
            let mut c = Vec3::new(0.2, 0.115, 0.06) * grain;
            c = c.lerp(paint, (brow * 1.6).min(1.0) * 0.9);
            c = c.lerp(Vec3::new(0.62, 0.56, 0.44), ((eye - 0.35) * 4.0).clamp(0.0, 1.0));
            c = c.lerp(Vec3::splat(0.012), ((eye - 0.86) * 12.0).clamp(0.0, 1.0));
            c = c.lerp(Vec3::new(0.05, 0.012, 0.01), ((mouth - 0.4) * 4.0).clamp(0.0, 1.0));
            c *= 1.0 - 0.6 * groove.min(1.0);
            colors.push(c.extend(1.0).to_array());
            if r < ROWS && i < AROUND {
                let k = r * (AROUND + 1) + i;
                let up = k + AROUND + 1;
                indices.extend_from_slice(&[k, k + 1, up, k + 1, up + 1, up]);
            }
        }
    }
    // A lid on top.
    let rim = ROWS * (AROUND + 1);
    let mid = at.len() as u32;
    at.push([0.0, POLE, 0.0]);
    colors.push([0.2, 0.115, 0.06, 1.0]);
    for i in 0..AROUND {
        indices.extend_from_slice(&[rim + i, rim + i + 1, mid]);
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, at);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));
    mesh.compute_smooth_normals();
    mesh
}

/// What a totem bears on top, told apart by shape as well as color: a heart, a spiked ball, or a
/// crooked wisp.
fn totem_head(kind: TotemKind) -> Mesh {
    let mut mesh = Sphere::new(1.0).mesh().ico(12).expect("a small icosphere");
    let gold = 1.618_034;
    if let Some(VertexAttributeValues::Float32x3(at)) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION) {
        for p in at.iter_mut() {
            let v = Vec3::from_array(*p);
            let out = match kind {
                TotemKind::Love => Vec3::new(v.x * 0.62, (v.y + 0.75 * v.x.abs().powf(0.67) - 0.2) * 0.55, v.z * 0.34),
                TotemKind::War => {
                    // A spike toward each corner of an icosahedron.
                    let q = v.abs();
                    let near = [Vec3::new(0.0, 1.0, gold), Vec3::new(1.0, gold, 0.0), Vec3::new(gold, 0.0, 1.0)]
                        .map(|c| q.dot(c.normalize()))
                        .into_iter()
                        .fold(0.0, f32::max);
                    v * (0.36 + 0.5 * near.powi(40))
                }
                TotemKind::Fear => {
                    let up = v.y.max(0.0);
                    let thin = 1.0 - 0.85 * up * up;
                    Vec3::new(v.x * thin * 0.45 + 0.22 * (up * 4.5).sin() * up, v.y * 0.45 + up * up * 0.55, v.z * thin * 0.45)
                }
            };
            *p = out.to_array();
        }
    }
    mesh.compute_smooth_normals();
    mesh
}

/// Soft noise that tiles: a few layers of smoothed random dots, stretched to use the whole range.
fn noise_image() -> Image {
    const N: usize = 128;
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut sum = vec![0.0f32; N * N];
    for (cells, weight) in [(8usize, 1.0f32), (16, 0.55), (32, 0.3), (64, 0.15)] {
        let dots: Vec<f32> = (0..cells * cells)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng >> 40) as f32 / (1u64 << 24) as f32
            })
            .collect();
        for y in 0..N {
            for x in 0..N {
                let (u, v) = (x as f32 / N as f32 * cells as f32, y as f32 / N as f32 * cells as f32);
                let (i, j) = (u as usize, v as usize);
                let ease = |t: f32| t * t * (3.0 - 2.0 * t);
                let (fx, fy) = (ease(u.fract()), ease(v.fract()));
                let at = |i: usize, j: usize| dots[(j % cells) * cells + i % cells];
                let top = at(i, j) + (at(i + 1, j) - at(i, j)) * fx;
                let low = at(i, j + 1) + (at(i + 1, j + 1) - at(i, j + 1)) * fx;
                sum[y * N + x] += (top + (low - top) * fy) * weight;
            }
        }
    }
    let (lo, hi) = sum.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let data = sum.iter().map(|v| ((v - lo) / (hi - lo) * 255.0) as u8).collect();
    let mut image = Image::new(
        Extent3d { width: N as u32, height: N as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::R8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        ..ImageSamplerDescriptor::linear()
    });
    image
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut miracle_materials: ResMut<Assets<MiracleMaterial>>,
    mut images: ResMut<Assets<Image>>,
    gpu: Res<EnvGpu>,
    heights: Res<Heights>,
) {
    let look = MiracleMaterial { env: gpu.buffer.clone(), heights: heights.buffer.clone(), noise: images.add(noise_image()), over: 3000.0 };
    let wave_look = miracle_materials.add(MiracleMaterial { over: 1000.0, ..look.clone() });
    let material = miracle_materials.add(look);
    let mesh = meshes.add(Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default()));
    commands.spawn((
        Mesh3d(mesh.clone()),
        MeshMaterial3d(material.clone()),
        Transform::default(),
        Visibility::Hidden,
        NoFrustumCulling,
        NotShadowCaster,
        NotShadowReceiver,
        MiracleMesh,
    ));
    let chunk = (
        meshes.add(chunk_mesh()),
        materials.add(StandardMaterial { base_color: Color::WHITE, perceptual_roughness: 1.0, reflectance: 0.1, ..default() }),
    );
    let wood = materials.add(StandardMaterial { base_color: Color::WHITE, perceptual_roughness: 0.9, reflectance: 0.2, ..default() });
    let heads = [TotemKind::Love, TotemKind::War, TotemKind::Fear].map(|k| {
        let c = totem_color(k);
        let glow = materials.add(StandardMaterial {
            base_color: Color::srgb(c.x * 0.5, c.y * 0.5, c.z * 0.5),
            // Not so bright that its shape is lost.
            emissive: LinearRgba::rgb(c.x * 1.1, c.y * 1.1, c.z * 1.1),
            ..default()
        });
        (meshes.add(totem_head(k)), glow)
    });
    let totem_look = (meshes.add(totem_pole()), wood, heads);
    commands.insert_resource(Miracles {
        wave: None,
        wave_look,
        totems: Vec::new(),
        totem_look,
        chunk,
        spring_owed: 0.0,
        epoch: u64::MAX,
        last_seq: 0,
        miracles: Vec::new(),
        flights: Vec::new(),
        swirls: Vec::new(),
        swirl_owed: Default::default(),
        sparks: Vec::new(),
        rng: 0x2545_F491_4F6C_DD1D,
        mesh,
        material,
    });
}

/// The heights buffer is a new one when the terrain changes size.
fn follow_heights(heights: Res<Heights>, st: Res<Miracles>, mut materials: ResMut<Assets<MiracleMaterial>>) {
    if !heights.is_changed() {
        return;
    }
    for h in [&st.material, &st.wave_look] {
        if let Some(m) = materials.get_mut(h) {
            m.heights = heights.buffer.clone();
        }
    }
}

/// Starts a miracle for each new act of god in the snapshot.
#[allow(clippy::too_many_arguments)]
fn watch(
    mut commands: Commands,
    snap: Res<Snap>,
    time: Res<Time>,
    mut st: ResMut<Miracles>,
    mut lightning: MessageWriter<CallLightning>,
    mut sounds: MessageWriter<PlaySound>,
    mut tools: ResMut<ToolState>,
    mut cam: ResMut<OrbitCam>,
    eye: Single<&Transform, CameraView>,
    link: Res<SimLink>,
) {
    let snap = &*snap.0;
    let st = &mut *st;
    // A new world (or one loaded): what was under way in the old one is gone.
    let fresh = snap.world_epoch != st.epoch;
    if fresh {
        st.epoch = snap.world_epoch;
        st.last_seq = snap.highlights.last().map(|h| h.seq).unwrap_or(0);
        st.clear(&mut commands);
    }
    // An earthquake: the crack runs across the view through where it was called, jagged.
    if let Some((Tool::Quake, at)) = tools.summon {
        tools.summon = None;
        let fwd = eye.forward().as_vec3();
        let across = Vec3::new(-fwd.z, 0.0, fwd.x).normalize_or(Vec3::X);
        let along = Vec3::new(across.z, 0.0, -across.x);
        let tilt = Quat::from_rotation_y(st.range(-0.4, 0.4));
        let (across, along) = (tilt * across, tilt * along);
        let mut path = Vec::new();
        for k in -6..=6 {
            let p = at + across * (k as f32 * 4.5) + along * if k == 0 { 0.0 } else { st.range(-2.2, 2.2) };
            path.push([p.x, p.z]);
        }
        link.cmd(evolve_sim::Command::Earthquake { path: path.clone() });
        sounds.write(PlaySound { sfx: Sfx::Rumble, at, gain: 1.0, floor: 0.4 });
        let d = eye.translation.distance(at);
        cam.shake = cam.shake.max(2.0 * (1.0 - d / 250.0).clamp(0.0, 1.0));
        // Dust bursting out of the crack, and earth thrown up along it.
        for w in path.windows(2) {
            let (a, b) = (Vec3::new(w[0][0], 0.0, w[0][1]), Vec3::new(w[1][0], 0.0, w[1][1]));
            for _ in 0..11 {
                let p = a.lerp(b, st.rand());
                let ground = snap.terrain.height_at(p.x, p.z);
                let size = st.range(0.7, 1.3);
                let spark = Spark {
                    pos: Vec3::new(p.x, ground + 0.1, p.z),
                    vel: Vec3::new(st.range(-0.8, 0.8), st.range(1.0, 5.0), st.range(-0.8, 0.8)),
                    drag: 0.3,
                    life: st.range(2.0, 5.0),
                    size: [size, size * 3.2],
                    color: dust(0.7),
                    ..SMOKE
                };
                st.spark(spark);
            }
            for _ in 0..7 {
                let p = a.lerp(b, st.rand());
                let ground = snap.terrain.height_at(p.x, p.z);
                let size = st.range(0.1, 0.28);
                let spark = Spark {
                    pos: Vec3::new(p.x, ground + 0.2, p.z),
                    vel: st.direction(0.5) * st.range(3.0, 8.0),
                    life: st.range(1.2, 2.4),
                    size: [size, size],
                    ..ROCK
                };
                st.spark(spark);
            }
        }
    }
    // A tsunami: the wave rolls in from the sea beyond the spot, the ground roars.
    if let Some((Tool::Tsunami, at)) = tools.summon {
        tools.summon = None;
        let toward = eye.forward().as_vec3();
        link.cmd(evolve_sim::Command::Tsunami { at: at.to_array(), toward: toward.to_array() });
        sounds.write(PlaySound { sfx: Sfx::Rumble, at, gain: 1.0, floor: 0.5 });
    }
    // A chunk of land: it falls from high above, tumbling, straight down onto the spot.
    if let Some((Tool::Landfall, to)) = tools.summon {
        tools.summon = None;
        let from = to + Vec3::new(st.range(-30.0, 30.0), 380.0, st.range(-30.0, 30.0));
        let (mesh, material) = st.chunk.clone();
        let chunk = commands
            .spawn((
                Mesh3d(mesh),
                MeshMaterial3d(material),
                Transform::from_translation(from).with_scale(Vec3::new(1.0, 0.75, 1.0) * evolve_sim::acts::LANDFALL_RADIUS),
            ))
            .id();
        st.flights.push(Flight { from, to, t0: time.elapsed_secs_f64(), light: None, chunk: Some(chunk), landed: false, hit: None });
        sounds.write(PlaySound { sfx: Sfx::Whoosh, at: to, gain: 0.8, floor: 0.3 });
    }
    // A meteor called down: it comes in from beyond where it will land, as seen from the camera,
    // so it streaks down across the sky in view.
    if let Some((Tool::Meteor, to)) = tools.summon.take() {
        let away = Vec3::new(to.x - eye.translation.x, 0.0, to.z - eye.translation.z).normalize_or(Vec3::X);
        let dir = Quat::from_rotation_y(st.range(-0.6, 0.6)) * away;
        let from = to + (dir * 1.3 + Vec3::Y).normalize() * 420.0;
        let light = commands
            .spawn((
                PointLight { color: Color::srgb(1.0, 0.6, 0.3), intensity: 0.0, range: 80.0, shadows_enabled: false, ..default() },
                Transform::from_translation(from),
            ))
            .id();
        st.flights.push(Flight { from, to, t0: time.elapsed_secs_f64(), light: Some(light), chunk: None, landed: false, hit: None });
        sounds.write(PlaySound { sfx: Sfx::Whoosh, at: to, gain: 1.0, floor: 0.35 });
    }
    if fresh {
        return;
    }
    let now = time.elapsed_secs_f64();
    for h in snap.highlights.iter() {
        if h.seq <= st.last_seq {
            continue;
        }
        st.last_seq = h.seq;
        let kind = match h.kind {
            HighlightKind::Blessing => Kind::Blessing,
            HighlightKind::Smite => Kind::Smite,
            HighlightKind::Ascension => Kind::Ascension,
            HighlightKind::Meteor => Kind::Impact,
            HighlightKind::Landfall => Kind::Landfall,
            HighlightKind::Manna => Kind::Manna,
            _ => continue,
        };
        let at = Vec3::from_array(h.pos);
        let falls = |f: &&mut Flight| f.landed && f.hit.is_none() && f.chunk.is_some() == (kind == Kind::Landfall);
        if matches!(kind, Kind::Impact | Kind::Landfall)
            && let Some(f) = st.flights.iter_mut().find(falls)
        {
            f.hit = Some(now);
        }
        if kind == Kind::Smite {
            lightning.write(CallLightning { at });
        }
        let bolt = if kind == Kind::Smite { st.bolt(at) } else { Vec::new() };
        if matches!(kind, Kind::Impact | Kind::Landfall) {
            // The ground jolts the eye, less the farther it is.
            let d = eye.translation.distance(at);
            cam.shake = cam.shake.max(2.5 * (1.0 - d / 300.0).clamp(0.0, 1.0));
        }
        let light = (kind != Kind::Landfall).then(|| {
            commands
                .spawn((
                    PointLight { intensity: 0.0, range: if kind == Kind::Impact { 120.0 } else { 30.0 }, shadows_enabled: false, ..default() },
                    Transform::from_translation(at + Vec3::Y),
                ))
                .id()
        });
        st.miracles.push(Miracle { kind, subject: h.subject, at, size: h.strength.max(0.3), t0: now, owed: [0.0; 3], burst: false, light, glow: Vec3::ZERO, reach: 1.0, bolt });
    }
}

/// `--miracle`: works one on the selected creature a set number of frames before the screenshot
/// (a meteor lands 8 m from it).
fn scripted(
    args: Res<crate::Args>,
    frames: Res<bevy::diagnostic::FrameCount>,
    snap: Res<Snap>,
    link: Res<crate::SimLink>,
    mut tools: ResMut<ToolState>,
    cam: Res<OrbitCam>,
    mut done: Local<bool>,
) {
    let Some((kind, lead)) = &args.miracle else {
        return;
    };
    if *done || frames.0 + lead < args.frames {
        return;
    }
    // Whatever is nearest the middle of the view, if the one selected has died meanwhile (late, if
    // a slow machine has no creatures yet).
    let off = |c: &evolve_sim::snapshot::CreatureView| c.parts.first().map_or(f32::MAX, |p| Vec3::from_array(p.pos).distance(cam.focus));
    let nearest = || snap.0.creatures.iter().min_by(|a, b| off(a).total_cmp(&off(b))).map(|c| c.id);
    let Some(id) = snap.0.selected.as_ref().map(|c| c.id).or_else(nearest) else {
        return;
    };
    *done = true;
    let near = |dx: f32| {
        snap.0.creatures.iter().find(|c| c.id == id).and_then(|c| c.parts.first()).map(|p| {
            let at = Vec3::from_array(p.pos) + Vec3::new(dx, 0.0, 0.0);
            Vec3::new(at.x, snap.0.terrain.height_at(at.x, at.z), at.z)
        })
    };
    match kind.as_str() {
        "quake" => tools.summon = near(5.0).map(|at| (Tool::Quake, at)),
        "land" => tools.summon = near(14.0).map(|at| (Tool::Landfall, at)),
        "spring" => {
            if let Some(at) = near(4.0) {
                link.cmd(evolve_sim::Command::Spring { at: at.to_array() });
            }
        }
        "tsunami" => tools.summon = near(0.0).map(|at| (Tool::Tsunami, at)),
        "manna" => {
            if let Some(at) = near(5.0) {
                link.cmd(evolve_sim::Command::Manna { at: at.to_array() });
            }
        }
        "love" | "war" | "fear" => {
            let totem = match kind.as_str() {
                "love" => TotemKind::Love,
                "war" => TotemKind::War,
                _ => TotemKind::Fear,
            };
            if let Some(at) = near(4.0) {
                link.cmd(evolve_sim::Command::Totem { at: at.to_array(), kind: totem });
            }
        }
        _ => {}
    }
    if matches!(kind.as_str(), "quake" | "land" | "spring" | "manna" | "love" | "war" | "fear" | "tsunami") {
        return;
    }
    if kind == "whirl" {
        if let Some(c) = snap.0.creatures.iter().find(|c| c.id == id)
            && let Some(p) = c.parts.first()
        {
            link.cmd(evolve_sim::Command::Whirlwind { at: (Vec3::from_array(p.pos) + Vec3::new(3.0, 0.0, 0.0)).to_array() });
        }
        return;
    }
    if kind == "meteor" {
        if let Some(c) = snap.0.creatures.iter().find(|c| c.id == id)
            && let Some(p) = c.parts.first()
        {
            let at = Vec3::from_array(p.pos) + Vec3::new(8.0, 0.0, 0.0);
            let ground = snap.0.terrain.height_at(at.x, at.z);
            tools.summon = Some((Tool::Meteor, Vec3::new(at.x, ground, at.z)));
        }
        return;
    }
    link.cmd(match kind.as_str() {
        "smite" => evolve_sim::Command::KillCreature(id),
        "take" => evolve_sim::Command::RemoveCreature(id),
        _ => evolve_sim::Command::FeedCreature(id),
    });
}

/// Night cools and greys the whole picture (see env.rs); a miracle keeps its own colors, so they
/// are warmed and saturated by about as much (roughly: the grading is applied after tonemapping).
fn ungrade(c: Vec3, g: &ColorGradingGlobal) -> Vec3 {
    let c = c * Vec3::new(1.0 - 2.5 * g.temperature, 1.0, 1.0 + 2.5 * g.temperature);
    let luma = c.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    (Vec3::splat(luma) + (c - luma) / g.post_saturation.clamp(0.5, 1.0)).max(Vec3::ZERO)
}

/// Rises over `rise` seconds, holds, and fades out over the last `fade` seconds of `length`,
/// starting and stopping gently.
fn envelope(age: f32, rise: f32, fade: f32, length: f32) -> f32 {
    let up = (age / rise.max(1e-3)).clamp(0.0, 1.0);
    let down = ((length - age) / fade.max(1e-3)).clamp(0.0, 1.0);
    let e = up.min(down);
    e * e * (3.0 - 2.0 * e)
}

/// A fire's unsteady light.
fn flicker(age: f32) -> f32 {
    0.75 + 0.25 * (age * 23.0).sin() * (age * 7.3 + 1.0).sin()
}

/// Moves the miracles with their creatures, gives off sparks, ages the sparks and sets the lights.
#[allow(clippy::too_many_arguments)]
fn animate(
    mut commands: Commands,
    snap: Res<Snap>,
    time: Res<Time>,
    link: Res<SimLink>,
    env: Res<Env>,
    mut st: ResMut<Miracles>,
    mut lights: Query<(&mut PointLight, &mut Transform)>,
    mut chunks: Query<&mut Transform, Without<PointLight>>,
    grading: Single<&ColorGrading, With<MainCamera>>,
    mut cam: ResMut<OrbitCam>,
    playback: Res<Playback>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let snap = &*snap.0;
    let st = &mut *st;
    let now = time.elapsed_secs_f64();
    let dt = time.delta_secs().min(0.1);
    // Meteors coming down, trailing fire and smoke; on arrival the sim does the rest.
    let mut flights = std::mem::take(&mut st.flights);
    flights.retain_mut(|f| {
        let u = (since(now, f.t0) / f.length()).clamp(0.0, 1.0);
        if u >= 1.0 {
            if !std::mem::replace(&mut f.landed, true) {
                link.cmd(match f.chunk {
                    Some(_) => evolve_sim::Command::Landfall { at: f.to.to_array() },
                    None => evolve_sim::Command::Meteor { at: f.to.to_array() },
                });
            }
            // It lies there until the sim has seen to it: the ground comes up in a chunk's place, and
            // a meteor's streak dies out.
            let linger = if f.chunk.is_some() { LAND_LINGER } else { STREAK };
            if f.hit.map_or(since(now, f.t0) < f.length() + LAND_WAIT, |t| since(now, t) < linger) {
                if let Some(Ok((mut light, _))) = f.light.map(|e| lights.get_mut(e))
                    && f.hit.is_some()
                {
                    // (The impact's own light takes over.)
                    light.intensity = 0.0;
                }
                return true;
            }
            for e in f.light.into_iter().chain(f.chunk) {
                commands.entity(e).despawn();
            }
            return false;
        }
        let pos = f.at(u);
        let back = (f.from - f.to).normalize();
        // How far it has come since the last frame: what it trails is spread over all of that.
        let step = f.from.distance(f.to) * dt / f.length() * 1.3;
        if let Some(chunk) = f.chunk {
            // A tumbling clod of earth trailing dust and crumbs.
            let r = evolve_sim::acts::LANDFALL_RADIUS;
            // It rights itself just before it lands.
            let tumble = 1.0 - u * u * u;
            let spin = Quat::from_rotation_y(u * 2.0) * Quat::from_rotation_x((u * 7.0).sin() * 0.35 * tumble);
            if let Ok(mut tf) = chunks.get_mut(chunk) {
                tf.translation = pos;
                tf.rotation = spin;
            }
            for _ in 0..st.count(42.0, dt) {
                let off = Vec3::new(st.range(-0.8, 0.8), st.range(-0.3, 0.2), st.range(-0.8, 0.8)) * r;
                let size = st.range(1.2, 2.4);
                let spark = Spark {
                    pos: pos + off + back * st.range(0.0, 3.0 + step),
                    vel: -back * 12.0,
                    lift: 0.0,
                    drag: 0.2,
                    life: st.range(1.8, 3.4),
                    size: [size, size * 2.8],
                    color: dust(0.5),
                    ..SMOKE
                };
                st.spark(spark);
            }
            for _ in 0..st.count(30.0, dt) {
                let off = Vec3::new(st.range(-0.8, 0.8), -0.4, st.range(-0.8, 0.8)) * r;
                let size = st.range(0.15, 0.5);
                let spark = Spark { pos: pos + off, vel: -back * st.range(60.0, 100.0), life: st.range(1.0, 2.0), size: [size, size], ..ROCK };
                st.spark(spark);
            }
            return true;
        }
        for _ in 0..st.count(130.0, dt) {
            let jitter = Vec3::new(st.range(-1.0, 1.0), st.range(-1.0, 1.0), st.range(-1.0, 1.0));
            let size = st.range(0.12, 0.3);
            let spark = Spark {
                pos: pos + back * st.range(0.0, step) + jitter,
                vel: jitter * 5.0 - back * st.range(20.0, 90.0),
                lift: -4.0,
                drag: 0.3,
                life: st.range(0.4, 1.0),
                size: [size, size * 0.3],
                color: embers([7.0, 4.0, 1.5], [3.0, 0.6, 0.08]),
                trail: 0.03,
                ..LIGHT
            };
            st.spark(spark);
        }
        // Fire that cools to smoke as it falls behind.
        for _ in 0..st.count(80.0, dt) {
            let jitter = Vec3::new(st.range(-1.0, 1.0), st.range(-0.6, 1.0), st.range(-1.0, 1.0));
            let size = st.range(0.9, 1.6);
            let spark = Spark {
                pos: pos + back * (1.5 + st.range(0.0, step)) + jitter * 0.6,
                vel: jitter * 1.4 - back * 10.0,
                drag: 0.3,
                life: st.range(2.2, 4.5),
                size: [size, size * 3.2],
                color: haze(0.16, 0.145, 0.135, 0.75),
                heat: 1.5,
                cool: 0.22,
                ..SMOKE
            };
            st.spark(spark);
        }
        if let Some(Ok((mut light, mut tf))) = f.light.map(|e| lights.get_mut(e)) {
            light.intensity = 4.0e6 * u;
            tf.translation = pos;
        }
        true
    });
    st.flights = flights;
    let mut miracles = std::mem::take(&mut st.miracles);
    miracles.retain_mut(|m| {
        let age = since(now, m.t0);
        if age > m.kind.length() {
            if let Some(e) = m.light {
                commands.entity(e).despawn();
            }
            return false;
        }
        // The burst that opens it, once.
        let first = !std::mem::replace(&mut m.burst, true);
        // A blessing stays with its creature, where that is drawn.
        if let Some(at) = playback.torso(m.subject) {
            m.at = at;
        }
        let (s, at) = (m.size, m.at);
        let emit = |m: &mut Miracle, k: usize, rate: f32| -> usize {
            m.owed[k] += rate * dt;
            let n = m.owed[k].floor();
            m.owed[k] -= n;
            n as usize
        };
        let (light_color, light_power) = match m.kind {
            Kind::Blessing => {
                let e = envelope(age, 0.4, 2.0, m.kind.length());
                // Golden motes rising around it, and a few falling down the shaft from above.
                for _ in 0..emit(m, 0, 60.0 * e) {
                    let size = st.range(0.04, 0.1);
                    let spark = Spark {
                        pos: st.around(at - Vec3::Y * s * 0.5, s * 1.3),
                        vel: Vec3::new(st.range(-0.2, 0.2), st.range(0.6, 1.6), st.range(-0.2, 0.2)),
                        lift: 0.3,
                        drag: 0.7,
                        life: st.range(1.4, 2.6),
                        size: [size, size * 0.4],
                        color: embers([4.0, 3.0, 1.2], [2.5, 1.4, 0.4]),
                        ..LIGHT
                    };
                    st.spark(spark);
                }
                for _ in 0..emit(m, 1, 18.0 * e) {
                    let high = st.range(12.0, 30.0);
                    let spark = Spark {
                        pos: st.around(at + Vec3::Y * high, s * 0.8 + 0.4),
                        vel: Vec3::new(0.0, -st.range(6.0, 10.0), 0.0),
                        life: 3.0,
                        size: [0.07, 0.04],
                        color: embers([4.0, 3.4, 1.9], [3.0, 2.2, 0.9]),
                        trail: 0.04,
                        ..LIGHT
                    };
                    st.spark(spark);
                }
                (Color::srgb(1.0, 0.82, 0.45), 600_000.0 * e)
            }
            Kind::Smite => {
                // Sparks thrown out by the strike, then fire and embers where it fell.
                let reach = 0.6 + s;
                if first {
                    for _ in 0..70 {
                        let dir = Vec3::new(st.range(-1.0, 1.0), st.range(0.2, 1.0), st.range(-1.0, 1.0)).normalize_or(Vec3::Y);
                        let spark = Spark {
                            pos: at,
                            vel: dir * st.range(3.0, 13.0),
                            lift: -9.8,
                            drag: 0.4,
                            life: st.range(0.5, 1.4),
                            size: [0.05, 0.02],
                            color: embers([7.0, 5.5, 3.2], [3.0, 0.8, 0.1]),
                            trail: 0.035,
                            ..LIGHT
                        };
                        st.spark(spark);
                    }
                    // A ball of fire, gone to smoke in a moment.
                    for _ in 0..12 {
                        let dir = st.direction(0.0);
                        let spark = Spark {
                            pos: at + dir * 0.3 * reach,
                            vel: dir * st.range(1.5, 4.0) * reach,
                            lift: 1.2,
                            drag: 0.12,
                            life: st.range(1.6, 3.2),
                            size: [0.5 * reach, 1.5 * reach],
                            color: haze(0.1, 0.09, 0.085, 0.75),
                            heat: 1.4,
                            cool: 0.35,
                            ..SMOKE
                        };
                        st.spark(spark);
                    }
                    for _ in 0..12 {
                        let out = st.outward();
                        let size = st.range(0.3, 0.6) * reach;
                        let spark = Spark {
                            pos: at + out * s * 0.5 - Vec3::Y * s * 0.7,
                            vel: out * st.range(3.0, 6.0) + Vec3::Y * 0.4,
                            drag: 0.08,
                            life: st.range(1.2, 2.4),
                            size: [size, size * 3.0],
                            color: dust(0.5),
                            ..SMOKE
                        };
                        st.spark(spark);
                    }
                }
                let burn = (1.0 - age / (m.kind.length() - 0.9)).clamp(0.0, 1.0).sqrt();
                for _ in 0..emit(m, 0, 34.0 * burn) {
                    let size = st.range(0.3, 0.6) * reach * (0.5 + 0.5 * burn);
                    let spark = Spark {
                        pos: st.around(at - Vec3::Y * s * 0.3, s * 0.8 + 0.15),
                        vel: Vec3::new(st.range(-0.2, 0.2), st.range(0.6, 1.6), st.range(-0.2, 0.2)),
                        life: st.range(0.45, 0.9),
                        size: [size, size * 0.6],
                        ..FLAME
                    };
                    st.spark(spark);
                }
                for _ in 0..emit(m, 1, 20.0 * burn) {
                    let spark = Spark {
                        pos: st.around(at, s * 0.8 + 0.2),
                        vel: Vec3::new(st.range(-0.6, 0.6), st.range(1.0, 3.0), st.range(-0.6, 0.6)),
                        lift: 0.4,
                        drag: 0.6,
                        life: st.range(1.5, 3.0),
                        size: [0.04, 0.02],
                        color: embers([5.0, 1.8, 0.3], [2.0, 0.3, 0.05]),
                        trail: 0.03,
                        ..LIGHT
                    };
                    st.spark(spark);
                }
                for _ in 0..emit(m, 2, 9.0 * burn) {
                    let size = st.range(0.3, 0.5) * reach;
                    let spark = Spark {
                        pos: st.around(at + Vec3::Y * reach * 0.7, s * 0.4 + 0.1),
                        vel: Vec3::Y * st.range(1.4, 2.4),
                        drag: 0.7,
                        life: st.range(2.5, 4.5),
                        size: [size, size * 4.0],
                        color: haze(0.07, 0.065, 0.06, 0.55),
                        heat: 0.6,
                        cool: 0.3,
                        ..SMOKE
                    };
                    st.spark(spark);
                }
                m.glow = Vec3::new(2.0, 0.75, 0.2) * burn * flicker(age);
                m.reach = 1.6 * reach;
                (Color::srgb(1.0, 0.5, 0.18), 1.5e6 * (-age / 0.1).exp() + 500_000.0 * burn * flicker(age))
            }
            Kind::Ascension => {
                let e = envelope(age, 0.15, 2.2, m.kind.length());
                if first {
                    for _ in 0..130 {
                        let rise = st.range(-s, s);
                        let spark = Spark {
                            pos: st.around(at + Vec3::Y * rise, s * 1.1),
                            vel: Vec3::new(st.range(-0.4, 0.4), st.range(2.0, 7.0), st.range(-0.4, 0.4)),
                            lift: st.range(4.0, 9.0),
                            drag: 0.9,
                            life: st.range(1.2, 2.4),
                            size: [0.08, 0.03],
                            color: embers([3.5, 3.8, 4.5], [1.5, 1.8, 3.0]),
                            trail: 0.05,
                            ..LIGHT
                        };
                        st.spark(spark);
                    }
                }
                (Color::srgb(0.85, 0.9, 1.0), 450_000.0 * e)
            }
            Kind::Manna => {
                let e = envelope(age, 0.3, 1.5, m.kind.length());
                // Golden flakes drifting down over the spot.
                for _ in 0..emit(m, 0, 170.0 * (1.0 - age / 2.5).max(0.0)) {
                    let high = st.range(8.0, 26.0);
                    let spark = Spark {
                        pos: st.around(at + Vec3::Y * high, s),
                        vel: Vec3::new(st.range(-0.6, 0.6), -st.range(3.0, 6.0), st.range(-0.6, 0.6)),
                        life: st.range(3.0, 5.0),
                        size: [0.17, 0.1],
                        color: embers([5.0, 3.6, 1.3], [3.6, 2.3, 0.7]),
                        trail: 0.03,
                        ..LIGHT
                    };
                    st.spark(spark);
                }
                // And glints rising where the food has come up.
                for _ in 0..emit(m, 1, 60.0 * e) {
                    let spark = Spark {
                        pos: st.around(at + Vec3::Y * 0.2, s),
                        vel: Vec3::Y * st.range(0.4, 1.4),
                        life: st.range(0.6, 1.4),
                        size: [0.13, 0.03],
                        color: embers([5.0, 3.8, 1.5], [3.0, 2.0, 0.6]),
                        ..LIGHT
                    };
                    st.spark(spark);
                }
                (Color::srgb(1.0, 0.85, 0.5), 500_000.0 * e)
            }
            Kind::Landfall => {
                if first {
                    // Dust racing out from under it and boiling up around it, and earth flung up.
                    for k in 0..72 {
                        let out = st.outward();
                        let low = k % 3 != 0;
                        let size = st.range(1.4, 2.4);
                        let speed = if low { st.range(1.0, 2.2) } else { st.range(0.2, 0.7) } * s;
                        let rise = if low { st.range(0.0, 2.0) } else { st.range(4.0, 11.0) };
                        let spark = Spark {
                            pos: at + out * s * st.range(0.7, 1.0) - Vec3::Y * 2.0,
                            vel: out * speed + Vec3::Y * rise,
                            lift: 0.2,
                            drag: 0.15,
                            life: st.range(2.0, 4.2),
                            size: [size, size * 3.2],
                            color: dust(0.62),
                            ..SMOKE
                        };
                        st.spark(spark);
                    }
                    for k in 0..80 {
                        let size = st.range(0.15, 0.5);
                        let spark = Spark {
                            pos: st.around(at, s * 0.9),
                            vel: st.direction(0.4) * st.range(6.0, 16.0),
                            life: st.range(1.6, 3.2),
                            size: [size, size],
                            sheds: if k % 9 == 0 { 12.0 } else { 0.0 },
                            ..ROCK
                        };
                        st.spark(spark);
                    }
                }
                (Color::WHITE, 0.0)
            }
            Kind::Impact => {
                let (r, crater) = (s, evolve_sim::acts::CRATER);
                if first {
                    // The fireball, rolling up into a mushroom of smoke: a base bursting outward,
                    // a stem behind, and a cap that rises fastest and spreads.
                    for k in 0..63 {
                        let out = st.outward();
                        let size = st.range(1.4, 2.2);
                        let (vel, drag, heat, cool, life) = match k % 3 {
                            0 => (out * st.range(5.0, 13.0) + Vec3::Y * st.range(1.0, 7.0), 0.06, 1.5, 0.45, st.range(2.5, 4.5)),
                            1 => (out * st.range(0.3, 2.0) + Vec3::Y * st.range(4.0, 13.0), 0.3, 1.4, 0.7, st.range(4.0, 7.0)),
                            _ => (out * st.range(1.0, 5.0) + Vec3::Y * st.range(14.0, 19.0), 0.27, 1.6, 1.0, st.range(5.5, 8.5)),
                        };
                        let spark = Spark {
                            pos: at + out * crater * st.range(0.0, 0.5) + Vec3::Y * 0.5,
                            vel,
                            lift: 0.8,
                            drag,
                            life,
                            size: [size, size * 2.7],
                            color: haze(0.1, 0.088, 0.08, 0.95),
                            heat,
                            cool,
                            ..SMOKE
                        };
                        st.spark(spark);
                    }
                    for _ in 0..90 {
                        let spark = Spark {
                            pos: at + Vec3::Y * 0.5,
                            vel: st.direction(0.1) * st.range(9.0, 32.0),
                            lift: -9.8,
                            drag: 0.45,
                            life: st.range(0.7, 2.0),
                            size: [0.13, 0.05],
                            color: embers([8.0, 5.0, 2.0], [3.0, 0.7, 0.08]),
                            trail: 0.04,
                            ..LIGHT
                        };
                        st.spark(spark);
                    }
                    // Rock and earth flung out, the biggest trailing smoke.
                    for k in 0..90 {
                        let big = k % 9 == 0;
                        let size = if big { st.range(0.4, 0.6) } else { st.range(0.12, 0.38) };
                        let spark = Spark {
                            pos: at + Vec3::Y * 0.5,
                            vel: st.direction(0.35) * st.range(9.0, 21.0),
                            life: st.range(1.6, 3.4),
                            size: [size, size],
                            sheds: if big { 16.0 } else { 0.0 },
                            ..ROCK
                        };
                        st.spark(spark);
                    }
                    // Dust racing out along the ground.
                    for _ in 0..48 {
                        let out = st.outward();
                        let size = st.range(0.9, 1.6);
                        let spark = Spark {
                            pos: at + out * crater + Vec3::Y * 0.3,
                            vel: out * st.range(1.0, 2.1) * r + Vec3::Y * st.range(0.0, 1.8),
                            lift: 0.2,
                            drag: 0.12,
                            life: st.range(2.0, 4.2),
                            size: [size, size * 3.4],
                            color: dust(0.6),
                            ..SMOKE
                        };
                        st.spark(spark);
                    }
                }
                // Then the crater burns, less and less.
                let burn = ((m.kind.length() - 1.8 - age) / (m.kind.length() - 2.3)).clamp(0.0, 1.0).sqrt();
                for _ in 0..emit(m, 0, 60.0 * burn) {
                    let size = st.range(0.6, 1.3) * (0.4 + 0.6 * burn);
                    let spark = Spark {
                        pos: st.around(at + Vec3::Y * size * 0.5, crater * 0.75),
                        vel: Vec3::new(st.range(-0.3, 0.3), st.range(1.0, 2.6), st.range(-0.3, 0.3)),
                        life: st.range(0.5, 1.1),
                        size: [size, size * 0.6],
                        ..FLAME
                    };
                    st.spark(spark);
                }
                for _ in 0..emit(m, 2, 16.0 * burn) {
                    let spark = Spark {
                        pos: st.around(at + Vec3::Y * 0.5, crater * 0.7),
                        vel: Vec3::new(st.range(-0.8, 0.8), st.range(2.0, 5.0), st.range(-0.8, 0.8)),
                        lift: 0.5,
                        drag: 0.6,
                        life: st.range(1.5, 3.5),
                        size: [0.07, 0.03],
                        color: embers([5.0, 1.8, 0.3], [2.0, 0.3, 0.05]),
                        trail: 0.03,
                        ..LIGHT
                    };
                    st.spark(spark);
                }
                for _ in 0..emit(m, 1, 11.0 * burn) {
                    let size = st.range(0.9, 1.5);
                    let spark = Spark {
                        pos: st.around(at + Vec3::Y * 1.5, crater * 0.5),
                        vel: Vec3::Y * st.range(1.8, 3.4),
                        drag: 0.7,
                        life: st.range(3.5, 6.0),
                        size: [size, size * 3.6],
                        color: haze(0.075, 0.068, 0.062, 0.6),
                        heat: 0.7,
                        cool: 0.5,
                        ..SMOKE
                    };
                    st.spark(spark);
                }
                let flash = (-age / 0.12).exp();
                m.glow = Vec3::new(2.0, 0.75, 0.2) * (burn * flicker(age) + 2.0 * (-age / 0.5).exp());
                m.reach = crater * 1.3;
                (Color::srgb(1.0, 0.55, 0.2), 1.2e7 * flash + 3.0e6 * (-age / 0.8).exp() + 1.5e6 * burn * flicker(age))
            }
        };
        if let Some(Ok((mut light, mut tf))) = m.light.map(|e| lights.get_mut(e)) {
            let c = ungrade(Vec3::from_array(light_color.to_linear().to_f32_array_no_alpha()), &grading.global);
            light.color = Color::linear_rgb(c.x, c.y, c.z);
            light.intensity = light_power;
            tf.translation = at + Vec3::Y * (1.0 + s.min(4.0));
        }
        true
    });
    st.miracles = miracles;

    let wind = Vec3::new(env.wind.x, 0.0, env.wind.y) * 0.5;
    let mut shed = Vec::new();
    for p in &mut st.sparks {
        p.age += dt;
        p.vel.y += p.lift * dt;
        p.vel *= p.drag.powf(dt);
        if p.look == Look::Smoke {
            // Slowed smoke goes with the wind.
            p.vel += wind * (1.0 - p.drag.powf(dt));
        }
        p.pos += p.vel * dt;
        // Debris and dust stop at the ground.
        if matches!(p.look, Look::Smoke | Look::Rock | Look::Drop) && snap.terrain.res >= 3 {
            let ground = snap.terrain.height_at(p.pos.x, p.pos.z);
            if p.pos.y < ground {
                p.pos.y = ground;
                p.vel = if p.look == Look::Smoke { Vec3::new(p.vel.x, 0.0, p.vel.z) } else { Vec3::ZERO };
                p.sheds = 0.0;
            }
        }
        if p.sheds > 0.0 && p.vel.length_squared() > 4.0 {
            shed.push((p.pos, p.vel, p.sheds, p.size[0]));
        }
    }
    st.sparks.retain(|p| p.age < p.life);
    for (pos, vel, rate, size) in shed {
        for _ in 0..st.count(rate, dt) {
            let spark = Spark {
                pos: pos - vel * dt * st.rand(),
                vel: vel * 0.1,
                life: st.range(0.9, 1.9),
                size: [size * 0.8, size * 2.6],
                color: haze(0.2, 0.17, 0.145, 0.6),
                ..SMOKE
            };
            st.spark(spark);
        }
    }

    // Totems: put up and taken down with the world's, each glowing, with what it stirs drifting
    // round its head and its reach marked faintly on the ground. (Matched by where they stand,
    // so one stays put while the ground under it is raised or lowered.)
    let flat = |a: Vec3, b: Vec3| (a.x - b.x).hypot(a.z - b.z) < 0.5;
    let mut stirred: Vec<(Vec3, usize)> = Vec::new();
    let sway = sway(now);
    st.totems.retain_mut(|t| {
        match snap.totems.iter().find(|&&(p, k)| k == t.kind && flat(Vec3::from_array(p), t.pos)) {
            Some(&(p, _)) => t.pos.y = p[1],
            None => t.razed = t.razed.or(Some(now)),
        }
        if t.razed.is_some_and(|at| since(now, at) >= RAZE) {
            for &e in &t.ents {
                commands.entity(e).despawn();
            }
            return false;
        }
        let (sunk, bright) = t.state(now);
        let foot = t.pos - Vec3::Y * sunk;
        if since(now, t.born) < RAISE || t.razed.is_some() {
            stirred.push((t.pos, (40.0 * dt).ceil() as usize));
        }
        // It shakes as it goes down.
        let shake = t.razed.map_or(0.0, |at| 0.035 * (since(now, at) * 6.0).min(1.0));
        let lean = Quat::from_euler(EulerRot::XYZ, shake * (sway * 31.0).sin(), 0.0, shake * (sway * 37.0).cos());
        if let Ok(mut tf) = chunks.get_mut(t.ents[0]) {
            (tf.translation, tf.rotation) = (foot, lean);
        }
        if let Ok(mut tf) = chunks.get_mut(t.ents[1]) {
            // Turning slowly, so its shape shows from every side.
            *tf = Transform::from_translation(foot + lean * Vec3::Y * HEAD).with_rotation(lean * Quat::from_rotation_y(sway * 0.7));
        }
        if let Ok((mut light, mut tf)) = lights.get_mut(t.ents[2]) {
            tf.translation = foot + Vec3::Y * (HEAD + 0.2);
            light.intensity = TOTEM_LIGHT * bright;
        }
        true
    });
    for (at, n) in stirred {
        for _ in 0..n {
            let out = st.outward();
            let size = st.range(0.4, 0.7);
            let spark = Spark {
                pos: at + out * 0.4,
                vel: out * st.range(0.5, 2.0) + Vec3::Y * st.range(0.2, 1.0),
                life: st.range(1.0, 2.0),
                size: [size, size * 2.4],
                color: dust(0.6),
                ..SMOKE
            };
            st.spark(spark);
        }
    }
    for &(p, kind) in &snap.totems {
        let pos = Vec3::from_array(p);
        if st.totems.iter().any(|t| t.kind == kind && t.razed.is_none() && flat(t.pos, pos)) {
            continue;
        }
        let (pole, wood, heads) = st.totem_look.clone();
        let (head, glow) = heads[kind as usize].clone();
        let c = totem_color(kind);
        let foot = pos - Vec3::Y * (HEAD + 1.4);
        let ents = [
            commands.spawn((Mesh3d(pole), MeshMaterial3d(wood), Transform::from_translation(foot))).id(),
            commands.spawn((Mesh3d(head), MeshMaterial3d(glow), Transform::from_translation(foot + Vec3::Y * HEAD))).id(),
            commands
                .spawn((
                    PointLight { color: Color::srgb(c.x, c.y, c.z), intensity: 0.0, range: 25.0, shadows_enabled: false, ..default() },
                    Transform::from_translation(foot + Vec3::Y * (HEAD + 0.2)),
                ))
                .id(),
        ];
        st.totems.push(Totem { pos, kind, ents, born: now, razed: None });
    }
    let totems: Vec<(Vec3, TotemKind)> = st.totems.iter().filter(|t| t.razed.is_none()).map(|t| (t.pos, t.kind)).collect();
    for (pos, kind) in totems {
        let c = totem_color(kind);
        let head = pos + Vec3::Y * HEAD;
        for _ in 0..st.count(20.0, dt) {
            let a = st.range(0.0, std::f32::consts::TAU);
            let ring = Vec3::new(a.cos(), 0.0, a.sin()) * evolve_sim::acts::TOTEM_REACH;
            let ground = snap.terrain.height_at(pos.x + ring.x, pos.z + ring.z);
            let spark = Spark {
                pos: Vec3::new(pos.x + ring.x, ground + 0.3, pos.z + ring.z),
                vel: Vec3::Y * 0.3,
                lift: 0.0,
                drag: 1.0,
                life: 1.5,
                size: [0.3, 0.1],
                color: [(c * 2.0).extend(0.5), (c * 2.0).extend(0.0)],
                ..LIGHT
            };
            st.spark(spark);
        }
        for _ in 0..st.count(14.0, dt) {
            let around = st.around(head, 1.2);
            let life = st.range(1.5, 2.5);
            match kind {
                TotemKind::Fear => {
                    let vel = Vec3::new(st.range(-0.6, 0.6), st.range(0.2, 0.8), st.range(-0.6, 0.6));
                    let spark = Spark {
                        pos: around,
                        vel,
                        lift: 0.1,
                        drag: 0.6,
                        life,
                        // Thin, or it would hide the head.
                        size: [0.25, 0.9],
                        color: haze(0.09, 0.03, 0.15, 0.4),
                        ..SMOKE
                    };
                    st.spark(spark);
                }
                _ => {
                    let vel = Vec3::new(st.range(-0.3, 0.3), st.range(0.5, 1.5), st.range(-0.3, 0.3));
                    let spark = Spark {
                        pos: around,
                        vel,
                        lift: 0.2,
                        drag: 0.7,
                        life,
                        size: [0.12, 0.05],
                        color: [(c * 4.0).extend(1.0), (c * 2.0).extend(0.0)],
                        ..LIGHT
                    };
                    st.spark(spark);
                }
            }
        }
    }
    // The tsunami's wall of water, and foam and spray off its crest wherever it's above ground.
    match snap.tsunami {
        Some((dir, front, height)) => {
            let way = Vec3::new(dir[0], 0.0, dir[1]);
            let origin = way * front + Vec3::Y * snap.params.water_level;
            let rotation = Quat::from_rotation_arc(Vec3::Z, way);
            let scale = Vec3::new(1.0, (height / evolve_sim::acts::TSUNAMI_HEIGHT).max(0.01), 1.0);
            let place = Transform { translation: origin, rotation, scale };
            match st.wave {
                Some(e) => {
                    if let Ok(mut tf) = chunks.get_mut(e) {
                        *tf = place;
                    }
                }
                None => {
                    let (mesh, material) = (meshes.add(wave_mesh(wave_span(snap.terrain.size))), st.wave_look.clone());
                    st.wave = Some(commands.spawn((Mesh3d(mesh), MeshMaterial3d(material), place, NotShadowCaster)).id());
                }
            }
            let along = Vec3::new(-way.z, 0.0, way.x);
            let half = snap.terrain.half();
            for _ in 0..st.count(260.0, dt) {
                let x = st.range(-half * 1.4, half * 1.4);
                let p = origin + along * x;
                if p.x.abs() > half || p.z.abs() > half {
                    continue;
                }
                let crest = p.y + height;
                if crest < snap.terrain.height_at(p.x, p.z) + 0.3 {
                    continue;
                }
                let spray = st.rand() < 0.4;
                let life = st.range(0.8, 1.8);
                let size = if spray { st.range(0.15, 0.3) } else { st.range(1.2, 2.8) };
                let vel = way * st.range(6.0, 11.0) + Vec3::Y * st.range(1.0, if spray { 7.0 } else { 3.0 });
                let look = if spray { DROP } else { SMOKE };
                let spark = Spark {
                    pos: Vec3::new(p.x, crest - 0.6, p.z),
                    vel,
                    lift: if spray { -9.8 } else { -1.5 },
                    drag: 0.5,
                    life,
                    size: [size, size * if spray { 0.6 } else { 1.8 }],
                    color: [Vec4::new(0.9, 0.95, 1.0, if spray { 0.9 } else { 0.5 }), Vec4::new(0.9, 0.95, 1.0, 0.0)],
                    ..look
                };
                st.spark(spark);
            }
        }
        None => {
            if let Some(e) = st.wave.take() {
                commands.entity(e).despawn();
            }
        }
    }
    // While the ground shakes, so does the view.
    if snap.quaking {
        cam.shake = cam.shake.max(0.35);
    }
    // Springs gush and froth where they rise (past a dozen, they share the bubbles, each at random).
    let t = &snap.terrain;
    let n = t.springs.len();
    st.spring_owed += 110.0 * n.min(12) as f32 * dt;
    let bubbles = st.spring_owed.floor();
    st.spring_owed -= bubbles;
    for _ in 0..bubbles as usize {
        let Some(&k) = t.springs.get((st.rand() * n as f32) as usize) else {
            break;
        };
        let (i, j) = (k as usize / t.res, k as usize % t.res);
        let at = |v: usize| (v as f32 / (t.res - 1) as f32 - 0.5) * t.size;
        let (x, z) = (at(j), at(i));
        let surface = t.height_at(x, z) + t.water_at(x, z);
        let froth = st.rand() < 0.2;
        let pos = st.around(Vec3::new(x, surface + 0.05, z), if froth { 0.9 } else { 0.18 });
        let vel = if froth { Vec3::ZERO } else { st.outward() * st.range(0.1, 1.1) + Vec3::Y * st.range(2.5, 4.8) };
        let life = if froth { st.range(0.7, 1.3) } else { st.range(0.6, 0.95) };
        let (size, alpha) = if froth { ([0.2, 0.5], 0.4) } else { ([0.07, 0.05], 0.9) };
        let spark = Spark {
            pos,
            vel,
            lift: if froth { 0.0 } else { -9.8 },
            drag: 0.9,
            life,
            size,
            color: [Vec4::new(0.9, 0.95, 1.0, alpha), Vec4::new(0.85, 0.92, 1.0, 0.0)],
            trail: if froth { 0.0 } else { 0.05 },
            ..DROP
        };
        st.spark(spark);
    }
    // Whirlwinds: their funnels, debris and the dust at their feet.
    for &([x, z], s, seed) in &snap.whirlwinds {
        if s <= 0.0 {
            continue;
        }
        let ground = snap.terrain.height_at(x, z).max(snap.params.water_level);
        let owed = st.swirl_owed.entry(seed).or_insert(0.0);
        *owed += 160.0 * s * dt;
        let n = owed.floor();
        *owed -= n;
        for _ in 0..n as usize {
            let debris = st.rand() < 0.3;
            let height = if debris { st.range(0.0, 8.0) } else { st.range(0.0, 1.0).powi(2) * 32.0 };
            let (size, color) = if debris {
                let leaf = st.rand() < 0.3;
                (st.range(0.1, 0.28), if leaf { Vec4::new(0.12, 0.24, 0.06, 1.0) } else { EARTH })
            } else {
                (st.range(0.8, 1.5) + 0.07 * height, dust(0.6)[0])
            };
            let swirl = Swirl {
                whirl: seed,
                axis: [x, z],
                strength: s,
                angle: st.range(0.0, std::f32::consts::TAU),
                height,
                out: if debris { st.range(0.6, 1.6) } else { st.range(0.75, 1.1) },
                rise: st.range(2.0, 5.0),
                age: 0.0,
                life: st.range(2.0, 4.0),
                size,
                seed: st.rand(),
                look: if debris { Look::Rock } else { Look::Smoke },
                color,
            };
            if st.swirls.len() < MAX_SPARKS {
                st.swirls.push(swirl);
            }
        }
        // Dust kicked up round its foot.
        for _ in 0..st.count(40.0 * s, dt) {
            let a = st.range(0.0, std::f32::consts::TAU);
            let r = st.range(2.0, 6.0);
            let out = Vec3::new(a.cos(), 0.0, a.sin());
            let life = st.range(1.5, 3.0);
            let size = st.range(1.2, 2.2);
            let spark = Spark {
                pos: Vec3::new(x, ground + 0.3, z) + out * r,
                vel: out * 2.0 + Vec3::new(-out.z, 0.0, out.x) * 6.0,
                lift: 0.5,
                drag: 0.4,
                life,
                size: [size, size * 2.5],
                color: dust(0.5),
                ..SMOKE
            };
            st.spark(spark);
        }
    }
    let live: std::collections::HashMap<u32, ([f32; 2], f32)> = snap.whirlwinds.iter().map(|w| (w.2, (w.0, w.1))).collect();
    st.swirl_owed.retain(|k, _| live.contains_key(k));
    for p in &mut st.swirls {
        let whirl = live.get(&p.whirl);
        if let Some(&(at, s)) = whirl {
            (p.axis, p.strength) = (at, s);
        }
        // Spinning fastest low down, where the funnel is narrow; a whirlwind gone, it fades fast.
        let r = funnel(p.height) * p.out;
        p.angle += (22.0 / r.max(1.0)).min(9.0) * dt;
        p.height += p.rise * dt;
        p.age += dt * if whirl.is_some() { 1.0 } else { 4.0 };
    }
    st.swirls.retain(|p| p.age < p.life && p.height < 40.0);
}

/// How near the camera bodies raise dust, m, how many of them at most, and with how many sprites
/// in the air at most.
const DUST_NEAR: f32 = 45.0;
const DUST_BODIES: usize = 24;
const DUST_SPARKS: usize = 700;

/// How dusty the ground is at a spot, 0..1: sand and trodden earth are, turf hardly, and wet ground
/// not at all.
fn dusty(t: &Terrain, sea: f32, x: f32, z: f32) -> f32 {
    let k = t.nearest_point(x, z);
    let over = t.heights[k] - sea;
    if over < 0.2 || t.water_at(x, z) > 0.005 {
        return 0.0;
    }
    let beach = 1.0 - ((over - 0.6) / 1.2).clamp(0.0, 1.0);
    let wet = t.moisture.get(k).copied().unwrap_or(0.0);
    (0.2 + 0.8 * t.worn(k).max(beach)) * (1.0 - ((wet - 0.5) / 0.35).clamp(0.0, 1.0))
}

/// The lowest point of a part.
pub fn lowest(shape: PartShape, (pos, rot): Pose) -> Vec3 {
    let down = |axis: Vec3, half: f32| {
        let a = rot * axis * half;
        if a.y > 0.0 { -a } else { a }
    };
    match shape {
        PartShape::Capsule { half_height, radius } => pos + down(Vec3::Y, half_height) - Vec3::Y * radius,
        PartShape::Box { half } => pos + down(Vec3::X, half[0]) + down(Vec3::Y, half[1]) + down(Vec3::Z, half[2]),
    }
}

/// Dust where a body near the eye drags or scrapes over dry ground, and where it comes down.
fn kick_up(
    snap: Res<Snap>,
    playback: Res<Playback>,
    time: Res<Time>,
    env: Res<Env>,
    cam: Single<&Transform, CameraView>,
    mut st: ResMut<Miracles>,
    mut falls: Local<Vec<(f64, Vec3, f32)>>,
    mut seen: Local<(u64, u64)>,
) {
    let _cost = crate::FrameCost::start("kick_up");
    let snap = &*snap.0;
    let last = snap.highlights.last().map_or(0, |h| h.seq);
    if seen.0 != snap.world_epoch {
        *seen = (snap.world_epoch, last);
        falls.clear();
    }
    let eye = cam.translation;
    let near = |p: Vec3| p.distance_squared(eye) < DUST_NEAR * DUST_NEAR;
    for h in snap.highlights.iter().filter(|h| h.seq > seen.1 && h.kind == HighlightKind::Impact) {
        let at = Vec3::from_array(h.pos);
        if near(at) {
            falls.push((snap.time, at, h.strength));
        }
    }
    seen.1 = last.max(seen.1);
    let t = &snap.terrain;
    let dry = 1.0 - env.wetness;
    if t.res < 3 || snap.paused || dry < 0.05 {
        falls.clear();
        return;
    }
    let st = &mut *st;
    let (sea, dt) = (snap.params.water_level, time.delta_secs().min(0.1));
    let puff = |st: &mut Miracles, at: Vec3, vel: Vec3, size: f32, thick: f32| {
        if thick < 0.03 || st.sparks.len() > DUST_SPARKS {
            return;
        }
        let size = size * st.range(0.7, 1.3);
        let spark = Spark {
            pos: at + Vec3::Y * size * 0.3,
            vel,
            lift: 0.15,
            drag: 0.12,
            life: st.range(0.7, 1.5),
            size: [size, size * 2.8],
            color: dust(thick),
            ..SMOKE
        };
        st.spark(spark);
    };
    // Those that landed, once the time drawn has come to it.
    falls.retain(|&(at, pos, strength)| {
        if playback.time() < at {
            return true;
        }
        let strength = strength.min(1.5);
        let thick = 0.6 * strength.sqrt().min(1.0) * dry * dusty(t, sea, pos.x, pos.z);
        let foot = Vec3::new(pos.x, t.height_at(pos.x, pos.z), pos.z);
        for _ in 0..(3.0 + 10.0 * strength) as usize {
            let out = st.outward();
            let vel = out * st.range(0.6, 2.4) * (0.3 + strength) + Vec3::Y * st.range(0.1, 0.8);
            puff(st, foot + out * 0.15, vel, 0.12 + 0.12 * strength, thick);
        }
        false
    });
    let mut bodies: Vec<(f32, &evolve_sim::snapshot::CreatureView)> = snap
        .creatures
        .iter()
        .filter(|c| c.in_water < 0.5)
        .filter_map(|c| Some((Vec3::from_array(c.parts.first()?.pos).distance_squared(eye), c)))
        .filter(|b| b.0 < DUST_NEAR * DUST_NEAR)
        .collect();
    if bodies.len() > DUST_BODIES {
        bodies.select_nth_unstable_by(DUST_BODIES, |a, b| a.0.total_cmp(&b.0));
        bodies.truncate(DUST_BODIES);
    }
    for (_, c) in bodies {
        let Some(poses) = playback.creature(c.id, c.parts.len()) else { continue };
        for (k, part) in c.parts.iter().enumerate() {
            let pose = poses.part(k);
            let low = lowest(part.shape, pose);
            if low.y > t.collision_height_at(low.x, low.z) + 0.05 {
                continue;
            }
            let (vel, turn) = poses.motion(k);
            let slip = (vel + turn.cross(low - pose.0)).with_y(0.0);
            let hard = ((slip.length() - 0.7) / 2.5).clamp(0.0, 1.0);
            if hard == 0.0 {
                continue;
            }
            for _ in 0..st.count(3.0 + 9.0 * hard, dt) {
                let thick = 0.5 * dry * (0.4 + 0.6 * hard) * dusty(t, sea, low.x, low.z);
                let vel = slip * st.range(0.1, 0.35) + st.outward() * 0.3 + Vec3::Y * st.range(0.1, 0.5);
                puff(st, low, vel, 0.08 + 0.1 * hard, thick);
            }
        }
    }
}

type CameraView = (With<MainCamera>, Without<MiracleMesh>);

/// Builds the mesh: shock rings over the ground, each shaft as a camera-facing ribbon from high in
/// the sky down to its creature, a halo at the creature, then everything in the air from the
/// farthest to the nearest.
fn draw(
    mut st: ResMut<Miracles>,
    mut meshes: ResMut<Assets<Mesh>>,
    time: Res<Time>,
    snap: Res<Snap>,
    cam: Single<&Transform, CameraView>,
    ent: Single<(&mut Transform, &mut Visibility), With<MiracleMesh>>,
) {
    let st = &mut *st;
    let (mut tf, mut vis) = ent.into_inner();
    let empty = st.miracles.is_empty() && st.totems.is_empty() && st.sparks.is_empty() && st.swirls.is_empty() && st.flights.is_empty();
    let want = if empty { Visibility::Hidden } else { Visibility::Inherited };
    if *vis != want {
        *vis = want;
    }
    if empty {
        return;
    }
    let ground_at = |x: f32, z: f32| snap.0.terrain.height_at(x, z).max(snap.0.params.water_level);
    let now = time.elapsed_secs_f64();
    let sway = sway(now);
    let cam_pos = cam.translation;
    // Built around the camera, whose numbers are small there.
    tf.translation = cam_pos;
    let mut buf = Buf { origin: cam_pos, right: cam.right().as_vec3(), up: cam.up().as_vec3(), ahead: cam.forward().as_vec3(), ..default() };
    // The fires lighting the smoke around them: where, their light and how far it reaches.
    let mut fires: Vec<(Vec3, Vec3, f32)> = st.miracles.iter().filter(|m| m.glow != Vec3::ZERO).map(|m| (m.at + Vec3::Y, m.glow, m.reach)).collect();
    // Each meteor's blazing head, and the streak it burns down the sky.
    for f in st.flights.iter().filter(|f| f.chunk.is_none()) {
        let u = (since(now, f.t0) / FALL).clamp(0.0, 1.0);
        let (pos, back) = (f.at(u), (f.from - f.to).normalize());
        let tail = 70.0f32.min(pos.distance(f.from));
        let left = f.hit.map_or(1.0, |t| (1.0 - since(now, t) / STREAK).clamp(0.0, 1.0));
        buf.ribbon(pos, pos + back * tail, [2.4, 0.5], 0.004, Vec4::new(5.0, 1.9, 0.5, 0.8 * left), sway * 3.0);
        buf.ribbon(pos, pos + back * tail * 0.4, [1.5, 0.3], 0.003, Vec4::new(8.0, 6.0, 3.5, left), sway * 5.0);
        if f.hit.is_some() {
            continue;
        }
        buf.sprite(Look::Glow, pos, 2.6, 2.6, Vec4::new(10.0, 8.0, 5.5, 1.0), 0.5, 0.0, 0.0, Vec3::ZERO);
        buf.sprite(Look::Glow, pos, 9.0, 9.0, Vec4::new(3.0, 1.5, 0.5, 0.45), 0.5, 0.0, 0.0, Vec3::ZERO);
        fires.push((pos, Vec3::new(3.0, 1.4, 0.5), 6.0));
    }
    // Each totem's reach, a line of light over the ground, and the haze of light round its head.
    for t in &st.totems {
        let (pos, c) = (t.pos, totem_color(t.kind));
        let age = since(now, t.born);
        let (sunk, bright) = t.state(now);
        let grown = 1.0 - (1.0 - (age / 1.6).min(1.0)).powi(3);
        let wide = (0.0022 * pos.distance(cam_pos)).max(0.28);
        let beat = (0.34 + 0.1 * (sway * 1.6).sin()) * bright;
        buf.ring(pos, evolve_sim::acts::TOTEM_REACH * grown, wide, (c * 1.3).extend(beat), 0.0, &ground_at);
        let head = pos + Vec3::Y * (HEAD - sunk);
        buf.sprite(Look::Glow, head, 1.7, 1.7, (c * 0.9).extend(0.5 * bright), 0.5, 0.0, 0.0, Vec3::ZERO);
    }
    for m in &st.miracles {
        let age = since(now, m.t0);
        // A ring over the ground: how far out, how wide, its color and how much of it is dust.
        let spread = |secs: f32, to: f32| {
            let t = (age / secs).clamp(0.0, 1.0);
            (to * (1.0 - (1.0 - t).powi(3)), (1.0 - t) * (1.0 - t))
        };
        let foot = m.at - Vec3::Y * m.size;
        let (shaft, halo, color, height) = match m.kind {
            Kind::Blessing => {
                let e = envelope(age, 0.4, 2.0, m.kind.length());
                let pulse = 1.0 + 0.15 * (age * 5.0).sin();
                let (r, a) = spread(1.6, m.size * 3.0 + 3.0);
                buf.ring(foot, r, 1.2 + 0.2 * r, Vec4::new(2.4, 1.5, 0.4, 0.7 * a), 0.0, &ground_at);
                (e, e * pulse, Vec3::new(2.4, 1.6, 0.45), 160.0)
            }
            Kind::Ascension => {
                let e = envelope(age, 0.15, 2.2, m.kind.length());
                let (r, a) = spread(0.9, m.size * 3.0 + 3.0);
                buf.ring(foot, r, 1.0 + 0.2 * r, Vec4::new(2.2, 2.4, 2.9, 0.7 * a), 0.0, &ground_at);
                (e, (1.0 - age).max(0.0) * 2.0, Vec3::new(2.2, 2.4, 2.9), 200.0)
            }
            // The bolt, in a few flickering strokes, its flash and the glow of the fire. (The sky
            // lighting up is weather_fx.rs's.)
            Kind::Smite => {
                let stroke = |at: f32, a: f32, fade: f32| if age < at { 0.0 } else { a * (-(age - at) / fade).exp() };
                let bright = stroke(0.0, 1.0, 0.07) + stroke(0.1, 0.7, 0.05) + stroke(0.21, 0.85, 0.1);
                if bright > 0.01 {
                    for (k, line) in m.bolt.iter().enumerate() {
                        let share = if k == 0 { 1.0 } else { 0.45 };
                        buf.lightning(line, 0.9 * share, 0.012 * share, Vec4::new(0.9, 1.3, 3.0, 0.5 * bright * share));
                        buf.lightning(line, 0.09 * share, 0.0022 * share, Vec4::new(9.0, 10.0, 13.0, bright.min(1.0)));
                    }
                }
                let burn = (1.0 - age / (m.kind.length() - 0.9)).clamp(0.0, 1.0).sqrt();
                let (r, a) = spread(0.5, m.size * 4.0 + 4.0);
                buf.ring(foot, r, 1.0 + 0.3 * r, Vec4::new(2.4, 2.2, 2.0, 0.6 * a), 0.0, &ground_at);
                let flash = (-age / 0.09).exp();
                let wide = 3.0 + 2.0 * m.size;
                buf.sprite(Look::Glow, m.at, wide, wide, Vec4::new(6.0, 6.2, 7.5, flash), 0.5, 0.0, 0.0, Vec3::ZERO);
                (0.0, burn * flicker(age) * 0.6, Vec3::new(2.5, 0.8, 0.15), 0.0)
            }
            Kind::Landfall => {
                let (r, a) = spread(1.0, m.size * 2.1);
                buf.ring(m.at, r.max(m.size), 3.0 + 0.2 * r, Vec4::new(0.55, 0.47, 0.37, 0.75 * a), 1.0, &ground_at);
                (0.0, 0.0, Vec3::ZERO, 0.0)
            }
            Kind::Manna => {
                let e = envelope(age, 0.3, 1.5, m.kind.length());
                let (r, a) = spread(1.8, m.size + 3.0);
                buf.ring(foot + Vec3::Y * m.size, r, 1.4 + 0.2 * r, Vec4::new(2.4, 1.6, 0.5, 0.7 * a), 0.0, &ground_at);
                // A pool of light over the spot.
                buf.ring(foot + Vec3::Y * m.size, m.size * 0.7, m.size * 0.7, Vec4::new(1.6, 1.1, 0.4, 0.3 * e), -1.0, &ground_at);
                (e * 0.85, 0.0, Vec3::new(2.4, 1.7, 0.6), 120.0)
            }
            // The flash of the impact, a moment wide, and its shock racing out over the ground.
            Kind::Impact => {
                let flash = (-age / 0.11).exp();
                if flash > 0.01 {
                    let wide = 9.0 + 12.0 * (1.0 - flash);
                    buf.sprite(Look::Glow, m.at + Vec3::Y * 2.0, wide, wide, Vec4::new(10.0, 8.0, 5.0, flash), 0.5, 0.0, 0.0, Vec3::ZERO);
                }
                let (r, a) = spread(0.8, m.size * 1.7);
                buf.ring(m.at, r, 2.5 + 0.18 * r, Vec4::new(1.0, 0.8, 0.58, 0.7 * a), 0.7, &ground_at);
                let burn = ((m.kind.length() - 1.8 - age) / (m.kind.length() - 2.3)).clamp(0.0, 1.0).sqrt();
                let c = evolve_sim::acts::CRATER * 1.8;
                buf.sprite(Look::Glow, m.at + Vec3::Y, c, c, Vec4::new(2.2, 0.7, 0.12, 0.45 * burn * flicker(age)), 0.5, 0.0, 0.0, Vec3::ZERO);
                (0.0, 0.0, Vec3::ZERO, 0.0)
            }
        };
        if halo > 0.0 {
            let wide = m.size * 2.2 + 0.8;
            buf.sprite(Look::Glow, m.at, wide, wide, (color * 0.6).extend(halo.min(1.5) * 0.55), 0.5, 0.0, 0.0, Vec3::ZERO);
        }
        if shaft > 0.0 {
            // Widening and fading on its way up. (Manna's size is the spread of its food; its shaft
            // is narrower.)
            let w = if m.kind == Kind::Manna { 3.2 } else { m.size * 1.6 + 0.8 };
            buf.ribbon(foot, foot + Vec3::Y * height, [w, w * 2.5], 0.011, color.extend(shaft), (now % 3600.0) as f32 * 0.25);
        }
    }
    // Everything in the air, and the whirlwinds' funnels, farthest first.
    let ahead = buf.ahead;
    let mut order: Vec<(f32, Flying)> = Vec::with_capacity(st.sparks.len() + st.swirls.len());
    order.extend(st.sparks.iter().map(|p| ((p.pos - cam_pos).dot(ahead), Flying::Spark(p))));
    for p in &st.swirls {
        let ([x, z], s) = (p.axis, p.strength);
        let r = funnel(p.height) * p.out;
        // The funnel leans and snakes as it goes.
        let bend = p.height * 0.05;
        let (bx, bz) = ((sway * 1.1 + p.height * 0.13).sin() * bend, (sway * 0.9 + p.height * 0.11).cos() * bend);
        let pos = Vec3::new(x + bx + p.angle.cos() * r, ground_at(x, z) + p.height, z + bz + p.angle.sin() * r);
        order.push(((pos - cam_pos).dot(ahead), Flying::Swirl(p, pos, s)));
    }
    // What is behind the camera isn't seen.
    order.retain(|(d, _)| *d > -4.0);
    order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let lit = |pos: Vec3| fires.iter().fold(Vec3::ZERO, |sum, (at, light, reach)| sum + *light / (1.0 + 4.0 * pos.distance_squared(*at) / (reach * reach)));
    for (d, it) in &order {
        // Smoke right at the eye would only hide everything.
        let near = ((d - 0.4) / 2.5).clamp(0.0, 1.0);
        match it {
            Flying::Swirl(p, pos, s) => {
                let u = (p.age / p.life).clamp(0.0, 1.0);
                let fade = (u * 6.0).min(1.0) * (1.0 - u) * s.max(0.2) * near;
                buf.sprite(p.look, *pos, p.size, p.size, p.color * Vec4::new(1.0, 1.0, 1.0, fade), p.seed, 0.4 * u, if p.look == Look::Rock { p.angle } else { 0.0 }, lit(*pos));
            }
            Flying::Spark(p) => {
                let u = (p.age / p.life).clamp(0.0, 1.0);
                match p.look {
                    Look::Smoke => {
                        // Quick to swell and then slower; thickening over its first moments, not there at once.
                        let grown = 1.0 - (1.0 - u) * (1.0 - u);
                        let size = p.size[0] + (p.size[1] - p.size[0]) * grown;
                        let mut c = p.color[0].lerp(p.color[1], u);
                        c.w *= (p.age / (0.12 * p.life).min(0.3)).min(1.0) * near;
                        let heat = p.heat * (-p.age / p.cool).exp();
                        buf.sprite(p.look, p.pos, size, size, c, p.seed, u, heat, lit(p.pos));
                    }
                    Look::Rock => {
                        // Lying still, it sinks away instead of vanishing.
                        let size = p.size[0] * ((1.0 - u) * 5.0).min(1.0);
                        buf.sprite(p.look, p.pos, size, size, p.color[0], p.seed, u, p.age * 6.0 * (p.seed - 0.3), lit(p.pos));
                    }
                    Look::Flame => {
                        let size = p.size[0] + (p.size[1] - p.size[0]) * u;
                        let mut c = p.color[0].lerp(p.color[1], u);
                        c.w *= (u * 8.0).min(1.0) * ((1.0 - u) * 3.0).min(1.0) * near;
                        buf.sprite(p.look, p.pos + Vec3::Y * size * 0.5, size, size * 1.7, c, p.seed, u, 0.0, Vec3::ZERO);
                    }
                    _ => {
                        let size = p.size[0] + (p.size[1] - p.size[0]) * u;
                        // Bright for most of its life, then gone.
                        let c = p.color[0].lerp(p.color[1], u * u);
                        if p.trail > 0.0 {
                            buf.streak(p.look, p.pos, p.vel * p.trail, size, c);
                        } else {
                            buf.sprite(p.look, p.pos, size, size, c, p.seed, u, 0.0, Vec3::ZERO);
                        }
                    }
                }
            }
        }
    }
    if let Some(m) = meshes.get_mut(&st.mesh) {
        buf.write(m);
    }
}

/// Something in the air, for sorting.
enum Flying<'a> {
    Spark(&'a Spark),
    /// A bit of a funnel, where it is, and how strong its whirlwind is.
    Swirl(&'a Swirl, Vec3, f32),
}

/// Vertices for the miracle mesh, relative to `origin` (the camera). Must match miracle.wgsl.
#[derive(Default)]
struct Buf {
    origin: Vec3,
    right: Vec3,
    up: Vec3,
    ahead: Vec3,
    positions: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    uvs: Vec<[f32; 2]>,
    /// Look and seed, age, heat, size.
    more: Vec<[f32; 4]>,
    /// The light of fires falling on it.
    glow: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

impl Buf {
    fn vertex(&mut self, at: Vec3, color: Vec4, uv: [f32; 2], more: [f32; 4], glow: Vec3) {
        self.positions.push((at - self.origin).to_array());
        self.colors.push(color.to_array());
        self.uvs.push(uv);
        self.more.push(more);
        self.glow.push(glow.to_array());
    }

    /// Joins `rows` rows of `width` vertices each, from vertex `start` on, into a sheet.
    fn grid(&mut self, start: u32, rows: u32, width: u32) {
        for r in 0..rows - 1 {
            for i in 0..width - 1 {
                let a = start + r * width + i;
                self.indices.extend_from_slice(&[a, a + 1, a + width, a + 1, a + width + 1, a + width]);
            }
        }
    }

    /// A flat sprite between two half axes. From afar nothing gets thinner than about a pixel and a
    /// half, only fainter, so sparks are seen across the island and don't twinkle.
    #[allow(clippy::too_many_arguments)]
    fn plane(&mut self, look: Look, c: Vec3, x: Vec3, y: Vec3, color: Vec4, seed: f32, u: f32, heat: f32, glow: Vec3) {
        if color.w < 0.003 {
            return;
        }
        let half = x.length().max(1e-4);
        let grow = (0.0014 * c.distance(self.origin) / half).max(1.0);
        let color = color.truncate().extend(color.w / grow);
        let (x, y) = (x * grow, y * if y.length() < half * grow { grow } else { 1.0 });
        let more = [look as i32 as f32 + seed.clamp(0.0, 0.999), u, heat, half * grow];
        let b = self.positions.len() as u32;
        for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            self.vertex(c + x * dx + y * dy, color, [dx, dy], more, glow);
        }
        self.indices.extend_from_slice(&[b, b + 1, b + 2, b + 1, b + 3, b + 2]);
    }

    /// A sprite facing the camera, `half` wide and `tall` high each way from its middle.
    #[allow(clippy::too_many_arguments)]
    fn sprite(&mut self, look: Look, c: Vec3, half: f32, tall: f32, color: Vec4, seed: f32, u: f32, heat: f32, glow: Vec3) {
        self.plane(look, c, self.right * half, self.up * tall, color, seed, u, heat, glow);
    }

    /// A spark or a drop drawn out along the way it flies.
    fn streak(&mut self, look: Look, c: Vec3, way: Vec3, half: f32, color: Vec4) {
        let way = way - self.ahead * way.dot(self.ahead);
        let long = way.length();
        let y = if long > 1e-3 { way / long } else { self.up };
        let x = self.ahead.cross(y);
        self.plane(look, c, x * half, y * (half + long), color, 0.5, 0.0, 0.0, Vec3::ZERO);
    }

    /// A shaft of light between two points, `wide` (half) at its ends, brightest at the first and
    /// gone at the second. `least` is how thin it may look, as a share of its distance; `clock`
    /// moves the rays in it.
    fn ribbon(&mut self, from: Vec3, to: Vec3, wide: [f32; 2], least: f32, color: Vec4, clock: f32) {
        const ROWS: u32 = 12;
        let start = self.positions.len() as u32;
        let along = (to - from).normalize_or(Vec3::Y);
        for i in 0..=ROWS {
            let f = i as f32 / ROWS as f32;
            let p = from.lerp(to, f * f);
            let to_cam = self.origin - p;
            let w = (wide[0] + (wide[1] - wide[0]) * f).max(least * to_cam.length() * if wide[1] < wide[0] { 1.0 - f } else { 1.0 });
            let side = along.cross(to_cam).normalize_or(Vec3::X) * w;
            // A little soft at the very start.
            let c = color.truncate().extend(color.w * (1.0 - f).powf(1.5) * (f * 12.0).clamp(0.35, 1.0));
            for x in [-1.0, 1.0] {
                self.vertex(p + side * x, c, [x, f], [Look::Shaft as i32 as f32 + 0.5, clock, 1.0, w], Vec3::ZERO);
            }
        }
        self.grid(start, ROWS + 1, 2);
    }

    /// A jagged line of light, `wide` (half) but never thinner than `least` of its distance.
    fn lightning(&mut self, line: &[Vec3], wide: f32, least: f32, color: Vec4) {
        let start = self.positions.len() as u32;
        for (i, &p) in line.iter().enumerate() {
            let along = line[(i + 1).min(line.len() - 1)] - line[i.saturating_sub(1)];
            let to_cam = self.origin - p;
            let w = wide.max(least * to_cam.length());
            let side = along.cross(to_cam).normalize_or(Vec3::X) * w;
            for x in [-1.0, 1.0] {
                self.vertex(p + side * x, color, [x, 0.0], [Look::Shaft as i32 as f32 + 0.5, 0.0, 0.0, w], Vec3::ZERO);
            }
        }
        self.grid(start, line.len() as u32, 2);
    }

    /// A ring lying over the ground around `at`, its front `r` out and `wide` across. `dust` is how
    /// much of it is dust (the rest is light).
    /// Below zero, it is a pool of light instead, filled in from the middle to `r + wide`.
    fn ring(&mut self, at: Vec3, r: f32, wide: f32, color: Vec4, dust: f32, ground: &dyn Fn(f32, f32) -> f32) {
        if color.w < 0.004 {
            return;
        }
        const AROUND: u32 = 72;
        const ACROSS: u32 = 5;
        let start = self.positions.len() as u32;
        for i in 0..=AROUND {
            let turn = i as f32 / AROUND as f32;
            let (sin, cos) = (turn * std::f32::consts::TAU).sin_cos();
            for k in 0..=ACROSS {
                let x = k as f32 / ACROSS as f32 * 2.0 - 1.0;
                let d = (r + x * wide).max(0.0);
                let (px, pz) = (at.x + cos * d, at.z + sin * d);
                // Lifted off the ground, more the farther the eye, so slopes don't cut through it.
                let p = Vec3::new(px, ground(px, pz) + 0.25 + 0.06 * wide, pz);
                // It dies out up and down steep ground, and off the edge of the map.
                let level = 1.0 - ((p.y - at.y).abs() / (4.0 + 0.4 * d)).min(1.0);
                self.vertex(p, color * Vec4::new(1.0, 1.0, 1.0, level), [x, turn], [Look::Ring as i32 as f32 + 0.5, 0.0, dust, wide], Vec3::ZERO);
            }
        }
        self.grid(start, AROUND + 1, ACROSS + 1);
    }

    fn write(self, m: &mut Mesh) {
        m.insert_attribute(Mesh::ATTRIBUTE_POSITION, self.positions);
        m.insert_attribute(Mesh::ATTRIBUTE_NORMAL, self.glow);
        m.insert_attribute(Mesh::ATTRIBUTE_COLOR, self.colors);
        m.insert_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs);
        m.insert_attribute(Mesh::ATTRIBUTE_TANGENT, self.more);
        m.insert_indices(Indices::U32(self.indices));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_totem_comes_up_and_goes_down_out_of_sight() {
        let e = Entity::PLACEHOLDER;
        let mut t = Totem { pos: Vec3::ZERO, kind: TotemKind::Love, ents: [e; 3], born: 10.0, razed: None };
        let (sunk, bright) = t.state(10.0);
        assert!(sunk > HEAD + 0.8 && bright == 0.0, "it starts below the ground, dark");
        assert_eq!(t.state(12.0), (0.0, 1.0));
        t.razed = Some(20.0);
        assert_eq!(t.state(20.0), (0.0, 1.0), "and goes from where it stood");
        let (sunk, bright) = t.state(20.0 + RAZE as f64);
        assert!(sunk > HEAD + 0.8 && bright == 0.0);
    }

    #[test]
    fn the_wave_is_wider_than_the_world_is_across() {
        for world in [220.0, 490.0, 800.0] {
            // Up to where its ends begin to sink away.
            assert!(wave_span(world) * 0.6 > world, "{world}");
        }
    }

    #[test]
    fn a_part_touches_the_ground_with_its_lowest_end() {
        let turned = (Vec3::Y, Quat::from_rotation_z(0.5));
        let low = lowest(PartShape::Capsule { half_height: 0.4, radius: 0.1 }, turned);
        assert!((low.y - (1.0 - 0.4 * 0.5f32.cos() - 0.1)).abs() < 1e-5 && low.x > 0.1, "{low}");
        let low = lowest(PartShape::Box { half: [0.3, 0.1, 0.1] }, (Vec3::Y, Quat::IDENTITY));
        assert!((low.y - 0.9).abs() < 1e-5);
    }
}
