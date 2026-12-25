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

use evolve_sim::body::PartShape;
use evolve_sim::snapshot::PartView;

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
    /// What shows of how it's doing (see `Look`).
    state: Vec4,
    /// How open its mouth is, 0..1, and how much its glow colours its body (the rest is spare).
    face: Vec4,
}

/// Mirrored in skin.wgsl.
#[derive(Clone, Default, ShaderType)]
struct SkinUniform {
    pattern: Vec4,
    state: Vec4,
    face: Vec4,
}

impl From<&SkinExt> for SkinUniform {
    fn from(s: &SkinExt) -> Self {
        Self { pattern: s.pattern, state: s.state, face: s.face }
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
            state: Vec4::ZERO,
            face: Vec4::ZERO,
        }
    }
}

/// How a creature looks just now.
#[derive(Clone, Copy, PartialEq)]
pub struct Look {
    pub color: [f32; 3],
    glow: [f32; 3],
    state: Vec4,
    jaw: f32,
    tint: f32,
}

impl Look {
    /// `health` is 0..1, `wet` as `wetness` gives it, and `plain` tones the markings down, for
    /// when the colour stands for a number to be read off. `beat` is how often the glow pulses a
    /// second (0: it's steady).
    pub fn new(color: [f32; 3], glow: [f32; 3], beat: f32, health: f32, wet: f32, plain: bool) -> Self {
        // The first scratches don't show.
        let hurt = (0.9 - health) / 0.9;
        Self { color, glow, state: Vec4::new(hurt, wet, if plain { 0.45 } else { 1.0 }, beat), jaw: 0.0, tint: 0.0 }
    }

    /// The same with its glow, and its mouth as open, as its mood has them.
    pub fn moody(self, mood: &Mood) -> Self {
        let (glow, beat, tint) = mood.light();
        Self { glow, state: self.state.with_w(beat), jaw: mood.jaw, tint, ..self }
    }

    /// What of it goes into the material's `face`.
    fn face(&self) -> Vec4 {
        Vec4::new(self.jaw, self.tint, 0.0, 0.0)
    }

    /// In steps, each too small to see: every change sends the material to the graphics card
    /// again. Creatures (`id`) take them at different times, or a shower would send them all in
    /// one frame.
    pub fn stepped(self, id: u64) -> Self {
        let early = pick(id, 64) as f32 / 64.0;
        let step = |x: f32, n: f32| (x.clamp(0.0, 1.0) * n + early).floor().min(n) / n;
        let near = |x: f32, n: f32| (x * n).round() / n;
        Self {
            color: self.color.map(|x| near(x.clamp(0.0, 1.0), 48.0)),
            glow: self.glow.map(|x| near(x, 10.0)),
            state: Vec4::new(step(self.state.x, 24.0), step(self.state.y, 16.0), self.state.z, self.state.w),
            jaw: near(self.jaw, 12.0),
            tint: near(self.tint, 25.0),
        }
    }
}

/// What a creature is doing just now, as far as its face shows it.
#[derive(Clone, Copy, Default)]
pub struct Doing {
    pub blessed: bool,
    pub biting: bool,
    pub mating: bool,
    pub drowning: bool,
    /// How loudly it calls, 0..1.
    pub call: f32,
    pub energy: f32,
    pub health: f32,
    /// All it has eaten so far.
    pub eaten: f32,
    /// How fast it goes, m/s, and which way up and round it is.
    pub going: Vec3,
    pub facing: Quat,
    /// The way to whoever it is biting.
    pub prey: Option<Vec3>,
}

/// A creature's face, following what it does: nothing in it snaps on or off, and what the
/// simulation flags for a third of a second shows for about as long at 8x too, instead of flashing.
#[derive(Clone, Copy, Debug)]
pub struct Mood {
    /// How strongly it glows for each: blessed, biting, mating, drowning, 0..1.
    glows: [f32; 4],
    /// How open its mouth is, 0..1.
    pub jaw: f32,
    /// How far up its eyelids are when it isn't blinking, 0..1.
    pub lids: f32,
    /// Where it looks, in radians round (positive to its left) and up from straight ahead.
    pub gaze: Vec2,
    /// Which way it has been going lately, m/s.
    going: Vec3,
    /// What it had eaten, and how long its jaws still work at the last bite, s.
    eaten: f32,
    chewing: f32,
}

/// The glows' colours, blooming in the light of the HDR camera, how often each beats a second, and
/// how much it colours the body.
const GLOWS: [([f32; 3], f32, f32); 4] = [
    // The blessing of heaven: golden.
    ([2.4, 1.6, 0.4], 0.0, 0.4),
    ([2.2, 0.08, 0.03], 0.0, 0.4),
    ([1.7, 0.3, 1.0], 1.0, 0.4),
    // Paler than the water it's in, and round its edges only: a body of the water's own colour
    // looked like glass there.
    ([0.25, 0.9, 1.7], 1.4, 0.08),
];

/// How far `x` gets on its way to `to` in `dt` s, at `rate` a second.
fn eased(x: f32, to: f32, rate: f32, dt: f32) -> f32 {
    x + (to - x) * (1.0 - (-rate * dt).exp())
}

impl Mood {
    /// How far its eyes turn, round and up.
    const TURN: Vec2 = Vec2::new(0.55, 0.35);

    /// One that has been at it a while, for creatures there when a world is loaded.
    pub fn new(d: &Doing) -> Self {
        let mut m = Self { glows: [0.0; 4], jaw: 0.0, lids: 1.0, gaze: Vec2::ZERO, going: d.going, eaten: d.eaten, chewing: 0.0 };
        m.step(d, 1e3, 0.0);
        m.chewing = 0.0;
        m
    }

    /// `dt` seconds on; `life` is the clock it chews by.
    pub fn step(&mut self, d: &Doing, dt: f32, life: f64) {
        let on = |b: bool| b as u8 as f32;
        let mut brightest = false;
        for (g, want) in self.glows.iter_mut().zip([d.blessed, d.biting, d.mating, d.drowning]) {
            // One at a time, as the first says most.
            let to = on(want && !brightest);
            brightest |= want;
            *g = eased(*g, to, if to > *g { 18.0 } else { 5.0 }, dt);
            if (*g - to).abs() < 0.02 {
                *g = to;
            }
        }
        if d.eaten > self.eaten + 1e-4 {
            self.chewing = 0.7;
        }
        self.eaten = d.eaten;
        let chew = if self.chewing > 0.0 { 0.12 + 0.38 * (0.5 - 0.5 * (life * std::f64::consts::TAU * 2.2).cos() as f32) } else { 0.0 };
        self.chewing = (self.chewing - dt).max(0.0);
        let jaw = if d.biting { 1.0 } else { chew.max(0.8 * d.call.min(1.0)).max(0.45 * on(d.drowning)) };
        self.jaw = eased(self.jaw, jaw, if jaw > self.jaw { 22.0 } else { 11.0 }, dt);

        // Its eyelids droop as its strength runs out.
        let left = (d.energy / 0.3).min(d.health / 0.35).clamp(0.0, 1.0);
        let lids = if d.drowning || d.biting { 1.0 } else { 0.4 + 0.6 * left };
        self.lids = eased(self.lids, lids, 2.0, dt);

        // It looks where it's going, or at what it bites. The way it goes is taken over a while, and
        // its body may roll and pitch under it: the eyes keep to the way.
        self.going += (d.going - self.going) * (1.0 - (-2.5 * dt).exp());
        let way = d.prey.or((self.going.length() > 0.12).then_some(self.going)).map(|w| d.facing.inverse() * w.normalize_or_zero());
        let gaze = way.map_or(Vec2::ZERO, |w| (Vec2::new(-w.z, w.y) * Vec2::new(1.0, 0.7)).clamp(-Self::TURN, Self::TURN));
        self.gaze += (gaze - self.gaze) * (1.0 - (-9.0 * dt).exp());
    }

    /// Which way it has been going lately, m/s.
    pub fn going(&self) -> Vec3 {
        self.going
    }

    /// Its glow, how often that beats a second, and how much it colours the body.
    fn light(&self) -> ([f32; 3], f32, f32) {
        let (mut sum, mut tint) = (Vec3::ZERO, 0.0f32);
        let mut most = (0.0, 0.0);
        for (&g, (color, beat, tints)) in self.glows.iter().zip(GLOWS) {
            sum += Vec3::from_array(color) * g;
            tint = tint.max(tints * g);
            if g > most.0 {
                most = (g, beat);
            }
        }
        (sum.to_array(), most.1, tint)
    }
}

/// How wet a creature is, 0..1, `dt` seconds after it was `before`: water and rain wet it at once,
/// and it takes a while to dry.
pub fn wetness(before: f32, in_water: f32, rain: f32, dt: f32) -> f32 {
    const DRYING: f32 = 12.0;
    (before - dt / DRYING).max((in_water * 3.0).min(1.0)).max(0.8 * rain)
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
    pub fn add(&mut self, look: Look, markings: SkinExt) -> Hide {
        let mut base = StandardMaterial {
            perceptual_roughness: 0.48,
            ..default()
        };
        paint(&mut base, &look);
        if self.args.raytracing {
            Hide::Plain(self.plain.add(base))
        } else {
            let extension = SkinExt { state: look.state, face: look.face(), ..markings };
            Hide::Skin(self.skins.add(ExtendedMaterial { base, extension }))
        }
    }

    pub fn set(&mut self, hide: &Hide, look: &Look) {
        match hide {
            Hide::Skin(h) => {
                if let Some(m) = self.skins.get_mut(h) {
                    paint(&mut m.base, look);
                    m.extension.state = look.state;
                    m.extension.face = look.face();
                }
            }
            Hide::Plain(h) => {
                if let Some(m) = self.plain.get_mut(h) {
                    paint(m, look);
                }
            }
        }
    }

    pub fn remove(&mut self, hide: &Hide) {
        match hide {
            Hide::Skin(h) => drop(self.skins.remove(h)),
            Hide::Plain(h) => drop(self.plain.remove(h)),
        }
    }
}

fn paint(m: &mut StandardMaterial, look: &Look) {
    m.base_color = Color::srgb_from_array(look.color);
    m.emissive = LinearRgba::rgb(look.glow[0], look.glow[1], look.glow[2]);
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

/// Tells the skin shader what each point is part of: (1 on a limb and -1 on the head, how far
/// along the limb from the joint), in the texture coordinates, which nothing else uses.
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

/// The spine's segments: a unit box, scaled to size.
pub fn trunk_mesh() -> Mesh {
    let (p, n, t) = rounded_box(3, ROUND);
    mark(mesh(p, n, t), |p| [0.0, p.x + 0.5])
}

/// The torso, which is also the head: the same box, marked for the shader to put a mouth on.
pub fn head_mesh() -> Mesh {
    let (p, n, t) = rounded_box(3, ROUND);
    mark(mesh(p, n, t), |p| [-1.0, p.x + 0.5])
}

/// A limb's flat oar blade: a unit box, scaled to size, its tip toward +y.
pub fn paddle_mesh() -> Mesh {
    let (p, n, t) = rounded_box(3, ROUND);
    mark(mesh(p, n, t), |p| [1.0, p.y + 0.5])
}

/// Whether a box part is an oar blade rather than a piece of the trunk. The spine's segments are
/// the torso (`body[0]`) made narrower, as high for their width as it is unless that would be too
/// thin (see `body::body_plan`); blades have their own proportions.
pub fn is_paddle(part: usize, half: [f32; 3], body: &[PartView]) -> bool {
    /// The thinnest a spine segment gets, half its width.
    const THINNEST: f32 = 0.03;
    let Some(PartShape::Box { half: torso }) = body.first().map(|p| p.shape) else { return part > 0 };
    let taper = (half[1] / torso[1]).min(half[2] / torso[2]);
    part > 0 && [1, 2].iter().any(|&i| (half[i] - (torso[i] * taper).max(THINNEST)).abs() > 1e-4)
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
pub fn grown(shape: PartShape, w: f32) -> Vec3 {
    match shape {
        PartShape::Box { half } => Vec3::from_array(half) * 2.0 + 2.0 * w,
        PartShape::Capsule { half_height, radius } => {
            let across = (radius + w) / radius;
            Vec3::new(across, (half_height + radius + w) / (half_height + radius), across)
        }
    }
}

/// Where a creature's eye sits on its torso (`side` is -1 or 1), a little outward and up of
/// ahead, turned to look `gaze` away from there (see `Mood`).
pub fn eye_transform(half: [f32; 3], side: f32, gaze: Vec2) -> Transform {
    let h = Vec3::from_array(half);
    let r = (h.y.min(h.z) * 0.46).clamp(0.035, 0.11);
    let look = Quat::from_rotation_y(gaze.x) * Quat::from_rotation_z(gaze.y);
    Transform::from_xyz(h.x - 0.15 * r, h.y * 0.4, side * h.z * 0.45)
        .with_rotation(look * Quat::from_rotation_y(-side * 0.45) * Quat::from_rotation_z(0.22))
        .with_scale(Vec3::splat(r))
}

/// The upper eyelid of the same eye, `open` 0..1: shut, its edge is below the pupil; wide open,
/// it's a rim over the iris. It stays put while the eye turns under it.
pub fn lid_transform(half: [f32; 3], side: f32, open: f32) -> Transform {
    let eye = eye_transform(half, side, Vec2::ZERO);
    let edge = -1.1 + 2.0 * open.clamp(0.0, 1.0);
    eye.with_rotation(eye.rotation * Quat::from_rotation_z(edge))
}

/// Half a hollow ball round an eye of radius 1, its edge level and the hollow side down: an
/// eyelid, in the creature's own skin.
pub fn lid_mesh() -> Mesh {
    const ROUND: u32 = 18;
    // Rings from the top down to the edge, and in over it, so it has some thickness.
    let rings: Vec<(f32, f32)> = (0..=6).map(|k| (k as f32 * 15.0, 1.08)).chain([(93.0, 1.05), (93.0, 0.98)]).collect();
    let (mut at, mut normals, mut tris) = (Vec::new(), Vec::new(), Vec::new());
    for &(deg, r) in &rings {
        let (s, c) = f32::to_radians(deg).sin_cos();
        for k in 0..ROUND {
            let a = k as f32 * std::f32::consts::TAU / ROUND as f32;
            let d = Vec3::new(s * a.cos(), c, s * a.sin());
            at.push(d * r);
            normals.push(d);
        }
    }
    for i in 0..rings.len() as u32 - 1 {
        for k in 0..ROUND {
            let next = (k + 1) % ROUND;
            let (a, b) = (i * ROUND + k, (i + 1) * ROUND + k);
            let (c, d) = ((i + 1) * ROUND + next, i * ROUND + next);
            tris.extend([a, c, b, a, d, c]);
        }
    }
    // Marked as a bit of the trunk's middle, which has nothing of its own.
    mark(mesh(at, normals, tris), |_| [0.0, 0.5])
}

/// How open the eyes of creature `id` are, 0..1: shut for a moment every few seconds, each
/// creature to its own rhythm.
pub fn eyes_open(id: u64, now: f64) -> f32 {
    let every = 3.0 + pick(id, 97) as f64 * 0.04;
    let t = (now + pick(id, 1009) as f64).rem_euclid(every);
    const BLINK: f64 = 0.2;
    if t >= BLINK {
        return 1.0;
    }
    // Down quickly, shut for a moment, and up.
    let u = (t / BLINK) as f32;
    (1.0 - u / 0.3).max((u - 0.5) / 0.5).clamp(0.0, 1.0)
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

/// A round bone (or anything else long and thin) along a line of points.
fn tube(line: &[Vec3], radius: impl Fn(f32) -> f32) -> Mesh {
    const ROUND: u32 = 8;
    let (mut at, mut normals, mut tris) = (Vec::new(), Vec::new(), Vec::new());
    let last = line.len() - 1;
    for (i, &p) in line.iter().enumerate() {
        let ahead = (line[(i + 1).min(last)] - line[i.saturating_sub(1)]).normalize();
        let (u, v) = ahead.any_orthonormal_pair();
        for k in 0..ROUND {
            let a = k as f32 * std::f32::consts::TAU / ROUND as f32;
            let out = u * a.cos() + v * a.sin();
            at.push(p + out * radius(i as f32 / last as f32));
            normals.push(out);
        }
    }
    for i in 0..last as u32 {
        for k in 0..ROUND {
            let next = (k + 1) % ROUND;
            let (a, b) = (i * ROUND + k, (i + 1) * ROUND + k);
            let (c, d) = ((i + 1) * ROUND + next, i * ROUND + next);
            tris.extend([a, d, c, a, c, b]);
        }
    }
    mesh(at, normals, tris)
}

/// Moves each point of a shape, and shades it anew.
fn bent(mut m: Mesh, f: impl Fn(Vec3) -> Vec3) -> Mesh {
    let at: Vec<[f32; 3]> = points(&m).into_iter().map(|p| f(p).to_array()).collect();
    m.insert_attribute(Mesh::ATTRIBUTE_POSITION, at);
    m.compute_smooth_normals();
    m
}

/// Where the ground is under a piece of meat about 1 across, before sync.rs flattens it.
const MEAT_FLOOR: f32 = -0.25;

/// Pieces of meat about 1 across, each of a shape that says so from a distance: a haunch with the
/// bone sticking out, a rib cage, and a cut steak with its rim of fat. Mostly red, which is all
/// that can be told from far off.
pub fn meat_meshes() -> Vec<Mesh> {
    let base = of(MEAT);
    let (lean, dark, fat) = (lin(0.74, 0.15, 0.12), lin(0.44, 0.07, 0.06), lin(0.90, 0.66, 0.54));
    let bone = lin(0.93, 0.89, 0.77);
    let ball = |detail: u32| Sphere::new(0.5).mesh().ico(detail).unwrap();
    let knob = |at: Vec3, r: f32| {
        painted(Sphere::new(r).mesh().ico(2).unwrap(), Transform::from_translation(at), base, move |_| bone)
    };
    let smooth = |a: f32, b: f32, x: f32| {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    // Thick at one end, where it was cut through, and narrowing to the bone.
    let cut = -0.36;
    let leg = bent(ball(4), |p| {
        let thin = 1.0 - 0.72 * smooth(-0.15, 0.5, p.x);
        let q = Vec3::new(p.x, p.y * thin, p.z * thin) * (1.0 + 0.04 * lumps(p, 0.7));
        Vec3::new(q.x.max(cut), q.y + 0.13, q.z * 0.9)
    });
    let leg = painted(leg, Transform::IDENTITY, base, |p| {
        if p.x < cut + 0.004 {
            // The cut face: fat round lean round bone.
            let r = Vec2::new(p.y - 0.13, p.z / 0.9).length();
            let flesh = lean.lerp(fat, smooth(0.3, 0.33, r));
            return bone.lerp(flesh, smooth(0.06, 0.08, r));
        }
        let skin = dark.lerp(lean, smooth(-0.2, 0.35, p.y));
        skin.lerp(fat, 0.4 * smooth(0.24, 0.4, p.y + 0.07 * lumps(p * 1.6, 3.0)))
    });
    let shank = painted(
        tube(&[Vec3::new(0.3, 0.13, 0.0), Vec3::new(0.7, 0.13, 0.0)], |_| 0.055),
        Transform::IDENTITY,
        base,
        |_| bone,
    );
    let haunch = merge(vec![
        leg,
        shank,
        knob(Vec3::new(0.7, 0.15, 0.06), 0.085),
        knob(Vec3::new(0.7, 0.13, -0.06), 0.085),
    ]);

    // Ribs arching over what's left of the flesh, along a backbone.
    let flesh = bent(ball(3), |p| {
        let q = Vec3::new(p.x * 0.98, p.y * 0.75, p.z * 0.82) * (1.0 + 0.09 * lumps(p, 2.9));
        q + Vec3::Y * -0.06
    });
    let mut cage = vec![painted(flesh, Transform::IDENTITY, base, |p| {
        let streak = (p.x * 15.0 + 1.5 * lumps(p, 4.0)).sin();
        dark.lerp(lean, smooth(-0.2, 0.2, p.y)).lerp(fat, 0.3 * smooth(0.6, 0.95, streak))
    })];
    for k in 0..4 {
        let x = -0.33 + 0.21 * k as f32;
        let tall = [0.62, 0.72, 0.68, 0.52][k];
        // From the backbone lying on one side, up and over.
        let line: Vec<Vec3> = (0..=10)
            .map(|i| {
                let a = 0.12 + 2.6 * i as f32 / 10.0;
                Vec3::new(x + 0.05 * a, MEAT_FLOOR + 0.1 + tall * a.sin(), -0.4 * a.cos())
            })
            .collect();
        cage.push(painted(tube(&line, |t| 0.034 * (1.0 - 0.4 * t)), Transform::IDENTITY, base, |_| bone));
        cage.push(knob(line[10], 0.021));
    }
    let spine: Vec<Vec3> = (0..=24).map(|i| Vec3::new(-0.5 + i as f32 / 24.0, -0.09, -0.4)).collect();
    cage.push(painted(tube(&spine, |t| 0.05 + 0.02 * (t * 37.7).cos()), Transform::IDENTITY, base, |_| bone));
    cage.extend([-0.5, 0.5].map(|x| knob(Vec3::new(x, -0.09, -0.4), 0.07)));
    let ribs = merge(cage);

    // A thick slice lying nearly flat (propped up at more of a slant, it hovered).
    let slab = bent(ball(4), |p| {
        let q = p * (1.0 + 0.1 * lumps(p * 0.8, 5.2));
        Vec3::new(q.x, (q.y * 1.3).clamp(-0.13, 0.13), q.z * 0.8)
    });
    let slab = painted(slab, Transform::IDENTITY, base, |p| {
        let r = Vec2::new(p.x, p.z / 0.8).length() / (1.0 + 0.1 * lumps(p * 0.8, 5.2));
        let eye = Vec2::new(p.x - 0.16, p.z - 0.06).length();
        let vein = (p.x * 17.0 + 2.4 * lumps(p * 1.5, 9.0) + p.z * 9.0).sin();
        let meat = lean.lerp(fat, 0.4 * smooth(0.86, 0.98, vein));
        let meat = meat.lerp(fat, smooth(0.42, 0.45, r));
        bone.lerp(meat, smooth(0.075, 0.095, eye))
    });
    let steak = slab.transformed_by(Transform::from_xyz(0.0, MEAT_FLOOR + 0.12, 0.0).with_rotation(Quat::from_rotation_z(0.08)));

    vec![haunch, ribs, steak]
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
        for m in [head_mesh(), trunk_mesh(), paddle_mesh()] {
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
        // (All but its edge, which faces down and in.)
        let lid = reach(&lid_mesh());
        assert!((lid - 1.08).abs().max_element() < 0.03, "{lid}");
    }

    #[test]
    fn eyes_are_mostly_open_and_do_shut() {
        let open: Vec<f32> = (0..2000).map(|k| eyes_open(42, k as f64 * 0.01)).collect();
        assert!(open.iter().filter(|&&o| o == 1.0).count() > 1800);
        assert!(open.iter().any(|&o| o < 0.3));
    }

    #[test]
    fn blades_are_told_from_the_trunk() {
        let mut rng = evolve_sim::rng::Rng::new(7);
        let params = evolve_sim::SimParams::default();
        let (mut blades, mut thin, mut spines) = (0, 0, 0);
        for _ in 0..600 {
            let mut g = evolve_sim::genome::Genome::random(&mut rng, &params);
            for _ in 0..6 {
                g.mutate(&mut rng, &params);
            }
            let plan = evolve_sim::body::body_plan(&g);
            let body: Vec<PartView> =
                plan.iter().map(|p| PartView { shape: p.shape, pos: [0.0; 3], rot: [0.0; 4] }).collect();
            for (k, p) in plan.iter().enumerate() {
                if let PartShape::Box { half } = p.shape {
                    assert_eq!(is_paddle(k, half, &body), !p.trunk, "{half:?}, torso {:?}", body[0].shape);
                    blades += !p.trunk as u32;
                    thin += (!p.trunk && half[2] >= 0.3 * half[0]) as u32;
                    spines += (p.trunk && k > 0) as u32;
                }
            }
        }
        assert!(blades > 50 && spines > 50 && thin > 0, "{blades} {spines} {thin}");
    }

    #[test]
    fn meat_lies_on_the_ground_and_stays_its_size() {
        for m in meat_meshes() {
            let r = reach(&m);
            assert!(r.max_element() < 0.8, "{r}");
            let low = points(&m).into_iter().map(|p| p.y).fold(f32::MAX, f32::min);
            assert!((-0.45..-0.1).contains(&low), "{low}");
        }
        assert!(faces_out(&tube(&[Vec3::NEG_X, Vec3::X], |_| 0.1)));
    }

    #[test]
    fn a_steak_touches_the_ground_on_every_side() {
        // With one side propped up it seemed to hover.
        let steak = points(&meat_meshes()[2]);
        for side in [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z] {
            let low = steak.iter().filter(|p| p.dot(side) > 0.2).map(|p| p.y).fold(f32::MAX, f32::min);
            assert!(low < MEAT_FLOOR + 0.05, "{side}: {low}");
        }
    }

    #[test]
    fn water_wets_at_once_and_dries_slowly() {
        let soaked = wetness(0.0, 1.0, 0.0, 0.02);
        assert_eq!(soaked, 1.0);
        let later = wetness(soaked, 0.0, 0.0, 3.0);
        assert!(later > 0.5 && later < 1.0, "{later}");
    }

    #[test]
    fn small_changes_leave_the_look_alone() {
        let at = |health, wet| Look::new([0.5; 3], [0.0; 3], 0.0, health, wet, false).stepped(3);
        assert!(at(1.0, 0.0) == at(0.97, 0.01));
        assert!(at(1.0, 0.0) != at(0.4, 0.0));
        // Dry is dry and soaked is soaked, whoever it is.
        for id in 0..50 {
            let s = |wet| Look::new([0.5; 3], [0.0; 3], 0.0, 1.0, wet, false).stepped(id).state.y;
            assert_eq!((s(0.0), s(1.0)), (0.0, 1.0));
        }
    }

    #[test]
    fn a_bite_lights_up_and_dies_down_without_flashing() {
        let calm = Doing { energy: 1.0, health: 1.0, ..default() };
        let bite = Doing { biting: true, ..calm };
        let mut m = Mood::new(&calm);
        assert_eq!(m.light().0, [0.0; 3]);
        // At 8x a bite's flash is over in two frames, and the next comes four after.
        let mut dimmest = f32::MAX;
        for k in 0..60 {
            m.step(if k % 6 < 2 { &bite } else { &calm }, 1.0 / 60.0, k as f64 / 60.0);
            if k > 30 {
                dimmest = dimmest.min(m.light().0[0]);
            }
        }
        assert!(dimmest > 0.4, "{dimmest}");
        assert!(m.jaw > 0.2);
        for k in 0..120 {
            m.step(&calm, 1.0 / 60.0, k as f64 / 60.0);
        }
        assert_eq!(m.light().0, [0.0; 3]);
        assert!(m.jaw < 0.02);
        // Drowning glows round the edges and leaves the body its own colour.
        let drowning = Mood::new(&Doing { drowning: true, ..default() }).light();
        assert!(drowning.0[2] > 1.0 && drowning.2 < 0.1);
        assert!(Mood::new(&bite).light().2 > 0.3);
    }

    #[test]
    fn eyes_look_where_it_goes_and_droop_when_it_is_spent() {
        let on = |facing: Quat, going: Vec3, energy: f32| Mood::new(&Doing { going, facing, energy, health: 1.0, ..default() });
        // Facing +x and going toward -z, which is to its left: the eye turns that way.
        let left = on(Quat::IDENTITY, Vec3::NEG_Z, 1.0);
        assert!(left.gaze.x > 0.3, "{}", left.gaze);
        let ahead = eye_transform([0.4, 0.2, 0.2], 1.0, Vec2::ZERO).rotation * Vec3::X;
        let turned = eye_transform([0.4, 0.2, 0.2], 1.0, left.gaze).rotation * Vec3::X;
        assert!(turned.z < ahead.z - 0.2);
        // The same with the creature turned to face its way: straight ahead.
        let along = on(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2), Vec3::NEG_Z, 1.0);
        assert!(along.gaze.length() < 0.01, "{}", along.gaze);
        assert!(on(Quat::IDENTITY, Vec3::ZERO, 0.02).lids < 0.6 && left.lids > 0.99);
    }

    #[test]
    fn a_lid_shuts_over_the_pupil_and_opens_clear_of_it() {
        let half = [0.4, 0.2, 0.2];
        let eye = eye_transform(half, 1.0, Vec2::ZERO);
        let pupil = eye.rotation * Vec3::X;
        // What the lid covers is on its own upper side.
        let over = |open: f32| (lid_transform(half, 1.0, open).rotation * Vec3::Y).dot(pupil);
        assert!(over(0.0) > 0.8 && over(1.0) < -0.6, "{} {}", over(0.0), over(1.0));
    }

    #[test]
    fn relatives_are_marked_alike() {
        let a = SkinExt::new([0.8, 0.3, 0.2], 0.05, 1).pattern;
        let b = SkinExt::new([0.8, 0.31, 0.2], 0.06, 1).pattern;
        assert!((a - b).abs().max_element() < 0.5, "{a} {b}");
    }
}
