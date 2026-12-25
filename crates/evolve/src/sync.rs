//! Mirrors the simulation snapshot into Bevy entities: one entity per body part, plant, piece of
//! meat and obstacle, created as things are born and destroyed as they die (a dead creature
//! fades out where it fell first).

// (Quicker to look things up in than the standard ones: a big world's 12,000 plants are, every frame.)
use bevy::platform::collections::{HashMap, HashSet};

use bevy::light::{NotShadowCaster, NotShadowReceiver};
use bevy::prelude::*;
use bevy::render::render_resource::Face;
use evolve_sim::body::PartShape;
use evolve_sim::genome::hsv_to_rgb;
use evolve_sim::sim::ObstacleShape;
use evolve_sim::sim::PlantKind;
use evolve_sim::snapshot::{CreatureView, FruitView, HighlightKind, Snapshot};
use evolve_sim::terrain::Terrain;

use crate::Snap;
use crate::camera::MainCamera;
use crate::corpse::Corpse;
use crate::miracles::lowest;
use crate::playback::{Playback, Pose, play};
use crate::skin::{self, Doing, Hide, Hides, Look, Mood, SkinExt};
use crate::trees::{HungFruit, tree_transform};

pub struct SyncPlugin;

/// A clickable creature body part.
#[derive(Component)]
pub struct PartOf {
    pub creature: u64,
    pub part: u16,
}

/// Grass, a seedling, a tree or a piece of fruit (all removed by the same tool).
#[derive(Component)]
pub struct PlantOf(pub u64);

/// How trees.rs dresses a plant entity.
#[derive(Component, Clone, Copy, PartialEq, Eq)]
pub enum PlantLook {
    Grass,
    /// A tree seedling or a tree.
    Tree,
}

#[derive(Component)]
pub struct MeatOf(pub u64);

#[derive(Component)]
pub struct ObstacleOf(pub u64);

/// A part of a dead creature's body, lying there till it has sunk away (for its shade, see shade.rs).
#[derive(Component)]
pub struct Lying(pub PartShape);

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ColorMode {
    #[default]
    Lineage,
    Diet,
    Energy,
    Generation,
    BrainSize,
}

impl ColorMode {
    pub const ALL: [ColorMode; 5] = [
        ColorMode::Lineage,
        ColorMode::Diet,
        ColorMode::Energy,
        ColorMode::Generation,
        ColorMode::BrainSize,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ColorMode::Lineage => "Lineage",
            ColorMode::Diet => "Diet (green plant, red meat)",
            ColorMode::Energy => "Energy",
            ColorMode::Generation => "Generation",
            ColorMode::BrainSize => "Brain size",
        }
    }
}

#[derive(Resource, Default)]
pub struct ViewSettings {
    pub color_mode: ColorMode,
}

#[derive(Resource)]
struct Shared3d {
    head: Handle<Mesh>,
    trunk: Handle<Mesh>,
    paddle: Handle<Mesh>,
    /// One for each eye colour.
    eyes: Vec<Handle<Mesh>>,
    lid: Handle<Mesh>,
    meat: Vec<Handle<Mesh>>,
    fruit: Handle<Mesh>,
    stones: Vec<Handle<Mesh>>,
    boulders: Vec<Handle<Mesh>>,
    plant: Handle<Mesh>,
    plant_mat: Handle<StandardMaterial>,
    meat_mat: Handle<StandardMaterial>,
    fruit_mat: Handle<StandardMaterial>,
    eye_mat: Handle<StandardMaterial>,
    rock_mat: Handle<StandardMaterial>,
    boulder_mat: Handle<StandardMaterial>,
    outline_mat: Handle<StandardMaterial>,
    capsules: HashMap<(u32, u32), Handle<Mesh>>,
}

struct CreatureEnt {
    /// Root entity of each part, positioned from the physics pose.
    parts: Vec<Entity>,
    /// The entities carrying `PartOf`, which clicks find, and the eyes and their lids.
    tagged: Vec<Entity>,
    eyes: Vec<Entity>,
    lids: Vec<Entity>,
    shapes: Vec<PartShape>,
    mood: Mood,
    /// Where the eyes looked and how open they were drawn last, so only moving ones are touched.
    eyes_at: (Vec2, f32),
    /// Whether it's near enough for its face to be drawn as it moves.
    near: bool,
    /// How far it has come into view, 0..1: it doesn't just appear.
    shown: f32,
    /// How much higher it is drawn than it is, m (see `footing`).
    lift: f32,
    /// When it last came down hard, in the world's time, and how hard.
    landed: (f64, f32),
    /// Whom it bit, and when.
    prey: Option<(u64, f64)>,
    material: Hide,
    look: Look,
    /// How wet it is, 0..1 (see `skin::wetness`).
    wet: f32,
}

/// How near the camera must be for a creature's face to move and its body to give as it lands, m;
/// it goes on till a little farther off.
const FACES: f32 = 45.0;
/// Seconds a newborn (or one from the sky) takes to come into view.
const APPEAR: f32 = 0.35;
/// The same for food, and to go once it's eaten; and how near the camera that is done, m.
const FOOD_APPEAR: f32 = 0.3;
const FOOD_GO: f32 = 0.2;
const FOOD_NEAR: f32 = 80.0;

/// From 0 to 1, starting and stopping gently.
fn smooth(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// How much of its height a body keeps `age` seconds of the world after landing with `strength`
/// (about 1 from the sky): pressed together, then a little over, then as it was.
fn give(age: f32, strength: f32) -> f32 {
    if !(0.0..0.7).contains(&age) || strength < 0.2 {
        return 1.0;
    }
    let most = (0.04 + 0.07 * strength).min(0.11);
    1.0 - most * (age / 0.04).min(1.0) * (-6.0 * age).exp() * (11.0 * age).cos()
}

/// What became of a creature that is gone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fate {
    /// It died: its body lies there, greying, and sinks into the ground at last.
    Died,
    /// Struck by lightning: the same, but black.
    Burnt,
    /// Taken up into the sky.
    Taken,
}

impl Fate {
    /// What became of creature `id`, from the latest highlights.
    fn of(id: u64, snap: &Snapshot) -> Self {
        let acts = snap.highlights.iter().rev().filter(|h| h.subject == id);
        acts.filter_map(|h| match h.kind {
            HighlightKind::Smite => Some(Fate::Burnt),
            HighlightKind::Ascension => Some(Fate::Taken),
            _ => None,
        })
        .next()
        .unwrap_or(Fate::Died)
    }

    /// Seconds until nothing of it is left.
    fn length(self) -> f32 {
        if self == Fate::Taken { 1.5 } else { 3.2 }
    }

    /// How a body `tall` m high is drawn `t` seconds on: how far it has moved up, its size, and
    /// how much of its colour is gone.
    fn at(self, t: f32, tall: f32, afloat: bool) -> (f32, f32, f32) {
        if self == Fate::Taken {
            // Off slowly, then faster and faster, dwindling.
            return (3.2 * t * t * t, 1.0 - 0.9 * smooth((t - 0.5) / 1.0), 0.0);
        }
        let grey = smooth(t / 0.9);
        let sunk = ((t - (self.length() - 1.2)) / 1.2).clamp(0.0, 1.0);
        // There is no ground to hide it in the water: there it goes down and dwindles.
        if afloat { (-0.8 * sunk * sunk, 1.0 - sunk * sunk, grey) } else { (-(tall + 0.1) * sunk * sunk, 1.0, grey) }
    }
}

/// The body of a creature that is gone, going limp where it was, until it has sunk away.
struct Dying {
    ent: CreatureEnt,
    body: Corpse,
    since: f64,
    fate: Fate,
    afloat: bool,
}

#[derive(Resource, Default)]
struct Mirror {
    /// Ids are only unique within one world, so everything is rebuilt when the world changes.
    epoch: u64,
    creatures: HashMap<u64, CreatureEnt>,
    dying: Vec<Dying>,
    /// The last highlight looked at.
    last_seq: u64,
    /// Whether this world's creatures are in: the ones after come into view, these are there.
    settled: bool,
    /// Plants and meat, each with how far it has come into view (0..1).
    plants: HashMap<u64, (Entity, f32)>,
    trees: HashMap<u64, Entity>,
    fruit: HashMap<u64, Entity>,
    meat: HashMap<u64, (Entity, f32)>,
    /// Food eaten up, dwindling: its size, and the seconds it has left.
    eaten: Vec<(Entity, Vec3, f32)>,
    obstacles: HashMap<u64, Entity>,
    outline: Option<Outline>,
}

/// The rim round the selected creature: a shell on each body part (see `outline`).
struct Outline {
    creature: u64,
    /// The creature's first part when the shells were made: a new one means the body was rebuilt.
    root: Entity,
    shells: Vec<(Entity, PartShape)>,
    /// How wide the rim was last drawn.
    width: f32,
}

impl Plugin for SyncPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Mirror>()
            .init_resource::<ViewSettings>()
            .init_resource::<Playback>()
            .add_systems(Startup, setup_assets)
            .add_systems(
                Update,
                (reset_on_new_world, play, sync_creatures, (sync_food, sync_trees, sync_obstacles)).chain(),
            );
    }
}

fn setup_assets(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let mat = |materials: &mut Assets<StandardMaterial>, c: Color, rough: f32| {
        materials.add(StandardMaterial {
            base_color: c,
            perceptual_roughness: rough,
            ..default()
        })
    };
    commands.insert_resource(Shared3d {
        head: meshes.add(skin::head_mesh()),
        trunk: meshes.add(skin::trunk_mesh()),
        paddle: meshes.add(skin::paddle_mesh()),
        eyes: skin::eye_meshes().into_iter().map(|m| meshes.add(m)).collect(),
        lid: meshes.add(skin::lid_mesh()),
        meat: skin::meat_meshes().into_iter().map(|m| meshes.add(m)).collect(),
        fruit: meshes.add(skin::fruit_mesh()),
        stones: skin::stone_meshes().into_iter().map(|m| meshes.add(m)).collect(),
        boulders: skin::boulder_meshes().into_iter().map(|m| meshes.add(m)).collect(),
        plant: meshes.add(Cone::new(0.35, 0.9)),
        plant_mat: mat(&mut materials, Color::srgb(0.18, 0.55, 0.14), 0.9),
        meat_mat: mat(&mut materials, skin::MEAT, 0.6),
        fruit_mat: mat(&mut materials, skin::FRUIT, 0.38),
        eye_mat: mat(&mut materials, Color::WHITE, 0.12),
        rock_mat: mat(&mut materials, Color::srgb(0.42, 0.41, 0.40), 0.95),
        boulder_mat: mat(&mut materials, Color::srgb(0.55, 0.45, 0.35), 0.85),
        // Unlit, and bright enough to bloom a little; only its inside faces are drawn. Its colour
        // is set each frame (see `outline`).
        outline_mat: materials.add(StandardMaterial {
            base_color: Color::linear_rgb(1.6, 1.15, 0.15),
            unlit: true,
            cull_mode: Some(Face::Front),
            ..default()
        }),
        capsules: HashMap::new(),
    });
}

fn creature_look(c: &CreatureView, mode: ColorMode, wet: f32) -> Look {
    let color = match mode {
        ColorMode::Lineage => c.color,
        ColorMode::Diet => {
            let d = c.diet;
            [0.2 + 0.7 * d, 0.75 - 0.6 * d, 0.2]
        }
        ColorMode::Energy => {
            let e = c.energy;
            [0.15 + 0.85 * e, 0.15 + 0.75 * e, 0.2 + 0.1 * e]
        }
        ColorMode::Generation => hsv_to_rgb((c.generation as f32 * 0.07).fract(), 0.7, 0.9),
        ColorMode::BrainSize => {
            let n = (c.neurons as f32 / 48.0).min(1.0);
            [0.2 + 0.7 * n, 0.3, 0.9 - 0.5 * n]
        }
    };
    // (Its glow comes of its mood.)
    Look::new(color, [0.0; 3], 0.0, c.health, wet, mode != ColorMode::Lineage)
}

/// Puts a body's parts where they are drawn: `size` times as big about its middle, `up` m higher,
/// and pressed down to `tall` of its height.
fn place_body(transforms: &mut Query<&mut Transform>, parts: &[Entity], at: impl Fn(usize) -> Pose, size: f32, up: f32, tall: f32) {
    let n = parts.len();
    let middle = if size < 1.0 { (0..n).map(|k| at(k).0).sum::<Vec3>() / n as f32 } else { Vec3::ZERO };
    let low = if tall != 1.0 { (0..n).map(|k| at(k).0.y).fold(f32::MAX, f32::min) } else { 0.0 };
    for (k, &e) in parts.iter().enumerate() {
        let (mut pos, rot) = at(k);
        if size < 1.0 {
            pos = middle + (pos - middle) * size;
        }
        if tall != 1.0 {
            pos.y = low + (pos.y - low) * tall;
        }
        pos.y += up;
        if let Ok(mut tf) = transforms.get_mut(e) {
            *tf = Transform { translation: pos, rotation: rot, scale: Vec3::splat(size) };
        }
    }
}

/// How much higher the ground is drawn than the physics has it, m, where a body touches it: on a
/// fine terrain bodies stand on a coarser one, and would sink into its bumps to the ankles or
/// stand on air over its dips. None if it touches nothing.
fn footing(terrain: &Terrain, parts: impl Iterator<Item = (PartShape, Pose)>) -> Option<f32> {
    if terrain.stride() == 1 {
        return Some(0.0);
    }
    let (mut sum, mut n) = (0.0, 0);
    for (shape, pose) in parts {
        let low = lowest(shape, pose);
        let ground = terrain.collision_height_at(low.x, low.z);
        if low.y < ground + 0.06 {
            sum += terrain.height_at(low.x, low.z) - ground;
            n += 1;
        }
    }
    (n > 0).then(|| sum / n as f32)
}

impl CreatureEnt {
    /// Half the size of its torso.
    fn half(&self) -> [f32; 3] {
        match self.shapes.first() {
            Some(&PartShape::Box { half }) => half,
            _ => [0.1; 3],
        }
    }

    /// Turns its eyes and sets their lids, if that shows.
    fn place_eyes(&mut self, transforms: &mut Query<&mut Transform>, gaze: Vec2, open: f32) {
        let half = self.half();
        if self.eyes_at.0.distance(gaze) > 0.01 {
            for (&e, side) in self.eyes.iter().zip([-1.0, 1.0]) {
                if let Ok(mut tf) = transforms.get_mut(e) {
                    *tf = skin::eye_transform(half, side, gaze);
                }
            }
            self.eyes_at.0 = gaze;
        }
        if (self.eyes_at.1 - open).abs() > 0.01 {
            for (&e, side) in self.lids.iter().zip([-1.0, 1.0]) {
                if let Ok(mut tf) = transforms.get_mut(e) {
                    *tf = skin::lid_transform(half, side, open);
                }
            }
            self.eyes_at.1 = open;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_creatures(
    mut commands: Commands,
    snap: Res<Snap>,
    view: Res<ViewSettings>,
    mut mirror: ResMut<Mirror>,
    mut shared: ResMut<Shared3d>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut hides: Hides,
    mut transforms: Query<&mut Transform>,
    mut visible: Query<&mut Visibility>,
    camera: Query<&GlobalTransform, With<MainCamera>>,
    playback: Res<Playback>,
    time: Res<Time>,
) {
    let _cost = crate::FrameCost::start("sync_creatures");
    let snap = &snap.0;
    let now = time.elapsed_secs_f64();
    let dt = time.delta_secs().min(0.1);
    let selected = snap.selected.as_ref().map(|s| s.id);
    let eye = camera.single().map_or(Vec3::ZERO, |t| t.translation());
    let mirror = &mut *mirror;
    // Who came down hard, and who bit whom.
    for h in snap.highlights.iter().filter(|h| h.seq > mirror.last_seq) {
        let Some(ent) = mirror.creatures.get_mut(&h.subject) else { continue };
        match h.kind {
            // (Several parts land one after another: the first and the hardest count.)
            HighlightKind::Impact if h.strength > ent.landed.1 || snap.time - ent.landed.0 > 0.7 => {
                ent.landed = (snap.time, h.strength);
            }
            HighlightKind::Attack => ent.prey = h.other.map(|id| (id, snap.time)),
            _ => {}
        }
    }
    mirror.last_seq = snap.highlights.last().map_or(mirror.last_seq, |h| h.seq.max(mirror.last_seq));
    let mut alive = HashSet::with_capacity(snap.creatures.len());
    for c in &snap.creatures {
        alive.insert(c.id);
        let before = mirror.creatures.get(&c.id).map_or(0.0, |e| e.wet);
        let wet = skin::wetness(before, c.in_water, snap.weather.rain, time.delta_secs());
        let look = creature_look(c, view.color_mode, wet);
        let poses = playback.creature(c.id, c.parts.len());
        let (going, _) = poses.map_or((Vec3::ZERO, Vec3::ZERO), |p| p.motion(0));
        let raw = |k: usize| (Vec3::from_array(c.parts[k].pos), Quat::from_array(c.parts[k].rot));
        let at = |k: usize| poses.map_or_else(|| raw(k), |p| p.part(k));
        let doing = Doing {
            blessed: c.heaven,
            biting: c.attacking,
            mating: c.mating,
            drowning: c.drowning,
            call: c.call,
            energy: c.energy,
            health: c.health,
            eaten: c.food,
            going,
            facing: at(0).1,
            prey: None,
        };
        // (A blessed creature is remade now and then: the same one in another body.)
        if let Some(ent) = mirror.creatures.get_mut(&c.id)
            && ent.shapes.iter().eq(c.parts.iter().map(|p| &p.shape))
        {
            let (torso, _) = at(0);
            let away = eye.distance(torso);
            let near = away < if ent.near { FACES * 1.2 } else { FACES };
            let growing = ent.shown < 1.0;
            ent.shown = (ent.shown + dt / APPEAR).min(1.0);
            let tall = if near { give((playback.time() - ent.landed.0) as f32, ent.landed.1) } else { 1.0 };
            let lift = if near { footing(&snap.terrain, c.parts.iter().enumerate().map(|(k, p)| (p.shape, at(k)))) } else { Some(0.0) };
            let lift = lift.map_or(ent.lift, |to| ent.lift + (to - ent.lift) * (1.0 - (-8.0 * dt).exp()));
            let settling = (lift - ent.lift).abs() > 1e-4;
            ent.lift = lift;
            if playback.moved || growing || settling || ent.near != near {
                let size = if growing { 0.15 + 0.85 * smooth(ent.shown) } else { 1.0 };
                place_body(&mut transforms, &ent.parts, at, size, lift, tall);
            }
            let prey = ent
                .prey
                .filter(|p| near && snap.time - p.1 < 1.0)
                .and_then(|p| playback.torso(p.0))
                .map(|p| p - torso);
            // By our clock, so what flashes in a fast world still eases; not at all in one paused.
            let step = if snap.paused { 0.0 } else { dt };
            ent.mood.step(&Doing { prey, ..doing }, step, playback.life);
            if near {
                let (gaze, open) = (ent.mood.gaze, ent.mood.lids * skin::eyes_open(c.id, playback.life));
                ent.place_eyes(&mut transforms, gaze, open);
            } else {
                ent.mood.jaw = 0.0;
            }
            if ent.near != near {
                ent.near = near;
                for &e in &ent.lids {
                    if let Ok(mut v) = visible.get_mut(e) {
                        *v = if near { Visibility::Inherited } else { Visibility::Hidden };
                    }
                }
            }
            ent.wet = wet;
            let look = look.moody(&ent.mood).stepped(c.id);
            if ent.look != look {
                ent.look = look;
                hides.set(&ent.material, &look);
            }
            continue;
        }
        let rebuilt = mirror.creatures.contains_key(&c.id);
        let mood = Mood::new(&doing);
        let look = look.moody(&mood).stepped(c.id);
        // It comes into view, unless it was there before.
        let shown = if mirror.settled && !rebuilt { 0.0 } else { 1.0 };
        if let Some(old) = mirror.creatures.remove(&c.id) {
            for e in old.parts {
                commands.entity(e).despawn();
            }
        }
        // The markings come from its genes, whatever the colouring shows.
        let material = hides.add(look, SkinExt::new(c.color, c.diet, c.id));
        let mut parts = Vec::with_capacity(c.parts.len());
        let (mut tagged, mut eyes, mut lids) = (Vec::with_capacity(c.parts.len()), Vec::new(), Vec::new());
        for (k, p) in c.parts.iter().enumerate() {
            let (pos, rot) = at(k);
            let root = Transform { translation: pos, rotation: rot, scale: Vec3::splat(if shown < 1.0 { 0.15 } else { 1.0 }) };
            let tag = PartOf {
                creature: c.id,
                part: k as u16,
            };
            let e = match p.shape {
                PartShape::Box { half } => {
                    let e = commands.spawn((root, Visibility::default())).id();
                    let mesh = match k {
                        0 => &shared.head,
                        _ if skin::is_paddle(k, half, &c.parts) => &shared.paddle,
                        _ => &shared.trunk,
                    };
                    let mut body =
                        commands.spawn((Mesh3d(mesh.clone()), Transform::from_scale(Vec3::from_array(half) * 2.0), tag, ChildOf(e)));
                    material.dress(&mut body);
                    tagged.push(body.id());
                    // The torso (part 0) is the head end and gets eyes; other boxes are spine
                    // segments and paddles.
                    if k == 0 {
                        for side in [-1.0, 1.0] {
                            let mut lid = commands.spawn((
                                Mesh3d(shared.lid.clone()),
                                skin::lid_transform(half, side, 1.0),
                                Visibility::Hidden,
                                NotShadowCaster,
                                ChildOf(e),
                            ));
                            material.dress(&mut lid);
                            lids.push(lid.id());
                        }
                        let eye = &shared.eyes[skin::pick(c.id, shared.eyes.len())];
                        eyes.extend([-1.0, 1.0].map(|side| {
                            commands
                                .spawn((
                                    Mesh3d(eye.clone()),
                                    MeshMaterial3d(shared.eye_mat.clone()),
                                    skin::eye_transform(half, side, Vec2::ZERO),
                                    ChildOf(e),
                                ))
                                .id()
                        }));
                    }
                    e
                }
                PartShape::Capsule { half_height, radius } => {
                    let key = ((half_height * 200.0).round() as u32, (radius * 200.0).round() as u32);
                    let mesh = shared
                        .capsules
                        .entry(key)
                        .or_insert_with(|| meshes.add(skin::limb_mesh(key.1 as f32 / 200.0, key.0 as f32 / 200.0)))
                        .clone();
                    let mut e = commands.spawn((root, Mesh3d(mesh), tag));
                    material.dress(&mut e);
                    tagged.push(e.id());
                    e.id()
                }
            };
            parts.push(e);
        }
        mirror.creatures.insert(
            c.id,
            CreatureEnt {
                parts,
                tagged,
                eyes,
                lids,
                shapes: c.parts.iter().map(|p| p.shape).collect(),
                mood,
                eyes_at: (Vec2::ZERO, 1.0),
                near: false,
                shown,
                lift: 0.0,
                landed: (f64::MIN, 0.0),
                prey: None,
                material,
                look,
                wet,
            },
        );
    }
    // A long-running world sees many body sizes come and go: forget the capsules nothing uses.
    if shared.capsules.len() > 1024 {
        shared
            .capsules
            .retain(|_, h| matches!(h, Handle::Strong(a) if std::sync::Arc::strong_count(a) > 1));
    }
    let gone: Vec<u64> = mirror
        .creatures
        .keys()
        .filter(|id| !alive.contains(*id))
        .copied()
        .collect();
    mirror.settled |= !alive.is_empty();
    // One that's gone doesn't just vanish: its body stays where it fell, no longer clickable, shuts
    // its eyes, greys, and sinks away.
    for id in gone {
        if let Some(ent) = mirror.creatures.remove(&id) {
            for &e in &ent.tagged {
                commands.entity(e).remove::<PartOf>();
            }
            for (&e, &shape) in ent.parts.iter().zip(&ent.shapes) {
                commands.entity(e).insert(Lying(shape));
            }
            let rest: Vec<Pose> =
                ent.parts.iter().map(|&e| transforms.get(e).map_or((Vec3::ZERO, Quat::IDENTITY), |t| (t.translation, t.rotation))).collect();
            let at = rest.first().map_or(Vec3::ZERO, |p| p.0);
            let body = Corpse::new(&rest, &ent.shapes, ent.mood.going());
            let ground = snap.terrain.height_at(at.x, at.z);
            let afloat = snap.terrain.water_surface(at.x, at.z, snap.params.water_level) > ground + 0.3 || at.y > ground + 15.0;
            mirror.dying.push(Dying { ent, body, since: now, fate: Fate::of(id, snap), afloat });
        }
    }
    outline(&mut commands, mirror, &shared, &mut hides.plain, &mut transforms, &snap.creatures, selected, eye, now);
    mirror.dying.retain_mut(|d| {
        let t = (now - d.since) as f32;
        if t >= d.fate.length() {
            for &e in &d.ent.parts {
                commands.entity(e).despawn();
            }
            hides.remove(&d.ent.material);
            return false;
        }
        let fell = d.fate != Fate::Taken && d.body.step(dt, d.afloat, |p| snap.terrain.height_at(p.x, p.z));
        let (up, size, gone) = d.fate.at(t, d.body.tall(), d.afloat);
        if fell || up != 0.0 || size != 1.0 {
            place_body(&mut transforms, &d.ent.parts, |k| d.body.part(k), size.min(d.ent.shown.max(0.15)), up, 1.0);
        }
        let (gaze, open) = (d.ent.eyes_at.0, d.ent.mood.lids * (1.0 - smooth(t / 0.5)));
        d.ent.place_eyes(&mut transforms, gaze, open);
        d.ent.mood.step(&Doing { energy: 1.0, health: 1.0, ..default() }, dt, 0.0);
        if t < 1.5 {
            // From the colour it had, which its entry keeps.
            let [r, g, b] = d.ent.look.color;
            let grey = if d.fate == Fate::Burnt { 0.035 } else { 0.5 * (0.3 * r + 0.59 * g + 0.11 * b) };
            let mut look = d.ent.look.moody(&d.ent.mood);
            look.color = [r, g, b].map(|c| c + (grey - c) * gone);
            hides.set(&d.ent.material, &look);
        }
        true
    });
}

/// Rings the selected creature: each body part gets a slightly bigger copy of itself with only its
/// inside drawn, so a rim shows round the body's outline (and at its joints). The rim is the colour
/// opposite the creature's own, so it stands out from the body whatever its colour, and pulses.
/// It's as many pixels wide near as far (`eye` is where the camera is), so it neither hides the
/// body close by nor vanishes from afar.
/// Unlit and casting no shadow, it shows in shade and at night. Made again when the selection
/// changes or the body is rebuilt, and gone when the creature dies.
#[allow(clippy::too_many_arguments)]
fn outline(
    commands: &mut Commands,
    mirror: &mut Mirror,
    shared: &Shared3d,
    materials: &mut Assets<StandardMaterial>,
    transforms: &mut Query<&mut Transform>,
    creatures: &[CreatureView],
    selected: Option<u64>,
    eye: Vec3,
    now: f64,
) {
    if let Some(o) = &mirror.outline
        && let Some(ent) = mirror.creatures.get(&o.creature)
        && let Some(m) = materials.get_mut(&shared.outline_mat)
    {
        let [r, g, b] = ent.look.color;
        let own = Hsva::from(Color::srgb(r, g, b));
        let rim = LinearRgba::from(Hsva::new((own.hue + 180.0) % 360.0, own.saturation.max(0.8), 1.0, 1.0));
        let k = 1.05 + 0.25 * (now * std::f64::consts::TAU * 0.8).sin() as f32;
        m.base_color = Color::from(LinearRgba::rgb(rim.red * k, rim.green * k, rim.blue * k));
    }
    let want = selected.and_then(|id| Some((id, *mirror.creatures.get(&id)?.parts.first()?)));
    let Some(c) = selected.and_then(|id| creatures.iter().find(|c| c.id == id)).filter(|_| want.is_some()) else {
        drop_outline(commands, mirror);
        return;
    };
    let w = skin::rim_width(eye.distance(Vec3::from_array(c.parts[0].pos)));
    if let Some(o) = mirror.outline.as_mut().filter(|o| Some((o.creature, o.root)) == want) {
        if (w / o.width - 1.0).abs() > 0.03 {
            o.width = w;
            for &(e, shape) in &o.shells {
                if let Ok(mut tf) = transforms.get_mut(e) {
                    tf.scale = skin::grown(shape, w);
                }
            }
        }
        return;
    }
    drop_outline(commands, mirror);
    let Some((id, root)) = want else { return };
    let mut shells = Vec::with_capacity(c.parts.len());
    for (k, (p, &part)) in c.parts.iter().zip(&mirror.creatures[&id].parts).enumerate() {
        // The part's own mesh, a little bigger.
        let mesh = match p.shape {
            PartShape::Box { half } if skin::is_paddle(k, half, &c.parts) => shared.paddle.clone(),
            PartShape::Box { .. } => shared.trunk.clone(),
            PartShape::Capsule { half_height, radius } => {
                let key = ((half_height * 200.0).round() as u32, (radius * 200.0).round() as u32);
                let Some(m) = shared.capsules.get(&key) else { continue };
                m.clone()
            }
        };
        let shell = commands
            .spawn((
                Mesh3d(mesh),
                MeshMaterial3d(shared.outline_mat.clone()),
                Transform::from_scale(skin::grown(p.shape, w)),
                NotShadowCaster,
                NotShadowReceiver,
                ChildOf(part),
            ))
            .id();
        shells.push((shell, p.shape));
    }
    mirror.outline = Some(Outline { creature: id, root, shells, width: w });
}

fn drop_outline(commands: &mut Commands, mirror: &mut Mirror) {
    if let Some(old) = mirror.outline.take() {
        // Already gone if the body they hung on was despawned.
        for (e, _) in old.shells {
            commands.entity(e).try_despawn();
        }
    }
}

/// A loaded or new world reuses ids, so drop every mirrored entity and start over.
fn reset_on_new_world(
    mut commands: Commands,
    snap: Res<Snap>,
    mut mirror: ResMut<Mirror>,
    mut shared: ResMut<Shared3d>,
    mut hides: Hides,
) {
    if snap.0.world_epoch == mirror.epoch {
        return;
    }
    mirror.epoch = snap.0.world_epoch;
    mirror.outline = None;
    mirror.settled = false;
    mirror.last_seq = snap.0.highlights.last().map_or(0, |h| h.seq);
    // Every body size ever seen has a capsule mesh cached; start the new world's set afresh (the
    // meshes are freed once the despawned parts below let go of them).
    shared.capsules.clear();
    for (_, c) in mirror.creatures.drain() {
        for e in c.parts {
            commands.entity(e).despawn();
        }
        hides.remove(&c.material);
    }
    for d in mirror.dying.drain(..) {
        for e in d.ent.parts {
            commands.entity(e).despawn();
        }
        hides.remove(&d.ent.material);
    }
    let mirror = &mut *mirror;
    let food = mirror.plants.drain().chain(mirror.meat.drain()).map(|(_, (e, _))| e).chain(mirror.eaten.drain(..).map(|(e, ..)| e));
    let rest = mirror.trees.drain().chain(mirror.fruit.drain()).chain(mirror.obstacles.drain()).map(|(_, e)| e);
    for e in food.chain(rest) {
        commands.entity(e).despawn();
    }
}

fn plant_transform(pos: [f32; 3], energy: f32, max: f32, kind: PlantKind) -> Transform {
    let grown = (energy / max.max(1e-3)).clamp(0.0, 1.0).sqrt();
    // Grass stays knee-high; a seedling reaches a meter before it turns woody.
    let s = match kind {
        PlantKind::Grass => 0.2 + 0.4 * grown,
        PlantKind::Seedling => 0.25 + 0.85 * grown,
    };
    // `pos` is the lowest ground under the plant; sink the base a little more so it is planted.
    Transform::from_xyz(pos[0], pos[1] + 0.45 * s - 0.04, pos[2]).with_scale(Vec3::splat(s))
}

/// A piece of fruit lying at `pos`, or hanging there.
fn fruit_transform(f: &FruitView, pos: [f32; 3], full: f32) -> Transform {
    let s = 0.16 + 0.2 * (f.energy / full.max(1e-3)).clamp(0.0, 1.0).sqrt();
    let lift = if f.hanging { 0.0 } else { 0.4 * s };
    Transform::from_xyz(pos[0], pos[1] + lift, pos[2]).with_scale(Vec3::splat(s))
}

/// A piece of meat, lying on the ground and, seen from nearby, along its slope. (The simulation
/// leaves it up to 0.2 m above the ground, where the part of the body was.) One that's carried, or
/// not on the ground, stays level where it is: carried ones come without a `ground`.
fn meat_transform(id: u64, pos: [f32; 3], energy: f32, ground: Option<&Terrain>, nearby: bool) -> Transform {
    let s = (0.35 + (energy / 40.0).sqrt() * 0.5).clamp(0.3, 1.4);
    let [x, mut y, z] = pos;
    let mut up = Vec3::Y;
    if let Some(ground) = ground.filter(|g| g.res > 2) {
        let floor = ground.height_at(x, z);
        if (y - floor).abs() < 0.25 {
            y = floor;
            if nearby {
                // From one side of it to the other: what is finer it lies across.
                let r = 0.4 * s;
                let fall = |dx: f32, dz: f32| (ground.height_at(x - dx, z - dz) - ground.height_at(x + dx, z + dz)) / (2.0 * r);
                up = Vec3::new(fall(r, 0.0).clamp(-1.0, 1.0), 1.0, fall(0.0, r).clamp(-1.0, 1.0)).normalize();
            }
        }
    }
    Transform::from_translation(Vec3::new(x, y, z) + up * 0.15 * s)
        .with_rotation(Quat::from_rotation_arc(Vec3::Y, up) * Quat::from_rotation_y(skin::pick(id, 628) as f32 * 0.01))
        .with_scale(Vec3::new(s, s * 0.6, s))
}

fn sync_food(
    mut commands: Commands,
    snap: Res<Snap>,
    shared: Res<Shared3d>,
    mut mirror: ResMut<Mirror>,
    mut transforms: Query<&mut Transform>,
    camera: Query<&GlobalTransform, With<MainCamera>>,
    time: Res<Time>,
) {
    let _cost = crate::FrameCost::start("sync_food");
    let snap = &snap.0;
    let max = snap.params.plant_max_energy;
    let mirror = &mut *mirror;
    let (dt, settled) = (time.delta_secs(), mirror.settled);
    let eye = camera.single().map_or(Vec3::ZERO, |t| t.translation());
    let near = |at: Vec3| at.distance_squared(eye) < FOOD_NEAR * FOOD_NEAR;
    mirror.eaten.retain_mut(|(e, full, left)| {
        *left -= dt;
        if *left <= 0.0 {
            commands.entity(*e).despawn();
            return false;
        }
        if let Ok(mut t) = transforms.get_mut(*e) {
            t.scale = *full * (*left / FOOD_GO);
        }
        true
    });
    let creatures = &mirror.creatures;
    let eaten = &mut mirror.eaten;
    for (list, map, is_meat) in [
        (&snap.plants, &mut mirror.plants, false),
        (&snap.meat, &mut mirror.meat, true),
    ] {
        let mut alive = HashSet::with_capacity(list.len());
        for f in list {
            alive.insert(f.id);
            // What a creature carries is at its mouth, wherever that is drawn (the simulation gives
            // it an id counted down from the last there is).
            let carrier = (f.id > u64::MAX / 2).then(|| creatures.get(&(u64::MAX - f.id))).flatten();
            let at = carrier
                .and_then(|c| Some(transforms.get(*c.parts.first()?).ok()?.transform_point(Vec3::new(c.half()[0] + 0.1, -0.1, 0.0))))
                .map_or(f.pos, |p| p.to_array());
            let mut tf = if is_meat {
                meat_transform(f.id, at, f.energy, carrier.is_none().then_some(&snap.terrain), near(at.into()))
            } else {
                plant_transform(at, f.energy, max, f.kind)
            };
            match map.get_mut(&f.id) {
                Some((e, shown)) => {
                    let e = *e;
                    if *shown < 1.0 {
                        *shown = (*shown + dt / FOOD_APPEAR).min(1.0);
                        tf.scale *= smooth(*shown).max(0.05);
                    }
                    if let Ok(mut t) = transforms.get_mut(e)
                        && ((t.scale - tf.scale).length_squared() > 1e-4
                            || (t.translation - tf.translation).length_squared() > 1e-6)
                    {
                        *t = tf;
                    }
                }
                None => {
                    let shown = if settled && carrier.is_none() && near(tf.translation) { 0.0 } else { 1.0 };
                    if shown < 1.0 {
                        tf.scale *= 0.05;
                    }
                    let e = if is_meat {
                        commands
                            .spawn((
                                Mesh3d(shared.meat[skin::pick(f.id, shared.meat.len())].clone()),
                                MeshMaterial3d(shared.meat_mat.clone()),
                                tf,
                                MeatOf(f.id),
                            ))
                            .id()
                    } else {
                        let look = if f.kind == PlantKind::Grass { PlantLook::Grass } else { PlantLook::Tree };
                        commands
                            .spawn((Mesh3d(shared.plant.clone()), MeshMaterial3d(shared.plant_mat.clone()), tf, PlantOf(f.id), look))
                            .id()
                    };
                    map.insert(f.id, (e, shown));
                }
            }
        }
        map.retain(|id, (e, _)| {
            let keep = alive.contains(id);
            if !keep {
                match transforms.get(*e) {
                    // The last of it goes in the last bite, and doesn't just vanish.
                    Ok(t) if near(t.translation) && *id < u64::MAX / 2 => {
                        commands.entity(*e).remove::<(PlantOf, MeatOf)>();
                        eaten.push((*e, t.scale, FOOD_GO));
                    }
                    _ => commands.entity(*e).despawn(),
                }
            }
            keep
        });
    }
}

/// Trees (drawn by trees.rs once they appear here) and their fruit, hanging and fallen.
fn sync_trees(
    mut commands: Commands,
    snap: Res<Snap>,
    shared: Res<Shared3d>,
    mut mirror: ResMut<Mirror>,
    mut transforms: Query<&mut Transform>,
    mut hung: ResMut<HungFruit>,
) {
    let _cost = crate::FrameCost::start("sync_trees");
    let snap = &snap.0;
    let mirror = &mut *mirror;
    let mut place = |map: &mut HashMap<u64, Entity>, id: u64, tf: Transform, spawn: &mut dyn FnMut(Transform) -> Entity| {
        match map.get(&id) {
            Some(&e) => {
                if let Ok(mut t) = transforms.get_mut(e)
                    && ((t.scale - tf.scale).length_squared() > 1e-4
                        || (t.translation - tf.translation).length_squared() > 1e-6
                        || t.rotation.angle_between(tf.rotation) > 1e-3)
                {
                    *t = tf;
                }
            }
            None => {
                map.insert(id, spawn(tf));
            }
        }
    };
    let mut alive = HashSet::with_capacity(snap.trees.len());
    for t in &snap.trees {
        alive.insert(t.id);
        place(&mut mirror.trees, t.id, tree_transform(t, &snap.terrain, snap.tick), &mut |tf| {
            commands
                .spawn((Mesh3d(shared.plant.clone()), MeshMaterial3d(shared.plant_mat.clone()), tf, PlantOf(t.id), PlantLook::Tree))
                .id()
        });
    }
    let gone = |map: &mut HashMap<u64, Entity>, alive: &HashSet<u64>, commands: &mut Commands| {
        map.retain(|id, e| {
            let keep = alive.contains(id);
            if !keep {
                commands.entity(*e).despawn();
            }
            keep
        });
    };
    gone(&mut mirror.trees, &alive, &mut commands);
    let full = snap.params.fruit_energy;
    let mut alive = HashSet::with_capacity(snap.fruit.len());
    for f in &snap.fruit {
        alive.insert(f.id);
        let pos = if f.hanging { hung.place(f, snap) } else { f.pos };
        place(&mut mirror.fruit, f.id, fruit_transform(f, pos, full), &mut |tf| {
            commands
                .spawn((Mesh3d(shared.fruit.clone()), MeshMaterial3d(shared.fruit_mat.clone()), tf, PlantOf(f.id)))
                .id()
        });
    }
    gone(&mut mirror.fruit, &alive, &mut commands);
    hung.retain(|id| alive.contains(id));
}

fn sync_obstacles(
    mut commands: Commands,
    snap: Res<Snap>,
    shared: Res<Shared3d>,
    mut mirror: ResMut<Mirror>,
    mut transforms: Query<&mut Transform>,
    playback: Res<Playback>,
) {
    let _cost = crate::FrameCost::start("sync_obstacles");
    let mut alive = HashSet::new();
    for o in &snap.0.obstacles {
        alive.insert(o.id);
        let (meshes, scale) = match o.shape {
            ObstacleShape::Box { half } => (&shared.stones, Vec3::from_array(half) * 2.0),
            ObstacleShape::Ball { radius } => (&shared.boulders, Vec3::splat(radius * 2.0)),
        };
        let still = (Vec3::from_array(o.pos), Quat::from_array(o.rot));
        let (translation, rotation) = o.dynamic.then(|| playback.stone(o.id)).flatten().unwrap_or(still);
        let tf = Transform { translation, rotation, scale };
        match mirror.obstacles.get(&o.id) {
            Some(&e) => {
                if let Ok(mut t) = transforms.get_mut(e)
                    && *t != tf
                {
                    *t = tf;
                }
            }
            None => {
                let mat = if o.dynamic { shared.boulder_mat.clone() } else { shared.rock_mat.clone() };
                let e = commands
                    .spawn((Mesh3d(meshes[skin::pick(o.id, meshes.len())].clone()), MeshMaterial3d(mat), tf, ObstacleOf(o.id)))
                    .id();
                mirror.obstacles.insert(o.id, e);
            }
        }
    }
    mirror.obstacles.retain(|id, e| {
        let keep = alive.contains(id);
        if !keep {
            commands.entity(*e).despawn();
        }
        keep
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The biggest change of `f` between two steps of 1/120 s over `secs`.
    fn jump(secs: f32, f: impl Fn(f32) -> f32) -> f32 {
        (0..(secs * 120.0) as usize).map(|k| (f((k + 1) as f32 / 120.0) - f(k as f32 / 120.0)).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn meat_lies_along_the_slope_it_is_on() {
        // Ground rising one in two toward +x.
        let mut t = Terrain { size: 20.0, res: 41, ..default() };
        t.heights = (0..41 * 41).map(|k| 0.5 * 0.5 * (k % 41) as f32).collect::<Vec<f32>>().into();
        let across = t.height_at(1.0, 0.0) - t.height_at(-1.0, 0.0);
        let along = if across.abs() > 0.5 { Vec3::X } else { Vec3::Z };
        let y = t.height_at(1.0, 2.0);
        let lies = |y: f32, ground: Option<&Terrain>| meat_transform(3, [1.0, y, 2.0], 20.0, ground, true);
        let on = lies(y, Some(&t));
        let up = on.rotation * Vec3::Y;
        assert!((up.dot(along) / up.y + 0.5).abs() < 0.02, "{up}");
        // Left a little above the ground by the simulation, it lies on it all the same.
        assert!(lies(y + 0.2, Some(&t)).translation.distance(on.translation) < 1e-4);
        // Off the ground it's level, and carried too, however near the ground the mouth comes.
        for level in [lies(y + 1.0, Some(&t)), lies(y, None)] {
            assert!((level.rotation * Vec3::Y).y > 0.999);
        }
    }

    #[test]
    fn a_body_gives_as_it_lands_and_comes_back() {
        assert_eq!(give(-0.1, 1.0), 1.0, "not before it has landed");
        assert_eq!(give(0.05, 0.1), 1.0, "nor for a mere step");
        let least = (0..90).map(|k| give(k as f32 / 120.0, 1.5)).fold(1.0, f32::min);
        assert!((0.88..0.95).contains(&least), "{least}");
        assert!(jump(1.0, |t| give(t, 1.5)) < 0.03, "without a jerk: {}", jump(1.0, |t| give(t, 1.5)));
        assert_eq!(give(0.8, 1.5), 1.0);
    }

    #[test]
    fn the_dead_go_little_by_little() {
        for fate in [Fate::Died, Fate::Burnt, Fate::Taken] {
            for afloat in [false, true] {
                assert_eq!(fate.at(0.0, 0.8, afloat), (0.0, 1.0, 0.0), "at first it is as it was");
                assert!(jump(fate.length(), |t| fate.at(t, 0.8, afloat).0) < 0.2);
                assert!(jump(fate.length(), |t| fate.at(t, 0.8, afloat).1) < 0.03);
                assert!(jump(fate.length(), |t| fate.at(t, 0.8, afloat).2) < 0.03);
            }
        }
        // By the end nothing is left to vanish.
        assert!(Fate::Died.at(3.2, 0.8, false).0 < -0.85);
        assert!(Fate::Died.at(3.2, 0.8, true).1 < 0.01);
    }
}
