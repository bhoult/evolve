//! Mirrors the simulation snapshot into Bevy entities: one entity per body part, plant, piece of
//! meat and obstacle, created as things are born and destroyed as they die (a dead creature
//! fades out where it fell first).

use std::collections::{HashMap, HashSet};

use bevy::light::{NotShadowCaster, NotShadowReceiver};
use bevy::prelude::*;
use bevy::render::render_resource::Face;
use evolve_sim::body::PartShape;
use evolve_sim::genome::hsv_to_rgb;
use evolve_sim::sim::ObstacleShape;
use evolve_sim::sim::PlantKind;
use evolve_sim::snapshot::{CreatureView, FruitView, TreeView};

use crate::camera::MainCamera;
use crate::skin::{self, Hide, Hides, Look, SkinExt};
use crate::{Interp, Snap};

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
    /// The entities carrying `PartOf`, which clicks find, and the eyes.
    tagged: Vec<Entity>,
    eyes: Vec<Entity>,
    /// How open the eyes were drawn last, so only blinking ones are touched.
    open: f32,
    material: Hide,
    look: Look,
    /// How wet it is, 0..1 (see `skin::wetness`).
    wet: f32,
}

/// Seconds a dead creature's body stays, greying and fading, before it's gone.
const DEATH_FADE: f64 = 3.0;

/// The body of a creature that just died, left where it fell while it fades out.
struct Dying {
    parts: Vec<Entity>,
    material: Hide,
    color: [f32; 3],
    since: f64,
}

#[derive(Resource, Default)]
struct Mirror {
    /// Ids are only unique within one world, so everything is rebuilt when the world changes.
    epoch: u64,
    creatures: HashMap<u64, CreatureEnt>,
    dying: Vec<Dying>,
    plants: HashMap<u64, Entity>,
    trees: HashMap<u64, Entity>,
    fruit: HashMap<u64, Entity>,
    meat: HashMap<u64, Entity>,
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
            .add_systems(Startup, setup_assets)
            .add_systems(
                Update,
                (reset_on_new_world, (sync_creatures, sync_food, sync_trees, sync_obstacles)).chain(),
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
    // A glow, and how often it beats a second (a biter's is steady, with the jaws open).
    let (glow, beat) = if c.heaven {
        // The blessing of heaven: golden (blooming in the light of the HDR camera).
        ([2.4, 1.6, 0.4], 0.0)
    } else if c.attacking {
        ([2.2, 0.08, 0.03], -1.0)
    } else if c.mating {
        ([1.7, 0.3, 1.0], 1.2)
    } else if c.drowning {
        // Paler than the water it's in.
        ([0.25, 0.9, 1.7], 2.0)
    } else {
        ([0.0; 3], 0.0)
    };
    Look::new(color, glow, beat, c.health, wet, mode != ColorMode::Lineage)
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
    camera: Query<&GlobalTransform, With<MainCamera>>,
    interp: Res<Interp>,
    time: Res<Time>,
) {
    let _cost = crate::FrameCost::start("sync_creatures");
    let snap = &snap.0;
    let now = time.elapsed_secs_f64();
    let alpha = interp.alpha(now);
    let selected = snap.selected.as_ref().map(|s| s.id);
    let mut alive = HashSet::with_capacity(snap.creatures.len());
    for c in &snap.creatures {
        alive.insert(c.id);
        let before = mirror.creatures.get(&c.id).map_or(0.0, |e| e.wet);
        let wet = skin::wetness(before, c.in_water, snap.weather.rain, time.delta_secs());
        let look = creature_look(c, view.color_mode, wet);
        if let Some(ent) = mirror.creatures.get_mut(&c.id)
            && ent.parts.len() == c.parts.len()
        {
            let prev = interp
                .prev_index
                .get(&c.id)
                .map(|&i| &interp.prev.creatures[i].parts)
                .filter(|p| p.len() == c.parts.len());
            for (k, (e, p)) in ent.parts.iter().zip(&c.parts).enumerate() {
                let (mut pos, mut rot) = (Vec3::from_array(p.pos), Quat::from_array(p.rot));
                if let Some(prev) = prev {
                    pos = Vec3::from_array(prev[k].pos).lerp(pos, alpha);
                    rot = Quat::from_array(prev[k].rot).slerp(rot, alpha);
                }
                if let Ok(mut tf) = transforms.get_mut(*e) {
                    tf.translation = pos;
                    tf.rotation = rot;
                }
            }
            let open = skin::eyes_open(c.id, now);
            if ent.open != open
                && let Some(PartShape::Box { half }) = c.parts.first().map(|p| p.shape)
            {
                ent.open = open;
                for (&e, side) in ent.eyes.iter().zip([-1.0, 1.0]) {
                    if let Ok(mut tf) = transforms.get_mut(e) {
                        *tf = skin::eye_transform(half, side, open);
                    }
                }
            }
            ent.wet = wet;
            if ent.look != look {
                ent.look = look;
                hides.set(&ent.material, &look);
            }
            continue;
        }
        if let Some(old) = mirror.creatures.remove(&c.id) {
            for e in old.parts {
                commands.entity(e).despawn();
            }
        }
        // The markings come from its genes, whatever the colouring shows.
        let material = hides.add(look, SkinExt::new(c.color, c.diet, c.id));
        let mut parts = Vec::with_capacity(c.parts.len());
        let (mut tagged, mut eyes) = (Vec::with_capacity(c.parts.len()), Vec::new());
        for (k, p) in c.parts.iter().enumerate() {
            let root = Transform::from_translation(Vec3::from_array(p.pos))
                .with_rotation(Quat::from_array(p.rot));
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
                        let eye = &shared.eyes[skin::pick(c.id, shared.eyes.len())];
                        eyes.extend([-1.0, 1.0].map(|side| {
                            commands
                                .spawn((
                                    Mesh3d(eye.clone()),
                                    MeshMaterial3d(shared.eye_mat.clone()),
                                    skin::eye_transform(half, side, 1.0),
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
                open: 1.0,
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
        .filter(|id| !alive.contains(id))
        .copied()
        .collect();
    // A dead creature doesn't just vanish: its body stays where it fell, no longer clickable,
    // and greys and fades out.
    for id in gone {
        if let Some(ent) = mirror.creatures.remove(&id) {
            for &e in &ent.eyes {
                commands.entity(e).despawn();
            }
            for &e in &ent.tagged {
                commands.entity(e).remove::<PartOf>();
            }
            if let Some(m) = hides.get_mut(&ent.material) {
                m.emissive = LinearRgba::BLACK;
                m.alpha_mode = AlphaMode::Blend;
            }
            mirror.dying.push(Dying {
                parts: ent.parts,
                material: ent.material,
                color: ent.look.color,
                since: now,
            });
        }
    }
    let eye = camera.single().map_or(Vec3::ZERO, |t| t.translation());
    outline(&mut commands, &mut mirror, &shared, &mut hides.plain, &mut transforms, &snap.creatures, selected, eye, now);
    mirror.dying.retain(|d| {
        let t = ((now - d.since) / DEATH_FADE) as f32;
        if t >= 1.0 {
            for &e in &d.parts {
                commands.entity(e).despawn();
            }
            hides.remove(&d.material);
            return false;
        }
        if let Some(m) = hides.get_mut(&d.material) {
            // Grey within the first third, and solid until near the end: a half-transparent body
            // shows its insides.
            let [r, g, b] = d.color;
            let grey = 0.5 * (0.3 * r + 0.59 * g + 0.11 * b);
            let k = (3.0 * t).min(1.0);
            let mix = |c: f32| c + (grey - c) * k;
            m.base_color = Color::srgba(mix(r), mix(g), mix(b), ((1.0 - t) / 0.35).min(1.0));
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
        for e in d.parts {
            commands.entity(e).despawn();
        }
        hides.remove(&d.material);
    }
    let mirror = &mut *mirror;
    for (_, e) in mirror
        .plants
        .drain()
        .chain(mirror.trees.drain())
        .chain(mirror.fruit.drain())
        .chain(mirror.meat.drain())
        .chain(mirror.obstacles.drain())
    {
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

/// The tree meshes are 0.9 units tall, centered. A tree that died topples over about three
/// seconds, away from where its id points, about the foot of its trunk.
fn tree_transform(t: &TreeView) -> Transform {
    let s = t.height / 0.9;
    let base = Vec3::from_array(t.pos) - Vec3::Y * 0.1;
    let fall = (t.fallen / 3.0).clamp(0.0, 1.0);
    let toward = (t.id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32 * 0.001;
    let axis = Vec3::new(toward.cos(), 0.0, toward.sin());
    let rot = Quat::from_axis_angle(axis, fall * fall * std::f32::consts::FRAC_PI_2 * 0.97);
    Transform::from_translation(base + rot * (Vec3::Y * 0.45 * s)).with_rotation(rot).with_scale(Vec3::splat(s))
}

fn fruit_transform(f: &FruitView, full: f32) -> Transform {
    let s = 0.16 + 0.2 * (f.energy / full.max(1e-3)).clamp(0.0, 1.0).sqrt();
    let lift = if f.hanging { 0.0 } else { 0.4 * s };
    Transform::from_xyz(f.pos[0], f.pos[1] + lift, f.pos[2]).with_scale(Vec3::splat(s))
}

fn meat_transform(id: u64, pos: [f32; 3], energy: f32) -> Transform {
    let s = (0.35 + (energy / 40.0).sqrt() * 0.5).clamp(0.3, 1.4);
    Transform::from_xyz(pos[0], pos[1] + 0.15 * s, pos[2])
        .with_rotation(Quat::from_rotation_y(skin::pick(id, 628) as f32 * 0.01))
        .with_scale(Vec3::new(s, s * 0.6, s))
}

fn sync_food(
    mut commands: Commands,
    snap: Res<Snap>,
    shared: Res<Shared3d>,
    mut mirror: ResMut<Mirror>,
    mut transforms: Query<&mut Transform>,
) {
    let _cost = crate::FrameCost::start("sync_food");
    let snap = &snap.0;
    let max = snap.params.plant_max_energy;
    let mirror = &mut *mirror;
    for (list, map, is_meat) in [
        (&snap.plants, &mut mirror.plants, false),
        (&snap.meat, &mut mirror.meat, true),
    ] {
        let mut alive = HashSet::with_capacity(list.len());
        for f in list {
            alive.insert(f.id);
            let tf = if is_meat {
                meat_transform(f.id, f.pos, f.energy)
            } else {
                plant_transform(f.pos, f.energy, max, f.kind)
            };
            match map.get(&f.id) {
                Some(&e) => {
                    if let Ok(mut t) = transforms.get_mut(e)
                        && ((t.scale - tf.scale).length_squared() > 1e-4
                            || (t.translation - tf.translation).length_squared() > 1e-6)
                    {
                        *t = tf;
                    }
                }
                None => {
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
                    map.insert(f.id, e);
                }
            }
        }
        map.retain(|id, e| {
            let keep = alive.contains(id);
            if !keep {
                commands.entity(*e).despawn();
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
) {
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
        place(&mut mirror.trees, t.id, tree_transform(t), &mut |tf| {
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
        place(&mut mirror.fruit, f.id, fruit_transform(f, full), &mut |tf| {
            commands
                .spawn((Mesh3d(shared.fruit.clone()), MeshMaterial3d(shared.fruit_mat.clone()), tf, PlantOf(f.id)))
                .id()
        });
    }
    gone(&mut mirror.fruit, &alive, &mut commands);
}

fn sync_obstacles(
    mut commands: Commands,
    snap: Res<Snap>,
    shared: Res<Shared3d>,
    mut mirror: ResMut<Mirror>,
    mut transforms: Query<&mut Transform>,
) {
    let _cost = crate::FrameCost::start("sync_obstacles");
    let mut alive = HashSet::new();
    for o in &snap.0.obstacles {
        alive.insert(o.id);
        let (meshes, scale) = match o.shape {
            ObstacleShape::Box { half } => (&shared.stones, Vec3::from_array(half) * 2.0),
            ObstacleShape::Ball { radius } => (&shared.boulders, Vec3::splat(radius * 2.0)),
        };
        let tf = Transform::from_translation(Vec3::from_array(o.pos))
            .with_rotation(Quat::from_array(o.rot))
            .with_scale(scale);
        match mirror.obstacles.get(&o.id) {
            Some(&e) => {
                if let Ok(mut t) = transforms.get_mut(e) {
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
