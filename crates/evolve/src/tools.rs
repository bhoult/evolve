//! Mouse tools: select and drag creatures, plant food, drop meat, place rocks and boulders,
//! drop creatures, and remove things.

use bevy::ecs::system::SystemParam;
use bevy::input::mouse::{AccumulatedMouseScroll, MouseScrollUnit};
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use bevy_egui::input::EguiWantsInput;
use evolve_sim::Command;
use evolve_sim::body::PartShape;
use evolve_sim::sim::ObstacleShape;
use evolve_sim::snapshot::CreatureView;

use crate::camera::MainCamera;
use crate::playback::Playback;
use crate::sync::{MeatOf, ObstacleOf, PartOf, PlantOf};
use crate::{SimLink, Snap};

pub struct ToolsPlugin;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Tool {
    #[default]
    Select,
    Plant,
    Meat,
    Rock,
    Boulder,
    Creature,
    Remove,
    Stones,
    Meteor,
    Whirlwind,
    Raise,
    Lower,
    Spring,
    Quake,
    Landfall,
    Manna,
    Totem,
    Tsunami,
}

impl Tool {
    pub const ALL: [Tool; 18] = [
        Tool::Select,
        Tool::Plant,
        Tool::Meat,
        Tool::Rock,
        Tool::Boulder,
        Tool::Creature,
        Tool::Remove,
        Tool::Stones,
        Tool::Meteor,
        Tool::Whirlwind,
        Tool::Raise,
        Tool::Lower,
        Tool::Spring,
        Tool::Quake,
        Tool::Landfall,
        Tool::Manna,
        Tool::Totem,
        Tool::Tsunami,
    ];

    /// The acts of god, shown apart from the everyday tools.
    pub fn is_power(self) -> bool {
        !matches!(self, Tool::Select | Tool::Plant | Tool::Meat | Tool::Rock | Tool::Boulder | Tool::Creature | Tool::Remove | Tool::Stones)
    }

    pub fn label(self) -> &'static str {
        match self {
            Tool::Select => "Select / drag",
            Tool::Plant => "Plant food",
            Tool::Meat => "Meat",
            Tool::Rock => "Rock",
            Tool::Boulder => "Boulder",
            Tool::Creature => "Drop creature",
            Tool::Remove => "Remove",
            Tool::Stones => "Stones",
            Tool::Meteor => "Meteor",
            Tool::Whirlwind => "Whirlwind",
            Tool::Raise => "Raise land",
            Tool::Lower => "Lower land",
            Tool::Spring => "Spring",
            Tool::Quake => "Earthquake",
            Tool::Landfall => "Land from the sky",
            Tool::Manna => "Manna",
            Tool::Totem => "Totem",
            Tool::Tsunami => "Tsunami",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Tool::Select => "Click a creature to inspect it; hold and drag to carry it (scroll lifts it). Boulders can be dragged too.",
            Tool::Plant => "Click or hold and sweep over the ground to plant food.",
            Tool::Meat => "Click to drop a chunk of meat.",
            Tool::Rock => "Click to place a fixed rock.",
            Tool::Boulder => "Click to place a boulder that can roll and be pushed.",
            Tool::Creature => "Click to drop a new creature from the sky (bred from the gene pool or random).",
            Tool::Remove => "Click a creature, plant, meat or obstacle to remove it.",
            Tool::Stones => "Click to scatter a few loose stones there: creatures can pick them up, carry them and pile them (if they evolve to).",
            Tool::Meteor => "Click to call a meteor down there: a crater, a blast that throws and hurts what's near and kills what it lands on, and fire.",
            Tool::Whirlwind => "Click to set a whirlwind down there: for 25 seconds it wanders the island, lifting and flinging creatures and tearing up plants.",
            Tool::Raise => "Hold and sweep to raise the land (the brush sets how wide). Out of the sea, it makes new land.",
            Tool::Lower => "Hold and sweep to lower the land (the brush sets how wide). Below the sea, it lets the sea in.",
            Tool::Spring => "Click to make an eternal spring there: water wells up forever, runs downhill and fills the hollows it reaches. Click a spring to stop it.",
            Tool::Quake => "Click to split the land with an earthquake there: a crack opens across your view, one side heaves up, and everything nearby shakes.",
            Tool::Landfall => "Click to drop a chunk of land from the sky there: a hill rises where it lands (out of the sea, new land), crushing what's under it.",
            Tool::Manna => "Click to let food fall from heaven there: a ring of full-grown plants.",
            Tool::Tsunami => "Click a shore and a great wave rolls in from the open sea beyond it, across the island: it floods the low ground, carries creatures off, holds them under, and sweeps away the plants it covers.",
            Tool::Totem => "Click to raise a totem (love, war or fear: pick beside the tools); within 16 m it drives creatures to breed, to fight, or makes them want to run. Click a totem to take it down.",
        }
    }
}

/// Something being carried.
pub struct Drag {
    /// How high over the ground, or the water, it's held, m.
    lift: f32,
    /// Where it's being carried to.
    pub at: Vec3,
    /// How far from the eye it goes at most: near the horizon a pixel is worth a whole valley.
    reach: f32,
}

/// Something pressed on but not yet lifted: a click only picks it.
struct Grip {
    grab: Command,
    point: Vec3,
    cursor: Vec2,
    since: f64,
}

impl Grip {
    /// Whether the press has become a hold.
    fn held(&self, cursor: Option<Vec2>, lines: f32, now: f64) -> bool {
        cursor.is_some_and(|c| c.distance(self.cursor) > HOLD_MOVED) || lines != 0.0 || now - self.since >= HOLD_AFTER
    }
}

/// A press becomes a hold once the cursor has gone this far, in pixels, or this long after, s.
const HOLD_MOVED: f32 = 5.0;
const HOLD_AFTER: f64 = 0.3;
/// How high something is lifted at first, m, and the highest the wheel lifts it.
const LIFT: f32 = 0.5;
const LIFT_MOST: f32 = 80.0;

/// Where something held `lift` m over the ground is carried to by the cursor's ray: over what the
/// cursor points at, uphill and down, so it's never dragged through a hill. None toward the sky.
fn carried_to(snap: &evolve_sim::Snapshot, ray: Ray3d, lift: f32, reach: f32) -> Option<Vec3> {
    let up = Vec3::Y * lift;
    let mut p = crate::camera::ground_hit(snap, ray.origin - up, *ray.direction, reach)? + up;
    let t = &snap.terrain;
    if t.res >= 3 {
        let half = (t.half() - 1.0).max(1.0);
        (p.x, p.z) = (p.x.clamp(-half, half), p.z.clamp(-half, half));
        // Held down in the water, but not into the bottom.
        p.y = p.y.max(t.height_at(p.x, p.z) + 0.3);
    }
    Some(p)
}

/// Scripted pointer for `--pick-test`: drives the real tool code without a mouse.
#[derive(Resource, Default)]
pub struct FakePointer {
    pub pos: Option<Vec2>,
    pub just_pressed: bool,
    pub pressed: bool,
    pub just_released: bool,
}

#[derive(Resource)]
pub struct ToolState {
    pub tool: Tool,
    pub brush: f32,
    pub obstacle_size: f32,
    pub drag: Option<Drag>,
    grip: Option<Grip>,
    /// A zoo creature waiting to be placed with the next click: (zoo id, name, copies).
    pub zoo_place: Option<(u64, String, u32)>,
    /// A power just called down at a spot, for miracles.rs to carry out.
    pub summon: Option<(Tool, Vec3)>,
    /// What the next totem stirs.
    pub totem: evolve_sim::acts::TotemKind,
    paint_timer: f32,
}

impl Default for ToolState {
    fn default() -> Self {
        Self {
            tool: Tool::Select,
            brush: 3.0,
            obstacle_size: 2.0,
            drag: None,
            grip: None,
            zoo_place: None,
            summon: None,
            totem: evolve_sim::acts::TotemKind::Love,
            paint_timer: 0.0,
        }
    }
}

impl ToolState {
    /// Whether the hand has something in it, or may be about to: the wheel lifts it then.
    pub fn holding(&self) -> bool {
        self.drag.is_some() || self.grip.is_some()
    }
}

/// Something a click can land on.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Hit {
    Creature { id: u64, part: u16 },
    Plant(u64),
    Meat(u64),
    Obstacle(u64),
    Terrain,
}

impl Plugin for ToolsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ToolState>()
            .init_resource::<FakePointer>()
            .init_resource::<crate::aim::Aim>()
            .add_systems(
            Update,
            (
                pick_test.before(use_tool),
                use_tool,
                crate::aim::look.after(use_tool),
                hotkeys.run_if(crate::ui::keys_free),
                select_first_for_screenshot,
            ),
        );
    }
}

fn cursor_ray(cursor: Option<Vec2>, camera: (&Camera, &GlobalTransform)) -> Option<Ray3d> {
    camera.0.viewport_to_world(camera.1, cursor?).ok()
}

/// Where the nearest totem stands whose pole (up to its head) the ray passes within a meter of.
pub fn totem_on_ray(ray: Ray3d, totems: &[([f32; 3], evolve_sim::acts::TotemKind)]) -> Option<Vec3> {
    let (o, d) = (ray.origin, *ray.direction);
    totems
        .iter()
        .filter_map(|&(p, _)| {
            let base = Vec3::from_array(p);
            // The closest points of the ray and the pole: how high up the pole, then how far along the ray.
            let w = o - base;
            let level = (1.0 - d.y * d.y).max(1e-6);
            let up = ((w.y - d.y * d.dot(w)) / level).clamp(0.0, 4.8);
            let along = (d.y * up - d.dot(w)).max(0.0);
            let miss = (o + d * along).distance(base + Vec3::Y * up);
            (miss < 1.0).then_some((along, base))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, base)| base)
}

/// How near a creature a click still takes it, as an angle: about 9 pixels on a screen 900 high.
const NEAR_MISS: f32 = 0.01;

/// The creature a click just missed, if any: the nearest to the ray (origin, direction) by angle,
/// no farther off than `reach` m, where the ray strikes something. A creature seen from afar is a
/// few pixels wide and on the move, too small to have to hit exactly. Gives its id, the part, and
/// that part's middle.
fn near_miss(ray: Ray3d, creatures: &[CreatureView], reach: f32, playback: &Playback) -> Option<(u64, u16, Vec3)> {
    let mut best = None;
    let mut least = NEAR_MISS;
    for c in creatures {
        // Where it's drawn, which is a little behind where the world has it by now.
        let drawn = playback.creature(c.id, c.parts.len());
        for (k, p) in c.parts.iter().enumerate() {
            let at = drawn.map_or(Vec3::from_array(p.pos), |d| d.part(k).0);
            let along = (at - ray.origin).dot(*ray.direction);
            if along < 0.5 || along > reach + 1.0 {
                continue;
            }
            // From its skin, or thereabouts: a limb counts as no thicker than it is.
            let thick = match p.shape {
                PartShape::Box { half: [x, y, z] } => x.min(y).min(z),
                PartShape::Capsule { radius, .. } => radius,
            };
            let off = (ray.origin + *ray.direction * along).distance(at) - thick;
            if off / along < least {
                least = off / along;
                best = Some((c.id, k as u16, at));
            }
        }
    }
    best
}

/// What a line of sight strikes: the entity (none for the ground), where, and how far off.
type Struck = (Option<Entity>, Vec3, f32);

/// The nearer of a thing and the ground. The thing counts as in front also a little way below the
/// ground: feet sink into it, and from afar the ground is drawn more coarsely than it is.
fn nearer(thing: Option<Struck>, ground: Option<Struck>) -> Option<Struck> {
    match (thing, ground) {
        (Some(t), Some(g)) => Some(if t.2 < g.2 * 1.01 + 0.3 { t } else { g }),
        (t, g) => t.or(g),
    }
}

/// What a click along a ray would land on.
pub struct Target {
    pub hit: Hit,
    pub point: Vec3,
}

/// Finds what's under the cursor, for a click and for what's shown before it alike.
#[derive(SystemParam)]
#[allow(clippy::type_complexity)]
pub struct Picker<'w, 's> {
    cast: MeshRayCast<'w, 's>,
    pickable: Query<'w, 's, (), Or<(With<PartOf>, With<PlantOf>, With<MeatOf>, With<ObstacleOf>)>>,
    parts: Query<'w, 's, &'static PartOf>,
    plants: Query<'w, 's, &'static PlantOf>,
    meat: Query<'w, 's, &'static MeatOf>,
    obstacles: Query<'w, 's, &'static ObstacleOf>,
    playback: Res<'w, Playback>,
}

impl Picker<'_, '_> {
    /// What a click with `tool` lands on: the first thing the ray strikes or, for the tools that
    /// take creatures, one it just missed. The ground is looked up in the world's own heights:
    /// its meshes have millions of triangles, and this is asked many times a second.
    pub fn target(&mut self, tool: Tool, ray: Ray3d, snap: &evolve_sim::Snapshot) -> Option<Target> {
        let filter = |e: Entity| self.pickable.contains(e);
        let settings = MeshRayCastSettings::default().with_filter(&filter);
        let thing = self.cast.cast_ray(ray, &settings).first().map(|(e, h)| (Some(*e), h.point, h.distance));
        let far = thing.map_or(5000.0, |t| t.2);
        let ground = crate::camera::bottom_hit(snap, ray.origin, *ray.direction, far).map(|p| (None, p, p.distance(ray.origin)));
        let struck = nearer(thing, ground);
        let hit = struck.map(|(e, ..)| {
            let Some(e) = e else {
                return Hit::Terrain;
            };
            if let Ok(p) = self.parts.get(e) {
                Hit::Creature { id: p.creature, part: p.part }
            } else if let Ok(p) = self.plants.get(e) {
                Hit::Plant(p.0)
            } else if let Ok(m) = self.meat.get(e) {
                Hit::Meat(m.0)
            } else if let Ok(o) = self.obstacles.get(e) {
                Hit::Obstacle(o.0)
            } else {
                Hit::Terrain
            }
        });
        let near = match (tool, hit) {
            // Plants and meat are nothing to Select, so a creature beside them counts.
            (Tool::Select, None | Some(Hit::Terrain | Hit::Plant(_) | Hit::Meat(_))) | (Tool::Remove, None | Some(Hit::Terrain)) => {
                near_miss(ray, &snap.creatures, struck.map_or(f32::MAX, |s| s.2), &self.playback)
            }
            _ => None,
        };
        match near {
            Some((id, part, at)) => Some(Target { hit: Hit::Creature { id, part }, point: at }),
            None => Some(Target { hit: hit?, point: struck?.1 }),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn use_tool(
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&Camera, &GlobalTransform), With<MainCamera>>,
    buttons: Res<ButtonInput<MouseButton>>,
    scroll: Res<AccumulatedMouseScroll>,
    egui_wants: Res<EguiWantsInput>,
    time: Res<Time>,
    mut picker: Picker,
    snap: Res<Snap>,
    link: Res<SimLink>,
    mut tools: ResMut<ToolState>,
    fake: Res<FakePointer>,
) {
    let scripted = fake.pos.is_some();
    let cursor = fake.pos.or_else(|| window.cursor_position());
    let ray = cursor_ray(cursor, (camera.0, camera.1));
    let just_pressed = buttons.just_pressed(MouseButton::Left) || fake.just_pressed;
    let held = buttons.pressed(MouseButton::Left) || fake.pressed;
    let just_released = buttons.just_released(MouseButton::Left) || fake.just_released;

    let lines = match scroll.unit {
        MouseScrollUnit::Line => scroll.delta.y,
        MouseScrollUnit::Pixel => scroll.delta.y / 40.0,
    };

    // Pressed on, and let go before it was held: only picked. Nothing is jolted by a click.
    if let Some(g) = &tools.grip {
        if just_released || !held {
            tools.grip = None;
            return;
        }
        if !g.held(cursor, lines, time.elapsed_secs_f64()) {
            return;
        }
        if let Some(g) = tools.grip.take() {
            let far = g.point.distance(camera.1.translation());
            tools.drag = Some(Drag { lift: LIFT, at: g.point, reach: 2.5 * far + 20.0 });
            link.cmd(g.grab);
        }
    }

    // Dragging continues even over UI panels, and always ends on release.
    if let Some(d) = &mut tools.drag {
        if just_released || !held {
            tools.drag = None;
            link.cmd(Command::Release);
            return;
        }
        // A notch is worth more from far off, where half a meter doesn't show.
        let notch = (0.01 * d.at.distance(camera.1.translation())).max(0.5);
        d.lift = (d.lift + lines * notch).clamp(-5.0, LIFT_MOST);
        if let Some(p) = ray.and_then(|r| carried_to(&snap.0, r, d.lift, d.reach)) {
            d.at = p;
            link.cmd(Command::DragTo(p.to_array()));
        }
        return;
    }

    if egui_wants.wants_any_pointer_input() && !scripted {
        return;
    }
    let pressed = just_pressed;
    let painting = matches!(tools.tool, Tool::Plant | Tool::Raise | Tool::Lower) && held;
    if !pressed && !painting {
        return;
    }
    let Some(ray) = ray else {
        return;
    };
    let target = picker.target(tools.tool, ray, &snap.0);
    // What's worked on the ground is worked where its marker shows: on the ground under the
    // cursor, whatever leaves are in between. What's put down can also go on top of a rock.
    let on_rock = matches!(tools.tool, Tool::Meat | Tool::Rock | Tool::Boulder | Tool::Creature | Tool::Stones)
        && matches!(target, Some(Target { hit: Hit::Obstacle(_), .. }));
    let (kind, point) = if matches!(tools.tool, Tool::Select | Tool::Remove) || on_rock {
        match target {
            Some(t) => (t.hit, t.point),
            None => {
                if tools.tool == Tool::Select {
                    link.cmd(Command::Select(None));
                }
                return;
            }
        }
    } else {
        match crate::aim::spot(&snap.0, ray) {
            Some(p) => (Hit::Terrain, p),
            None => return,
        }
    };
    if scripted {
        let what = match kind {
            Hit::Creature { id, part } => format!("creature #{id} part {part}"),
            Hit::Plant(id) => format!("plant #{id}"),
            Hit::Meat(id) => format!("meat #{id}"),
            Hit::Obstacle(id) => format!("obstacle #{id}"),
            Hit::Terrain => "terrain".into(),
        };
        println!("pick-test: pointer takes {what} at {point:.2}");
    }

    if painting {
        tools.paint_timer -= time.delta_secs();
        if !pressed && tools.paint_timer > 0.0 {
            return;
        }
        tools.paint_timer = 0.08;
        match tools.tool {
            Tool::Raise | Tool::Lower => link.cmd(Command::Terraform {
                at: point.to_array(),
                radius: tools.brush,
                amount: if tools.tool == Tool::Raise { 0.15 } else { -0.15 },
            }),
            _ => {
                let count = (tools.brush * 0.6).ceil().max(1.0) as u32;
                link.cmd(Command::SpawnPlants {
                    center: point.to_array(),
                    radius: tools.brush,
                    count,
                });
            }
        }
        return;
    }

    let rng_yaw = (time.elapsed_secs() * 7.31).sin() * std::f32::consts::PI;
    let size = tools.obstacle_size;
    let mut grip = None;
    match (tools.tool, kind) {
        (Tool::Select, Hit::Creature { id, part }) => {
            link.cmd(Command::Select(Some(id)));
            // Held by the spot that was pressed on as it's drawn.
            let held = snap.0.creatures.iter().find(|c| c.id == id).and_then(|c| {
                let p = c.parts.get(part as usize)?;
                let drawn = picker.playback.creature(id, c.parts.len()).map(|d| d.part(part as usize));
                Some(drawn.unwrap_or((Vec3::from_array(p.pos), Quat::from_array(p.rot))))
            });
            let local = held.map_or(Vec3::ZERO, |(pos, rot)| rot.inverse() * (point - pos));
            let target = (point + Vec3::Y * LIFT).to_array();
            grip = Some(Command::GrabCreature { creature: id, part: part as usize, local: local.to_array(), target });
        }
        (Tool::Select, Hit::Obstacle(id)) => {
            if let Some(o) = snap.0.obstacles.iter().find(|o| o.id == id && o.dynamic) {
                let (pos, rot) = picker.playback.stone(id).unwrap_or((Vec3::from_array(o.pos), Quat::from_array(o.rot)));
                let local = rot.inverse() * (point - pos);
                grip = Some(Command::GrabObstacle { obstacle: id, local: local.to_array(), target: (point + Vec3::Y * LIFT).to_array() });
            }
        }
        (Tool::Select, _) => link.cmd(Command::Select(None)),
        (Tool::Meat, _) => link.cmd(Command::SpawnMeat {
            pos: point.to_array(),
        }),
        (Tool::Rock, _) => {
            let s = size * (0.75 + 0.25 * rng_yaw.cos().abs());
            link.cmd(Command::SpawnObstacle {
                pos: point.to_array(),
                shape: ObstacleShape::Box {
                    half: [s * 0.5, s * 0.35, s * 0.4],
                },
                dynamic: false,
                yaw: rng_yaw,
            });
        }
        (Tool::Boulder, _) => link.cmd(Command::SpawnObstacle {
            pos: point.to_array(),
            shape: ObstacleShape::Ball { radius: size * 0.4 },
            dynamic: true,
            yaw: rng_yaw,
        }),
        (Tool::Creature, _) => match tools.zoo_place.take() {
            Some((id, _, count)) => link.0.send(evolve_sim::Control::ZooDrop {
                id,
                target: evolve_sim::ZooTarget::This,
                pos: Some(point.to_array()),
                count,
            }),
            None => link.cmd(Command::SpawnCreature {
                pos: Some(point.to_array()),
                from: None,
                count: 1,
            }),
        },
        (Tool::Remove, Hit::Creature { id, .. }) => link.cmd(Command::RemoveCreature(id)),
        (Tool::Remove, Hit::Plant(id)) => link.cmd(Command::RemovePlant(id)),
        (Tool::Remove, Hit::Meat(id)) => link.cmd(Command::RemoveMeat(id)),
        (Tool::Remove, Hit::Obstacle(id)) => link.cmd(Command::RemoveObstacle(id)),
        (Tool::Meteor, _) => tools.summon = Some((tools.tool, point)),
        (Tool::Stones, _) => {
            for k in 0..5 {
                let a = rng_yaw + k as f32 * 1.3;
                let r = 0.4 + 0.5 * k as f32;
                link.cmd(Command::SpawnObstacle {
                    pos: (point + Vec3::new(a.cos() * r, 0.0, a.sin() * r)).to_array(),
                    shape: evolve_sim::carry::stone_shape(((rng_yaw * 3.7 + k as f32 * 0.61).sin() + 1.0) * 0.5),
                    dynamic: true,
                    yaw: a,
                });
            }
        }
        (Tool::Whirlwind, _) => link.cmd(Command::Whirlwind { at: point.to_array() }),
        (Tool::Spring, _) => link.cmd(Command::Spring { at: point.to_array() }),
        (Tool::Manna, _) => link.cmd(Command::Manna { at: point.to_array() }),
        (Tool::Tsunami, _) => tools.summon = Some((tools.tool, point)),
        (Tool::Totem, _) => {
            // The ray passes through a totem to the ground behind it: a click on one takes it down.
            let at = totem_on_ray(ray, &snap.0.totems).unwrap_or(point);
            link.cmd(Command::Totem { at: at.to_array(), kind: tools.totem })
        }
        (Tool::Quake | Tool::Landfall, _) => tools.summon = Some((tools.tool, point)),
        _ => {}
    }
    if let (Some(grab), Some(cursor)) = (grip, cursor) {
        tools.grip = Some(Grip { grab, point, cursor, since: time.elapsed_secs_f64() });
    }
}

fn hotkeys(
    keys: Res<ButtonInput<KeyCode>>,
    in_use: Res<crate::ui::KeysInUse>,
    snap: Res<Snap>,
    link: Res<SimLink>,
    mut tools: ResMut<ToolState>,
) {
    let digits = [
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
        KeyCode::Digit5,
        KeyCode::Digit6,
        KeyCode::Digit7,
        KeyCode::Digit8,
    ];
    // Number keys pick the everyday tools; the powers are in their menu.
    for (k, t) in digits.iter().zip(Tool::ALL.into_iter().filter(|t| !t.is_power())) {
        if keys.just_pressed(*k) {
            tools.tool = t;
        }
    }
    if keys.just_pressed(KeyCode::Delete)
        && let Some(sel) = &snap.0.selected
    {
        link.cmd(Command::RemoveCreature(sel.id));
    }
    // Esc puts away an open menu or question first.
    if keys.just_pressed(KeyCode::Escape) && !in_use.dismissable {
        link.cmd(Command::Select(None));
        tools.zoo_place = None;
    }
}

/// For `--select-first` screenshot runs: select some creature once the world has any.
fn select_first_for_screenshot(
    args: Res<crate::Args>,
    snap: Res<Snap>,
    link: Res<SimLink>,
    mut cam: ResMut<crate::camera::OrbitCam>,
    mut done: Local<bool>,
) {
    if *done || !args.select_first {
        return;
    }
    if let Some(c) = snap.0.creatures.iter().max_by_key(|c| c.parts.len()) {
        link.cmd(Command::Select(Some(c.id)));
        cam.follow = true;
        cam.focus = Vec3::from_array(c.parts[0].pos);
        *done = true;
    }
}

/// `--pick-test`: press on the followed creature's torso (the middle of the screen can fall
/// between its limbs), drag it sideways for a second and a half, and report how far the creature moved.
fn pick_test(
    args: Res<crate::Args>,
    frames: Res<bevy::diagnostic::FrameCount>,
    window: Single<&Window, With<PrimaryWindow>>,
    snap: Res<Snap>,
    camera: Single<(&Camera, &GlobalTransform), With<MainCamera>>,
    playback: Res<Playback>,
    mut fake: ResMut<FakePointer>,
    mut start: Local<Option<(u64, Vec3)>>,
    mut from: Local<Vec2>,
) {
    if !args.pick_test {
        return;
    }
    let f = frames.0;
    let begin = args.frames.saturating_sub(150);
    let center = Vec2::new(window.width() * 0.5, window.height() * 0.5);
    fake.just_pressed = false;
    fake.just_released = false;
    let torso_of = |id: u64| {
        snap.0
            .creatures
            .iter()
            .find(|c| c.id == id)
            .map(|c| Vec3::from_array(c.parts[0].pos))
    };
    if f == begin {
        // Pressed on where it's drawn, like anybody would.
        let torso = snap.0.selected.as_ref().and_then(|s| playback.torso(s.id).or_else(|| torso_of(s.id)));
        *from = torso.and_then(|p| camera.0.world_to_viewport(camera.1, p).ok()).unwrap_or(center);
        fake.pos = Some(*from);
        fake.just_pressed = true;
        fake.pressed = true;
        if let Some(sel) = &snap.0.selected {
            *start = torso_of(sel.id).map(|p| (sel.id, p));
        }
    } else if f > begin && f < begin + 90 {
        fake.pos = Some(*from + Vec2::new((f - begin) as f32 * 3.0, 0.0));
    } else if f == begin + 90 {
        if let Some((id, p0)) = *start {
            match torso_of(id) {
                Some(p1) => println!(
                    "pick-test: {} creature #{id} torso moved {:.2} m (from {p0:.2} to {p1:.2})",
                    if snap.0.grabbing { "held," } else { "NOT HELD," },
                    (p1 - p0).length()
                ),
                None => println!("pick-test: creature #{id} is gone"),
            }
        }
        fake.just_released = true;
        fake.pressed = false;
    } else if f == begin + 91 {
        fake.pos = None;
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use evolve_sim::snapshot::PartView;

    /// A creature of one part, for tests here and elsewhere.
    pub fn creature(id: u64, at: Vec3) -> CreatureView {
        CreatureView {
            id,
            color: [1.0; 3],
            parts: vec![PartView {
                pos: at.to_array(),
                rot: Quat::IDENTITY.to_array(),
                shape: PartShape::Box { half: [0.4, 0.2, 0.2] },
            }],
            energy: 1.0,
            health: 1.0,
            diet: 0.0,
            generation: 0,
            age: 0.0,
            neurons: 0,
            attacking: false,
            mating: false,
            drowning: false,
            heaven: false,
            in_water: 0.0,
            score: 0.0,
            mass: 1.0,
            children: 0,
            kills: 0,
            food: 0.0,
            distance: 0.0,
            voice: [0.0; 4],
            call: 0.0,
            call_pitch: 0.0,
            speed: 0.0,
        }
    }

    #[test]
    fn a_runner_is_picked_where_it_is_drawn() {
        use bevy::ecs::system::RunSystemOnce;
        // Drawn at the start, while the world has it 5 m further on already.
        let at = |x: f32| vec![creature(7, Vec3::new(x, 0.0, 0.0))];
        let mut world = World::new();
        world.insert_resource(Snap(std::sync::Arc::new(evolve_sim::Snapshot { creatures: at(0.0), ..Default::default() })));
        world.init_resource::<Time>();
        world.init_resource::<Playback>();
        world.run_system_once(crate::playback::play).unwrap();
        let down = |x: f32| Ray3d::new(Vec3::new(x, 20.0, 0.0), Dir3::NEG_Y);
        let got = |x: f32| near_miss(down(x), &at(5.0), 40.0, world.resource::<Playback>()).map(|h| h.0);
        assert_eq!((got(0.0), got(5.0)), (Some(7), None));
    }

    #[test]
    fn a_hill_hides_what_is_well_behind_it() {
        let at = |far: f32| Some((Some(Entity::PLACEHOLDER), Vec3::ZERO, far));
        let ground = |far: f32| Some((None, Vec3::ZERO, far));
        let takes = |t, g| nearer(t, g).map(|s: Struck| s.0.is_some());
        assert_eq!(takes(at(20.0), ground(40.0)), Some(true));
        assert_eq!(takes(at(20.2), ground(20.0)), Some(true), "a foot in the grass");
        assert_eq!(takes(at(60.0), ground(40.0)), Some(false));
        assert_eq!((takes(at(9.0), None), takes(None, ground(9.0)), takes(None, None)), (Some(true), Some(false), None));
    }

    #[test]
    fn a_click_does_not_pick_a_creature_up() {
        let g = Grip { grab: Command::Release, point: Vec3::ZERO, cursor: Vec2::new(400.0, 300.0), since: 10.0 };
        let at = |x: f32| Some(Vec2::new(400.0 + x, 300.0));
        assert!(!g.held(at(0.0), 0.0, 10.1), "a click");
        assert!(!g.held(at(3.0), 0.0, 10.2), "by an unsteady hand");
        assert!(g.held(at(8.0), 0.0, 10.05), "a drag, at once");
        assert!(g.held(at(0.0), 1.0, 10.05), "lifted with the wheel");
        assert!(g.held(at(0.0), 0.0, 10.4), "held still");
    }

    #[test]
    fn what_is_carried_stays_over_the_ground_under_the_cursor() {
        let p = evolve_sim::SimParams { world_size: 80.0, terrain_resolution: 65, ..Default::default() };
        let mut snap = evolve_sim::Snapshot { params: p.clone(), ..Default::default() };
        snap.terrain = std::sync::Arc::new(evolve_sim::terrain::Terrain::generate(&p, 1));
        let t = snap.terrain.clone();
        let eye = Vec3::new(0.0, 45.0, 55.0);
        let toward = |x: f32, z: f32| Ray3d::new(eye, Dir3::new(Vec3::new(x, t.height_at(x, z), z) - eye).unwrap());
        for (x, z) in [(0.0, 0.0), (-20.0, 10.0), (25.0, -30.0), (10.0, 20.0)] {
            for lift in [0.5, 6.0, 30.0] {
                let p = carried_to(&snap, toward(x, z), lift, 300.0).expect("over the ground");
                let top = t.height_at(p.x, p.z).max(t.water_surface(p.x, p.z, snap.params.water_level));
                assert!((p.y - top - lift).abs() < 0.6, "{lift} m up at {p}, {} over it", p.y - top);
            }
            // Lowered past the bottom, it rests on it.
            let p = carried_to(&snap, toward(x, z), -5.0, 300.0).unwrap();
            assert!(p.y >= t.height_at(p.x, p.z) + 0.29);
        }
        // Dragged off the island it stays at its edge, and toward the sky it stays where it was.
        let off = carried_to(&snap, Ray3d::new(eye, Dir3::new(Vec3::new(3.0, -0.6, -1.0)).unwrap()), 0.5, 300.0);
        assert!(off.is_none_or(|p| p.x.abs() <= t.half() && p.z.abs() <= t.half()));
        assert!(carried_to(&snap, Ray3d::new(eye, Dir3::Y), 0.5, 300.0).is_none());
    }

    #[test]
    fn a_click_just_beside_a_far_creature_takes_it() {
        let ray = Ray3d::new(Vec3::ZERO, Dir3::NEG_Z);
        let got = |c: &[CreatureView], reach: f32| near_miss(ray, c, reach, &Playback::default()).map(|h| h.0);
        // Half a meter beside it: a few pixels from 100 m, a good way off from 5 m.
        assert_eq!(got(&[creature(1, Vec3::new(0.8, 0.0, -100.0))], 200.0), Some(1));
        assert_eq!(got(&[creature(1, Vec3::new(0.8, 0.0, -5.0))], 200.0), None);
        // Not behind a hill, nor behind the camera; and of two, the one nearer the cursor.
        assert_eq!(got(&[creature(1, Vec3::new(0.8, 0.0, -100.0))], 50.0), None);
        assert_eq!(got(&[creature(1, Vec3::new(0.0, 0.0, 100.0))], 200.0), None);
        let two = [creature(1, Vec3::new(0.9, 0.0, -100.0)), creature(2, Vec3::new(-0.5, 0.0, -90.0))];
        assert_eq!(got(&two, 200.0), Some(2));
    }
}
