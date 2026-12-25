//! Orbit camera: right-drag to orbit, middle-drag to pan, scroll to zoom toward the cursor,
//! WASD/QE to move, F to follow the selected creature, Home to see the whole island.
//!
//! Every ease here is worked out from the time a frame took, so it feels the same at 30 and at
//! 60 frames a second.

use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollUnit};
use bevy::light::ShadowFilteringMethod;
use bevy::post_process::bloom::Bloom;
use bevy::prelude::*;
use bevy::render::view::{ColorGrading, Hdr, Msaa};
use bevy::window::PrimaryWindow;
use bevy_egui::input::EguiWantsInput;
use evolve_sim::snapshot::{Snapshot, TreeView};

use crate::director::crown;
use crate::tools::ToolState;
use crate::ui::KeysInUse;
use crate::{Args, Snap};

pub struct CameraPlugin;

#[derive(Component)]
pub struct MainCamera;

#[derive(Resource)]
pub struct OrbitCam {
    pub focus: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub follow: bool,
    /// How hard the view is shaking (a meteor strike nearby), m; it dies away by itself.
    pub shake: f32,
    /// How fast the focus is moving, m/s, and the view turning, rad/s. The keys ease these up and
    /// down, and whatever was moving the camera (following, the director) leaves them behind, so
    /// the view coasts to a stop instead of halting dead.
    pub vel: Vec3,
    pub spin: f32,
    /// The director set the view this frame, so nothing here should move it on.
    pub driven: bool,
    /// Speeds the keys held down ask for.
    want_vel: Vec3,
    want_spin: f32,
    /// Zooming still to come, as the logarithm of how many times farther; how briskly it comes;
    /// and the spot on the ground it keeps still on screen.
    zoom: f32,
    zoom_rate: f32,
    anchor: Option<Vec3>,
    /// The creature being followed, and how.
    followed: Option<u64>,
    chase: Chase,
    /// Extra distance while crossing the island to a creature, so it flies over, not through.
    rise: f32,
    /// How far the eye stands aside from leaves it would be inside.
    aside: Vec3,
    /// The farthest it zooms out in this world, m.
    farthest: f32,
    /// On its way back over the middle of the island.
    homing: bool,
}

impl Default for OrbitCam {
    fn default() -> Self {
        Self {
            focus: Vec3::ZERO,
            yaw: 0.6,
            pitch: 0.75,
            distance: 150.0,
            follow: false,
            shake: 0.0,
            vel: Vec3::ZERO,
            spin: 0.0,
            driven: false,
            want_vel: Vec3::ZERO,
            want_spin: 0.0,
            zoom: 0.0,
            zoom_rate: ZOOM_RATE,
            anchor: None,
            followed: None,
            chase: Chase::default(),
            rise: 0.0,
            aside: Vec3::ZERO,
            farthest: farthest(0.0),
            homing: false,
        }
    }
}

impl Plugin for CameraPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<OrbitCam>()
            .add_systems(Startup, spawn_camera)
            .add_systems(Update, (mouse_control, key_control, move_camera, apply_camera).chain());
    }
}

fn spawn_camera(mut commands: Commands, args: Res<Args>, fill: Res<crate::env::SkyFill>, mut cam: ResMut<OrbitCam>) {
    if let Some([x, z, d, yaw, pitch]) = args.camera {
        *cam = OrbitCam {
            focus: Vec3::new(x, 0.0, z),
            yaw,
            pitch,
            distance: d,
            ..default()
        };
    }
    // HDR so the sun, lightning and highlights can bloom; env.rs drives the fog every frame.
    commands.spawn((
        Camera3d::default(),
        Hdr,
        Tonemapping::TonyMcMapface,
        Msaa::Sample4,
        ShadowFilteringMethod::Gaussian,
        ColorGrading::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: 50f32.to_radians(),
            near: 0.1,
            far: 20_000.0,
            ..default()
        }),
        Transform::from_xyz(0.0, 80.0, 120.0).looking_at(Vec3::ZERO, Vec3::Y),
        DistanceFog {
            color: crate::scene::SKY,
            falloff: FogFalloff::ExponentialSquared { density: 0.0004 },
            ..default()
        },
        fill.light(),
        MainCamera,
    ));
}

/// Soft bloom: enough for the sun, lightning and highlights to glow without hazing the scene.
pub fn bloom() -> Bloom {
    Bloom {
        intensity: 0.07,
        ..Bloom::NATURAL
    }
}

/// The closest it zooms, m.
const NEAREST: f32 = 2.0;

/// The farthest it zooms out, m: where the whole of a world `size` m across shows, corners and
/// all, with some sea round it; farther only makes it smaller.
fn farthest(size: f32) -> f32 {
    (2.2 * size).clamp(400.0, 2500.0)
}

/// How much of the distance is left after zooming in by one notch of the wheel.
const NOTCH: f32 = 0.9;
/// How briskly a zoom happens, in 1/s: most of it within a fifth of a second.
const ZOOM_RATE: f32 = 12.0;
/// The same for the zoom that comes of going to follow a creature from far off, and how near it
/// goes: from farther than `FAR_OFF` a creature is only a speck.
const APPROACH_RATE: f32 = 1.8;
const APPROACH_TO: f32 = 25.0;
const FAR_OFF: f32 = 60.0;
/// Home looks at the island from this many times its width away.
const HOME: f32 = 1.0;
const HOME_PITCH: f32 = 0.75;
/// The view is on something this near the middle of it, m.
const ON_IT: f32 = 3.0;
/// How quickly the keys' motion starts and stops, in 1/s.
const KEY_RATE: f32 = 9.0;
/// How quickly the focus settles onto the ground under it, in 1/s.
const SETTLE_RATE: f32 = 10.0;
/// The cursor counts as pointing at the ground up to this many times the camera's distance away;
/// beyond, near the horizon, a pixel is worth too many meters.
const REACH: f32 = 4.0;

/// A button that went down over the world, and where the cursor was last frame.
#[derive(Default)]
struct Dragging {
    orbit: bool,
    pan: bool,
    /// Height of the ground taken hold of, for panning.
    level: f32,
    cursor: Option<Vec2>,
}

#[allow(clippy::too_many_arguments)]
fn mouse_control(
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    egui: Res<EguiWantsInput>,
    tools: Res<ToolState>,
    snap: Res<Snap>,
    window: Single<&Window, With<PrimaryWindow>>,
    view: Single<(&Transform, &Projection), With<MainCamera>>,
    mut drag: Local<Dragging>,
    mut cam: ResMut<OrbitCam>,
) {
    let free = !egui.wants_any_pointer_input();
    let size = Vec2::new(window.width(), window.height());
    let fov = match view.1 {
        Projection::Perspective(p) => p.fov,
        _ => 50f32.to_radians(),
    };
    let eye = view.0.translation;
    let toward = |at: Vec2| view.0.rotation * pointer_dir(at, size, fov);
    let cursor = window.cursor_position();

    // A drag belongs to where it began: one begun over the world carries on across a panel, and
    // one begun on a panel never turns the world.
    if buttons.just_pressed(MouseButton::Right) {
        drag.orbit = free;
    }
    drag.orbit &= buttons.pressed(MouseButton::Right);
    if buttons.just_pressed(MouseButton::Middle) {
        drag.pan = free;
        drag.level = cursor
            .and_then(|c| ground_hit(&snap.0, eye, toward(c), cam.distance * REACH))
            .map_or(cam.focus.y, |p| p.y);
    }
    drag.pan &= buttons.pressed(MouseButton::Middle);

    if drag.orbit && motion.delta != Vec2::ZERO {
        cam.homing = false;
        cam.yaw -= motion.delta.x * 0.005;
        cam.pitch = (cam.pitch + motion.delta.y * 0.005).clamp(0.05, 1.55);
        cam.spin = 0.0;
    }
    if drag.pan {
        let px = drag_pixels(drag.cursor, cursor, motion.delta, size);
        if px != Vec2::ZERO {
            // The ground taken hold of stays under the cursor.
            let now = cursor.or(drag.cursor).unwrap_or(size * 0.5);
            let reach = cam.distance * REACH;
            let at = |c: Vec2| on_level(eye, toward(c), drag.level, reach);
            let d = at(now - px) - at(now);
            cam.focus = keep_near(cam.focus, cam.focus + Vec3::new(d.x, 0.0, d.y), world_size(&snap));
            cam.vel = Vec3::ZERO;
            (cam.follow, cam.homing) = (false, false);
        }
    }
    drag.cursor = cursor;

    // While dragging a creature, the wheel lifts it instead of zooming.
    if free && scroll.delta.y != 0.0 && !tools.holding() {
        let lines = match scroll.unit {
            MouseScrollUnit::Line => scroll.delta.y,
            MouseScrollUnit::Pixel => scroll.delta.y / 40.0,
        };
        // A new way round drops what was left of the old one, so it answers at once.
        let more = lines * NOTCH.ln();
        let left = if cam.zoom * more < 0.0 || cam.zoom_rate != ZOOM_RATE { 0.0 } else { cam.zoom };
        cam.farthest = farthest(world_size(&snap));
        cam.zoom = zoom_left(cam.distance, left + more, cam.farthest);
        cam.zoom_rate = ZOOM_RATE;
        cam.homing = false;
        cam.anchor = cursor.and_then(|c| ground_hit(&snap.0, eye, toward(c), cam.distance * REACH));
    }
}

/// `zoom` (the logarithm of how many times farther to go), cut to what the limits leave. From
/// beyond `farthest` (the command line can put it there) it only comes in.
fn zoom_left(distance: f32, zoom: f32, farthest: f32) -> f32 {
    (distance * zoom.exp()).clamp(NEAREST, farthest.max(distance)).ln() - distance.ln()
}

/// The way the pixel `at` looks, in the camera's own directions.
fn pointer_dir(at: Vec2, size: Vec2, fov: f32) -> Vec3 {
    let size = size.max(Vec2::ONE);
    let k = (fov * 0.5).tan() * 2.0 / size.y;
    Vec3::new((at.x - size.x * 0.5) * k, (size.y * 0.5 - at.y) * k, -1.0).normalize()
}

/// How far the pointer went, in pixels: by the cursor, or by the mouse itself where the cursor
/// can't tell (outside the window, or stopped at its edge, as at the edge of a full screen).
fn drag_pixels(was: Option<Vec2>, now: Option<Vec2>, motion: Vec2, size: Vec2) -> Vec2 {
    let (Some(was), Some(now)) = (was, now) else {
        return motion;
    };
    let axis = |was: f32, now: f32, moved: f32, size: f32| {
        let at_edge = now < 1.5 || now > size - 2.5;
        if was == now && at_edge { moved } else { now - was }
    };
    Vec2::new(axis(was.x, now.x, motion.x, size.x), axis(was.y, now.y, motion.y, size.y))
}

/// Where a line from `eye` along `dir` meets the level `y`, as (x, z), or where it has got to
/// after `reach` m.
fn on_level(eye: Vec3, dir: Vec3, y: f32, reach: f32) -> Vec2 {
    let fall = (eye.y - y).max(0.0);
    let far = if dir.y < 0.0 { (fall / -dir.y).min(reach) } else { reach };
    (eye + dir * far).xz()
}

/// Where a line from `eye` along `dir` first meets the ground or the sea within `reach` m.
pub fn ground_hit(snap: &Snapshot, eye: Vec3, dir: Vec3, reach: f32) -> Option<Vec3> {
    let t = &snap.terrain;
    let level = |p: Vec3| if t.res < 3 { snap.params.water_level } else { t.height_at(p.x, p.z).max(snap.params.water_level) };
    first_below(eye, dir, reach, level)
}

/// The same for the bare ground, seen through the water over it, within the world's edges.
pub fn bottom_hit(snap: &Snapshot, eye: Vec3, dir: Vec3, reach: f32) -> Option<Vec3> {
    let t = &snap.terrain;
    if t.res < 3 {
        return None;
    }
    first_below(eye, dir, reach, |p| if t.contains(p.x, p.z, 0.0) { t.height_at(p.x, p.z) } else { f32::MIN })
}

/// Where a line from `eye` along `dir` first goes below `level`, within `reach` m.
fn first_below(eye: Vec3, dir: Vec3, reach: f32, level: impl Fn(Vec3) -> f32) -> Option<Vec3> {
    let above = |far: f32| {
        let p = eye + dir * far;
        p.y > level(p)
    };
    // In steps that grow with the distance, so a bank close by is no more missed than a hill.
    let (mut a, mut b) = (0.0, 0.0);
    while above(b) || b == 0.0 {
        if b >= reach {
            return None;
        }
        a = b;
        b = (b * 1.02 + 0.3).min(reach);
    }
    for _ in 0..12 {
        let m = (a + b) * 0.5;
        if above(m) { a = m } else { b = m }
    }
    Some(eye + dir * b)
}

/// Forward and right along the ground for a camera yaw.
fn ground_axes(yaw: f32) -> (Vec3, Vec3) {
    let fwd = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
    let right = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
    (fwd, right)
}

/// How fast the keys move the view, m/s: about a view's width a second at any distance. Close up
/// it only creeps, so a creature isn't overshot at a touch; and from far out, where a view's width
/// is more than the whole island, a world `size` m across still takes a second or two to cross.
fn key_speed(distance: f32, size: f32) -> f32 {
    let all = if size > 0.0 { 0.6 * size } else { f32::MAX };
    (2.0 + distance * 0.85).min(all)
}

/// How wide the world is, m; 0 before there is one.
fn world_size(snap: &Snap) -> f32 {
    if snap.0.terrain.res < 3 { 0.0 } else { snap.0.terrain.size }
}

/// How far from the middle of a world `size` m across the view may be moved: a little past the
/// shore.
fn farthest_out(size: f32) -> f32 {
    0.58 * size + 5.0
}

/// Where the view gets to on its way from `was` to `to`: never farther out to sea than
/// `farthest_out`, or nothing in sight would tell the way back. (Following a creature that swims
/// can take it farther; from there it only goes in.)
fn keep_near(was: Vec3, to: Vec3, size: f32) -> Vec3 {
    if size <= 0.0 {
        return to;
    }
    let most = farthest_out(size);
    let axis = |was: f32, to: f32| to.clamp(-most.max(-was), most.max(was));
    Vec3::new(axis(was.x, to.x), to.y, axis(was.z, to.z))
}

fn key_control(keys: Res<ButtonInput<KeyCode>>, in_use: Res<KeysInUse>, snap: Res<Snap>, mut cam: ResMut<OrbitCam>) {
    cam.want_vel = Vec3::ZERO;
    cam.want_spin = 0.0;
    if !in_use.free(&keys) {
        return;
    }
    let (fwd, right) = ground_axes(cam.yaw);
    let held = |k: KeyCode| keys.pressed(k) as u32 as f32;
    // The arrows are a slider's, while it's the one in use.
    let either = |a: KeyCode, arrow: KeyCode| (keys.pressed(a) || keys.pressed(arrow) && !in_use.control) as u32 as f32;
    let v = fwd * (either(KeyCode::KeyW, KeyCode::ArrowUp) - either(KeyCode::KeyS, KeyCode::ArrowDown))
        + right * (either(KeyCode::KeyD, KeyCode::ArrowRight) - either(KeyCode::KeyA, KeyCode::ArrowLeft));
    if v != Vec3::ZERO {
        let fast = if keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]) { 3.0 } else { 1.0 };
        cam.want_vel = v.normalize() * key_speed(cam.distance, world_size(&snap)) * fast;
        (cam.follow, cam.homing) = (false, false);
    }
    if keys.just_pressed(KeyCode::Home) {
        (cam.follow, cam.homing) = (false, true);
        cam.farthest = farthest(world_size(&snap));
        cam.zoom = (HOME * world_size(&snap).max(100.0) / cam.distance).ln();
        cam.zoom_rate = APPROACH_RATE;
        cam.anchor = None;
    }
    cam.want_spin = 1.5 * (held(KeyCode::KeyQ) - held(KeyCode::KeyE));
    if keys.just_pressed(KeyCode::KeyF) {
        cam.follow = !cam.follow;
    }
}

/// Eases a speed toward `want` at `rate` (1/s) and returns how far it went in `dt`: exact, so the
/// frame rate makes no difference.
fn ease_speed(vel: &mut Vec3, want: Vec3, rate: f32, dt: f32) -> Vec3 {
    let e = (-rate * dt).exp();
    let off = *vel - want;
    *vel = want + off * e;
    want * dt + off * ((1.0 - e) / rate)
}

/// Moves the view on by a frame: after the followed creature, or as the keys ask, and through
/// whatever zooming is left to do.
fn move_camera(snap: Res<Snap>, time: Res<Time>, tools: Res<ToolState>, mut cam: ResMut<OrbitCam>) {
    let cam = &mut *cam;
    let dt = time.delta_secs();
    if cam.driven {
        cam.zoom = 0.0;
        cam.rise = 0.0;
        cam.followed = None;
        cam.homing = false;
        return;
    }
    let followed = if cam.follow { snap.0.selected.as_ref().map(|s| s.id) } else { None };
    let creature = followed.and_then(|id| snap.0.creatures.iter().find(|c| c.id == id));
    let mut rise = 0.0;
    if let Some(c) = creature {
        let com = center_of_mass(c);
        cam.homing = false;
        if cam.followed != Some(c.id) {
            cam.chase = Chase::default();
            // Going to it from far off, wherever in the view it is: come near enough to see it.
            // (Not if the view is on it already: it was only let go of for a moment.)
            if cam.followed.is_none() && cam.distance > FAR_OFF && com.distance(cam.focus) > ON_IT {
                cam.zoom = (APPROACH_TO / cam.distance).ln();
                cam.zoom_rate = APPROACH_RATE;
            }
        }
        if tools.drag.is_some() {
            // Chasing what the cursor holds would carry the cursor's spot, and so the creature,
            // on and on: let it move about the middle of the view, and go along beyond that.
            cam.chase = Chase::default();
            let off = com - cam.focus;
            let slack = 0.3 * cam.distance;
            let target = cam.focus + off * (1.0 - slack / off.length().max(slack));
            spring(&mut cam.focus, &mut cam.vel, target, FOLLOW_RATE, dt);
        } else {
            cam.chase.step(&mut cam.focus, &mut cam.vel, com, 1.0, cam.distance, dt);
            rise = (0.35 * (com.distance(cam.focus) - cam.distance)).clamp(0.0, 120.0);
        }
        cam.anchor = None;
    } else if cam.homing {
        let middle = Vec3::new(0.0, cam.focus.y, 0.0);
        spring(&mut cam.focus, &mut cam.vel, middle, FOLLOW_RATE, dt);
        // And from high enough to see over the near shore.
        cam.pitch += (HOME_PITCH - cam.pitch) * (1.0 - (-FOLLOW_RATE * dt).exp());
        cam.homing = cam.focus.distance(middle) > 0.5 || (cam.pitch - HOME_PITCH).abs() > 0.01;
    } else {
        let was = cam.focus;
        let to = was + ease_speed(&mut cam.vel, cam.want_vel, KEY_RATE, dt);
        cam.focus = keep_near(was, to, world_size(&snap));
    }
    cam.followed = creature.map(|c| c.id);
    cam.rise += (rise - cam.rise) * (1.0 - (-3.0 * dt).exp());

    let mut spin = Vec3::X * cam.spin;
    cam.yaw += ease_speed(&mut spin, Vec3::X * cam.want_spin, KEY_RATE, dt).x;
    cam.spin = spin.x;

    if cam.zoom != 0.0 {
        let part = if cam.zoom.abs() < 1e-3 { cam.zoom } else { cam.zoom * (1.0 - (-cam.zoom_rate * dt).exp()) };
        cam.zoom -= part;
        let was = cam.focus;
        zoom_by(cam, part);
        cam.focus = keep_near(was, cam.focus, world_size(&snap));
    }
}

/// Zooms by `part` (the logarithm of how many times farther), keeping the anchored spot where it
/// is on screen: the focus closes on it, or draws away, as much as the camera does.
fn zoom_by(cam: &mut OrbitCam, part: f32) {
    let was = cam.distance;
    cam.distance = (was * part.exp()).clamp(NEAREST, cam.farthest.max(was));
    if let Some(p) = cam.anchor {
        let k = 1.0 - cam.distance / was;
        cam.focus.x += (p.x - cam.focus.x) * k;
        cam.focus.z += (p.z - cam.focus.z) * k;
    }
}

/// How quickly a following camera catches up, in 1/s. Low enough that a creature thrashing
/// several times a second barely moves the view.
pub const FOLLOW_RATE: f32 = 3.0;

/// Follows something moving. The spring alone trails a steady mover by 2/`FOLLOW_RATE` of a
/// second's travel, which at 8x speed leaves a runner outside the picture, so this aims ahead by
/// what it would trail, judged from the way the creature has been going for the last second or
/// so. Thrashing on the spot, which goes nowhere, hardly shows in that.
#[derive(Default, Clone, Copy)]
pub struct Chase {
    /// Where the target has lately been, on average.
    mean: Option<Vec3>,
}

impl Chase {
    /// How quickly `mean` keeps up, in 1/s.
    const RATE: f32 = 1.0;

    /// Moves `pos` a frame closer to `target`. `ahead` is how much of its trailing to make up: 1
    /// keeps a steady mover in the middle, more leaves room in front of it. It never aims more
    /// than `limit` m ahead.
    pub fn step(&mut self, pos: &mut Vec3, vel: &mut Vec3, target: Vec3, ahead: f32, limit: f32, dt: f32) {
        let mean = self.mean.get_or_insert(target);
        *mean = target + (*mean - target) * (-Self::RATE * dt).exp();
        let going = (target - *mean) * Self::RATE;
        let lead = (going * (2.0 / FOLLOW_RATE * ahead)).clamp_length_max(limit);
        spring(pos, vel, target + lead, FOLLOW_RATE, dt);
    }
}

/// Where a creature's mass is. Limbs flailing about move it far less than they move the torso.
pub fn center_of_mass(c: &evolve_sim::snapshot::CreatureView) -> Vec3 {
    let (mut sum, mut total) = (Vec3::ZERO, 0.0);
    for p in &c.parts {
        let v = p.shape.volume();
        sum += Vec3::from_array(p.pos) * v;
        total += v;
    }
    if total > 0.0 { sum / total } else { Vec3::from_array(c.parts[0].pos) }
}

/// Moves `pos` toward `target` as a critically damped spring of rate `omega`: no overshoot,
/// and shaking faster than `omega` is smoothed away far better than by easing alone. Exact for
/// a still target, so it's stable at any frame time.
pub fn spring(pos: &mut Vec3, vel: &mut Vec3, target: Vec3, omega: f32, dt: f32) {
    let x = *pos - target;
    let e = (-omega * dt).exp();
    let k = (*vel + x * omega) * dt;
    *pos = target + (x + k) * e;
    *vel = (*vel - k * omega) * e;
}

/// Where the eye sits circling `focus` (before `apply_camera` keeps it above the ground and the
/// waves).
pub fn orbit_eye(focus: Vec3, yaw: f32, pitch: f32, distance: f32) -> Vec3 {
    focus + Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos()) * distance
}

/// A height kept over `floor`, easing up to it over the last `soft` m rather than striking it.
fn soft_floor(y: f32, floor: f32, soft: f32) -> f32 {
    let near = (soft - (y - floor).abs()).max(0.0) / soft;
    y.max(floor) + near * near * soft * 0.25
}

/// The eye kept off the ground (and what stands close round it, which would cut into the picture)
/// and out of the water, the sea reaching up to `sea`.
pub fn above_ground(snap: &Snapshot, eye: Vec3, sea: f32) -> Vec3 {
    let t = &snap.terrain;
    let mut floor = sea;
    if t.res >= 3 {
        const ROUND: f32 = 0.6;
        for (x, z) in [(0.0, 0.0), (ROUND, 0.0), (-ROUND, 0.0), (0.0, ROUND), (0.0, -ROUND)] {
            floor = floor.max(t.height_at(eye.x + x, eye.z + z) + 0.5);
        }
        // Streams and lakes stand on the ground.
        floor = floor.max(t.water_surface(eye.x, eye.z, sea - 0.5) + 0.5);
    }
    Vec3::new(eye.x, soft_floor(eye.y, floor, 0.8), eye.z)
}

/// Room kept between the eye and the leaves it goes round, m.
const LEAF_ROOM: f32 = 0.5;

/// How far to move an eye that is inside a tree's leaves to bring it out, straight away from the
/// trunk, so that flying through a wood it slips round the crowns. Leaves that `focus` is in too
/// are left alone: outside them there would be nothing else to see.
fn out_of_leaves(trees: &[TreeView], eye: Vec3, focus: Vec3) -> Vec3 {
    let mut at = eye;
    // Out of one crown may be into the next.
    for _ in 0..3 {
        let mut moved = false;
        for t in trees {
            let foot = Vec3::from_array(t.pos);
            let off = at.xz() - foot.xz();
            let far = off.length();
            if t.fallen > 0.0 || far > 0.5 * t.height + LEAF_ROOM || crown(t).any(|(c, r)| focus.distance(c) < r) {
                continue;
            }
            // How wide the leaves are at the eye's height.
            let wide = crown(t).map(|(c, r)| ((r + LEAF_ROOM).powi(2) - (at.y - c.y).powi(2)).max(0.0).sqrt()).fold(0.0, f32::max);
            if far < wide {
                let to = foot.xz() + off.normalize_or(Vec2::X) * (wide + 1e-3);
                at = Vec3::new(to.x, at.y, to.y);
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    at - eye
}

pub fn apply_camera(
    snap: Res<Snap>,
    env: Res<crate::env::Env>,
    time: Res<Time>,
    mut cam: ResMut<OrbitCam>,
    mut tf: Single<&mut Transform, With<MainCamera>>,
) {
    let dt = time.delta_secs();
    let cam = &mut *cam;
    let t = &snap.0.terrain;
    if t.res >= 3 {
        // Wherever it was put: by the command line, a swimmer it follows, or a bigger world before.
        let most = farthest_out(t.size).max(t.size * 0.5 + 20.0);
        cam.focus.x = cam.focus.x.clamp(-most, most);
        cam.focus.z = cam.focus.z.clamp(-most, most);
        if cam.followed.is_none() && !cam.driven {
            // Keep the focus resting on the ground so orbiting feels anchored.
            let ground = t.height_at(cam.focus.x, cam.focus.z).max(snap.0.params.water_level);
            cam.focus.y += (ground - cam.focus.y) * (1.0 - (-SETTLE_RATE * dt).exp());
        }
    }
    cam.driven = false;
    // Stay above the highest crests the waves can make.
    let sea = snap.0.params.water_level + 0.6 + env.wave_crest;
    let orbit = orbit_eye(cam.focus, cam.yaw, cam.pitch, cam.distance + cam.rise);
    let aside = out_of_leaves(&snap.0.trees, orbit, cam.focus);
    cam.aside = cam.aside.lerp(aside, 1.0 - (-8.0 * dt).exp());
    let mut pos = above_ground(&snap.0, orbit + cam.aside, sea);
    // A shake jolts the eye more than what it looks at, so the view jars rather than slides.
    let mut focus = cam.focus;
    if cam.shake > 0.001 {
        let t = time.elapsed_secs_wrapped();
        let jolt = Vec3::new((t * 53.0).sin(), (t * 67.0 + 1.0).sin(), (t * 71.0 + 2.0).sin()) * cam.shake;
        pos += jolt;
        focus += jolt * 0.3;
        cam.shake *= (-dt * 3.5).exp();
    }
    **tf = Transform::from_translation(pos).looking_at(focus, Vec3::Y);
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATES: [f32; 3] = [1.0 / 30.0, 1.0 / 60.0, 1.0 / 144.0];
    const SIZE: Vec2 = Vec2::new(1600.0, 900.0);
    const FOV: f32 = 0.872_664_6;

    /// The eye's place and view, as `apply_camera` sets them clear of the ground.
    fn view(cam: &OrbitCam) -> Transform {
        Transform::from_translation(orbit_eye(cam.focus, cam.yaw, cam.pitch, cam.distance)).looking_at(cam.focus, Vec3::Y)
    }

    /// The pixel a spot in the world is seen at.
    fn pixel(tf: &Transform, p: Vec3) -> Vec2 {
        let v = tf.rotation.inverse() * (p - tf.translation);
        let k = SIZE.y / (2.0 * (FOV * 0.5).tan());
        Vec2::new(SIZE.x * 0.5 + v.x / -v.z * k, SIZE.y * 0.5 - v.y / -v.z * k)
    }

    fn flat() -> Snapshot {
        let mut snap = Snapshot::default();
        snap.params.water_level = 0.0;
        snap
    }

    #[test]
    fn keys_take_the_view_as_far_at_any_frame_rate() {
        let gone = RATES.map(|dt| {
            let (mut at, mut vel) = (Vec3::ZERO, Vec3::ZERO);
            for k in 0..(2.0 / dt).round() as usize {
                // Held for a second, then let go.
                let want = if (k as f32 + 0.5) * dt < 1.0 { Vec3::X * 10.0 } else { Vec3::ZERO };
                at += ease_speed(&mut vel, want, KEY_RATE, dt);
            }
            assert!(vel.length() < 0.01, "it came to rest");
            at.x
        });
        assert!(gone.iter().all(|x| (x - 10.0).abs() < 0.05), "{gone:?}");
    }

    #[test]
    fn zooming_keeps_the_spot_under_the_cursor() {
        let snap = flat();
        for at in [Vec2::new(400.0, 700.0), Vec2::new(1300.0, 300.0), SIZE * 0.5] {
            let mut cam = OrbitCam { distance: 80.0, ..default() };
            let tf = view(&cam);
            let spot = ground_hit(&snap, tf.translation, tf.rotation * pointer_dir(at, SIZE, FOV), 400.0).expect("the ground");
            cam.anchor = Some(spot);
            for part in [-0.3, -0.7, 0.4, -0.2] {
                zoom_by(&mut cam, part);
                let seen = pixel(&view(&cam), spot);
                assert!(seen.distance(at) < 1.0, "from {at} to {seen}");
            }
            // In and out again is back where it was.
            zoom_by(&mut cam, 0.8);
            assert!((cam.distance - 80.0).abs() < 0.01 && cam.focus.length() < 0.05, "{} {}", cam.distance, cam.focus);
        }
    }

    #[test]
    fn zoom_stops_at_its_limits_however_hard_the_wheel_is_spun() {
        for lines in [-500.0, -3.0, 1.0, 12.0, 500.0f32] {
            let d = 50.0 * zoom_left(50.0, lines * NOTCH.ln(), 800.0).exp();
            assert!((NEAREST * 0.999..=800.0 * 1.001).contains(&d), "{lines} lines to {d}");
        }
        assert!((50.0 * zoom_left(50.0, NOTCH.ln(), 800.0).exp() - 45.0).abs() < 0.01);
        assert!(zoom_left(NEAREST, -1.0, 800.0).abs() < 1e-5, "nothing is stored up past the limit");
        // Put farther out than the wheel goes, it comes in from there without a leap.
        assert!(zoom_left(3000.0, 1.0, 800.0).abs() < 1e-5);
        assert!((zoom_left(3000.0, NOTCH.ln(), 800.0) - NOTCH.ln()).abs() < 1e-5);
    }

    #[test]
    fn the_whole_island_fits_the_view_from_farthest_out() {
        for size in [220.0f32, 800.0] {
            // Seen as steeply as at the start, with the side panels over a quarter of the width
            // each: every corner shows between them.
            let cam = OrbitCam { distance: farthest(size), yaw: std::f32::consts::FRAC_PI_4, ..default() };
            for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let at = pixel(&view(&cam), Vec3::new(x, 0.0, z) * size * 0.5);
                assert!((0.25 * SIZE.x..0.75 * SIZE.x).contains(&at.x) && (70.0..SIZE.y).contains(&at.y), "{size}: {at}");
            }
        }
    }

    #[test]
    fn the_view_stays_by_the_island() {
        let to = |was: Vec3, to: Vec3| keep_near(was, to, 200.0);
        assert_eq!(to(Vec3::ZERO, Vec3::new(90.0, 3.0, -110.0)), Vec3::new(90.0, 3.0, -110.0), "anywhere on it, and just off it");
        assert_eq!(to(Vec3::ZERO, Vec3::new(900.0, 0.0, -1500.0)), Vec3::new(121.0, 0.0, -121.0));
        // Out there already, it stays till it's moved, and then only comes in.
        let out = Vec3::new(-400.0, 0.0, 0.0);
        assert_eq!(to(out, out), out);
        assert_eq!(to(out, Vec3::new(-450.0, 0.0, 10.0)), Vec3::new(-400.0, 0.0, 10.0));
        assert_eq!(to(out, Vec3::new(-300.0, 0.0, 0.0)).x, -300.0);
        // Before there's a world there's no shore.
        assert_eq!(keep_near(Vec3::ZERO, out, 0.0), out);
        // From far out the keys cross the island in no less than a second or so.
        assert!((key_speed(1500.0, 800.0) - 480.0).abs() < 0.01 && (key_speed(20.0, 800.0) - 19.0).abs() < 0.01);
    }

    #[test]
    fn panning_keeps_hold_of_the_ground() {
        let mut cam = OrbitCam { distance: 60.0, pitch: 0.5, ..default() };
        let (mut at, step) = (Vec2::new(500.0, 500.0), Vec2::new(23.0, 11.0));
        let tf = view(&cam);
        let spot = ground_hit(&flat(), tf.translation, tf.rotation * pointer_dir(at, SIZE, FOV), 240.0).unwrap();
        for _ in 0..12 {
            let tf = view(&cam);
            let on = |c: Vec2| on_level(tf.translation, tf.rotation * pointer_dir(c, SIZE, FOV), 0.0, 240.0);
            let d = on(at) - on(at + step);
            cam.focus += Vec3::new(d.x, 0.0, d.y);
            at += step;
            assert!(pixel(&view(&cam), spot).distance(at) < 1.0);
        }
        // Pointing at the sky it still moves by a sane amount.
        let tf = view(&cam);
        let on = |c: Vec2| on_level(tf.translation, tf.rotation * pointer_dir(c, SIZE, FOV), 0.0, 240.0);
        assert!(on(Vec2::new(800.0, 5.0)).distance(on(Vec2::new(800.0, 25.0))) < 60.0);
    }

    #[test]
    fn a_drag_goes_on_when_the_cursor_stops_at_the_edge() {
        let m = Vec2::new(-7.0, 3.0);
        let p = |x: f32, y: f32| Some(Vec2::new(x, y));
        assert_eq!(drag_pixels(p(10.0, 50.0), p(4.0, 52.0), m, SIZE), Vec2::new(-6.0, 2.0));
        assert_eq!(drag_pixels(p(0.0, 50.0), p(0.0, 52.0), m, SIZE), Vec2::new(-7.0, 2.0));
        assert_eq!(drag_pixels(p(0.0, 50.0), None, m, SIZE), m);
        assert_eq!(drag_pixels(p(300.0, 50.0), p(300.0, 50.0), m, SIZE), Vec2::ZERO);
    }

    /// Follows `path` for `secs`, and returns where the view then is.
    fn chase(path: impl Fn(f32) -> Vec3, secs: f32, dt: f32) -> Vec3 {
        let (mut chase, mut pos, mut vel) = (Chase::default(), path(0.0), Vec3::ZERO);
        for k in 1..=(secs / dt).round() as usize {
            chase.step(&mut pos, &mut vel, path(k as f32 * dt), 1.0, 50.0, dt);
        }
        pos
    }

    #[test]
    fn following_keeps_a_runner_in_the_middle_and_ignores_thrashing() {
        for dt in RATES {
            // 12 m/s, as at 8x speed: a plain spring would trail it by 8 m.
            let run = |t: f32| Vec3::X * 12.0 * t;
            let off = chase(run, 8.0, dt).distance(run(8.0));
            assert!(off < 0.6, "{off} m behind at {dt} s a frame");
            // Shaking half a meter each way three times a second.
            let shake = |t: f32| Vec3::X * 0.5 * (t * 19.0).sin();
            let most = (0..40).map(|k| chase(shake, 5.0 + k as f32 * 0.05, dt).length()).fold(0.0, f32::max);
            assert!(most < 0.04, "the view shakes by {most} m");
        }
    }

    #[test]
    fn the_eye_rides_smoothly_over_the_ground() {
        // Coming down on the floor: never through it, and with no kink where it takes hold.
        let (mut last, mut slope) = (soft_floor(3.0, 1.0, 0.8), 1.0);
        for k in 1..400 {
            let y = soft_floor(3.0 - k as f32 * 0.01, 1.0, 0.8);
            let s = (last - y) / 0.01;
            assert!(y >= 1.0 && (s - slope).abs() < 0.03, "{y}: slope {slope} to {s}");
            (last, slope) = (y, s);
        }
        assert_eq!(soft_floor(5.0, 1.0, 0.8), 5.0);
    }

    #[test]
    fn the_eye_slips_round_crowns() {
        let t = TreeView { id: 3, pos: [0.0; 3], height: 10.0, fallen: 0.0 };
        let trees = [t.clone()];
        let far = Vec3::new(0.0, 0.0, 30.0);
        let mut last: Option<Vec3> = None;
        // Straight through the wood, half a meter off the trunk.
        for k in -80..=80 {
            let eye = Vec3::new(k as f32 * 0.1, 5.5, 0.5);
            let out = eye + out_of_leaves(&trees, eye, far);
            assert!(crown(&t).all(|(c, r)| out.distance(c) >= r), "in the leaves at {eye}");
            if let Some(l) = last {
                assert!(out.distance(l) < 1.5, "jumped from {l} to {out}");
            }
            last = Some(out);
        }
        let clear = Vec3::new(9.0, 5.0, 0.0);
        assert_eq!(out_of_leaves(&trees, clear, far), Vec3::ZERO);
        // Looking at something under the same leaves, it stays with it.
        let c = crown(&t).next().unwrap().0;
        assert_eq!(out_of_leaves(&trees, c + Vec3::X, c), Vec3::ZERO);
        let fallen = [TreeView { fallen: 1.0, ..t }];
        assert_eq!(out_of_leaves(&fallen, c, far), Vec3::ZERO);
    }

    /// The camera's systems at work on a flat world, worked by hand.
    struct Desk(App);

    impl Desk {
        fn new(cam: OrbitCam) -> Self {
            let mut app = App::new();
            app.insert_resource(Time::<()>::default())
                .insert_resource(cam)
                .insert_resource(Snap(std::sync::Arc::new(flat())))
                .init_resource::<crate::env::Env>()
                .init_resource::<ToolState>()
                .init_resource::<EguiWantsInput>()
                .init_resource::<KeysInUse>()
                .init_resource::<ButtonInput<MouseButton>>()
                .init_resource::<ButtonInput<KeyCode>>()
                .init_resource::<AccumulatedMouseMotion>()
                .init_resource::<AccumulatedMouseScroll>()
                .add_systems(Update, (mouse_control, key_control, move_camera, apply_camera).chain());
            let mut window = Window::default();
            window.resolution.set(SIZE.x, SIZE.y);
            app.world_mut().spawn((window, PrimaryWindow));
            let lens = Projection::Perspective(PerspectiveProjection { fov: FOV, ..default() });
            app.world_mut().spawn((Transform::default(), lens, MainCamera));
            let mut desk = Desk(app);
            desk.frames(2);
            desk
        }

        fn frames(&mut self, n: usize) {
            for _ in 0..n {
                let w = self.0.world_mut();
                w.resource_mut::<Time>().advance_by(std::time::Duration::from_millis(33));
                self.0.update();
                let w = self.0.world_mut();
                w.resource_mut::<ButtonInput<MouseButton>>().clear();
                w.resource_mut::<ButtonInput<KeyCode>>().clear();
                w.resource_mut::<AccumulatedMouseScroll>().delta = Vec2::ZERO;
                w.resource_mut::<AccumulatedMouseMotion>().delta = Vec2::ZERO;
            }
        }

        fn point(&mut self, at: Vec2) {
            let w = self.0.world_mut();
            let mut q = w.query_filtered::<&mut Window, With<PrimaryWindow>>();
            q.single_mut(w).unwrap().set_cursor_position(Some(at));
        }

        fn tf(&mut self) -> Transform {
            let w = self.0.world_mut();
            *w.query_filtered::<&Transform, With<MainCamera>>().single(w).unwrap()
        }

        /// The ground seen at a pixel.
        fn ground(&mut self, at: Vec2) -> Vec3 {
            let tf = self.tf();
            ground_hit(&flat(), tf.translation, tf.rotation * pointer_dir(at, SIZE, FOV), 1000.0).unwrap()
        }

        fn cam(&self) -> &OrbitCam {
            self.0.world().resource::<OrbitCam>()
        }
    }

    #[test]
    fn the_mouse_and_keys_work_the_view() {
        let mut desk = Desk::new(OrbitCam { distance: 60.0, ..default() });
        let at = Vec2::new(1200.0, 600.0);
        desk.point(at);
        let spot = desk.ground(at);
        // The wheel: nearer, over several frames, about the cursor.
        desk.0.world_mut().resource_mut::<AccumulatedMouseScroll>().delta.y = 4.0;
        desk.frames(1);
        let d = desk.cam().distance;
        assert!(d < 60.0 && d > 60.0 * NOTCH.powi(4) + 1.0, "it eases: {d}");
        desk.frames(30);
        assert!((desk.cam().distance - 60.0 * NOTCH.powi(4)).abs() < 0.05);
        let seen = pixel(&desk.tf(), spot);
        assert!(seen.distance(at) < 3.0, "from {at} to {seen}");
        // Middle-drag: the ground comes along with the cursor.
        desk.0.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Middle);
        desk.frames(1);
        let to = Vec2::new(700.0, 420.0);
        for k in 1..=10 {
            desk.point(at.lerp(to, k as f32 / 10.0));
            desk.frames(1);
        }
        let seen = pixel(&desk.tf(), spot);
        assert!(seen.distance(to) < 3.0, "dragged to {to}, seen at {seen}");
        desk.0.world_mut().resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Middle);
        desk.point(at);
        desk.frames(5);
        assert!(pixel(&desk.tf(), spot).distance(to) < 3.0, "let go, it stays");
        // Right-drag turns it, and only while held.
        let yaw = desk.cam().yaw;
        desk.0.world_mut().resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Right);
        desk.0.world_mut().resource_mut::<AccumulatedMouseMotion>().delta = Vec2::new(100.0, 0.0);
        desk.frames(1);
        assert!((desk.cam().yaw - (yaw - 0.5)).abs() < 1e-4);
        desk.0.world_mut().resource_mut::<ButtonInput<MouseButton>>().release(MouseButton::Right);
        desk.0.world_mut().resource_mut::<AccumulatedMouseMotion>().delta = Vec2::new(100.0, 0.0);
        desk.frames(1);
        assert!((desk.cam().yaw - (yaw - 0.5)).abs() < 1e-4);
        // W: forward, letting go of the creature followed, and coasting to a stop.
        desk.0.world_mut().resource_mut::<OrbitCam>().follow = true;
        let (from, fwd) = (desk.cam().focus, ground_axes(desk.cam().yaw).0);
        desk.0.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyW);
        desk.frames(20);
        assert!(!desk.cam().follow);
        desk.0.world_mut().resource_mut::<ButtonInput<KeyCode>>().release(KeyCode::KeyW);
        desk.frames(30);
        let went = desk.cam().focus - from;
        assert!(went.dot(fwd) > 10.0 && went.reject_from(fwd).length() < 0.1, "went {went}");
        assert!(desk.cam().vel.length() < 0.01);
    }

    #[test]
    fn home_goes_back_over_the_island() {
        let mut desk = Desk::new(OrbitCam { distance: 20.0, pitch: 0.1, focus: Vec3::new(90.0, 0.0, -60.0), ..default() });
        desk.0.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Home);
        desk.frames(150);
        let cam = desk.cam();
        assert!(cam.focus.length() < 1.0 && (cam.distance - 100.0).abs() < 1.0, "{} from {}", cam.distance, cam.focus);
        assert!(!cam.homing && (cam.pitch - HOME_PITCH).abs() < 0.02);
    }

    #[test]
    fn whatever_moved_the_view_leaves_it_coasting() {
        let mut desk = Desk::new(OrbitCam { distance: 20.0, ..default() });
        // The director moving it: nothing here adds to that.
        for k in 1..=10 {
            let mut cam = desk.0.world_mut().resource_mut::<OrbitCam>();
            (cam.focus.x, cam.vel, cam.driven) = (k as f32 * 0.1, Vec3::X * 3.0, true);
            desk.frames(1);
            assert_eq!(desk.cam().focus.x, k as f32 * 0.1);
        }
        // It lets go: the view glides on a little and stops.
        desk.frames(1);
        assert!(desk.cam().focus.x > 1.05, "{}", desk.cam().focus.x);
        desk.frames(40);
        assert!((desk.cam().focus.x - (1.0 + 3.0 / KEY_RATE)).abs() < 0.01, "{}", desk.cam().focus.x);
    }
}
