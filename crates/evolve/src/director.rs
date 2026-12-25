//! The director: a hands-off camera for just watching. It looks for something worth seeing (a
//! kill, a birth, a fight, a swimmer, the fastest walker, a sunset, a storm), frames it, slowly
//! circles it, and glides on to the next thing. Moving the camera yourself takes over. It keeps
//! trees and hills out of the way: each shot starts from where none stands between the camera and
//! its subject and none fills the foreground, circles back before one would, and turns to a clear
//! view if the subject walks behind one.

use std::collections::{HashMap, VecDeque};

use bevy::input::InputSystems;
use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll};
use bevy::prelude::*;
use bevy_egui::input::EguiWantsInput;
use evolve_sim::snapshot::{CreatureView, HighlightKind, Snapshot, TreeView};

use crate::camera::{Chase, OrbitCam, above_ground, center_of_mass, orbit_eye, spring};
use crate::env::{Env, VisualOverride};
use crate::trees::{TreeShape, tree_shape};
use crate::tools::ToolState;
use crate::{Args, Snap};

/// The sky as shown on screen (which command-line overrides can differ from the world's).
#[derive(Clone, Copy)]
struct Sky {
    sun: Vec3,
    rain: f32,
    storm: f32,
    time_of_day: f32,
}

pub struct DirectorPlugin;

impl Plugin for DirectorPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Director>()
            .add_systems(Startup, |args: Res<Args>, mut d: ResMut<Director>| {
                (d.active, d.cut) = (args.director, args.director)
            })
            .add_systems(PreUpdate, direct.after(crate::refresh_snapshot).after(InputSystems));
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Kill,
    Fight,
    Birth,
    Record,
    Drowning,
    Splash,
    Swimmer,
    Sprinter,
    Call,
    Star,
    Brain,
    Oddball,
    Vista,
}

impl Kind {
    /// How long a shot of this kind typically lasts, seconds (each shot varies around it).
    fn typical_time(self) -> f64 {
        match self {
            Kind::Splash => 9.0,
            Kind::Drowning | Kind::Brain => 13.0,
            Kind::Kill | Kind::Fight | Kind::Birth | Kind::Record | Kind::Star | Kind::Oddball | Kind::Call => 15.0,
            Kind::Vista => 18.0,
            Kind::Swimmer | Kind::Sprinter => 20.0,
        }
    }

    /// Big moments may cut into a shot early.
    fn urgent(self) -> bool {
        matches!(self, Kind::Kill | Kind::Birth | Kind::Record)
    }
}

/// How long the next shot lasts: around its kind's typical time, mostly a little shorter or
/// longer, now and then lingering two or three times as long, so the pace doesn't tick like a
/// metronome.
fn shot_length(d: &mut Director, kind: Kind) -> f64 {
    let r = d.random() as f64;
    let mut f = 0.65 + 0.9 * r * r;
    if d.random() < 0.15 {
        f *= 2.0 + d.random() as f64;
    }
    kind.typical_time() * f
}

struct Candidate {
    kind: Kind,
    subject: Option<u64>,
    other: Option<u64>,
    /// Where to look for a vista.
    place: Vec3,
    score: f32,
    title: String,
    detail: String,
}

struct Shot {
    kind: Kind,
    subject: Option<u64>,
    other: Option<u64>,
    place: Vec3,
    started: f64,
    yaw: f32,
    yaw_rate: f32,
    pitch: f32,
    distance: f32,
    /// Camera (focus, distance, yaw, pitch) when the shot began, to glide from.
    from: (Vec3, f32, f32, f32),
    /// How fast the focus and the yaw were moving then: they coast to a stop as the glide takes
    /// over, so leaving a runner behind doesn't start with a jerk.
    from_rate: (Vec3, f32),
    glide: f64,
    /// How long it holds the shot, seconds.
    length: f64,
    /// Extra pull-back halfway through a long glide, and how much steeper it looks down there, so
    /// it flies over the trees rather than through them.
    arc: f32,
    climb: f32,
    focus: Vec3,
    /// How fast `focus` is moving, and what follows the subject with it.
    focus_vel: Vec3,
    chase: Chase,
    /// How much farther the camera draws back over the whole shot (less than 0: closes in), as a
    /// fraction of its distance.
    dolly: f32,
    /// The camera distance the shot is easing toward (two subjects drifting apart widen it).
    spread: f32,
    /// How much nearer than `spread` the camera comes, to see past trees.
    closer: f32,
    /// A view clear of trees it is turning to: yaw, pitch and `closer`.
    aim: Option<(f32, f32, f32)>,
    /// How fast yaw, pitch and `closer` are changing on the way to `aim`.
    steer: Vec3,
    /// How fast it is circling just now (it eases toward `yaw_rate`).
    orbit: f32,
    /// When it last looked for a clear view, and when it may next turn back from a tree ahead.
    searched: f64,
    turned_back: f64,
    /// Since when trees have hidden the subject from every view it could turn to.
    hidden: Option<f64>,
    /// When the subject disappeared (died, or left the world).
    lost: Option<f64>,
}

pub struct Caption {
    pub title: String,
    pub detail: String,
    pub started: f64,
    pub until: f64,
}

#[derive(Resource, Default)]
pub struct Director {
    pub active: bool,
    /// Show the usual panels while directing (off: a clean screen).
    pub panels: bool,
    pub caption: Option<Caption>,
    shot: Option<Shot>,
    recent: VecDeque<(Kind, Option<u64>)>,
    /// Highlights not yet used, with the wall time they arrived.
    pending: Vec<(f64, evolve_sim::snapshot::Highlight)>,
    /// Calls are many and minor, so only the latest few are kept, apart from `pending` so they
    /// never crowd out a kill or a birth.
    calls: VecDeque<(f64, evolve_sim::snapshot::Highlight)>,
    last_seq: u64,
    epoch: u64,
    /// Smoothed ground speed of each creature, to find steady walkers rather than tumblers.
    speeds: HashMap<u64, f32>,
    since_vista: u32,
    /// The next shot starts at once, without gliding there: the world is new, and wherever the
    /// camera was means nothing in it.
    cut: bool,
    rng: u64,
}

impl Director {
    pub fn toggle(&mut self) {
        self.active = !self.active;
        self.shot = None;
        self.caption = None;
    }

    fn random(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Less interest in what was just shown, the more so the more lately.
    fn novelty(&self, kind: Kind, subject: Option<u64>) -> f32 {
        let mut f = 1.0;
        for (i, (k, s)) in self.recent.iter().rev().enumerate() {
            if *k == kind {
                f *= [0.3, 0.4, 0.6, 0.8].get(i).unwrap_or(&1.0);
            }
            if subject.is_some() && *s == subject && i < 5 {
                f *= 0.25;
            }
        }
        f
    }
}

fn find(snap: &Snapshot, id: Option<u64>) -> Option<&CreatureView> {
    let id = id?;
    snap.creatures.iter().find(|c| c.id == id)
}

fn torso(c: &CreatureView) -> Vec3 {
    Vec3::from_array(c.parts[0].pos)
}

/// Rough radius of the whole body about its center of mass, which is what shots look at (a long
/// body measured from its head would be framed from twice too far).
fn size(c: &CreatureView) -> f32 {
    let t = center_of_mass(c);
    c.parts.iter().map(|p| Vec3::from_array(p.pos).distance(t)).fold(0.0, f32::max) + 0.4
}

pub fn diet(c: &CreatureView) -> &'static str {
    eater(c.diet)
}

/// What one with this diet gene (0 plants, 1 meat) is called.
pub fn eater(diet: f32) -> &'static str {
    match diet {
        d if d < 0.3 => "plant-eater",
        d if d > 0.7 => "meat-eater",
        _ => "omnivore",
    }
}

fn who(c: &CreatureView) -> String {
    format!("#{} ({}, generation {}, {} parts)", c.id, diet(c), c.generation, c.parts.len())
}

/// How long a highlight stays worth cutting to, seconds.
const FRESH: f64 = 6.0;

fn candidates(d: &mut Director, snap: &Snapshot, sky: Sky, now: f64) -> Vec<Candidate> {
    let mut out = Vec::new();
    let mut push = |d: &mut Director, kind, subject, other, place, score: f32, title: &str, detail: String| {
        let jitter = 0.8 + 0.4 * d.random();
        out.push(Candidate {
            kind,
            subject,
            other,
            place,
            score: score * d.novelty(kind, subject) * jitter,
            title: title.into(),
            detail,
        });
    };
    let pending = std::mem::take(&mut d.pending);
    let calls = std::mem::take(&mut d.calls);
    for &(_, h) in pending.iter().chain(&calls) {
        let Some(s) = find(snap, Some(h.subject)) else {
            continue;
        };
        let o = find(snap, h.other);
        let at = Vec3::from_array(h.pos);
        match h.kind {
            HighlightKind::Kill => {
                let detail = format!("{} killed #{}", who(s), h.other.unwrap_or(0));
                push(d, Kind::Kill, Some(s.id), None, at, 10.0, "A kill", detail);
            }
            HighlightKind::Attack if o.is_some() => {
                let detail = format!("{} bites #{}", who(s), h.other.unwrap_or(0));
                push(d, Kind::Fight, Some(s.id), h.other, at, 6.0, "A fight", detail);
            }
            HighlightKind::Birth => {
                let detail = format!("{} born to #{}", who(s), h.other.unwrap_or(0));
                push(d, Kind::Birth, Some(s.id), h.other.filter(|_| o.is_some()), at, 7.0, "A birth", detail);
            }
            HighlightKind::Record => {
                let detail = format!("{} is the first of generation {}", who(s), s.generation);
                push(d, Kind::Record, Some(s.id), None, at, 8.0, "A new generation", detail);
            }
            HighlightKind::Drowning => {
                let detail = format!("{} is out of breath", who(s));
                push(d, Kind::Drowning, Some(s.id), None, at, 3.0, "Trouble in the water", detail);
            }
            HighlightKind::Splash => {
                let detail = format!("{} hits the water", who(s));
                push(d, Kind::Splash, Some(s.id), None, at, 3.0, "Splash", detail);
            }
            HighlightKind::Call => {
                let detail = format!("{} calls out", who(s));
                push(d, Kind::Call, Some(s.id), None, at, 3.5, "A call", detail);
            }
            // Acts of god happen where the person at the controls is already looking.
            HighlightKind::Attack | HighlightKind::Impact | HighlightKind::Blessing | HighlightKind::Smite | HighlightKind::Ascension | HighlightKind::Meteor | HighlightKind::Landfall | HighlightKind::Manna => {}
        }
    }
    // Keep recent highlights around for a few seconds in case nothing better comes along.
    d.pending = pending.into_iter().filter(|(t, _)| now - t < FRESH).collect();
    d.calls = calls.into_iter().filter(|(t, _)| now - t < FRESH).collect();

    let best = |f: &dyn Fn(&CreatureView) -> Option<f32>| {
        snap.creatures
            .iter()
            .filter_map(|c| f(c).map(|v| (c, v)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
    };
    let speeds = std::mem::take(&mut d.speeds);
    if let Some((c, v)) = best(&|c| (c.in_water > 0.5 && !c.drowning && c.speed > 0.35).then_some(c.speed)) {
        let detail = format!("{} swims at {v:.1} m/s", who(c));
        push(d, Kind::Swimmer, Some(c.id), None, torso(c), 4.0 + v, "A swimmer", detail);
    }
    if let Some((c, v)) = best(&|c| {
        let v = speeds.get(&c.id).copied().unwrap_or(0.0);
        (c.in_water < 0.2 && c.age > 5.0 && v > 0.6).then_some(v)
    }) {
        let detail = format!("{} keeps up {v:.1} m/s", who(c));
        push(d, Kind::Sprinter, Some(c.id), None, torso(c), 3.0 + v, "The fastest walker", detail);
    }
    d.speeds = speeds;
    if let Some((c, score)) = best(&|c| Some(c.score)) {
        let detail = format!("{}: scored {score:.1} so far eating, hunting, breeding and travelling", who(c));
        push(d, Kind::Star, Some(c.id), None, torso(c), 2.5 + score.min(10.0) * 0.2, "The island's best", detail);
    }
    if let Some((c, n)) = best(&|c| Some(c.neurons as f32)) {
        let detail = format!("{}: {n:.0} neurons", who(c));
        push(d, Kind::Brain, Some(c.id), None, torso(c), 2.0, "The biggest brain", detail);
    }
    if let Some((c, _)) = best(&|c| Some(c.parts.len() as f32 + c.id as f32 * 1e-9)) {
        let detail = who(c);
        push(d, Kind::Oddball, Some(c.id), None, torso(c), 2.5, "The strangest body", detail);
    }

    // The island itself, best at dawn and dusk and in bad weather.
    let sun = sky.sun.y;
    let (mut score, mut title) = (2.5 + 0.8 * d.since_vista as f32, "The island");
    if (-0.08..0.2).contains(&sun) {
        score += 5.0;
        title = if sky.time_of_day < 0.5 { "Sunrise" } else { "Sunset" };
    } else if sun < -0.08 {
        score += 1.0;
        title = "Night on the island";
    }
    if sky.storm > 0.4 {
        score += 5.0 * sky.storm;
        title = "A storm";
    } else if sky.rain > 0.5 {
        score += 2.0;
        title = "Rain";
    }
    let t = &snap.terrain;
    let center = Vec3::new(0.0, t.height_at(0.0, 0.0).max(snap.params.water_level), 0.0);
    let detail = format!(
        "day {}, {:02}:{:02}",
        snap.day,
        (sky.time_of_day * 24.0) as u32,
        ((sky.time_of_day * 24.0).fract() * 60.0) as u32
    );
    push(d, Kind::Vista, None, None, center, score, title, detail);
    out
}

/// Where a shot of `s` (and `o`) looks, how far from it, and the yaw side on to where `s` is
/// heading (from one side; the other is half a turn round).
fn frame(s: &CreatureView, o: Option<&CreatureView>) -> (Vec3, f32, f32) {
    let mut focus = center_of_mass(s);
    let mut distance = (size(s) * 5.0 + 3.0).clamp(4.5, 22.0);
    if let Some(o) = o {
        distance = distance.max(focus.distance(center_of_mass(o)) * 1.6 + 4.0);
        focus = (focus + center_of_mass(o)) * 0.5;
    }
    let fwd = Quat::from_array(s.parts[0].rot) * Vec3::X;
    (focus, distance, -fwd.z.atan2(fwd.x) + std::f32::consts::FRAC_PI_2)
}

/// How deep under water a spot is, m (0 above it).
fn sunk(snap: &Snapshot, at: Vec3) -> f32 {
    let (t, sea) = (&snap.terrain, snap.params.water_level);
    let surface = if t.res >= 3 { t.water_surface(at.x, at.z, sea) } else { sea };
    (surface - at.y).max(0.0)
}

/// How much of a depth of water stands in the way like a tree or a hill would, m: the first
/// meter and a half can be seen through, and beyond that a creature soon fades from sight.
fn murk(depth: f32) -> f32 {
    (depth - 1.5).max(0.0)
}

/// The lowest it may look at a spot under water from. From low down there's only the sky on the
/// surface; the deeper it is, the more nearly from above it has to be seen.
fn over_water(depth: f32) -> f32 {
    if depth < 0.3 { 0.0 } else { (0.5 + 0.15 * depth).min(1.0) }
}

/// How much tree, hill or deep water is left in the best view of a candidate's subjects near the
/// one a shot would start from, m: 0 if some view is clear (a subject deep in a wood may have
/// none).
fn hidden_by(snap: &Snapshot, c: &Candidate) -> f32 {
    let Some(s) = find(snap, c.subject) else {
        return 0.0;
    };
    let (focus, distance, yaw) = frame(s, find(snap, c.other));
    best_view(snap, focus, &subject_points(snap, c.subject, c.other), yaw, 0.38, distance, false).0 + murk(sunk(snap, focus))
}

fn start_shot(d: &mut Director, cam: &OrbitCam, snap: &Snapshot, sky: Sky, c: Candidate, now: f64) {
    let from = (cam.focus, cam.distance, cam.yaw, cam.pitch);
    let mut r = || d.random();
    // Every part of a shot is drawn by itself, so no two are alike.
    let (side, turn, tilt, near, rate, dolly) = (r(), r(), r(), r(), r(), r());
    let mut place = c.place;
    let (focus, distance, yaw, pitch, yaw_rate, dolly) = match find(snap, c.subject) {
        Some(s) => {
            let (focus, distance, side_on) = frame(s, find(snap, c.other));
            // From either side.
            let side = if side < 0.5 { 0.0 } else { std::f32::consts::PI };
            let yaw = side_on + side + (turn - 0.5) * 0.9;
            // Mostly the usual framing, now and then a close or a wide one. From low down the
            // creature stands against the land and the sky; a wide shot looks from higher.
            let (size, lift) = match near {
                n if n < 0.25 => (0.78, 0.0),
                n if n < 0.75 => (1.0, 0.04),
                _ => (1.45, 0.12),
            };
            let rate = if rate < 0.5 { -0.03 - 0.1 * rate } else { 0.1 * rate - 0.02 };
            // It creeps closer, or sometimes back.
            let pitch = (0.18 + 0.24 * tilt + lift).max(over_water(sunk(snap, focus)));
            (focus, distance * size, yaw, pitch, rate, 0.1 - 0.3 * dolly)
        }
        None => {
            let reach = snap.terrain.size * 0.5 * snap.params.island_size;
            // Face the sun when it's low, so the sky glows behind the island.
            let yaw = if sky.sun.y < 0.25 {
                (-sky.sun.x).atan2(-sky.sun.z) + (turn - 0.5) * 0.7
            } else {
                turn * std::f32::consts::TAU
            };
            let pitch = if sky.storm > 0.4 { 0.38 } else { 0.22 + 0.15 * tilt };
            // The whole island, or nearer and over one side of it.
            let a = side * std::f32::consts::TAU;
            place += Vec3::new(a.cos(), 0.0, a.sin()) * reach * 0.35 * near;
            let rate = if rate < 0.5 { -0.025 } else { 0.025 };
            (place, (reach * (1.9 - 0.7 * near)).clamp(60.0, 400.0), yaw, pitch, rate, 0.12 - 0.24 * dolly)
        }
    };
    // From where no tree stands in the way, if there is such a place near the one chosen.
    let subjects = subject_points(snap, c.subject, c.other);
    let (yaw, pitch, closer) = match clear_view(snap, focus, &subjects, yaw, pitch, distance) {
        Some((turn, pitch, closer)) => (yaw + turn, pitch, closer),
        None => (yaw, pitch, 1.0),
    };
    // Turn the short way round, worked out once: unwrapping every frame instead would flip by a
    // full turn mid-glide whenever the slowly circling yaw crossed the half-turn mark.
    let yaw = from.2 + wrap(yaw - from.2);
    let jump = from.0.distance(focus);
    d.recent.push_back((c.kind, c.subject));
    if d.recent.len() > 8 {
        d.recent.pop_front();
    }
    d.since_vista = if c.kind == Kind::Vista { 0 } else { d.since_vista + 1 };
    // Longer for a long way, a big turn, or a great change of distance, so none of them whips by.
    let zoom = (distance * closer / cam.distance.max(0.1)).ln().abs();
    let glide = (1.5 + jump / 80.0 + 0.45 * (yaw - from.2).abs() + 0.25 * zoom).min(4.5) as f64;
    let mut shot = Shot {
        kind: c.kind,
        subject: c.subject,
        other: c.other,
        place,
        started: now,
        yaw,
        yaw_rate,
        pitch,
        distance,
        from,
        from_rate: (cam.vel, cam.spin),
        glide,
        length: 0.0,
        arc: (jump * 0.35).min(120.0),
        climb: (jump / 50.0).min(1.0) * 0.25,
        focus,
        focus_vel: Vec3::ZERO,
        chase: Chase::default(),
        dolly,
        spread: distance,
        closer,
        aim: None,
        steer: Vec3::ZERO,
        orbit: yaw_rate,
        searched: now,
        turned_back: now,
        hidden: None,
        lost: None,
    };
    if std::mem::take(&mut d.cut) {
        cut(&mut shot);
    } else {
        fly_over(&mut shot, snap);
    }
    // The shot itself starts once the camera is there, and so does its caption, which would
    // otherwise name what isn't in the picture yet. A long shot keeps its caption only for a
    // while, then has a clean screen.
    let length = shot_length(d, c.kind);
    shot.length = length + shot.glide;
    let there = now + CAPTION_AT * shot.glide;
    d.caption = Some(Caption {
        title: c.title,
        detail: c.detail,
        started: there,
        until: there + length.min(10.0),
    });
    d.shot = Some(shot);
}

/// Starts a shot at its own view, without a glide there.
fn cut(shot: &mut Shot) {
    shot.from = (shot.focus, shot.spread * shot.closer, shot.yaw, shot.pitch);
    shot.from_rate = (Vec3::ZERO, 0.0);
    (shot.glide, shot.arc, shot.climb) = (0.0, 0.0, 0.0);
}

/// Has a glide go as high over the trees on its way as it needs to: the first of a few arcs that
/// keeps leaves from filling the picture along it, or the best of them. The higher it goes the
/// longer it takes, so the view never tips up and down in a hurry. Deep in a wood, where every
/// way would go through leaf after leaf, it cuts instead.
fn fly_over(shot: &mut Shot, snap: &Snapshot) {
    let (climb, arc) = (shot.climb, shot.arc);
    // Never near straight down, where the horizon and all sense of the place is lost.
    let room = (1.15 - shot.from.3.max(shot.pitch)).max(0.0);
    let mut best = (f32::MAX, climb.min(room), arc);
    for (more_climb, more_arc) in HIGHER {
        (shot.climb, shot.arc) = ((climb + more_climb).min(room), arc + more_arc);
        // A higher flight than it needs is a detour.
        let cost = leaves_on_the_way(shot, snap) + 0.1 * more_climb;
        if cost < best.0 {
            best = (cost, shot.climb, shot.arc);
        }
        if cost < 0.1 {
            break;
        }
    }
    if best.0 > THROUGH_LEAVES {
        return cut(shot);
    }
    (shot.climb, shot.arc) = (best.1, best.2);
    shot.glide = shot.glide.max(1.2 + 3.5 * shot.climb as f64).max(1.2 + 0.12 * (shot.arc - arc) as f64);
}

/// How much steeper it may look down (rad), and how much farther off it may draw (m), to clear
/// the trees on its way.
const HIGHER: [(f32, f32); 6] = [(0.0, 0.0), (0.2, 4.0), (0.4, 8.0), (0.6, 14.0), (0.75, 22.0), (0.75, 34.0)];
/// How full of leaves (see `leaves_on_the_way`) the best way to a shot may be to go there at all.
const THROUGH_LEAVES: f32 = 0.5;

/// How full of leaves the picture gets on the way to a shot, 0..1: on average, and at its worst.
fn leaves_on_the_way(shot: &Shot, snap: &Snapshot) -> f32 {
    const LOOKS: usize = 14;
    let (mut sum, mut most) = (0.0, 0.0f32);
    for k in 1..=LOOKS {
        let (focus, distance, yaw, pitch) = glide(shot, shot.glide * k as f64 / (LOOKS + 1) as f64);
        let c = crowding(&trees_near(snap, focus, distance), eye(snap, focus, yaw, pitch, distance), focus);
        sum += c;
        most = most.max(c);
    }
    0.5 * (sum / LOOKS as f32 + most)
}

/// How far into the glide to a shot its caption comes up, as a fraction of it: the subject is in
/// the picture by then.
const CAPTION_AT: f64 = 0.65;
/// How far ahead of a walker the camera aims, against just keeping up with it (1): it has more
/// of the picture before it than behind.
const LEAD_ROOM: f32 = 1.35;
/// How quickly the last shot's motion dies away as the camera leaves it, in 1/s.
const COAST: f32 = 2.5;

/// The widest any tree's leaves reach from its trunk, as a fraction of its height (see
/// `tree_parts`).
const CROWN_RADIUS: f32 = 0.37;
/// Room left round the leaves, m.
const LEAF_MARGIN: f32 = 0.3;
/// How thick a trunk is, as a fraction of the tree's height.
const TRUNK_RADIUS: f32 = 0.045;

/// A tree as the sight lines see it, roughly as drawn (see `trees::tree_transform` and the tree
/// meshes): its leaves as balls (how far up the tree and how wide, as fractions of its height),
/// and how far up its trunk shows below them.
fn tree_parts(t: &TreeView) -> (&'static [(f32, f32)], f32) {
    match tree_shape(t.id) {
        // A cone: its lowest boughs are the widest, and come nearly to the ground.
        TreeShape::Conifer => (&[(0.28, 0.37), (0.55, 0.25), (0.75, 0.17), (0.92, 0.08)], 0.15),
        TreeShape::Broadleaf => (&[(0.62, 0.36)], 0.4),
        TreeShape::Poplar => (&[(0.55, 0.2), (0.8, 0.2)], 0.35),
    }
}

/// A tree's leaves as balls in the world: the middle and radius of each.
pub fn crown(t: &TreeView) -> impl Iterator<Item = (Vec3, f32)> {
    let (foot, height) = (Vec3::from_array(t.pos), t.height);
    tree_parts(t).0.iter().map(move |&(up, r)| (foot + Vec3::Y * (up * height), r * height))
}

/// The middle of the picture kept clear: a cone about the sight line this wide (the tangent of
/// its half-angle), narrow at the subject and wide at the camera, so a tree beside the lens that
/// would fill half the frame counts as well as one dead in line.
const CONE: f32 = 0.22;
/// Room kept between the camera and any crown, m, so it never peers out from under the leaves.
const EYE_ROOM: f32 = 2.0;
/// Meters of the cone's middle line through trees (each widened by the cone) that still count
/// as a clear view.
const CLEAR: f32 = 0.05;
/// Meters of the same from which on a subject counts as hidden, and a shot of it is given up in
/// time; less only brushes past it.
const HIDDEN: f32 = 0.5;
/// How much of the picture leaves in the foreground may fill (see `crowding`) before a shot
/// starts from elsewhere, and before one under way turns from them: some leaves passing by give
/// depth, a wall of them hides the place.
const FEW_LEAVES: f32 = 0.08;
const CROWDED: f32 = 0.25;
/// What a picture full of leaves counts for against turning elsewhere, rad.
const CROWDING_COST: f32 = 5.0;
/// How briskly it turns to a clear view: the rate of a critically damped spring (per second), so
/// the turn eases in and out; a turn of a radian is most of the way there in a second and a half.
const STEER: f32 = 1.8;
/// Seconds for the circling to ease into a new direction (turning back before a tree) or to a
/// stop and back (while it turns to a clear view).
const ORBIT_EASE: f32 = 1.0;
/// How far ahead round its circle it looks for a tree coming between, seconds.
const LOOK_AHEAD: f32 = 2.5;
/// How long a shot stays on a subject hidden from every view, seconds.
const HIDDEN_FOR: f64 = 5.0;
/// Meters of tree, hill or murky water in the best view of a subject that halve its worth as a shot.
const HIDDEN_HALVES: f32 = 2.0;

/// What a shot keeps in view: its subject and the other one, if any.
fn subject_points(snap: &Snapshot, subject: Option<u64>, other: Option<u64>) -> Vec<Vec3> {
    [subject, other].into_iter().filter_map(|id| find(snap, id)).map(center_of_mass).collect()
}

/// The standing trees that could come between `focus` and a camera up to `reach` m from it.
fn trees_near(snap: &Snapshot, focus: Vec3, reach: f32) -> Vec<&TreeView> {
    snap.trees
        .iter()
        .filter(|t| {
            let r = reach * (1.0 + CONE) + CROWN_RADIUS * t.height + LEAF_MARGIN;
            t.fallen <= 0.0 && (t.pos[0] - focus.x).powi(2) + (t.pos[2] - focus.z).powi(2) < r * r
        })
        .collect()
}

/// Where the camera would be, kept above the ground and the water as `camera::apply_camera` keeps
/// it.
fn eye(snap: &Snapshot, focus: Vec3, yaw: f32, pitch: f32, distance: f32) -> Vec3 {
    above_ground(snap, orbit_eye(focus, yaw, pitch, distance), snap.params.water_level + 0.6)
}

/// How much of the picture from `eye` looking at `focus` is filled by leaves well in front of it,
/// 0..1. `tree_cover` keeps only the middle clear; a crown right beside the lens hides nothing
/// there and can still fill a third of the frame.
fn crowding(trees: &[&TreeView], eye: Vec3, focus: Vec3) -> f32 {
    // Looks through a grid of spots over a wide picture (the camera's field of view, 16:9).
    const ACROSS: usize = 9;
    const DOWN: usize = 6;
    const HALF: Vec2 = Vec2::new(0.83, 0.466);
    let view = Transform::from_translation(eye).looking_at(focus, Vec3::Y).rotation.inverse();
    let front = 0.75 * eye.distance(focus);
    let ray = |k: usize| {
        let (i, j) = ((k % ACROSS) as f32 + 0.5, (k / ACROSS) as f32 + 0.5);
        let at = Vec2::new(i / ACROSS as f32, j / DOWN as f32) * 2.0 - 1.0;
        (HALF * at).extend(-1.0).normalize()
    };
    let rays: [Vec3; ACROSS * DOWN] = std::array::from_fn(ray);
    let mut filled = [false; ACROSS * DOWN];
    for (c, r) in trees.iter().flat_map(|t| crown(t)) {
        let to = c - eye;
        let far = to.length_squared();
        if far > (front + r).powi(2) {
            continue;
        }
        let to = view * to;
        if to.z > r {
            continue;
        }
        for (ray, filled) in rays.iter().zip(&mut filled) {
            let k = to.dot(*ray);
            let inside = r * r - (far - k * k);
            if inside > 0.0 {
                let half = inside.sqrt();
                *filled |= k + half > 0.0 && k - half < front;
            }
        }
    }
    filled.iter().filter(|f| **f).count() as f32 / rays.len() as f32
}

/// How much of the sight line from `eye` to `at` runs through trees, in meters, each tree widened
/// by how wide `CONE` is where it stands. The last meter is left out: what stands right at the
/// subject is part of the picture.
fn tree_cover(trees: &[&TreeView], eye: Vec3, at: Vec3) -> f32 {
    let line = at - eye;
    let full = line.length();
    let len = full - 1.0;
    if len <= 0.0 {
        return 0.0;
    }
    let dir = line / full;
    let along = |a: f32, b: f32| (b.min(len) - a.max(0.0)).max(0.0);
    let widen = |k: f32| CONE * (full - k).clamp(0.0, full);
    let mut cover = 0.0;
    let at_subject = at;
    for t in trees {
        let foot = Vec3::from_array(t.pos);
        let (balls, trunk_top) = tree_parts(t);
        // Through the leaves: the chord through each ball.
        for &(at, radius) in balls {
            let to = foot + Vec3::Y * (at * t.height) - eye;
            let leaves = radius * t.height + LEAF_MARGIN;
            cover += (leaves + EYE_ROOM - to.length()).max(0.0);
            let k = to.dot(dir);
            // A subject at the foot of the tree or under it has these leaves round it whichever
            // way one looks. Only what is dead in line tells a good side from a bad one.
            let round_subject = at_subject.distance(foot + Vec3::Y * (at * t.height)) < radius * t.height;
            let r = leaves + if round_subject { 0.0 } else { widen(k) };
            let off = to.length_squared() - k * k;
            if off < r * r {
                let half = (r * r - off).sqrt();
                cover += along(k - half, k + half);
            }
        }
        // Through the trunk: across a standing cylinder, as far as it is tall.
        let (e, d) = (Vec2::new(eye.x - foot.x, eye.z - foot.z), Vec2::new(dir.x, dir.z));
        let (a, b) = (d.length_squared(), e.dot(d));
        if a < 1e-6 {
            continue;
        }
        let w = widen(-b / a);
        let rt = TRUNK_RADIUS * t.height + w;
        let disc = b * b - a * (e.length_squared() - rt * rt);
        if disc <= 0.0 {
            continue;
        }
        let (mut t0, mut t1) = ((-b - disc.sqrt()) / a, (-b + disc.sqrt()) / a);
        let (y0, y1) = (foot.y - w - eye.y, foot.y + trunk_top * t.height + w - eye.y);
        if dir.y.abs() > 1e-6 {
            let (h0, h1) = (y0 / dir.y, y1 / dir.y);
            t0 = t0.max(h0.min(h1));
            t1 = t1.min(h0.max(h1));
        } else if y0 > 0.0 || y1 < 0.0 {
            continue;
        }
        cover += along(t0, t1);
    }
    cover
}

/// Meters of the sight line from `eye` to `at` that run under the ground: a hill in the way. The
/// last meter is left out, as for trees.
fn ground_cover(snap: &Snapshot, eye: Vec3, at: Vec3) -> f32 {
    let t = &snap.terrain;
    let line = at - eye;
    let len = line.length() - 1.0;
    if t.res < 3 || len <= 0.0 {
        return 0.0;
    }
    let steps = (len / 0.5).ceil();
    let step = line.normalize() * (len / steps);
    let under = (0..steps as usize)
        .filter(|&k| {
            let p = eye + step * (k as f32 + 0.5);
            t.height_at(p.x, p.z) > p.y
        })
        .count();
    under as f32 * len / steps
}

/// Meters of tree and hill between a camera at (`yaw`, `pitch`, `distance`) about `focus` and
/// each of `subjects`, summed.
fn view_cover(snap: &Snapshot, trees: &[&TreeView], focus: Vec3, subjects: &[Vec3], view: (f32, f32, f32)) -> f32 {
    let eye = eye(snap, focus, view.0, view.1, view.2);
    subjects.iter().map(|&at| tree_cover(trees, eye, at) + ground_cover(snap, eye, at)).sum()
}

/// A view of `subjects` with no tree in the way and few in the foreground, turned as little as
/// will do from (`yaw`, `pitch`, `distance`) about `focus`: round either way, higher, a little
/// lower, or nearer. As (turn, pitch, how much nearer). With no clear view, the least blocked if
/// it is much better than this one; None if this one will do.
fn clear_view(snap: &Snapshot, focus: Vec3, subjects: &[Vec3], yaw: f32, pitch: f32, distance: f32) -> Option<(f32, f32, f32)> {
    best_view(snap, focus, subjects, yaw, pitch, distance, true).1
}

/// The search behind `clear_view`, with how much tree is left in the view it settles on. Without
/// `tidy` any view with nothing in the way will do, whatever is in the foreground.
fn best_view(
    snap: &Snapshot,
    focus: Vec3,
    subjects: &[Vec3],
    yaw: f32,
    pitch: f32,
    distance: f32,
    tidy: bool,
) -> (f32, Option<(f32, f32, f32)>) {
    let trees = trees_near(snap, focus, distance + 1.0);
    if subjects.is_empty() {
        return (0.0, None);
    }
    let cover = |turn: f32, pitch: f32, closer: f32| view_cover(snap, &trees, focus, subjects, (yaw + turn, pitch, distance * closer));
    let crowd = |turn: f32, pitch: f32, closer: f32| {
        if tidy { crowding(&trees, eye(snap, focus, yaw + turn, pitch, distance * closer), focus) } else { 0.0 }
    };
    let here = cover(0.0, pitch, 1.0);
    let crowded = crowd(0.0, pitch, 1.0);
    if here <= CLEAR && crowded <= FEW_LEAVES {
        return (here, None);
    }
    let mut tries = Vec::new();
    for k in -16..=16i32 {
        // The same way round first at each step, so two equally good ways don't take turns.
        let turn = k.abs() as f32 * 0.2 * if k < 0 { -1.0 } else { 1.0 };
        for tilt in [0.0, 0.2, 0.4, -0.12, 0.7] {
            for closer in [1.0, 0.7] {
                let cost = turn.abs() + 1.5 * f32::abs(tilt) + 2.0 * (1.0 - closer) + if k < 0 { 1e-3 } else { 0.0 };
                tries.push((cost, turn, (pitch + tilt).clamp(0.12, 1.25), closer));
            }
        }
    }
    tries.sort_by(|a, b| a.0.total_cmp(&b.0));
    // The clear view that asks the least of turning and leaves together; staying put is one.
    let mut best = (here <= CLEAR).then_some((CROWDING_COST * crowded, here, None));
    let mut least = (here, None);
    for (cost, turn, pitch, closer) in tries {
        // The rest cost more in turning alone.
        if best.as_ref().is_some_and(|b| cost >= b.0) {
            break;
        }
        let c = cover(turn, pitch, closer);
        if c <= CLEAR {
            let score = cost + CROWDING_COST * crowd(turn, pitch, closer);
            if best.as_ref().is_none_or(|b| score < b.0) {
                best = Some((score, c, Some((turn, pitch, closer))));
            }
        } else if c < least.0 {
            least = (c, Some((turn, pitch, closer)));
        }
    }
    match best {
        Some((_, c, view)) => (c, view),
        None if least.0 < here * 0.6 => least,
        None => (here, None),
    }
}

/// Keeps trees and hills from coming between the camera and its subjects: before circling into
/// one it turns back, and when one is in the way (the subject walked behind it) it turns,
/// steadily, to the nearest clear view.
fn keep_trees_out(shot: &mut Shot, snap: &Snapshot, subjects: &[Vec3], now: f64, dt: f32) {
    let (focus, spread) = (shot.focus, shot.spread);
    let trees = trees_near(snap, focus, spread + 1.0);
    let cover = |yaw: f32, pitch: f32, closer: f32| view_cover(snap, &trees, focus, subjects, (yaw, pitch, spread * closer));
    let crowd = |yaw: f32, pitch: f32, closer: f32| crowding(&trees, eye(snap, focus, yaw, pitch, spread * closer), focus);
    let good = |yaw: f32, pitch: f32, closer: f32| cover(yaw, pitch, closer) <= CLEAR && crowd(yaw, pitch, closer) <= CROWDED;
    if !subjects.is_empty() {
        let covered = cover(shot.yaw, shot.pitch, shot.closer) + murk(sunk(snap, focus));
        if covered <= HIDDEN {
            shot.hidden = None;
        } else if shot.aim.is_none() {
            // Hidden only once there's nowhere clear left to turn to.
            shot.hidden.get_or_insert(now);
        }
        if !good(shot.yaw, shot.pitch, shot.closer) {
            // It keeps to the view it's turning to while that stays clear, rather than swaying
            // between gaps as the subject moves.
            let committed = shot.aim.is_some_and(|(yaw, pitch, closer)| good(yaw, pitch, closer));
            if !committed && now - shot.searched > 0.25 {
                shot.searched = now;
                if let Some((turn, pitch, closer)) = clear_view(snap, focus, subjects, shot.yaw, shot.pitch, spread * shot.closer) {
                    shot.aim = Some((shot.yaw + turn, pitch, (shot.closer * closer).max(0.5)));
                }
            }
        } else {
            let ahead = shot.yaw + shot.yaw_rate * LOOK_AHEAD;
            if shot.aim.is_none() && now - shot.turned_back > 4.0 && !good(ahead, shot.pitch, shot.closer) {
                shot.yaw_rate = -shot.yaw_rate;
                shot.turned_back = now;
            }
        }
    }
    // Turning to a clear view eases in and out (a spring); with none to turn to, a turn under way
    // coasts to a stop.
    let mut view = Vec3::new(shot.yaw, shot.pitch, shot.closer);
    let target = shot.aim.map_or(view, |(yaw, pitch, closer)| Vec3::new(yaw, pitch, closer));
    spring(&mut view, &mut shot.steer, target, STEER, dt);
    (shot.yaw, shot.pitch, shot.closer) = (view.x, view.y, view.z);
    if shot.aim.is_some() && view.distance(target) < 0.01 && shot.steer.length() < 0.02 {
        shot.aim = None;
    }
}

/// Moves the camera on round its circle, easing into a new direction rather than reversing at
/// once, and easing to a stop while it turns to a clear view.
fn circle(shot: &mut Shot, dt: f32) {
    let rate = if shot.aim.is_some() { 0.0 } else { shot.yaw_rate };
    shot.orbit += (rate - shot.orbit) * (1.0 - (-dt / ORBIT_EASE).exp());
    shot.yaw += shot.orbit * dt;
}

fn smoothstep(x: f64) -> f32 {
    let t = x.clamp(0.0, 1.0) as f32;
    t * t * (3.0 - 2.0 * t)
}

fn wrap(a: f32) -> f32 {
    let tau = std::f32::consts::TAU;
    (a + std::f32::consts::PI).rem_euclid(tau) - std::f32::consts::PI
}

#[allow(clippy::too_many_arguments)]
fn direct(
    mut d: ResMut<Director>,
    snap: Res<Snap>,
    time: Res<Time>,
    mut cam: ResMut<OrbitCam>,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    egui: Res<EguiWantsInput>,
    in_use: Res<crate::ui::KeysInUse>,
    env: Res<Env>,
    over: Res<VisualOverride>,
    tools: Res<ToolState>,
) {
    let _cost = crate::FrameCost::start("direct");
    let d = &mut *d;
    let snap = &*snap.0;
    let now = time.elapsed_secs_f64();
    let dt = time.delta_secs();
    if d.rng == 0 {
        d.rng = 0x9E37_79B9_7F4A_7C15;
    }
    // Watch the world even when off, so it's ready the moment it's switched on.
    if snap.world_epoch != d.epoch {
        d.epoch = snap.world_epoch;
        d.last_seq = 0;
        d.pending.clear();
        d.calls.clear();
        d.speeds.clear();
        d.recent.clear();
        d.shot = None;
        d.caption = None;
        d.cut = d.active;
    }
    for h in snap.highlights.iter() {
        if h.seq <= d.last_seq {
            continue;
        }
        d.last_seq = h.seq;
        match h.kind {
            // Bodies thud against the ground all the time; never worth a shot.
            HighlightKind::Impact => {}
            HighlightKind::Call => {
                d.calls.push_back((now, *h));
                if d.calls.len() > 8 {
                    d.calls.pop_front();
                }
            }
            _ => d.pending.push((now, *h)),
        }
    }
    // Rebuilt each frame from the creatures alive, which also forgets the dead.
    let k = 1.0 - (-dt / 3.0).exp();
    let old = std::mem::take(&mut d.speeds);
    d.speeds = snap
        .creatures
        .iter()
        .map(|c| {
            let v = old.get(&c.id).copied().unwrap_or(0.0);
            (c.id, v + (c.speed - v) * k)
        })
        .collect();
    if d.pending.len() > 64 {
        let n = d.pending.len() - 64;
        d.pending.drain(..n);
    }
    if !d.active {
        return;
    }

    // Any camera control hands it back, and so does carrying a creature.
    let pointer_free = !egui.wants_any_pointer_input();
    let dragging = (buttons.pressed(MouseButton::Right) || buttons.pressed(MouseButton::Middle))
        && motion.delta != Vec2::ZERO;
    use KeyCode::*;
    let moving = in_use.free(&keys)
        && (keys.any_pressed([KeyW, KeyA, KeyS, KeyD, KeyQ, KeyE, KeyF, Home])
            || !in_use.control && keys.any_pressed([ArrowUp, ArrowDown, ArrowLeft, ArrowRight]));
    if (pointer_free && (dragging || scroll.delta.y != 0.0)) || moving || tools.drag.is_some() {
        d.toggle();
        return;
    }

    // Is it time for something new? When the shot runs its course or its subject is gone, or
    // early if something big just happened somewhere else.
    let switch = match &mut d.shot {
        None => true,
        Some(shot) => {
            let held = now - shot.started;
            if shot.subject.is_some() && find(snap, shot.subject).is_none() {
                shot.lost.get_or_insert(now);
            }
            let subject = shot.subject;
            // A shot gets at least half its length (and 8 s) before news elsewhere can cut in.
            let patience = (0.5 * shot.length).max(if shot.kind.urgent() { 10.0 } else { 8.0 });
            let started = shot.started;
            // Only news since this shot began: what it already passed over stays passed over.
            // Births are too common in a big population to cut in for; they wait their turn.
            let big_news = held >= patience
                && d.pending.iter().any(|&(t, h)| {
                    t > started
                        && now - t < FRESH
                        && matches!(h.kind, HighlightKind::Kill | HighlightKind::Record)
                        && Some(h.subject) != subject
                        && find(snap, Some(h.subject)).is_some()
                });
            let hidden = shot.hidden.is_some_and(|t| now - t > HIDDEN_FOR);
            held >= shot.length || shot.lost.is_some_and(|t| now - t > 1.5) || big_news || hidden
        }
    };
    if switch {
        let sky = Sky {
            sun: env.sun_dir,
            rain: env.rain,
            storm: env.storm,
            time_of_day: over.time_of_day.unwrap_or(snap.weather.time_of_day),
        };
        let mut cands = candidates(d, snap, sky, now);
        if let Some(shot) = &d.shot {
            cands.retain(|c| !(c.kind == shot.kind && c.subject == shot.subject));
        }
        // Rather something that can be seen than something deep in a wood.
        for c in &mut cands {
            c.score /= 1.0 + hidden_by(snap, c) / HIDDEN_HALVES;
        }
        if let Some(best) = cands.into_iter().max_by(|a, b| a.score.total_cmp(&b.score)) {
            start_shot(d, &cam, snap, sky, best, now);
        }
    }

    let Some(shot) = &mut d.shot else {
        return;
    };
    let held = now - shot.started;
    // Where the shot wants the camera now.
    let mut target = shot.place;
    let mut distance = shot.distance * (1.0 + shot.dolly * smoothstep(held / shot.length));
    if let Some(s) = find(snap, shot.subject) {
        // The body's center of mass, not its torso, and followed softly: a creature
        // thrashing about would otherwise shake the camera with it.
        target = center_of_mass(s);
        if let Some(o) = find(snap, shot.other) {
            let other = center_of_mass(o);
            distance = distance.max(target.distance(other) * 1.6 + 4.0);
            target = (target + other) * 0.5;
        }
    } else if shot.subject.is_some() {
        target = shot.focus;
    }
    shot.chase.step(&mut shot.focus, &mut shot.focus_vel, target, LEAD_ROOM, 0.5 * distance, dt);
    shot.spread += (distance - shot.spread) * (1.0 - (-1.5 * dt).exp());
    circle(shot, dt);
    let subjects = subject_points(snap, shot.subject, shot.other);
    keep_trees_out(shot, snap, &subjects, now, dt);
    let (focus, distance, yaw, pitch) = glide(shot, held);
    if dt > 0.0 {
        // For whoever moves the camera next to coast on from.
        cam.vel = (focus - cam.focus) / dt;
        cam.spin = (yaw - cam.yaw) / dt;
    }
    cam.driven = true;
    cam.follow = false;
    (cam.focus, cam.distance, cam.yaw, cam.pitch) = (focus, distance, yaw, pitch);
}

/// Where the camera is `held` seconds into a shot (focus, distance, yaw, pitch): on its way from
/// where it was, and then at the shot's own view.
fn glide(shot: &Shot, held: f64) -> (Vec3, f32, f32, f32) {
    let s = smoothstep(held / shot.glide.max(1e-3));
    let over = (std::f32::consts::PI * s).sin();
    let (f0, d0, y0, p0) = shot.from;
    let coast = (1.0 - (-COAST * held as f32).exp()) / COAST;
    let (f0, y0) = (f0 + shot.from_rate.0 * coast, y0 + shot.from_rate.1 * coast);
    // By ratio, not by meters: things then grow in the picture at an even pace, instead of all
    // at once at the end of a long way in.
    let distance = d0 * (shot.spread * shot.closer / d0).powf(s) + shot.arc * over;
    let pitch = p0 + (shot.pitch - p0) * s + shot.climb * over;
    (f0.lerp(shot.focus, s), distance, y0 + (shot.yaw - y0) * s, pitch)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `n`th tree drawn in `shape`.
    fn id_of(shape: TreeShape, n: u64) -> u64 {
        (0..).filter(|&id| tree_shape(id) == shape).nth(n as usize).unwrap()
    }

    /// A broadleaf tree: one ball of leaves.
    fn tree(n: u64, x: f32, z: f32, height: f32) -> TreeView {
        TreeView { id: id_of(TreeShape::Broadleaf, n), pos: [x, 0.0, z], height, fallen: 0.0 }
    }

    /// Flat, with the water far below, so the eye goes where the orbit puts it.
    fn world(trees: Vec<TreeView>) -> Snapshot {
        let mut snap = Snapshot { trees, ..Snapshot::default() };
        snap.params.water_level = -100.0;
        snap
    }

    #[test]
    fn sight_lines_count_the_trees_they_pass_through() {
        let t = tree(1, 0.0, 0.0, 10.0);
        let crown_y = 0.62 * 10.0;
        let r = 0.36 * 10.0 + LEAF_MARGIN;
        // Straight through the middle of the leaves, halfway: the crown widened by the cone (and
        // the trunk, widened as much, reaching up into it).
        let c = tree_cover(&[&t], Vec3::new(-20.0, crown_y, 0.0), Vec3::new(20.0, crown_y, 0.0));
        let wide = r + CONE * 20.0;
        assert!(c >= 2.0 * wide - 1e-3, "{c} vs {}", 2.0 * wide);
        // Low down and close, under the leaves: across the trunk.
        let c = tree_cover(&[&t], Vec3::new(-3.0, 1.0, 0.0), Vec3::new(3.0, 1.0, 0.0));
        let wide = TRUNK_RADIUS * 10.0 + CONE * 3.0;
        assert!((c - 2.0 * wide).abs() < 1e-3, "{c} vs {}", 2.0 * wide);
        // A conifer's lowest tier, wide and near the ground, where a broadleaf shows only trunk.
        let conifer = TreeView { id: id_of(TreeShape::Conifer, 0), ..tree(1, 0.0, 0.0, 10.0) };
        let (eye, at) = (Vec3::new(-4.0, 1.0, 1.6), Vec3::new(4.0, 0.5, 1.6));
        assert!(tree_cover(&[&conifer], eye, at) > 2.0);
        assert_eq!(tree_cover(&[&t], eye, at), 0.0);
        // A tree right beside the camera fills half the frame, though the subject is in sight.
        let c = tree_cover(&[&t], Vec3::new(-2.0, crown_y, r + 1.5), Vec3::new(-2.0, crown_y, 20.0));
        assert!(c > 0.5, "{c}");
        // Beside it, and stopping short of it.
        assert_eq!(tree_cover(&[&t], Vec3::new(-20.0, crown_y, 10.0), Vec3::new(20.0, crown_y, 10.0)), 0.0);
        assert_eq!(tree_cover(&[&t], Vec3::new(-20.0, crown_y, 0.0), Vec3::new(-8.0, crown_y, 0.0)), 0.0);
        // A subject right under the leaves is part of the picture for its last meter only.
        let c = tree_cover(&[&t], Vec3::new(0.0, 30.0, 0.0), Vec3::new(0.0, crown_y, 0.0));
        assert!((c - (r - 1.0)).abs() < 1e-3, "{c}");
    }

    #[test]
    fn hills_in_the_way_count_too() {
        let p = evolve_sim::SimParams { terrain_resolution: 65, ..Default::default() };
        let mut snap = world(Vec::new());
        snap.terrain = std::sync::Arc::new(evolve_sim::terrain::Terrain::generate(&p, 1));
        let t = &snap.terrain;
        let at = Vec3::new(0.0, t.height_at(0.0, 0.0) + 0.5, 0.0);
        let above = Vec3::new(10.0, t.height_at(10.0, 0.0) + 30.0, 0.0);
        let below = Vec3::new(20.0, t.height_at(20.0, 0.0) - 5.0, 0.0);
        assert_eq!(ground_cover(&snap, above, at), 0.0);
        assert!(ground_cover(&snap, below, at) > 2.0);
    }

    #[test]
    fn fallen_and_far_trees_are_left_out() {
        let mut fallen = tree(2, 1.0, 0.0, 10.0);
        fallen.fallen = 1.0;
        let snap = world(vec![tree(1, 1.0, 0.0, 10.0), fallen, tree(3, 60.0, 0.0, 10.0)]);
        let near: Vec<u64> = trees_near(&snap, Vec3::ZERO, 20.0).iter().map(|t| t.id).collect();
        assert_eq!(near, vec![id_of(TreeShape::Broadleaf, 1)]);
    }

    #[test]
    fn a_view_blocked_by_trees_turns_to_a_gap() {
        // A ring of tall trees 8 m round the subject, too tall to look over from 15 m away, with
        // one gap.
        let gap = 2.0;
        let trees: Vec<TreeView> = (0..40)
            .map(|k| k as f32 * std::f32::consts::TAU / 40.0)
            .filter(|a| wrap(a - gap).abs() > 0.7)
            .enumerate()
            .map(|(k, a)| tree(k as u64, 8.0 * a.sin(), 8.0 * a.cos(), 25.0))
            .collect();
        let snap = world(trees);
        let subject = [Vec3::new(0.0, 0.5, 0.0)];
        let (yaw, pitch, distance) = (0.0, 0.3, 15.0);
        let trees = trees_near(&snap, Vec3::ZERO, distance + 1.0);
        assert!(view_cover(&snap, &trees, Vec3::ZERO, &subject, (yaw, pitch, distance)) > 1.0);
        let (turn, pitch, closer) = clear_view(&snap, Vec3::ZERO, &subject, yaw, pitch, distance).expect("a way through");
        assert!(wrap(yaw + turn - gap).abs() < 0.7, "turned {turn} to look through the gap at {gap}");
        assert!(view_cover(&snap, &trees, Vec3::ZERO, &subject, (yaw + turn, pitch, distance * closer)) <= CLEAR);
        // Already clear: it stays as it is.
        assert!(clear_view(&snap, Vec3::ZERO, &subject, gap, 0.3, distance).is_none());
    }

    fn circling(yaw: f32, yaw_rate: f32) -> Shot {
        Shot {
            kind: Kind::Sprinter,
            subject: Some(1),
            other: None,
            place: Vec3::ZERO,
            started: 0.0,
            yaw,
            yaw_rate,
            pitch: 0.3,
            distance: 12.0,
            from: (Vec3::ZERO, 12.0, yaw, 0.3),
            from_rate: (Vec3::ZERO, 0.0),
            glide: 0.0,
            length: 60.0,
            arc: 0.0,
            climb: 0.0,
            focus: Vec3::ZERO,
            focus_vel: Vec3::ZERO,
            chase: Chase::default(),
            dolly: 0.0,
            spread: 12.0,
            closer: 1.0,
            aim: None,
            steer: Vec3::ZERO,
            orbit: yaw_rate,
            searched: -10.0,
            turned_back: -10.0,
            hidden: None,
            lost: None,
        }
    }

    #[test]
    fn circling_turns_back_before_a_tree_and_turns_away_from_one_in_the_way() {
        // A tree 8 m out at yaw 0.6, the camera circling toward it from yaw -0.5.
        let snap = world(vec![tree(1, 8.0 * 0.6f32.sin(), 8.0 * 0.6f32.cos(), 8.0)]);
        let subject = [Vec3::new(0.0, 0.5, 0.0)];
        let mut shot = circling(-0.5, 0.1);
        let mut now = 0.0;
        while now < 20.0 {
            circle(&mut shot, 0.05);
            keep_trees_out(&mut shot, &snap, &subject, now, 0.05);
            now += 0.05;
            let trees = trees_near(&snap, Vec3::ZERO, 13.0);
            let c = view_cover(&snap, &trees, Vec3::ZERO, &subject, (shot.yaw, shot.pitch, shot.spread * shot.closer));
            assert!(c <= CLEAR, "the tree came between at {now:.2} s (yaw {})", shot.yaw);
        }
        assert!(shot.yaw_rate < 0.0, "it turned back");
        // Behind the tree from the start (the subject walked there): it turns until it's clear,
        // smoothly: speeding up and slowing down, never starting or stopping all at once.
        let mut shot = circling(0.6, 0.0);
        let mut clear_at = None;
        let (mut last_yaw, mut last_speed, mut jolt) = (shot.yaw, 0.0f32, 0.0f32);
        for k in 0..200 {
            let now = k as f64 * 0.05;
            circle(&mut shot, 0.05);
            keep_trees_out(&mut shot, &snap, &subject, now, 0.05);
            let speed = (shot.yaw - last_yaw) / 0.05;
            jolt = jolt.max((speed - last_speed).abs());
            (last_yaw, last_speed) = (shot.yaw, speed);
            let trees = trees_near(&snap, Vec3::ZERO, 13.0);
            let c = view_cover(&snap, &trees, Vec3::ZERO, &subject, (shot.yaw, shot.pitch, shot.spread * shot.closer));
            if c <= CLEAR && clear_at.is_none() {
                clear_at = Some(now);
            }
        }
        let t = clear_at.expect("it found a clear view");
        assert!(t > 0.1 && t < 3.0, "turning steadily, not jumping: clear after {t} s");
        assert!(shot.hidden.is_none());
        assert!(jolt < 0.2, "its turning speed changed by {jolt} rad/s from one frame to the next");
    }

    #[test]
    fn a_subject_deep_in_a_wood_is_given_up() {
        // Trees every 3 m all round.
        let mut trees = Vec::new();
        for i in -8..=8 {
            for j in -8..=8 {
                if (i, j) != (0, 0) {
                    trees.push(tree(trees.len() as u64, i as f32 * 3.0, j as f32 * 3.0, 10.0));
                }
            }
        }
        let snap = world(trees);
        let subject = [Vec3::new(1.5, 0.5, 1.5)];
        assert!(best_view(&snap, subject[0], &subject, 0.0, 0.38, 12.0, false).0 > CLEAR, "no clear view");
        let mut shot = circling(0.0, 0.05);
        shot.focus = subject[0];
        for k in 0..200 {
            keep_trees_out(&mut shot, &snap, &subject, k as f64 * 0.05, 0.05);
        }
        assert!(shot.hidden.is_some_and(|t| 10.0 - t > HIDDEN_FOR), "hidden since {:?}", shot.hidden);
    }

    #[test]
    fn a_crown_beside_the_lens_is_kept_out_of_the_foreground() {
        // Off the sight line, so nothing is hidden, but right by the camera.
        let subject = [Vec3::new(0.0, 0.5, 0.0)];
        let (yaw, pitch, distance) = (0.0, 0.45, 14.0);
        let snap = world(vec![tree(1, -5.2, 7.2, 8.0)]);
        let trees = trees_near(&snap, Vec3::ZERO, distance + 1.0);
        let at = |yaw: f32, pitch: f32, distance: f32| crowding(&trees, eye(&snap, Vec3::ZERO, yaw, pitch, distance), Vec3::ZERO);
        assert!(view_cover(&snap, &trees, Vec3::ZERO, &subject, (yaw, pitch, distance)) <= CLEAR);
        let before = at(yaw, pitch, distance);
        assert!(before > FEW_LEAVES, "{before}");
        let (turn, pitch, closer) = clear_view(&snap, Vec3::ZERO, &subject, yaw, pitch, distance).expect("a tidier view");
        let after = at(yaw + turn, pitch, distance * closer);
        assert!(after < before * 0.7, "{before} to {after}");
        assert!(turn.abs() < 1.5, "without going right round: {turn}");
        // From the far side it's behind the subject: part of the scene, not in front of it.
        assert_eq!(at(yaw + std::f32::consts::PI, 0.45, distance), 0.0);
    }

    #[test]
    fn a_subject_at_the_foot_of_a_tree_is_seen_from_the_open_side() {
        for shape in [TreeShape::Conifer, TreeShape::Broadleaf] {
            // Three meters south (+z) of the trunk, the camera starting north of it.
            let t = TreeView { id: id_of(shape, 0), ..tree(1, 0.0, 0.0, 11.0) };
            let snap = world(vec![t]);
            let focus = Vec3::new(0.0, 0.5, 3.0);
            let (left, view) = best_view(&snap, focus, &[focus], std::f32::consts::PI, 0.3, 10.0, true);
            let (turn, ..) = view.unwrap_or_else(|| panic!("{shape:?}: stayed behind the tree"));
            // A conifer's boughs hang to the ground: only from its own side is the subject in
            // sight. Under a broadleaf it's enough to look past the trunk.
            if shape == TreeShape::Conifer {
                assert!(wrap(std::f32::consts::PI + turn).abs() < 1.4, "turned {turn}");
            }
            assert!(left <= HIDDEN, "{shape:?}: {left} m in the way");
        }
    }

    #[test]
    fn a_glide_leaves_and_arrives_without_a_jerk() {
        let mut shot = circling(2.0, 0.0);
        shot.from = (Vec3::new(40.0, 0.0, 0.0), 150.0, 0.0, 0.7);
        shot.from_rate = (Vec3::X * 3.0, 0.08);
        shot.glide = 3.0;
        assert_eq!(glide(&shot, 0.0), (shot.from.0, 150.0, 0.0, 0.7));
        let h = 1.0 / 60.0;
        let (a, b) = (glide(&shot, 0.0), glide(&shot, h));
        assert!(((b.0 - a.0) / h as f32).distance(Vec3::X * 3.0) < 1.0, "it leaves as fast as it was going");
        assert!(((b.2 - a.2) / h as f32 - 0.08).abs() < 0.03);
        // Things never more than about double in size in a third of a second.
        for k in 0..180 {
            let (d0, d1) = (glide(&shot, k as f64 * h).1, glide(&shot, (k + 20) as f64 * h).1);
            assert!(d0 / d1 < 2.2, "{d0} to {d1}");
        }
        let end = glide(&shot, 3.0);
        assert!(end.0.length() < 1e-3 && (end.1 - 12.0).abs() < 1e-3 && (end.2 - 2.0).abs() < 1e-5);
        // Between two near shots in a deep wood, however high it has to go, it doesn't hurry.
        let mut trees = Vec::new();
        for i in -10..=10 {
            for j in -10..=10 {
                trees.push(tree(trees.len() as u64, i as f32 * 4.0, j as f32 * 4.0, 14.0));
            }
        }
        for snap in [world(Vec::new()), world(trees)] {
            for (from, pitch) in [(0.3, 0.3), (0.9, 0.2), (0.2, 1.1)] {
                let mut shot = circling(0.8, 0.0);
                (shot.pitch, shot.from, shot.glide) = (pitch, (Vec3::X * 12.0, 8.0, 0.0, from), 1.8);
                (shot.climb, shot.arc) = (0.25, 4.0);
                fly_over(&mut shot, &snap);
                assert!(shot.glide < 6.0);
                for k in 0..(shot.glide / h) as usize {
                    let (a, b, c) = (glide(&shot, k as f64 * h), glide(&shot, (k + 1) as f64 * h), glide(&shot, (k + 20) as f64 * h));
                    let tip = ((b.3 - a.3) / h as f32).abs();
                    assert!(tip < 1.1 && b.3 < 1.45, "tips at {tip} rad/s, to {}", b.3);
                    assert!((c.1 / a.1).ln().abs() < 0.8, "{} to {}", a.1, c.1);
                }
            }
        }
        // Halfway it looks down from higher, over the trees, and comes down again.
        shot.climb = 0.3;
        assert!(glide(&shot, 1.5).3 > 0.7 && (glide(&shot, 3.0).3 - 0.3).abs() < 1e-3);
    }

    #[test]
    fn what_was_just_shown_waits_its_turn() {
        let mut d = Director::default();
        for k in [Kind::Call, Kind::Star, Kind::Call] {
            d.recent.push_back((k, Some(7)));
        }
        assert!(d.novelty(Kind::Call, None) < d.novelty(Kind::Star, None));
        assert!(d.novelty(Kind::Star, None) < d.novelty(Kind::Vista, None));
        assert!(d.novelty(Kind::Vista, Some(7)) < 0.1);
    }

    #[test]
    fn a_creature_under_water_is_seen_from_above_or_left_alone() {
        let mut snap = world(Vec::new());
        snap.creatures.push(crate::tools::tests::creature(1, Vec3::ZERO));
        let pitch = |snap: &Snapshot, seed: u64| {
            let mut d = Director { rng: seed, ..default() };
            let sky = Sky { sun: Vec3::Y, rain: 0.0, storm: 0.0, time_of_day: 0.5 };
            let c = Candidate {
                kind: Kind::Drowning,
                subject: Some(1),
                other: None,
                place: Vec3::ZERO,
                score: 1.0,
                title: String::new(),
                detail: String::new(),
            };
            let hidden = hidden_by(snap, &c);
            start_shot(&mut d, &OrbitCam::default(), snap, sky, c, 0.0);
            (d.shot.unwrap().pitch, hidden)
        };
        for seed in 1..20 {
            snap.params.water_level = -5.0;
            let (p, hidden) = pitch(&snap, seed * 0x9E37_79B9);
            assert!(p < 0.6 && hidden == 0.0, "on land {p}, {hidden}");
            snap.params.water_level = 1.0;
            let (p, hidden) = pitch(&snap, seed * 0x9E37_79B9);
            assert!(p > 0.6 && hidden == 0.0, "a meter down {p}, {hidden}");
            snap.params.water_level = 6.0;
            assert!(pitch(&snap, seed * 0x9E37_79B9).1 > 2.0 * HIDDEN_HALVES, "too deep to show");
        }
    }

    #[test]
    fn a_glide_flies_over_a_wood_and_stays_low_over_open_ground() {
        let mut trees = Vec::new();
        for i in -3..=3 {
            for j in -3..=3 {
                trees.push(tree(trees.len() as u64, i as f32 * 6.0, j as f32 * 6.0, 12.0));
            }
        }
        let across = || {
            let mut shot = circling(0.3, 0.0);
            shot.focus = Vec3::X * 35.0;
            shot.from = (Vec3::X * -35.0, 10.0, 0.0, 0.3);
            (shot.glide, shot.climb, shot.arc) = (2.4, 0.25, 24.5);
            shot
        };
        let mut shot = across();
        fly_over(&mut shot, &world(Vec::new()));
        assert_eq!((shot.climb, shot.arc), (0.25, 24.5), "nothing to fly over");
        let mut shot = across();
        let snap = world(trees);
        let before = leaves_on_the_way(&shot, &snap);
        fly_over(&mut shot, &snap);
        let after = leaves_on_the_way(&shot, &snap);
        assert!(shot.glide > 2.4 && before > 0.3 && after < before * 0.5, "{before} to {after}");
        // From one spot deep in a wood to the next there's no way but through the leaves: it cuts.
        let mut trees = Vec::new();
        for i in -8..=8 {
            for j in -8..=8 {
                trees.push(tree(trees.len() as u64, i as f32 * 5.0, j as f32 * 5.0, 12.0));
            }
        }
        let mut shot = across();
        (shot.focus, shot.from.0, shot.arc) = (Vec3::X * 10.0, Vec3::X * -10.0, 7.0);
        fly_over(&mut shot, &world(trees));
        assert_eq!(shot.glide, 0.0);
        let own = (shot.focus, shot.spread, shot.yaw, shot.pitch);
        assert!(glide(&shot, 0.0) == own && glide(&shot, 0.01) == own);
    }
}
