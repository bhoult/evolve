//! What a click would do, shown before it's made: how far the tool in hand reaches, drawn on the
//! ground under the cursor, and a ring and a name for the creature or thing a click would take.
//! The cursor says the same: a hand over what can be carried, a cross with a tool, and a bar
//! where the tool can do nothing.
//!
//! It's drawn over the picture by the interface, so its lines are as thin near as far, and lie
//! under every panel.

use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use bevy_egui::egui::{self, Color32, CursorIcon, FontId, Pos2, Stroke, pos2, vec2};
use bevy_egui::input::EguiWantsInput;
use bevy_egui::{EguiContexts, egui::LayerId};
use evolve_sim::acts;
use evolve_sim::sim::{ObstacleShape, PlantKind};
use evolve_sim::snapshot::Snapshot;

use crate::camera::{MainCamera, center_of_mass, ground_hit};
use crate::director::{Director, diet};
use crate::theme;
use crate::tools::{Hit, Picker, Tool, ToolState, totem_on_ray};
use crate::{Args, Snap};

/// What the cursor is over that a click would take, looked for a few times a second.
#[derive(Resource, Default)]
pub struct Aim {
    over: Option<Hit>,
    looked: f64,
    /// Where the cursor was last seen to move, and when.
    rested: (Vec2, f64),
    /// A creature has been picked: no more need to say how.
    taught: bool,
}

/// Seconds between looks at what's under the cursor: a look tries it against every mesh in view.
const LOOK_EVERY: f64 = 0.06;

/// After the cursor has lain still this long, s, it's no longer asking: whoever sits back to watch
/// doesn't want a ring round whatever wanders under it.
const RESTS_AFTER: f64 = 2.5;

/// Where a tool worked along `ray` does its work: the ground there, or the bottom under the water
/// there. None in the sky and past the world's edge.
pub fn spot(snap: &Snapshot, ray: Ray3d) -> Option<Vec3> {
    let t = &snap.terrain;
    if t.res < 3 {
        return None;
    }
    let p = ground_hit(snap, ray.origin, *ray.direction, world_end(t.half(), ray))?;
    t.contains(p.x, p.z, 1.0).then(|| Vec3::new(p.x, t.height_at(p.x, p.z), p.z))
}

/// How far along `ray` a square world `half` m to a side of its middle ends, m.
fn world_end(half: f32, ray: Ray3d) -> f32 {
    let far = |o: f32, d: f32| if d.abs() < 1e-6 { f32::MAX } else { (half * d.signum() - o) / d };
    let (o, d) = (ray.origin, *ray.direction);
    // Straight down, the ground is what ends it.
    far(o.x, d.x).min(far(o.z, d.z)).clamp(0.0, 10_000.0)
}

/// Keeps `Aim` up with the cursor, for the tools that take things.
#[allow(clippy::too_many_arguments)]
pub fn look(
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&Camera, &GlobalTransform), With<MainCamera>>,
    egui: Res<EguiWantsInput>,
    buttons: Res<ButtonInput<MouseButton>>,
    tools: Res<ToolState>,
    snap: Res<Snap>,
    time: Res<Time<Real>>,
    args: Res<Args>,
    mut picker: Picker,
    mut aim: ResMut<Aim>,
) {
    let _cost = crate::FrameCost::start("looking under the cursor");
    aim.taught |= snap.0.selected.is_some();
    let takes = matches!(tools.tool, Tool::Select | Tool::Remove);
    // Not while the view is being turned or moved, nor over the panels.
    let busy = buttons.pressed(MouseButton::Right) || buttons.pressed(MouseButton::Middle) || tools.holding();
    let now = time.elapsed_secs_f64();
    let cursor = window.cursor_position();
    if let Some(c) = cursor.filter(|c| c.distance(aim.rested.0) > 0.5) {
        aim.rested = (c, now);
    }
    let rests = now - aim.rested.1 > RESTS_AFTER;
    let ray = cursor.and_then(|c| camera.0.viewport_to_world(camera.1, c).ok());
    let Some(ray) = ray.filter(|_| takes && !busy && !rests && !args.no_ui && !egui.wants_any_pointer_input()) else {
        aim.over = None;
        return;
    };
    if now - aim.looked >= LOOK_EVERY {
        aim.looked = now;
        aim.over = picker.target(tools.tool, ray, &snap.0).map(|t| t.hit).filter(|h| match h {
            Hit::Terrain => false,
            // Only what rolls can be carried.
            Hit::Obstacle(id) if tools.tool == Tool::Select => snap.0.obstacles.iter().any(|o| o.id == *id && o.dynamic),
            Hit::Plant(_) | Hit::Meat(_) => tools.tool == Tool::Remove,
            _ => true,
        });
    }
}

/// Something in the world as it's pointed out: its middle, how far it reaches from there, and
/// what it's called. None once it's gone.
fn describe(snap: &Snapshot, hit: Hit) -> Option<(Vec3, f32, String)> {
    let at = Vec3::from_array;
    Some(match hit {
        Hit::Creature { id, .. } => {
            let c = snap.creatures.iter().find(|c| c.id == id)?;
            let mid = center_of_mass(c);
            let r = c.parts.iter().map(|p| at(p.pos).distance(mid)).fold(0.0, f32::max) + 0.3;
            (mid, r, format!("#{id}, {}, generation {}", diet(c), c.generation))
        }
        Hit::Plant(id) => {
            if let Some(t) = snap.trees.iter().find(|t| t.id == id) {
                (at(t.pos) + Vec3::Y * (0.4 * t.height), 0.42 * t.height, "tree".into())
            } else if let Some(f) = snap.fruit.iter().find(|f| f.id == id) {
                (at(f.pos), 0.25, "fruit".into())
            } else {
                let p = snap.plants.iter().find(|p| p.id == id)?;
                let name = if p.kind == PlantKind::Seedling { "tree seedling" } else { "plant" };
                (at(p.pos) + Vec3::Y * 0.2, 0.4, name.into())
            }
        }
        Hit::Meat(id) => (at(snap.meat.iter().find(|m| m.id == id)?.pos), 0.35, "meat".into()),
        Hit::Obstacle(id) => {
            let o = snap.obstacles.iter().find(|o| o.id == id)?;
            let (r, name) = match o.shape {
                ObstacleShape::Ball { radius } => (radius, "boulder"),
                ObstacleShape::Box { half: [x, y, z] } => (Vec3::new(x, y, z).length(), if o.dynamic { "stone" } else { "rock" }),
            };
            (at(o.pos), r, name.into())
        }
        Hit::Terrain => return None,
    })
}

/// Green, but pale enough to stand out on grass.
const SPROUT: Color32 = Color32::from_rgb(222, 250, 176);

/// What a tool reaches from where it's worked: circles this many meters out, the one that matters
/// most first, and their color.
fn reach(tools: &ToolState) -> (Vec<f32>, Color32) {
    use evolve_sim::acts::TotemKind;
    match tools.tool {
        Tool::Select | Tool::Remove => (vec![], theme::BRIGHT),
        Tool::Plant => (vec![tools.brush], SPROUT),
        Tool::Raise | Tool::Lower => (vec![tools.brush], theme::BRASS),
        Tool::Meat => (vec![0.5], theme::CORAL),
        Tool::Rock => (vec![tools.obstacle_size * 0.5], theme::BRIGHT),
        Tool::Boulder => (vec![tools.obstacle_size * 0.4], theme::BRIGHT),
        Tool::Creature => (vec![1.0], theme::BRIGHT),
        Tool::Stones => (vec![2.4], theme::BRIGHT),
        Tool::Meteor => (vec![acts::CRATER, acts::BLAST], theme::CORAL),
        Tool::Whirlwind => (vec![acts::WHIRL_CORE, acts::WHIRL_REACH], theme::MIST),
        Tool::Spring => (vec![1.5], theme::SKY),
        Tool::Quake => (vec![acts::QUAKE_REACH], theme::BRASS),
        Tool::Landfall => (vec![acts::LANDFALL_RADIUS], theme::BRASS),
        Tool::Manna => (vec![6.0], SPROUT),
        Tool::Totem => {
            let color = match tools.totem {
                TotemKind::Love => Color32::from_rgb(255, 130, 180),
                TotemKind::War => theme::CORAL,
                TotemKind::Fear => theme::VIOLET,
            };
            (vec![acts::TOTEM_REACH], color)
        }
        Tool::Tsunami => (vec![], theme::SKY),
    }
}

/// The top of the ground or of the water at a spot.
fn surface(snap: &Snapshot, x: f32, z: f32) -> f32 {
    let t = &snap.terrain;
    t.height_at(x, z).max(t.water_surface(x, z, snap.params.water_level))
}

/// A spot on the ground, just clear of it.
fn lay(snap: &Snapshot, x: f32, z: f32) -> Vec3 {
    Vec3::new(x, surface(snap, x, z) + 0.12, z)
}

/// A circle laid over the ground.
fn circle(snap: &Snapshot, at: Vec3, r: f32) -> Vec<Vec3> {
    const STEPS: usize = 72;
    (0..=STEPS)
        .map(|k| {
            let a = k as f32 / STEPS as f32 * std::f32::consts::TAU;
            lay(snap, at.x + a.cos() * r, at.z + a.sin() * r)
        })
        .collect()
}

/// A straight line laid over the ground, `half` m each way from `at` along `way`.
fn line(snap: &Snapshot, at: Vec3, way: Vec3, half: f32) -> Vec<Vec3> {
    (-24..=24)
        .map(|k| {
            let p = at + way * (half * k as f32 / 24.0);
            lay(snap, p.x, p.z)
        })
        .collect()
}

/// Whether the ground hides `p` from `eye`.
fn behind_a_hill(snap: &Snapshot, eye: Vec3, p: Vec3) -> bool {
    let slack = 0.3 + 0.004 * eye.distance(p);
    (1..24).any(|k| {
        let q = eye.lerp(p, k as f32 / 24.0);
        snap.terrain.height_at(q.x, q.z) > q.y + slack
    })
}

/// Draws in the picture, as the camera has it.
struct Pen<'a> {
    painter: egui::Painter,
    snap: &'a Snapshot,
    eye: Vec3,
    project: &'a dyn Fn(Vec3) -> Option<Pos2>,
}

impl Pen<'_> {
    /// A line through spots in the world: light with a dark edge, to read on sand and on water
    /// alike, and faint where a hill hides it.
    fn path(&self, points: &[Vec3], width: f32, color: Color32) {
        let seen: Vec<Option<(Pos2, bool)>> =
            points.iter().map(|&p| (self.project)(p).map(|at| (at, behind_a_hill(self.snap, self.eye, p)))).collect();
        for (width, color) in [(width + 2.5, Color32::from_black_alpha(110)), (width, color)] {
            let mut run: Vec<Pos2> = Vec::new();
            let mut faint = false;
            let end = |run: &mut Vec<Pos2>, faint: bool| {
                if run.len() > 1 {
                    let color = if faint { color.gamma_multiply(0.3) } else { color };
                    self.painter.add(egui::Shape::line(std::mem::take(run), Stroke::new(width, color)));
                }
                run.clear();
            };
            for s in &seen {
                match *s {
                    Some((at, hidden)) => {
                        if hidden != faint && !run.is_empty() {
                            // The next stretch begins where this one ends.
                            run.push(at);
                            end(&mut run, faint);
                        }
                        faint = hidden;
                        run.push(at);
                    }
                    None => end(&mut run, faint),
                }
            }
            end(&mut run, faint);
        }
    }

    /// How many points a meter is at `p`.
    fn scale(&self, p: Vec3) -> f32 {
        // Across the sight line, or it would be foreshortened.
        let side = (p - self.eye).cross(Vec3::Y).normalize_or(Vec3::X);
        match ((self.project)(p), (self.project)(p + side)) {
            (Some(a), Some(b)) => a.distance(b),
            _ => 0.0,
        }
    }

    /// A ring round something, never too small to see, and its name beside it.
    fn mark(&self, mid: Vec3, r: f32, name: &str, more: &str, color: Color32) {
        let Some(at) = (self.project)(mid) else {
            return;
        };
        let r = (r * self.scale(mid)).max(11.0);
        // Something that fills the view needs no pointing out, only its name.
        if r < 150.0 {
            self.painter.circle_stroke(at, r, Stroke::new(4.5, Color32::from_black_alpha(110)));
            self.painter.circle_stroke(at, r, Stroke::new(2.0, color));
        }
        let r = r.min(150.0);
        self.name(at + vec2(r * 0.75 + 6.0, -r * 0.75 - 6.0), name, more);
    }

    /// A name on a tag of glass whose lower left corner is at `at`, kept in the picture.
    fn name(&self, at: Pos2, name: &str, more: &str) {
        if name.is_empty() {
            return;
        }
        let mut text = egui::text::LayoutJob::default();
        let part = |size: f32, color| egui::text::TextFormat::simple(FontId::proportional(size), color);
        text.append(name, 0.0, part(14.0, theme::BRIGHT));
        if !more.is_empty() {
            text.append(&format!("\n{more}"), 0.0, part(12.0, theme::DIM));
        }
        let galley = self.painter.layout_job(text);
        let size = galley.size() + vec2(16.0, 8.0);
        let free = self.painter.clip_rect().shrink(4.0);
        let corner = pos2(
            at.x.min(free.right() - size.x).max(free.left()),
            (at.y - size.y).min(free.bottom() - size.y).max(free.top()),
        );
        self.painter.rect_filled(egui::Rect::from_min_size(corner, size), 6.0, theme::TAG);
        self.painter.galley(corner + vec2(8.0, 4.0), galley, theme::BRIGHT);
    }
}

/// Shows what the tool in hand would do where the cursor is.
#[allow(clippy::too_many_arguments)]
pub fn draw(
    mut contexts: EguiContexts,
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&Camera, &Transform), With<MainCamera>>,
    buttons: Res<ButtonInput<MouseButton>>,
    tools: Res<ToolState>,
    director: Res<Director>,
    snap: Res<Snap>,
    args: Res<Args>,
    aim: Res<Aim>,
    playback: Res<crate::playback::Playback>,
) -> Result {
    let _cost = crate::FrameCost::start("the tool's marker");
    // Nothing over a picture that's only being watched.
    if args.no_ui || (director.active && !director.panels) || snap.0.terrain.res < 3 {
        return Ok(());
    }
    let ctx = contexts.ctx_mut()?;
    // This frame's view: the marker would swim behind the ground if it went by the last one's.
    let (lens, view) = (camera.0, GlobalTransform::from(*camera.1));
    let zoom = window.width() / ctx.content_rect().width().max(1.0);
    let project = |p: Vec3| lens.world_to_viewport(&view, p).ok().map(|v| pos2(v.x / zoom, v.y / zoom));
    let pen = Pen {
        painter: ctx.layer_painter(LayerId::new(egui::Order::Background, egui::Id::new("aim"))).with_clip_rect(ctx.available_rect()),
        snap: &snap.0,
        eye: view.translation(),
        project: &project,
    };
    // What's being carried: how high over what it hangs.
    if let Some(d) = &tools.drag {
        let foot = lay(&snap.0, d.at.x, d.at.z);
        pen.path(&[d.at, foot], 1.5, theme::BRIGHT);
        pen.path(&circle(&snap.0, foot, (7.0 / pen.scale(foot).max(0.1)).max(0.4)), 1.5, theme::BRIGHT);
        ctx.set_cursor_icon(CursorIcon::Grabbing);
        return Ok(());
    }
    if ctx.is_pointer_over_area() || ctx.wants_pointer_input() || ctx.is_popup_open() {
        return Ok(());
    }
    if buttons.pressed(MouseButton::Middle) {
        ctx.set_cursor_icon(CursorIcon::Grabbing);
        return Ok(());
    }
    if buttons.pressed(MouseButton::Right) {
        return Ok(());
    }
    if let Some((mut mid, r, name)) = aim.over.and_then(|h| describe(&snap.0, h)) {
        // Round it as it's drawn, which is a little behind where the world has it by now.
        if let Some(Hit::Creature { id, .. }) = aim.over
            && let Some(c) = snap.0.creatures.iter().find(|c| c.id == id)
            && let Some(torso) = playback.torso(id)
        {
            mid += torso - Vec3::from_array(c.parts[0].pos);
        }
        if tools.tool == Tool::Remove {
            ctx.set_cursor_icon(CursorIcon::PointingHand);
            pen.mark(mid, r, &format!("Remove {name}"), "", theme::CORAL);
        } else {
            ctx.set_cursor_icon(CursorIcon::Grab);
            // The one whose inspector is open is known already.
            if snap.0.selected.as_ref().is_some_and(|s| matches!(aim.over, Some(Hit::Creature { id, .. }) if id == s.id)) {
                return Ok(());
            }
            let how = if aim.taught { "" } else { "Click to see how it's doing, hold to carry it" };
            pen.mark(mid, r, &name, how, theme::BRIGHT);
        }
        return Ok(());
    }
    let ray = window.cursor_position().and_then(|c| lens.viewport_to_world(&view, c).ok());
    let Some(ray) = ray.filter(|_| tools.tool != Tool::Select) else {
        return Ok(());
    };
    ctx.set_cursor_icon(CursorIcon::Crosshair);
    if tools.tool == Tool::Remove {
        return Ok(());
    }
    let Some(at) = spot(&snap.0, ray) else {
        // Past the edge of the world, or the sky.
        ctx.set_cursor_icon(CursorIcon::NotAllowed);
        return Ok(());
    };
    aim_at(&pen, &tools, at, ray);
    Ok(())
}

/// Draws the reach of a tool that's worked on the ground, at `at`, where `ray` (through the
/// cursor) meets it.
fn aim_at(pen: &Pen, tools: &ToolState, at: Vec3, ray: Ray3d) {
    let snap = pen.snap;
    let (rings, color) = reach(tools);
    let by = |p: Vec3| (pen.project)(p).map_or(Pos2::ZERO, |q| q + vec2(16.0, -10.0));
    // A click on one that stands takes it down.
    match tools.tool {
        Tool::Totem => {
            let foot = totem_on_ray(ray, &snap.totems).unwrap_or(at);
            if let Some(&(p, _)) = snap.totems.iter().find(|(p, _)| (p[0] - foot.x).hypot(p[2] - foot.z) < 3.0) {
                pen.mark(Vec3::from_array(p) + Vec3::Y * 2.4, 2.8, "Take this totem down", "", theme::BRIGHT);
                return;
            }
        }
        Tool::Spring => {
            let near = snap.terrain.springs.iter().map(|&k| snap.terrain.point(k as usize)).find(|(x, z)| (x - at.x).hypot(z - at.z) < 4.0);
            if let Some((x, z)) = near {
                pen.mark(lay(snap, x, z), 1.5, "Stop this spring", "", theme::BRIGHT);
                return;
            }
        }
        _ => {}
    }
    let forward = Vec3::new(ray.direction.x, 0.0, ray.direction.z).normalize_or(Vec3::NEG_Z);
    match tools.tool {
        // The crack runs across the view, much like this.
        Tool::Quake => pen.path(&line(snap, at, Vec3::new(-forward.z, 0.0, forward.x), 27.0), 3.0, color),
        // Which way the wave comes: in from the sea, over the spot, toward the island's middle.
        Tool::Tsunami => {
            let inward = Vec3::new(-at.x, 0.0, -at.z);
            let dir = if inward.length() > 10.0 { inward.normalize() } else { forward };
            let side = Vec3::new(-dir.z, 0.0, dir.x);
            for k in 0..3 {
                pen.path(&line(snap, at - dir * (9.0 * k as f32), side, 30.0 - 6.0 * k as f32), 2.5, color.gamma_multiply(1.0 - 0.25 * k as f32));
            }
            let tip = at + dir * 16.0;
            let arrow = [at, tip, tip - dir * 5.0 + side * 4.0, tip, tip - dir * 5.0 - side * 4.0].map(|p| lay(snap, p.x, p.z));
            pen.path(&arrow, 2.5, color);
        }
        _ => {}
    }
    for (k, r) in rings.into_iter().enumerate() {
        // From far off a small one would be lost: never less than a few pixels wide.
        let r = if k == 0 { r.max(6.0 / pen.scale(at).max(1e-3)) } else { r };
        let main = k == 0 && tools.tool != Tool::Quake;
        let (width, color) = if main { (2.5, color) } else { (2.0, color.gamma_multiply(0.8)) };
        pen.path(&circle(snap, at, r), width, color);
    }
    if let (Tool::Creature, Some((_, name, count))) = (tools.tool, &tools.zoo_place) {
        pen.name(by(at), &format!("Drop {count} × {name}"), "Esc cancels");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::tests::creature;
    use evolve_sim::{SimParams, snapshot::ObstacleView};
    use std::sync::Arc;

    /// A small island with nothing on it.
    fn island() -> Snapshot {
        let p = SimParams { world_size: 80.0, terrain_resolution: 65, ..SimParams::default() };
        let mut snap = Snapshot { params: p.clone(), ..Snapshot::default() };
        snap.terrain = Arc::new(evolve_sim::terrain::Terrain::generate(&p, 1));
        snap
    }

    #[test]
    fn a_tool_works_on_the_ground_seen_under_the_cursor() {
        let snap = island();
        let eye = Vec3::new(5.0, 60.0, 30.0);
        let at = |to: Vec3| spot(&snap, Ray3d::new(eye, Dir3::new(to - eye).unwrap()));
        let p = at(Vec3::new(3.0, 0.0, 2.0)).expect("the ground");
        assert!((p.y - snap.terrain.height_at(p.x, p.z)).abs() < 1e-3, "on the ground, not on the water over it: {p}");
        assert!(at(eye + Vec3::new(0.3, 0.2, -1.0)).is_none(), "not in the sky");
        assert!(at(Vec3::new(200.0, 0.0, 30.0)).is_none(), "nor past the world's edge");
        // Nor does a hill let through to what's behind it.
        let low = Ray3d::new(Vec3::new(-39.0, snap.params.water_level + 1.0, 0.0), Dir3::X);
        if let Some(p) = spot(&snap, low) {
            let clear = (1..40).map(|k| low.origin.lerp(Vec3::new(p.x, low.origin.y, p.z), k as f32 / 41.0));
            assert!(clear.into_iter().all(|q| snap.terrain.height_at(q.x, q.z) < q.y + 0.05));
        }
    }

    #[test]
    fn hidden_lines_are_known() {
        let snap = island();
        let t = &snap.terrain;
        // The highest point hides what's low behind it from an eye low before it.
        let top = (0..t.heights.len()).max_by(|&a, &b| t.heights[a].total_cmp(&t.heights[b])).unwrap();
        let (x, z) = t.point(top);
        let crest = Vec3::new(x, t.height_at(x, z), z);
        let (near, far) = (crest + Vec3::new(-6.0, -1.0, 0.0), crest + Vec3::new(6.0, -1.5, 0.0));
        assert!(behind_a_hill(&snap, near, far));
        assert!(!behind_a_hill(&snap, crest + Vec3::Y * 40.0, crest));
    }

    #[test]
    fn everything_a_click_can_take_has_a_name() {
        let mut snap = island();
        snap.creatures.push(creature(7, Vec3::new(1.0, 2.0, 3.0)));
        snap.obstacles.push(ObstacleView { id: 9, pos: [0.0; 3], rot: [0.0, 0.0, 0.0, 1.0], shape: ObstacleShape::Ball { radius: 0.8 }, dynamic: true });
        let (mid, r, name) = describe(&snap, Hit::Creature { id: 7, part: 0 }).unwrap();
        assert!(mid.distance(Vec3::new(1.0, 2.0, 3.0)) < 1e-3 && r > 0.2 && name.starts_with("#7, plant-eater"), "{name}");
        assert_eq!(describe(&snap, Hit::Obstacle(9)).unwrap().2, "boulder");
        assert!(describe(&snap, Hit::Creature { id: 8, part: 0 }).is_none(), "it's gone");
        assert!(describe(&snap, Hit::Terrain).is_none());
    }

    #[test]
    fn markers_show_the_reach_the_simulation_gives_them() {
        let with = |tool| {
            let mut tools = ToolState::default();
            (tools.tool, tools.brush) = (tool, 4.0);
            reach(&tools).0
        };
        assert_eq!(with(Tool::Raise), [4.0]);
        assert_eq!(with(Tool::Meteor), [acts::CRATER, acts::BLAST]);
        // Every tool worked on the ground shows something there.
        for t in Tool::ALL.into_iter().filter(|t| !matches!(t, Tool::Select | Tool::Remove | Tool::Tsunami)) {
            assert!(!with(t).is_empty(), "{t:?}");
        }
    }
}
