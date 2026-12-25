//! The soft shade of whatever stands on the ground: how much of the sky's light trees, bushes,
//! stones and creatures keep from the ground round their feet. The sun's shadows show where the sun
//! doesn't reach; without this, in the shade, under clouds and by night everything looked laid on
//! top of the land, and a wood had no gloom in it.
//!
//! Two maps, both small, ride at the end of the environment buffer every shader has at hand
//! (env.rs), and the ground, the grass and the bushes look themselves up in them (`standing` in
//! ground.wgsl):
//! - The far one covers the whole world, a texel to about half a meter: the trees' crowns, low
//!   things roughly, and the shadows the crowns cast, to draw past where the real ones stop. It is
//!   drawn again when the trees or the sun have changed enough to show, on a thread of its own.
//! - The near one is a window ahead of the camera, eight texels to the meter: bushes, stones, trunks
//!   and creatures. What moves is drawn into it every frame, over what doesn't.
//!
//! Every thing is one or more balls, and a ball's shade is what it hides of the sky from the ground
//! below: soft, wide and faint from high up, dark and close from low down, so a creature's fades as
//! it leaps.

use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use bevy::prelude::*;
use bevy::render::renderer::RenderQueue;
use evolve_sim::body::PartShape;
use evolve_sim::forest::FALLEN_FOR;
use evolve_sim::sim::{ObstacleShape, PlantKind};
use evolve_sim::snapshot::{Snapshot, TreeView};
use evolve_sim::terrain::Terrain;

use crate::camera::MainCamera;
use crate::env::{Env, EnvGpu, EnvSystems, GraphicsSettings, ShadowQuality};
use crate::Snap;
use crate::playback::{Playback, Pose, play};
use crate::sync::Lying;
use crate::trees::tree_transform;
use crate::upload::{self, Piece, Uploads};

pub struct ShadePlugin;

impl Plugin for ShadePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Shade>().add_systems(Update, update_shade.after(EnvSystems).after(play));
    }
}

/// Texels along a side of the near map (as in env.wgsl), and to the meter.
const NEAR: usize = 512;
const NEAR_FINE: f32 = 8.0;
/// How far ahead of the camera the middle of the near map lies, m, looking level.
const AHEAD: f32 = 22.0;
/// How far the camera may go before the near map is moved after it, m.
const DRIFT: f32 = 5.0;
/// From this high up what the near map adds can't be made out, m.
const TOO_HIGH: f32 = 130.0;
/// Texels along a side of the far map at most, and the finest they get, m.
const FAR_MOST: usize = 1024;
const FAR_FINEST: f32 = 0.4;

/// How often the far map is redrawn when things have only grown and bushes come and gone, s.
const GROWN_EVERY: f64 = 20.0;
/// The share of a core drawing it may take, whatever happens.
const FAR_CORE: f64 = 0.2;

/// How much of the far map is sent in a frame, bytes (whole pieces of it, so a little over).
const FAR_SHARE: usize = 1 << 20;

/// The numbers before the maps in the buffer: three vectors (see `Env` in env.wgsl).
const HEAD: usize = 48;
/// What the maps add to the environment buffer, bytes.
pub const SHADE_BYTES: usize = HEAD + NEAR * NEAR + FAR_MOST * FAR_MOST * 4;

/// A ball keeping light from the ground: where, its size, how high its middle is over the ground
/// there, and how dense it is (leaves let some light by).
#[derive(Clone, Copy, Debug)]
struct Ball {
    at: Vec2,
    radius: f32,
    up: f32,
    dense: f32,
}

impl Ball {
    fn new(p: Vec3, radius: f32, dense: f32, ground: &Terrain) -> Self {
        // One sunk in the ground is as dark as one resting on it.
        let up = (p.y - ground.height_at(p.x, p.z)).max(0.6 * radius);
        Self { at: p.xz(), radius, up, dense }
    }

    /// How far out its shade can be made out, m.
    fn reach(&self) -> f32 {
        2.6 * self.up + 1.2 * self.radius
    }

    /// The share of the sky it hides from the ground `d2` m² from under its middle, 0..1: the light
    /// a ball sends to a level surface, with the last faint skirt of it cut off.
    fn hides(&self, d2: f32) -> f32 {
        let out = 1.0 - d2 / (self.reach() * self.reach());
        if out <= 0.0 {
            return 0.0;
        }
        let away = self.up * self.up + d2;
        (self.radius * self.radius * self.up / (away * away.sqrt())).min(1.0) * self.dense * out * out
    }

    /// Too faint to show anywhere?
    fn faint(&self) -> bool {
        self.hides(0.0) < 0.02
    }
}

/// A square map of what share of the light is left, texel by texel: texel (i, j) has its middle at
/// `low` + (j + 0.5, i + 0.5) / `fine`.
#[derive(Clone)]
struct Map {
    n: usize,
    low: Vec2,
    fine: f32,
    left: Vec<f32>,
}

/// Rows and columns of a map: first row, past the last, first column, past the last.
type Part = [usize; 4];

impl Map {
    fn new(n: usize, low: Vec2, fine: f32) -> Self {
        Self { n, low, fine, left: vec![1.0; n * n] }
    }

    /// The part of the map within `reach` m of a spot, if any.
    fn part(&self, at: Vec2, reach: Vec2) -> Option<Part> {
        let lo = ((at - reach - self.low) * self.fine).max(Vec2::ZERO);
        let hi = ((at + reach - self.low) * self.fine).min(Vec2::splat(self.n as f32));
        (lo.x < hi.x && lo.y < hi.y).then(|| [lo.y as usize, hi.y.ceil() as usize, lo.x as usize, hi.x.ceil() as usize])
    }

    /// Takes from the light left in a part of the map the share `hides` says for each spot, given
    /// the way to it from `at`.
    fn darken(&mut self, part: Part, at: Vec2, hides: impl Fn(Vec2) -> f32) {
        let [i0, i1, j0, j1] = part;
        for i in i0..i1 {
            let z = self.low.y + (i as f32 + 0.5) / self.fine - at.y;
            for (j, left) in (j0..j1).zip(&mut self.left[i * self.n + j0..i * self.n + j1]) {
                let x = self.low.x + (j as f32 + 0.5) / self.fine - at.x;
                *left *= 1.0 - hides(Vec2::new(x, z));
            }
        }
    }

    /// Draws a ball's shade, and tells where.
    fn draw(&mut self, ball: &Ball) -> Option<Part> {
        // Narrower than the texels it would come and go between them: wider, it's fainter.
        let mut b = *ball;
        let least = 0.8 / self.fine;
        if b.radius < least {
            b.dense *= (b.radius / least).powi(2);
            b.up = b.up.max(0.6 * least);
            b.radius = least;
        }
        if b.faint() {
            return None;
        }
        let part = self.part(b.at, Vec2::splat(b.reach()))?;
        self.darken(part, b.at, |d| b.hides(d.length_squared()));
        Some(part)
    }

    fn dark(&self, k: usize) -> u8 {
        ((1.0 - self.left[k]) * 255.0 + 0.5) as u8
    }
}

/// How dark each gets the ground at most: under crowns, beside low things, in the crowns' shadows
/// past the real ones; and how much of the ground under trees is leaf litter.
const DEEP: [f32; 4] = [0.9, 0.9, 0.8, 0.6];

/// How much sky the leaves of a crown close off, and what lies on the ground.
const LEAVES: f32 = 0.8;
const LOW: f32 = 0.85;

/// A tree's leaves, wherever it stands, falls or lies, and its trunk where that is near the ground.
fn tree_balls(t: &TreeView, ground: &Terrain, tick: u64, mut leaves: impl FnMut(Ball), mut low: impl FnMut(Ball)) {
    let drawn = tree_transform(t, ground, tick);
    let up = |share: f32| drawn.transform_point(Vec3::Y * (0.9 * share - 0.45));
    // It sinks into the ground at the end of its time.
    let there = ((FALLEN_FOR - t.fallen) / 5.0).clamp(0.0, 1.0);
    for (at, r) in crate::director::crown(t) {
        let share = (at.y - t.pos[1]) / t.height.max(1e-3);
        leaves(Ball::new(up(share), r, LEAVES * there, ground));
    }
    let thick = 0.06 * t.height;
    low(Ball::new(up(0.03), thick, LOW * there, ground));
    // Its roots and the rank growth round its foot, or it stood on the ground like a pin.
    low(Ball::new(up(0.06), 2.2 * thick, 0.8 * LOW * there, ground));
    if t.fallen > 0.0 {
        for share in [0.12, 0.2, 0.28] {
            low(Ball::new(up(share), thick * 0.7, LOW * there, ground));
        }
    }
}

/// The bushes and tufts, as sync.rs sizes them (`plant_transform`).
fn plant_balls(snap: &Snapshot, near: impl Fn(Vec3) -> bool, mut low: impl FnMut(Ball)) {
    let full = snap.params.plant_max_energy.max(1e-3);
    for f in &snap.plants {
        let p = Vec3::from_array(f.pos);
        if near(p) {
            let grown = (f.energy / full).clamp(0.0, 1.0).sqrt();
            let size = match f.kind {
                PlantKind::Grass => 0.2 + 0.4 * grown,
                PlantKind::Seedling => 0.25 + 0.85 * grown,
            };
            low(Ball { at: p.xz(), radius: 0.36 * size, up: 0.24 * size, dense: 0.8 });
        }
    }
}

/// The far map: a texel is four bytes, crowns, low things and the crowns' shadows.
struct Far {
    n: usize,
    texels: Arc<Vec<u32>>,
    /// What of it is new since the one before.
    news: Vec<Piece>,
    /// How long it took to draw, s.
    took: f64,
}

fn far_size(size: f32) -> (usize, f32) {
    let n = ((size / FAR_FINEST).ceil() as usize).clamp(2, FAR_MOST);
    (n, n as f32 / size)
}

/// Draws the far map, and finds what's new in it since `was` (all of it, if that was another size).
fn draw_far(snap: &Snapshot, light: Vec3, was: &[u32]) -> Far {
    let began = Instant::now();
    let t = &snap.terrain;
    let (n, fine) = far_size(t.size);
    let low = Vec2::splat(-t.half());
    let mut crowns = Map::new(n, low, fine);
    let mut things = Map::new(n, low, fine);
    let mut shadows = Map::new(n, low, fine);
    for tree in &snap.trees {
        tree_balls(
            tree,
            t,
            snap.tick,
            |b| {
                // Nearer the ground than it hangs: by its real height a crown standing alone takes
                // a tenth of the light under it, which nobody can see.
                crowns.draw(&Ball { up: b.up.min(b.radius.max(0.65 * b.up)), ..b });
                draw_shadow(&mut shadows, &b, t, light);
            },
            |b| {
                things.draw(&b);
            },
        );
    }
    plant_balls(snap, |_| true, |b| {
        things.draw(&b);
    });
    let texels: Vec<u32> = (0..n * n).map(|k| u32::from_ne_bytes([crowns.dark(k), things.dark(k), shadows.dark(k), 0])).collect();
    let runs = if was.len() == texels.len() {
        upload::changed_runs(n * n, upload::WRITE_COST / 4, |a, b| was[a..b] == texels[a..b], |k| was[k] != texels[k])
    } else {
        vec![(0, n * n)]
    };
    let news = upload::pieces(&runs, |k| texels[k]);
    Far { n, texels: Arc::new(texels), news, took: began.elapsed().as_secs_f64() }
}

/// The shadow of a ball of leaves on the ground, by the light toward `light`: an ellipse, longer the
/// lower the light.
fn draw_shadow(map: &mut Map, b: &Ball, ground: &Terrain, light: Vec3) {
    const LONGEST: f32 = 40.0;
    if light.y < 0.05 {
        return;
    }
    let slant = -light.xz() / light.y;
    let floor = ground.height_at(b.at.x, b.at.y);
    // Down the ray to the ground, which may be higher or lower there.
    let mut at = b.at + slant * b.up;
    for _ in 0..2 {
        at = b.at + (slant * (b.up + floor - ground.height_at(at.x, at.y)).max(0.0)).clamp_length_max(LONGEST);
    }
    let along = slant.normalize_or(Vec2::X);
    let long = b.radius * (1.0 / light.y).min(6.0);
    let reach = (along.abs() * long + along.perp().abs() * b.radius) + 0.5 / map.fine;
    if let Some(part) = map.part(at, reach) {
        // Its edge a texel soft at least.
        let soft = (1.0 / map.fine / b.radius).clamp(0.25, 0.8);
        map.darken(part, at, |d| {
            let out = Vec2::new(d.dot(along) / long, d.dot(along.perp()) / b.radius).length();
            ((1.0 + 0.5 * soft - out) / soft).clamp(0.0, 1.0) * b.dense
        });
    }
}

/// Which trees stand and which lie, in one number: while it's the same there is no hurry to redraw
/// the far map. (On a big world a bush comes or goes and a tree grows every moment, and each redraw is
/// some 15 ms of a core and up to 4 MB to send: `shade_costs`.)
fn look_of(snap: &Snapshot) -> u64 {
    let mix = |h: u64, v: u64| (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
    // One that has fallen lies still till it sinks away.
    let lies = |fallen: f32| if fallen > FALLEN_FOR - 5.0 { fallen as u64 } else { fallen.min(5.0).ceil() as u64 };
    snap.trees.iter().fold(snap.world_epoch, |h, t| mix(mix(h, t.id), lies(t.fallen)))
}

/// The same for what stands still in the near map, which shows bushes growing and meat being eaten.
fn near_look(snap: &Snapshot, low: Vec2) -> u64 {
    let mix = |h: u64, v: u64| (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
    let across = NEAR as f32 / NEAR_FINE;
    let near = |p: [f32; 3], by: f32| p[0] > low.x - by && p[2] > low.y - by && p[0] < low.x + across + by && p[2] < low.y + across + by;
    let full = snap.params.plant_max_energy.max(1e-3);
    let mut h = snap.world_epoch;
    for t in snap.trees.iter().filter(|t| near(t.pos, t.height)) {
        h = mix(mix(h, t.id), (t.height * 8.0) as u64 ^ (((t.fallen * 8.0) as u64) << 32));
    }
    for p in snap.plants.iter().filter(|p| near(p.pos, 1.5)) {
        h = mix(mix(h, p.id), (p.energy / full * 12.0) as u64);
    }
    for m in snap.meat.iter().filter(|m| near(m.pos, 2.0)) {
        h = mix(mix(h, (m.pos[0] * 16.0) as i64 as u64), (m.pos[2] * 16.0) as i64 as u64 ^ (((m.energy / 4.0) as u64) << 32));
    }
    h
}

#[derive(Resource)]
struct Shade {
    epoch: Option<(u64, f32)>,
    /// The far map as last drawn, what of it is still to be sent, and how many texels it has along a
    /// side: none until all of a new world's is there.
    far: Arc<Vec<u32>>,
    sending: Uploads,
    far_n: usize,
    /// What it was drawn from, and when.
    look: u64,
    light: Vec3,
    drawn_at: f64,
    took: f64,
    /// One being drawn.
    coming: Option<Mutex<Receiver<Far>>>,
    /// The near map: what stands still in it, all of it, and as sent.
    still: Map,
    all: Map,
    near: Vec<u8>,
    /// The world it shows, if it's worth anything. (Not the snapshot: the last to hold one hands back
    /// 100s of MB, on a big world.)
    from: Option<u64>,
    near_at: f64,
    near_look: u64,
    /// When, and at which moment of the world, what moves was last drawn.
    moved_at: f64,
    moment: (u64, f64, usize),
    /// Where things that move were drawn into it last.
    moved: Vec<Part>,
}

impl Default for Shade {
    fn default() -> Self {
        let near = Map::new(NEAR, Vec2::splat(1e6), NEAR_FINE);
        Self {
            epoch: None,
            far: Arc::default(),
            sending: Uploads::default(),
            far_n: 0,
            look: 0,
            light: Vec3::Y,
            drawn_at: 0.0,
            took: 0.0,
            coming: None,
            still: near.clone(),
            all: near,
            near: vec![0; NEAR * NEAR],
            from: None,
            near_at: 0.0,
            near_look: 0,
            moved_at: 0.0,
            moment: (0, 0.0, 0),
            moved: Vec::new(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn update_shade(
    time: Res<Time<Real>>,
    snap: Res<Snap>,
    playback: Res<Playback>,
    env: Res<Env>,
    settings: Res<GraphicsSettings>,
    gpu: Res<EnvGpu>,
    queue: Res<RenderQueue>,
    mut shade: ResMut<Shade>,
    camera: Single<&Transform, With<MainCamera>>,
    dead: Query<(&Transform, &Lying)>,
) {
    let _cost = crate::FrameCost::start("update_shade");
    let now = time.elapsed_secs_f64();
    let snap = &snap.0;
    let t = &snap.terrain;
    if t.res < 3 {
        return;
    }
    let shade = &mut *shade;
    let start = gpu.shade_at;
    update_far(shade, snap, env.light_dir, now);
    if !shade.sending.is_empty() {
        shade.sending.send(FAR_SHARE, |at, bytes| queue.write_buffer(&gpu.buffer, start + (HEAD + NEAR * NEAR) as u64 + at, bytes));
    }
    if shade.sending.is_empty() {
        shade.far_n = shade.far.len().isqrt();
    }

    // The near map, moved when the camera has gone some way.
    let eye = camera.translation;
    let height = eye.y - t.height_at(eye.x, eye.z);
    let weight = 1.0 - ((height - 0.7 * TOO_HIGH) / (0.3 * TOO_HIGH)).clamp(0.0, 1.0);
    let (n, fine) = (shade.far_n, far_size(t.size).1);
    let sunlit = if settings.shadows == ShadowQuality::Off { 0.0 } else { 1.0 };
    let deep = DEEP;
    let head = |low: Vec2| -> [f32; 12] {
        [low.x, low.y, NEAR_FINE, weight, -t.half(), n as f32, fine, sunlit, deep[0], deep[1], deep[2], deep[3]]
    };
    if weight <= 0.0 {
        shade.from = None;
        queue.write_buffer(&gpu.buffer, start, bytemuck::cast_slice(&head(shade.still.low)));
        return;
    }
    let across = NEAR as f32 / NEAR_FINE;
    let middle = eye.xz() + camera.forward().xz() * AHEAD;
    // On whole texels, so what it shows stays put as it moves.
    let low = ((middle - across * 0.5) * NEAR_FINE).round() / NEAR_FINE;
    let gone = shade.from.is_none() || low.distance(shade.still.low) > DRIFT;
    let mut fresh = shade.from != Some(snap.world_epoch);
    if !gone && !fresh && now - shade.near_at > 0.25 {
        shade.near_at = now;
        fresh = shade.near_look != near_look(snap, shade.still.low);
    }
    // What moves, every other frame at most, and not while the world stands still (the dead sink all
    // the same).
    let moment = (snap.tick, playback.time(), snap.obstacles.len());
    let still = moment == shade.moment && !playback.moved && dead.is_empty();
    if !gone && !fresh && (still || now - shade.moved_at < 0.024) {
        queue.write_buffer(&gpu.buffer, start, bytemuck::cast_slice(&head(shade.still.low)));
        return;
    }
    (shade.moment, shade.moved_at) = (moment, now);
    if gone || fresh {
        if gone {
            shade.still.low = low;
        }
        draw_still(&mut shade.still, snap);
        shade.from = Some(snap.world_epoch);
        shade.near_at = now;
        shade.near_look = near_look(snap, shade.still.low);
        shade.all.low = shade.still.low;
        shade.all.left.copy_from_slice(&shade.still.left);
        shade.moved.clear();
    } else {
        // Wipe what moved.
        for &[i0, i1, j0, j1] in &shade.moved {
            for i in i0..i1 {
                let row = i * NEAR + j0..i * NEAR + j1;
                shade.all.left[row.clone()].copy_from_slice(&shade.still.left[row]);
            }
        }
    }
    let mut touched = std::mem::take(&mut shade.moved);
    let mut drawn = draw_moving(&mut shade.all, snap, &playback);
    draw_dead(&mut shade.all, t, dead.iter(), &mut drawn);
    if gone || fresh {
        touched = vec![[0, NEAR, 0, NEAR]];
    } else {
        touched.extend(&drawn);
    }
    shade.moved = drawn;
    let mut rows = [false; NEAR];
    for &[i0, i1, j0, j1] in &touched {
        for i in i0..i1 {
            for k in i * NEAR + j0..i * NEAR + j1 {
                let dark = shade.all.dark(k);
                rows[i] |= shade.near[k] != dark;
                shade.near[k] = dark;
            }
        }
    }
    let head = head(shade.still.low);
    if gone {
        // With its place, in one piece, or for a frame it could show in the old one.
        let mut bytes = bytemuck::cast_slice(&head).to_vec();
        bytes.extend_from_slice(&shade.near);
        queue.write_buffer(&gpu.buffer, start, &bytes);
        return;
    }
    queue.write_buffer(&gpu.buffer, start, bytemuck::cast_slice(&head));
    for (a, b) in runs(&rows) {
        queue.write_buffer(&gpu.buffer, start + (HEAD + a * NEAR) as u64, &shade.near[a * NEAR..b * NEAR]);
    }
}

/// Redraws the far map when it would show, on a thread of its own, and queues what's new in it.
fn update_far(shade: &mut Shade, snap: &Arc<Snapshot>, light: Vec3, now: f64) {
    // (The land can be made anew at another size in the same world.)
    let which = Some((snap.world_epoch, snap.terrain.size));
    if shade.epoch != which {
        // Another world: nothing is shaded until its map is there.
        shade.epoch = which;
        (shade.far, shade.far_n) = (Arc::default(), 0);
        shade.sending.clear();
        start_far(shade, snap, light, now);
        return;
    }
    if let Some(rx) = &shade.coming {
        let got = rx.lock().map_or(Err(TryRecvError::Disconnected), |rx| rx.try_recv());
        match got {
            Ok(far) => {
                shade.coming = None;
                debug_assert!(far.n == far_size(snap.terrain.size).0);
                (shade.far, shade.took) = (far.texels, far.took);
                shade.sending.queue(far.news);
            }
            Err(TryRecvError::Disconnected) => shade.coming = None,
            Err(TryRecvError::Empty) => {}
        }
        return;
    }
    if !shade.sending.is_empty() {
        return;
    }
    let since = now - shade.drawn_at;
    if since * FAR_CORE < shade.took {
        return;
    }
    // (Less than a texel, for the shadow of a tall crown.)
    let turned = light.distance(shade.light) > 0.03;
    let toppling = snap.trees.iter().any(|t| t.fallen > 0.0 && t.fallen < 5.0);
    if !(since > 0.12 && toppling || since > 0.25 && turned || since > 1.0) {
        return;
    }
    // Bushes far away can wait: near the camera the near map has them.
    if !toppling && !turned && since < GROWN_EVERY && look_of(snap) == shade.look {
        return;
    }
    start_far(shade, snap, light, now);
}

fn start_far(shade: &mut Shade, snap: &Arc<Snapshot>, light: Vec3, now: f64) {
    (shade.look, shade.light, shade.drawn_at) = (look_of(snap), light, now);
    let (tx, rx) = channel();
    let (from, was) = (snap.clone(), shade.far.clone());
    std::thread::spawn(move || {
        let _ = tx.send(draw_far(&from, light, &was));
    });
    shade.coming = Some(Mutex::new(rx));
}

/// Draws what doesn't move by itself into the near map: bushes, trunks and meat.
fn draw_still(map: &mut Map, snap: &Snapshot) {
    map.left.fill(1.0);
    let t = &snap.terrain;
    let (low, high) = (map.low, map.low + map.n as f32 / map.fine);
    let near = |p: Vec3, by: f32| p.x > low.x - by && p.z > low.y - by && p.x < high.x + by && p.z < high.y + by;
    plant_balls(snap, |p| near(p, 1.5), |b| {
        map.draw(&b);
    });
    for tree in snap.trees.iter().filter(|t| near(Vec3::from_array(t.pos), t.height)) {
        tree_balls(tree, t, snap.tick, |_| {}, |b| {
            map.draw(&b);
        });
    }
    for m in snap.meat.iter().filter(|m| near(Vec3::from_array(m.pos), 2.0)) {
        // As big as sync.rs draws it (`meat_transform`).
        let size = (0.35 + (m.energy / 40.0).sqrt() * 0.5).clamp(0.3, 1.4);
        let mut p = Vec3::from_array(m.pos);
        let floor = t.height_at(p.x, p.z);
        if (p.y - floor).abs() < 0.25 {
            p.y = floor;
        }
        map.draw(&Ball::new(p + Vec3::Y * 0.15 * size, 0.38 * size, LOW, t));
    }
}

/// Draws creatures and stones into the near map, where sync.rs draws them, and tells where.
fn draw_moving(map: &mut Map, snap: &Snapshot, playback: &Playback) -> Vec<Part> {
    let t = &snap.terrain;
    let mut parts = Vec::new();
    // (Looked at before anything is worked out: most of the world is outside the map.)
    let (low, high) = (map.low - 2.0, map.low + map.n as f32 / map.fine + 2.0);
    let near = |p: [f32; 3]| p[0] > low.x && p[2] > low.y && p[0] < high.x && p[2] < high.y;
    let mut draw = |p: Vec3, radius: f32| parts.extend(map.draw(&Ball::new(p, radius, LOW, t)));
    for o in snap.obstacles.iter().filter(|o| near(o.pos)) {
        let radius = match o.shape {
            ObstacleShape::Box { half } => half[0].max(half[2]) * 1.1,
            ObstacleShape::Ball { radius } => radius,
        };
        let drawn = o.dynamic.then(|| playback.stone(o.id)).flatten();
        draw(drawn.map_or(Vec3::from_array(o.pos), |s| s.0), radius);
    }
    for c in snap.creatures.iter().filter(|c| c.parts.first().is_some_and(|p| near(p.pos))) {
        let poses = playback.creature(c.id, c.parts.len());
        for (k, p) in c.parts.iter().enumerate() {
            let at = poses.map_or_else(|| (Vec3::from_array(p.pos), Quat::from_array(p.rot)), |b| b.part(k));
            part_balls(p.shape, at, &mut draw);
        }
    }
    parts
}

/// A part of a body: a long one is a row of balls. `draw` gets each one's middle and size.
fn part_balls(shape: PartShape, (pos, rot): Pose, mut draw: impl FnMut(Vec3, f32)) {
    let (way, half, radius) = match shape {
        PartShape::Capsule { half_height, radius } => (Vec3::Y, half_height, radius),
        PartShape::Box { half } => {
            let long = (0..3).max_by(|&a, &b| half[a].total_cmp(&half[b])).unwrap_or(0);
            let thick = (half[0] * half[1] * half[2] / half[long]).sqrt();
            (Vec3::AXES[long], (half[long] - thick).max(0.0), thick)
        }
    };
    let count = ((half / (1.3 * radius).max(1e-3)).ceil() as usize + 1).min(4);
    for i in 0..count {
        let s = if count == 1 { 0.0 } else { 2.0 * i as f32 / (count - 1) as f32 - 1.0 };
        draw(pos + rot * way * (half * s), radius * 1.1);
    }
}

/// Draws the bodies of the dead, which only sync.rs still has, and adds where to `parts`. Their
/// shade goes as they sink into the ground.
fn draw_dead<'a>(map: &mut Map, ground: &Terrain, dead: impl Iterator<Item = (&'a Transform, &'a Lying)>, parts: &mut Vec<Part>) {
    for (tf, lying) in dead {
        part_balls(lying.0, (tf.translation, tf.rotation), |p, radius| {
            let radius = radius * tf.scale.x;
            let out = ((p.y - ground.height_at(p.x, p.z)) / radius.max(1e-3) + 1.0).clamp(0.0, 1.0);
            parts.extend(map.draw(&Ball::new(p, radius, LOW * out, ground)));
        });
    }
}

/// The runs of true, as `[start, end)`.
fn runs(rows: &[bool]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (i, _) in rows.iter().enumerate().filter(|r| *r.1) {
        match out.last_mut() {
            Some(r) if r.1 == i => r.1 += 1,
            _ => out.push((i, i + 1)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use evolve_sim::params::SimParams;
    use evolve_sim::sim::Sim;

    fn world() -> Snapshot {
        let sim = Sim::new(SimParams { seed: 2, ..Default::default() });
        let mut snap = Snapshot { terrain: Arc::new(sim.terrain), params: sim.params, world_epoch: 1, ..Default::default() };
        let y = snap.terrain.height_at(12.0, 30.0);
        snap.trees = (0..3).map(|id| TreeView { id, pos: [12.0 + 9.0 * id as f32, y, 30.0], height: 10.0, fallen: 0.0 }).collect();
        snap
    }

    #[test]
    fn a_ball_is_darkest_underneath_and_fainter_from_higher_up() {
        let ball = |up| Ball { at: Vec2::ZERO, radius: 0.3, up, dense: 1.0 };
        for up in [0.3, 1.0, 3.0] {
            let b = ball(up);
            let around: Vec<f32> = (0..20).map(|k| b.hides((k as f32 * 0.05 * b.reach()).powi(2))).collect();
            assert!(around.windows(2).all(|w| w[1] <= w[0]), "{around:?}");
            assert!(b.hides(b.reach().powi(2)) == 0.0 && b.hides(0.0) <= 1.0);
        }
        assert!(ball(0.3).hides(0.0) > 0.9 && ball(1.0).hides(0.0) < 0.1 && ball(3.0).faint());
    }

    /// Dark by a tree and under it, open far from any, and gone with the tree.
    #[test]
    fn trees_darken_the_ground_until_they_are_gone() {
        let mut snap = world();
        let at = |far: &Far, x: f32, z: f32| {
            let k = |v: f32| ((v + snap_half()) * far_size(snap_half() * 2.0).1) as usize;
            far.texels[k(z) * far.n + k(x)].to_ne_bytes()
        };
        fn snap_half() -> f32 {
            SimParams::default().world_size * 0.5
        }
        let light = Vec3::new(0.6, 0.6, 0.0).normalize();
        let far = draw_far(&snap, light, &[]);
        let [crown, trunk, _, _] = at(&far, 12.0, 30.0);
        assert!(crown > 60 && trunk > 100, "{crown} {trunk}");
        assert_eq!(at(&far, -40.0, -40.0), [0; 4]);
        // Its shadow falls away from the light.
        assert!((0..12).any(|k| at(&far, 12.0 - k as f32, 30.0)[2] > 120));
        assert!(at(&far, 12.0 + 26.0, 30.0)[2] < 20);
        for t in &mut snap.trees {
            t.fallen = FALLEN_FOR;
        }
        let bare = draw_far(&snap, light, &far.texels);
        assert!(bare.texels.iter().all(|t| *t == 0));
        // Sent over the one before, what's new in it leaves just that.
        let mut sent: Vec<u32> = far.texels.to_vec();
        let mut up = Uploads::default();
        assert!(bare.news.iter().map(|p| p.values.len()).sum::<usize>() < sent.len() / 2, "all of it is sent");
        up.queue(bare.news);
        while !up.is_empty() {
            up.send(FAR_SHARE, |at, bytes| bytemuck::cast_slice_mut::<u32, u8>(&mut sent)[at as usize..][..bytes.len()].copy_from_slice(bytes));
        }
        assert!(sent == *bare.texels);
    }

    /// Something that moves leaves nothing behind in the near map.
    #[test]
    fn what_moves_on_leaves_no_shade() {
        let mut snap = world();
        let mut still = Map::new(NEAR, Vec2::new(-20.0, 0.0), NEAR_FINE);
        draw_still(&mut still, &snap);
        assert!(still.left.iter().any(|l| *l < 0.5), "the trunks show");
        let mut all = still.clone();
        let y = snap.terrain.height_at(0.0, 20.0);
        snap.obstacles = vec![evolve_sim::snapshot::ObstacleView { id: 1, pos: [0.0, y + 0.3, 20.0], rot: [0.0, 0.0, 0.0, 1.0], shape: ObstacleShape::Ball { radius: 0.4 }, dynamic: true }];
        let parts = draw_moving(&mut all, &snap, &Playback::default());
        let changed = |i: usize, j: usize| all.left[i * NEAR + j] != still.left[i * NEAR + j];
        let inside = |i: usize, j: usize| parts.iter().any(|p| (p[0]..p[1]).contains(&i) && (p[2]..p[3]).contains(&j));
        assert!((0..NEAR).flat_map(|i| (0..NEAR).map(move |j| (i, j))).all(|(i, j)| !changed(i, j) || inside(i, j)));
        assert!((0..NEAR * NEAR).any(|k| all.left[k] < 0.4 * still.left[k]));
        // A body is dark underneath while it lies there, and leaves nothing once it has sunk.
        let limb = Lying(PartShape::Capsule { half_height: 0.4, radius: 0.2 });
        let shade_at = |up: f32| {
            let (mut map, mut parts) = (still.clone(), Vec::new());
            let lies = Transform::from_xyz(0.0, y + up, 20.0).with_rotation(Quat::from_rotation_x(1.57));
            draw_dead(&mut map, &snap.terrain, [(&lies, &limb)].into_iter(), &mut parts);
            (0..NEAR * NEAR).map(|k| still.left[k] - map.left[k]).fold(0.0, f32::max)
        };
        assert!(shade_at(0.2) > 0.4 && shade_at(-1.0) < 0.01, "{} {}", shade_at(0.2), shade_at(-1.0));
    }

    /// What drawing the maps costs on a big world. Run by hand:
    /// `cargo test --release -p evolve shade_costs -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn shade_costs() {
        let mut snap = world();
        let across = 490.0;
        snap.terrain = Arc::new(Terrain { size: across, ..(*snap.terrain).clone() });
        let spot = |k: usize| (Vec2::new((k as f32 * 0.618_034).fract(), (k as f32 * 0.754_878).fract()) - 0.5) * across * 0.9;
        let at = |k: usize| [spot(k).x, snap.terrain.height_at(spot(k).x, spot(k).y), spot(k).y];
        let trees = (0..400).map(|k| TreeView { id: k as u64, pos: at(k), height: 10.0, fallen: 0.0 }).collect();
        let plants = (0..12_000).map(|k| evolve_sim::snapshot::FoodView { id: k as u64, pos: at(k), energy: 5.0, kind: PlantKind::Grass }).collect();
        (snap.trees, snap.plants) = (trees, plants);
        let far = draw_far(&snap, Vec3::new(0.5, 0.7, 0.2).normalize(), &[]);
        let again = draw_far(&snap, Vec3::new(0.5, 0.7, 0.23).normalize(), &far.texels);
        let sent: usize = again.news.iter().map(|p| p.values.len() * 4).sum();
        println!("far map, {} a side: {:.0} ms, {:.0} ms; {} KB of it new when the sun has moved", far.n, far.took * 1e3, again.took * 1e3, sent >> 10);
        let mut still = Map::new(NEAR, Vec2::splat(-32.0), NEAR_FINE);
        let began = Instant::now();
        draw_still(&mut still, &snap);
        println!("near map: {:.2} ms", began.elapsed().as_secs_f64() * 1e3);
        let began = Instant::now();
        println!("looks {} {}: {:.3} ms", look_of(&snap), near_look(&snap, still.low), began.elapsed().as_secs_f64() * 1e3);
    }

    #[test]
    fn runs_of_rows() {
        assert_eq!(runs(&[false, true, true, false, true]), vec![(1, 3), (4, 5)]);
    }
}
