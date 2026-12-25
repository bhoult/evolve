//! Where the water on the land runs and stands, as the screen draws it, and which water joins the
//! open sea.
//!
//! The simulation works water out on a grid of points about a metre apart (`hydro::Runs`), and
//! spreads its depths over a finer ground. Drawn by those depths a stream was as wide as two cells of
//! that grid whatever ran in it, flat, and cut off along the grid's lines: slabs of glass on the
//! hillside. But the simulation knows where each point's water goes and how much of it there is. So
//! streams are drawn from that: curves from point to point, as wide as what runs in them, through the
//! lowest ground near each point, and only where water gathers in a valley (on an even slope the grid
//! sends it down in a row of parallel lines). The shaders find the nearest stretch to a pixel for
//! themselves (streams.wgsl) from three words a point.
//!
//! A new course comes every couple of seconds. Each word holds what a point was and what it is to
//! be, and the shaders go from one to the other over `EASE`; a point whose water takes another way
//! dries up on the old one before it runs on the new.
//!
//! All of it is worked out by `scene::scan` on its own thread.

use std::collections::VecDeque;
use std::sync::Arc;

use bevy::prelude::*;
use bevy::render::render_resource::{Buffer, BufferDescriptor, BufferUsages};
use bevy::render::renderer::{RenderDevice, RenderQueue};
use evolve_sim::hydro::{self, NONE, Runs};
use evolve_sim::terrain::Terrain;

use crate::upload::{self, Piece};

pub struct StreamsPlugin;

/// Seconds a stream takes from what it was to what it is. Must match streams.wgsl.
const EASE: f32 = 1.2;
/// How far a point of a stream may lie from its grid point, in cells: 31 steps from -0.4 to 0.4.
const STRAY: f32 = 0.4;
/// Hillside whose water shows as the thinnest thread, m².
const LEAST: f32 = 6.0;
/// The steepest fall told apart, m per m, in 63 steps.
const STEEPEST: f32 = 1.575;
/// Streams deeper than this have a surface of their own over the ground they're painted on, as
/// creatures float in them, m. From the one to the other it rises little by little.
const RISES: [f32; 2] = [0.12, 0.2];
/// Such a surface, across: how far from the middle of the stream each row of its points lies, in half
/// widths, and how much of its height the water may have there over the ground.
const ACROSS: [(f32, f32); 5] = [(-1.15, 0.0), (-0.75, 0.7), (0.0, 1.0), (0.75, 0.7), (1.15, 0.0)];
/// And along: rows of points to a stretch.
pub const ALONG: usize = 4;
/// The simulation sends water through a hollow though it isn't full. Out of a dip this deep it's drawn
/// all the same, m: nobody sees it climb, but they'd see the gap. From a deeper one it comes out of
/// the ground on the far side, like a spring. The bigger the stream, the odder that is: see `climbs`.
const CLIMBS: f32 = 0.4;
/// A neck of water has to be this wide to let the sea's waves in, in cells, and past a narrower one
/// they die down over so many metres, to this share.
const CALMS_OVER: f32 = 8.0;
const BEHIND_A_NECK: f32 = 0.2;
/// The depth standing for dry ground with no pond about, m.
pub const DRY: f32 = -0.25;

/// The network as it's drawn, and the ponds.
#[derive(Resource, Default)]
pub struct Streams {
    /// What `NetBuffer` holds.
    pub net: Arc<Net>,
    pub ponds: Arc<Ponds>,
    /// Env clock when it was last sent.
    since: f32,
}

/// The network on the GPU: a header and its words (streams.wgsl). Another buffer when the grid
/// changes size.
#[derive(Resource)]
pub struct NetBuffer(pub Buffer);

impl Plugin for StreamsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Streams>().add_systems(PreStartup, create);
    }
}

fn create(mut commands: Commands, device: Res<RenderDevice>, queue: Res<RenderQueue>) {
    commands.insert_resource(NetBuffer(buffer(&device, &queue, &Net::default(), 0.0)));
}

/// The header, and all the words.
fn buffer(device: &RenderDevice, queue: &RenderQueue, net: &Net, since: f32) -> Buffer {
    let buffer = device.create_buffer(&BufferDescriptor {
        label: Some("evolve streams"),
        // (Never empty, or there's nothing to bind.)
        size: 16 + net.words.len().max(1) as u64 * 12,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, &header(net, since));
    queue.write_buffer(&buffer, 16, bytemuck::cast_slice(&net.words));
    buffer
}

fn header(net: &Net, since: f32) -> [u8; 16] {
    let mut h = [0; 16];
    h[..4].copy_from_slice(&(net.res as u32).to_le_bytes());
    h[4..8].copy_from_slice(&since.to_le_bytes());
    h
}

impl Streams {
    /// Those of a world as it is, long since settled.
    pub fn of(t: &Terrain, water_level: f32) -> Self {
        Self { net: Arc::new(Net::new(t, water_level, None)), ponds: Arc::new(Ponds::new(t, water_level)), since: -EASE }
    }

    /// A buffer that holds them, for another world.
    pub fn buffer(&self, device: &RenderDevice, queue: &RenderQueue) -> NetBuffer {
        NetBuffer(buffer(device, queue, &self.net, self.since))
    }

    /// Takes over a newer network, `changed` being the words that did; how many bytes went out. In
    /// one frame, all of it: the words and the clock they go by belong together.
    pub fn show(&mut self, net: Arc<Net>, changed: &[Piece], now: f32, NetBuffer(buffer): &NetBuffer, queue: &RenderQueue) -> usize {
        self.net = net;
        if changed.is_empty() {
            return 0;
        }
        self.since = now;
        queue.write_buffer(buffer, 0, &header(&self.net, now));
        for p in changed {
            queue.write_buffer(buffer, 16 + p.at as u64 * 4, bytemuck::cast_slice(&p.values));
        }
        changed.iter().map(|p| p.values.len() * 4).sum::<usize>() + 16
    }

    /// Whether another network may be shown: what's drawn has become what it was to be. (The clock
    /// wraps now and then; it has then, too.)
    pub fn settled(&self, now: f32) -> bool {
        !(0.0..EASE + 0.1).contains(&(now - self.since))
    }
}

/// Where water runs, point by point, on the grid the simulation works it out on.
#[derive(Default)]
pub struct Net {
    pub res: usize,
    size: f32,
    /// Where each point's water is drawn running to: kept while it dries up there.
    to: Vec<u32>,
    /// Its place off the grid point (x, z), how much runs there and how steeply it falls to the next,
    /// as in the words.
    place: Vec<[u8; 2]>,
    flow: Vec<u8>,
    fall: Vec<u8>,
    /// How much of the open sea's waves the water here gets, 0 to 15; on land, the nearest water.
    open: Vec<u8>,
    /// Points something runs into: the others are where a stream begins.
    fed: Vec<bool>,
    /// Points whose stream ends on dry ground, at the bottom of a hollow.
    soaks: Vec<bool>,
    /// Three words a point, as streams.wgsl reads them.
    words: Vec<[u32; 3]>,
    /// The points water runs from.
    pub channels: Vec<u32>,
    /// The flow each point had when the surfaces of deep streams were last built from it.
    built: Vec<u8>,
    /// What it was made from.
    runs: Option<Arc<Runs>>,
    level: f32,
    /// Some stream has yet to take its new course.
    pending: bool,
}

/// A stretch of stream, from halfway to a point on to halfway to the next: a curve with its control
/// in the middle, x and z.
#[derive(Clone, Copy, Debug)]
pub struct Stretch {
    pub from: Vec2,
    pub by: Vec2,
    pub to: Vec2,
    /// Half its width at either end, m.
    pub half: [f32; 2],
    /// What flows there (m² of hillside) and how steeply it falls, at either end.
    pub flow: [f32; 2],
    pub fall: [f32; 2],
    /// How high it may stand over its bed (`rise`; flat on the ground where it springs from it or
    /// soaks away). For how high it does, see `surface`.
    pub up: [f32; 2],
}

impl Stretch {
    pub fn at(&self, t: f32) -> Vec2 {
        let u = 1.0 - t;
        self.from * (u * u) + self.by * (2.0 * u * t) + self.to * (t * t)
    }

    /// The way it runs, not normalized: metres to the whole stretch.
    pub fn way(&self, t: f32) -> Vec2 {
        (self.by - self.from) * (2.0 * (1.0 - t)) + (self.to - self.by) * (2.0 * t)
    }
}

/// How deep a stream of this flow is in its middle, m (as `hydro` has it).
pub fn stream_depth(flow: f32) -> f32 {
    (0.01 * flow.sqrt() - 0.02).clamp(0.0, 0.8)
}

/// How high the surface of a stream of this flow stands over its bed as it's drawn, m: painted on
/// the ground (0) unless it's deep. Down a steep fall it lies closer: there it runs fast and thin, and
/// so high it stood out from the hillside like an awning.
pub fn rise(flow: f32, fall: f32) -> f32 {
    let deep = stream_depth(flow);
    deep * smoothstep(RISES[0], RISES[1], deep) * (1.0 - 0.75 * smoothstep(0.2, 0.6, fall))
}

/// Half as wide as a stream of this flow is drawn, m. Must match streams.wgsl.
fn half_width(flow: f32) -> f32 {
    (0.025 * flow.sqrt()).min(0.6 + 0.005 * flow.sqrt()).min(1.0)
}

/// Half its width where it springs from the ground or soaks away: a thread, or a round end for a big
/// one, which ran out in a spike. Must match streams.wgsl.
fn tip(half: f32) -> f32 {
    half * (0.15 + 0.5 * smoothstep(0.12, 0.5, half))
}

/// Twice smoothed: water doesn't follow every dent in its bed.
fn bed(t: &Terrain, p: Vec2) -> f32 {
    let around: f32 = [Vec2::X, Vec2::NEG_X, Vec2::Y, Vec2::NEG_Y].iter().map(|&d| t.height_at(p.x + d.x * 0.2, p.y + d.y * 0.2)).sum();
    (t.height_at(p.x, p.y) * 2.0 + around) / 6.0
}

/// How high a stretch of stream stands over its bed at `along` (0 to 1), m: see `rise`, but no higher
/// than a little over its lower bank. Any higher it was a sheet of glass again.
fn stands(t: &Terrain, s: &Stretch, along: f32) -> f32 {
    let mix = |v: [f32; 2]| v[0] + (v[1] - v[0]) * along;
    let up = mix(s.up);
    if up <= 0.0 {
        return 0.0;
    }
    let (middle, side) = (s.at(along), s.way(along).normalize_or_zero().perp() * (mix(s.half) * 1.35 + 0.1));
    let bank = bed(t, drawn_at(middle + side)).min(bed(t, drawn_at(middle - side)));
    up.min((bank + 0.08 - bed(t, drawn_at(middle))).max(0.0))
}

/// The same at each row of points of the stretch's surface; none if it's painted on the ground.
pub fn surface(t: &Terrain, s: &Stretch) -> Option<[f32; ALONG + 1]> {
    if s.up[0].max(s.up[1]) < 0.02 {
        return None;
    }
    let up = std::array::from_fn(|row| stands(t, s, row as f32 / ALONG as f32));
    up.iter().any(|&up| up >= 0.02).then_some(up)
}

/// Flow in steps of 4.4%, 0 for none. Must match streams.wgsl.
fn pack_flow(flow: f32) -> u8 {
    if flow < LEAST { 0 } else { (1.0 + (flow / 4.0).log2() * 16.0).round().clamp(1.0, 255.0) as u8 }
}

fn unpack_flow(q: u8) -> f32 {
    if q == 0 { 0.0 } else { 4.0 * ((q as f32 - 1.0) / 16.0).exp2() }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The bit that stands for a point so many rows and columns from a cell's first corner: the 6 x 6
/// points around the cell but for the corners, row by row. 0 for any other (a stretch from a corner
/// only gets there where the next one goes on from it). Must match streams.wgsl.
fn around(i: isize, j: isize) -> u32 {
    if !(-2..=3).contains(&i) || !(-2..=3).contains(&j) {
        return 0;
    }
    match (i + 2) * 6 + j + 2 {
        0 | 5 | 30 | 35 => 0,
        p => 1 << (p - 1 - (p > 5) as isize - (p > 30) as isize),
    }
}

/// The eight neighbours, (row, column), numbered as in the words.
const TO: [(isize, isize); 8] = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)];

fn neighbours(k: usize, n: usize) -> impl Iterator<Item = usize> {
    let (i, j) = ((k / n) as isize, (k % n) as isize);
    TO.iter().filter_map(move |&(di, dj)| {
        let (ii, jj) = (i + di, j + dj);
        (ii >= 0 && jj >= 0 && ii < n as isize && jj < n as isize).then_some(ii as usize * n + jj as usize)
    })
}

/// The ground at the points of a grid of `n` a side.
fn heights_on(t: &Terrain, n: usize) -> Vec<f32> {
    use rayon::prelude::*;
    if n == t.res {
        return t.heights.to_vec();
    }
    let step = t.size / (n - 1) as f32;
    let at = |k: usize| k as f32 * step - t.half();
    (0..n * n).into_par_iter().map(|k| t.sample(&t.heights, at(k % n), at(k / n)).0).collect()
}

impl Net {
    /// The network of `t`, coming after `was` (if that's the same world).
    pub fn new(t: &Terrain, water_level: f32, was: Option<&Net>) -> Net {
        let n = hydro::grid_res(t);
        let was = was.filter(|w| w.res == n && w.size == t.size);
        let h = heights_on(t, n);
        let runs = t.runs.clone().filter(|r| r.res == n);
        let count = n * n;
        let mut net = Net { res: n, size: t.size, level: water_level, to: vec![NONE; count], ..default() };
        let (mut flow, mut fall) = (vec![0u8; count], vec![0u8; count]);
        if let Some(runs) = &runs {
            let gathers = gathers(runs, &h, water_level);
            let area = (t.size / (n - 1) as f32).powi(2);
            // The top of the water, or the ground.
            let top = |k: usize| if runs.level[k] > f32::MIN { runs.level[k] } else { h[k].max(water_level) };
            let stops = stops(runs, &h, &top);
            for k in 0..count {
                let r = runs.receiver[k];
                if h[k] <= water_level || r == NONE || stops[k] {
                    continue;
                }
                let (r, (gathers, uphill)) = (r as usize, gathers[k]);
                // (What a spring adds runs down whatever slope it's on.)
                let sprung = runs.flow[k] - runs.rain * uphill * area > 30.0;
                flow[k] = pack_flow(runs.flow[k] * if sprung { 1.0 } else { gathers });
                net.to[k] = runs.receiver[k];
                let diagonal = r / n != k / n && r % n != k % n;
                let far = area.sqrt() * if diagonal { std::f32::consts::SQRT_2 } else { 1.0 };
                fall[k] = (((top(k) - top(r)) / far / STEEPEST).clamp(0.0, 1.0) * 63.0).round() as u8;
            }
        }
        net.runs = runs;
        // What's drawn dries up where it runs before it runs another way.
        if let Some(was) = was {
            for k in 0..count {
                if was.flow[k] > 0 && was.to[k] != net.to[k] {
                    net.pending |= flow[k] > 0;
                    (net.to[k], flow[k], fall[k]) = (was.to[k], 0, was.fall[k]);
                }
            }
        }
        let drawn = |k: usize| flow[k] > 0 || was.is_some_and(|w| w.flow[k] > 0);
        net.fed = vec![false; count];
        net.soaks = vec![false; count];
        for k in (0..count).filter(|&k| drawn(k)) {
            let to = net.to[k] as usize;
            net.fed[to] = true;
            let pond = net.runs.as_ref().is_some_and(|r| r.level[to] > f32::MIN);
            net.soaks[k] = flow[k] > 0 && !drawn(to) && h[to] > water_level && !pond;
        }
        net.place = places(t, n, was, &drawn);
        net.open = openness(&h, n, t.size, water_level);
        (net.flow, net.fall) = (flow, fall);
        net.channels = (0..count as u32).filter(|&k| net.flow[k as usize] > 0).collect();
        net.built = was.map_or_else(|| net.flow.clone(), |w| w.built.clone());
        net.words = net.pack(was);
        net
    }

    /// Whether the network of `t` would be another than this.
    pub fn outdated(&self, t: &Terrain, water_level: f32) -> bool {
        let same = match (&self.runs, t.runs.as_ref().filter(|r| r.res == hydro::grid_res(t))) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (a, b) => a.is_none() && b.is_none(),
        };
        !same || self.pending || self.level != water_level
    }

    /// The words, as streams.wgsl reads them: what each point was, and what it's to be.
    fn pack(&self, was: Option<&Net>) -> Vec<[u32; 3]> {
        let old = was.unwrap_or(self);
        let near = self.near(old);
        (0..self.res * self.res)
            .map(|k| {
                let place = |net: &Net| net.place[k][0] as u32 | (net.place[k][1] as u32) << 5;
                // (Where nothing runs or ran it doesn't matter, and needn't be sent.)
                let runs = self.flow[k] > 0 || old.flow[k] > 0;
                let way = TO.iter().position(|&(di, dj)| runs && k as isize + di * self.res as isize + dj == self.to[k] as isize);
                let first = way.unwrap_or(0) as u32
                    | (!self.fed[k] as u32) << 3
                    | (self.soaks[k] as u32) << 4
                    | (self.open[k] as u32) << 5
                    | place(old) << 9
                    | place(self) << 19;
                // (A point that starts to run has its place from the start.)
                let first = if old.flow[k] == 0 { first & !(0x3ff << 9) | place(self) << 9 } else { first };
                let second = old.flow[k] as u32
                    | (self.flow[k] as u32) << 8
                    | (old.fall[k] as u32) << 16
                    | (self.fall[k] as u32) << 22
                    | (old.open[k] as u32) << 28;
                [first, second, near[k]]
            })
            .collect()
    }

    /// The words that differ from those of `was`, to send.
    pub fn changed(&self, was: &Net) -> Vec<Piece> {
        let (a, b): (&[u32], &[u32]) = (bytemuck::cast_slice(&was.words), bytemuck::cast_slice(&self.words));
        let runs = upload::changed_runs(b.len(), upload::WRITE_COST / 4, |s, e| a[s..e] == b[s..e], |k| a[k] != b[k]);
        upload::pieces(&runs, |k| b[k])
    }

    fn cell(&self) -> f32 {
        self.size / (self.res - 1) as f32
    }

    /// Where a point of the network lies.
    fn at(&self, k: usize) -> Vec2 {
        let off = |v: u8| (v as f32 / 31.0 - 0.5) * 2.0 * STRAY;
        let [x, z] = self.place[k];
        Vec2::new((k % self.res) as f32 + off(x), (k / self.res) as f32 + off(z)) * self.cell() - self.size * 0.5
    }

    /// The stretch of stream that begins with point `k`'s water. Where it's drawn a little aside: see
    /// `bend`.
    pub fn stretch(&self, k: u32) -> Option<Stretch> {
        let k = k as usize;
        let (q, b) = (*self.flow.get(k)?, *self.to.get(k)?);
        if q == 0 || b == NONE {
            return None;
        }
        let b = b as usize;
        let on = self.flow[b] > 0 && self.to[b] != NONE;
        let (pa, pb) = (self.at(k), self.at(b));
        let pd = if on { self.at(self.to[b] as usize) } else { pb };
        let fa = unpack_flow(q);
        let fb = if on { unpack_flow(self.flow[b]).max(fa) } else { fa };
        let fall = |k: usize| self.fall[k] as f32 / 63.0 * STEEPEST;
        let fall = [fall(k), if on { fall(b) } else { fall(k) }];
        Some(Stretch {
            from: if self.fed[k] { (pa + pb) * 0.5 } else { pa },
            by: pb,
            to: (pb + pd) * 0.5,
            half: [
                if self.fed[k] { half_width(fa) } else { tip(half_width(fa)) },
                if self.soaks[k] { tip(half_width(fb)) } else { half_width(fb) },
            ],
            flow: [fa, fb],
            fall,
            up: [if self.fed[k] { rise(fa, fall[0]) } else { 0.0 }, if self.soaks[k] { 0.0 } else { rise(fb, fall[1]) }],
        })
    }

    /// The point `k`'s water runs to, if it runs on from there.
    pub fn next(&self, k: u32) -> Option<u32> {
        let b = *self.to.get(k as usize)?;
        (b != NONE && self.flow[b as usize] > 0).then_some(b)
    }

    /// For each cell (by its first corner), the stretches that or whose banks come into it, as they
    /// were or are to be: a bit each for the points they begin at, see `around`. A shader looks at
    /// those and no others, and in most cells there are none.
    fn near(&self, old: &Net) -> Vec<u32> {
        let (n, cell) = (self.res, self.cell());
        let mut near = vec![0u32; n * n];
        for net in [old, self] {
            for &k in &net.channels {
                let Some(s) = net.stretch(k) else { continue };
                let (ki, kj) = ((k as usize / n) as isize, (k as usize % n) as isize);
                // Its bank, and how far it may be drawn aside (`bend`).
                let reach = (s.half[1] * 1.45 + 0.15 + 0.28) / cell;
                for step in 0..=8 {
                    let p = (s.at(step as f32 / 8.0) + self.size * 0.5) / cell;
                    let (lo, hi) = ((p - reach).floor().max(Vec2::ZERO), (p + reach).floor().min(Vec2::splat(n as f32 - 2.0)));
                    for i in lo.y as usize..=hi.y.max(0.0) as usize {
                        for j in lo.x as usize..=hi.x.max(0.0) as usize {
                            let c = Vec2::new(j as f32, i as f32);
                            if p.distance_squared(p.clamp(c, c + 1.0)) < reach * reach {
                                near[i * n + j] |= around(ki - i as isize, kj - j as isize);
                            }
                        }
                    }
                }
            }
        }
        near
    }

    /// How much of the open sea's waves the water at a spot gets, 0 to 1.
    pub fn open_at(&self, x: f32, z: f32) -> f32 {
        let n = self.res;
        let g = (Vec2::new(x, z) / self.size.max(1e-3) + 0.5) * (n.max(1) - 1) as f32;
        if n < 2 || g.min_element() < 0.0 || g.max_element() > (n - 1) as f32 {
            return 1.0;
        }
        let c = g.floor().min(Vec2::splat(n as f32 - 2.0));
        let (f, k) = (g - c, c.y as usize * n + c.x as usize);
        let v = |k: usize| self.open[k] as f32 / 15.0;
        let a = v(k) + (v(k + 1) - v(k)) * f.x;
        let b = v(k + n) + (v(k + n + 1) - v(k + n)) * f.x;
        a + (b - a) * f.y
    }

    /// Whether a stream whose water could be heard, or seen to run, comes by a spot: the simulation
    /// has water running down every slope.
    pub fn runs_by(&self, x: f32, z: f32) -> bool {
        if self.res < 2 {
            return false;
        }
        let g = (Vec2::new(x, z) + self.size * 0.5) / self.cell();
        if g.min_element() < 0.0 || g.max_element() >= (self.res - 1) as f32 {
            return false;
        }
        let k = g.y as usize * self.res + g.x as usize;
        [k, k + 1, k + self.res, k + self.res + 1].iter().any(|&k| self.flow[k] > 0)
    }

    /// The surfaces of the deep streams that lie between two corners of the map, as strips along
    /// them for `scene::lake_mesh`: `put` gets the points of each, row by row, `ACROSS` to a row.
    pub fn surfaces(&self, t: &Terrain, low: Vec2, high: Vec2, mut put: impl FnMut(&[[f32; 3]], usize)) {
        let pond = |k: u32| self.runs.as_ref().is_some_and(|r| r.level[k as usize] > f32::MIN);
        for &k in &self.channels {
            let Some(s) = self.stretch(k).filter(|s| s.by.cmpge(low).all() && s.by.cmplt(high).all()) else { continue };
            if pond(k) && pond(self.to[k as usize]) {
                continue;
            }
            let Some(up) = surface(t, &s) else { continue };
            let mut points = Vec::with_capacity((ALONG + 1) * ACROSS.len());
            for row in 0..=ALONG {
                let q = row as f32 / ALONG as f32;
                let (middle, side) = (s.at(q), s.way(q).normalize_or_zero().perp());
                let mix = |v: [f32; 2]| v[0] + (v[1] - v[0]) * q;
                // Level from bank to bank, but where the ground falls away beside it, it lies on that.
                let level = bed(t, drawn_at(middle)) + up[row];
                for (off, share) in ACROSS {
                    let p = drawn_at(middle + side * mix(s.half) * off);
                    // (Its sides end in the ground: level with it, the two flickered.)
                    let over = if share > 0.0 { up[row] * share + 0.01 } else { -0.04 };
                    points.push([p.x, (bed(t, p) + over).min(level), p.y]);
                }
            }
            put(&points, ACROSS.len());
        }
    }

    /// The deep streams whose surface is visibly another than when it was last built, as boxes (low
    /// and high corner), taken as built from now on.
    pub fn rebuilt(&mut self, was: &Net) -> Vec<(Vec2, Vec2)> {
        let deep = |q: u8| stream_depth(unpack_flow(q)) > RISES[0];
        let mut boxes = Vec::new();
        for k in 0..self.flow.len() {
            let (a, b) = (self.built[k], self.flow[k]);
            // (A step is 2% of its depth.)
            let changed = a.abs_diff(b) > 1 || was.place.get(k) != self.place.get(k) || was.to.get(k) != self.to.get(k);
            if (deep(a) || deep(b)) && changed {
                self.built[k] = b;
                let reach = self.cell() * 2.0 + 0.5;
                boxes.push((self.at(k) - reach, self.at(k) + reach));
            }
        }
        boxes
    }
}

/// How much more water comes through each point than down an even slope: 0 where the hillside above
/// it is a strip about as wide as the point, 1 where it's a few times wider, as in a valley (and all
/// the way down from there). And how many points lie uphill.
///
/// On an even slope the grid sends the water straight down every row of points, so each of them has a
/// stream's worth from some way down. Drawn, that was a comb of parallel rills.
fn gathers(runs: &Runs, h: &[f32], water_level: f32) -> Vec<(f32, f32)> {
    let n = runs.res;
    let mut longest = vec![0.0f32; h.len()];
    let mut found: Vec<(f32, f32)> = h.iter().map(|&h| (0.0, (h > water_level) as u32 as f32)).collect();
    // (Each point after all that run into it.)
    for &k in runs.order.iter().rev() {
        let (k, r) = (k as usize, runs.receiver[k as usize]);
        let (_, uphill) = found[k];
        found[k].0 = found[k].0.max(((uphill / (longest[k] + 1.0) - 1.6) / (2.6 - 1.6)).clamp(0.0, 1.0));
        if r == NONE || h[k] <= water_level {
            continue;
        }
        let r = r as usize;
        let diagonal = r / n != k / n && r % n != k % n;
        longest[r] = longest[r].max(longest[k] + if diagonal { std::f32::consts::SQRT_2 } else { 1.0 });
        found[r].1 += uphill;
        found[r].0 = found[r].0.max(found[k].0);
    }
    found
}

/// How deep a hollow a stream of this flow is still drawn out of, m: over a metre for a big one.
fn climbs(flow: f32) -> f32 {
    CLIMBS * (1.0 + 2.0 * half_width(flow))
}

/// Where a stream isn't drawn on, though the simulation sends water that way: up out of a hollow deeper
/// than it `climbs` that isn't full, from its bottom on. `top` is the height of the water at a point, or
/// of the ground.
fn stops(runs: &Runs, h: &[f32], top: &impl Fn(usize) -> f32) -> Vec<bool> {
    // How high each point's hollow is filled before it spills (the points come after those they run
    // to), and the lowest of the way out of it from there on.
    let mut rim = h.to_vec();
    let mut ahead = vec![f32::MAX; h.len()];
    let within = |rim: &[f32], k: usize| rim[k] > h[k] + 0.01;
    for &k in &runs.order {
        let (k, r) = (k as usize, runs.receiver[k as usize]);
        if r != NONE {
            let r = r as usize;
            rim[k] = rim[k].max(rim[r]);
            if within(&rim, r) && rim[r] == rim[k] {
                ahead[k] = ahead[r].min(top(r));
            }
        }
    }
    // How deep it is under that, as far as its water comes by this point, then all of it.
    let mut deep: Vec<f32> = (0..h.len()).map(|k| rim[k] - top(k)).collect();
    let same = |k: usize| {
        let r = runs.receiver[k];
        (r != NONE && within(&rim, k) && within(&rim, r as usize) && rim[r as usize] == rim[k]).then_some(r as usize)
    };
    for &k in runs.order.iter().rev() {
        if let Some(r) = same(k as usize) {
            deep[r] = deep[r].max(deep[k as usize]);
        }
    }
    for &k in &runs.order {
        if let Some(r) = same(k as usize) {
            deep[k as usize] = deep[r];
        }
    }
    (0..h.len()).map(|k| within(&rim, k) && deep[k] > climbs(runs.flow[k]) && ahead[k] > top(k) + 0.03).collect()
}

/// Where each point of a stream lies: on the lowest ground near its grid point, so that it runs in
/// its bed. It keeps to where it was unless there's clearly lower ground, or every footprint would
/// have it jump about.
fn places(t: &Terrain, n: usize, was: Option<&Net>, drawn: &(impl Fn(usize) -> bool + Sync)) -> Vec<[u8; 2]> {
    use rayon::prelude::*;
    let cell = t.size / (n - 1) as f32;
    let off = |v: u8| (v as f32 / 31.0 - 0.5) * 2.0 * STRAY;
    (0..n * n)
        .into_par_iter()
        .map(|k| {
            if !drawn(k) {
                return [16, 16];
            }
            let (x, z) = ((k % n) as f32, (k / n) as f32);
            // Down an even slope, with nothing to lead it, it winds: dead straight it was a road.
            let winds = (noise_slope(Vec2::new(x, z) * cell * 0.3) * 0.45).clamp_length_max(STRAY * 0.95);
            let cost = |[a, b]: [u8; 2]| {
                let (a, b) = (off(a), off(b));
                let ground = t.height_at((x + a) * cell - t.half(), (z + b) * cell - t.half());
                ground + 0.2 * winds.distance_squared(Vec2::new(a, b))
            };
            let mut best = ([16, 16], f32::MAX);
            for a in (1..31).step_by(5) {
                for b in (1..31).step_by(5) {
                    let c = cost([a, b]);
                    if c < best.1 {
                        best = ([a, b], c);
                    }
                }
            }
            match was {
                Some(w) if w.flow[k] > 0 && cost(w.place[k]) < best.1 + 0.03 => w.place[k],
                _ => best.0,
            }
        })
        .collect()
}

/// How much of the open sea's waves gets to each point below sea level, 0 to 15: all of it where the
/// water joins the sea past the map's edge by a way a few cells wide, less and less past a narrower
/// neck, none in a pond of its own. Land has what the nearest water has, for the beach.
fn openness(h: &[f32], n: usize, size: f32, water_level: f32) -> Vec<u8> {
    const UNKNOWN: u8 = u8::MAX;
    let low = |k: usize| h[k] <= water_level;
    let edge = |k: usize| k / n == 0 || k / n == n - 1 || k % n == 0 || k % n == n - 1;
    let wide: Vec<bool> = (0..n * n).map(|k| low(k) && neighbours(k, n).all(low)).collect();
    let mut open = vec![UNKNOWN; n * n];
    let mut found: Vec<usize> = (0..n * n).filter(|&k| edge(k) && wide[k]).collect();
    found.iter().for_each(|&k| open[k] = 15);
    let mut next = 0;
    while next < found.len() {
        for m in neighbours(found[next], n) {
            if wide[m] && open[m] == UNKNOWN {
                open[m] = 15;
                found.push(m);
            }
        }
        next += 1;
    }
    // On from there, point by point. (Every shore has a row or two of points that aren't `wide`.)
    let cell = size / (n - 1) as f32;
    let mut queue: VecDeque<(usize, u32)> = found.iter().map(|&k| (k, 0)).collect();
    while let Some((k, steps)) = queue.pop_front() {
        for m in neighbours(k, n) {
            if low(m) && open[m] == UNKNOWN {
                let past = (steps + 1).saturating_sub(2) as f32 * cell;
                open[m] = ((1.0 - past / CALMS_OVER).max(BEHIND_A_NECK) * 15.0).round() as u8;
                queue.push_back((m, steps + 1));
            }
        }
    }
    // The rest of the low water is ponds; then the land, outward from all the water.
    let mut queue: VecDeque<usize> = VecDeque::new();
    for k in (0..n * n).filter(|&k| low(k)) {
        if open[k] == UNKNOWN {
            open[k] = 0;
        }
        if !wide[k] {
            queue.push_back(k);
        }
    }
    while let Some(k) = queue.pop_front() {
        for m in neighbours(k, n) {
            if open[m] == UNKNOWN {
                open[m] = open[k];
                queue.push_back(m);
            }
        }
    }
    open.iter_mut().filter(|v| **v == UNKNOWN).for_each(|v| *v = 0);
    open
}

/// Ponds and lakes: how high their water stands, on the grid the simulation works it out on, and how
/// deep that makes it on the ground's own points. Below 0 it's how far the bank rises above the water,
/// so the waterline lies where the ground crosses it, between points too, rather than wherever the
/// points with water end.
#[derive(Default)]
pub struct Ponds {
    /// Points along a side.
    res: usize,
    /// The water's level at the points under it and at those next to them; `f32::MIN` elsewhere.
    level: Vec<f32>,
    /// Cells with such a corner (by their first).
    some: Vec<bool>,
    /// For each row or column of the ground: the cell it falls in, and how far across that it is.
    lines: Vec<(u32, f32)>,
    sea: f32,
    runs: Option<Arc<Runs>>,
}

impl Ponds {
    pub fn new(t: &Terrain, water_level: f32) -> Ponds {
        let n = hydro::grid_res(t);
        let Some(runs) = t.runs.clone().filter(|r| r.res == n && n > 1) else {
            return Ponds { sea: water_level, ..default() };
        };
        let step = t.size / (n - 1) as f32;
        let mut level = runs.level.clone();
        for (k, l) in level.iter_mut().enumerate().filter(|(_, l)| **l == f32::MIN) {
            let beside = neighbours(k, n).map(|m| runs.level[m]).filter(|&m| m > f32::MIN).fold(f32::MAX, f32::min);
            if beside < f32::MAX {
                // Where the ground is lower than that the pond runs out over it: there it ends.
                let ground = t.height_at((k % n) as f32 * step - t.half(), (k / n) as f32 * step - t.half());
                *l = if ground < beside { ground - 0.01 } else { beside };
            }
        }
        let some = (0..n * n)
            .map(|k| k / n < n - 1 && k % n < n - 1 && [k, k + 1, k + n, k + n + 1].iter().any(|&c| level[c] > f32::MIN))
            .collect();
        let lines = (0..t.res)
            .map(|i| {
                let at = i as f32 * t.cell() / step;
                let c = (at as usize).min(n - 2);
                (c as u32, (at - c as f32).clamp(0.0, 1.0))
            })
            .collect();
        Ponds { res: n, level, some, lines, sea: water_level, runs: Some(runs) }
    }

    /// Whether these are the ponds of `t`.
    pub fn of(&self, t: &Terrain, water_level: f32) -> bool {
        let n = hydro::grid_res(t);
        self.sea == water_level
            && match (&self.runs, t.runs.as_ref().filter(|r| r.res == n && n > 1)) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b) && self.lines.len() == t.res,
                (a, b) => a.is_none() && b.is_none(),
            }
    }

    /// How high the water stands at the ground's point (row, column), if there's a pond about.
    pub fn level_at(&self, i: usize, j: usize) -> Option<f32> {
        let (&(ci, fz), &(cj, fx)) = (self.lines.get(i)?, self.lines.get(j)?);
        let k = ci as usize * self.res + cj as usize;
        if !self.some[k] {
            return None;
        }
        let c = [k, k + 1, k + self.res, k + self.res + 1].map(|k| self.level[k]);
        // Beyond the points next to a pond it falls away under the ground.
        let out = c.into_iter().fold(f32::MIN, f32::max) - 0.4;
        let [a, b, c, d] = c.map(|l| if l > f32::MIN { l } else { out });
        Some((a + (b - a) * fx) * (1.0 - fz) + (c + (d - c) * fx) * fz)
    }

    /// The depth of a pond at a point of `t`, m; below 0 on its bank, `DRY` away from any and in the
    /// sea.
    pub fn depth(&self, t: &Terrain, i: usize, j: usize) -> f32 {
        let h = t.heights[i * t.res + j];
        match self.level_at(i, j) {
            Some(l) if h > self.sea => (l - h).max(DRY),
            _ => DRY,
        }
    }

    /// Whether any of the ground's points from column `a` up to `b` of row `i` has a pond about, here
    /// or in `other`, that isn't the same in both.
    pub fn differ(&self, other: &Ponds, i: usize, a: usize, b: usize) -> bool {
        let (Some((c0, c1)), Some((d0, d1))) = (self.cells(i, a, b), other.cells(i, a, b)) else {
            return self.any(i, a, b) || other.any(i, a, b);
        };
        if (self.res, c0, c1) != (other.res, d0, d1) || self.sea != other.sea {
            return self.any(i, a, b) || other.any(i, a, b);
        }
        // The corners of those cells, on this side and the next.
        [c0..c1 + 2, c0 + self.res..c1 + 2 + self.res].into_iter().any(|r| self.level[r.clone()] != other.level[r])
    }

    /// Whether any of those points has a pond about.
    pub fn any(&self, i: usize, a: usize, b: usize) -> bool {
        self.cells(i, a, b).is_some_and(|(c0, c1)| self.some[c0..=c1].iter().any(|&s| s))
    }

    /// The first and last cell those points fall in.
    fn cells(&self, i: usize, a: usize, b: usize) -> Option<(usize, usize)> {
        let row = self.lines.get(i)?.0 as usize * self.res;
        Some((row + self.lines.get(a)?.0 as usize, row + self.lines.get(b.checked_sub(1)?)?.0 as usize))
    }
}

/// How far aside a stream is drawn at a spot, m: it wanders, or it would show the eight ways the grid
/// has. (What's drawn at `p` is the network at `p + bend(p)`.) Must match streams.wgsl.
pub fn bend(p: Vec2) -> Vec2 {
    noise_slope(p * 0.75) * 0.1 + noise_slope(p * 2.3 + 3.0) * 0.035
}

/// Where a spot of the network is drawn (see `bend`).
pub fn drawn_at(q: Vec2) -> Vec2 {
    let mut p = q;
    for _ in 0..8 {
        let next = q - bend(p);
        let near = next.distance_squared(p) < 1e-5;
        p = next;
        if near {
            break;
        }
    }
    p
}

/// The slope of env.wgsl's `vnoise`.
fn noise_slope(p: Vec2) -> Vec2 {
    let hash = |x: i32, y: i32| {
        let mix = |mut h: u32| {
            h = (h ^ (h >> 16)).wrapping_mul(0x7feb_352d);
            h = (h ^ (h >> 15)).wrapping_mul(0x846c_a68b);
            h ^ (h >> 16)
        };
        mix((x as u32).wrapping_mul(1_597_334_677) ^ mix((y as u32).wrapping_add(0x9e37_79b9))) as f32 / 4_294_967_296.0
    };
    let i = p.floor();
    let f = p - i;
    let (x, y) = (i.x as i32, i.y as i32);
    let (u, du) = (f * f * (3.0 - 2.0 * f), 6.0 * f * (1.0 - f));
    let (a, b, c, d) = (hash(x, y), hash(x + 1, y), hash(x, y + 1), hash(x + 1, y + 1));
    let k = a - b - c + d;
    du * Vec2::new(b - a + k * u.y, c - a + k * u.x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use evolve_sim::SimParams;

    const SEA: f32 = 5.0;

    /// A small world after some minutes of rain.
    fn wet_world() -> (Terrain, SimParams) {
        let p = SimParams { world_size: 120.0, terrain_resolution: 121, ..SimParams::default() };
        let mut t = Terrain::generate(&p, 1);
        for _ in 0..12 {
            hydro::update(&mut t, &p, 1.0, 1.0, 30.0, None);
        }
        (t, p)
    }

    /// Land with a ground of its own, after rain on it.
    fn shaped(height: impl Fn(f32, f32) -> f32) -> Terrain {
        let (mut t, p) = wet_world();
        for k in 0..t.heights.len() {
            let (x, z) = t.point(k);
            t.heights[k] = height(x, z);
        }
        t.pooled = vec![0.0; t.heights.len()].into();
        t.water = t.pooled.clone();
        t.runs = hydro::runs_now(&t, &p, 1.0, 1.0);
        t
    }

    #[test]
    fn only_water_joined_to_the_sea_has_its_waves() {
        const N: usize = 40;
        let low = |i: usize, j: usize| {
            let sea = j < 10;
            let pond = (20..26).contains(&i) && (25..32).contains(&j);
            // A bay behind a neck one point wide.
            let bay = (6..14).contains(&i) && (14..24).contains(&j) || i == 10 && j < 24;
            sea || pond || bay
        };
        let h: Vec<f32> = (0..N * N).map(|k| if low(k / N, k % N) { SEA - 1.0 } else { SEA + 1.0 }).collect();
        let open = openness(&h, N, 39.0, SEA);
        let at = |i: usize, j: usize| open[i * N + j];
        assert_eq!((at(20, 0), at(20, 5), at(20, 9)), (15, 15, 15));
        assert_eq!((at(22, 28), at(20, 25)), (0, 0));
        // Some of it gets through the neck, dying down on the way.
        assert!(at(10, 13) > at(10, 18) && at(10, 18) >= at(10, 22) && at(10, 22) > 0, "{} {} {}", at(10, 13), at(10, 18), at(10, 22));
        // Beaches have what their water has.
        assert_eq!((at(30, 12), at(23, 33)), (15, 0));
        let net = Net { res: N, size: 39.0, open, ..default() };
        assert_eq!((net.open_at(-19.0, 0.0), net.open_at(8.5, 2.5), net.open_at(500.0, 0.0)), (1.0, 0.0, 1.0));
        assert_eq!(Net::default().open_at(3.0, 4.0), 1.0, "before there's a world");
    }

    /// Down an even slope the grid sends the water in a row of parallel lines: none of them is a
    /// stream. In a valley there's one, along its bottom.
    #[test]
    fn streams_run_in_valleys_not_down_even_slopes() {
        let t = shaped(|x, z| 30.0 - 0.15 * z + if x > 0.0 { 0.3 * (x - 30.0).abs() } else { 9.0 });
        let net = Net::new(&t, SEA, None);
        let (mut slope, mut valley) = (0, 0);
        for &k in &net.channels {
            let p = net.at(k as usize);
            // (The rim of the map is no slope.)
            if p.abs().max_element() > 50.0 {
                continue;
            }
            valley += ((p.x - 30.0).abs() < 1.5) as usize;
            slope += (p.x < -5.0) as usize;
        }
        assert!(valley > 60, "{valley} points of stream along the valley");
        assert!(slope < 5, "{slope} points of stream on an even slope");
    }

    /// The simulation sends the water on through a hollow that isn't full. It's drawn so through a dip,
    /// where nobody sees it climb out, but not up the side of a deep one.
    #[test]
    fn a_stream_runs_on_through_a_dip_and_soaks_away_in_a_hollow() {
        let through = |deep: f32| {
            let t = shaped(|x, z| 30.0 - 0.15 * z + 0.3 * x.abs() - deep * (-(x * x + (z - 10.0) * (z - 10.0)) / 8.0).exp());
            let net = Net::new(&t, SEA, None);
            let by = |z: f32| net.channels.iter().filter(|&&k| net.at(k as usize).distance(Vec2::new(0.0, z)) < 1.5).count();
            let gaps = (0..30).filter(|&z| by(z as f32 - 5.0) == 0).count();
            let ends = |v: &[bool]| net.channels.iter().filter(|&&k| v[k as usize] && net.at(k as usize).distance(Vec2::new(0.0, 10.0)) < 8.0).count();
            let springs: Vec<bool> = net.fed.iter().map(|f| !f).collect();
            (gaps, ends(&net.soaks), ends(&springs))
        };
        assert!(climbs(10.0) < 0.5 && climbs(1e4) > 1.0 && climbs(1e9) < 1.3);
        // (Hollows 31 cm and 2.6 m deep.)
        let (dip, hollow) = (through(1.0), through(3.5));
        assert_eq!((dip.0, dip.1), (0, 0), "gaps, ends and springs {dip:?}");
        assert!(hollow.0 > 0 && hollow.1 > 0, "gaps, ends and springs {hollow:?}");
    }

    /// The shader looks no further where no stream is flagged, and only at so many points around:
    /// all of every stream and its bank has to lie where it looks.
    #[test]
    fn the_shader_is_told_of_every_stream() {
        let (t, _) = wet_world();
        let net = Net::new(&t, SEA, None);
        assert!(net.channels.len() > 100, "{} points of stream", net.channels.len());
        let (n, mut seen) = (net.res as isize, 0);
        for &k in &net.channels {
            let s = net.stretch(k).expect("a stretch");
            for step in 0..=20 {
                let q = step as f32 / 20.0;
                let half = s.half[0] + (s.half[1] - s.half[0]) * q;
                for off in [-1.0, 0.0, 1.0] {
                    let p = drawn_at(s.at(q) + s.way(q).normalize_or_zero().perp() * off * (half * 1.4 + 0.12));
                    let c = ((p + net.size * 0.5) / net.cell()).floor();
                    let (i, j) = (c.y as isize, c.x as isize);
                    if i < 0 || j < 0 || i > n - 2 || j > n - 2 {
                        continue;
                    }
                    let (di, dj) = (k as isize / n - i, k as isize % n - j);
                    let bit = around(di, dj);
                    // (From a corner of the 6 x 6 points it only gets there as the next one does.)
                    let next = net.next(k).map_or(0, |b| around(b as isize / n - i, b as isize % n - j));
                    assert!(net.words[(i * n + j) as usize][2] & if bit == 0 { next } else { bit } != 0, "{k}, {di}, {dj} from {p}, isn't told of");
                    seen += 1;
                }
            }
        }
        assert!(seen > 0);
        // A bit for each point but the corners, in the order the shader counts them in.
        let bits: Vec<u32> = (-3..5).flat_map(|i| (-3..5).map(move |j| around(i, j))).filter(|&b| b != 0).collect();
        assert_eq!(bits, (0..32).map(|b| 1 << b).collect::<Vec<u32>>());
        // Few to look at in any cell.
        let some: Vec<u32> = net.words.iter().map(|w| w[2].count_ones()).filter(|&c| c > 0).collect();
        let mean = some.iter().sum::<u32>() as f32 / some.len() as f32;
        assert!(mean < 4.0, "{mean} stretches to a cell with any");
    }

    /// What's sent is what was and what is to be; nothing, if nothing changed. A stream that takes
    /// another way dries up on the old one first.
    #[test]
    fn a_stream_that_turns_dries_up_first() {
        let (mut t, _) = wet_world();
        let first = Net::new(&t, SEA, None);
        assert!(!first.outdated(&t, SEA) && first.outdated(&t, SEA + 1.0));
        let same = Net::new(&t, SEA, Some(&first));
        assert!(same.changed(&first).is_empty() && same.words == first.words);

        let mut runs = (**t.runs.as_ref().unwrap()).clone();
        let n = runs.res;
        let (k, other) = first
            .channels
            .iter()
            .filter(|&&k| first.flow[k as usize] > 60)
            .find_map(|&k| {
                let lower = |&m: &usize| t.heights[m] < t.heights[k as usize] && m as u32 != runs.receiver[k as usize] && t.heights[m] > SEA;
                neighbours(k as usize, n).find(lower).map(|m| (k as usize, m))
            })
            .expect("a stream with another way down");
        let was = runs.receiver[k];
        runs.receiver[k] = other as u32;
        t.runs = Some(Arc::new(runs));
        assert!(first.outdated(&t, SEA));
        let drying = Net::new(&t, SEA, Some(&first));
        assert_eq!((drying.to[k], drying.flow[k]), (was, 0));
        assert_eq!((drying.words[k][1] & 255, drying.words[k][1] >> 8 & 255), (first.flow[k] as u32, 0));
        assert!(drying.outdated(&t, SEA), "it's not there yet");
        let turned = Net::new(&t, SEA, Some(&drying));
        assert_eq!(turned.to[k], other as u32);
        assert!(turned.flow[k] > 0 && turned.words[k][1] & 255 == 0);
        // (Its neighbours may have gathered more or less, but nobody else turned.)
        assert!(!turned.outdated(&t, SEA));
    }

    #[test]
    fn flow_packs_to_within_a_few_percent() {
        assert_eq!((pack_flow(0.0), unpack_flow(0), pack_flow(LEAST - 0.1)), (0, 0.0, 0));
        for flow in [LEAST, 24.0, 300.0, 3000.0, 100_000.0] {
            let back = unpack_flow(pack_flow(flow));
            assert!((back / flow - 1.0).abs() < 0.03, "{flow} came back as {back}");
        }
        assert!(half_width(100.0) < half_width(900.0) && half_width(900.0) < half_width(1e5) && half_width(1e6) <= 1.0);
    }

    /// The banks of a pond lie where the ground crosses its water, and it's as deep as the simulation
    /// has it.
    #[test]
    fn ponds_are_as_deep_as_the_simulation_has_them() {
        let (t, _) = wet_world();
        let ponds = Ponds::new(&t, SEA);
        assert!(ponds.of(&t, SEA) && !ponds.of(&t, SEA + 1.0));
        let n = t.res;
        let (mut wet, mut banks) = (0, 0);
        for k in 0..n * n {
            let depth = ponds.depth(&t, k / n, k % n);
            if t.pooled[k] > 0.02 && t.heights[k] > SEA {
                assert!((depth - t.pooled[k]).abs() < 1e-3, "{depth} m, really {}", t.pooled[k]);
                wet += 1;
            } else {
                assert!(depth <= 1e-4, "{depth} m of water where there's none");
                banks += (depth > DRY) as usize;
            }
        }
        assert!(wet > 0 && banks > 0, "{wet} points under water, {banks} on banks");
        assert!((0..n).any(|i| ponds.any(i, 0, n)) && !(0..n).any(|i| ponds.differ(&ponds, i, 0, n)));
        assert!((0..n).any(|i| Ponds::default().differ(&ponds, i, 0, n)));
    }

    #[test]
    fn a_stream_is_drawn_where_the_network_is_looked_up() {
        for k in 0..400 {
            let p = Vec2::new((k % 20) as f32 * 1.37 - 14.0, (k / 20) as f32 * 1.91 - 17.0);
            assert!(bend(p).length() < 0.28);
            assert!(drawn_at(p + bend(p)).distance(p) < 0.05, "{p}: {}", drawn_at(p + bend(p)));
        }
    }

    /// Only deep streams have surfaces, as high as the simulation's water there.
    #[test]
    fn deep_streams_stand_over_their_beds() {
        assert_eq!(rise(100.0, 0.1), 0.0);
        assert!((rise(900.0, 0.1) - stream_depth(900.0)).abs() < 1e-4);
        assert!(rise(900.0, 0.8) < 0.1, "down a steep fall it lies close to the ground");
        let t = shaped(|x, z| 30.0 - 0.15 * z + 0.3 * x.abs());
        let net = Net::new(&t, SEA, None);
        let (mut strips, mut highest) = (0, 0.0f32);
        net.surfaces(&t, Vec2::splat(-60.0), Vec2::splat(60.0), |points, across| {
            assert_eq!(points.len() % across, 0);
            strips += 1;
            for p in points {
                highest = highest.max(p[1] - t.height_at(p[0], p[2]));
            }
        });
        let most = net.channels.iter().filter_map(|&k| surface(&t, &net.stretch(k).unwrap())).flatten().fold(0.0, f32::max);
        assert!(strips > 30, "{strips} strips");
        assert!(most > 0.2 && (highest - most).abs() < 0.1, "{highest} m, really {most}");
    }
}
