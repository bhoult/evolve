//! Plays the simulation back at an even pace. Snapshots come when the simulation has them, not
//! when the monitor wants one: at 1x a frame may find two steps of the world waiting, or none, and
//! a slow world's steps take anything from a twentieth to a third of a second. Drawn as they come,
//! creatures stutter. So the last few moments are kept, and what moves is drawn a little in the
//! past (the longest wait for a snapshot lately), at a time that runs on smoothly, between the
//! moments before and after it.
//!
//! Only where things were is kept, never the snapshots: one of a big world holds on to hundreds of
//! megabytes of ground.

use std::collections::VecDeque;

use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use evolve_sim::Snapshot;

use crate::Snap;

pub type Pose = (Vec3, Quat);

/// Moments kept at most: far more than the lag needs, except while nobody draws.
const MOMENTS: usize = 24;

/// Where everything that moves was, at one time of the world.
#[derive(Default, PartialEq)]
struct Moment {
    time: f64,
    poses: Vec<Pose>,
    /// Which of the poses are each creature's parts: from, and how many.
    creatures: HashMap<u64, (u32, u32)>,
    stones: HashMap<u64, Pose>,
}

impl Moment {
    /// Takes down where things are, reusing what this moment held before.
    fn fill(&mut self, snap: &Snapshot) {
        self.time = snap.time;
        self.poses.clear();
        self.creatures.clear();
        self.stones.clear();
        for c in &snap.creatures {
            self.creatures.insert(c.id, (self.poses.len() as u32, c.parts.len() as u32));
            self.poses.extend(c.parts.iter().map(|p| (Vec3::from_array(p.pos), Quat::from_array(p.rot))));
        }
        for o in snap.obstacles.iter().filter(|o| o.dynamic) {
            self.stones.insert(o.id, (Vec3::from_array(o.pos), Quat::from_array(o.rot)));
        }
    }

    fn creature(&self, id: u64) -> Option<&[Pose]> {
        let &(from, n) = self.creatures.get(&id)?;
        self.poses.get(from as usize..(from + n) as usize)
    }
}

/// The time of the world to draw, run on smoothly from frame to frame.
#[derive(Default)]
struct Clock {
    /// The world's time drawn.
    at: f64,
    /// When the last moments came: (this app's clock, the world's), oldest first.
    came: VecDeque<(f64, f64)>,
    /// How fast the world goes, in its seconds a second of ours.
    rate: f64,
    /// The longest wait for a moment lately, s.
    wait: f64,
}

impl Clock {
    /// How far back the pace is judged from, s, and how quickly a long wait is forgotten.
    const WINDOW: f64 = 0.7;
    const FORGET: f64 = 1.5;
    /// The longest it draws behind, s.
    const MOST: f64 = 0.4;
    /// How quickly it closes on where it should be, 1/s.
    const CLOSE: f64 = 3.0;

    fn start(&mut self, now: f64, time: f64) {
        *self = Self { at: time, rate: self.rate, ..default() };
        self.came.push_back((now, time));
    }

    /// A new moment of the world came.
    fn arrive(&mut self, now: f64, time: f64) {
        if let Some(&(before, _)) = self.came.back() {
            let gap = (now - before).max(0.0);
            if gap > Self::WINDOW && gap > 4.0 * self.wait.max(0.05) {
                // The world stood still a while (a big one does while it's saved): what came before
                // says nothing about the pace. (Counted in, creatures crawled, then leapt.)
                self.came.clear();
            } else {
                self.wait = (self.wait * (-gap / Self::FORGET).exp()).max(gap.min(Self::MOST));
            }
        }
        self.came.push_back((now, time));
        while self.came.len() > 3 && now - self.came[1].0 > Self::WINDOW {
            self.came.pop_front();
        }
        let (first, last) = (self.came[0], (now, time));
        if last.0 - first.0 > 0.02 {
            let rate = (last.1 - first.1) / (last.0 - first.0);
            // The first moments after a stop say little about the pace.
            let sure = ((last.0 - first.0) / 0.25).min(1.0);
            self.rate += (rate - self.rate) * sure;
        }
    }

    /// The world stands still (paused): what comes next says nothing about the pace till then.
    fn stop(&mut self, now: f64) {
        if let Some(last) = self.came.back().copied() {
            self.came.clear();
            self.came.push_back((now, last.1));
        }
        self.wait = self.wait.min(0.05);
    }

    /// Runs on by a frame of `dt` s: never back, and never past the latest moment.
    fn step(&mut self, now: f64, dt: f64, paused: bool) {
        let Some(&(came, latest)) = self.came.back() else { return };
        let pace = self.rate.max(0.02);
        let want = if paused {
            latest
        } else {
            // Where the world must have got to by now, less the wait and a frame.
            latest + pace * ((now - came).min(self.wait) - self.wait * 1.1 - dt)
        };
        let off = want - self.at;
        if off > pace * 1.5 {
            // Far behind (the window was hidden, the pace just dropped): straight there.
            self.at = want;
        }
        let speed = (pace + (want - self.at) * Self::CLOSE).clamp(0.0, pace * 2.5);
        self.at = (self.at + speed * dt).min(latest);
    }
}

#[derive(Resource, Default)]
pub struct Playback {
    epoch: u64,
    moments: VecDeque<Moment>,
    /// Moments done with, kept for their buffers.
    spare: Vec<Moment>,
    clock: Clock,
    /// The moments just before and after the time drawn, and how far it is between them.
    pair: (usize, usize),
    between: f32,
    /// Whether anything can have moved since the last frame.
    pub moved: bool,
    /// Seconds for what creatures do of themselves, like blinking: ours, but no faster than the
    /// world goes, and standing still with it.
    pub life: f64,
}

/// Where the parts of a creature are drawn, between two moments.
#[derive(Clone, Copy)]
pub struct Poses<'a> {
    from: &'a [Pose],
    to: &'a [Pose],
    between: f32,
    /// Seconds of the world between the two (0: only one is known).
    apart: f32,
}

impl Poses<'_> {
    pub fn part(&self, k: usize) -> Pose {
        blend(self.from[k], self.to[k], self.between)
    }

    /// How fast a part goes, m/s, and turns, rad/s, in the world's own time.
    pub fn motion(&self, k: usize) -> (Vec3, Vec3) {
        if self.apart < 1e-4 {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        let ((p, q), (p2, q2)) = (self.from[k], self.to[k]);
        let turn = q2 * q.inverse();
        let turn = if turn.w < 0.0 { -turn } else { turn };
        ((p2 - p) / self.apart, turn.to_scaled_axis() / self.apart)
    }
}

fn blend(a: Pose, b: Pose, u: f32) -> Pose {
    (a.0.lerp(b.0, u), a.1.slerp(b.1, u))
}

impl Playback {
    /// Where a creature of `parts` parts is drawn. None if no moment kept has it as it is now.
    pub fn creature(&self, id: u64, parts: usize) -> Option<Poses<'_>> {
        let of = |k: usize| self.moments.get(k)?.creature(id).filter(|p| p.len() == parts);
        let (a, b) = self.pair;
        let (from, to) = (of(a), of(b));
        let apart = (self.moments.get(b)?.time - self.moments.get(a)?.time) as f32;
        match (from, to) {
            (Some(from), Some(to)) => Some(Poses { from, to, between: self.between, apart }),
            (Some(one), None) | (None, Some(one)) => Some(Poses { from: one, to: one, between: 0.0, apart: 0.0 }),
            // Newer than the time drawn: it waits where it will appear.
            (None, None) => (b + 1..self.moments.len()).find_map(of).map(|one| Poses { from: one, to: one, between: 0.0, apart: 0.0 }),
        }
    }

    /// Where a creature's torso is.
    pub fn torso(&self, id: u64) -> Option<Vec3> {
        let n = self.moments.get(self.pair.1)?.creatures.get(&id)?.1;
        Some(self.creature(id, n as usize)?.part(0).0)
    }

    /// Where a loose stone is drawn.
    pub fn stone(&self, id: u64) -> Option<Pose> {
        let of = |k: usize| self.moments.get(k)?.stones.get(&id).copied();
        let (a, b) = self.pair;
        match (of(a), of(b)) {
            (Some(from), Some(to)) => Some(blend(from, to, self.between)),
            (one, other) => one.or(other),
        }
    }

    /// The world's time drawn.
    pub fn time(&self) -> f64 {
        self.clock.at
    }

    fn take(&mut self, snap: &Snapshot, now: f64) {
        let fresh = snap.world_epoch != self.epoch || self.moments.back().is_some_and(|m| snap.time < m.time);
        if fresh {
            self.epoch = snap.world_epoch;
            self.spare.extend(self.moments.drain(..));
        }
        if self.moments.back().is_some_and(|m| m.time == snap.time) {
            // The same moment again, but for what was put in, taken out or moved while it's paused.
            let mut m = self.spare.pop().unwrap_or_default();
            m.fill(snap);
            if let Some(last) = self.moments.back_mut() {
                std::mem::swap(last, &mut m);
                self.moved |= *last != m;
            }
            self.spare.push(m);
            return;
        }
        let mut m = self.spare.pop().unwrap_or_default();
        m.fill(snap);
        self.moments.push_back(m);
        if self.moments.len() == 1 {
            self.clock.start(now, snap.time);
        } else {
            self.clock.arrive(now, snap.time);
        }
        self.moved = true;
    }

    fn step(&mut self, now: f64, dt: f64, paused: bool) {
        if paused {
            self.clock.stop(now);
        }
        let was = self.clock.at;
        self.clock.step(now, dt, paused);
        if self.moments.len() > MOMENTS {
            self.clock.at = self.clock.at.max(self.moments[self.moments.len() - MOMENTS].time);
        }
        self.moved |= self.clock.at != was;
        if dt > 0.0 && !paused {
            self.life += dt * ((self.clock.at - was) / dt).clamp(0.0, 1.0);
        }
        // Moments wholly in the past are done with.
        while self.moments.len() > 2 && self.moments[1].time <= self.clock.at {
            let old = self.moments.pop_front().expect("there are three");
            self.spare.push(old);
        }
        let last = self.moments.len().saturating_sub(1);
        self.pair = (0, 1.min(last));
        let (a, b) = (self.moments.front().map_or(0.0, |m| m.time), self.moments.get(self.pair.1).map_or(0.0, |m| m.time));
        self.between = if b > a { ((self.clock.at - a) / (b - a)).clamp(0.0, 1.0) as f32 } else { 1.0 };
    }
}

/// Takes in the latest snapshot and moves the time drawn on by a frame.
pub fn play(snap: Res<Snap>, time: Res<Time>, mut playback: ResMut<Playback>, mut seen: Local<usize>) {
    let _cost = crate::FrameCost::start("playback");
    let now = time.elapsed_secs_f64();
    playback.moved = false;
    let which = std::sync::Arc::as_ptr(&snap.0) as usize;
    if std::mem::replace(&mut *seen, which) != which || playback.moments.is_empty() {
        playback.take(&snap.0, now);
    }
    playback.step(now, time.delta_secs_f64(), snap.0.paused);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A world with one creature walking at 1 m/s along x.
    fn walker(time: f64) -> Snapshot {
        let mut s = Snapshot { time, ..default() };
        s.creatures.push(crate::tools::tests::creature(7, Vec3::new(time as f32, 0.0, 0.0)));
        s
    }

    /// Draws `frames` frames of 1/60 s of a world whose snapshots come at the times `came` gives
    /// (ours, the world's), and returns where the walker was drawn in each.
    fn film(frames: usize, came: &[(f64, f64)]) -> Vec<f32> {
        let mut p = Playback::default();
        let mut next = 0;
        (0..frames)
            .map(|k| {
                let now = k as f64 / 60.0;
                let mut latest = None;
                while next < came.len() && came[next].0 <= now {
                    latest = Some(came[next].1);
                    next += 1;
                }
                if let Some(t) = latest {
                    p.take(&walker(t), now);
                }
                p.step(now, 1.0 / 60.0, false);
                p.creature(7, 1).map_or(0.0, |c| c.part(0).0.x)
            })
            .collect()
    }

    /// The least and most it moved in a frame, over the frames from `from` on.
    fn strides(x: &[f32], from: usize) -> (f32, f32) {
        let d: Vec<f32> = x[from..].windows(2).map(|w| w[1] - w[0]).collect();
        (d.iter().copied().fold(f32::MAX, f32::min), d.iter().copied().fold(f32::MIN, f32::max))
    }

    #[test]
    fn a_walker_keeps_an_even_stride_however_the_steps_come() {
        // At 1x the steps due are run and published every 15 ms or so: one, two, or none at a time.
        let came: Vec<(f64, f64)> = (0..400).map(|k| k as f64 * 0.0171).map(|t| (t, (t * 60.0).floor() / 60.0)).collect();
        let x = film(300, &came);
        let (least, most) = strides(&x, 60);
        let even = 1.0 / 60.0;
        assert!(least > 0.7 * even && most < 1.3 * even, "{least} {most}");
        // And isn't left far behind.
        assert!(299.0 / 60.0 - x[299] < 0.12, "{}", x[299]);
    }

    #[test]
    fn a_slow_world_moves_slowly_not_in_jerks() {
        // Steps of 60 to 180 ms: a fifth of real time or so.
        let mut now = 0.0;
        let came: Vec<(f64, f64)> = (0..120)
            .map(|k| {
                now += [0.06, 0.09, 0.18, 0.07, 0.12][k % 5];
                (now, k as f64 / 60.0)
            })
            .collect();
        let x = film(600, &came);
        let (least, most) = strides(&x, 200);
        let mean = (x[599] - x[200]) / 399.0;
        assert!(least > 0.3 * mean && most < 2.0 * mean, "{least} {most} of {mean}");
    }

    #[test]
    fn at_eight_times_the_speed_it_runs_as_smoothly() {
        let came: Vec<(f64, f64)> = (0..400).map(|k| k as f64 * 0.0163).map(|t| (t, (t * 480.0).floor() / 60.0)).collect();
        let (least, most) = strides(&film(300, &came), 60);
        let even = 8.0 / 60.0;
        assert!(least > 0.7 * even && most < 1.3 * even, "{least} {most}");
    }

    #[test]
    fn a_pause_comes_to_rest_at_the_last_moment_and_never_goes_back() {
        let mut p = Playback::default();
        let mut x = Vec::new();
        for k in 0..180 {
            let now = k as f64 / 60.0;
            let paused = (60..120).contains(&k);
            // Paused at one second, for one second.
            let t = if k < 60 { now } else if paused { 1.0 } else { now - 1.0 };
            let mut s = walker(t);
            s.paused = paused;
            p.take(&s, now);
            p.step(now, 1.0 / 60.0, paused);
            x.push(p.creature(7, 1).unwrap().part(0).0.x);
        }
        assert!((x[119] - 1.0).abs() < 1e-3, "{}", x[119]);
        assert!(x.windows(2).all(|w| w[1] >= w[0]));
        assert!(x[179] > 1.8, "{}", x[179]);
    }

    /// A big world stops for a couple of seconds while it's saved.
    #[test]
    fn after_a_standstill_it_walks_on_at_its_own_pace() {
        for stop in [2.1, 5.0] {
            let came: Vec<(f64, f64)> = (0..400).map(|k| k as f64 / 60.0).map(|t| (if t < 2.0 { t } else { t + stop }, t)).collect();
            let back = ((2.0 + stop) * 60.0) as usize;
            let x = film(back + 120, &came);
            let (least, most) = strides(&x, back + 8);
            let even = 1.0 / 60.0;
            assert!(least > 0.7 * even && most < 1.5 * even, "{stop}: {least} {most}");
        }
    }

    /// The land can be made anew, and things moved by hand, while the world stands still.
    #[test]
    fn what_moves_while_its_paused_is_drawn_where_it_is() {
        let mut p = Playback::default();
        let mut s = walker(1.0);
        s.paused = true;
        for k in 0..20 {
            if k == 10 {
                s.creatures[0].parts[0].pos[1] = 5.0;
            }
            let now = k as f64 / 60.0;
            p.moved = false;
            p.take(&s, now);
            p.step(now, 1.0 / 60.0, true);
            assert_eq!(p.moved, k == 0 || k == 10, "frame {k}");
        }
        assert_eq!(p.creature(7, 1).unwrap().part(0).0.y, 5.0);
    }

    #[test]
    fn a_newborn_waits_where_it_appears() {
        let mut p = Playback::default();
        for k in 0..30 {
            let now = k as f64 / 60.0;
            let mut s = walker(now);
            if k == 29 {
                s.creatures.push(crate::tools::tests::creature(8, Vec3::Y));
            }
            p.take(&s, now);
            p.step(now, 1.0 / 60.0, false);
        }
        assert_eq!(p.creature(8, 1).unwrap().part(0).0, Vec3::Y);
        assert!(p.creature(9, 1).is_none() && p.creature(7, 3).is_none());
        let (v, _) = p.creature(7, 1).unwrap().motion(0);
        assert!((v.x - 1.0).abs() < 1e-3, "{v}");
    }
}
