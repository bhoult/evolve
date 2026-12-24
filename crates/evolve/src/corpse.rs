//! How a dead creature's body goes limp. The simulation takes a creature out of the world the moment
//! it dies, often in mid-stride: left as it was, the body stood there like a statue, a limb in the
//! air. So here it falls: each part is a rod with a weight at either end, held to the part it grew
//! from, and they drop until they lie on the ground. Only for the eye, and only for the seconds the
//! body is there.

use bevy::prelude::*;
use evolve_sim::body::PartShape;

use crate::playback::Pose;

/// Seconds between two steps of it.
const STEP: f32 = 1.0 / 60.0;
/// Seconds it takes to lie still.
const SETTLES: f32 = 1.4;

struct Rod {
    /// Its two ends, now and a step ago.
    ends: [Vec3; 2],
    was: [Vec3; 2],
    long: f32,
    thick: f32,
    /// How it lay when the creature died, and which way it pointed.
    rot: Quat,
    way: Vec3,
}

/// What holds a part to the one it grew from: how far along each (0..1) and how far apart those
/// spots are.
struct Joint {
    parts: [usize; 2],
    along: [f32; 2],
    apart: f32,
}

pub struct Corpse {
    rods: Vec<Rod>,
    joints: Vec<Joint>,
    /// Seconds run, and owed.
    age: f32,
    owed: f32,
}

/// How far along two segments (0..1) their nearest points are, and how far apart.
fn nearest(a: [Vec3; 2], b: [Vec3; 2]) -> (f32, f32, f32) {
    let on = |s: [Vec3; 2], p: Vec3| {
        let d = s[1] - s[0];
        ((p - s[0]).dot(d) / d.length_squared().max(1e-9)).clamp(0.0, 1.0)
    };
    // By turns, each the nearest to the other's: from both ends, as it may stop at a corner.
    [0.0, 1.0]
        .map(|start: f32| {
            let (mut u, mut v) = (start, 0.0);
            for _ in 0..12 {
                v = on(b, a[0].lerp(a[1], u));
                u = on(a, b[0].lerp(b[1], v));
            }
            (u, v, a[0].lerp(a[1], u).distance(b[0].lerp(b[1], v)))
        })
        .into_iter()
        .min_by(|x, y| x.2.total_cmp(&y.2))
        .expect("two of them")
}

impl Corpse {
    /// A body with its parts as they were drawn last, still going at `speed`.
    pub fn new(rest: &[Pose], shapes: &[PartShape], speed: Vec3) -> Self {
        let rods: Vec<Rod> = rest
            .iter()
            .zip(shapes)
            .map(|(&(at, rot), shape)| {
                let (axis, half, thick) = match *shape {
                    PartShape::Capsule { half_height, radius } => (Vec3::Y, half_height, radius),
                    PartShape::Box { half } => {
                        let h = Vec3::from_array(half);
                        let k = (0..3).max_by(|&i, &j| h[i].total_cmp(&h[j])).unwrap_or(0);
                        let mut axis = Vec3::ZERO;
                        axis[k] = 1.0;
                        // (A flat blade lies flat enough if it's as thick as its middle side.)
                        let thick = h.element_sum() - h.max_element() - h.min_element();
                        (axis, (h[k] - thick).max(0.02), thick)
                    }
                };
                let half = half.max(0.02);
                let way = rot * axis;
                let ends = [at - way * half, at + way * half];
                Rod { ends, was: ends.map(|p| p - speed.clamp_length_max(4.0) * STEP), long: 2.0 * half, thick, rot, way }
            })
            .collect();
        // Every part grew from one before it: the one it touches.
        let joints = (1..rods.len())
            .filter_map(|k| {
                let reach = |j: usize| nearest(rods[j].ends, rods[k].ends);
                let j = (0..k).min_by(|&i, &j| (reach(i).2 - rods[i].thick).total_cmp(&(reach(j).2 - rods[j].thick)))?;
                let (u, v, apart) = reach(j);
                Some(Joint { parts: [j, k], along: [u, v], apart })
            })
            .collect();
        Self { rods, joints, age: 0.0, owed: 0.0 }
    }

    /// `dt` seconds on. `floor` gives the ground's height at a spot; in the water (`afloat`) it goes
    /// down slowly. Returns whether it has moved.
    pub fn step(&mut self, dt: f32, afloat: bool, floor: impl Fn(Vec3) -> f32) -> bool {
        self.owed = (self.owed + dt).min(0.1);
        let mut moved = false;
        while self.owed >= STEP && self.age < SETTLES {
            self.owed -= STEP;
            self.age += STEP;
            self.once(afloat, &floor);
            moved = true;
        }
        moved
    }

    fn once(&mut self, afloat: bool, floor: &dyn Fn(Vec3) -> f32) {
        // Slower and slower toward the end, so that it comes to rest instead of being stopped.
        let keep = (if afloat { 0.94 } else { 0.985 }) * (1.0 - (self.age / SETTLES).powi(6));
        let fall = Vec3::NEG_Y * if afloat { 0.6 } else { 9.8 } * STEP * STEP;
        for r in &mut self.rods {
            for k in 0..2 {
                let next = r.ends[k] + (r.ends[k] - r.was[k]) * keep + fall;
                r.was[k] = r.ends[k];
                r.ends[k] = next;
            }
        }
        for _ in 0..8 {
            for j in &self.joints {
                let [a, b] = j.parts;
                let [u, v] = j.along;
                let at = |r: &Rod, t: f32| r.ends[0].lerp(r.ends[1], t);
                let off = at(&self.rods[b], v) - at(&self.rods[a], u);
                let far = off.length();
                if far <= j.apart || far < 1e-6 {
                    continue;
                }
                // Each end takes its share of closing the gap, the heavier part less.
                let [wa, wb] = [a, b].map(|k| 1.0 / (self.rods[k].long * self.rods[k].thick * self.rods[k].thick).max(1e-6));
                let give = |t: f32| (1.0 - t) * (1.0 - t) + t * t;
                let pull = off * ((far - j.apart) / far) / (wa * give(u) + wb * give(v));
                for (k, w, t, way) in [(a, wa, u, 1.0), (b, wb, v, -1.0)] {
                    self.rods[k].ends[0] += pull * (way * w * (1.0 - t));
                    self.rods[k].ends[1] += pull * (way * w * t);
                }
            }
            for r in &mut self.rods {
                let d = r.ends[1] - r.ends[0];
                let fix = d * (0.5 * (1.0 - r.long / d.length().max(1e-6)));
                r.ends[0] += fix;
                r.ends[1] -= fix;
                for k in 0..2 {
                    let low = floor(r.ends[k]) + r.thick;
                    if r.ends[k].y < low {
                        r.ends[k].y = low;
                        // It drags along the ground, and doesn't bounce.
                        r.was[k] = r.was[k].lerp(r.ends[k], 0.35).with_y(low);
                    }
                }
            }
        }
    }

    pub fn part(&self, k: usize) -> Pose {
        let r = &self.rods[k];
        let way = (r.ends[1] - r.ends[0]).normalize_or(r.way);
        ((r.ends[0] + r.ends[1]) * 0.5, Quat::from_rotation_arc(r.way, way) * r.rot)
    }

    /// How far it reaches from bottom to top, m.
    pub fn tall(&self) -> f32 {
        let (low, high) = self.rods.iter().flat_map(|r| r.ends.map(|p| (p.y - r.thick, p.y + r.thick))).fold((f32::MAX, f32::MIN), |(a, b), (l, h)| (a.min(l), b.max(h)));
        (high - low).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_body_that_died_in_midstride_lies_down_in_one_piece() {
        let torso = PartShape::Box { half: [0.4, 0.2, 0.2] };
        let leg = PartShape::Capsule { half_height: 0.3, radius: 0.08 };
        // A torso half a meter up on one leg, another leg pointing at the sky with a shin on top.
        let up = |x: f32, y: f32| (Vec3::new(x, y, 0.0), Quat::IDENTITY);
        let rest = [up(0.0, 0.96), up(0.3, 0.38), up(-0.3, 1.54), up(-0.3, 2.3)];
        let shapes = [torso, leg, leg, leg];
        let mut body = Corpse::new(&rest, &shapes, Vec3::X);
        for k in 0..4 {
            let ((p, q), (p0, q0)) = (body.part(k), rest[k]);
            assert!(p.distance(p0) < 1e-3 && q.angle_between(q0) < 1e-3, "it starts as it was: {p} {p0}");
        }
        let mut fastest = 0.0f32;
        for _ in 0..200 {
            let before: Vec<Vec3> = (0..4).map(|k| body.part(k).0).collect();
            body.step(STEP, false, |_| 0.0);
            fastest = (0..4).map(|k| body.part(k).0.distance(before[k]) / STEP).fold(fastest, f32::max);
        }
        assert!(body.tall() < 0.75, "{}", body.tall());
        assert!(fastest < 12.0, "{fastest}");
        for j in &body.joints {
            let at = |k: usize| body.rods[j.parts[k]].ends[0].lerp(body.rods[j.parts[k]].ends[1], j.along[k]);
            assert!(at(0).distance(at(1)) < j.apart + 0.05, "{} of {}", at(0).distance(at(1)), j.apart);
        }
        assert!((0..4).all(|k| body.part(k).0.y > 0.05));
        // And then it lies still.
        assert!(!body.step(STEP, false, |_| 0.0));
    }

    #[test]
    fn the_nearest_points_of_two_rods() {
        let (u, v, far) = nearest([Vec3::ZERO, Vec3::X], [Vec3::new(1.0, 0.5, 0.0), Vec3::new(1.0, 2.0, 0.0)]);
        assert!((u - 1.0).abs() < 1e-3 && v < 1e-3 && (far - 0.5).abs() < 1e-3, "{u} {v} {far}");
    }
}
