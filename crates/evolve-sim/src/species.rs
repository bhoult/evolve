//! Which species live in the world: creatures alike enough to interbreed, told apart by the genetic
//! distance that decides that too. A species goes by a number of its own for as long as any of it
//! live, so what became of it can be told hours later ("12 then, 214 now").
//!
//! Each is known by a shape in the middle of its members. A creature stays what it was while it's
//! near enough to its species' shape, and one new to the world joins the nearest, or founds a
//! species of its own when none is near. As the members change over the generations the shape goes
//! with them. None of this reaches the world: it only looks on.

use std::collections::HashMap;
use std::sync::Arc;

use crate::body::PartSpec;
use crate::genome::{Genome, MAX_PARTS, Shape};
use crate::sim::Sim;

/// The most species told apart: past that, a creature near none counts with the nearest.
const MOST: usize = 64;
/// Members that make a species one to reckon with: what becomes of it is followed when it grows into
/// another (see `SpeciesInfo::took_in`), and told.
pub const MANY: usize = 10;
/// How many of those that died out are remembered, to know their kind when it comes again: what
/// falls from the sky is often like what was there before.
const REMEMBERED: usize = 16;

#[derive(Clone, Debug, Default)]
pub struct SpeciesInfo {
    /// Its number, never given to another in this world while it runs (a loaded one starts over).
    pub id: u32,
    /// World time it was first seen, s.
    pub since: f64,
    /// The numbers of those (of `MANY` or more at their height) that go on in it: they grew so
    /// like it that they became one with it, or had died out when it began, of the same kind.
    pub took_in: Arc<[u32]>,
    /// The best-scoring member alive, used to jump to the species.
    pub representative: u64,
    pub best_score: f32,
    pub color: [f32; 3],
    pub count: u32,
    pub max_generation: u32,
    /// Children had by the members alive now.
    pub births: u32,
    pub mean_diet: f32,
    /// Body parts besides the torso (a limb may be several, and so may a spine).
    pub mean_limbs: f32,
    /// How many limbs grow from the trunk of most members, however many segments each has.
    pub limbs: u32,
    pub mean_neurons: f32,
    pub mean_mass: f32,
}

struct Kind {
    id: u32,
    since: f64,
    shape: Shape,
    /// How many there are, and the most there have been at once.
    count: usize,
    most: usize,
    took_in: Arc<[u32]>,
}

/// A kind that died out, `MANY` or more at its height.
struct Gone {
    /// Its number, and those of the ones that went on in it.
    ids: Arc<[u32]>,
    shape: Shape,
    /// The species that is its kind again, for as long as that lives.
    again: Option<u32>,
}

impl Kind {
    /// The numbers it has gone by, as far as they matter: its own, if it was ever one to reckon
    /// with, and those of the ones that go on in it.
    fn ids(&self) -> Arc<[u32]> {
        self.took_in.iter().copied().chain((self.most >= MANY).then_some(self.id)).collect()
    }
}

/// The species as of the last look, to know them again at the next.
#[derive(Default)]
pub struct Kinds {
    /// By number, so the oldest first.
    kinds: Vec<Kind>,
    /// Which species each creature was, by both their numbers.
    of: HashMap<u64, u32>,
    /// The latest last.
    gone: Vec<Gone>,
    last_id: u32,
    looks: usize,
    /// The distance they were told apart by.
    threshold: f32,
}

impl Kinds {
    /// Sorts the living (each by its id) into species: for each of them, which of `self.kinds`.
    /// Two within `threshold` of the same shape are of a kind.
    fn sort(&mut self, living: &[(u64, &Genome)], threshold: f32, now: f64) -> Vec<usize> {
        if threshold != self.threshold {
            // Told apart by another measure, they aren't the same species any more.
            self.kinds.clear();
            self.of.clear();
            self.gone.clear();
            self.threshold = threshold;
        }
        self.looks += 1;
        self.join_alike();
        // For each species its members, and their distances from its shape added up.
        let mut members: Vec<(Vec<usize>, f32)> = vec![Default::default(); self.kinds.len()];
        let mut which = Vec::with_capacity(living.len());
        for (i, (id, genome)) in living.iter().enumerate() {
            let known = self.of.get(id).and_then(|k| self.kinds.binary_search_by_key(k, |k| k.id).ok());
            let mut found = known.map(|k| (k, genome.distance_to(&self.kinds[k].shape))).filter(|f| f.1 < threshold);
            if found.is_none() {
                let all = self.kinds.iter().map(|k| genome.distance_to(&k.shape)).enumerate();
                found = all.min_by(|a, b| a.1.total_cmp(&b.1)).filter(|f| f.1 < threshold || self.kinds.len() >= MOST);
            }
            let (k, far) = found.unwrap_or_else(|| {
                self.last_id += 1;
                // One that would have been of a species that died out is of its kind again.
                let lives = |id: u32| self.kinds.binary_search_by_key(&id, |k| k.id).is_ok();
                let before = self.gone.iter_mut().filter(|g| !g.again.is_some_and(lives)).map(|g| (genome.distance_to(&g.shape), g));
                let before = before.filter(|b| b.0 < threshold).min_by(|a, b| a.0.total_cmp(&b.0)).map(|b| b.1);
                let took_in = before.map_or_else(Arc::default, |g| {
                    g.again = Some(self.last_id);
                    g.ids.clone()
                });
                self.kinds.push(Kind { id: self.last_id, since: now, shape: genome.shape(), count: 0, most: 0, took_in });
                members.push(Default::default());
                (self.kinds.len() - 1, 0.0)
            });
            members[k].0.push(i);
            members[k].1 += far;
            which.push(k);
        }
        // One member is tried as the shape each time: it stays if the rest are nearer to it, so the
        // shape finds the middle of them, and keeps to it as they evolve.
        for (kind, (m, sum)) in self.kinds.iter_mut().zip(&members) {
            kind.count = m.len();
            kind.most = kind.most.max(m.len());
            if m.is_empty() {
                continue;
            }
            let tried = living[m[self.looks % m.len()]].1;
            if m.iter().map(|&j| tried.distance(living[j].1)).sum::<f32>() < 0.98 * sum {
                kind.shape = tried.shape();
            }
        }
        // Those nobody belongs to any more are gone.
        let mut places = Vec::with_capacity(self.kinds.len());
        let mut living_kinds = 0;
        for k in &self.kinds {
            places.push(living_kinds);
            living_kinds += (k.count > 0) as usize;
        }
        let (living_ones, died): (Vec<Kind>, Vec<Kind>) = std::mem::take(&mut self.kinds).into_iter().partition(|k| k.count > 0);
        self.kinds = living_ones;
        for k in died.into_iter().filter(|k| k.most >= MANY) {
            self.gone.retain(|g| g.again != Some(k.id));
            self.gone.push(Gone { ids: k.ids(), shape: k.shape, again: None });
        }
        self.gone.drain(..self.gone.len().saturating_sub(REMEMBERED));
        which.iter_mut().for_each(|k| *k = places[*k]);
        self.of.clear();
        self.of.extend(living.iter().zip(&which).map(|((id, _), &k)| (*id, self.kinds[k].id)));
        which
    }

    /// Two species that have grown much alike are one: the bigger, which takes the other's members
    /// in. (One species is compared with the rest each time; they grow alike over hours.)
    fn join_alike(&mut self) {
        let n = self.kinds.len();
        if n < 2 {
            return;
        }
        let a = self.looks % n;
        let near = |b: &usize| *b != a && self.kinds[*b].shape.distance(&self.kinds[a].shape) < 0.5 * self.threshold;
        if let Some(b) = (0..n).find(near) {
            let smaller = if self.kinds[a].count < self.kinds[b].count { a } else { b };
            let less = self.kinds.remove(smaller);
            // (The bigger one may have moved up into the gap.)
            let bigger = a + b - smaller - (smaller < a + b - smaller) as usize;
            let all = &mut self.kinds[bigger].took_in;
            *all = all.iter().chain(less.ids().iter()).copied().collect();
            self.gone.retain(|g| g.again != Some(less.id));
        }
    }
}

/// How many limbs grow from the trunk.
fn limbs(plan: &[PartSpec]) -> usize {
    let on_trunk = |p: usize| p == 0 || plan[p].trunk;
    plan.iter().filter(|p| !p.trunk && p.parent.is_some_and(on_trunk)).count()
}

impl Sim {
    /// Sorts the living into species, largest first (`Sim::species`).
    pub(crate) fn sort_species(&mut self) {
        let mut kinds = std::mem::take(&mut self.kinds);
        let living: Vec<(u64, &Genome)> = self.creatures.iter().map(|c| (c.id, &c.genome)).collect();
        let which = kinds.sort(&living, self.params.species_threshold.max(0.01), self.time);
        let mut out: Vec<SpeciesInfo> = kinds
            .kinds
            .iter()
            .map(|k| SpeciesInfo { id: k.id, since: k.since, took_in: k.took_in.clone(), color: k.shape.traits.color(), ..SpeciesInfo::default() })
            .collect();
        // How many members have each number of limbs.
        let mut with_limbs = vec![[0u32; MAX_PARTS]; out.len()];
        for (c, k) in self.creatures.iter().zip(which) {
            let s = &mut out[k];
            s.count += 1;
            s.mean_diet += c.genome.traits.diet;
            s.mean_limbs += (c.parts.len() - 1) as f32;
            s.mean_neurons += c.genome.brain.h as f32;
            s.mean_mass += c.mass;
            s.births += c.life.children;
            s.max_generation = s.max_generation.max(c.generation);
            with_limbs[k][limbs(&c.plan).min(MAX_PARTS - 1)] += 1;
            // Its star: the member doing best so far.
            let score = self.life_score(c);
            if score >= s.best_score {
                s.best_score = score;
                s.representative = c.id;
            }
        }
        for (s, with) in out.iter_mut().zip(&with_limbs) {
            let n = s.count.max(1) as f32;
            s.mean_diet /= n;
            s.mean_limbs /= n;
            s.mean_neurons /= n;
            s.mean_mass /= n;
            s.limbs = (0..with.len()).rev().max_by_key(|&l| with[l]).unwrap_or(0) as u32;
        }
        out.sort_by(|a, b| b.count.cmp(&a.count));
        self.species = out;
        self.kinds = kinds;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SimParams;
    use crate::rng::Rng;

    fn small() -> SimParams {
        SimParams { brain_min_neurons: 2, brain_max_neurons: 3, ..SimParams::default() }
    }

    /// Each species' number and how many are of it, largest first.
    fn look(kinds: &mut Kinds, herd: &[(u64, Genome)], now: f64) -> Vec<(u32, usize)> {
        let living: Vec<(u64, &Genome)> = herd.iter().map(|(id, g)| (*id, g)).collect();
        let which = kinds.sort(&living, 0.35, now);
        assert!(which.len() == herd.len() && kinds.kinds.windows(2).all(|w| w[0].id < w[1].id));
        let mut n: Vec<(u32, usize)> = kinds.kinds.iter().map(|k| (k.id, k.count)).collect();
        n.sort_by_key(|n| std::cmp::Reverse(n.1));
        n
    }

    #[test]
    fn a_species_keeps_its_number_however_far_it_drifts() {
        let mut rng = Rng::new(11);
        let first = Genome::random(&mut rng, &small());
        // Born later, it's further along in every trait and in the shape of its torso.
        let born = |rng: &mut Rng, at: f32| {
            let mut g = first.clone();
            let t = &mut g.traits;
            for (v, lo, hi) in [
                (&mut t.hue, 0.1, 0.55),
                (&mut t.diet, 0.0, 1.0),
                (&mut t.armor, 0.0, 1.0),
                (&mut t.aggression, -1.0, 1.0),
                (&mut t.libido, -1.0, 1.0),
                (&mut t.cpg_freq, 0.2, 3.0),
                (&mut t.size, 0.6, 1.6),
            ] {
                *v = lo + (hi - lo) * (at + 0.1 * rng.signed()).clamp(0.0, 1.0);
            }
            for (v, r) in g.torso.half.iter_mut().zip(crate::genome::TORSO_HALF) {
                *v = r.lo + (r.hi - r.lo) * (at + 0.1 * rng.signed()).clamp(0.0, 1.0);
            }
            g
        };
        let mut herd: Vec<(u64, Genome)> = (0..40).map(|id| (id, born(&mut rng, 0.0))).collect();
        let mut kinds = Kinds::default();
        assert_eq!(look(&mut kinds, &herd, 0.0), [(1, 40)]);
        for k in 0..800u64 {
            herd.remove(0);
            herd.push((40 + k, born(&mut rng, k as f32 / 800.0)));
            assert_eq!(look(&mut kinds, &herd, k as f64), [(1, 40)], "after {k} births");
        }
        assert!(herd[0].1.distance(&born(&mut rng, 0.0)) > 0.35, "by now they couldn't breed with the first");
        assert_eq!(kinds.kinds[0].since, 0.0);
    }

    #[test]
    fn one_dies_out_another_comes_and_numbers_are_never_used_again() {
        let mut rng = Rng::new(5);
        let p = small();
        let a = Genome::random(&mut rng, &p);
        let mut stranger = |to: &[&Genome]| std::iter::repeat_with(|| Genome::random(&mut rng, &p)).find(|g| to.iter().all(|o| o.distance(g) > 0.4)).unwrap();
        let b = stranger(&[&a]);
        let c = stranger(&[&a, &b]);
        let of = |g: &Genome, from: u64, n: u64| (from..from + n).map(|id| (id, g.clone())).collect::<Vec<_>>();
        let mut kinds = Kinds::default();
        let herd = [of(&a, 0, 12), of(&b, 100, 5)].concat();
        assert_eq!(look(&mut kinds, &herd, 0.0), [(1, 12), (2, 5)]);
        let herd = [of(&c, 200, 7), of(&b, 100, 20)].concat();
        assert_eq!(look(&mut kinds, &herd, 60.0), [(2, 20), (3, 7)]);
        assert_eq!(kinds.kinds[1].since, 60.0);
        assert_eq!(look(&mut kinds, &[], 70.0), []);
        assert_eq!(look(&mut kinds, &herd, 80.0), [(5, 20), (4, 7)], "the same shapes come again: new species");
    }

    #[test]
    fn a_kind_that_comes_again_is_known_by_what_it_was() {
        let mut rng = Rng::new(5);
        let p = small();
        let a = Genome::random(&mut rng, &p);
        let b = std::iter::repeat_with(|| Genome::random(&mut rng, &p)).find(|g| g.distance(&a) > 0.4).unwrap();
        let of = |g: &Genome, from: u64, n: u64| (from..from + n).map(|id| (id, g.clone())).collect::<Vec<_>>();
        let went_on = |kinds: &Kinds| kinds.kinds.iter().map(|k| (k.id, k.took_in.to_vec())).collect::<Vec<_>>();
        let mut kinds = Kinds::default();
        look(&mut kinds, &[of(&a, 0, 12), of(&b, 100, 5)].concat(), 0.0);
        look(&mut kinds, &[], 2.0);
        // The few of the other kind were nothing to reckon with.
        look(&mut kinds, &[of(&a, 20, 1), of(&b, 120, 1)].concat(), 4.0);
        assert_eq!(went_on(&kinds), [(3, vec![1]), (4, vec![])]);
        // A lone one dies: its kind may still come again, and then in numbers.
        look(&mut kinds, &[], 6.0);
        look(&mut kinds, &of(&a, 40, 15), 8.0);
        assert_eq!(went_on(&kinds), [(5, vec![1])]);
        look(&mut kinds, &[], 10.0);
        look(&mut kinds, &of(&a, 60, 2), 12.0);
        assert_eq!(went_on(&kinds), [(6, vec![1, 5])], "each number once");
    }

    #[test]
    fn two_grown_alike_become_one_the_bigger() {
        let mut rng = Rng::new(8);
        let (a, b) = (Genome::random(&mut rng, &small()), Genome::random(&mut rng, &small()));
        let mut herd: Vec<(u64, Genome)> = (0..30).map(|id| (id, if id < 10 { a.clone() } else { b.clone() })).collect();
        let mut kinds = Kinds::default();
        assert_eq!(look(&mut kinds, &herd, 0.0), [(2, 20), (1, 10)]);
        kinds.kinds[0].shape = b.shape();
        herd.iter_mut().for_each(|h| h.1 = b.clone());
        assert_eq!(look(&mut kinds, &herd, 2.0), [(2, 30)]);
        assert_eq!(*kinds.kinds[0].took_in, [1], "and what became of the other is known");
    }

    #[test]
    fn limbs_are_counted_whole() {
        let mut rng = Rng::new(3);
        let mut g = Genome::random(&mut rng, &small());
        g.spine.segments = 2;
        g.limbs.iter_mut().for_each(|l| l.present = false);
        assert_eq!(limbs(&crate::body::body_plan(&g)), 0, "a snake");
        // A pair of legs of two segments each, and an arm of one with another growing from its tip.
        for (l, mirror, segments, parent) in [(0, true, 2, 0), (1, false, 1, 0), (2, false, 1, 2)] {
            let l = &mut g.limbs[l];
            (l.present, l.mirror, l.segments, l.parent, l.segment) = (true, mirror, segments, parent, 0);
        }
        let plan = crate::body::body_plan(&g);
        assert_eq!((plan.len(), limbs(&plan)), (1 + 2 + 4 + 2, 3));
    }
}
