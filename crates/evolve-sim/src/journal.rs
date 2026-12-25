//! What a world says about its own running in the journal (stderr): each pause of the world on
//! screen with what it was spent on, and every ten minutes a line on how the time went and one on
//! memory. Days of running are read back from these, so there are few of them and they're short.

use std::fmt::Write;
use std::time::{Duration, Instant};

use crate::sim::{PHASE_NAMES, PHASES, Sim, TICKS_PER_SECOND};

/// A pass of the runner's loop longer than this shows as a pause on screen.
pub const SLOW_PASS: Duration = Duration::from_millis(120);
/// A step longer than this is felt as a stutter, though it's no pause.
pub const STUTTER_MS: f32 = 60.0;
/// Slow passes logged one by one in any minute; the rest only count toward the ten-minute line. (A
/// GPU busy with another program made 82 in 100 seconds, all alike.)
const PER_MINUTE: u32 = 6;
/// Real time between the ten-minute lines (EVOLVE_JOURNAL_SECONDS sets another, for a short run
/// that measures).
const EVERY: Duration = Duration::from_secs(600);

/// Parts of a step timed on their own, inside the phase that they run in.
pub const PARTS: usize = 13;
pub const PART_NAMES: [&str; PARTS] = [
    "gripping",
    "trampling",
    "eating",
    "knocking",
    "fighting",
    "breeding",
    "digging",
    "slumping",
    "ground pieces",
    "settling onto the ground",
    "unburying",
    "reading what they learned",
    "sending brains to the GPU",
];
pub(crate) mod part {
    pub const GRIPPING: usize = 0;
    pub const TRAMPLING: usize = 1;
    pub const EATING: usize = 2;
    pub const KNOCKING: usize = 3;
    pub const FIGHTING: usize = 4;
    pub const BREEDING: usize = 5;
    pub const DIGGING: usize = 6;
    pub const SLUMPING: usize = 7;
    pub const PIECES: usize = 8;
    pub const RESEATING: usize = 9;
    pub const UNBURYING: usize = 10;
    pub const LEARNED: usize = 11;
    pub const PLACING: usize = 12;
}

/// A line in the journal. (Not `eprintln!`, which panics when the terminal it goes to is gone: the
/// world must outlive that.)
pub(crate) fn tell(line: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "{line}");
}

/// What a settling of the ground had to do (see `Sim::settle_terrain`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Settled {
    pub patches: u32,
    /// Grid points in what changed or was still sliding, and how many patches still slid after.
    pub points: u64,
    pub sliding: u32,
    /// Pieces of the physics ground rebuilt, of how many wanted it.
    pub pieces: u32,
    pub wanted: u32,
}

/// What one step cost, ms.
#[derive(Clone, Copy, Debug, Default)]
pub struct StepCost {
    pub ms: f32,
    pub phases: [f32; PHASES],
    pub parts: [f32; PARTS],
    pub settled: Option<Settled>,
    /// The GPU's own time on the brains waited for in this step.
    pub gpu_ms: Option<f32>,
}

impl StepCost {
    fn worst_phase(&self) -> usize {
        (0..PHASES).max_by(|&a, &b| self.phases[a].total_cmp(&self.phases[b])).unwrap_or(0)
    }

    /// "96 ms: interacting 71, physics 14 (slumping 55, ground pieces 8); ground: ...".
    fn describe(&self, o: &mut String) {
        let top = |names: &[&str], ms: &[f32], least: f32| {
            let mut v: Vec<(f32, &str)> = ms.iter().copied().zip(names.iter().copied()).filter(|x| x.0 >= least).collect();
            v.sort_by(|a, b| b.0.total_cmp(&a.0));
            v.iter().take(3).map(|(t, n)| format!("{n} {t:.0}")).collect::<Vec<_>>().join(", ")
        };
        let least = (self.ms * 0.1).max(2.0);
        let _ = write!(o, "{:.0} ms: {}", self.ms, top(&PHASE_NAMES, &self.phases, least));
        let parts = top(&PART_NAMES, &self.parts, least);
        if !parts.is_empty() {
            let _ = write!(o, " ({parts})");
        }
        let settling = self.parts[part::SLUMPING] + self.parts[part::PIECES] + self.parts[part::RESEATING];
        if let Some(s) = self.settled.filter(|_| settling >= least) {
            let _ = write!(
                o,
                "; ground: {} patches, {:.1}M points, {} still sliding, {} of {} pieces rebuilt",
                s.patches,
                s.points as f32 / 1e6,
                s.sliding,
                s.pieces,
                s.wanted
            );
        }
        // Who had the GPU while the world waited for its brains.
        if self.phases[1] >= STUTTER_MS {
            if let Some(ms) = self.gpu_ms {
                let _ = write!(o, "; the GPU spent {ms:.0} ms on the brains");
            }
            if let Some(s) = crate::machine::last(Duration::from_secs(5))
                && let (Some(ours), Some(others)) = (s.gpu_ours, s.gpu_others)
            {
                let _ = write!(o, "; it was {:.0}% busy with evolve, {:.0}% with other programs", ours * 100.0, others * 100.0);
            }
        }
    }
}

/// A world's own notes on its steps, for the journal.
#[derive(Clone, Copy, Debug, Default)]
pub struct Notes {
    /// The step under way.
    pub(crate) now: StepCost,
    /// The slowest step since the runner last asked.
    slowest: StepCost,
    /// Since the last ten-minute line: steps, those of 60 to 120 ms and those longer by the phase
    /// they spent the most on, settlings and time spent on them, waiting for brains, and reading
    /// back what creatures learned.
    steps: u64,
    stutters: [u32; PHASES],
    settlings: u32,
    settling_ms: f32,
    waiting_ms: f32,
    reads: u32,
    reading_ms: f32,
}

impl Notes {
    pub(crate) fn begin(&mut self) {
        self.now = StepCost::default();
    }

    /// Adds the time since `since` to a part of this step, and moves `since` on to now.
    pub(crate) fn lap(&mut self, part: usize, since: &mut Instant) {
        let now = Instant::now();
        self.now.parts[part] += (now - *since).as_secs_f32() * 1000.0;
        *since = now;
    }

    pub(crate) fn end(&mut self, ms: f32, phases: &[f32; PHASES]) {
        let s = &mut self.now;
        (s.ms, s.phases) = (ms, *phases);
        if s.ms > self.slowest.ms {
            self.slowest = *s;
        }
        self.steps += 1;
        if s.ms >= STUTTER_MS && s.ms < SLOW_PASS.as_millis() as f32 {
            self.stutters[s.worst_phase()] += 1;
        }
        if s.settled.is_some() {
            self.settlings += 1;
            self.settling_ms += s.parts[part::SLUMPING] + s.parts[part::PIECES] + s.parts[part::RESEATING];
        }
        self.waiting_ms += phases[1];
        if s.parts[part::LEARNED] > 0.0 {
            self.reads += 1;
            self.reading_ms += s.parts[part::LEARNED];
        }
    }
}

/// The runner's side: times what it does besides stepping, and writes the lines.
pub struct Journal {
    pass: Instant,
    lap: Instant,
    outside: Vec<(&'static str, f32)>,
    /// Slow passes logged in the minute that began at the instant.
    minute: (Instant, u32),
    since: Instant,
    /// Since the last ten-minute line: slow passes by what they spent the most on, how many of
    /// them weren't logged, the longest, and the time held back by low priority mode and how far.
    slow: Vec<(&'static str, u32)>,
    unlogged: u32,
    longest: (f32, &'static str),
    held_back: (Duration, f32),
    every: Duration,
}

impl Default for Journal {
    fn default() -> Self {
        let now = Instant::now();
        let every = std::env::var("EVOLVE_JOURNAL_SECONDS").ok().and_then(|s| s.parse().ok()).map_or(EVERY, Duration::from_secs);
        Self {
            pass: now,
            lap: now,
            outside: Vec::new(),
            minute: (now, 0),
            // The first lines come after a minute: what a world starts out with, to compare with.
            since: now.checked_sub(every.saturating_sub(Duration::from_secs(60))).unwrap_or(now),
            slow: Vec::new(),
            unlogged: 0,
            longest: (0.0, ""),
            held_back: (Duration::ZERO, 1.0),
            every,
        }
    }
}

impl Journal {
    /// A pass of the runner's loop begins.
    pub fn begin(&mut self) {
        self.pass = Instant::now();
        self.lap = self.pass;
        self.outside.clear();
    }

    /// The time since the last mark went to `what` (outside stepping).
    pub fn mark(&mut self, what: &'static str) {
        let now = Instant::now();
        self.outside.push((what, (now - self.lap).as_secs_f32() * 1000.0));
        self.lap = now;
    }

    /// The time since the last mark went to stepping the world.
    pub fn stepped(&mut self) {
        self.lap = Instant::now();
    }

    /// The pass is over, after `steps` steps in `stepping`, at `share` of the full pace.
    pub fn end(&mut self, sim: &mut Sim, steps: u64, stepping: Duration, share: f32) {
        let took = self.pass.elapsed();
        if share < 1.0 {
            self.held_back.0 += took;
            self.held_back.1 = self.held_back.1.min(share);
        }
        let slowest = std::mem::take(&mut sim.notes.slowest);
        if took > SLOW_PASS {
            let ms = took.as_secs_f32() * 1000.0;
            let outside = self.outside.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or(("", 0.0));
            let cause = if outside.1 > slowest.ms { outside.0 } else { PHASE_NAMES[slowest.worst_phase()] };
            match self.slow.iter_mut().find(|s| s.0 == cause) {
                Some(s) => s.1 += 1,
                None => self.slow.push((cause, 1)),
            }
            if ms > self.longest.0 {
                self.longest = (ms, cause);
            }
            if self.minute.0.elapsed() > Duration::from_secs(60) {
                self.minute = (Instant::now(), 0);
            }
            if self.minute.1 < PER_MINUTE {
                self.minute.1 += 1;
                tell(&self.slow_pass(ms, steps, stepping, &slowest, share));
            } else {
                self.unlogged += 1;
            }
        }
        if self.since.elapsed() >= self.every {
            tell(&self.ten_minutes(&mut sim.notes));
            memory(sim);
            self.since = Instant::now();
        }
    }

    fn slow_pass(&self, ms: f32, steps: u64, stepping: Duration, slowest: &StepCost, share: f32) -> String {
        let stepping = stepping.as_secs_f32() * 1000.0;
        let mut o = format!("evolve: slow pass {ms:.0} ms: stepping {stepping:.0} ms ({steps} steps)");
        if ms - stepping >= 10.0 {
            let v: Vec<String> = self.outside.iter().filter(|x| x.1 >= 5.0).map(|(n, t)| format!("{n} {t:.0}")).collect();
            let _ = write!(o, ", {}", v.join(", "));
        }
        if steps > 0 && slowest.ms >= 0.2 * ms {
            o.push_str(if steps > 1 { "; the slowest step " } else { "; the step " });
            slowest.describe(&mut o);
        }
        if share < 1.0 {
            let _ = write!(o, "; held to {:.0}% of full pace by low priority mode", share * 100.0);
        }
        o
    }

    /// How the time went since the last such line.
    pub fn ten_minutes(&mut self, n: &mut Notes) -> String {
        let secs = self.since.elapsed().as_secs_f32().max(1.0);
        let list = |v: &[(&'static str, u32)]| {
            let mut v = v.to_vec();
            v.sort_by_key(|x| std::cmp::Reverse(x.1));
            v.iter().map(|(n, k)| format!("{n} {k}")).collect::<Vec<_>>().join(", ")
        };
        let slow: u32 = self.slow.iter().map(|x| x.1).sum();
        let mut o = format!("evolve: lately: {} steps", n.steps);
        // (The first line comes after a minute, so no pace can be told from it.)
        if self.longest.0 > 0.0 {
            let _ = write!(o, "; {slow} passes over {} ms ({}", SLOW_PASS.as_millis(), list(&self.slow));
            if self.unlogged > 0 {
                let _ = write!(o, "; {} not logged", self.unlogged);
            }
            let _ = write!(o, "), the longest {:.0} ms ({})", self.longest.0, self.longest.1);
        }
        let stutters: Vec<(&'static str, u32)> = PHASE_NAMES.iter().copied().zip(n.stutters).filter(|x| x.1 > 0).collect();
        if !stutters.is_empty() {
            let _ = write!(
                o,
                "; {} more steps over {STUTTER_MS:.0} ms ({})",
                stutters.iter().map(|x| x.1).sum::<u32>(),
                list(&stutters)
            );
        }
        let _ = write!(o, "; the ground settled {} times, {:.1} ms each", n.settlings, n.settling_ms / n.settlings.max(1) as f32);
        let _ = write!(o, "; waited {:.1} s for brains", n.waiting_ms / 1000.0);
        if n.reads > 0 {
            let _ = write!(o, "; read back what creatures learned {} times, {:.0} ms each", n.reads, n.reading_ms / n.reads as f32);
        }
        if self.held_back.0 > Duration::from_secs(1) {
            let _ = write!(
                o,
                "; held back by low priority mode {:.0}% of the time, to as little as {:.0}% of full pace",
                (self.held_back.0.as_secs_f32() / secs * 100.0).min(100.0),
                self.held_back.1 * 100.0
            );
        }
        *n = Notes { now: n.now, ..Notes::default() };
        self.slow.clear();
        (self.unlogged, self.longest, self.held_back) = (0, (0.0, ""), (Duration::ZERO, 1.0));
        o
    }
}

/// The memory line: what the process holds, what of it is in use, and what the world's big parts
/// take, so growth over days can be told from a world whose brains grew. Written on a thread of
/// its own: the allocator is asked to count its free blocks, which may take it a while.
fn memory(sim: &Sim) {
    let gb = |b: usize| b as f64 / 1e9;
    // (Copies of a genome share their weights: each is counted where it's met first.)
    let mut seen = std::collections::HashSet::new();
    let living: usize = sim.creatures.iter().map(|c| c.genome.brain.weight_bytes(&mut seen) + c.brain.bytes()).sum();
    let pool: usize = sim.pool.entries.iter().map(|e| e.genome.brain.weight_bytes(&mut seen)).sum();
    let zoo: usize = sim.zoo_sample.iter().map(|(g, _)| g.brain.weight_bytes(&mut seen)).sum();
    let mut world = format!(
        "brains of {} creatures {:.2}, of the gene pool {:.2}, of zoo creatures to fall {:.2}, the ground {:.2}",
        sim.creatures.len(),
        gb(living),
        gb(pool),
        gb(zoo),
        gb(sim.terrain.bytes())
    );
    if let Some(g) = &sim.brains {
        let _ = write!(world, "; on the GPU {:.2}", g.memory_bytes() as f64 / 1e9);
    }
    let minutes = sim.tick / (TICKS_PER_SECOND * 60);
    let _ = std::thread::Builder::new().name("evolve-memory".into()).spawn(move || {
        tell(&format!("evolve: memory at t {minutes} min, GB: {}; {world}", process_memory()));
    });
}

/// "7.10 resident (5.20 of it not file-backed), 0.00 swapped; allocated 4.90, kept free by the
/// allocator 0.30".
fn process_memory() -> String {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |name: &str| {
        let kb = status.lines().find_map(|l| l.strip_prefix(name)).and_then(|v| v.split_whitespace().next()?.parse::<f64>().ok());
        kb.unwrap_or(0.0) * 1024.0 / 1e9
    };
    let mut o = format!("{:.2} resident ({:.2} of it not file-backed), {:.2} swapped", field("VmRSS:"), field("RssAnon:"), field("VmSwap:"));
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // Safe: only reads the allocator's counters, over all its arenas.
        let m = unsafe { libc::mallinfo2() };
        let _ = write!(
            o,
            "; allocated {:.2} ({:.2} of it in {} big blocks), kept free by the allocator {:.2}",
            (m.uordblks + m.hblkhd) as f64 / 1e9,
            m.hblkhd as f64 / 1e9,
            m.hblks,
            m.fordblks as f64 / 1e9
        );
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slow_pass_says_what_its_slowest_step_was_spent_on() {
        let mut j = Journal::default();
        let mut n = Notes::default();
        n.begin();
        n.now.parts[part::SLUMPING] = 90.0;
        n.now.settled = Some(Settled { patches: 1, points: 10_100_000, sliding: 3, pieces: 20, wanted: 21 });
        let mut phases = [0.0; PHASES];
        (phases[10], phases[8]) = (100.0, 14.0);
        n.end(116.0, &phases);
        n.begin();
        n.end(5.0, &[0.1; PHASES]);
        let line = j.slow_pass(135.0, 2, Duration::from_millis(121), &n.slowest, 0.05);
        assert!(line.contains("stepping 121 ms (2 steps)"), "{line}");
        assert!(line.contains("the slowest step 116 ms: interacting 100, physics 14 (slumping 90)"), "{line}");
        assert!(line.contains("10.1M points, 3 still sliding, 20 of 21 pieces rebuilt"), "{line}");
        assert!(line.contains("held to 5% of full pace"), "{line}");
        let line = j.ten_minutes(&mut n);
        assert!(line.contains("2 steps") && line.contains("1 more steps over 60 ms (interacting 1)"), "{line}");
        assert!(line.contains("settled 1 times, 90.0 ms each"), "{line}");
        assert_eq!((n.steps, n.settlings), (0, 0), "and it starts over");
    }

    #[test]
    fn a_wait_for_the_brains_says_what_the_gpu_did() {
        let mut s = StepCost { ms: 320.0, gpu_ms: Some(12.0), ..StepCost::default() };
        s.phases[1] = 310.0;
        let mut o = String::new();
        s.describe(&mut o);
        assert!(o.starts_with("320 ms: brain results 310; the GPU spent 12 ms on the brains"), "{o}");
    }

    #[test]
    fn the_memory_line_reads_this_process() {
        let m = process_memory();
        assert!(!m.starts_with("0.00 resident") && m.contains("allocated"), "{m}");
    }
}
