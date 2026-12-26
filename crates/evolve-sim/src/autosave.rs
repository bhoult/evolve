//! Saves the world on screen by itself whenever a day begins in it, so that a power cut, a crash or
//! a killed app costs a day of it at most. The app asks for it (`Control::Autosave`); the headless
//! runner and tests don't, and do without.
//!
//! Nobody waits for an autosave and nobody is told, unless there can't be one. Each takes the place
//! of the last once it's all on the disk, in a folder of its own, so it can't replace anything
//! somebody saved, and there's always a whole one. Whoever saves the world, loads another, starts a new one or quits doesn't wait for one
//! being written either: it's dropped. Only when evolve is ended by something else is it finished
//! first, and in a hurry: that's the quickest way to have the world safe (see the runner).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use crate::machine::{disk_free, memory_free};
use crate::runner::tell;
use crate::save::{self, Saving};
use crate::sim::Sim;

/// When the world is saved, and on what terms. `new` has all the numbers, and why.
#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    /// The folder autosaves go to, which holds nothing of anybody else's.
    pub dir: PathBuf,
    /// When days go by faster than this since the world was last kept (saved or loaded), some go by
    /// without a save...
    pub soonest: Duration,
    /// ...and so they do when saves would write more than this many bytes a second.
    pub wear: f64,
    /// It isn't put off longer than this, however slow or long the day.
    pub latest: Duration,
    /// How far the world must have moved on for one in the middle of a day, s of its own time.
    pub moved_on: f64,
    /// How soon it's tried again after one that failed or was left out.
    pub again: Duration,
    /// Bytes left free on the disk.
    pub keep_free: u64,
    /// The memory that must be free, in times the size of the file.
    pub memory: f32,
}

impl Policy {
    pub fn new(dir: PathBuf) -> Self {
        let minutes = |n: u64| Duration::from_secs(60 * n);
        Self {
            dir,
            // At top speed a small world's days are over in seconds.
            soonest: minutes(1),
            // Flash wears by being written to. This lets every day be saved of a 5000-a-side
            // island (4.5 GB in time) at real time, 15 minutes each, and of a small one (650 MB)
            // up to 8 times that. It's 520 GB in 24 hours at the very most: a disk rated for
            // 600 TB takes that for over three years without a break.
            wear: 6.0e6,
            // As much as anybody should lose of a world, by the clock.
            latest: minutes(60),
            // Paused, it's the same world as last time. It's worth as much as one evolve is ended
            // in (`WORTH_RESCUING`).
            moved_on: 60.0,
            // It fails for want of room, mostly, which doesn't come back at once.
            again: minutes(5),
            // The disk is there for more than evolve. (The one kept and the one being written of
            // that island are 7 to 9 GB on top.)
            keep_free: 20_000_000_000,
            // The world's bytes are in memory while they're written: that island takes 6.6 GB more
            // until its 3.6 GB are on the disk.
            memory: 2.0,
        }
    }

    /// How soon after it was last kept a world that takes this many bytes may be saved again.
    pub fn pause(&self, bytes: Option<u64>) -> Duration {
        let paced = Duration::from_secs_f64(bytes.unwrap_or(0) as f64 / self.wear);
        paced.max(self.soonest).min(self.latest)
    }

    /// Why there's no room to save a world of this size (as far as it's known), if there isn't.
    fn no_room(&self, bytes: Option<u64>, disk: Option<u64>, memory: Option<u64>) -> Option<String> {
        let size = bytes.unwrap_or(0);
        if let Some(free) = disk.filter(|d| *d < self.keep_free.saturating_add(size)) {
            let takes = if size > 0 { format!("This world takes {}, and ", gb(size)) } else { String::new() };
            return Some(format!("Not autosaving: the disk has only {} free. {takes}evolve leaves {} free", gb(free), gb(self.keep_free)));
        }
        let needed = (size as f64 * self.memory as f64) as u64;
        memory
            .filter(|m| *m < needed)
            .map(|free| format!("Not autosaving: only {} of memory free. This world takes {} while it's saved", gb(free), gb(needed)))
    }
}

pub(crate) fn gb(bytes: u64) -> String {
    let gb = bytes as f64 / 1e9;
    if gb >= 10.0 { format!("{gb:.0} GB") } else { format!("{gb:.1} GB") }
}

/// What the world has been through since it was last kept.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Since {
    /// When that was.
    pub at: Instant,
    /// How far it has moved on, s of its own time. (What's changed by hand is worth saving however
    /// little that is, as the world may be paused: then it's infinite.)
    pub moved: f64,
    /// The day it is, and how many have begun.
    pub today: u64,
    pub days: u64,
}

/// When the next is due.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Next {
    /// When this day begins.
    Day(u64),
    /// In this many seconds: a day has begun, but the last save is too fresh, or it failed.
    In(f32),
}

/// How it stands with the world on screen, for the interface.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Status {
    pub on: bool,
    /// When the world was last saved so.
    pub last: Option<SystemTime>,
    /// None while the world stands still and there's nothing new to save.
    pub next: Option<Next>,
    /// How soon a world of this size may be saved again, s, and its size, once that's known.
    pub pause: f32,
    pub bytes: Option<u64>,
    /// Why the last one couldn't be made.
    pub trouble: Option<String>,
}

const NAME: &str = "autosave";
/// The names an older evolve saved to in turns. They're the previous autosaves until there's a new
/// one, and then they go.
const OLD_NAMES: [&str; 2] = ["autosave-1", "autosave-2"];
const FOLDER: &str = "autosaves";

/// Where a folder of saves has its autosaves.
pub fn folder(saves: &Path) -> PathBuf {
    saves.join(FOLDER)
}

fn named(dir: &Path, name: &str) -> PathBuf {
    dir.join(name).with_extension(save::EXTENSION)
}

/// Whether a save is one the world made by itself, by its name and folder.
pub fn is_autosave(path: &Path) -> bool {
    path.parent().is_some_and(|dir| dir.ends_with(FOLDER) && OLD_NAMES.iter().chain([&NAME]).any(|n| named(dir, n) == path))
}

/// The runner's part of it.
#[derive(Default)]
pub(crate) struct Autosave {
    /// None: it's off.
    pub policy: Option<Policy>,
    writing: Option<Writing>,
    /// How big the world on screen was the last time it was on the disk.
    bytes: Option<u64>,
    last: Option<SystemTime>,
    not_before: Option<Instant>,
    trouble: Option<String>,
    /// What has been told since one last worked, without its numbers: once is enough.
    told: Vec<String>,
}

struct Writing {
    saving: Saving,
    /// Nobody wants it any more.
    dropped: bool,
}

/// An autosave that's on the disk: when the world was saved, by the clock and by its own time, and
/// how big it is.
pub(crate) struct Done {
    pub let_go: Instant,
    pub time: f64,
    pub bytes: u64,
}

impl Autosave {
    /// Another world is on screen, which takes this many bytes, as far as that's known.
    pub fn another_world(&mut self, bytes: Option<u64>) {
        (self.bytes, self.last, self.not_before, self.trouble) = (bytes, None, None, None);
    }

    pub fn bytes(&self) -> Option<u64> {
        self.bytes
    }

    /// The world on screen has been saved, and takes this many bytes.
    pub fn takes(&mut self, bytes: u64) {
        self.bytes = Some(bytes);
    }

    /// The world on screen is as last saved by this one.
    pub fn kept(&mut self, d: &Done) {
        self.bytes = Some(d.bytes);
        self.last = SystemTime::now().checked_sub(d.let_go.elapsed());
    }

    /// Whether it's time.
    fn due(&self, p: &Policy, now: Instant, since: Since) -> bool {
        let gone = now.saturating_duration_since(since.at);
        let new_day = since.days > 0 && gone >= p.pause(self.bytes);
        let too_long = since.moved >= p.moved_on && gone >= p.latest;
        (new_day || too_long) && self.not_before.is_none_or(|t| now >= t)
    }

    /// Starts one if it's time. What to tell if there can't be one, the first time.
    pub fn start_if_due(&mut self, sim: &mut Sim, since: Since) -> Option<String> {
        let p = self.policy.as_ref()?;
        let now = Instant::now();
        if self.writing.is_some() || !self.due(p, now, since) {
            return None;
        }
        let begun = match p.no_room(self.bytes, disk_free(&p.dir), memory_free()) {
            Some(why) => Err(why),
            None => save::begin_quietly(sim, &named(&p.dir, NAME), p.keep_free).map_err(|e| format!("Autosave failed: {e}")),
        };
        match begun {
            Ok(saving) => {
                self.writing = Some(Writing { saving, dropped: false });
                None
            }
            Err(why) => self.failed(why),
        }
    }

    /// Takes in the one being written once it's done, or now if it's to `wait`: it, if it worked,
    /// or else what to tell.
    pub fn take(&mut self, wait: bool) -> Option<Result<Done, String>> {
        if !self.writing.as_ref().is_some_and(|w| wait || w.saving.is_finished()) {
            return None;
        }
        let Writing { saving, dropped } = self.writing.take()?;
        let (held, let_go, time, raw) = (saving.held, saving.let_go, saving.time, saving.raw);
        match saving.wait() {
            Ok((path, bytes)) => {
                tell(&format!(
                    "autosaved {} ({:.1} MB, {:.1} uncompressed; the world waited {:.2} s, writing took {:.1} s more)",
                    path.display(),
                    bytes as f64 / 1e6,
                    raw as f64 / 1e6,
                    held.as_secs_f32(),
                    let_go.elapsed().as_secs_f32()
                ));
                for old in path.parent().into_iter().flat_map(|dir| OLD_NAMES.map(|n| named(dir, n))) {
                    let _ = std::fs::remove_file(old);
                }
                self.told.clear();
                (self.trouble, self.not_before) = (None, None);
                Some(Ok(Done { let_go, time, bytes }))
            }
            Err(_) if dropped => None,
            Err(e) => self.failed(format!("Autosave failed: {e}")).map(Err),
        }
    }

    /// There can't be one just now. What to tell, unless it's been told.
    fn failed(&mut self, why: String) -> Option<String> {
        self.not_before = self.policy.as_ref().map(|p| Instant::now() + p.again);
        self.trouble = Some(why.clone());
        let gist: String = why.chars().filter(|c| !c.is_ascii_digit()).collect();
        if self.told.contains(&gist) {
            return None;
        }
        self.told.push(gist);
        Some(why)
    }

    /// Nobody wants the one being written: somebody has seen to the world, or parted with it.
    pub fn drop_it(&mut self) {
        if let Some(w) = &mut self.writing {
            w.dropped = true;
            w.saving.stop();
        }
    }

    /// The one being written is wanted at once.
    pub fn hurry(&self) {
        if let Some(w) = &self.writing {
            w.saving.hurry();
        }
    }

    pub fn status(&self, since: Since, paused: bool) -> Status {
        let Some(p) = &self.policy else {
            return Status::default();
        };
        let now = Instant::now();
        let pause = p.pause(self.bytes);
        let next = if since.days > 0 {
            let by = since.at + pause;
            Some(Next::In(self.not_before.map_or(by, |t| t.max(by)).saturating_duration_since(now).as_secs_f32()))
        } else {
            (!paused || since.moved >= p.moved_on).then_some(Next::Day(since.today + 1))
        };
        Status {
            on: true,
            last: self.last,
            next,
            pause: pause.as_secs_f32(),
            bytes: self.bytes,
            trouble: self.trouble.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1_000_000;

    fn policy() -> Policy {
        Policy::new(PathBuf::from("/nowhere/autosaves"))
    }

    #[test]
    fn it_is_saved_whenever_a_day_begins() {
        let (p, start) = (policy(), Instant::now());
        let at = |minutes: f64| start + Duration::from_secs_f64(60.0 * minutes);
        let since = |days: u64, moved: f64| Since { at: start, moved, today: 4 + days, days };
        let of = |mb: u64| Autosave { bytes: Some(mb * MB), policy: Some(policy()), ..Default::default() };
        for mb in [8, 650, 3500, 4500] {
            assert!(!of(mb).due(&p, at(15.0), since(0, 890.0)), "{mb} MB: it's still the same day");
            assert!(of(mb).due(&p, at(15.0), since(1, 900.0)), "{mb} MB: a new one, at real time");
        }
        // Soon after it was loaded or saved by hand, or at speed: the disk isn't written to all the
        // time.
        assert!(!of(8).due(&p, at(0.9), since(1, 5.0)) && of(8).due(&p, at(1.0), since(1, 5.0)));
        assert!(of(650).due(&p, at(15.0 / 8.0), since(1, 900.0)), "8 times real time");
        assert!(!of(650).due(&p, at(1.0), since(3, 2700.0)) && of(650).due(&p, at(2.0), since(6, 5400.0)));
        assert!(!of(4500).due(&p, at(7.5), since(1, 900.0)) && of(4500).due(&p, at(15.0), since(2, 1800.0)));
        // Within the hour, if the day takes longer, unless it's paused all the while.
        assert!(!of(3500).due(&p, at(59.0), since(0, 800.0)) && of(3500).due(&p, at(60.0), since(0, 800.0)));
        assert!(!of(3500).due(&p, at(600.0), since(0, 59.0)));
        assert!(of(3500).due(&p, at(60.0), since(0, f64::INFINITY)), "paused, but changed by hand");
        // It failed a moment ago.
        let a = Autosave { not_before: Some(at(20.0)), ..of(8) };
        assert!(!a.due(&p, at(15.0), since(1, 900.0)) && a.due(&p, at(20.0), since(1, 900.0)));

        let next = |days, moved, paused| of(8).status(since(days, moved), paused).next;
        assert_eq!(next(0, 100.0, false), Some(Next::Day(5)));
        assert_eq!((next(0, 0.0, true), next(0, 100.0, true)), (None, Some(Next::Day(5))));
        assert!(matches!(next(1, 900.0, false), Some(Next::In(s)) if (50.0..=60.0).contains(&s)));
        assert_eq!(Autosave::default().status(since(0, 100.0), false), Status::default(), "it's off");
    }

    #[test]
    fn it_leaves_room_and_says_why_once() {
        let p = policy();
        let gb = |n: u64| Some(n * 1000 * MB);
        assert_eq!(p.no_room(Some(3600 * MB), gb(24), gb(8)), None);
        assert_eq!(p.no_room(Some(3600 * MB), None, None), None, "who knows");
        assert_eq!(
            p.no_room(Some(3600 * MB), gb(22), gb(8)).unwrap(),
            "Not autosaving: the disk has only 22 GB free. This world takes 3.6 GB, and evolve leaves 20 GB free"
        );
        assert_eq!(p.no_room(None, gb(18), gb(8)).unwrap(), "Not autosaving: the disk has only 18 GB free. evolve leaves 20 GB free");
        assert_eq!(p.no_room(Some(3600 * MB), gb(24), gb(5)).unwrap(), "Not autosaving: only 5.0 GB of memory free. This world takes 7.2 GB while it's saved");
        assert!(Policy { keep_free: u64::MAX, ..p.clone() }.no_room(Some(1), gb(9000), None).is_some());

        let mut a = Autosave { policy: Some(p.clone()), ..Default::default() };
        let full = |n| p.no_room(None, gb(n), None).unwrap();
        assert!(a.failed(full(18)).is_some());
        assert!(a.failed(full(17)).is_none(), "the same but for its numbers");
        assert!(a.trouble.as_ref().unwrap().contains("17 GB") && a.not_before.is_some());
        assert!(a.failed("Autosave failed: the disk is gone".into()).is_some());
        assert!(a.failed(full(16)).is_none());
    }

    #[test]
    fn autosaves_are_known_by_their_names() {
        let (saves, dir) = (Path::new("/s"), folder(Path::new("/s")));
        // (The numbered ones are an older evolve's.)
        for one in ["autosave.evo", "autosave-1.evo", "autosave-2.evo"] {
            assert!(is_autosave(&dir.join(one)) && !is_autosave(&saves.join(one)), "{one}");
        }
        for not in ["autosave-3.evo", "world.evo", "autosave.txt", "session"] {
            assert!(!is_autosave(&dir.join(not)), "{not}");
        }
    }
}
