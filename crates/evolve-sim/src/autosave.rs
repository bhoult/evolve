//! Saves the world on screen by itself every so often, so that a power cut, a crash or a killed
//! app costs an hour of it at most. The app asks for it (`Control::Autosave`); the headless runner
//! and tests don't, and do without.
//!
//! Nobody waits for an autosave and nobody is told, unless there can't be one. It goes to one of
//! two files in a folder of its own, in place of the older, so it can't replace anything somebody
//! saved. Whoever saves the world, loads another, starts a new one or quits doesn't wait for one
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
    /// However small the world, not sooner than this after it was last kept (saved or loaded)...
    pub soonest: Duration,
    /// ...and however big, not later.
    pub latest: Duration,
    /// In between, one save has the time it takes to write it at this many bytes a second.
    pub wear: f64,
    /// While somebody watches, it waits this much longer for them to look away, but never past
    /// `latest`.
    pub patience: Duration,
    /// How far the world must have moved on, s of its own time.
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
            // A small world is written in no time, but ten minutes of it are soon had again.
            soonest: minutes(10),
            // As much as anybody should lose of a world, however big.
            latest: minutes(60),
            // Flash wears by being written to. A megabyte a second is 86 GB a day, round the
            // clock: a disk rated for 600 TB takes that for 19 years. The 3.5 GB of a 5000-a-side
            // island come up every 58 minutes.
            wear: 1.0e6,
            // The world stops for a moment (a third of a second, for that island).
            patience: minutes(10),
            // Paused, it's the same world as last time. It's worth as much as one evolve is ended
            // in (`WORTH_RESCUING`).
            moved_on: 60.0,
            // It fails for want of room, mostly, which doesn't come back at once.
            again: minutes(5),
            // The disk is there for more than evolve. (The two kept and the one being written of
            // that island are 11 GB on top.)
            keep_free: 20_000_000_000,
            // The world's bytes are in memory while they're written: that island takes 6.6 GB more
            // until its 3.6 GB are on the disk.
            memory: 2.0,
        }
    }

    /// How long after it was last kept a world that takes this many bytes is saved again.
    pub fn every(&self, bytes: Option<u64>) -> Duration {
        let paced = Duration::from_secs_f64(bytes.unwrap_or(0) as f64 / self.wear);
        paced.max(self.soonest).min(self.latest)
    }

    /// The same with somebody watching.
    fn every_watched(&self, bytes: Option<u64>) -> Duration {
        let every = self.every(bytes);
        (every + self.patience).min(self.latest).max(every)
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

/// How it stands with the world on screen, for the interface.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Status {
    pub on: bool,
    /// When the world was last saved so.
    pub last: Option<SystemTime>,
    /// Seconds until the next, unless the world stands still and there's nothing new to save.
    pub next_in: Option<f32>,
    /// How often a world of this size is saved, s, and its size, once that's known.
    pub every: f32,
    pub bytes: Option<u64>,
    /// Why the last one couldn't be made.
    pub trouble: Option<String>,
}

/// How many are kept: the last may be from just after things went wrong, and if the power goes
/// while one is replaced there's the other.
const KEPT: usize = 2;
const FOLDER: &str = "autosaves";

/// Where a folder of saves has its autosaves.
pub fn folder(saves: &Path) -> PathBuf {
    saves.join(FOLDER)
}

fn names(dir: &Path) -> impl Iterator<Item = PathBuf> {
    (1..=KEPT).map(move |k| dir.join(format!("autosave-{k}")).with_extension(save::EXTENSION))
}

/// Whether a save is one of them, by its name and folder.
pub fn is_autosave(path: &Path) -> bool {
    path.parent().is_some_and(|dir| dir.ends_with(FOLDER) && names(dir).any(|p| p == path))
}

/// Which of them is written next: one that isn't there, or else the older.
fn slot(dir: &Path) -> PathBuf {
    names(dir).min_by_key(|p| p.metadata().and_then(|m| m.modified()).ok()).expect("there are names")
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

    /// Whether it's time, for a world last kept `since` (by the clock, and by its own time).
    fn due(&self, p: &Policy, now: Instant, since: (Instant, f64), time: f64, watched: bool) -> bool {
        let every = if watched { p.every_watched(self.bytes) } else { p.every(self.bytes) };
        now.saturating_duration_since(since.0) >= every && time - since.1 >= p.moved_on && self.not_before.is_none_or(|t| now >= t)
    }

    /// Starts one if it's time. What to tell if there can't be one, the first time.
    pub fn start_if_due(&mut self, sim: &mut Sim, since: (Instant, f64), watched: bool) -> Option<String> {
        let p = self.policy.as_ref()?;
        let now = Instant::now();
        if self.writing.is_some() || !self.due(p, now, since, sim.time, watched) {
            return None;
        }
        let begun = match p.no_room(self.bytes, disk_free(&p.dir), memory_free()) {
            Some(why) => Err(why),
            None => save::begin_quietly(sim, &slot(&p.dir), p.keep_free).map_err(|e| format!("Autosave failed: {e}")),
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

    pub fn status(&self, since: (Instant, f64), time: f64, paused: bool, watched: bool) -> Status {
        let Some(p) = &self.policy else {
            return Status::default();
        };
        let now = Instant::now();
        let every = p.every(self.bytes);
        let by = since.0 + if watched { p.every_watched(self.bytes) } else { every };
        let by = self.not_before.map_or(by, |t| t.max(by));
        Status {
            on: true,
            last: self.last,
            next_in: (!paused || time - since.1 >= p.moved_on).then(|| by.saturating_duration_since(now).as_secs_f32()),
            every: every.as_secs_f32(),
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
    fn a_big_world_is_saved_less_often_and_within_the_hour() {
        let minutes = |mb: Option<u64>, watched: bool| {
            let bytes = mb.map(|m| m * MB);
            let every = if watched { policy().every_watched(bytes) } else { policy().every(bytes) };
            every.as_secs_f32() / 60.0
        };
        assert_eq!(minutes(None, false), 10.0);
        assert_eq!(minutes(Some(8), false), 10.0);
        assert_eq!(minutes(Some(1500), false), 25.0);
        assert!((58.0..59.0).contains(&minutes(Some(3500), false)));
        assert_eq!(minutes(Some(9000), false), 60.0);
        // In sight, it waits to be hidden.
        assert_eq!(minutes(Some(8), true), 20.0);
        assert_eq!(minutes(Some(3500), true), 60.0);
        assert_eq!(minutes(Some(9000), true), 60.0);
    }

    #[test]
    fn it_is_due_once_there_is_an_hour_of_it_to_lose() {
        let (p, start) = (policy(), Instant::now());
        let at = |minutes: u64| start + Duration::from_secs(60 * minutes);
        let mut a = Autosave { bytes: Some(3500 * MB), ..Default::default() };
        let since = (start, 1000.0);
        assert!(!a.due(&p, at(58), since, 9000.0, false));
        assert!(a.due(&p, at(59), since, 9000.0, false));
        assert!(!a.due(&p, at(59), since, 9000.0, true), "somebody watches");
        assert!(a.due(&p, at(60), since, 9000.0, true));
        assert!(!a.due(&p, at(600), since, 1059.0, false), "paused all the while");
        // Saved by hand, or loaded, meanwhile.
        assert!(!a.due(&p, at(60), (at(30), 5000.0), 9000.0, false));
        a.not_before = Some(at(64));
        assert!(!a.due(&p, at(60), since, 9000.0, false) && a.due(&p, at(64), since, 9000.0, false));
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
    fn the_older_of_the_two_is_replaced() {
        let saves = std::env::temp_dir().join(format!("evolve-slot-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&saves);
        let dir = folder(&saves);
        std::fs::create_dir_all(&dir).unwrap();
        let written = |age: u64| {
            let path = slot(&dir);
            let f = std::fs::File::create(&path).unwrap();
            f.set_modified(SystemTime::now() - Duration::from_secs(age)).unwrap();
            assert!(is_autosave(&path));
            path.file_name().unwrap().to_str().unwrap().to_string()
        };
        let all = [written(50), written(40), written(30), written(20), written(10)];
        assert_eq!(all, ["autosave-1.evo", "autosave-2.evo", "autosave-1.evo", "autosave-2.evo", "autosave-1.evo"]);
        for not in [saves.join("autosave-1.evo"), dir.join("autosave-3.evo"), dir.join("world.evo")] {
            assert!(!is_autosave(&not), "{not:?}");
        }
        std::fs::remove_dir_all(&saves).unwrap();
    }
}
