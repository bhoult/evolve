//! Runs the simulation on its own thread. The UI sends `Control`s in and reads the latest
//! `Snapshot` out, so a slow frame never stalls the world and a fast world never stalls the UI.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::autosave::{Autosave, Policy, Since, is_autosave};
use crate::commands::Command;
use crate::math::Vec3;
use crate::zoo::{Offers, RainDraw, SharedZoo, Zoo, ZooMeta};
use crate::islands::{Board, Pacer, WorkerCtl, Worker, WorldStatus, main_threads, migrate, trial_params, world_pool};
use crate::params::SimParams;
use crate::mcp::Reply;
use crate::save;
use crate::sim::Sim;
use crate::snapshot::{Highlight, HighlightKind, Snapshot};
use crate::stats::{GenePool, Sample};
use crate::terrain::Terrain;
use crate::wiring::{SketchLimits, Wiring};

pub enum Control {
    Sim(Command),
    Pause(bool),
    /// Multiple of real time; 0 runs as fast as the CPU allows.
    Speed(f32),
    StepOnce,
    Save(PathBuf),
    /// The app is going down and nobody chose that: saves the world among the rescued ones in this
    /// folder if there's anything to lose, and answers once that's done.
    Rescue(PathBuf, Sender<()>),
    /// Save the world on screen by itself every so often, on these terms; None (as it starts out)
    /// for not at all.
    Autosave(Option<Policy>),
    /// Whether anybody sees the world (as it starts out). While nobody does, less is done for the
    /// screen; the world goes on all the same.
    Watched(bool),
    Load(PathBuf),
    /// Load a world, then set these parameters on it (by name, as `--set` gives them). For the
    /// start: the world it replaces only keeps the place, and is never saved if the load fails.
    LoadWith(PathBuf, Vec<(String, String)>),
    NewWorld(Box<SimParams>),
    /// Put a living creature of this world in the zoo (pinned).
    ZooAdd(u64),
    /// Drop `count` copies of a zoo creature into a world, at `pos` (this world only) or a
    /// random spot.
    ZooDrop { id: u64, target: ZooTarget, pos: Option<[f32; 3]>, count: u32 },
    ZooRemove(u64),
    ZooPin(u64, bool),
    /// Keep only the best n zoo creatures (and the pinned ones).
    ZooKeepBest(usize),
    /// A question from the MCP server (see `mcp`) for world `world` (0 is this one).
    Ask { world: usize, ask: crate::mcp::Ask, reply: crate::mcp::Reply },
    /// How much of the selected creature's brain the brain view wants sketched; None while it's
    /// closed, so a big sketch costs nothing when nobody's looking.
    BrainView(Option<SketchLimits>),
    Quit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZooTarget {
    /// The world you're watching.
    This,
    /// Background world number k (1-based).
    World(usize),
    /// Every world.
    All,
}

/// Simulated seconds between the one-line summaries each world writes to stderr (the journal,
/// when the app runs as a service).
pub const LOG_EVERY: f64 = 600.0;

struct Shared {
    snapshot: Mutex<Arc<Snapshot>>,
    /// What the world is doing that holds it up (saving, loading), and since when, so the screen
    /// can say so rather than look frozen.
    busy: Mutex<Option<(String, Instant)>>,
    /// See `Keeping::stand_in`.
    stand_in: AtomicBool,
}

impl Shared {
    fn new() -> Self {
        Self { snapshot: Mutex::new(Arc::new(Snapshot::default())), busy: Mutex::new(None), stand_in: AtomicBool::new(false) }
    }

    fn busy(&self, what: Option<&str>) {
        if let Ok(mut b) = self.busy.lock() {
            *b = what.map(|w| (w.to_string(), Instant::now()));
        }
    }
}

pub struct Runner {
    tx: Sender<Control>,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Runner {
    pub fn start(sim: Sim) -> Self {
        Self::start_with(sim, Zoo::default_dir())
    }

    fn start_with(sim: Sim, zoo: PathBuf) -> Self {
        let (tx, rx) = mpsc::channel();
        let shared = Arc::new(Shared::new());
        let s2 = shared.clone();
        let thread = std::thread::Builder::new()
            .name("evolve-sim".into())
            .spawn(move || run(sim, rx, s2, Zoo::shared(zoo)))
            .expect("spawn sim thread");
        Self {
            tx,
            shared,
            thread: Some(thread),
        }
    }

    pub fn send(&self, c: Control) {
        let _ = self.tx.send(c);
    }

    pub fn command(&self, c: Command) {
        self.send(Control::Sim(c));
    }

    /// Another way in to the simulation thread, e.g. for the MCP server.
    pub fn sender(&self) -> Sender<Control> {
        self.tx.clone()
    }

    /// What holds the world up just now (saving, loading), and for how long so far.
    pub fn busy(&self) -> Option<(String, Duration)> {
        self.shared.busy.lock().ok()?.as_ref().map(|(w, t)| (w.clone(), t.elapsed()))
    }

    /// Whether the world on screen only keeps the place of one that didn't load.
    pub fn stand_in(&self) -> bool {
        self.shared.stand_in.load(Ordering::Relaxed)
    }

    pub fn snapshot(&self) -> Arc<Snapshot> {
        match self.shared.snapshot.lock() {
            Ok(s) => s.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// False once the simulation thread has stopped (it panicked: the reason is on stderr).
    pub fn alive(&self) -> bool {
        self.thread.as_ref().is_some_and(|t| !t.is_finished())
    }

    /// Ends the simulation, once a save under way is written. False if it had ended before, by a
    /// panic.
    pub fn stop(&mut self) -> bool {
        let _ = self.tx.send(Control::Quit);
        self.thread.take().is_none_or(|t| t.join().is_ok())
    }
}

impl Drop for Runner {
    fn drop(&mut self) {
        self.stop();
    }
}

struct Caches {
    terrain_version: u64,
    terrain: Arc<Terrain>,
    /// When the terrain was last copied out: creatures digging change it every tick, so the copy
    /// for the renderer is refreshed a few times a second at most.
    terrain_at: Instant,
    history_len: usize,
    history_time: f32,
    history: Arc<Vec<Sample>>,
}

impl Caches {
    fn new(sim: &Sim) -> Self {
        Self {
            terrain_version: sim.terrain.version,
            terrain: Arc::new(sim.terrain.clone()),
            terrain_at: Instant::now(),
            history_len: sim.history.len(),
            history_time: sim.history.last().map(|s| s.time).unwrap_or(-1.0),
            history: Arc::new(sim.history.clone()),
        }
    }

    /// Takes fresh copies of what changed; returns how long copying the terrain took, ms, if it
    /// was copied.
    fn refresh(&mut self, sim: &Sim, watching: Watching) -> Option<f32> {
        // The screen's copy of the ground: four times a second, less often on a big terrain (a
        // second at 5000 a side). The copy shares its layers with the world's until the world
        // changes one, which then copies just that layer (`terrain::Layer`).
        let points = sim.terrain.heights.len() as f32;
        let every = match watching {
            Watching::Yes => Duration::from_secs_f32((points / 25.0e6).max(0.25)),
            Watching::No => UNSEEN_GROUND,
            Watching::Again => Duration::ZERO,
        };
        let mut copied = None;
        if sim.terrain.version != self.terrain_version && self.terrain_at.elapsed() >= every {
            let start = Instant::now();
            self.terrain_version = sim.terrain.version;
            self.terrain = Arc::new(sim.terrain.clone());
            self.terrain_at = Instant::now();
            copied = Some(start.elapsed().as_secs_f32() * 1000.0);
        }
        let last = sim.history.last().map(|s| s.time).unwrap_or(-1.0);
        if sim.history.len() != self.history_len || last != self.history_time {
            self.history_len = sim.history.len();
            self.history_time = last;
            self.history = Arc::new(sim.history.clone());
        }
        copied
    }
}

/// Whether anybody sees the world, or does so again and mustn't see an old one.
#[derive(Clone, Copy, PartialEq)]
enum Watching {
    Yes,
    No,
    Again,
}

/// How often the screen is told of a world nobody sees: about as often as its window is drawn
/// (once a second), and for whoever asks for a picture over MCP.
const UNSEEN: Duration = Duration::from_millis(500);
/// And how often it gets the ground, which it wouldn't take in sooner (`HIDDEN_EVERY` in the app's
/// scene.rs). Each copy costs a big world more than itself: the water copies every layer it
/// changes that's still shared with the screen, 100 MB each at 5000 a side.
const UNSEEN_GROUND: Duration = Duration::from_secs(10);

/// How full GPU brain memory may get before it holds the brain price up like a busy GPU does (the
/// price rises while memory is fuller than this, and falls more slowly as memory nears it).
pub const MEMORY_TARGET: f32 = 0.9;

/// How much of a world may be lost with the app before it's worth rescuing: a save of a big one is
/// gigabytes, and one just started or loaded is as easily had again.
const WORTH_RESCUING: Duration = Duration::from_secs(60);

/// What becomes of the world on the disk.
struct Keeping {
    /// A save being compressed and written on other threads, and who asked for it (over MCP).
    saving: Option<(save::Saving, Option<Reply>)>,
    /// The saves it makes by itself. Kept apart, as nobody waits for those.
    autosave: Autosave,
    /// When the world was started or loaded, or last let go by a save that worked: what came after
    /// is only here.
    since: Instant,
    /// The world's own time then, s.
    since_time: f64,
    /// When somebody last changed it by hand.
    changed: Option<Instant>,
    /// The world only keeps the place of one that didn't load: saved, it would replace a real one.
    stand_in: bool,
}

impl Keeping {
    fn new(sim: &Sim) -> Self {
        Self { saving: None, autosave: Autosave::default(), since: Instant::now(), since_time: sim.time, changed: None, stand_in: false }
    }

    /// Another world has taken the place of the last: loaded from this file, or new.
    fn begin(&mut self, shared: &Shared, sim: &Sim, from: Option<&Path>, stand_in: bool) {
        (self.since, self.since_time, self.changed, self.stand_in) = (Instant::now(), sim.time, None, stand_in);
        self.autosave.another_world(from.and_then(|p| p.metadata().ok()).map(|m| m.len()));
        shared.stand_in.store(stand_in, Ordering::Relaxed);
    }

    /// The world as it was then is on the disk.
    fn kept(&mut self, let_go: Instant, time: f64) {
        (self.since, self.since_time) = (let_go, time);
    }

    /// Turns the world into bytes for a save (it waits for that) and leaves them to be written on
    /// other threads. A save still being written finishes first.
    fn save(&mut self, sim: &mut Sim, shared: &Shared, path: &Path, reply: Option<Reply>) {
        shared.busy(Some("Saving the world"));
        self.finish(sim);
        let begun = if self.stand_in {
            Err("this islet only stands in for the world that didn't load".to_string())
        } else if save::is_rescued(path) {
            Err(format!("worlds evolve rescues itself go by the name {}, pick another", path.file_stem().unwrap_or_default().display()))
        } else if is_autosave(path) {
            Err(format!("worlds evolve saves by itself go by the name {}, pick another", path.file_stem().unwrap_or_default().display()))
        } else {
            // (It would hold the same world, a little older.)
            self.autosave.drop_it();
            save::begin(sim, path)
        };
        match begun {
            Ok(s) => {
                let who = if reply.is_some() { "the MCP server" } else { "the app" };
                tell(&format!("the world waited {:.1} s to be saved, asked for by {who}, to {}", s.held.as_secs_f32(), path.display()));
                self.saving = Some((s, reply));
            }
            Err(e) => {
                report(sim, format!("Save failed: {e}"));
                if let Some(r) = reply {
                    let _ = r.send(Err(e));
                }
            }
        }
        shared.busy(None);
    }

    /// Waits for a save under way to be written, and says so in the log and to whoever asked for
    /// it. False if it failed.
    fn finish(&mut self, sim: &mut Sim) -> bool {
        let Some((saving, reply)) = self.saving.take() else {
            return true;
        };
        let (held, let_go, time) = (saving.held, saving.let_go, saving.time);
        let r = saving.wait().map(|(path, bytes)| {
            self.autosave.takes(bytes);
            format!(
                "{} ({:.1} MB; the world waited {:.1} s, writing took {:.1} s more)",
                path.display(),
                bytes as f64 / 1e6,
                held.as_secs_f32(),
                let_go.elapsed().as_secs_f32()
            )
        });
        match &r {
            Ok(m) => report(sim, format!("Saved {m}")),
            Err(e) => report(sim, format!("Save failed: {e}")),
        }
        let saved = r.is_ok();
        if saved {
            self.kept(let_go, time);
        }
        if let Some(reply) = reply {
            let _ = reply.send(r.map(|m| format!("saved {m}")));
        }
        saved
    }

    /// Before another world takes this one's place: finishes a save under way, and keeps what was
    /// said of it, which would go with the world. If it failed this world is nowhere else, so it
    /// had better stay.
    fn make_way(&mut self, sim: &mut Sim, events: &mut Vec<String>) -> Result<(), String> {
        self.autosave.drop_it();
        let saved = self.finish(sim);
        events.append(&mut sim.events);
        if saved { Ok(()) } else { Err("the world on screen couldn't be saved first, so it stays".into()) }
    }

    /// Takes in an autosave that's been written, or waits for one that's under way.
    fn autosaved(&mut self, sim: &mut Sim, wait: bool) {
        match self.autosave.take(wait) {
            // (Unless the world has been kept since, or it's of the one before.)
            Some(Ok(done)) if done.let_go > self.since => {
                self.autosave.kept(&done);
                self.kept(done.let_go, done.time);
            }
            Some(Err(why)) => report(sim, why),
            _ => {}
        }
    }

    /// What has become of the world since it was last kept.
    fn since_kept(&self, sim: &Sim) -> Since {
        let day = |time| crate::weather::day_number(&sim.params, time);
        let by_hand = self.changed.is_some_and(|c| c > self.since);
        Since {
            at: self.since,
            moved: if by_hand { f64::INFINITY } else { sim.time - self.since_time },
            today: day(sim.time),
            days: day(sim.time).saturating_sub(day(self.since_time)),
        }
    }

    /// Saves the world by itself, if that's wanted and it's time.
    fn save_by_itself(&mut self, sim: &mut Sim) {
        let since = self.since_kept(sim);
        if !self.stand_in
            && self.saving.is_none()
            && let Some(why) = self.autosave.start_if_due(sim, since)
        {
            report(sim, why);
        }
    }

    /// Finishes what's to be finished before the simulation ends.
    fn end(&mut self, sim: &mut Sim) {
        self.autosave.drop_it();
        self.finish(sim);
        // Its file is cleared away.
        self.autosaved(sim, true);
    }

    /// Why the world isn't worth rescuing, if it isn't.
    fn nothing_to_lose(&self, now: Instant) -> Option<&'static str> {
        if self.stand_in {
            Some("the one asked for didn't load")
        } else if now.saturating_duration_since(self.since) < WORTH_RESCUING && self.changed.is_none_or(|c| c < self.since) {
            Some("it was started, loaded or saved less than a minute ago")
        } else {
            None
        }
    }

    /// Saves the world among the rescued ones in `dir`, unless there's nothing to lose, and waits
    /// for it: the app is going down.
    fn rescue(&mut self, sim: &mut Sim, shared: &Shared, dir: &Path) {
        shared.busy(Some("Saving the world"));
        self.finish(sim);
        // Less is left to write of an autosave under way than there would be of a new save, so
        // that's the quickest way to have the world safe. What has happened since is then judged
        // like after any save, and rescued too if it's worth it and there's time.
        self.autosave.hurry();
        self.autosaved(sim, true);
        let room = |bytes| save::room_to_rescue(dir, bytes, crate::machine::disk_free(dir));
        let why_not = match self.nothing_to_lose(Instant::now()) {
            Some(why) => Some(why.to_string()),
            // (Not known before a new world's first save. Then it's tried.)
            None => self.autosave.bytes().and_then(|bytes| room(bytes).err()),
        };
        match why_not {
            Some(why) => tell(&format!("the world isn't saved before closing: {why}")),
            None => {
                tell("saving the world before closing (a big one takes a while)");
                match save::begin_rescue(sim, dir) {
                    Ok(s) => {
                        self.saving = Some((s, None));
                        self.finish(sim);
                    }
                    Err(e) => report(sim, format!("Save failed: {e}")),
                }
            }
        }
        shared.busy(None);
    }
}

/// A line in the app's log. (Not `eprintln!`, which panics when the terminal it goes to is gone:
/// the world must outlive that.)
pub(crate) fn tell(text: &str) {
    let _ = writeln!(std::io::stderr(), "evolve: {text}");
}

/// Says how a save went, on the screen and in the log.
fn report(sim: &mut Sim, text: String) {
    tell(&text);
    sim.log(text);
}

/// Moves a brain price on by `error` (how far over its GPU target, negative when under) for
/// `window` seconds: a factor of e in two minutes at full error, faster when over, so an
/// overloaded GPU is relieved quickly.
fn steer_price(price: f32, error: f32, window: f32) -> f32 {
    let rate = if error > 0.0 { 1.0 / 30.0 } else { 1.0 / 120.0 };
    (price * (error * window * rate).exp()).clamp(0.05, 20.0)
}

fn run(mut sim: Sim, rx: Receiver<Control>, shared: Arc<Shared>, zoo: SharedZoo) {
    let mut paused = false;
    let mut speed = 1.0f32;
    let mut pacer = Pacer::steady();
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    // Sized to what the background worlds leave, and made again when there are more or fewer.
    let mut pool_for = sim.params.parallel_worlds;
    let mut pool = world_pool("evolve-sim", main_threads(cores, pool_for as usize));
    let mut last_publish = Instant::now() - Duration::from_secs(1);
    let mut rate_window = (Instant::now(), 0u64);
    let mut steps_per_sec = 0.0f32;
    let mut cpu_percent = 0.0f32;
    let mut cpu_mark = (Instant::now(), crate::process_cpu_seconds().unwrap_or(0.0));
    let mut events: Vec<String> = Vec::new();
    let mut highlights: Arc<Vec<Highlight>> = Arc::default();
    // The brain sketch: what it was made to, when, and how long it took.
    let mut wiring: Option<(Arc<Wiring>, SketchLimits, Instant, Duration)> = None;
    let mut brain_view: Option<SketchLimits> = None;
    let mut caches = Caches::new(&sim);
    let mut step_once = false;
    let mut board: Board = Arc::new(Mutex::new(GenePool::default()));
    let mut workers: Vec<Worker> = Vec::new();
    // An experiment's arms (see `Worker::spawn_trial`), and a line on each: its world, name and
    // settings.
    let mut trials: Vec<Worker> = Vec::new();
    let mut experiment: Vec<String> = Vec::new();
    // The arms' own brain price (see the steering below).
    let mut trial_price = 1.0f32;
    let mut next_migration = sim.time;
    let mut world_epoch = 1u64;
    let mut next_zoo = sim.time + sim.params.zoo_interval as f64;
    let mut next_log = sim.time + LOG_EVERY;
    let mut zoo_cache: (u64, Arc<Vec<ZooMeta>>) = (0, Arc::new(Vec::new()));
    let zoo_dir = zoo.lock().map(|z| z.dir().display().to_string()).unwrap_or_default();
    // The zoo's disk work is done on other threads so the world doesn't stop for it: storing the
    // world's best, and reading a new rain sample after.
    let mut zoo_offer: Option<JoinHandle<()>> = None;
    let mut rain_draw: Option<JoinHandle<(u64, Vec<(crate::genome::Genome, u32)>)>> = None;
    let mut keeping = Keeping::new(&sim);
    let mut watching = Watching::Yes;
    // A world that hasn't started yet (not a loaded one) begins with zoo creatures.
    if sim.tick == 0 && sim.creatures.is_empty() {
        crate::zoo::seed_world(&zoo, &mut sim);
    }

    // Background worlds whose thread stopped, already reported.
    let mut reported_stopped: Vec<usize> = Vec::new();
    // Slow passes, how the time goes, and memory, for the journal.
    let mut journal = crate::journal::Journal::default();
    loop {
        journal.begin();
        if keeping.saving.as_ref().is_some_and(|(s, _)| s.is_finished()) {
            keeping.finish(&mut sim);
        }
        keeping.autosaved(&mut sim, false);
        // Background worlds must exist before commands that target them are handled.
        sync_workers(&mut workers, &sim, speed, paused, &board, &zoo);
        let mut reset_islands = false;
        // A new world asked for (by the New world button or the MCP server), started once the
        // messages are read.
        let mut new_world: Option<Box<SimParams>> = None;
        // Zoo creatures bound for background worlds go out after a new or loaded world has
        // restarted them, so a drop sent alongside a new world isn't lost with the old workers.
        let mut worker_drops: Vec<(ZooTarget, Box<crate::genome::Genome>, u32, u32)> = Vec::new();
        loop {
            match rx.try_recv() {
                Ok(Control::Quit) | Err(TryRecvError::Disconnected) => {
                    // Not quitting halfway through putting genomes in the zoo, or writing a save.
                    if let Some(h) = zoo_offer.take() {
                        let _ = h.join();
                    }
                    keeping.end(&mut sim);
                    crate::record::flush();
                    return;
                }
                Ok(Control::Sim(c)) => {
                    if !matches!(c, Command::Select(_)) {
                        keeping.changed = Some(Instant::now());
                    }
                    if let Command::SetParams(p) = &c {
                        for w in &workers {
                            w.send(WorkerCtl::Params(p.clone()));
                        }
                    }
                    sim.apply(c);
                }
                Ok(Control::Pause(p)) => {
                    paused = p;
                    // (An experiment's arms keep their own pace, but pause with the rest.)
                    workers.iter().chain(&trials).for_each(|w| w.send(WorkerCtl::Pause(p)));
                }
                Ok(Control::Speed(s)) => {
                    speed = s.max(0.0);
                    workers.iter().for_each(|w| w.send(WorkerCtl::Speed(speed)));
                }
                Ok(Control::StepOnce) => step_once = true,
                Ok(Control::BrainView(limits)) => brain_view = limits,
                Ok(Control::Save(path)) => keeping.save(&mut sim, &shared, &path, None),
                Ok(Control::Rescue(dir, done)) => {
                    keeping.rescue(&mut sim, &shared, &dir);
                    let _ = done.send(());
                }
                Ok(Control::Autosave(policy)) => keeping.autosave.policy = policy,
                Ok(Control::Watched(true)) if watching == Watching::No => watching = Watching::Again,
                Ok(Control::Watched(true)) => {}
                Ok(Control::Watched(false)) => watching = Watching::No,
                Ok(Control::Load(path)) => {
                    shared.busy(Some("Loading the world"));
                    // (A save still being written may be the one asked for.)
                    match keeping.make_way(&mut sim, &mut events).and_then(|()| save::load(&path)) {
                        Ok(loaded) => {
                            sim = loaded;
                            keeping.begin(&shared, &sim, Some(&path), false);
                            caches = Caches::new(&sim);
                            reset_islands = true;
                            sim.log(format!("Loaded {}", path.display()));
                            sim.record_event(format!("loaded from {}", path.display()));
                        }
                        Err(e) => sim.log(format!("Load failed: {e}")),
                    }
                    shared.busy(None);
                }
                Ok(Control::LoadWith(path, sets)) => {
                    shared.busy(Some("Loading the world"));
                    match keeping.make_way(&mut sim, &mut events).and_then(|()| save::load(&path)) {
                        Ok(mut loaded) => {
                            // Settings given with it override the loaded world's own.
                            let mut p = loaded.params.clone();
                            for (k, v) in &sets {
                                if let Err(e) = p.set_by_name(k, v) {
                                    loaded.log(format!("{k}: {e}"));
                                }
                            }
                            loaded.set_params(p);
                            sim = loaded;
                            keeping.begin(&shared, &sim, Some(&path), false);
                            caches = Caches::new(&sim);
                            reset_islands = true;
                            sim.log(format!("Loaded {}", path.display()));
                            sim.record_event(format!("loaded from {}", path.display()));
                        }
                        Err(e) => {
                            keeping.begin(&shared, &sim, None, true);
                            report(&mut sim, format!("Load failed: {e}"));
                        }
                    }
                    shared.busy(None);
                }
                Ok(Control::NewWorld(p)) => new_world = Some(p),
                Ok(Control::ZooAdd(cid)) => {
                    if let Some(c) = sim.creature(cid) {
                        let score = sim.life_score(c);
                        let source = format!("picked by hand, seed {}, {:.0} min", sim.params.seed, sim.time / 60.0);
                        let max = sim.params.zoo_max_entries as usize;
                        let added = zoo
                            .lock()
                            .map_err(|_| "zoo is unavailable".to_string())
                            .and_then(|mut z| z.add(&c.genome, score, c.generation, &source, true, max));
                        match added {
                            Ok(Some(_)) => sim.log(format!("Creature #{cid} is in the zoo")),
                            Ok(None) => sim.log(format!("Creature #{cid} was already in the zoo (now pinned)")),
                            Err(e) => sim.log(format!("Zoo: {e}")),
                        }
                    }
                }
                Ok(Control::ZooDrop { id, target, pos, count }) => {
                    let found = zoo.lock().map_err(|_| "zoo is unavailable".to_string()).and_then(|z| {
                        let meta = z.get(id).cloned().ok_or("no such zoo creature")?;
                        Ok((meta, z.genome(id)?))
                    });
                    match found {
                        Ok((meta, genome)) => {
                            let here = matches!(target, ZooTarget::This | ZooTarget::All);
                            if here {
                                keeping.changed = Some(Instant::now());
                                sim.drop_genome(&genome, meta.generation, pos.map(Vec3::from), count);
                            }
                            let worlds = sim.params.parallel_worlds as usize;
                            match target {
                                ZooTarget::World(k) if k == 0 || k > worlds => {
                                    sim.log(format!("Zoo: there is no background world {k}"));
                                    continue;
                                }
                                ZooTarget::This => {}
                                _ => worker_drops.push((target, Box::new(genome), meta.generation, count)),
                            }
                            let whom = match target {
                                ZooTarget::This => "this world".to_string(),
                                ZooTarget::World(k) => format!("background world {k}"),
                                ZooTarget::All => "every world".to_string(),
                            };
                            sim.log(format!("Dropped {count} x {} into {whom}", meta.name));
                        }
                        Err(e) => sim.log(format!("Zoo: {e}")),
                    }
                }
                Ok(Control::ZooRemove(id)) => {
                    if let Ok(mut z) = zoo.lock() {
                        let name = z.get(id).map(|e| e.name.clone()).unwrap_or_default();
                        match z.remove(id) {
                            Ok(()) => sim.log(format!("Zoo: {name} deleted (its genome is in the zoo's trash folder)")),
                            Err(e) => sim.log(format!("Zoo: {e}")),
                        }
                    }
                }
                Ok(Control::ZooKeepBest(n)) => {
                    if let Ok(mut z) = zoo.lock() {
                        match z.keep_best(n) {
                            Ok(gone) => sim.log(format!(
                                "Zoo: kept the best {n} and the pinned, {gone} deleted (their genomes are in the zoo's trash folder)"
                            )),
                            Err(e) => sim.log(format!("Zoo: {e}")),
                        }
                    }
                }
                Ok(Control::Ask { world, ask, reply }) => {
                    use crate::mcp::Ask;
                    match ask {
                        Ask::Worlds => {
                            let _ = reply.send(Ok((workers.len() + trials.len()).to_string()));
                        }
                        Ask::StartExperiment { arms, replicates, speed: pace } => {
                            let arms: Vec<(String, Vec<(String, String)>)> =
                                std::iter::once(("control".to_string(), Vec::new())).chain(arms).collect();
                            let n = arms.len() * replicates as usize;
                            let planned: Result<Vec<_>, String> = (0..replicates)
                                .flat_map(|r| arms.iter().map(move |arm| (r, arm)))
                                .map(|(r, (label, set))| {
                                    trial_params(&sim.params, r, set, n).map(|p| (r, label, set, p)).map_err(|e| format!("{label}: {e}"))
                                })
                                .collect();
                            match planned {
                                Err(e) => {
                                    let _ = reply.send(Err(format!("{e}; no experiment started")));
                                }
                                Ok(planned) => {
                                    trials.clear();
                                    experiment.clear();
                                    trial_price = sim.brain_price;
                                    let first = 1 + workers.len();
                                    for (k, (r, label, set, p)) in planned.into_iter().enumerate() {
                                        let index = first + k;
                                        let name = if replicates > 1 { format!("{label} #{}", r + 1) } else { label.clone() };
                                        let settings = if set.is_empty() {
                                            "the world on screen's settings".to_string()
                                        } else {
                                            set.iter().map(|(k, v)| format!("{k} = {v}")).collect::<Vec<_>>().join(", ")
                                        };
                                        experiment.push(format!("world {index}: {name}: {settings}"));
                                        trials.push(Worker::spawn_trial(index, p, name, sim.pool.clone(), pace, paused, zoo.clone()));
                                    }
                                    sim.log(format!("Experiment started: {} arms on {replicates} islands", arms.len()));
                                    sim.record_event(format!("experiment started: {}", experiment.join("; ")));
                                    let pace = if pace > 0.0 { format!("{pace}x real time") } else { "Max".to_string() };
                                    let _ = reply.send(Ok(format!(
                                        "{}\nEach runs at {pace}; experiment_report compares them.",
                                        experiment.join("\n")
                                    )));
                                }
                            }
                        }
                        Ask::StopExperiment => {
                            let had = trials.len();
                            trials.clear();
                            experiment.clear();
                            if had > 0 {
                                sim.log("Experiment stopped");
                                sim.record_event("experiment stopped");
                            }
                            let _ = reply.send(Ok(format!("stopped {had} experiment worlds")));
                        }
                        Ask::Experiment => {
                            let _ = reply.send(if experiment.is_empty() {
                                Err("no experiment is running (start_experiment starts one)".into())
                            } else {
                                Ok(experiment.join("\n"))
                            });
                        }
                        Ask::SetParam { name, value } => {
                            let mut p = sim.params.clone();
                            let before = sim.params_text(&name);
                            match p.set_by_name(&name, &value) {
                                Ok(()) => {
                                    for w in &workers {
                                        w.send(WorkerCtl::Params(Box::new(p.clone())));
                                    }
                                    sim.apply(Command::SetParams(Box::new(p)));
                                    sim.log(format!("{name} set to {value} (by the MCP server)"));
                                    let _ = reply.send(Ok(format!("was: {before}now: {}", sim.params_text(&name))));
                                }
                                Err(e) => {
                                    let _ = reply.send(Err(e));
                                }
                            }
                        }
                        Ask::SetParams(pairs) => {
                            let mut p = sim.params.clone();
                            match pairs.iter().try_for_each(|(k, v)| p.set_by_name(k, v)) {
                                Ok(()) => {
                                    for w in &workers {
                                        w.send(WorkerCtl::Params(Box::new(p.clone())));
                                    }
                                    sim.apply(Command::SetParams(Box::new(p)));
                                    let names: Vec<&str> = pairs.iter().map(|(k, _)| k.as_str()).collect();
                                    sim.log(format!("{} set (by the MCP server)", names.join(", ")));
                                    let now: String = names.iter().map(|k| sim.params_text(k)).collect();
                                    let _ = reply.send(Ok(format!("now:\n{now}")));
                                }
                                Err(e) => {
                                    let _ = reply.send(Err(format!("{e}; nothing was changed")));
                                }
                            }
                        }
                        Ask::RegenerateTerrain => {
                            let started = Instant::now();
                            sim.apply(Command::RegenerateTerrain);
                            let t = &sim.terrain;
                            let _ = reply.send(Ok(format!(
                                "the world on screen has new terrain: {} x {} samples over {:.0} m ({:.2} m apart), made in {:.1} s",
                                t.res,
                                t.res,
                                t.size,
                                t.size / (t.res - 1) as f32,
                                started.elapsed().as_secs_f32()
                            )));
                        }
                        Ask::NewWorld => {
                            new_world = Some(Box::new(sim.params.clone()));
                            let _ = reply.send(Ok("starting a new world with the current settings".into()));
                        }
                        // Answered once the file is written.
                        Ask::Save(path) => keeping.save(&mut sim, &shared, &path, Some(reply)),
                        // The world on screen leads with how fast it runs against real time.
                        Ask::Summary if world == 0 => {
                            let rate = steps_per_sec / crate::sim::TICKS_PER_SECOND as f32;
                            let how = if paused { " (paused)" } else if speed == 0.0 { " at Max" } else { "" };
                            let low = crate::low_priority::status().map(|s| format!(" ({s})")).unwrap_or_default();
                            let _ = reply.send(Ok(format!("{rate:.2}x real time{how}{low}; {}", sim.summary_line(600.0))));
                        }
                        Ask::Line { minutes } if world == 0 => {
                            let rate = steps_per_sec / crate::sim::TICKS_PER_SECOND as f32;
                            let low = crate::low_priority::status().map(|s| format!(" ({s})")).unwrap_or_default();
                            let _ = reply.send(Ok(format!("{rate:.2}x real time{low}; {}", sim.summary_line(minutes * 60.0))));
                        }
                        ask if world == 0 => sim.answer(ask, reply),
                        ask => match trials.iter().find(|t| t.index == world).or_else(|| workers.get(world - 1)) {
                            Some(w) if w.alive() => w.send(WorkerCtl::Ask(ask, reply)),
                            _ => {
                                let _ = reply.send(Err(format!("there is no background world {world} running")));
                            }
                        },
                    }
                }
                Ok(Control::ZooPin(id, pinned)) => {
                    if let Ok(mut z) = zoo.lock() {
                        z.set_pinned(id, pinned);
                    }
                }
                Err(TryRecvError::Empty) => break,
            }
        }
        if let Some(p) = new_world {
            shared.busy(Some("Starting a new world"));
            match keeping.make_way(&mut sim, &mut events) {
                Ok(()) => {
                    sim = Sim::new(*p);
                    keeping.begin(&shared, &sim, None, false);
                    crate::zoo::seed_world(&zoo, &mut sim);
                    caches = Caches::new(&sim);
                    reset_islands = true;
                    sim.log("New world");
                    sim.record_event("new world");
                }
                Err(e) => sim.log(format!("New world failed: {e}")),
            }
            shared.busy(None);
        }

        // Background worlds: restart them for a new or loaded world, and match the param.
        if reset_islands {
            world_epoch += 1;
            highlights = Arc::default();
            wiring = None;
            workers.clear();
            // An experiment was on the old world's settings and gene pool.
            if !trials.is_empty() {
                sim.log("Experiment stopped with the old world");
            }
            trials.clear();
            experiment.clear();
            board = Arc::new(Mutex::new(GenePool::default()));
            next_migration = sim.time;
        }
        sync_workers(&mut workers, &sim, speed, paused, &board, &zoo);
        if reset_islands {
            reported_stopped.clear();
        }
        for (target, genome, generation, count) in worker_drops {
            for (k, w) in workers.iter().enumerate() {
                if target == ZooTarget::All || target == ZooTarget::World(k + 1) {
                    w.send(WorkerCtl::Spawn { genome: genome.clone(), generation, count });
                }
            }
        }
        for (k, w) in workers.iter().enumerate() {
            if !w.alive() && !reported_stopped.contains(&k) {
                reported_stopped.push(k);
                sim.log(format!("Background world {} stopped with an error (see the terminal)", k + 1));
            }
        }

        keeping.save_by_itself(&mut sim);
        journal.mark("messages, loading and saving");
        if step_once {
            sim.step();
            rate_window.1 += 1;
            step_once = false;
        }
        let (before_steps, before_tick) = (Instant::now(), sim.tick);
        if sim.params.parallel_worlds != pool_for {
            pool_for = sim.params.parallel_worlds;
            pool = world_pool("evolve-sim", main_threads(cores, pool_for as usize));
        }
        let share = crate::low_priority::share();
        rate_window.1 += pacer.run(&mut sim, speed, paused, Duration::from_millis(30), Some(&pool));
        let stepping = before_steps.elapsed();
        let stepped = before_tick..sim.tick;
        journal.stepped();
        if reset_islands {
            next_zoo = sim.time + sim.params.zoo_interval as f64;
        }
        if sim.time >= next_zoo {
            if zoo_offer.as_ref().is_none_or(|h| h.is_finished()) {
                let (offers, zoo) = (Offers::of(&sim, 0), zoo.clone());
                zoo_offer = std::thread::Builder::new().name("evolve-zoo".into()).spawn(move || offers.give(&zoo)).ok();
            }
            next_zoo = sim.time + sim.params.zoo_interval as f64;
        }
        journal.mark("offering the zoo the best");
        if sim.time >= next_log {
            eprintln!("evolve world 0: {}", sim.summary_line(LOG_EVERY));
            next_log = sim.time + LOG_EVERY;
        }
        journal.mark("summing up");
        if sim.time >= next_migration {
            let interval = sim.params.migration_interval;
            migrate(&mut sim.pool, &board, interval, false);
            if rain_draw.is_none()
                && let Some(draw) = RainDraw::due(&zoo, &sim)
            {
                rain_draw = std::thread::Builder::new().name("evolve-rain-sample".into()).spawn(move || draw.read()).ok();
            }
            next_migration = sim.time + interval as f64;
        }
        if rain_draw.as_ref().is_some_and(|h| h.is_finished())
            && let Some(Ok(drawn)) = rain_draw.take().map(|h| h.join())
        {
            (sim.zoo_sample_version, sim.zoo_sample) = drawn;
        }
        journal.mark("trading genomes");

        let window = rate_window.0.elapsed().as_secs_f32();
        if window >= 0.5 {
            // Steer the price of brains toward the GPU target, judged at Max speed only: at a
            // set speed the GPU idles by design, and so it does slowed down in low priority mode
            // (where a falling price would grow brains because other programs were busy).
            let steering = speed == 0.0 && !paused && sim.params.gpu_target > 0.0 && sim.brains.is_some() && share >= 1.0;
            let busy_of = |ws: &[Worker]| -> f32 {
                ws.iter().filter(|w| w.alive()).filter_map(|w| w.status.lock().ok().map(|s| s.gpu_busy)).sum()
            };
            // Brain memory full counts as busy too: brains that don't fit are trimmed, so their
            // price mustn't fall for want of GPU time while there's no room for them (it sat at
            // the floor with memory 105% full, and brains grew into halving).
            let fill_of = |ws: &[Worker]| -> f32 {
                ws.iter().filter(|w| w.alive()).filter_map(|w| w.status.lock().ok().map(|s| s.memory_fill)).fold(0.0, f32::max)
            };
            let busy = sim.perf.gpu_busy + busy_of(&workers);
            if steering {
                let fill = sim.brain_memory_fill().max(fill_of(&workers));
                let error = (busy - sim.params.gpu_target).max(fill - MEMORY_TARGET);
                sim.brain_price = steer_price(sim.brain_price, error, window);
                sim.gpu_headroom = -error;
            } else {
                sim.gpu_headroom = 0.0;
                if sim.params.gpu_target <= 0.0 {
                    sim.brain_price = 1.0;
                }
            }
            for w in &workers {
                w.send(WorkerCtl::BrainPrice(sim.brain_price, sim.gpu_headroom));
            }
            // An experiment's arms have a price of their own, steered into the GPU time this world
            // and its islands leave (a twentieth at least). Counted in with this world's, their
            // load made brains here 15 times dearer, and this world's brains shrank to a quarter.
            if !trials.is_empty() && !paused && sim.params.gpu_target > 0.0 && share >= 1.0 {
                let room = (sim.params.gpu_target - busy).max(0.05);
                let error = (busy_of(&trials) - room).max(fill_of(&trials) - MEMORY_TARGET);
                trial_price = steer_price(trial_price, error, window);
                for w in &trials {
                    w.send(WorkerCtl::BrainPrice(trial_price, -error));
                }
            }
            // Smoothed over a second or two, so the speed shown doesn't flicker with each
            // half-second's luck.
            let rate = rate_window.1 as f32 / window;
            steps_per_sec = if steps_per_sec <= 0.0 { rate } else { steps_per_sec + (rate - steps_per_sec) * 0.3 };
            crate::machine::report_speed(steps_per_sec / crate::sim::TICKS_PER_SECOND as f32);
            rate_window = (Instant::now(), 0);
            if let Some(now) = crate::process_cpu_seconds() {
                let (at, before) = cpu_mark;
                cpu_percent = ((now - before) / at.elapsed().as_secs_f64() * 100.0) as f32;
                cpu_mark = (Instant::now(), now);
            }
        }

        // Slowed down in low priority mode, the screen is fed less often too (it draws less often).
        let every = Duration::from_secs_f32(0.015 / share.max(crate::low_priority::FLOOR));
        let every = match watching {
            Watching::Yes => every,
            Watching::No => every.max(UNSEEN),
            Watching::Again => Duration::ZERO,
        };
        if last_publish.elapsed() >= every {
            last_publish = Instant::now();
            events.append(&mut sim.events);
            if events.len() > 8 {
                events.drain(..events.len() - 8);
            }
            if !sim.highlights.is_empty() {
                // Impacts are many and only matter for sound; keep them from crowding out births
                // and kills by keeping the latest of each separately.
                let all: Vec<Highlight> = highlights.iter().copied().chain(sim.highlights.drain(..)).collect();
                let frequent = |h: &Highlight| matches!(h.kind, HighlightKind::Impact | HighlightKind::Call);
                let latest = |impacts: bool, n: usize| {
                    let v: Vec<Highlight> = all.iter().filter(|h| frequent(h) == impacts).copied().collect();
                    v[v.len().saturating_sub(n)..].to_vec()
                };
                let mut h = latest(false, 64);
                h.extend(latest(true, 48));
                h.sort_by_key(|h| h.seq);
                highlights = Arc::new(h);
            }
            let publish = Instant::now();
            if let Some(ms) = caches.refresh(&sim, watching) {
                sim.perf.terrain_copy_ms += (ms - sim.perf.terrain_copy_ms) * 0.2;
            }
            journal.mark("copying the ground for the screen");
            let mut snap = sim.snapshot(caches.terrain.clone(), caches.history.clone());
            let ms = publish.elapsed().as_secs_f32() * 1000.0;
            sim.perf.publish_ms += (ms - sim.perf.publish_ms) * 0.05;
            // The brain sketch is redone once a second while the brain view is open (learning
            // moves the weights), and at once for another creature. Every neuron and 100,000
            // connections of a big brain hold the world up a while, so a sketch is never
            // redone sooner than ten times as long as it took (and new limits from a slider
            // being dragged wait a moment).
            if let Some(limits) = brain_view
                && let Some(sel) = snap.selected.as_mut()
            {
                let stale = wiring.as_ref().is_none_or(|(w, made_to, at, took)| {
                    let every = match watching {
                        Watching::No => UNSEEN_GROUND,
                        _ if *made_to == limits => Duration::from_secs(1),
                        _ => Duration::from_millis(200),
                    };
                    w.creature != sel.id || at.elapsed() > every.max(*took * 10)
                });
                if stale && let Some(c) = sim.creature(sel.id) {
                    let start = Instant::now();
                    let w = pool.install(|| crate::wiring::sketch(c, limits));
                    wiring = Some((Arc::new(w), limits, Instant::now(), start.elapsed()));
                }
                if let Some((w, ..)) = &wiring {
                    sel.wiring = w.clone();
                }
            } else {
                wiring = None;
            }
            snap.paused = paused;
            snap.speed = speed;
            snap.steps_per_sec = steps_per_sec;
            snap.cpu_percent = cpu_percent;
            snap.low_priority = crate::low_priority::status();
            snap.autosave = keeping.autosave.status(keeping.since_kept(&sim), paused);
            snap.world_epoch = world_epoch;
            // Not waiting while the zoo is being written to: the list on screen catches up later.
            if let Ok(z) = zoo.try_lock()
                && z.version != zoo_cache.0
            {
                zoo_cache = (z.version, Arc::new(z.entries.clone()));
            }
            snap.zoo = zoo_cache.1.clone();
            snap.zoo_dir = zoo_dir.clone();
            snap.events = events.clone();
            snap.highlights = highlights.clone();
            snap.worlds = std::iter::once(WorldStatus::of(0, &sim, steps_per_sec))
                .chain(workers.iter().chain(&trials).filter_map(|w| {
                    let mut s = w.status.lock().ok()?.clone();
                    s.stopped = !w.alive();
                    Some(s)
                }))
                .collect();
            if let Ok(mut s) = shared.snapshot.lock() {
                *s = Arc::new(snap);
            }
            if watching == Watching::Again {
                watching = Watching::Yes;
            }
        }
        journal.mark("the screen");
        journal.end(&mut sim, stepped.end - stepped.start, stepping, share);

        if paused || speed > 0.0 || share < 1.0 {
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}

/// Starts or stops background worlds to match the `parallel_worlds` param.
fn sync_workers(workers: &mut Vec<Worker>, sim: &Sim, speed: f32, paused: bool, board: &Board, zoo: &SharedZoo) {
    let want = sim.params.parallel_worlds as usize;
    while workers.len() > want {
        workers.pop();
    }
    while workers.len() < want {
        let index = workers.len() + 1;
        workers.push(Worker::spawn(index, sim.params.clone(), speed, paused, board.clone(), zoo.clone()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn islet() -> SimParams {
        SimParams { world_size: 60.0, terrain_resolution: 33, min_population: 0, parallel_worlds: 0, ..SimParams::default() }
    }

    /// An empty folder of this test's own, and what's in it later.
    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("evolve-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn files(dir: &Path) -> Vec<String> {
        let mut all: Vec<String> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.file_name().into_string().unwrap()).collect();
        all.sort();
        all
    }

    /// Saves without a pause, as long as the world moves on.
    fn eager(saves: &Path) -> Policy {
        let none = Duration::ZERO;
        Policy { soonest: none, latest: none, moved_on: 0.01, keep_free: 0, memory: 0.0, ..Policy::new(crate::autosave::folder(saves)) }
    }

    /// Whatever somebody does with the world while an autosave is being written: they don't wait
    /// for it (held up here, it would never end), and nothing is lost.
    #[test]
    fn an_autosave_is_in_nobodys_way() {
        let saves = folder("autosave-way");
        let autosaves = crate::autosave::folder(&saves);
        std::fs::create_dir_all(&autosaves).unwrap();
        let (quicksave, hold) = (saves.join("quicksave.evo"), autosaves.join("hold"));
        let (mut sim, shared) = (Sim::new(islet()), Shared::new());
        let mut k = Keeping::new(&sim);
        k.autosave.policy = Some(eager(&saves));
        std::fs::write(&hold, "").unwrap();
        let begin = |k: &mut Keeping, sim: &mut Sim| {
            (0..10).for_each(|_| sim.step());
            k.save_by_itself(sim);
            k.autosaved(sim, false);
            let start = Instant::now();
            while !files(&autosaves).iter().any(|f| f.ends_with(".tmp")) {
                assert!(start.elapsed().as_secs() < 30, "none begun: {:?}", sim.events);
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        // Saved by hand: that's the one that counts.
        begin(&mut k, &mut sim);
        k.save(&mut sim, &shared, &quicksave, None);
        assert!(k.saving.is_some() && k.finish(&mut sim) && k.since_time == sim.time);
        k.autosaved(&mut sim, true);
        assert_eq!((files(&autosaves), files(&saves)), (vec!["hold".to_string()], vec!["autosaves".to_string(), "quicksave.evo".into()]));
        assert_eq!(sim.events.len(), 1, "a word on the save, none on the other: {:?}", sim.events);
        // Another world loaded, or quit by choice.
        begin(&mut k, &mut sim);
        k.make_way(&mut sim, &mut Vec::new()).unwrap();
        k.autosaved(&mut sim, true);
        begin(&mut k, &mut sim);
        k.end(&mut sim);
        assert_eq!(files(&autosaves), ["hold"]);
        // Ended by something else: it's finished, held up or not, and that's the world safe...
        begin(&mut k, &mut sim);
        k.rescue(&mut sim, &shared, &saves);
        assert_eq!((files(&autosaves), files(&saves).len()), (vec!["autosave.evo".to_string(), "hold".into()], 2));
        let saved_at = |sim: &Sim| assert_eq!(save::load(&autosaves.join("autosave.evo")).unwrap().time, sim.time);
        saved_at(&sim);
        // ...but for what was done by hand since.
        begin(&mut k, &mut sim);
        let begun = sim.time;
        sim.step();
        k.changed = Some(Instant::now());
        k.rescue(&mut sim, &shared, &saves);
        assert_eq!(files(&autosaves), ["autosave.evo", "hold"], "in place of the last");
        assert_eq!(save::load(&autosaves.join("autosave.evo")).unwrap().time, begun);
        assert_eq!(save::load(&saves.join("rescued.evo")).unwrap().time, sim.time);
        // A world that only stands in for another isn't saved, nor is one that's being saved.
        (0..10).for_each(|_| sim.step());
        k.stand_in = true;
        k.save_by_itself(&mut sim);
        k.stand_in = false;
        k.save(&mut sim, &shared, &quicksave, None);
        k.save_by_itself(&mut sim);
        assert!(k.autosave.take(true).is_none());
        // Nor can anybody take their names.
        k.save(&mut sim, &shared, &autosaves.join("autosave.evo"), None);
        assert!(sim.events.last().unwrap().starts_with("Save failed: worlds evolve saves by itself"), "{:?}", sim.events);
        std::fs::remove_dir_all(&saves).unwrap();
    }

    #[test]
    fn an_autosave_that_fails_costs_the_world_nothing() {
        let saves = folder("autosave-fails");
        let autosaves = crate::autosave::folder(&saves);
        // It's written, but can't be put in its place.
        std::fs::create_dir_all(autosaves.join("autosave.evo/x")).unwrap();
        std::fs::write(autosaves.join("autosave-2.evo"), "an older evolve's").unwrap();
        let mut sim = Sim::new(islet());
        let mut k = Keeping::new(&sim);
        k.autosave.policy = Some(Policy { again: Duration::ZERO, ..eager(&saves) });
        for _ in 0..3 {
            (0..10).for_each(|_| sim.step());
            k.save_by_itself(&mut sim);
            k.autosaved(&mut sim, true);
        }
        // No room for one: it isn't begun.
        k.autosave.policy = Some(Policy { again: Duration::ZERO, keep_free: u64::MAX, ..eager(&saves) });
        for _ in 0..3 {
            (0..10).for_each(|_| sim.step());
            k.save_by_itself(&mut sim);
            assert!(k.autosave.take(true).is_none());
        }
        assert_eq!(files(&autosaves), ["autosave-2.evo", "autosave.evo"], "the last there was is still there");
        assert_eq!(k.since_time, 0.0, "nothing is kept");
        assert!(sim.terrain.res == 33 && sim.shards.len() == Sim::new(islet()).shards.len());
        let said: Vec<&str> = sim.events.iter().filter_map(|e| e.get(..15)).collect();
        assert_eq!(said, ["Autosave failed", "Not autosaving:"], "{:?}", sim.events);
        std::fs::remove_dir_all(&saves).unwrap();
    }

    /// The whole of it, on the runner's own thread.
    #[test]
    fn a_world_saves_itself_when_asked_to() {
        let saves = folder("autosave-runner");
        let autosaves = crate::autosave::folder(&saves);
        let runner = Runner::start_with(Sim::new(islet()), saves.join("zoo"));
        let wait = |ok: &dyn Fn(&Snapshot) -> bool| {
            let start = Instant::now();
            loop {
                let s = runner.snapshot();
                if ok(&s) {
                    return s;
                }
                assert!(start.elapsed().as_secs() < 60, "{:?} {:?}", s.events, s.autosave);
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        wait(&|s| s.time > 0.5);
        assert!(!autosaves.exists() && !runner.snapshot().autosave.on, "nobody asked");
        runner.send(Control::Autosave(Some(eager(&saves))));
        let first = wait(&|s| s.autosave.last.is_some()).autosave.last;
        let s = wait(&|s| s.autosave.last > first);
        assert!(s.autosave.on && s.autosave.bytes.is_some() && s.events.is_empty(), "done without a word: {:?}", s.events);
        runner.send(Control::Autosave(None));
        wait(&|s| !s.autosave.on && s.autosave.last.is_none());
        drop(runner);
        assert_eq!(files(&autosaves), ["autosave.evo"]);
        assert!(save::load(&autosaves.join("autosave.evo")).unwrap().time > 0.0);
        std::fs::remove_dir_all(&saves).unwrap();
    }

    /// Midnight comes, and again: each time the world is saved over the time before.
    #[test]
    fn a_new_day_is_saved_over_the_last() {
        let saves = folder("autosave-days");
        let autosaves = crate::autosave::folder(&saves);
        std::fs::create_dir_all(&autosaves).unwrap();
        // What an older evolve left there.
        for old in ["autosave-1.evo", "autosave-2.evo"] {
            std::fs::write(autosaves.join(old), "older").unwrap();
        }
        let mut sim = Sim::new(islet());
        sim.params.day_length = 30.0;
        let mut k = Keeping::new(&sim);
        k.autosave.policy = Some(Policy { latest: Duration::from_secs(3600), moved_on: 60.0, ..eager(&saves) });
        let mut saved = vec![];
        while sim.time < 90.0 {
            sim.step();
            k.save_by_itself(&mut sim);
            k.autosaved(&mut sim, true);
            if k.since_time > saved.last().map_or(0.0, |s: &(u64, f64)| s.1) {
                saved.push((crate::weather::day_number(&sim.params, sim.time), sim.time));
                assert_eq!(files(&autosaves), ["autosave.evo"]);
                assert_eq!(save::load(&autosaves.join("autosave.evo")).unwrap().time, sim.time);
            }
        }
        // Days turn at 20.4 s, 50.4 s and 80.4 s.
        assert_eq!(saved.iter().map(|s| s.0).collect::<Vec<_>>(), [2, 3, 4], "{saved:?}");
        assert!(saved.iter().zip([20.4, 50.4, 80.4]).all(|(s, t)| (s.1 - t).abs() < 0.1), "{saved:?}");
        std::fs::remove_dir_all(&saves).unwrap();
    }

    #[test]
    fn a_world_nobody_sees_is_told_of_less_often() {
        let saves = folder("unseen");
        let runner = Runner::start_with(Sim::new(islet()), saves.join("zoo"));
        let told_in = |secs: u64| {
            let (start, mut last, mut n) = (Instant::now(), runner.snapshot(), 0);
            while start.elapsed().as_secs() < secs {
                let s = runner.snapshot();
                n += !Arc::ptr_eq(&s, &last) as usize;
                last = s;
                std::thread::sleep(Duration::from_millis(2));
            }
            n
        };
        assert!(told_in(2) > 10);
        runner.send(Control::Watched(false));
        std::thread::sleep(Duration::from_millis(300));
        let n = told_in(3);
        assert!((1..=7).contains(&n), "{n}");
        runner.send(Control::Watched(true));
        assert!(told_in(2) > 10);
        drop(runner);
        // The ground, which the screen gets as it is the moment somebody looks.
        let mut sim = Sim::new(islet());
        let mut c = Caches::new(&sim);
        sim.terrain.version += 1;
        c.terrain_at = Instant::now().checked_sub(Duration::from_secs(5)).unwrap();
        assert!(c.refresh(&sim, Watching::No).is_none());
        assert!(c.refresh(&sim, Watching::Yes).is_some());
        sim.terrain.version += 1;
        assert!(c.refresh(&sim, Watching::Yes).is_none(), "just now");
        assert!(c.refresh(&sim, Watching::Again).is_some());
        std::fs::remove_dir_all(&saves).unwrap();
    }

    #[test]
    fn a_world_is_rescued_once_there_is_something_to_lose() {
        let start = Instant::now();
        let at = |s: u64| start + Duration::from_secs(s);
        let sim = Sim::new(islet());
        let mut k = Keeping { since: at(100), ..Keeping::new(&sim) };
        assert!(k.nothing_to_lose(at(130)).is_some());
        assert!(k.nothing_to_lose(at(160)).is_none());
        // Changed by hand, before it was last kept and after.
        k.changed = Some(at(90));
        assert!(k.nothing_to_lose(at(130)).is_some());
        assert_eq!((k.since_kept(&sim).at, k.since_kept(&sim).moved), (at(100), 0.0));
        k.changed = Some(at(110));
        assert!(k.nothing_to_lose(at(130)).is_none());
        assert_eq!((k.since_kept(&sim).moved, k.since_kept(&sim).days), (f64::INFINITY, 0), "the same day still");
        k.stand_in = true;
        assert!(k.nothing_to_lose(at(9000)).is_some());
    }

    /// Everything that puts another world in this one's place, with a save under way that works
    /// and one that fails; then the ways down.
    #[test]
    fn a_world_is_never_lost_to_a_save_that_failed() {
        let dir = std::env::temp_dir().join(format!("evolve-keeping-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // Written, but it can't be put in its place: there's a folder.
        let (good, bad) = (dir.join("good.evo"), dir.join("bad.evo"));
        std::fs::create_dir_all(&bad).unwrap();
        let params = islet();
        let runner = Runner::start_with(Sim::new(params.clone()), dir.join("zoo"));
        // Waits for these events, one right after another; returns which world it is by then.
        let said = |these: &[&str]| {
            let start = Instant::now();
            loop {
                let s = runner.snapshot();
                if s.events.windows(these.len()).any(|w| w.iter().zip(these).all(|(e, t)| e.starts_with(t))) {
                    return s.world_epoch;
                }
                assert!(start.elapsed().as_secs() < 60, "{these:?} didn't come: {:?}", s.events);
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        let new_world = || Control::NewWorld(Box::new(params.clone()));
        runner.send(Control::Save(good.clone()));
        assert_eq!(said(&["Saved "]), 1);
        runner.send(Control::Save(bad.clone()));
        runner.send(Control::Load(good.clone()));
        assert_eq!(said(&["Save failed", "Load failed: the world on screen couldn't be saved"]), 1);
        runner.send(Control::Save(bad.clone()));
        runner.send(new_world());
        assert_eq!(said(&["Save failed", "New world failed: the world on screen couldn't be saved"]), 1);
        // What came of the save is told even when its world is gone.
        runner.send(Control::Save(good.clone()));
        runner.send(new_world());
        assert_eq!(said(&["Saved ", "New world"]), 2);
        runner.send(Control::Save(good.clone()));
        runner.send(Control::Load(good.clone()));
        assert_eq!(said(&["Saved ", "Loaded "]), 3);

        let rescue = || {
            let (done, wait) = mpsc::channel();
            runner.send(Control::Rescue(dir.clone(), done));
            wait.recv().unwrap();
        };
        let rescued = dir.join("rescued.evo");
        rescue();
        assert!(!rescued.exists(), "just loaded");
        runner.command(Command::ClearPlants);
        rescue();
        assert_eq!(save::load(&rescued).unwrap().params.world_size, 60.0);
        rescue();
        assert!(!dir.join("rescued-2.evo").exists(), "nothing since the last one");
        runner.send(Control::Save(rescued.clone()));
        said(&["Save failed: worlds evolve rescues"]);
        // The world that was asked for at the start didn't load: this one is nobody's.
        assert!(!runner.stand_in());
        runner.send(Control::LoadWith(dir.join("none.evo"), Vec::new()));
        said(&["Load failed: open"]);
        assert!(runner.stand_in());
        let before = std::fs::read(&good).unwrap();
        runner.send(Control::Save(good.clone()));
        said(&["Save failed: this islet only stands in"]);
        assert!(std::fs::read(&good).unwrap() == before);
        runner.command(Command::ClearPlants);
        rescue();
        assert!(!dir.join("rescued-2.evo").exists());
        drop(runner);
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().filter(|e| e.path().extension().is_some_and(|x| x == "tmp")).collect();
        assert!(left.is_empty(), "{left:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
