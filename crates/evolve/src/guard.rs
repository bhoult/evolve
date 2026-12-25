//! Keeps the app alive when the window doesn't hand over the next picture to draw on, and saves
//! the world if the app must go down all the same.
//!
//! Bevy asks the window for a picture every frame, and panics when it gets none, which closes the
//! app and loses the world. A window nobody sees is given its pictures about a second apart,
//! though, and the graphics driver is allowed exactly a second for each, so every hidden second
//! was a race; a busy graphics card can lose it in plain sight. So Bevy's own system for it is run
//! inside a net here: a picture that comes too late costs its frame and nothing more.

use std::any::Any;
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind, set_hook, take_hook};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use bevy::ecs::schedule::ScheduleCleanupPolicy;
use bevy::prelude::*;
#[cfg(target_os = "linux")]
use bevy::render::renderer::RenderInstance;
use bevy::render::renderer::RenderDevice;
use bevy::render::view::{ExtractedWindows, WindowSurfaces, create_surfaces, prepare_view_attachments, prepare_view_targets, prepare_windows};
use bevy::render::{Render, RenderApp, RenderSystems};
use evolve_sim::{Control, Runner, save};

/// Added after every other plugin (see `finish`).
pub struct GuardPlugin;

impl Plugin for GuardPlugin {
    fn build(&self, _app: &mut App) {
        watch_panics();
    }

    /// Puts Bevy's system in the net. Last of all, when it's certain to be there and what the
    /// systems around it are made from is too.
    fn finish(&self, app: &mut App) {
        let Some(render) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        match render.remove_systems_in_set(Render, prepare_windows, ScheduleCleanupPolicy::RemoveSystemsOnly) {
            Ok(1) => {}
            other => {
                eprintln!("evolve: a window that's hidden may close the app: Bevy's part in it isn't where it was ({other:?})");
                return;
            }
        }
        render.init_resource::<Trouble>().add_systems(
            Render,
            (
                set_up_afresh.before(create_surfaces),
                // Where Bevy had it: after the window's surface has been set up, before the views
                // look for what to draw on.
                ask_the_window.after(create_surfaces).before(prepare_view_attachments).before(prepare_view_targets),
            )
                .in_set(RenderSystems::ManageViews),
        );
    }
}

/// How Bevy's panic for want of a picture starts, and what's in it when time ran out.
const NO_PICTURE: &str = "Couldn't get swap chain texture";
const TOO_LATE: &str = "timeout";
/// How long a window that fails otherwise is tried again before the app gives up, and the pause
/// between tries.
const GIVE_UP: Duration = Duration::from_secs(30);
const PAUSE: Duration = Duration::from_millis(100);
/// Without a late picture for this long, a window that's seen keeps up again.
const OVER: Duration = Duration::from_secs(10);

/// Whether nobody sees the window, as far as `log_slow_frames` can tell.
pub static UNSEEN: AtomicBool = AtomicBool::new(false);

/// What has gone wrong with asking the window for pictures.
#[derive(Resource, Default)]
struct Trouble {
    /// How many came too late, and when the first and the last of them did.
    late: usize,
    first: Option<Instant>,
    last: Option<Instant>,
    /// Since when every try has failed otherwise (the surface is lost, say).
    broken: Option<Instant>,
    /// The window's surface is to be set up afresh before the next try.
    afresh: bool,
}

/// What to do once the window has been asked.
#[derive(Debug, PartialEq)]
enum Next {
    /// Go on with the frame: with the picture, or without one, which draws nothing.
    GoOn,
    /// The same, after a pause.
    GoOnLater,
    /// Let the panic take its course.
    GiveUp,
}

impl Trouble {
    /// Takes in how asking went, at `now`: what the panic said, if it panicked. Says so in the
    /// log when trouble starts and when it's over, not every time.
    fn after(&mut self, said: Option<&str>, now: Instant, unseen: bool) -> Next {
        match said {
            None => {
                if let Some(since) = self.broken.take() {
                    eprintln!("evolve: the window can be drawn to again, after {:.1} s", (now - since).as_secs_f32());
                }
                if let (Some(first), Some(last)) = (self.first, self.last)
                    && !unseen
                    && now - last > OVER
                {
                    eprintln!("evolve: the window keeps up again: {} pictures came too late in {:.0} s", self.late, (last - first).as_secs_f32());
                    (self.late, self.first, self.last) = (0, None, None);
                }
                Next::GoOn
            }
            Some(s) if !s.starts_with(NO_PICTURE) => Next::GiveUp,
            Some(s) if s.contains(TOO_LATE) => {
                if self.late == 0 {
                    eprintln!("evolve: the window took over a second to be ready for a picture (it's hidden, or the graphics card is busy): left out, like any more of them");
                    self.first = Some(now);
                }
                self.late += 1;
                self.last = Some(now);
                self.broken = None;
                Next::GoOn
            }
            Some(s) => {
                let since = *self.broken.get_or_insert_with(|| {
                    eprintln!("evolve: the window can't be drawn to: trying again for {} s ({s})", GIVE_UP.as_secs());
                    now
                });
                if now - since > GIVE_UP {
                    eprintln!("evolve: the window still can't be drawn to, giving up: {s}");
                    return Next::GiveUp;
                }
                self.afresh = true;
                Next::GoOnLater
            }
        }
    }
}

/// Runs `prepare_windows` in the net. It panics before it has changed anything, so what's left is
/// a window without a picture, which the rest of the frame knows: the same as after a resize.
fn ask_the_window(
    windows: ResMut<ExtractedWindows>,
    surfaces: ResMut<WindowSurfaces>,
    device: Res<RenderDevice>,
    #[cfg(target_os = "linux")] instance: Res<RenderInstance>,
    mut trouble: ResMut<Trouble>,
) {
    in_the_net(
        || {
            prepare_windows(
                windows,
                surfaces,
                device,
                #[cfg(target_os = "linux")]
                instance,
            )
        },
        &mut trouble,
    );
}

fn in_the_net(ask: impl FnOnce(), trouble: &mut Trouble) {
    IN_THE_NET.set(true);
    let result = catch_unwind(AssertUnwindSafe(ask));
    IN_THE_NET.set(false);
    let panic = result.err();
    let next = trouble.after(panic.as_ref().map(|p| said(&**p)), Instant::now(), UNSEEN.load(Ordering::Relaxed));
    match (next, panic) {
        (Next::GiveUp, Some(p)) => {
            CRASHED.store(true, Ordering::Relaxed);
            resume_unwind(p);
        }
        (Next::GoOnLater, _) => std::thread::sleep(PAUSE),
        _ => {}
    }
}

/// Bevy sets a window's surface up again when its size has changed.
fn set_up_afresh(mut trouble: ResMut<Trouble>, mut windows: ResMut<ExtractedWindows>) {
    if trouble.afresh {
        trouble.afresh = false;
        windows.values_mut().for_each(|w| w.size_changed = true);
    }
}

thread_local! {
    /// Whether this thread is asking the window for a picture just now.
    static IN_THE_NET: Cell<bool> = const { Cell::new(false) };
}
/// Whether a panic is taking the app down.
static CRASHED: AtomicBool = AtomicBool::new(false);

/// What a panic said.
fn said(p: &(dyn Any + Send)) -> &str {
    p.downcast_ref::<String>().map(String::as_str).or_else(|| p.downcast_ref::<&str>().copied()).unwrap_or("")
}

/// Whether a panic on the thread of this name closes the app: Bevy's systems run on these. (The
/// app's own threads end alone, and take the world with them only if it's the simulation's.)
fn closes_the_app(thread: Option<&str>) -> bool {
    thread.is_some_and(|n| n == "main" || n.starts_with("Compute Task Pool"))
}

/// Leaves what the net catches out of the log (all else is printed as before), and notes a panic
/// that will close the app.
fn watch_panics() {
    let before = take_hook();
    set_hook(Box::new(move |info| {
        if IN_THE_NET.get() && said(info.payload()).starts_with(NO_PICTURE) {
            return;
        }
        if closes_the_app(std::thread::current().name()) {
            CRASHED.store(true, Ordering::Relaxed);
        }
        before(info);
    }));
}

/// The most worlds saved on the way down that are kept: a big one is several GB, and an app
/// started again and again by the system would fill the disk with them.
pub const RESCUED: usize = 3;

/// Whether a save is one of those, by its name.
pub fn is_rescued(path: &Path) -> bool {
    path.file_stem().and_then(|s| s.to_str()).is_some_and(|s| s == "rescued" || s.strip_prefix("rescued-").is_some_and(|k| k.parse::<usize>().is_ok()))
}

/// Where the world goes when the app crashes: a name of its own, never an existing save's. None
/// once there are `RESCUED` of them.
fn rescue_path(dir: &Path) -> Option<PathBuf> {
    (1..=RESCUED)
        .map(|k| dir.join(if k == 1 { "rescued".to_string() } else { format!("rescued-{k}") }).with_extension(save::EXTENSION))
        .find(|p| !p.exists())
}

/// Saves the world if a panic is closing the app: the simulation runs on a thread of its own, and
/// is well when only the drawing isn't. Called just before the runner is dropped, which waits for
/// the save to be written.
pub fn save_if_crashed(runner: &Runner, dir: &Path) {
    if !CRASHED.load(Ordering::Relaxed) && !std::thread::panicking() || !runner.alive() {
        return;
    }
    match rescue_path(dir) {
        Some(p) => {
            eprintln!("evolve: saving the world before closing, to {} (a big one takes a while)", p.display());
            runner.send(Control::Save(p));
        }
        None => eprintln!("evolve: the world isn't saved: there are {RESCUED} rescued ones in {} already", dir.display()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LATE: &str = "Couldn't get swap chain texture, operation unrecoverable: A timeout was encountered while trying to acquire the next frame";
    const LOST: &str = "Couldn't get swap chain texture, operation unrecoverable: Acquiring a texture failed with a generic error. Check error callbacks for more information";

    /// A system that panics as Bevy's does costs its picture; the frame's other systems still run.
    #[test]
    fn a_late_picture_costs_its_frame_and_nothing_more() {
        #[derive(Resource, Default)]
        struct Seen {
            asked: usize,
            pictures: usize,
            frames: usize,
        }
        watch_panics();
        let mut world = World::new();
        world.init_resource::<Trouble>();
        world.init_resource::<Seen>();
        let mut schedule = Schedule::default();
        schedule.add_systems(
            (
                |mut seen: ResMut<Seen>, mut trouble: ResMut<Trouble>| {
                    in_the_net(
                        || {
                            seen.asked += 1;
                            if seen.asked % 3 != 0 {
                                panic!("{LATE}");
                            }
                            seen.pictures += 1;
                        },
                        &mut trouble,
                    );
                },
                |mut seen: ResMut<Seen>| seen.frames += 1,
            )
                .chain(),
        );
        for _ in 0..30 {
            schedule.run(&mut world);
        }
        let seen = world.resource::<Seen>();
        assert_eq!((seen.asked, seen.pictures, seen.frames), (30, 10, 30));
        assert_eq!(world.resource::<Trouble>().late, 20);
        assert!(!IN_THE_NET.get());
    }

    #[test]
    fn a_lost_window_is_set_up_afresh_for_a_while() {
        let (mut t, start) = (Trouble::default(), Instant::now());
        let at = |s: u64| start + Duration::from_secs(s);
        assert_eq!(t.after(Some(LOST), at(0), false), Next::GoOnLater);
        assert!(t.afresh);
        assert_eq!(t.after(Some(LOST), at(29), false), Next::GoOnLater);
        // A picture in between, and the while starts over.
        assert_eq!(t.after(None, at(30), false), Next::GoOn);
        assert_eq!(t.after(Some(LOST), at(40), false), Next::GoOnLater);
        assert_eq!(t.after(Some(LOST), at(69), false), Next::GoOnLater);
        assert_eq!(t.after(Some(LOST), at(71), false), Next::GiveUp);
    }

    #[test]
    fn late_pictures_are_counted_until_the_window_is_seen_to_keep_up() {
        let (mut t, start) = (Trouble::default(), Instant::now());
        let at = |s: u64| start + Duration::from_secs(s);
        // However long: a hidden window may be late for hours.
        for s in 0..100 {
            assert_eq!(t.after(Some(LATE), at(s), true), Next::GoOn);
        }
        t.after(None, at(200), true);
        assert_eq!(t.late, 100);
        t.after(None, at(201), false);
        assert_eq!(t.late, 0);
    }

    #[test]
    fn other_panics_go_through() {
        let r = catch_unwind(|| in_the_net(|| panic!("something else"), &mut Trouble::default()));
        assert_eq!(said(&*r.unwrap_err()), "something else");
        assert!(closes_the_app(Some("main")) && closes_the_app(Some("Compute Task Pool (3)")));
        assert!(!closes_the_app(Some("evolve-ground")) && !closes_the_app(None));
    }

    #[test]
    fn a_rescued_world_never_replaces_a_save() {
        let dir = std::env::temp_dir().join(format!("evolve-guard-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for k in 0..RESCUED {
            let p = rescue_path(&dir).unwrap();
            assert!(!p.exists(), "number {k}: {}", p.display());
            std::fs::write(&p, "a world").unwrap();
        }
        assert_eq!(rescue_path(&dir), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The whole way down: the link to the simulation is dropped after a crash, and the world is
    /// there to load. Starts a simulation, which keeps its zoo in the data folder, so it wants one
    /// of its own: XDG_DATA_HOME=$(mktemp -d).
    #[test]
    #[ignore = "wants a data folder of its own"]
    fn a_crash_saves_the_world() {
        let data = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).expect("XDG_DATA_HOME, somewhere empty");
        assert!(!data.join("evolve").exists(), "{} isn't empty", data.display());
        let dir = save::default_dir();
        let start = || crate::SimLink(Runner::start(evolve_sim::Sim::new(evolve_sim::SimParams { parallel_worlds: 0, ..default() })));
        drop(start());
        assert!(!dir.exists(), "an ordinary end saves nothing");
        let link = start();
        std::thread::sleep(Duration::from_millis(500));
        CRASHED.store(true, Ordering::Relaxed);
        drop(link);
        CRASHED.store(false, Ordering::Relaxed);
        let world = save::load(&dir.join("rescued.evo")).expect("a world to load");
        assert!(world.time > 0.0);
    }
}
