//! Keeps the app alive when the window doesn't hand over the next picture to draw on, and saves
//! the world if the app must go down all the same.
//!
//! Bevy asks the window for a picture every frame, and panics when it gets none, which closes the
//! app and loses the world. A window nobody sees is given its pictures about a second apart,
//! though, and the graphics driver is allowed exactly a second for each, so every hidden second
//! was a race; a busy graphics card can lose it in plain sight. So Bevy's own system for it is run
//! inside a net here: a picture that comes too late costs its frame and nothing more.
//!
//! The simulation runs on a thread of its own, and is well when only the drawing isn't. So
//! whichever way the app ends, the world is saved first, unless somebody chose to leave it.

use std::any::Any;
use std::cell::Cell;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind, set_hook, take_hook};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use bevy::app::TerminalCtrlCHandlerPlugin;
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
        // What was last to ask is first to be called: before the graphics driver puts itself away.
        // Safe: only leaves a function to be called at the end.
        unsafe { atexit(at_exit) };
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
        (Next::GiveUp, Some(p)) => resume_unwind(p),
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

/// What a panic said.
fn said(p: &(dyn Any + Send)) -> &str {
    p.downcast_ref::<String>().map(String::as_str).or_else(|| p.downcast_ref::<&str>().copied()).unwrap_or("")
}

/// Leaves what the net catches out of the log; all else is printed as before.
fn watch_panics() {
    let before = take_hook();
    set_hook(Box::new(move |info| {
        if !(IN_THE_NET.get() && said(info.payload()).starts_with(NO_PICTURE)) {
            before(info);
        }
    }));
}

/// The way to the simulation, for whoever has to save its world: some of the ways the app ends
/// leave no other. None once the world has been seen to (saved, or left by choice), and in a run
/// that only takes a picture, whose world is nobody's.
static WORLD: Mutex<Option<Sender<Control>>> = Mutex::new(None);

fn world() -> MutexGuard<'static, Option<Sender<Control>>> {
    WORLD.lock().unwrap_or_else(PoisonError::into_inner)
}

/// From here on `runner`'s world is saved when the app ends, unless by `leave`.
pub fn watch_over(runner: &Runner) {
    *world() = Some(runner.sender());
    // Those evolve was started to ignore (by `nohup`, or a script that doesn't wait for it) stay
    // ignored; one of them would have ctrlc hear none at all.
    // Safe: only sets what these signals do, before anybody else has a say in it.
    #[cfg(unix)]
    let ignored: Vec<i32> = [SIGHUP, SIGINT].into_iter().filter(|&s| unsafe { signal(s, SIG_DFL) } == SIG_IGN).collect();
    // Logging out, shutting down, closing the terminal, Ctrl-C. Saved from here and at once: the
    // desktop gives an app five seconds, and a hidden window's next frame may be one of them.
    let heard = ctrlc::try_set_handler(|| {
        TerminalCtrlCHandlerPlugin::gracefully_exit();
        rescue();
    });
    if let Err(e) = heard {
        eprintln!("evolve: when the system ends evolve, the world won't be saved ({e})");
    }
    #[cfg(unix)]
    for s in ignored {
        // Safe: as above.
        unsafe { signal(s, SIG_IGN) };
    }
}

/// Whether somebody chose to end the app.
static CHOSEN: AtomicBool = AtomicBool::new(false);

/// Ends the app because somebody chose to: the world is saved or not, as they wanted.
pub fn leave(exit: &mut MessageWriter<AppExit>) {
    *world() = None;
    CHOSEN.store(true, Ordering::Relaxed);
    exit.write(AppExit::Success);
}

pub fn chosen() -> bool {
    CHOSEN.load(Ordering::Relaxed)
}

/// The app is ending: has the world saved, if nobody has seen to it, and waits for that. The
/// runner knows whether it's worth it, and says how it went. Whoever comes second (the desktop
/// goes while it's being saved, say) waits as well: the app must not end before.
fn rescue() {
    let mut world = world();
    let Some(to) = world.take() else {
        return;
    };
    // With the terminal gone, a line printed to it ends the thread that prints it: the
    // simulation's, as like as not.
    #[cfg(unix)]
    if writeln!(std::io::stderr(), "evolve: ending, the world first").is_err()
        && let Ok(nowhere) = std::fs::File::options().write(true).open("/dev/null")
    {
        // Safe: only changes where standard error goes.
        unsafe { dup2(std::os::fd::AsRawFd::as_raw_fd(&nowhere), 2) };
    }
    let (done, wait) = channel();
    let asked = to.send(Control::Rescue(save::default_dir(), done)).is_ok();
    // (No answer comes when its thread is gone.)
    if !asked || wait.recv().is_err() {
        let _ = writeln!(std::io::stderr(), "evolve: the world isn't saved: the simulation had stopped");
    }
}

/// Whether the app ended by itself, putting everything away in order.
static ENDED: AtomicBool = AtomicBool::new(false);

/// The app is putting away the link to the simulation, whose thread ends next.
pub fn ending() {
    rescue();
    ENDED.store(true, Ordering::Relaxed);
}

/// Xlib ends the app then and there when it loses the desktop: nothing is dropped, only this is
/// called.
extern "C" fn at_exit() {
    if !ENDED.load(Ordering::Relaxed) {
        rescue();
        // The drawing still runs, and would trip over the graphics driver being put away under it:
        // no harm done, but it leaves a crash report as big as the app.
        // Safe: ends the app at once, and nothing is left to do.
        unsafe { _exit(1) };
    }
}

// From the C library, which the app is linked with anyway.
unsafe extern "C" {
    fn atexit(f: extern "C" fn()) -> i32;
    fn _exit(code: i32) -> !;
    #[cfg(unix)]
    fn dup2(from: i32, to: i32) -> i32;
    #[cfg(unix)]
    fn signal(which: i32, does: usize) -> usize;
}
#[cfg(unix)]
const SIGHUP: i32 = 1;
#[cfg(unix)]
const SIGINT: i32 = 2;
#[cfg(unix)]
const SIG_DFL: usize = 0;
#[cfg(unix)]
const SIG_IGN: usize = 1;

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
    }

    /// The whole way down: the link to the simulation is dropped, as at any end of the app, and
    /// the world is there to load unless somebody chose to leave. Starts a simulation, which keeps
    /// its zoo in the data folder, so it wants one of its own: XDG_DATA_HOME=$(mktemp -d).
    #[test]
    #[ignore = "wants a data folder of its own"]
    fn an_end_nobody_chose_saves_the_world() {
        let data = std::env::var_os("XDG_DATA_HOME").map(std::path::PathBuf::from).expect("XDG_DATA_HOME, somewhere empty");
        assert!(!data.join("evolve").exists(), "{} isn't empty", data.display());
        let dir = save::default_dir();
        let start = || {
            let link = crate::SimLink(Runner::start(evolve_sim::Sim::new(evolve_sim::SimParams { parallel_worlds: 0, ..default() })));
            *world() = Some(link.0.sender());
            std::thread::sleep(Duration::from_millis(500));
            // (Changed by hand, or a world this young isn't worth it.)
            link.cmd(evolve_sim::Command::ClearPlants);
            link
        };
        let link = start();
        *world() = None;
        drop(link);
        assert!(!dir.exists(), "somebody chose to leave");
        // On the render thread, say, which has no name: the main one hears of it, and ends the app.
        let link = start();
        assert!(std::thread::spawn(|| panic!("the drawing is broken")).join().is_err());
        drop(link);
        assert!(save::load(&dir.join("rescued.evo")).expect("a world to load").time > 0.0);
    }
}
