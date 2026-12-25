//! What evolve remembers from one time it runs to the next: whether it was last ended by somebody
//! who chose to. If not (the power went, it was killed, the simulation crashed), the world that
//! was on screen is offered again at the start: as rescued on the way down (guard.rs) or, when
//! there was no time for that, as last saved by itself (`evolve_sim::autosave`).
//!
//! It's kept in a small file beside the autosaves, and whoever holds that file has the autosaves
//! to himself: a second evolve running at the same time makes none, until the first is gone.

use std::fs::{File, TryLockError};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use bevy::prelude::*;
use evolve_sim::autosave::{self, Policy, is_autosave};
use evolve_sim::save::{self, clear_unfinished, is_rescued, put_among_rescued};
use evolve_sim::Control;

use crate::settings::AppSettings;
use crate::ui::UiState;
use crate::{SimLink, locked};

/// For ordinary sessions, not for runs that only check something.
pub struct SessionPlugin {
    /// The world evolve was started with.
    pub asked_for: Option<PathBuf>,
}

impl Plugin for SessionPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(AskedFor(self.asked_for.clone())).add_systems(Update, keep_the_session);
    }
}

#[derive(Resource)]
struct AskedFor(Option<PathBuf>);

/// How often a second evolve looks whether the first is gone, s. (It may only have been started
/// while the last was still saving its world.)
const TRY_AGAIN: f64 = 10.0;

/// A session that began longer ago than this, s, isn't interrupted with a question about the last.
const JUST_BEGUN: f64 = 120.0;

/// A world that was on screen when evolve ended without anybody choosing to.
#[derive(Clone, Debug, PartialEq)]
pub struct LastWorld {
    pub path: PathBuf,
    pub at: SystemTime,
    pub bytes: u64,
}

/// The file, locked for as long as it's open.
struct Session(File);

static SESSION: Mutex<Option<Session>> = Mutex::new(None);

impl Session {
    /// Takes the file that goes with this folder of saves, and says what the last session left
    /// behind; None while another evolve has it. What was saved by itself is moved among the
    /// rescued worlds, where this session's autosaves won't replace it.
    fn begin(saves: &Path, asked_for: Option<&Path>) -> std::io::Result<Option<(Self, Option<LastWorld>)>> {
        let autosaves = autosave::folder(saves);
        std::fs::create_dir_all(&autosaves)?;
        let mut file = File::options().read(true).write(true).create(true).truncate(false).open(autosaves.join("session"))?;
        match file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => return Ok(None),
            Err(TryLockError::Error(e)) => return Err(e),
        }
        let mut was = Vec::new();
        file.read_to_end(&mut was)?;
        clear_unfinished(saves);
        clear_unfinished(&autosaves);
        // (Where there was no such file yet, the last evolve was one that only rescued.)
        let since = if was.is_empty() { Some(SystemTime::UNIX_EPOCH) } else { open_since(&String::from_utf8_lossy(&was)) };
        let mut left = since.and_then(|t| left_behind(saves, t, asked_for));
        if let Some(l) = left.as_mut().filter(|l| is_autosave(&l.path)) {
            match put_among_rescued(&l.path, saves) {
                Ok(path) => l.path = path,
                Err(e) => eprintln!("evolve: {} stays where it is: {e}", l.path.display()),
            }
        }
        let session = Self(file);
        // Until the question is answered, the world is news: evolve may end again before that.
        session.note(since.filter(|_| left.is_some()).or(Some(SystemTime::now())))?;
        Ok(Some((session, left)))
    }

    /// Writes down that the session is open, and that worlds kept after this moment are news at
    /// the next start; or, with None, that somebody chose to end it.
    fn note(&self, open: Option<SystemTime>) -> std::io::Result<()> {
        let secs = |t: SystemTime| t.duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let (word, t) = open.map_or(("closed", SystemTime::now()), |t| ("open", t));
        // Always as long, and so written over the last in one go: it's never seen half written.
        let line = format!("{word:<6} {:>12}\n", secs(t));
        let mut file = &self.0;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(line.as_bytes())?;
        file.sync_all()
    }
}

/// Since when worlds are news, if the file says that nobody chose to end the last session.
fn open_since(text: &str) -> Option<SystemTime> {
    let secs = text.lines().next()?.strip_prefix("open")?.trim().parse().ok()?;
    SystemTime::UNIX_EPOCH.checked_add(Duration::from_secs(secs))
}

/// The world to go on with after an end nobody chose: the newest of all, if it's one evolve has
/// kept by itself since then. After one saved by hand, there's nothing to tell anybody.
fn left_behind(saves: &Path, since: SystemTime, asked_for: Option<&Path>) -> Option<LastWorld> {
    let itself = save::list(&autosave::folder(saves)).into_iter().filter(|s| is_autosave(&s.0));
    let (path, at, bytes) = save::list(saves).into_iter().chain(itself).max_by_key(|s| s.1)?;
    let real = |p: &Path| p.canonicalize().ok();
    let on_screen = asked_for.is_some_and(|a| real(a) == real(&path));
    let news = at >= since && !on_screen && (is_rescued(&path) || is_autosave(&path));
    news.then_some(LastWorld { path, at, bytes })
}

/// Somebody has heard of the world the last session left, and doesn't want it now: it's no news
/// any more.
pub fn heard() {
    note(Some(SystemTime::now()));
}

/// Somebody chose to end this session, and the simulation has finished what it was at.
pub fn close() {
    note(None);
    *locked(&SESSION) = None;
}

fn note(open: Option<SystemTime>) {
    if let Some(Err(e)) = locked(&SESSION).as_ref().map(|s| s.note(open)) {
        let _ = writeln!(std::io::stderr(), "evolve: can't write down how this session ended: {e}");
    }
}

/// On what terms the world saves itself. `EVOLVE_AUTOSAVE_EVERY=120` is for trying it out: every
/// 120 seconds, however big it is.
fn policy(saves: &Path) -> Policy {
    let usual = Policy::new(autosave::folder(saves));
    match std::env::var("EVOLVE_AUTOSAVE_EVERY").ok().and_then(|v| v.parse().ok()).map(Duration::from_secs) {
        Some(every) => Policy { soonest: every, latest: every, patience: Duration::ZERO, again: every, moved_on: 1.0, ..usual },
        None => usual,
    }
}

/// Begins the session, as soon as there's no other, and has the world save itself from then on if
/// the settings say so.
#[allow(clippy::too_many_arguments)]
fn keep_the_session(
    time: Res<Time<Real>>,
    link: Res<SimLink>,
    settings: Res<AppSettings>,
    asked_for: Res<AskedFor>,
    mut st: ResMut<UiState>,
    mut next_try: Local<f64>,
    mut why_not: Local<&'static str>,
    mut told: Local<Option<bool>>,
) {
    let now = time.elapsed_secs_f64();
    let mut ours = locked(&SESSION).is_some();
    if !ours && now >= *next_try {
        let first = *next_try == 0.0;
        *next_try = now + TRY_AGAIN;
        match Session::begin(&save::default_dir(), asked_for.0.as_deref()) {
            Ok(Some((session, left))) => {
                *locked(&SESSION) = Some(session);
                ours = true;
                if let Some(l) = left {
                    eprintln!("evolve: the last session ended without anybody choosing to; its world is in {}", l.path.display());
                    if st.offer(l, now < JUST_BEGUN, now) {
                        heard();
                    }
                }
            }
            Ok(None) => {
                *why_not = "Not autosaving: another evolve is running.";
                if first {
                    eprintln!("evolve: another evolve is running: this one's world won't save itself until that's gone");
                }
            }
            Err(e) => {
                *why_not = "Not autosaving: the folder of saves can't be written to.";
                if first {
                    eprintln!("evolve: the world won't save itself: {e}");
                }
            }
        }
    }
    let on = ours && settings.autosave;
    st.no_autosave = match (settings.autosave, ours) {
        (false, _) => Some("The world doesn't save itself (Settings)."),
        (_, false) => Some(*why_not),
        _ => None,
    };
    if *told != Some(on) {
        *told = Some(on);
        link.0.send(Control::Autosave(on.then(|| policy(&save::default_dir()))));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Saves(PathBuf);

    impl Saves {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("evolve-session-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(dir.join("autosaves")).unwrap();
            Self(dir)
        }

        /// A save written this many seconds ago.
        fn save(&self, name: &str, ago: u64) -> PathBuf {
            let path = self.0.join(format!("{name}.evo"));
            std::fs::write(&path, name).unwrap();
            File::options().write(true).open(&path).unwrap().set_modified(SystemTime::now() - Duration::from_secs(ago)).unwrap();
            path
        }

        fn begin(&self, asked_for: Option<&Path>) -> (Session, Option<String>) {
            let (session, left) = Session::begin(&self.0, asked_for).unwrap().expect("nobody else has it");
            (session, left.map(|l| l.path.strip_prefix(&self.0).unwrap().display().to_string()))
        }

        /// A session begun this long ago ends without anybody choosing to.
        fn killed(&self, ago: u64) {
            let (session, _) = self.begin(None);
            session.note(Some(SystemTime::now() - Duration::from_secs(ago))).unwrap();
        }

        fn read(&self, name: &str) -> String {
            std::fs::read_to_string(self.0.join(name)).unwrap_or_default()
        }
    }

    impl Drop for Saves {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn the_world_of_a_killed_session_is_offered_once() {
        let s = Saves::new("killed");
        s.killed(9000);
        (s.save("world", 5000), s.save("autosaves/autosave-1", 4000), s.save("autosaves/autosave-2", 400));
        let (session, left) = s.begin(None);
        assert_eq!(left.as_deref(), Some("rescued.evo"));
        // Moved, not copied, so that this session's own don't replace it.
        assert_eq!(s.read("rescued.evo"), "autosaves/autosave-2");
        assert!(!s.0.join("autosaves/autosave-2.evo").exists() && s.0.join("autosaves/autosave-1.evo").exists());
        // Nobody has answered, and evolve is killed again: it's still the last world.
        drop(session);
        let (session, left) = s.begin(None);
        assert_eq!(left.as_deref(), Some("rescued.evo"));
        // Now somebody has.
        session.note(Some(SystemTime::now())).unwrap();
        drop(session);
        assert_eq!(s.begin(None).1, None);
    }

    #[test]
    fn the_newer_of_the_rescued_world_and_the_autosave_is_offered() {
        let s = Saves::new("newer");
        s.killed(9000);
        (s.save("rescued", 300), s.save("autosaves/autosave-1", 400));
        assert_eq!(s.begin(None).1.as_deref(), Some("rescued.evo"));
        assert_eq!((s.read("rescued.evo").as_str(), s.0.join("rescued-2.evo").exists()), ("rescued", false));
        // All three names taken: the oldest of them goes.
        (s.save("rescued-2", 8000), s.save("rescued-3", 500), s.save("autosaves/autosave-1", 200));
        assert_eq!(s.begin(None).1.as_deref(), Some("rescued-2.evo"));
        assert_eq!(s.read("rescued-2.evo"), "autosaves/autosave-1");
    }

    #[test]
    fn nothing_is_offered_that_is_no_news() {
        let s = Saves::new("news");
        assert_eq!(s.begin(None).1, None, "the first session of all");
        std::fs::remove_file(s.0.join("autosaves/session")).unwrap();
        s.save("rescued", 500);
        let (session, left) = s.begin(None);
        assert_eq!(left.as_deref(), Some("rescued.evo"), "by an evolve that didn't keep the file yet");
        session.note(None).unwrap();
        drop(session);
        assert_eq!(s.begin(None).1, None, "somebody chose to end it");
        s.killed(9000);
        let loaded = s.save("autosaves/autosave-1", 400);
        assert_eq!(s.begin(Some(&loaded)).1, None, "it's the one asked for, and stays");
        assert!(loaded.exists());
        s.killed(300);
        assert_eq!(s.begin(None).1, None, "from a session before the last");
        s.killed(9000);
        s.save("quicksave", 100);
        assert_eq!(s.begin(None).1, None, "saved by hand after it");
        std::fs::write(s.0.join("autosaves/session"), "\0\0nonsense").unwrap();
        assert_eq!(s.begin(None).1, None);
        assert!(loaded.exists());
    }

    #[test]
    fn a_second_evolve_waits_for_the_first() {
        let s = Saves::new("second");
        let (first, _) = s.begin(None);
        s.save("autosaves/autosave-1", 0);
        assert!(Session::begin(&s.0, None).unwrap().is_none());
        assert!(s.0.join("autosaves/autosave-1.evo").exists(), "it's the first one's");
        first.note(None).unwrap();
        drop(first);
        assert_eq!(s.begin(None).1, None);
    }

    #[test]
    fn what_a_killed_evolve_was_writing_is_cleared_away() {
        let s = Saves::new("dead");
        let dead = ["rescued.4294967295.evo.tmp", "autosaves/autosave-1.4294967295.evo.tmp"].map(|f| s.0.join(f));
        dead.iter().for_each(|p| std::fs::write(p, "half").unwrap());
        s.begin(None);
        assert!(dead.iter().all(|p| !p.exists()));
    }
}
