//! Recording the window to a video file (R or F10, or a Record button). Every frame the
//! window is captured as shown, the 3D view with whatever panels and overlays are open, and
//! streamed to an ffmpeg process that encodes it on the GPU (NVENC) if it can, else on the CPU,
//! along with the sound (see `audio/tape.rs`), which is there even if the app is muted.
//!
//! Frames are paced by the wall clock to a steady 30 per second, so the video plays back in real
//! time however the frame rate wanders: a slow frame is shown for longer, and frames that come
//! faster than that are skipped. If encoding falls behind, frames are dropped rather than
//! stalling the app, and the user is told. A window resized mid-recording starts a new file
//! (`-2`, `-3`, ...) once it has settled.
//!
//! A forgotten recording mustn't cost the world its saves: it ends by itself before the disk is
//! full.

use std::io::Write;
use std::os::unix::net::UnixListener;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use bevy::prelude::*;
use bevy::render::render_resource::TextureFormat;
use bevy::render::view::screenshot::{Capturing, Screenshot, ScreenshotCaptured};

use crate::audio::{Soundtrack, Tape};

/// Frames per second of the video.
const FPS: u32 = 30;
/// Frames waiting for the encoder; past this, new frames are dropped rather than stall the app.
const QUEUE: usize = 8;
/// How long quitting waits for the last file to be finished.
const EXIT_WAIT: Duration = Duration::from_secs(10);
/// So many pictures left out in a second, of 30, are a stutter to be seen, and after so many such
/// seconds the user is told. (Fewer are no news: the start is always busy, and after a wait without
/// pictures, as a big world loads, the encoder has all of it to fill in at once.)
const STUTTER: u64 = 5;
const STUTTERS: u32 = 10;
/// A resized window has settled once its size has been the same for this long: dragging its edge
/// goes through dozens.
const SETTLED: Duration = Duration::from_millis(500);
/// Room to leave on the disk the worlds are saved on (a big one takes several GB, time and
/// again), and on any other; and how often to look.
const KEEP_FREE: u64 = 20_000_000_000;
const KEEP_FREE_ELSEWHERE: u64 = 1_000_000_000;
const LOOK_EVERY: Duration = Duration::from_secs(10);

pub struct RecordingPlugin;

impl Plugin for RecordingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Recorder>()
            .add_systems(Startup, record_at_launch)
            .add_systems(Update, hotkey.run_if(crate::ui::keys_free))
            .add_systems(Update, control.after(hotkey))
            // After everything else that might ask for a picture of the window this frame.
            .add_systems(PostUpdate, capture)
            .add_systems(Last, stop_on_exit);
    }
}

#[derive(Resource, Default)]
pub struct Recorder {
    session: Option<Session>,
    /// Files being finished after a stop.
    finishing: Vec<JoinHandle<Result<Ended, String>>>,
    /// Set by the button or the key: start if stopped, stop if recording.
    pub toggle: bool,
    /// Where the next recording goes, instead of a new name in the videos folder (`--record`).
    next_path: Option<PathBuf>,
    /// The latest news for the UI (a finished file, or why recording failed) and when it came.
    pub notice: Option<(String, Instant)>,
}

struct Session {
    started: Instant,
    tx: SyncSender<Frame>,
    worker: JoinHandle<Result<Ended, String>>,
    tally: Arc<Tally>,
    /// Whether the encoder keeps up.
    stutter: Stutter,
    /// The last video frame slot (1/30 s) a capture was asked for: faster frames aren't needed.
    slot: Option<u64>,
}

/// The pictures a recording had to do without.
#[derive(Default)]
struct Tally {
    /// Pictures there was no room for in the queue, and ones with nothing on them.
    dropped: AtomicU64,
    empty: AtomicU64,
}

/// Whether pictures are being left out steadily. (How far the encoder is behind doesn't show it:
/// a few wait at most, and the time of the lost ones is quickly filled in with the one before.)
#[derive(Default)]
struct Stutter {
    /// When to look next, and how many had been left out at the last look.
    next: Duration,
    dropped: u64,
    /// One more for every second with a stutter, one less for every one without.
    seconds: u32,
    told: bool,
}

impl Stutter {
    /// Whether to tell the user, `now`, that the encoder can't keep up, `dropped` having been left
    /// out so far: once, until it has kept up for as long.
    fn is_news(&mut self, dropped: u64, now: Duration) -> bool {
        if now < self.next {
            return false;
        }
        self.next = now + Duration::from_secs(1);
        let lost = dropped - self.dropped;
        self.dropped = dropped;
        self.seconds = if lost >= STUTTER { (self.seconds + 1).min(STUTTERS) } else { self.seconds.saturating_sub(1) };
        let news = self.seconds == STUTTERS && !self.told;
        self.told = news || self.told && self.seconds > 0;
        news
    }
}

/// What became of a recording: its files, and why it ended if nobody stopped it.
struct Ended {
    files: Vec<PathBuf>,
    because: Option<String>,
}

impl std::fmt::Display for Ended {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let names = self.files.iter().map(|f| f.display().to_string()).collect::<Vec<_>>().join(", ");
        match (&self.because, self.files.is_empty()) {
            (None, false) => write!(f, "Recording saved: {names}"),
            (None, true) => write!(f, "Recording stopped before any frame was captured"),
            (Some(why), false) => write!(f, "Recording stopped: {why}. Saved: {names}"),
            (Some(why), true) => write!(f, "Not recording: {why}"),
        }
    }
}

impl Recorder {
    /// How long the current recording has run, if one is.
    pub fn elapsed(&self) -> Option<Duration> {
        self.session.as_ref().map(|s| s.started.elapsed())
    }

    /// The news to show, while it's fresh.
    pub fn fresh_notice(&self) -> Option<&str> {
        self.notice
            .as_ref()
            .filter(|(_, at)| at.elapsed() < Duration::from_secs(20))
            .map(|(n, _)| n.as_str())
    }

    fn tell(&mut self, msg: String) {
        eprintln!("evolve: {msg}");
        self.notice = Some((msg, Instant::now()));
    }

    fn start(&mut self, tape: &mut Tape) {
        let path = self.next_path.take().unwrap_or_else(new_video_path);
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let (tx, rx) = mpsc::sync_channel(QUEUE);
        let started = Instant::now();
        let sound = tape.start(started);
        let tally = Arc::new(Tally::default());
        let worker = std::thread::Builder::new()
            .name("evolve-recording".into())
            .spawn({
                let path = path.clone();
                move || encode(rx, sound, path, &evolve_sim::save::default_dir())
            });
        match worker {
            Ok(worker) => {
                self.session = Some(Session { started, tx, worker, tally, stutter: Stutter::default(), slot: None });
                self.tell(format!("Recording to {}", path.display()));
            }
            Err(e) => self.tell(format!("Couldn't start recording: {e}")),
        }
    }

    /// Stops recording; the file is finished in the background.
    fn stop(&mut self) {
        if let Some(s) = self.session.take() {
            let (dropped, empty) = (s.tally.dropped.load(Ordering::Relaxed), s.tally.empty.load(Ordering::Relaxed));
            if dropped > 0 {
                eprintln!("evolve: recording dropped {dropped} frames the encoder couldn't keep up with");
            }
            if empty > 0 {
                eprintln!("evolve: recording left out {empty} pictures with nothing on them (the window wasn't ready)");
            }
            drop(s.tx);
            self.finishing.push(s.worker);
        }
    }

    /// Says so if the encoder can't keep up: nothing else shows it until the video is watched.
    fn watch_the_encoder(&mut self) {
        let Some(s) = self.session.as_mut() else {
            return;
        };
        if s.stutter.is_news(s.tally.dropped.load(Ordering::Relaxed), s.started.elapsed()) {
            self.tell("Recording can't keep up, so the video will stutter: a smaller window, or a less busy PC, helps".into());
        }
    }

    fn report(&mut self, result: std::thread::Result<Result<Ended, String>>) {
        match result {
            Ok(Ok(ended)) => self.tell(ended.to_string()),
            Ok(Err(e)) => self.tell(format!("Recording failed: {e}")),
            Err(_) => self.tell("Recording failed: the encoder thread panicked".into()),
        }
    }
}

impl Drop for Recorder {
    /// Quitting while recording (or while a file is still being finished) waits a little for
    /// the file to be completed, so it's playable.
    fn drop(&mut self) {
        self.stop();
        let deadline = Instant::now() + EXIT_WAIT;
        for worker in self.finishing.drain(..) {
            while !worker.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(20));
            }
            if worker.is_finished() {
                match worker.join() {
                    Ok(Ok(ended)) => eprintln!("evolve: {ended}"),
                    Ok(Err(e)) => eprintln!("evolve: recording failed: {e}"),
                    Err(_) => eprintln!("evolve: recording failed: the encoder thread panicked"),
                }
            } else {
                eprintln!("evolve: gave up waiting for the recording to finish");
            }
        }
    }
}

fn record_at_launch(args: Res<crate::Args>, mut rec: ResMut<Recorder>) {
    // Find out now (it takes a moment) whether the GPU encoder works, not when recording starts.
    let _ = std::thread::Builder::new().name("evolve-nvenc-probe".into()).spawn(|| (nvenc_works(), layout()));
    if let Some(p) = &args.record {
        rec.next_path = Some(p.clone());
        rec.toggle = true;
    }
}

fn hotkey(keys: Res<ButtonInput<KeyCode>>, mut rec: ResMut<Recorder>) {
    if keys.just_pressed(KeyCode::F10) || keys.just_pressed(KeyCode::KeyR) {
        rec.toggle = true;
    }
}

fn control(mut rec: ResMut<Recorder>, mut tape: ResMut<Tape>) {
    if std::mem::take(&mut rec.toggle) {
        if rec.session.is_some() {
            rec.stop();
            tape.stop();
        } else {
            rec.start(&mut tape);
        }
    }
    // The encoder gave up on its own (no ffmpeg, a full disk...).
    if rec.session.as_ref().is_some_and(|s| s.worker.is_finished()) {
        let s = rec.session.take().expect("checked");
        tape.stop();
        drop(s.tx);
        let result = s.worker.join();
        rec.report(result);
    }
    rec.watch_the_encoder();
    let mut i = 0;
    while i < rec.finishing.len() {
        if rec.finishing[i].is_finished() {
            let result = rec.finishing.swap_remove(i).join();
            rec.report(result);
        } else {
            i += 1;
        }
    }
}

/// Whether a picture of the window has anything on it. What's drawn is opaque, so one that's all
/// zeros is of a frame that wasn't drawn: the window wasn't ready in time (see `guard.rs`).
pub fn drawn(picture: &[u8]) -> bool {
    picture.iter().any(|b| *b != 0)
}

/// Asks for this frame's image of the window (once per video frame). It arrives a frame or two
/// later.
///
/// Bevy captures a window once a frame and passes over a second request, so a frame someone else
/// wants (F12, an assistant's picture, `--screenshot`) is left to them.
fn capture(
    mut commands: Commands,
    mut rec: ResMut<Recorder>,
    mut exits: MessageReader<AppExit>,
    waiting: Query<(), (With<Screenshot>, Without<Capturing>)>,
) {
    let Some(s) = rec.session.as_mut() else {
        return;
    };
    // Quitting: the image would never arrive.
    if exits.read().next().is_some() {
        return;
    }
    let at = s.started.elapsed();
    let slot = slot(at);
    if s.slot.is_some_and(|last| slot <= last) || !waiting.is_empty() {
        return;
    }
    s.slot = Some(slot);
    let (tx, tally) = (s.tx.clone(), s.tally.clone());
    commands.spawn(Screenshot::primary_window()).observe(move |mut cap: On<ScreenshotCaptured>| {
        let image = &mut cap.event_mut().image;
        let (width, height) = (image.width(), image.height());
        let Some(pixels) = Pixels::of(image.texture_descriptor.format) else {
            return;
        };
        let Some(data) = image.data.take() else {
            return;
        };
        if !drawn(&data) {
            // (The one before stands until the next.)
            tally.empty.fetch_add(1, Ordering::Relaxed);
        } else if tx.try_send(Frame { at, width, height, pixels, data }).is_err() {
            tally.dropped.fetch_add(1, Ordering::Relaxed);
        }
    });
}

fn stop_on_exit(mut exits: MessageReader<AppExit>, mut rec: ResMut<Recorder>) {
    if exits.read().next().is_some() {
        rec.stop();
    }
}

/// `~/Videos/evolve-YYYY-MM-DD-HHMMSS.mp4` (or a `videos` folder next to the saves).
fn new_video_path() -> PathBuf {
    let home_videos = std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Videos"));
    let dir = home_videos.filter(|d| std::fs::create_dir_all(d).is_ok()).unwrap_or_else(|| {
        evolve_sim::save::default_dir()
            .parent()
            .map(|p| p.join("videos"))
            .unwrap_or_else(|| PathBuf::from("videos"))
    });
    let stamp = Command::new("date")
        .arg("+%Y-%m-%d-%H%M%S")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| {
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            secs.to_string()
        });
    dir.join(format!("evolve-{stamp}.mp4"))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Pixels {
    Bgra,
    Rgba,
}

impl Pixels {
    /// The window's own formats (8-bit; already sRGB-encoded either way).
    fn of(f: TextureFormat) -> Option<Self> {
        match f {
            TextureFormat::Bgra8Unorm | TextureFormat::Bgra8UnormSrgb => Some(Self::Bgra),
            TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb => Some(Self::Rgba),
            _ => None,
        }
    }

    /// Where red and blue are in each four bytes.
    fn red_and_blue(self) -> (usize, usize) {
        match self {
            Self::Bgra => (2, 0),
            Self::Rgba => (0, 2),
        }
    }
}

struct Frame {
    /// When it was captured, since recording started.
    at: Duration,
    width: u32,
    height: u32,
    pixels: Pixels,
    data: Vec<u8>,
}

impl Frame {
    /// The video's size: even, as its colours are stored at half of it. (An odd row or column is
    /// left out.)
    fn size(&self) -> (u32, u32) {
        (self.width & !1, self.height & !1)
    }

    /// Writes the picture to `out` as videos have it: how light every pixel is, then the colour
    /// of every two by two ("nv12"), the way players take high-definition video to be (BT.709).
    /// ffmpeg could do that, but what costs most is handing it the pictures, and this way they're
    /// less than half as big: on a busy PC that's the difference between keeping up with a whole
    /// 4K screen and not.
    fn convert(&self, out: &mut Vec<u8>) {
        let (w, h) = (self.width as usize & !1, self.height as usize & !1);
        out.resize(w * h * 3 / 2, 0);
        let (light, colour) = out.split_at_mut(w * h);
        let (r, b) = self.pixels.red_and_blue();
        let row = self.width as usize * 4;
        for ((two, light), colour) in self.data.chunks_exact(row * 2).zip(light.chunks_exact_mut(w * 2)).zip(colour.chunks_exact_mut(w)) {
            let (top, bottom) = two.split_at(row);
            for (from, to) in [top, bottom].into_iter().zip(light.chunks_exact_mut(w)) {
                for (p, y) in from.chunks_exact(4).zip(to) {
                    *y = ((11_966 * p[r] as i32 + 40_254 * p[1] as i32 + 4_064 * p[b] as i32 + (16 << 16) + (1 << 15)) >> 16) as u8;
                }
            }
            for ((t, u), c) in top.chunks_exact(8).zip(bottom.chunks_exact(8)).zip(colour.chunks_exact_mut(2)) {
                let sum = |k: usize| t[k] as i32 + t[4 + k] as i32 + u[k] as i32 + u[4 + k] as i32;
                let (red, green, blue) = (sum(r), sum(1), sum(b));
                c[0] = ((-6_596 * red - 22_189 * green + 28_784 * blue + (128 << 18) + (1 << 17)) >> 18) as u8;
                c[1] = ((28_784 * red - 26_145 * green - 2_639 * blue + (128 << 18) + (1 << 17)) >> 18) as u8;
            }
        }
    }
}

/// The time slot of the video (1/30 s) that `at` falls in.
fn slot(at: Duration) -> u64 {
    (at.as_secs_f64() * FPS as f64) as u64
}

fn slot_start(slot: u64) -> Duration {
    Duration::from_secs_f64(slot as f64 / FPS as f64)
}

/// The encoder thread: writes frames to ffmpeg at a steady rate, and the sound that goes with
/// them, until the channel closes or the disk is nearly full. `saves` is where the worlds go.
fn encode(rx: Receiver<Frame>, sound: Soundtrack, path: PathBuf, saves: &Path) -> Result<Ended, String> {
    let (mut files, mut because) = (Vec::new(), None);
    let mut sound = Some(sound);
    let mut out: Option<Ffmpeg> = None;
    // The last picture, as the video has it: written again wherever one is missing.
    let mut last = Vec::new();
    // What the window's size has changed to, and when.
    let mut resized: Option<((u32, u32), Duration)> = None;
    let mut look_again = Duration::ZERO;
    for frame in rx {
        // Frames come once a slot, but anywhere within it: timed from the first one's own moment
        // rather than its slot's start, half of them would land a slot early.
        let slot = slot(frame.at);
        if frame.at >= look_again {
            look_again = frame.at + LOOK_EVERY;
            because = no_room(&path, saves);
            if because.is_some() {
                break;
            }
        }
        // A gap: hold the previous picture until this one's time.
        if let Some(o) = &mut out {
            while o.end() < slot {
                o.write(&last)?;
            }
        }
        let size = frame.size();
        if size.0 == 0 || size.1 == 0 {
            continue;
        }
        if out.as_ref().is_none_or(|o| o.size != size) {
            if out.is_some() {
                let since = resized.filter(|r| r.0 == size).map_or(frame.at, |r| r.1);
                resized = Some((size, since));
                if frame.at.saturating_sub(since) < SETTLED {
                    continue;
                }
            }
            if let Some(o) = out.take() {
                files.push(o.finish(&mut sound)?);
            }
            let part = if files.is_empty() { path.clone() } else { numbered(&path, files.len() + 1) };
            out = Some(Ffmpeg::start(part, size, slot, &mut sound)?);
        }
        resized = None;
        let o = out.as_mut().expect("just started");
        frame.convert(&mut last);
        if o.end() <= slot {
            o.write(&last)?;
        }
    }
    if let Some(o) = out.take() {
        files.push(o.finish(&mut sound)?);
    }
    Ok(Ended { files, because })
}

/// Why the disk `video` is on has no room for more of it, if it hasn't.
fn no_room(video: &Path, saves: &Path) -> Option<String> {
    let dir = video.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    // (If there's no telling, it's ffmpeg that finds out.)
    let df = Command::new("df").args(["-B1", "--output=avail,source", "--"]).args([dir, saves]).stderr(Stdio::null()).output().ok()?;
    let (free, with_saves) = free_space(&String::from_utf8_lossy(&df.stdout))?;
    let gb = free as f64 / 1e9;
    if with_saves && free < KEEP_FREE {
        Some(format!("only {gb:.0} GB is left on the disk, which the worlds' saves need"))
    } else if free < KEEP_FREE_ELSEWHERE {
        Some(format!("the disk is full ({gb:.1} GB left)"))
    } else {
        None
    }
}

/// From what `df` says of the video's folder and the saves': the bytes free on the video's disk,
/// and whether the saves are on it too (if there are none yet, they will be).
fn free_space(df: &str) -> Option<(u64, bool)> {
    let mut disks = df.lines().skip(1).filter_map(|l| l.trim().split_once(char::is_whitespace));
    let (free, disk) = disks.next()?;
    Some((free.parse().ok()?, disks.next().is_none_or(|(_, d)| d.trim() == disk.trim())))
}

/// `name-2.mp4` for `name.mp4`.
fn numbered(path: &Path, n: usize) -> PathBuf {
    let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "evolve".into());
    let ext = path.extension().map(|e| e.to_string_lossy().to_string()).unwrap_or_else(|| "mp4".into());
    path.with_file_name(format!("{stem}-{n}.{ext}"))
}

struct Ffmpeg {
    child: Child,
    stdin: Option<ChildStdin>,
    path: PathBuf,
    log: PathBuf,
    size: (u32, u32),
    /// The first frame's slot: the video's time zero.
    began: u64,
    written: u64,
    sound: Option<SoundPipe>,
}

/// Hands ffmpeg the sound, through a socket (its standard input has the pictures) and from a
/// thread of its own, which goes by what the app tells and never waits for the pictures: ffmpeg
/// reads whichever of the two it's short of, so if either waited for the other, all would stop.
struct SoundPipe {
    thread: JoinHandle<Soundtrack>,
    /// The slot the file ends with, once that's known.
    end: Arc<AtomicU64>,
    /// Set once ffmpeg has gone, connected or not.
    over: Arc<AtomicBool>,
    path: PathBuf,
}

impl SoundPipe {
    /// Takes `sound` if it can be opened.
    fn open(path: PathBuf, began: u64, sound: &mut Option<Soundtrack>) -> std::io::Result<Self> {
        let _ = std::fs::remove_file(&path);
        let listener = UnixListener::bind(&path)?;
        listener.set_nonblocking(true)?;
        let end = Arc::new(AtomicU64::new(u64::MAX));
        let over = Arc::new(AtomicBool::new(false));
        let (last, gone) = (end.clone(), over.clone());
        let mut sound = sound.take().ok_or(std::io::ErrorKind::NotFound)?;
        let thread = std::thread::Builder::new().name("evolve-recording-sound".into()).spawn(move || {
            let mut ffmpeg = loop {
                match listener.accept() {
                    Ok((s, _)) => break s,
                    Err(_) if gone.load(Ordering::Relaxed) => return sound,
                    Err(_) => std::thread::sleep(Duration::from_millis(5)),
                }
            };
            if ffmpeg.set_nonblocking(false).is_err() {
                return sound;
            }
            sound.seek(slot_start(began));
            loop {
                // Once the app has no more to tell there's nothing to write, and so no failing to
                // write either.
                if gone.load(Ordering::Relaxed) {
                    return sound;
                }
                let last = last.load(Ordering::Relaxed);
                let end = (last != u64::MAX).then(|| slot_start(last));
                if let Some(end) = end {
                    sound.play_to(end);
                } else if !sound.listen() {
                    // No more to come: only the last pictures are still being written.
                    std::thread::sleep(Duration::from_millis(5));
                }
                // ffmpeg has quit if this fails; the pictures' side will say why.
                if ffmpeg.write_all(bytemuck::cast_slice(&sound.take(end))).is_err() || end.is_some() {
                    return sound;
                }
            }
        })?;
        Ok(Self { thread, end, over, path })
    }

    /// Clears up once ffmpeg has exited, and hands the sound back for the next file.
    fn close(self) -> Option<Soundtrack> {
        self.over.store(true, Ordering::Relaxed);
        let sound = self.thread.join().ok();
        let _ = std::fs::remove_file(&self.path);
        sound
    }
}

/// Whether this machine's ffmpeg can encode on the GPU, found out once with a tiny test encode.
fn nvenc_works() -> bool {
    static WORKS: OnceLock<bool> = OnceLock::new();
    *WORKS.get_or_init(|| {
        Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=320x240:d=0.2"])
            .args(["-c:v", "h264_nvenc", "-f", "null", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}

/// How the file is put together: with an index every second along the way, so that it plays
/// however its making ends (no room, a power cut), where one index at the end would be lost with
/// all that came before it. Finishing turns it into an ordinary file, for the programs that only
/// know those. An ffmpeg too old for that leaves the pieces, which players take as well.
fn layout() -> &'static [&'static str] {
    static KNOWN: OnceLock<bool> = OnceLock::new();
    let known = *KNOWN.get_or_init(|| {
        Command::new("ffmpeg")
            .args(["-hide_banner", "-h", "muxer=mp4"])
            .stdin(Stdio::null())
            .output()
            .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains("hybrid_fragmented"))
    });
    // (Either way the picture and the sound start at zero, not a few frames in.)
    if known {
        &["-movflags", "+hybrid_fragmented", "-use_editlist", "1", "-frag_duration", "1000000", "-flush_packets", "1"]
    } else {
        &["-movflags", "+frag_keyframe+delay_moov+default_base_moof", "-frag_duration", "1000000", "-flush_packets", "1"]
    }
}

/// Marks the colours for what they are (see `Frame::convert`). Unmarked, some players take them
/// for the old television's, and reds come out orange.
const COLOURS: &str = "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709";

impl Ffmpeg {
    fn start(path: PathBuf, (width, height): (u32, u32), began: u64, sound: &mut Option<Soundtrack>) -> Result<Self, String> {
        let codec: &[&str] = if nvenc_works() {
            &["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "21", "-b:v", "0"]
        } else {
            &["-c:v", "libx264", "-preset", "ultrafast", "-crf", "20"]
        };
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let log = std::env::temp_dir().join(format!("evolve-ffmpeg-{}-{n}.log", std::process::id()));
        let log_file = std::fs::File::create(&log).map_err(|e| format!("create {}: {e}", log.display()))?;
        let size = format!("{width}x{height}");
        let rate = FPS.to_string();
        // A silent video is better than none.
        let sound = SoundPipe::open(log.with_extension("sock"), began, sound)
            .inspect_err(|e| eprintln!("evolve: recording without sound: {e}"))
            .ok();
        let mut ffmpeg = Command::new("ffmpeg");
        ffmpeg
            .args(["-hide_banner", "-loglevel", "error", "-y"])
            .args(["-f", "rawvideo", "-pix_fmt", "nv12", "-video_size", &size, "-framerate", &rate])
            .args(["-i", "-"]);
        if let Some(s) = &sound {
            ffmpeg
                // Told all about it here, ffmpeg needn't look for itself: it would take in five
                // seconds of sound before the second picture.
                .args(["-probesize", "32", "-analyzeduration", "1"])
                .args(["-f", if cfg!(target_endian = "big") { "f32be" } else { "f32le" }])
                .args(["-ar", &Soundtrack::RATE.to_string(), "-ac", "2"])
                .arg("-i")
                .arg(format!("unix:{}", s.path.display()))
                // The sound is ahead of the pictures, which take a moment to come back from the
                // graphics card: it's cut where they end.
                .args(["-c:a", "aac", "-b:a", "192k", "-shortest"]);
        }
        let child = ffmpeg
            .args(["-vf", COLOURS])
            .args(codec)
            .args(layout())
            .arg(&path)
            // Ctrl-C in the app's terminal is for the app, which then ends the file properly.
            .process_group(0)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::from(log_file))
            .spawn()
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    "ffmpeg isn't installed (sudo apt install ffmpeg)".to_string()
                } else {
                    format!("starting ffmpeg: {e}")
                }
            });
        let mut child = match child {
            Ok(c) => c,
            Err(e) => {
                sound.map(SoundPipe::close);
                return Err(e);
            }
        };
        let stdin = child.stdin.take();
        Ok(Self { child, stdin, path, log, size: (width, height), began, written: 0, sound })
    }

    /// The first slot not yet filled.
    fn end(&self) -> u64 {
        self.began + self.written
    }

    fn write(&mut self, data: &[u8]) -> Result<(), String> {
        let stdin = self.stdin.as_mut().ok_or("ffmpeg's input is closed")?;
        if let Err(e) = stdin.write_all(data) {
            // ffmpeg has quit: its log says why.
            self.stdin = None;
            let _ = self.child.wait();
            self.sound.take().map(SoundPipe::close);
            let why = std::fs::read_to_string(&self.log).unwrap_or_default();
            return Err(format!("ffmpeg stopped ({e}): {}", why.trim()));
        }
        self.written += 1;
        Ok(())
    }

    /// Closes ffmpeg's inputs and waits for it to finish the file.
    /// Hands back the sound for the next one.
    fn finish(mut self, sound: &mut Option<Soundtrack>) -> Result<PathBuf, String> {
        drop(self.stdin.take());
        if let Some(s) = &self.sound {
            s.end.store(self.end(), Ordering::Relaxed);
        }
        let status = self.child.wait();
        *sound = self.sound.take().and_then(SoundPipe::close);
        let status = status.map_err(|e| format!("waiting for ffmpeg: {e}"))?;
        let why = std::fs::read_to_string(&self.log).unwrap_or_default();
        let _ = std::fs::remove_file(&self.log);
        if status.success() {
            Ok(self.path)
        } else {
            Err(format!("ffmpeg failed ({status}): {}", why.trim()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::{explosion_note, still_air_note};

    /// Saves on another disk than the test's videos, which then need little room.
    const ELSEWHERE: &str = "/proc";

    /// Does `work`, or fails if that takes over a minute: then its ffmpeg is killed too, so that
    /// nothing is left waiting for it.
    fn in_time<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
        let (tx, rx) = mpsc::channel();
        let thread = std::thread::spawn(move || tx.send(work()));
        match rx.recv_timeout(Duration::from_secs(60)) {
            Ok(done) => done,
            Err(mpsc::RecvTimeoutError::Disconnected) => std::panic::resume_unwind(thread.join().unwrap_err()),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let _ = Command::new("pkill").args(["-KILL", "-x", "-P", &std::process::id().to_string(), "ffmpeg"]).status();
                panic!("still at it after a minute");
            }
        }
    }

    fn no_ffmpeg() -> bool {
        let none = Command::new("ffmpeg").arg("-version").stdout(Stdio::null()).status().is_err();
        if none {
            println!("ffmpeg isn't installed: nothing to test");
        }
        none
    }

    /// Records `frames` with `sound`.
    fn record(frames: Receiver<Frame>, sound: Soundtrack, name: &str) -> Ended {
        let path = std::env::temp_dir().join(format!("evolve-test-{name}-{}.mp4", std::process::id()));
        in_time(move || encode(frames, sound, path, ELSEWHERE.as_ref())).unwrap()
    }

    /// What ffmpeg makes of `file` with these arguments, on its standard output.
    fn ffmpeg(file: &Path, args: &[&str]) -> Vec<u8> {
        let out = Command::new("ffmpeg").args(["-v", "error", "-i"]).arg(file).args(args).arg("-").output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        out.stdout
    }

    #[test]
    fn a_video_has_its_sound_in_step_with_its_picture() {
        if no_ffmpeg() {
            return;
        }
        let (width, height) = (320u32, 240u32);
        let mut tape = Tape::default();
        let t0 = Instant::now();
        let sound = tape.start(t0);
        let (tx, rx) = mpsc::sync_channel(1000);
        let secs = Duration::from_secs_f64;
        // The app at 60 frames a second, beginning part way into a slot. Every second one is
        // captured; a flash and a bang come in the 100th; and from the 190th to the 210th the
        // window's edge is dragged, through a new size every time.
        for k in 0..260u32 {
            let at = 0.02 + k as f64 / 60.0;
            still_air_note(&tape, t0 + secs(at));
            if k == 100 {
                explosion_note(&tape, t0 + secs(at));
            }
            if k % 2 == 0 {
                let height = height + 12 * k.clamp(190, 210) - 12 * 190;
                let light = if (100..110).contains(&k) { 255 } else { 0 };
                tx.send(Frame { at: secs(at), width, height, pixels: Pixels::Rgba, data: vec![light; (width * height * 4) as usize] }).unwrap();
            }
        }
        drop(tx);
        tape.stop();
        let ended = record(rx, sound, "sync");
        let files = ended.files;
        assert_eq!(files.len(), 2, "one for each size it stayed at: {files:?}, {:?}", ended.because);
        let mut long = Vec::new();
        for f in &files {
            let small = ffmpeg(f, &["-map", "0:v", "-vf", "scale=1:1", "-pix_fmt", "gray", "-f", "rawvideo"]);
            let sound = ffmpeg(f, &["-map", "0:a", "-ac", "2", "-ar", "48000", "-f", "f32le"]);
            let sound: Vec<f32> = sound.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let (shown, heard) = (small.len() as f64 / FPS as f64, sound.len() as f64 / 96_000.0);
            assert!((shown - heard).abs() < 0.05, "{shown} s of pictures, {heard} s of sound");
            assert!(sound.iter().all(|x| x.abs() < 1.0), "a player would cut its peaks off");
            let flash = small.iter().position(|l| *l > 128).map(|n| n as f64 / FPS as f64);
            let bang = sound.iter().position(|x| x.abs() > 0.05).map(|n| n as f64 / 96_000.0);
            long.push((shown, flash, bang));
            let _ = std::fs::remove_file(f);
        }
        println!("{long:?}");
        let (Some(flash), Some(bang)) = (long[0].1, long[0].2) else {
            panic!("no flash or no bang: {long:?}");
        };
        assert!((bang - flash).abs() < 0.04, "a flash at {flash} s, its bang at {bang} s");
        assert_eq!(long[1].1, None);
        assert!((long[0].0 + long[1].0 - 130.0 / 30.0).abs() < 0.01, "a frame lost or shown twice");
    }

    #[test]
    fn colours_come_back_as_they_were() {
        if no_ffmpeg() {
            return;
        }
        // The Stop button's red, grass, sea and sun, side by side.
        let colours = [[190u8, 30, 30], [90, 140, 70], [40, 80, 200], [230, 200, 40]];
        // (Odd sizes, whose last row and column are left out.)
        let (width, height) = (401u32, 241u32);
        let data: Vec<u8> = (0..width * height)
            .flat_map(|k| {
                let [r, g, b] = colours[(k % width / 100).min(3) as usize];
                [b, g, r, 255]
            })
            .collect();
        let mut tape = Tape::default();
        let sound = tape.start(Instant::now());
        tape.stop();
        let (tx, rx) = mpsc::sync_channel(100);
        for k in 0..15 {
            tx.send(Frame { at: slot_start(k) + Duration::from_millis(5), width, height, pixels: Pixels::Bgra, data: data.clone() }).unwrap();
        }
        drop(tx);
        let file = record(rx, sound, "colours").files.remove(0);
        // As a player shows them that goes by what the file says, and one that takes it for granted.
        for matrix in ["auto", "bt709"] {
            let shown = ffmpeg(&file, &["-frames:v", "1", "-vf", &format!("scale=in_color_matrix={matrix},format=rgb24"), "-f", "rawvideo"]);
            for (k, c) in colours.iter().enumerate() {
                let at = (120 * 400 + k * 100 + 50) * 3;
                let off = (0..3).map(|i| shown[at + i].abs_diff(c[i])).max().unwrap();
                assert!(off <= 5, "{c:?} is shown as {:?} (matrix: {matrix})", &shown[at..at + 3]);
            }
        }
        let _ = std::fs::remove_file(file);
    }

    /// A recorder in the middle of a recording, by the clock, of a world whose sound hasn't begun
    /// (it's still loading), with its file.
    fn recording(tape: &mut Tape, name: &str) -> (Recorder, PathBuf) {
        let path = std::env::temp_dir().join(format!("evolve-test-{name}-{}.mp4", std::process::id()));
        let (tx, rx) = mpsc::sync_channel(QUEUE);
        let started = Instant::now();
        let (sound, to) = (tape.start(started), path.clone());
        let worker = std::thread::spawn(move || encode(rx, sound, to, ELSEWHERE.as_ref()));
        let picture = |at| Frame { at, width: 640, height: 480, pixels: Pixels::Bgra, data: vec![90; 640 * 480 * 4] };
        for _ in 0..45 {
            let _ = tx.try_send(picture(started.elapsed()));
            std::thread::sleep(Duration::from_millis(33));
        }
        let mut rec = Recorder::default();
        rec.session = Some(Session { started, tx, worker, tally: Default::default(), stutter: Stutter::default(), slot: None });
        (rec, path)
    }

    fn seconds_of(file: &Path) -> f32 {
        ffmpeg(file, &["-map", "0:v", "-vf", "scale=1:1", "-pix_fmt", "gray", "-f", "rawvideo"]).len() as f32 / FPS as f32
    }

    #[test]
    fn stopping_and_quitting_before_there_is_any_sound_end_the_file() {
        if no_ffmpeg() {
            return;
        }
        nvenc_works();
        for quit in [false, true] {
            let (took, long) = in_time(move || {
                let mut tape = Tape::default();
                let (mut rec, path) = recording(&mut tape, if quit { "quit" } else { "stop" });
                let t = Instant::now();
                if !quit {
                    rec.stop();
                    tape.stop();
                    while !rec.finishing[0].is_finished() {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
                // (Quitting, the app still holds the tape.)
                drop(rec);
                let took = t.elapsed();
                let long = seconds_of(&path);
                let _ = std::fs::remove_file(path);
                (took, long)
            });
            println!("quit: {quit}: {took:?} to finish {long} s");
            assert!(took < EXIT_WAIT, "quit: {quit}: {took:?}");
            assert!((1.2..2.0).contains(&long), "quit: {quit}: {long} s of video");
        }
    }

    #[test]
    fn a_killed_ffmpeg_ends_the_recording() {
        if no_ffmpeg() {
            return;
        }
        // There's a folder where the file should go: ffmpeg quits as it starts.
        let path = std::env::temp_dir().join(format!("evolve-test-taken-{}.mp4", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        let to = path.clone();
        let said = in_time(move || {
            let mut tape = Tape::default();
            let sound = tape.start(Instant::now());
            let (tx, rx) = mpsc::sync_channel(QUEUE);
            let worker = std::thread::spawn(move || encode(rx, sound, to, ELSEWHERE.as_ref()));
            let mut k = 0;
            while !worker.is_finished() {
                let _ = tx.try_send(Frame { at: slot_start(k), width: 640, height: 480, pixels: Pixels::Rgba, data: vec![90; 640 * 480 * 4] });
                k += 1;
                std::thread::sleep(Duration::from_millis(5));
            }
            worker.join().unwrap().err()
        });
        let _ = std::fs::remove_dir(path);
        assert!(said.as_ref().is_some_and(|s| s.contains("ffmpeg")), "{said:?}");
    }

    #[test]
    fn a_dead_ffmpeg_after_the_last_sound_is_noticed() {
        let mut tape = Tape::default();
        let mut sound = Some(tape.start(Instant::now()));
        tape.stop();
        let path = std::env::temp_dir().join(format!("evolve-test-{}.sock", std::process::id()));
        let pipe = SoundPipe::open(path.clone(), 0, &mut sound).unwrap();
        let ffmpeg = std::os::unix::net::UnixStream::connect(&path).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        drop(ffmpeg);
        let closing = std::thread::spawn(move || pipe.close().is_some());
        let t = Instant::now();
        while !closing.is_finished() {
            assert!(t.elapsed() < Duration::from_secs(5), "it waits for a sound that never comes");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(closing.join().unwrap(), "the sound is handed back");
    }

    #[test]
    fn room_is_left_for_the_worlds() {
        let same = "      Avail Filesystem\n87960930222 /dev/nvme0n1p2\n87960930222 /dev/nvme0n1p2\n";
        assert_eq!(free_space(same), Some((87_960_930_222, true)));
        let apart = "Avail Filesystem\n 5000000000 tmpfs\n87960930222 /dev/nvme0n1p2\n";
        assert_eq!(free_space(apart), Some((5_000_000_000, false)));
        assert_eq!(free_space("Avail Filesystem\n 7 /dev/sda1\n"), Some((7, true)), "no saves yet");
        assert_eq!(free_space(""), None);
        println!("here: {:?}", no_room(&std::env::temp_dir().join("x.mp4"), &std::env::temp_dir()));
        let said = Ended { files: vec!["/v/a.mp4".into()], because: Some("no room".into()) }.to_string();
        assert_eq!(said, "Recording stopped: no room. Saved: /v/a.mp4");
    }

    #[test]
    fn a_picture_of_nothing_is_told_from_a_dark_one() {
        assert!(!drawn(&[0; 400]));
        assert!(drawn(&[0, 0, 0, 255].repeat(100)), "a black night is still a picture");
    }

    #[test]
    fn an_encoder_that_cannot_keep_up_is_told_of_once() {
        // How often the user is told in `secs` seconds, and what share of the pictures is lost, if
        // the encoder does `new` pictures a second and `held` repeats of one, and none come in the
        // first `wait` seconds after the first.
        let told = |new: f64, held: f64, wait: u64, secs: u64| {
            let (mut stutter, mut queue) = (Stutter::default(), std::collections::VecDeque::new());
            // The encoder's next slot to fill, and when it's done with what it has taken.
            let (mut end, mut done, mut dropped, mut told) = (0, 0.0, 0, 0);
            for slot in (0..secs * 30).filter(|s| *s == 0 || *s >= wait * 30) {
                let now = slot as f64 / 30.0;
                while done <= now && let Some(s) = queue.pop_front() {
                    done = f64::max(done, s as f64 / 30.0) + (s - end) as f64 / held + 1.0 / new;
                    end = s + 1;
                }
                if queue.len() < QUEUE {
                    queue.push_back(slot);
                } else {
                    dropped += 1;
                }
                told += stutter.is_news(dropped, Duration::from_secs_f64(now)) as u32;
            }
            println!("{new} new and {held} held a second, after {wait} s: {dropped} of {} lost, told {told} times", (secs - wait) * 30);
            told
        };
        assert_eq!(told(37.0, 75.0, 0, 60), 0, "it keeps up");
        assert_eq!(told(37.0, 75.0, 10, 60), 0, "it soon catches up with a world that took long to load");
        // However fast it repeats pictures, new ones are lost.
        assert_eq!(told(20.0, 75.0, 0, 60), 1);
        assert_eq!(told(10.0, 300.0, 0, 60), 1);
        assert_eq!(told(20.0, 20.0, 0, 60), 1);
        // One bad patch and, once that's long over, another.
        let mut stutter = Stutter::default();
        let mut dropped = 0;
        let news = (0..100).filter(|t| {
            dropped += if (10..30).contains(t) || (60..80).contains(t) { 12 } else { 1 };
            stutter.is_news(dropped, Duration::from_secs(*t))
        });
        assert_eq!(news.count(), 2);
    }
}
