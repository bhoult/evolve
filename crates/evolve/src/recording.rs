//! Recording the window to a video file (R or F10, or a Record button). Every frame the
//! window is captured as shown, the 3D view with whatever panels and overlays are open, and
//! streamed to an ffmpeg process that encodes it on the GPU (NVENC) if it can, else on the CPU,
//! along with the sound (see `audio/tape.rs`), which is there even if the app is muted.
//!
//! Frames are paced by the wall clock to a steady 30 per second, so the video plays back in real
//! time however the frame rate wanders: a slow frame is shown for longer, and frames that come
//! faster than that are skipped. If encoding falls behind, frames are dropped rather than
//! stalling the app. A window resized mid-recording starts a new file (`-2`, `-3`, ...).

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
    finishing: Vec<JoinHandle<Result<Vec<PathBuf>, String>>>,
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
    worker: JoinHandle<Result<Vec<PathBuf>, String>>,
    dropped: Arc<AtomicU64>,
    /// The last video frame slot (1/30 s) a capture was asked for: faster frames aren't needed.
    slot: Option<u64>,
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
        let worker = std::thread::Builder::new()
            .name("evolve-recording".into())
            .spawn({
                let path = path.clone();
                move || encode(rx, sound, path)
            });
        match worker {
            Ok(worker) => {
                self.session = Some(Session { started, tx, worker, dropped: Arc::default(), slot: None });
                self.tell(format!("Recording to {}", path.display()));
            }
            Err(e) => self.tell(format!("Couldn't start recording: {e}")),
        }
    }

    /// Stops recording; the file is finished in the background.
    fn stop(&mut self) {
        if let Some(s) = self.session.take() {
            let dropped = s.dropped.load(Ordering::Relaxed);
            if dropped > 0 {
                eprintln!("evolve: recording dropped {dropped} frames the encoder couldn't keep up with");
            }
            drop(s.tx);
            self.finishing.push(s.worker);
        }
    }

    fn report(&mut self, result: std::thread::Result<Result<Vec<PathBuf>, String>>) {
        match result {
            Ok(Ok(files)) if !files.is_empty() => {
                let names: Vec<String> = files.iter().map(|f| f.display().to_string()).collect();
                self.tell(format!("Recording saved: {}", names.join(", ")));
            }
            Ok(Ok(_)) => self.tell("Recording stopped before any frame was captured".into()),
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
                    Ok(Ok(files)) => files.iter().for_each(|f| eprintln!("evolve: recording saved: {}", f.display())),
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
    let _ = std::thread::Builder::new().name("evolve-nvenc-probe".into()).spawn(nvenc_works);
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
    let (tx, dropped) = (s.tx.clone(), s.dropped.clone());
    commands.spawn(Screenshot::primary_window()).observe(move |mut cap: On<ScreenshotCaptured>| {
        let image = &mut cap.event_mut().image;
        let (width, height) = (image.width(), image.height());
        let Some(pixels) = Pixels::of(image.texture_descriptor.format) else {
            return;
        };
        let Some(data) = image.data.take() else {
            return;
        };
        if tx.try_send(Frame { at, width, height, pixels, data }).is_err() {
            dropped.fetch_add(1, Ordering::Relaxed);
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

    fn ffmpeg_name(self) -> &'static str {
        match self {
            Self::Bgra => "bgra",
            Self::Rgba => "rgba",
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

/// The time slot of the video (1/30 s) that `at` falls in.
fn slot(at: Duration) -> u64 {
    (at.as_secs_f64() * FPS as f64) as u64
}

fn slot_start(slot: u64) -> Duration {
    Duration::from_secs_f64(slot as f64 / FPS as f64)
}

/// The encoder thread: writes frames to ffmpeg at a steady rate, and the sound that goes with
/// them, until the channel closes. Returns the files written.
fn encode(rx: Receiver<Frame>, sound: Soundtrack, path: PathBuf) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    let mut sound = Some(sound);
    let mut out: Option<Ffmpeg> = None;
    let mut last: Option<Vec<u8>> = None;
    for frame in rx {
        // Frames come once a slot, but anywhere within it: timed from the first one's own moment
        // rather than its slot's start, half of them would land a slot early.
        let slot = slot(frame.at);
        let fits = out
            .as_ref()
            .is_some_and(|o| (o.width, o.height, o.pixels) == (frame.width, frame.height, frame.pixels));
        if !fits {
            if let Some(o) = out.take() {
                files.push(o.finish(&mut sound)?);
            }
            let part = if files.is_empty() { path.clone() } else { numbered(&path, files.len() + 1) };
            out = Some(Ffmpeg::start(part, frame.width, frame.height, frame.pixels, slot, &mut sound)?);
            last = None;
        }
        let o = out.as_mut().expect("just started");
        // A gap: hold the previous picture until this one's time.
        if let Some(prev) = &last {
            while o.end() < slot {
                o.write(prev)?;
            }
        }
        if o.end() <= slot {
            o.write(&frame.data)?;
        }
        last = Some(frame.data);
    }
    if let Some(o) = out.take() {
        files.push(o.finish(&mut sound)?);
    }
    Ok(files)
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
    width: u32,
    height: u32,
    pixels: Pixels,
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

impl Ffmpeg {
    fn start(path: PathBuf, width: u32, height: u32, pixels: Pixels, began: u64, sound: &mut Option<Soundtrack>) -> Result<Self, String> {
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
            .args(["-f", "rawvideo", "-pix_fmt", pixels.ffmpeg_name(), "-video_size", &size, "-framerate", &rate])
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
            // yuv420p needs even sizes.
            .args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
            .args(codec)
            .args(["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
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
        Ok(Self { child, stdin, path, log, width, height, pixels, began, written: 0, sound })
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

    /// What ffmpeg makes of `file` with these arguments, on its standard output.
    fn ffmpeg(file: &Path, args: &[&str]) -> Vec<u8> {
        let out = Command::new("ffmpeg").args(["-v", "error", "-i"]).arg(file).args(args).arg("-").output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        out.stdout
    }

    #[test]
    fn a_video_has_its_sound_in_step_with_its_picture() {
        if Command::new("ffmpeg").arg("-version").stdout(Stdio::null()).status().is_err() {
            println!("ffmpeg isn't installed: nothing to test");
            return;
        }
        let (width, height) = (320u32, 240u32);
        let mut tape = Tape::default();
        let t0 = Instant::now();
        let sound = tape.start(t0);
        let (tx, rx) = mpsc::sync_channel(1000);
        let secs = Duration::from_secs_f64;
        // The app at 60 frames a second, beginning part way into a slot. Every second one is
        // captured; a flash and a bang come in the 100th; and the window grows at the 190th.
        for k in 0..260 {
            let at = 0.02 + k as f64 / 60.0;
            still_air_note(&tape, t0 + secs(at));
            if k == 100 {
                explosion_note(&tape, t0 + secs(at));
            }
            if k % 2 == 0 {
                let height = if k < 190 { height } else { height * 2 };
                let light = if (100..110).contains(&k) { 255 } else { 0 };
                tx.send(Frame { at: secs(at), width, height, pixels: Pixels::Rgba, data: vec![light; (width * height * 4) as usize] }).unwrap();
            }
        }
        drop(tx);
        tape.stop();
        let path = std::env::temp_dir().join(format!("evolve-test-{}.mp4", std::process::id()));
        let files = encode(rx, sound, path).unwrap();
        assert_eq!(files.len(), 2);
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
}
