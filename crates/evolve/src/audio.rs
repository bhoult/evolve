//! Sound, all synthesized (no sound files): wind, rain, surf, streams and thunder, set by the
//! weather, the time of day and where the camera is; the creatures' own calls, each in its
//! genetic voice; bites, kills, births, new generations, splashes, bubbles and bodies hitting the
//! ground; and acts of god. Every sound comes from where it happens (left or right); with
//! distance from the camera it fades, dulls and echoes more, and under water it's muffled.
//!
//! The synth (`synth.rs`) runs on the audio device's thread (cpal). Bevy hands it ambience levels
//! through atomics and one-shot sounds through a channel, so the two never wait on each other.

use std::f32::consts::TAU;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bevy::prelude::*;
use evolve_sim::acts::{TSUNAMI_HEIGHT, TotemKind};
use evolve_sim::snapshot::HighlightKind;
use evolve_sim::terrain::Terrain;

use crate::camera::MainCamera;
use crate::streams::Streams;
use crate::weather_fx::LightningStrike;
use crate::{Args, Snap};

#[cfg(test)]
mod scenes;
mod synth;
mod tape;

pub use synth::Sfx;
use synth::{Air, Levels, SoundEvent, Synth, call_length, store};
use tape::Heard;
pub use tape::{Soundtrack, Tape};
#[cfg(test)]
pub use tape::{explosion_note, still_air_note};

pub struct AudioPlugin;

impl Plugin for AudioPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SoundSettings>()
            .init_resource::<Tape>()
            .add_message::<PlaySound>()
            .add_systems(Startup, start_audio)
            .add_systems(Update, feed_audio);
    }
}

/// Play a sound from a place in the world (for sounds the app makes itself, like a meteor's
/// fall, rather than ones from the sim's highlights).
#[derive(Message, Clone, Copy)]
pub struct PlaySound {
    pub sfx: Sfx,
    pub at: Vec3,
    /// Loudness at the source.
    pub gain: f32,
    /// Quietest it gets however far away.
    pub floor: f32,
}

/// What the user controls.
#[derive(Resource)]
pub struct SoundSettings {
    pub muted: bool,
    pub volume: f32,
    /// Why there's no sound, if there isn't.
    pub error: Option<String>,
}

impl Default for SoundSettings {
    fn default() -> Self {
        Self {
            muted: false,
            volume: 0.7,
            error: None,
        }
    }
}

// ── The device ─────────────────────────────────────────────────────────

/// Keeps the link to the audio thread.
#[derive(Resource)]
struct Sound {
    levels: Arc<Levels>,
    /// Bounded, so sounds don't pile up while no device is draining them.
    events: SyncSender<SoundEvent>,
    /// The device playing, or why there's none (the thread keeps trying).
    status: Arc<Mutex<Result<String, String>>>,
}

/// How good a device is, 0 best: through PipeWire or PulseAudio, which share the speakers and
/// follow the desktop's choice of them, then ALSA's default, then anything else.
fn rank(name: &str) -> u32 {
    match name {
        "pipewire" => 0,
        "pulse" => 1,
        "default" => 2,
        _ => 3,
    }
}

/// Output devices to try, best first, but `silent` (which opened and then never played) last.
fn output_devices(host: &cpal::Host, silent: Option<&str>) -> Vec<cpal::Device> {
    use cpal::traits::{DeviceTrait, HostTrait};
    let mut all: Vec<cpal::Device> = host.output_devices().map(|d| d.collect()).unwrap_or_default();
    if let Some(d) = host.default_output_device()
        && !all.iter().any(|x| x.name().ok() == d.name().ok())
    {
        all.push(d);
    }
    all.sort_by_cached_key(|d| {
        let name = d.name().unwrap_or_default();
        (silent == Some(name.as_str()), rank(&name))
    });
    all
}

/// Whether a better device than `name` would play: after the sound server was away for a moment,
/// say, and the bare sound card was all there was.
fn better_than(name: &str, silent: Option<&str>) -> bool {
    use cpal::traits::DeviceTrait;
    output_devices(&cpal::default_host(), silent)
        .iter()
        .take_while(|d| d.name().is_ok_and(|n| rank(&n) < rank(name)))
        .any(|d| d.default_output_config().is_ok())
}

/// How a stream is doing, as seen from its callbacks.
struct Health {
    started: Instant,
    /// Set by any stream error.
    broken: AtomicBool,
    /// When audio was last asked for, in milliseconds since `started` (0: not yet).
    last_callback_ms: AtomicU64,
    /// When an error was last logged, likewise (errors can repeat thousands of times a second).
    last_log_ms: AtomicU64,
}

/// A stream that hasn't asked for audio in this long has stalled.
const STALL: Duration = Duration::from_secs(4);
/// The same for its first: a stream can take several seconds to begin, and tearing it down then
/// only starts the wait over.
const BEGIN: Duration = Duration::from_secs(60);

impl Health {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            broken: AtomicBool::new(false),
            last_callback_ms: AtomicU64::new(0),
            last_log_ms: AtomicU64::new(0),
        }
    }

    fn now_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    /// Whether it has asked for any audio yet.
    fn plays(&self) -> bool {
        self.last_callback_ms.load(Ordering::Relaxed) > 0
    }

    /// Not broken, and not stalled.
    fn ok(&self) -> bool {
        self.ok_at(self.now_ms())
    }

    fn ok_at(&self, now_ms: u64) -> bool {
        let quiet = now_ms.saturating_sub(self.last_callback_ms.load(Ordering::Relaxed));
        let patience = if self.plays() { STALL } else { BEGIN };
        !self.broken.load(Ordering::Relaxed) && quiet < patience.as_millis() as u64
    }
}

/// Starts playing on the first device that works. Returns the stream, its device's name, and how
/// it's doing.
fn open_any(synth: &Arc<Mutex<Synth>>, silent: Option<&str>) -> Result<(cpal::Stream, String, Arc<Health>), String> {
    use cpal::traits::{DeviceTrait, StreamTrait};
    let host = cpal::default_host();
    let mut why = String::from("no audio output device");
    for device in output_devices(&host, silent) {
        let name = device.name().unwrap_or_else(|_| "audio".into());
        let tried = (|| -> Result<(cpal::Stream, Arc<Health>), String> {
            let supported = device.default_output_config().map_err(|e| e.to_string())?;
            let format = supported.sample_format();
            let config: cpal::StreamConfig = supported.into();
            if let Ok(mut s) = synth.lock() {
                s.set_rate(config.sample_rate.0 as f32);
                // What was sent to the last device and never heard, all at once, is a bang.
                s.forget_waiting();
            }
            let health = Arc::new(Health::new());
            let stream = match format {
                cpal::SampleFormat::F32 => build::<f32>(&device, &config, synth.clone(), health.clone()),
                cpal::SampleFormat::I16 => build::<i16>(&device, &config, synth.clone(), health.clone()),
                cpal::SampleFormat::U16 => build::<u16>(&device, &config, synth.clone(), health.clone()),
                cpal::SampleFormat::I32 => build::<i32>(&device, &config, synth.clone(), health.clone()),
                other => return Err(format!("unsupported sample format {other}")),
            }
            .map_err(|e| e.to_string())?;
            stream.play().map_err(|e| e.to_string())?;
            Ok((stream, health))
        })();
        match tried {
            Ok((stream, health)) => return Ok((stream, name, health)),
            Err(e) => why = format!("{name}: {e}"),
        }
    }
    Err(why)
}

/// Runs the audio device on a thread of its own (a stream must stay on the thread that made it),
/// reopening it whenever it fails, stalls or there was none: unplugged headsets, a call app
/// taking the speakers, and so on. `silent` is a device that opened last time and never played.
fn run_output(synth: Arc<Mutex<Synth>>, status: Arc<Mutex<Result<String, String>>>, silent: Option<String>) {
    let set = |s: Result<String, String>| {
        if let Ok(mut st) = status.lock() {
            *st = s;
        }
    };
    // Looking through the devices is slow and fills the log with ALSA's complaints: it's done
    // less and less often.
    let mut pause = Duration::from_secs(5);
    loop {
        match open_any(&synth, silent.as_deref()) {
            Ok((stream, name, health)) => {
                let mut told = false;
                while health.ok() && !health.plays() {
                    std::thread::sleep(Duration::from_millis(50));
                    if !told && health.now_ms() > 3000 {
                        told = true;
                        set(Err(format!("waiting for {name} to play")));
                    }
                }
                if health.plays() {
                    set(Ok(name.clone()));
                }
                let (mut look, mut wait) = (Instant::now(), Duration::from_secs(60));
                while health.ok() {
                    std::thread::sleep(Duration::from_millis(500));
                    if rank(&name) > 0 && look.elapsed() > wait {
                        if better_than(&name, silent.as_deref()) {
                            break;
                        }
                        (look, wait) = (Instant::now(), (wait * 2).min(Duration::from_secs(3600)));
                    }
                }
                let silent = (!health.plays()).then_some(name);
                set(Err("audio device was lost; reconnecting".into()));
                // Dropping a dead stream can block for good (cpal waits for its worker, which may
                // be stuck retrying the device), so reconnect from a fresh thread and leave this
                // one to drop it.
                let (synth, status) = (synth.clone(), status.clone());
                let respawned = std::thread::Builder::new().name("evolve-audio".into()).spawn(move || {
                    std::thread::sleep(Duration::from_secs(1));
                    run_output(synth, status, silent);
                });
                if let Err(e) = respawned {
                    set(Err(format!("audio thread: {e}")));
                }
                drop(stream);
                return;
            }
            Err(e) => {
                set(Err(e));
                std::thread::sleep(pause);
                pause = (pause * 2).min(Duration::from_secs(60));
            }
        }
    }
}

fn build<T: cpal::SizedSample + cpal::FromSample<f32>>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    synth: Arc<Mutex<Synth>>,
    health: Arc<Health>,
) -> Result<cpal::Stream, cpal::BuildStreamError> {
    use cpal::traits::DeviceTrait;
    let channels = (config.channels as usize).max(1);
    // Filled as many times as it takes, so the callback never has to make room.
    let mut buf = vec![0.0f32; 1024 * channels];
    let errors = health.clone();
    device.build_output_stream(
        config,
        move |data: &mut [T], _| {
            health.last_callback_ms.store(health.now_ms().max(1), Ordering::Relaxed);
            let mut synth = synth.try_lock().ok();
            for part in data.chunks_mut(buf.len()) {
                let buf = &mut buf[..part.len()];
                match &mut synth {
                    Some(s) => s.render(buf, channels),
                    None => buf.fill(0.0),
                }
                for (o, s) in part.iter_mut().zip(buf.iter()) {
                    *o = T::from_sample(*s);
                }
            }
        },
        move |e| {
            // Any error means a reconnect. A dead device can report errors in a tight loop, so
            // log at most every 10 s, and slow the loop down once the stream is given up on.
            let was_broken = errors.broken.swap(true, Ordering::Relaxed);
            let now = errors.now_ms();
            let last = errors.last_log_ms.load(Ordering::Relaxed);
            if !was_broken || now.saturating_sub(last) >= 10_000 {
                errors.last_log_ms.store(now, Ordering::Relaxed);
                eprintln!("evolve: audio: {e}");
            }
            if was_broken {
                std::thread::sleep(Duration::from_millis(100));
            }
        },
        None,
    )
}

fn start_audio(mut commands: Commands, args: Res<Args>, mut settings: ResMut<SoundSettings>) {
    // Automated screenshot runs stay quiet.
    settings.muted = args.mute || args.screenshot.is_some();
    let levels = Arc::new(Levels::default());
    let (tx, rx) = mpsc::sync_channel(256);
    let synth = Arc::new(Mutex::new(Synth::new(48_000.0, levels.clone(), rx)));
    let opening = "opening the audio device".to_string();
    settings.error = Some(opening.clone());
    let status = Arc::new(Mutex::new(Err(opening)));
    let st = status.clone();
    if let Err(e) = std::thread::Builder::new()
        .name("evolve-audio".into())
        .spawn(move || run_output(synth, st, None))
    {
        settings.error = Some(e.to_string());
    }
    commands.insert_resource(Sound { levels, events: tx, status });
}

/// What happened within so short a frame may as well be heard at once, seconds, and the longest
/// time that what a long one brings is spread over.
const TOGETHER: f32 = 0.1;
const MOST_SPREAD: f32 = 1.5;

/// Within this many meters of the camera a sound plays at full strength.
const NEAR: f32 = 6.0;

/// How loud a sound is at a distance from the camera: full within `NEAR`, then falling as 1/d
/// (halving with each doubling of distance, as sound does in open air).
fn distance_gain(d: f32) -> f32 {
    (NEAR / d.max(NEAR)).min(1.0)
}

/// Listens for running water at a few dozen spots around `around` (more of them close by): how
/// much there is, weighted by how near `ear` it is, and which way it lies (x, z; as long as the
/// amount if it's all on one side). Only a sample: streams are narrow, so average a few. Water that
/// no stream `runs` by, a film on an even slope, isn't heard.
fn running_water(t: &Terrain, runs: impl Fn(Vec2) -> bool, sea: f32, around: Vec2, ear: Vec3, rng: &mut u32) -> (f32, Vec2) {
    const SPOTS: usize = 60;
    /// How far around it listens, m.
    const REACH: f32 = 45.0;
    if t.water.len() != t.heights.len() {
        return (0.0, Vec2::ZERO);
    }
    let half = t.half() - 1.0;
    let (mut sum, mut side) = (0.0, Vec2::ZERO);
    for _ in 0..SPOTS {
        let off = Vec2::from_angle(rand(rng) * TAU) * REACH * rand(rng);
        let p = around + off;
        if p.x.abs() > half || p.y.abs() > half {
            continue;
        }
        let depth = t.water_at(p.x, p.y);
        let y = t.height_at(p.x, p.y) + depth;
        if depth < 0.03 || y <= sea || !runs(p) {
            continue;
        }
        // Still water (its surface level) makes no sound; the steeper it falls, the more.
        let surface = |x: f32, z: f32| t.height_at(x, z) + t.water_at(x, z);
        let fall = Vec2::new(surface(p.x + 1.0, p.y) - surface(p.x - 1.0, p.y), surface(p.x, p.y + 1.0) - surface(p.x, p.y - 1.0)) * 0.5;
        let rush = ((fall.length() - 0.01) / 0.12).clamp(0.0, 1.0) * (depth / 0.12).min(1.0);
        let to = Vec3::new(p.x, y, p.y) - ear;
        let heard = rush / (1.0 + to.length_squared() / 900.0);
        sum += heard;
        side += Vec2::new(to.x, to.z).normalize_or_zero() * heard;
    }
    (sum / SPOTS as f32, side / SPOTS as f32)
}

fn rand(s: &mut u32) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    *s as f32 / u32::MAX as f32
}

/// What an ordinary creature weighs, kg: heavier ones have bigger throats, and deeper hollows in
/// their voices.
const ORDINARY: f32 = 150.0;

/// Those heard calling lately. The sim tells of a call as it starts and twice a second for as
/// long as it lasts, which for a creature that has evolved to call without end is all its life:
/// played as they come, that's a metronome. So each calls as animals do: a few times over, a
/// breath between, then not for a while, and less and less often the longer it goes on.
#[derive(Default)]
struct Callers(Vec<Caller>);

struct Caller {
    id: u64,
    /// When it last wanted to call, and when it next will.
    wanted: f64,
    next: f64,
    /// Calls left in this bout, and bouts so far.
    left: u32,
    bouts: u32,
}

impl Callers {
    /// After this long without wanting to, a creature starts afresh, seconds.
    const FORGET: f64 = 3.0;

    /// Whether `id`, who wants to call (which takes `length` seconds), does so now.
    fn speaks(&mut self, id: u64, length: f32, now: f64, rng: &mut u32) -> bool {
        self.0.retain(|c| (now - c.wanted).abs() < Self::FORGET);
        let k = self.0.iter().position(|c| c.id == id).unwrap_or_else(|| {
            self.0.push(Caller { id, wanted: now, next: now, left: 1 + (rand(rng) * 2.99) as u32, bouts: 0 });
            self.0.len() - 1
        });
        let c = &mut self.0[k];
        c.wanted = now;
        if now < c.next {
            return false;
        }
        c.left -= 1;
        let rest = if c.left > 0 {
            0.25 + 0.9 * rand(rng)
        } else {
            c.left = 1 + (rand(rng) * 2.99) as u32;
            c.bouts += 1;
            (2.0 + 5.0 * rand(rng)) * (1.0 + 0.5 * c.bouts.min(6) as f32)
        };
        c.next = now + (length + rest) as f64;
        true
    }
}

/// How much thudding there is. Creatures are heavy and clumsy: in an ordinary crowd dozens of
/// limbs a second slam into the ground, and all at full strength they're a wall of drums that
/// nothing else is heard through. As an ear does, this gets used to it: the more there are, the
/// less those no louder than usual count, while a real fall still lands. And a fall is one sound,
/// though every part of the body reports it.
#[derive(Default)]
struct Thuds {
    /// How many there were lately.
    often: f32,
    /// How loud they usually are.
    usual: f32,
    /// How loud the last is still sounding.
    ringing: f32,
}

impl Thuds {
    fn pass(&mut self, seconds: f32) {
        self.often *= (-seconds / 2.0).exp();
        self.ringing *= (-seconds / 0.15).exp();
    }

    /// How loud one of loudness `gain` is to be.
    fn weigh(&mut self, gain: f32) -> f32 {
        let common = self.often / (self.often + 4.0);
        let stands_out = (0.25 * gain / self.usual.max(0.01)).clamp(0.15, 1.0);
        self.often += 1.0;
        self.usual += (gain - self.usual) * 0.1;
        let (own, ringing) = (gain * gain, self.ringing * self.ringing);
        self.ringing = self.ringing.max(gain);
        gain * (1.0 - common * (1.0 - stands_out)) * own / (own + ringing).max(1e-9)
    }
}

#[derive(Default)]
struct FeedState {
    epoch: u64,
    last_seq: u64,
    /// When each kind of sound last played, to keep a busy world from turning into noise.
    last: Vec<(Sfx, f64)>,
    callers: Callers,
    thuds: Thuds,
    next_thunder: f64,
    /// Thunder on its way: (when it arrives, near, gain, pan, how far off it struck).
    thunder: Vec<(f64, bool, f32, f32, f32)>,
    /// The air as it was last heard.
    air: Air,
    /// When the trees around were last counted, for the wind in their leaves.
    leaves_at: f64,
    /// Running water heard lately, how much and which way, and when to listen again.
    stream: (f32, Vec2),
    stream_at: f64,
    /// How many totems stood when last looked.
    totems: usize,
    rng: u32,
}

#[allow(clippy::too_many_arguments)]
fn feed_audio(
    sound: Option<Res<Sound>>,
    tape: Res<Tape>,
    mut settings: ResMut<SoundSettings>,
    (snap, streams): (Res<Snap>, Res<Streams>),
    time: Res<Time<Real>>,
    camera: Query<&GlobalTransform, With<MainCamera>>,
    mut strikes: MessageReader<LightningStrike>,
    mut sounds: MessageReader<PlaySound>,
    mut st: Local<FeedState>,
) {
    let Some(sound) = sound else {
        return;
    };
    if let Ok(st) = sound.status.try_lock() {
        let error = st.as_ref().err().cloned();
        if error != settings.error {
            match &*st {
                Ok(name) => info!("sound on {name}"),
                Err(e) => warn!("no sound yet: {e}"),
            }
            settings.error = error;
        }
    }
    store(&sound.levels.master, if settings.muted { 0.0 } else { settings.volume });
    let Ok(cam) = camera.single() else {
        return;
    };
    let snap = &*snap.0;
    let t = &snap.terrain;
    if t.res < 3 {
        return;
    }
    // (Real time: the game's own goes by a quarter of a second a frame at most, so a hidden
    // window's thunder came four times too late.)
    let now = time.elapsed_secs_f64();
    if st.rng == 0 {
        st.rng = 0x2545_F491;
    }
    let w = &snap.weather;
    let wl = snap.params.water_level;
    let pos = cam.translation();
    let ground = t.height_at(pos.x, pos.z).max(wl);
    // How much of what's below the camera is water, sampled around the spot it looks at, and how much
    // of that has the open sea's waves: a pond makes no surf.
    let fwd = cam.forward().as_vec3();
    let look = if fwd.y < -0.05 { pos + fwd * ((pos.y - ground) / -fwd.y).min(400.0) } else { pos };
    let mut water = 0.0;
    let mut waves = 0.0;
    let mut water_at = Vec2::ZERO;
    for k in 0..12 {
        let a = k as f32 * TAU / 12.0;
        for r in [8.0, 20.0] {
            let (x, z) = (look.x + a.cos() * r, look.z + a.sin() * r);
            if t.height_at(x, z) < wl {
                let open = streams.net.open_at(x, z);
                water += 1.0;
                waves += open;
                water_at += Vec2::from_angle(a) * open;
            }
        }
    }
    // Which side the water lies on: none in particular when it's all around.
    let right = cam.right().as_vec3();
    let water_side = water_at.dot(Vec2::new(right.x, right.z)) / f32::max(waves, 1.0);
    let (water, waves) = (water / 24.0, waves / 24.0);
    let near = 1.0 / (1.0 + ((pos.y - ground).max(0.0) / 60.0).powi(2));
    let wind = ((w.wind[0].powi(2) + w.wind[1].powi(2)).sqrt() / 18.0).min(1.2);
    // A tsunami roars from wherever its crest is.
    let (wave, wave_side) = snap.tsunami.map_or((0.0, 0.0), |(dir, front, height)| {
        let dir = Vec2::from(dir);
        let ahead = front - dir.dot(Vec2::new(pos.x, pos.z));
        let side = dir.dot(Vec2::new(right.x, right.z)) * (ahead / 30.0).clamp(-1.0, 1.0);
        ((height / TSUNAMI_HEIGHT * 1.5).min(1.0) / (1.0 + (ahead / 70.0).powi(2)), side)
    });
    // A whirlwind roars, louder the nearer it is.
    let roar = snap
        .whirlwinds
        .iter()
        .map(|&([x, z], s, _)| s * (1.0 - Vec2::new(x - pos.x, z - pos.z).length() / 150.0).clamp(0.0, 1.0))
        .fold(0.0f32, f32::max);
    // Even still air stirs a little, or a fair day would be dead silent.
    let st = &mut *st;
    let air = &mut st.air;
    air.wind = ((0.1 + 0.9 * wind) * (0.55 + 0.45 * (1.0 - near))).max(1.2 * roar).max(0.9 * wave);
    air.rain = w.rain * (0.4 + 0.6 * near);
    // Loudest at the shoreline, where land and water meet.
    let surf = (4.0 * waves * (1.0 - water) * 0.8 + waves * 0.2) * near * (0.6 + 0.6 * wind.min(1.0));
    air.surf = surf.max(1.8 * wave);
    air.surf_pan = if 1.8 * wave > surf { wave_side } else { water_side };
    air.night = 1.0 - w.daylight;
    air.far = 1.0 - near;
    if now >= st.leaves_at || st.leaves_at > now + 1.0 {
        st.leaves_at = now + 0.5;
        // Standing trees around the camera, taller and nearer ones counting for more; a few
        // dozen make a full rustle, and there's a little grass on any land.
        let trees: f32 = snap
            .trees
            .iter()
            .filter(|t| t.fallen == 0.0)
            .map(|t| t.height / 8.0 / (1.0 + Vec3::from_array(t.pos).distance_squared(pos) / 1600.0).powi(2))
            .sum();
        air.leaves = 0.12 * (1.0 - water) * near + 0.88 * (1.0 - (-trees / 10.0).exp());
    }

    if now >= st.stream_at || st.stream_at > now + 1.0 {
        st.stream_at = now + 0.1;
        // Around the ground in view, but no farther off than sound would carry.
        let away = Vec2::new(look.x - pos.x, look.z - pos.z).clamp_length_max(40.0);
        let (much, side) = running_water(t, |p| streams.net.runs_by(p.x, p.y), wl, Vec2::new(pos.x, pos.z) + away, pos, &mut st.rng);
        st.stream.0 += (much - st.stream.0) * 0.08;
        st.stream.1 = st.stream.1 + (side - st.stream.1) * 0.08;
        // A couple of meters of brook close by is already most of what there is to hear.
        air.stream = 1.0 - (-st.stream.0 / 0.02).exp();
        air.stream_pan = st.stream.1.dot(Vec2::new(right.x, right.z)) / st.stream.0.max(1e-4);
    }
    sound.levels.set(air);
    // A recording hears all the speakers do, whether or not there are any.
    let heard_at = Instant::now();
    tape.note(heard_at, Heard::Air(*air));

    // Nothing plays without a device, so don't queue anything for it.
    let playing = settings.error.is_none();
    let play = |e: SoundEvent| {
        if playing {
            let _ = sound.events.try_send(e);
        }
        tape.note(heard_at, Heard::Sound(e));
    };
    let send = |sfx: Sfx, gain: f32, pan: f32, dist: f32, pitch: f32| {
        play(SoundEvent { sfx, gain, pan, dist, under: false, pitch, voice: [0.0; 4], size: 1.0, wait: 0.0 });
    };
    // Thunder follows each lightning flash after the time sound takes to get here.
    for s in strikes.read() {
        let d = s.at.distance(pos);
        let pan = (s.at - pos).normalize_or_zero().dot(right);
        let gain = (1.4 / (1.0 + d / 300.0)).min(1.0);
        st.thunder.push((now + (d / 343.0) as f64, d < 260.0, gain, pan, d));
    }
    st.thunder.retain(|&(at, near, gain, pan, d)| {
        if now >= at {
            send(Sfx::Thunder { near }, gain, pan, d, 1.0);
        }
        now < at
    });
    for s in sounds.read() {
        let gain = (s.gain * distance_gain(s.at.distance(pos))).max(s.floor);
        let pan = (s.at - pos).normalize_or_zero().dot(right);
        send(s.sfx, gain, pan, s.at.distance(pos), 1.0);
    }
    // And storms rumble now and then from lightning out of sight.
    if w.storm > 0.15 && now >= st.next_thunder {
        if st.next_thunder > 0.0 {
            send(Sfx::Thunder { near: false }, 0.3 + 0.3 * w.storm, rand(&mut st.rng) * 2.0 - 1.0, 2500.0, 1.0);
        }
        st.next_thunder = now + (8.0 + 20.0 * (1.0 - w.storm) * rand(&mut st.rng) + 8.0 * rand(&mut st.rng)) as f64;
    } else if w.storm <= 0.15 {
        st.next_thunder = 0.0;
    }

    // One-shot sounds for what happens near the camera.
    if snap.world_epoch != st.epoch {
        st.epoch = snap.world_epoch;
        st.last_seq = snap.highlights.last().map(|h| h.seq).unwrap_or(0);
        st.totems = snap.totems.len();
        return;
    }
    // A new totem is driven in, the newest last.
    if snap.totems.len() > st.totems
        && let Some(&(at, kind)) = snap.totems.last()
    {
        let at = Vec3::from_array(at);
        let pitch = match kind {
            TotemKind::Love => 1.2,
            TotemKind::War => 1.0,
            TotemKind::Fear => 0.8,
        };
        send(Sfx::Totem, distance_gain(at.distance(pos)).max(0.4), (at - pos).normalize_or_zero().dot(right), at.distance(pos), pitch);
    }
    st.totems = snap.totems.len();
    // A hidden window is drawn once a second, and at low priority one may be a few times: all that
    // happened since would be heard as a single beat. It's spread over as long as it took instead.
    let frame = time.delta_secs();
    let spread = if frame > TOGETHER { frame.min(MOST_SPREAD) } else { 0.0 };
    let last_seq = st.last_seq;
    let fresh = snap.highlights.iter().filter(|h| h.seq > last_seq);
    let each = spread / fresh.clone().count().max(1) as f32;
    let mut passed = 0.0;
    for (k, h) in fresh.enumerate() {
        st.last_seq = h.seq;
        let wait = each * k as f32;
        let now = now + wait as f64;
        st.thuds.pass(wait - passed);
        passed = wait;
        // (sound, loudness at the source, least seconds between two of them, pitch)
        let (sfx, loud, gap, pitch) = match h.kind {
            HighlightKind::Attack => (Sfx::Bite, 1.0, 0.12, 1.0),
            HighlightKind::Kill => (Sfx::Kill, 1.0, 0.25, 1.0),
            HighlightKind::Birth => (Sfx::Birth, 1.0, 0.4, 1.0),
            HighlightKind::Record => (Sfx::Record, 1.0, 1.0, 1.0),
            HighlightKind::Splash => (Sfx::Splash, 1.0, 0.2, 1.0),
            HighlightKind::Drowning => (Sfx::Bubbles, 1.0, 0.5, 1.0),
            // Harder hits are louder and, being mostly heavy parts, deeper.
            HighlightKind::Impact => (Sfx::Impact, (h.strength / 1.2).min(1.0).powf(1.7), 0.05, (1.3 - 0.5 * h.strength).clamp(0.6, 1.3)),
            // (Each caller draws breath in its own time: see `Caller`.)
            HighlightKind::Call => (Sfx::Call, h.strength, 0.0, 1.0),
            HighlightKind::Blessing => (Sfx::Blessing, 1.0, 0.5, 1.0),
            HighlightKind::Ascension => (Sfx::Ascend, 1.0, 0.5, 1.0),
            HighlightKind::Meteor => (Sfx::Explosion, 1.0, 0.3, 1.0),
            HighlightKind::Landfall => (Sfx::Explosion, 0.8, 0.3, 0.7),
            HighlightKind::Manna => (Sfx::Blessing, 1.0, 0.5, 1.0),
            // A smite's sound is its thunder, which the lightning sends.
            HighlightKind::Smite => continue,
        };
        let caller = (sfx == Sfx::Call).then(|| snap.creatures.iter().find(|c| c.id == h.subject)).flatten();
        let (pitch, voice, size) = match caller {
            Some(c) => (2f32.powf(0.6 * c.call_pitch), c.voice, (c.mass / ORDINARY).cbrt()),
            None if sfx == Sfx::Call => continue,
            None => (pitch, [0.0; 4], h.strength),
        };
        let at = Vec3::from_array(h.pos);
        let mut gain = loud * distance_gain(at.distance(pos));
        if sfx == Sfx::Impact {
            // The ground swallows it sooner than the air does a call.
            gain *= distance_gain(at.distance(pos)).powf(0.3);
        }
        if sfx == Sfx::Record {
            // News worth hearing from anywhere, quietly.
            gain = gain.max(0.1);
        }
        if matches!(sfx, Sfx::Blessing | Sfx::Ascend | Sfx::Explosion) {
            // Acts of god are heard wherever the camera is.
            gain = gain.max(0.5);
        }
        if gain < 0.015 || st.last.iter().any(|(s, t)| *s == sfx && (now - t).abs() < gap) {
            continue;
        }
        if sfx == Sfx::Call && !st.callers.speaks(h.subject, call_length(voice), now, &mut st.rng) {
            continue;
        }
        if sfx == Sfx::Impact {
            gain = st.thuds.weigh(gain);
        }
        st.last.retain(|(s, _)| *s != sfx);
        st.last.push((sfx, now));
        let pan = (at - pos).normalize_or_zero().dot(right);
        // Beneath the surface, unless it's breaking it.
        let under = matches!(sfx, Sfx::Bite | Sfx::Kill | Sfx::Call | Sfx::Impact) && at.y < t.water_surface(at.x, at.z, wl) - 0.4;
        play(SoundEvent { sfx, gain, pan, dist: at.distance(pos), under, pitch, voice, size, wait });
    }
    st.thuds.pass(frame - passed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_device_that_never_plays_is_given_up_in_the_end() {
        let h = Health::new();
        assert!(!h.plays() && h.ok_at(20_000), "some take a while to begin");
        assert!(!h.ok_at(61_000), "this one never will");
        h.last_callback_ms.store(100_000, Ordering::Relaxed);
        assert!(h.plays() && h.ok_at(103_000) && !h.ok_at(104_500), "it played, and stalled");
        h.broken.store(true, Ordering::Relaxed);
        assert!(!h.ok_at(100_001));
        assert!(rank("pipewire") < rank("pulse") && rank("default") < rank("hw:CARD=Headset"));
    }

    #[test]
    fn a_crowd_of_thuds_is_a_patter_and_a_fall_among_them_still_a_fall() {
        let mut thuds = Thuds::default();
        assert_eq!(thuds.weigh(0.3), 0.3, "one alone is itself");
        for _ in 0..200 {
            thuds.pass(0.05);
            thuds.weigh(0.2);
        }
        let (usual, fall) = (thuds.weigh(0.2) / 0.2, thuds.weigh(0.9) / 0.9);
        assert!(usual < 0.4 && fall > 0.9, "one of many keeps {usual} of itself, a fall {fall}");
        // The rest of the body, landing with it.
        let rest = thuds.weigh(0.9) / 0.9;
        assert!(rest < 0.6, "the rest of the fall keeps {rest} of itself");
    }

    #[test]
    fn a_creature_that_never_stops_calling_is_no_metronome() {
        let (mut callers, mut rng) = (Callers::default(), 9);
        // It says so twice a second for two minutes.
        let at: Vec<f64> = (0..240).map(|k| k as f64 * 0.5).filter(|&t| callers.speaks(7, 0.4, t, &mut rng)).collect();
        assert_eq!(at[0], 0.0, "the first call is heard at once");
        assert!((10..60).contains(&at.len()), "{} calls in two minutes", at.len());
        let gaps: Vec<f64> = at.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(gaps.iter().all(|g| *g >= 0.5) && gaps.iter().any(|g| *g > 4.0), "{gaps:?}");
        let usual = gaps.iter().filter(|g| gaps.iter().filter(|h| h == g).count() > gaps.len() / 2).count();
        assert_eq!(usual, 0, "most gaps are the same: {gaps:?}");
        // One that has been quiet a while is heard at once, whatever the others do.
        assert!(callers.speaks(8, 0.4, 130.0, &mut rng) && callers.speaks(7, 0.4, 130.0, &mut rng));
        assert_eq!(callers.0.len(), 2, "the quiet are forgotten");
    }

    #[test]
    fn running_water_is_heard_and_still_water_is_not() {
        let p = evolve_sim::params::SimParams::default();
        let mut t = Terrain::generate(&p, 1);
        // A hillside well above the sea, falling 1 in 10 to the east.
        let (n, cell, half) = (t.res, t.cell(), t.half());
        let x = |k: usize| (k % n) as f32 * cell - half;
        t.heights = (0..n * n).map(|k| 50.0 - 0.1 * x(k)).collect::<Vec<_>>().into();
        t.water = vec![0.0; n * n].into();
        let listen = |t: &Terrain| {
            let mut rng = 0x2545_F491;
            let all: Vec<_> = (0..100).map(|_| running_water(t, |_| true, 0.0, Vec2::ZERO, Vec3::new(0.0, 55.0, 0.0), &mut rng)).collect();
            (all.iter().map(|a| a.0).sum::<f32>() / 100.0, all.iter().map(|a| a.1).sum::<Vec2>() / 100.0)
        };
        assert_eq!(listen(&t).0, 0.0, "dry land is silent");
        // A stream down it, 10 m to the south (+z).
        let z = |k: usize| (k / n) as f32 * cell - half;
        t.water = (0..n * n).map(|k| if (z(k) - 10.0).abs() < 2.0 { 0.2 } else { 0.0 }).collect::<Vec<_>>().into();
        let (much, side) = listen(&t);
        assert!(much > 0.01, "a stream 10 m off: {much}");
        assert!(side.y > 0.4 * much && side.x.abs() < 0.3 * much, "it lies to the south: {side} of {much}");
        // The same water standing level.
        t.heights = vec![5.0; n * n].into();
        t.water = vec![0.5; n * n].into();
        assert_eq!(listen(&t).0, 0.0, "a pond is silent");
    }
}
