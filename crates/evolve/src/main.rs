//! evolve: a 3D evolution simulator. The world runs on its own thread (evolve-sim); this crate
//! draws it with Bevy on the GPU and lets the user poke at it.

mod audio;
mod brain3d;
mod camera;
mod director;
mod env;
mod flow;
mod genome_view;
mod grass;
mod help;
mod load_view;
mod miracles;
mod neural_view;
mod observatory;
mod preview;
#[cfg(feature = "raytracing")]
mod raytracing;
mod recording;
mod reports;
mod scene;
mod settings;
mod skin;
mod sky;
mod splash;
mod sync;
mod theme;
mod tools;
mod trees;
mod ui;
mod upload;
mod water;
mod weather_fx;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use bevy::diagnostic::{FrameCount, FrameTimeDiagnosticsPlugin};
use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk};
use bevy::window::{PresentMode, WindowResolution};
use bevy_egui::EguiPlugin;
use evolve_sim::params::ParamRef;
use evolve_sim::{Control, Runner, Sim, SimParams, Snapshot};

/// The link to the simulation thread.
#[derive(Resource)]
pub struct SimLink(pub Runner);

impl SimLink {
    pub fn cmd(&self, c: evolve_sim::Command) {
        self.0.command(c);
    }
}

/// The latest world snapshot, refreshed at the start of every frame.
#[derive(Resource, Default)]
pub struct Snap(pub Arc<Snapshot>);

/// Whether anybody can see the window (false on another workspace, covered or minimized), as told by
/// `log_slow_frames`. What only the eye needs is left alone while nobody does.
#[derive(Resource)]
pub struct Shown(pub bool);

/// The snapshot before the latest one, so moving things can be drawn between the two. Snapshots
/// arrive at the simulation's pace, not the monitor's, so drawing them raw would stutter.
#[derive(Resource)]
pub struct Interp {
    pub prev: Arc<Snapshot>,
    pub prev_index: std::collections::HashMap<u64, usize>,
    pub arrived: f64,
    pub interval: f64,
}

impl Default for Interp {
    fn default() -> Self {
        Self {
            prev: Arc::default(),
            prev_index: Default::default(),
            arrived: 0.0,
            interval: 1.0 / 60.0,
        }
    }
}

impl Interp {
    /// How far to blend from the previous snapshot to the latest, 0..1.
    pub fn alpha(&self, now: f64) -> f32 {
        ((now - self.arrived) / self.interval).clamp(0.0, 1.0) as f32
    }
}

#[derive(Resource, Clone, Default)]
pub struct Args {
    /// Take a screenshot to this path after `frames` frames, then exit (for automated checks).
    pub screenshot: Option<PathBuf>,
    pub frames: u32,
    /// Camera preset for screenshots: focus x, z, distance, yaw, pitch.
    pub camera: Option<[f32; 5]>,
    pub select_first: bool,
    /// Performance probes: `--no-vsync`, `--no-shadows`, `--no-ui`, and an FPS report on exit.
    pub no_vsync: bool,
    pub no_shadows: bool,
    pub no_ui: bool,
    /// Debug: load this world from inside the running app after 60 frames, like the Save/Load
    /// window does.
    pub load_after: Option<PathBuf>,
    /// Open the Zoo window at startup.
    pub zoo: bool,
    /// Start with the director (hands-free camera) on.
    pub director: bool,
    /// Start with the sound off.
    pub mute: bool,
    /// Open the brain view on its neural picture (with --select-first, for screenshots).
    pub neural_view: bool,
    /// Open the help on this topic (the start of its title), for screenshots.
    pub help_page: Option<String>,
    /// Open the genome window (with --select-first, for screenshots).
    pub genome_view: bool,
    /// `--miracle bless|smite|take:N`: work a miracle on the selected creature N frames before
    /// the screenshot.
    pub miracle: Option<(String, u32)>,
    /// Start recording the window to this video file at launch.
    pub record: Option<PathBuf>,
    pub pick_test: bool,
    /// Port of the MCP server (see `evolve_sim::mcp`); 0 for none.
    pub mcp_port: u16,
    /// Ray-traced lighting (see raytracing.rs), in builds with the `raytracing` feature.
    pub raytracing: bool,
}

fn usage() -> ! {
    eprintln!(
        "evolve [--load FILE] [--seed N] [--speed X] [--zoo] [--director] [--mute] [--set name=value]...\n       [--screenshot FILE --frames N] [--camera x,z,distance,yaw,pitch] [--select-first]\n       [--time-of-day F] [--weather clear|cloudy|rain|storm] [--lightning] [--record VIDEO.mp4]\n       [--mcp-port N (default 7311, 0 for none)] [--raytracing]"
    );
    std::process::exit(2)
}

fn main() -> AppExit {
    evolve_sim::tune_allocator();
    let mut args = Args {
        frames: 240,
        mcp_port: evolve_sim::mcp::DEFAULT_PORT,
        ..default()
    };
    let mut load: Option<PathBuf> = None;
    let mut speed: Option<f32> = None;
    let mut params = SimParams::default();
    // `--set` pairs, also applied on top of a loaded world's own settings.
    let mut sets: Vec<(String, String)> = Vec::new();
    let mut visuals = env::VisualOverride::default();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--load" => load = Some(val().into()),
            "--seed" => params.seed = val().parse().unwrap_or_else(|_| usage()),
            "--speed" => speed = Some(val().parse().unwrap_or_else(|_| usage())),
            "--screenshot" => args.screenshot = Some(val().into()),
            "--frames" => args.frames = val().parse().unwrap_or_else(|_| usage()),
            "--select-first" => args.select_first = true,
            "--no-vsync" => args.no_vsync = true,
            "--no-shadows" => args.no_shadows = true,
            "--no-ui" => args.no_ui = true,
            "--load-after" => args.load_after = Some(val().into()),
            "--zoo" => args.zoo = true,
            "--director" => args.director = true,
            "--mute" => args.mute = true,
            "--raytracing" => {
                if !cfg!(feature = "raytracing") {
                    eprintln!("evolve: --raytracing needs a build with `--features raytracing`");
                    std::process::exit(2)
                }
                args.raytracing = true
            }
            "--neural-view" => args.neural_view = true,
            "--help-page" => args.help_page = Some(val()),
            "--genome-view" => args.genome_view = true,
            "--miracle" => {
                let v = val();
                let (kind, lead) = v.split_once(':').unwrap_or((&v, "30"));
                args.miracle = Some((kind.to_string(), lead.parse().unwrap_or_else(|_| usage())));
            }
            "--record" => args.record = Some(val().into()),
            "--mcp-port" => args.mcp_port = val().parse().unwrap_or_else(|_| usage()),
            "--time-of-day" => visuals.time_of_day = Some(val().parse().unwrap_or_else(|_| usage())),
            "--weather" => visuals.weather = Some(val().parse().unwrap_or_else(|_| usage())),
            "--lightning" => visuals.lightning = true,
            "--pick-test" => {
                args.select_first = true;
                args.pick_test = true;
            }
            "--camera" => {
                let v: Vec<f32> = val().split(',').filter_map(|x| x.parse().ok()).collect();
                if v.len() != 5 {
                    usage();
                }
                args.camera = Some([v[0], v[1], v[2], v[3], v[4]]);
            }
            "--set" => {
                let s = val();
                let (k, v) = s.split_once('=').unwrap_or_else(|| usage());
                let mut hit = false;
                params.visit(&mut |info, r| {
                    if info.name == k {
                        hit = true;
                        let ok = match r {
                            ParamRef::F32(x) => v.parse().map(|n| *x = n).is_ok(),
                            ParamRef::U32(x) => v.parse().map(|n| *x = n).is_ok(),
                            ParamRef::U64(x) => v.parse().map(|n| *x = n).is_ok(),
                            ParamRef::Bool(x) => v.parse().map(|n| *x = n).is_ok(),
                        };
                        if !ok {
                            usage();
                        }
                    }
                });
                if !hit {
                    eprintln!("evolve: no param named {k}");
                    usage();
                }
                sets.push((k.to_string(), v.to_string()));
            }
            _ => usage(),
        }
    }

    evolve_sim::init_thread_pool();
    // How every world does over time goes into the stats record, which the Reports window
    // graphs (screenshot runs are checks, and leave it alone).
    if args.screenshot.is_none() {
        let path = evolve_sim::record::default_path();
        match evolve_sim::record::start(&path) {
            Ok(()) => eprintln!("evolve: recording stats to {}", path.display()),
            Err(e) => eprintln!("evolve: not recording stats ({e})"),
        }
    }
    // A world to load is loaded by the runner once the window is up (a big one takes a minute,
    // which with no window looked like the app had died); it starts from a tiny empty island,
    // and the screen says what it's doing meanwhile. A loaded world keeps its own settings
    // except those given with --set.
    let sim = match &load {
        Some(p) => {
            if !p.exists() {
                eprintln!("evolve: no such file {}", p.display());
                std::process::exit(1)
            }
            Sim::new(SimParams {
                world_size: 60.0,
                terrain_resolution: 33,
                min_population: 0,
                stones: 0,
                plant_max_count: 0,
                plant_spawn_rate: 0.0,
                tree_max_count: 0,
                parallel_worlds: 0,
                ..params.clone()
            })
        }
        None => Sim::new(params),
    };
    let runner = Runner::start(sim);
    if let Some(p) = &load {
        runner.send(Control::LoadWith(p.clone(), sets.clone()));
    }
    if let Some(s) = speed {
        runner.send(Control::Speed(s));
    }
    // Screenshot runs are checks of their own, beside a real session that may hold the port.
    let (shot_tx, shot_rx) = std::sync::mpsc::channel();
    if args.mcp_port != 0 && args.screenshot.is_none() {
        match evolve_sim::mcp::serve(args.mcp_port, runner.sender(), Some(shot_tx)) {
            Ok(port) => eprintln!("evolve: MCP server at http://127.0.0.1:{port}/mcp"),
            Err(e) => eprintln!("evolve: no MCP server on port {} ({e})", args.mcp_port),
        }
    }

    let raytracing = args.raytracing;
    let mut app = App::new();
    app.insert_resource(ClearColor(scene::SKY))
        // Finer shadows, so small things don't look detached from their shadows.
        .insert_resource(bevy::light::DirectionalLightShadowMap { size: 4096 })
        .insert_resource(GlobalAmbientLight {
            color: Color::srgb(0.8, 0.88, 1.0),
            brightness: 350.0,
            ..default()
        })
        .add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "evolve".into(),
                        // The app id (WM_CLASS on X11): the desktop finds evolve.desktop by it for
                        // the name and icon (tools/install-desktop.sh).
                        name: Some("evolve".into()),
                        resolution: WindowResolution::new(1600, 900),
                        present_mode: if args.no_vsync {
                            PresentMode::AutoNoVsync
                        } else {
                            PresentMode::AutoVsync
                        },
                        ..default()
                    }),
                    ..default()
                })
                .set(RenderPlugin {
                    // Screenshot runs want complete first frames, not pop-in.
                    synchronous_pipeline_compilation: args.screenshot.is_some(),
                    ..default()
                }),
        )
        .add_plugins(FrameTimeDiagnosticsPlugin::default())
        .add_plugins(EguiPlugin::default())
        .insert_resource(SimLink(runner))
        .insert_resource(observatory::Shots::new(shot_rx))
        .init_resource::<Snap>()
        .init_resource::<Interp>()
        .insert_resource(Shown(true))
        .insert_resource(args)
        .insert_resource(visuals)
        .add_plugins((
            env::EnvPlugin,
            sky::SkyPlugin,
            water::WaterPlugin,
            splash::SplashPlugin,
            weather_fx::WeatherFxPlugin,
            trees::TreesPlugin,
            scene::ScenePlugin,
            sync::SyncPlugin,
            camera::CameraPlugin,
            tools::ToolsPlugin,
            ui::UiPlugin,
            preview::PreviewPlugin,
            director::DirectorPlugin,
            audio::AudioPlugin,
            recording::RecordingPlugin,
        ))
        .add_plugins((
            miracles::MiraclesPlugin,
            observatory::ObservatoryPlugin,
            flow::FlowPlugin,
            grass::GrassPlugin,
            settings::SettingsPlugin,
            skin::SkinPlugin,
        ))
        .add_systems(PreUpdate, refresh_snapshot)
        .add_systems(Update, (auto_screenshot, load_after))
        .add_systems(First, || lap(&MAIN_LAP, "waiting for the last frame to be drawn"))
        .add_systems(Last, ((|| lap(&MAIN_LAP, "all the updates")), log_slow_frames).chain());
    time_drawing(&mut app);
    // Only when asked: Solari draws every opaque material deferred from the moment it's added.
    #[cfg(feature = "raytracing")]
    if raytracing {
        app.add_plugins(raytracing::RaytracingPlugin);
    }
    let _ = raytracing;
    app.run()
}

fn refresh_snapshot(link: Res<SimLink>, time: Res<Time>, mut snap: ResMut<Snap>, mut interp: ResMut<Interp>) {
    let _cost = FrameCost::start("refresh_snapshot");
    let latest = link.0.snapshot();
    if Arc::ptr_eq(&latest, &snap.0) {
        return;
    }
    let now = time.elapsed_secs_f64();
    let gap = (now - interp.arrived).clamp(0.002, 0.25);
    interp.interval = interp.interval * 0.8 + gap * 0.2;
    interp.arrived = now;
    let mut prev = std::mem::replace(&mut snap.0, latest);
    // A new or loaded world reuses ids, so never blend a creature from one world into another.
    if prev.world_epoch != snap.0.world_epoch {
        upload::let_go(std::mem::replace(&mut prev, snap.0.clone()));
    }
    upload::let_go(std::mem::replace(&mut interp.prev, prev));
    interp.prev_index = interp
        .prev
        .creatures
        .iter()
        .enumerate()
        .map(|(i, c)| (c.id, i))
        .collect();
}

/// Times the stages of drawing a frame, which happens on a thread of its own while the next
/// frame's updates run, for `log_slow_frames`.
fn time_drawing(app: &mut App) {
    use bevy::render::{Render, RenderApp, RenderSystems as On};
    let Some(render) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    let stage = |name: &'static str| move || lap(&DRAW_LAP, name);
    render.add_systems(
        Render,
        (
            stage("").before(On::ExtractCommands),
            (stage("sending meshes and textures"), rest_unseen).chain().after(On::PrepareMeshes).before(On::ManageViews),
            // Bevy asks the window for its next picture among the views, and waits there for the
            // monitor (or for a desktop that's behind).
            (note_unseen, stage(FOR_THE_WINDOW)).chain().after(On::ManageViews).before(On::Queue),
            stage("sorting what to draw").after(On::Prepare).before(On::Render),
            stage(DRAWING).after(On::Render).before(On::Cleanup),
        ),
    );
}

/// Whether the window took so long to hand over its last picture that nobody can be seeing it.
static UNSEEN: AtomicBool = AtomicBool::new(false);
/// How long drawing rests before it asks an unseen window for its next picture.
const REST: Duration = Duration::from_millis(500);

/// Rests before asking an unseen window for its next picture. The desktop hands it those a second
/// apart, and the graphics driver is given one second to: a frame that asks too soon runs out of
/// time, and Bevy answers that by panicking. Asked half a second later, it waits half as long.
fn rest_unseen() {
    if UNSEEN.load(Ordering::Relaxed) {
        std::thread::sleep(REST);
    }
}

/// Notes whether the window is unseen, by how long ago drawing came to ask it for a picture (rest
/// and all): a monitor takes a few hundredths of a second, a busy desktop a few tenths.
fn note_unseen() {
    let waited = locked(&DRAW_LAP).map_or(Duration::ZERO, |asked| asked.elapsed());
    UNSEEN.store(waited > Duration::from_millis(700), Ordering::Relaxed);
}

/// When the last stage of the main thread's frame, and of drawing, ended (see `lap`).
static MAIN_LAP: Mutex<Option<Instant>> = Mutex::new(None);
static DRAW_LAP: Mutex<Option<Instant>> = Mutex::new(None);
/// Milliseconds each stage of the frame took, for `log_slow_frames`.
static STAGES: Mutex<Vec<(&'static str, f32)>> = Mutex::new(Vec::new());
/// The stages in which drawing waits for the window to take a picture.
const FOR_THE_WINDOW: &str = "waiting for the window";
const DRAWING: &str = "drawing";

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Ends a stage of the frame: notes how long it has been since the last one ended. One without a
/// name only starts the clock.
fn lap(last: &Mutex<Option<Instant>>, name: &'static str) {
    let now = Instant::now();
    let before = locked(last).replace(now);
    if let Some(before) = before
        && !name.is_empty()
    {
        locked(&STAGES).push((name, (now - before).as_secs_f32() * 1000.0));
    }
}

/// The costs of at least `from` ms, dearest first, as text.
fn costs_text(mut costs: Vec<(&'static str, f32)>, from: f32) -> String {
    costs.retain(|c| c.1 >= from);
    costs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let texts: Vec<String> = costs.iter().map(|(n, ms)| format!("{n} {ms:.0}")).collect();
    if texts.is_empty() { "none".to_string() } else { texts.join(", ") }
}

/// What keeping the ground on screen current has taken (see scene.rs), since the last
/// `Frames::text`.
#[derive(Default)]
pub struct Tally {
    /// Copies of the ground compared with the last, and how long that took (on their own thread).
    pub scans: usize,
    pub scan_ms: f32,
    /// Bytes of it sent to the GPU, the chunks that changed, and the chunk meshes built.
    pub ground_bytes: usize,
    pub chunks_changed: usize,
    pub chunks_built: usize,
}

static TALLY: Mutex<Tally> = Mutex::new(Tally { scans: 0, scan_ms: 0.0, ground_bytes: 0, chunks_changed: 0, chunks_built: 0 });

pub fn tally(add: impl FnOnce(&mut Tally)) {
    add(&mut locked(&TALLY));
}

/// How long the frames of the last while took, by the millisecond.
struct Frames {
    /// Frames of 0, 1, 2... ms, the last of that and longer.
    ms: Vec<u32>,
    longest: f32,
    since: f64,
}

impl Frames {
    fn new(now: f64) -> Self {
        Self { ms: vec![0; 1000], longest: 0.0, since: now }
    }

    fn add(&mut self, ms: f32) {
        let k = (ms as usize).min(self.ms.len() - 1);
        self.ms[k] += 1;
        self.longest = self.longest.max(ms);
    }

    /// The time that `share` of the frames kept within, ms.
    fn within(&self, share: f32) -> usize {
        let all: u32 = self.ms.iter().sum();
        let mut seen = 0;
        self.ms.iter().position(|&n| {
            seen += n;
            seen as f32 >= all as f32 * share
        }).unwrap_or(0) + 1
    }

    fn over(&self, ms: usize) -> u32 {
        self.ms[ms..].iter().sum()
    }

    fn text(&self, now: f64, t: &Tally) -> String {
        format!(
            "{} frames in {:.0} s: half within {} ms, 99% within {} ms; {} over 33 ms, {} over 50, {} over 100, the longest {:.0} ms. The ground: {} new copies, {:.0} ms each to compare (off the main thread), {:.0} MB sent, {} chunks changed, {} built",
            self.ms.iter().sum::<u32>(),
            now - self.since,
            self.within(0.5),
            self.within(0.99),
            self.over(33),
            self.over(50),
            self.over(100),
            self.longest,
            t.scans,
            t.scan_ms / t.scans.max(1) as f32,
            t.ground_bytes as f32 / 1e6,
            t.chunks_changed,
            t.chunks_built,
        )
    }
}

/// Seconds between the lines that say how smooth the frames were (for the journal: a stutter that
/// only shows on somebody's own desktop can't be timed elsewhere).
const FRAMES_EVERY: f64 = 600.0;

/// Whether a frame of `ms`, `waiting` of them for the window to take the last picture, is one of a
/// window nobody sees: the desktop asks those for a picture once a second. (No event says so under
/// XWayland, where the desktop doesn't tell a window that it's covered.)
fn looks_hidden(ms: f32, waiting: f32) -> bool {
    (900.0..1300.0).contains(&ms) && waiting > 0.7 * ms
}

struct FrameLog {
    /// When the last frame ended, and when the last slow one did.
    ended: Option<Instant>,
    slow: f64,
    /// A frame that looks like a hidden window's, held back until the next one tells whether it
    /// was that or a pause.
    held: Option<String>,
    hidden_since: f64,
    epoch: u64,
    frames: Frames,
}

impl Default for FrameLog {
    fn default() -> Self {
        Self { ended: None, slow: 0.0, held: None, hidden_since: 0.0, epoch: 0, frames: Frames::new(0.0) }
    }
}

/// A frame this slow shows as a pause: logged, with how long since the last one, so pauses can
/// be told apart from the simulation's (the runner logs its own slow passes), and with the stages
/// that took the time: pauses that only show on somebody's own desktop can't be timed elsewhere.
/// Timed here, from the end of one frame's updates to the next: Bevy's `Time` goes by when an
/// earlier frame was drawn, so by the time it shows a pause, the costs are another frame's.
///
/// A window nobody sees draws once a second: that's no pause, so it isn't logged frame by frame
/// (three days of the owner's journal were nine tenths such lines), and `Shown` tells the rest.
#[allow(clippy::too_many_arguments)]
fn log_slow_frames(
    time: Res<Time<Real>>,
    frames: Res<FrameCount>,
    snap: Res<Snap>,
    minimized: Res<settings::Minimized>,
    mut exits: MessageReader<AppExit>,
    mut shown: ResMut<Shown>,
    mut log: Local<FrameLog>,
) {
    let end = Instant::now();
    let ms = log.ended.replace(end).map_or(0.0, |e| (end - e).as_secs_f32() * 1000.0);
    let costs = std::mem::take(&mut *locked(&FRAME_COSTS));
    let stages = std::mem::take(&mut *locked(&STAGES));
    let now = time.elapsed_secs_f64();
    if snap.0.world_epoch != log.epoch {
        // Another world: how the last one ran, or the start, says nothing about it.
        (log.epoch, log.frames) = (snap.0.world_epoch, Frames::new(now));
        *locked(&TALLY) = Tally::default();
    }
    let waiting: f32 = stages.iter().filter(|s| s.0 == FOR_THE_WINDOW || s.0 == DRAWING).map(|s| s.1).sum();
    let since = now - log.slow;
    let line = || {
        format!(
            "evolve: slow frame {ms:.0} ms (frame {}, {since:.1} s since the last slow one); stages over 5 ms: {}; updates over 1 ms: {}",
            frames.0,
            costs_text(stages, 5.0),
            costs_text(costs, 1.0)
        )
    };
    if minimized.0 || looks_hidden(ms, waiting) {
        if shown.0 && (minimized.0 || log.held.is_some()) {
            (shown.0, log.hidden_since, log.held) = (false, now, None);
            eprintln!("evolve: nobody sees the window: drawing about once a second, the ground kept only roughly current");
        } else if shown.0 {
            log.held = Some(line());
        }
    } else {
        if let Some(pause) = log.held.take() {
            eprintln!("{pause}");
        }
        if shown.0 {
            log.frames.add(ms);
            // Low priority mode draws less often on purpose.
            let paced = snap.0.low_priority.as_ref().filter(|s| s.share < 1.0).map_or(0.0, |s| 1000.0 / (60.0 * s.share));
            if ms > 100.0 + paced && frames.0 > 120 {
                eprintln!("{}", line());
                log.slow = now;
            }
        } else {
            shown.0 = true;
            eprintln!("evolve: the window shows again, after {:.0} s", now - log.hidden_since);
        }
    }
    let leaving = exits.read().next().is_some();
    if leaving || now - log.frames.since > FRAMES_EVERY {
        let tally = std::mem::take(&mut *locked(&TALLY));
        eprintln!("evolve: {}", log.frames.text(now, &tally));
        log.frames = Frames::new(now);
    }
}

/// Milliseconds the costly update systems took this frame, for `log_slow_frames`.
pub static FRAME_COSTS: Mutex<Vec<(&'static str, f32)>> = Mutex::new(Vec::new());

/// Times a system: records how long it ran in `FRAME_COSTS` when dropped.
pub struct FrameCost(&'static str, Instant);

impl FrameCost {
    pub fn start(name: &'static str) -> Self {
        Self(name, Instant::now())
    }
}

impl Drop for FrameCost {
    fn drop(&mut self) {
        let ms = self.1.elapsed().as_secs_f32() * 1000.0;
        if let Ok(mut c) = FRAME_COSTS.lock() {
            c.push((self.0, ms));
        }
    }
}

fn load_after(args: Res<Args>, frames: Res<FrameCount>, link: Res<SimLink>) {
    if frames.0 == 60
        && let Some(p) = &args.load_after
    {
        link.0.send(Control::Load(p.clone()));
    }
}

fn auto_screenshot(
    mut commands: Commands,
    frames: Res<FrameCount>,
    args: Res<Args>,
    diag: Res<bevy::diagnostic::DiagnosticsStore>,
    mut requested: Local<bool>,
) {
    let Some(path) = args.screenshot.clone() else {
        return;
    };
    if *requested || frames.0 < args.frames {
        return;
    }
    *requested = true;
    if let Some(ft) = diag.get(&FrameTimeDiagnosticsPlugin::FRAME_TIME) {
        println!(
            "frame time: mean {:.2} ms over the last {} frames ({:.0} fps)",
            ft.average().unwrap_or(0.0),
            ft.history_len(),
            1000.0 / ft.average().unwrap_or(1.0)
        );
    }
    commands
        .spawn(Screenshot::primary_window())
        .observe(save_to_disk(path))
        .observe(|_c: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
            exit.write(AppExit::Success);
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_spent_waiting_for_the_window_is_a_hidden_window() {
        // 1015 ms apart, as in the journal, nearly all of it waiting (or resting, see `rest_unseen`).
        assert!(looks_hidden(1015.0, 930.0));
        // A second of work is a pause, and so is any other length of wait.
        assert!(!looks_hidden(1015.0, 200.0));
        assert!(!looks_hidden(400.0, 390.0));
        assert!(!looks_hidden(5000.0, 4900.0));
    }

    #[test]
    fn the_frames_are_summed_up() {
        let mut f = Frames::new(10.0);
        for _ in 0..990 {
            f.add(16.7);
        }
        for ms in [40.0, 40.0, 40.0, 40.0, 60.0, 60.0, 60.0, 120.0, 130.0, 2500.0] {
            f.add(ms);
        }
        assert_eq!((f.within(0.5), f.within(0.99), f.within(0.994)), (17, 17, 41));
        assert_eq!((f.over(33), f.over(50), f.over(100)), (10, 6, 3));
        let text = f.text(30.0, &Tally::default());
        assert!(text.starts_with("1000 frames in 20 s: half within 17 ms") && text.contains("the longest 2500 ms"), "{text}");
    }
}
