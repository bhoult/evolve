//! The egui interface: toolbar, parameter panel (generated from `SimParams`), statistics and
//! plots, creature inspector, save/load browser and help.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use bevy::diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::ecs::system::NonSendMarker;
use bevy::prelude::*;
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk};
use bevy::window::{PrimaryWindow, WindowCloseRequested};
use bevy::winit::WINIT_WINDOWS;
use bevy_egui::{EguiContexts, EguiPrimaryContextPass, egui};
use egui_plot::{Line, Plot, PlotBounds, PlotPoint, PlotPoints};
use evolve_sim::brain::{input_label, output_label};
use evolve_sim::params::{ParamInfo, ParamKind, ParamRef};
use evolve_sim::snapshot::{CreatureDetail, Snapshot};
use evolve_sim::stats::Sample;
use evolve_sim::wiring::SketchLimits;
use evolve_sim::zoo::ZooMeta;
use evolve_sim::autosave::{self, Next, is_autosave};
use evolve_sim::save::{RESCUED, is_rescued};
use evolve_sim::{Command, Control, SimParams, ZooTarget, save};

use crate::audio::SoundSettings;
use crate::camera::OrbitCam;
use crate::director::Director;
use crate::env::{GraphicsSettings, ShadowQuality};
use crate::news::{News, size_text, world_name};
use crate::session::LastWorld;
use crate::settings::{AppSettings, LowPriority};
use crate::preview::{PREVIEW_SIZE, Sketch, ZooPreview, sketch};
use crate::sync::{ColorMode, ViewSettings};
use crate::theme::{self, Place};
use crate::tools::{Tool, ToolState};
use crate::{SimLink, Snap};

pub struct UiPlugin;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PlotKind {
    Population,
    Progress,
    Traits,
    Generations,
}

#[derive(Resource)]
pub struct UiState {
    params: SimParams,
    defaults: HashMap<&'static str, f64>,
    /// After a local edit, don't overwrite the panel from the (one-frame-old) snapshot.
    hold_params_until: f64,
    params_filter: String,
    /// Show only the parameters off their defaults.
    params_changed: bool,
    /// Defaults was pressed, and waits to be confirmed.
    confirm_defaults: bool,
    save_name: String,
    show_saves: bool,
    /// A save waiting for Load to be confirmed.
    confirm_load: Option<PathBuf>,
    saves: Vec<(PathBuf, SystemTime, u64)>,
    saves_refreshed: f64,
    show_help: bool,
    show_settings: bool,
    /// How wide the app's window is, in the desktop's points.
    window_width: f32,
    load: crate::load_view::LoadView,
    help_topic: crate::help::Topic,
    show_genome: bool,
    plot: PlotKind,
    history: HistoryLines,
    confirm_new_world: bool,
    show_zoo: bool,
    zoo_target: ZooTarget,
    zoo_count: u32,
    zoo_sort_newest: bool,
    zoo_selected: Option<u64>,
    /// Compacting the zoo: how many of the best to keep, and whether it's waiting to be confirmed.
    zoo_keep: u32,
    confirm_compact: bool,
    /// When Space was pressed once to pause (real seconds): a second press soon after pauses.
    pause_asked: Option<f64>,
    /// Brain view: shown on request, and on its own while following a creature (unless closed
    /// for that creature).
    show_brain: bool,
    brain_closed_for: Option<u64>,
    /// The creature whose inspector was just closed, until the world lets it go.
    let_go: Option<u64>,
    /// Which picture of the brain the brain view shows, and how much of the brain each shows.
    brain: BrainView,
    /// Body plans of zoo creatures, read as their rows come into view.
    sketches: Sketches,
    reports: crate::reports::Reports,
    news: News,
    pub(crate) away: crate::away::Away,
    /// The world the last session left without anybody choosing to, until the question whether to
    /// go on with it is answered.
    last_world: Option<LastWorld>,
    /// Why the world isn't saving itself, if it isn't meant to.
    pub no_autosave: Option<&'static str>,
    /// The world has been seen, and a newcomer greeted.
    greeted: bool,
    /// Following with nothing selected: since when (real seconds), and how many times the world
    /// has been heard from since (the latest snapshot's address tells one from the next).
    follow_lost: Option<(f64, u32, usize)>,
    /// The creature that was selected last frame, and in which world.
    was_selected: (Option<u64>, u64),
    /// The window was asked to close, and whether to go once the world is saved.
    quitting: Option<Quitting>,
    /// How long the question before quitting or loading has been in view, s.
    in_view: f32,
}

/// On the way out.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Quitting {
    /// Asking whether to save first.
    Asked,
    /// Going once the world is on the disk.
    WhenSaved,
    Now,
}

/// A finished sketch: (zoo id, its body plan, or None if the genome is unreadable).
type SketchDone = (u64, Option<Arc<Sketch>>);
/// Where to ask the loader thread for a sketch, and where it leaves them.
type SketchLoader = (Sender<(PathBuf, u64)>, Arc<Mutex<Vec<SketchDone>>>);

/// Zoo creatures' body plans, read on a thread of its own (unpacking a big brain takes a while,
/// and the zoo window shouldn't stall a frame for it), most recently asked for first.
#[derive(Default)]
struct Sketches {
    done: HashMap<u64, Option<Arc<Sketch>>>,
    asked: HashSet<u64>,
    loader: Option<SketchLoader>,
}

fn read_sketch(dir: &Path, id: u64) -> Option<Arc<Sketch>> {
    evolve_sim::zoo::load_genome(dir, id).ok().map(|g| Arc::new(sketch(&g)))
}

impl Sketches {
    /// Takes in what the loader has finished.
    fn collect(&mut self) {
        if let Some((_, out)) = &self.loader
            && let Ok(mut out) = out.lock()
        {
            self.done.extend(out.drain(..));
        }
    }

    /// A creature's body plan if it has been read, asking for it if not.
    fn get(&mut self, dir: &Path, id: u64) -> Option<Arc<Sketch>> {
        if let Some(sk) = self.done.get(&id) {
            return sk.clone();
        }
        if !self.asked.insert(id) {
            return None;
        }
        if self.loader.is_none() {
            self.loader = start_sketch_loader();
        }
        match &self.loader {
            Some((ask, _)) if ask.send((dir.to_path_buf(), id)).is_ok() => None,
            // No loader thread: read it here.
            _ => {
                let sk = read_sketch(dir, id);
                self.done.insert(id, sk.clone());
                sk
            }
        }
    }
}

fn start_sketch_loader() -> Option<SketchLoader> {
    let (ask, asks) = std::sync::mpsc::channel::<(PathBuf, u64)>();
    let done = Arc::new(Mutex::new(Vec::new()));
    let out = done.clone();
    std::thread::Builder::new()
        .name("evolve-zoo-sketches".into())
        .spawn(move || {
            let mut queue = Vec::new();
            loop {
                if queue.is_empty() {
                    match asks.recv() {
                        Ok(a) => queue.push(a),
                        Err(_) => return,
                    }
                }
                queue.extend(asks.try_iter());
                // Newest first: those are the rows on screen now.
                let Some((dir, id)) = queue.pop() else {
                    continue;
                };
                let sk = read_sketch(&dir, id);
                match out.lock() {
                    Ok(mut out) => out.push((id, sk)),
                    Err(_) => return,
                }
            }
        })
        .ok()?;
    Some((ask, done))
}

/// Zoo table column widths, fixed so the header lines up with the rows scrolling under it.
const ZOO_COLUMNS: [f32; 8] = [92.0, 172.0, 48.0, 56.0, 58.0, 46.0, 54.0, 56.0];
/// Height of a zoo table row (the body sketch's).
const ZOO_ROW: f32 = 46.0;

/// The columns of the zoo's table, with their widths: in a narrow window without those that are
/// told beside it of the one picked.
fn zoo_columns(narrow: bool) -> impl Iterator<Item = (usize, f32)> {
    ZOO_COLUMNS.into_iter().enumerate().filter(move |(k, _)| !(narrow && (3..=5).contains(k)))
}

/// One zoo table row: `cell` fills each column in turn.
fn zoo_row(ui: &mut egui::Ui, narrow: bool, height: f32, stripe: bool, mut cell: impl FnMut(usize, &mut egui::Ui)) {
    let width: f32 = zoo_columns(narrow).map(|c| c.1).sum();
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
    if stripe {
        ui.painter().rect_filled(rect, 2.0, ui.visuals().faint_bg_color);
    }
    let mut x = rect.left();
    for (k, w) in zoo_columns(narrow) {
        let r = egui::Rect::from_min_size(egui::pos2(x, rect.top()), egui::vec2(w, height));
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .id_salt(k)
                .max_rect(r)
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        child.set_clip_rect(r.intersect(ui.clip_rect()));
        cell(k, &mut child);
        x += w;
    }
}

impl Default for UiState {
    fn default() -> Self {
        let mut defaults = HashMap::new();
        SimParams::for_new_world().visit(&mut |info, r| {
            let v = match r {
                ParamRef::F32(x) => *x as f64,
                ParamRef::U32(x) => *x as f64,
                ParamRef::U64(x) => *x as f64,
                ParamRef::Bool(x) => *x as u8 as f64,
            };
            defaults.insert(info.name, v);
        });
        Self {
            params: SimParams::for_new_world(),
            defaults,
            hold_params_until: 0.0,
            params_filter: String::new(),
            params_changed: false,
            confirm_defaults: false,
            save_name: "world".into(),
            show_saves: false,
            confirm_load: None,
            saves: Vec::new(),
            saves_refreshed: -100.0,
            show_help: false,
            show_settings: false,
            window_width: f32::MAX,
            load: Default::default(),
            help_topic: crate::help::Topic::default(),
            show_genome: false,
            plot: PlotKind::Population,
            history: HistoryLines::default(),
            confirm_new_world: false,
            show_zoo: false,
            zoo_target: ZooTarget::This,
            zoo_count: 1,
            zoo_sort_newest: false,
            zoo_selected: None,
            zoo_keep: 10,
            confirm_compact: false,
            pause_asked: None,
            show_brain: false,
            brain_closed_for: None,
            let_go: None,
            brain: BrainView::default(),
            sketches: Sketches::default(),
            reports: Default::default(),
            news: News::default(),
            away: Default::default(),
            last_world: None,
            no_autosave: None,
            greeted: false,
            follow_lost: None,
            was_selected: (None, 0),
            quitting: None,
            in_view: 0.0,
        }
    }
}

impl UiState {
    /// evolve ended last time without anybody choosing to, with this world on screen: asks whether
    /// to go on with it or, if it's not to `ask`, only says so. Whether that was all.
    pub fn offer(&mut self, last: LastWorld, ask: bool, real: f64) -> bool {
        self.greeted = true;
        if ask {
            self.last_world = Some(last);
        } else {
            self.news.rescued(&world_name(&last.path.to_string_lossy()), &ago(age(last.at)), real);
        }
        !ask
    }
}

impl Plugin for UiPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<UiState>()
            .init_resource::<KeysInUse>()
            .add_systems(
                EguiPrimaryContextPass,
                (
                    theme::install,
                    ui_system.run_if(|args: Res<crate::Args>| !args.no_ui),
                    crate::aim::draw,
                    busy_banner,
                    keys_in_use,
                )
                    .chain(),
            )
            .add_systems(Startup, |args: Res<crate::Args>, mut st: ResMut<UiState>| {
                st.show_zoo = args.zoo;
                if args.neural_view {
                    st.show_brain = true;
                    st.brain.tab = BrainTab::Neural;
                }
                if let Some(name) = &args.help_page {
                    st.show_help = true;
                    st.help_topic = crate::help::Topic::named(name).unwrap_or_default();
                }
                st.show_genome = args.genome_view;
            })
            .add_systems(PreUpdate, interface_scale)
            .add_systems(Update, (shortcuts.run_if(keys_free), file_keys, ask_before_quitting));
    }
}

/// What the interface wants the keyboard for, as of the last frame drawn: a press is meant for
/// what was on screen then.
#[derive(Resource, Default, Debug)]
pub struct KeysInUse {
    /// A text field, or a number being typed in: every key is its.
    pub typing: bool,
    /// Something reached with Tab: Space and Enter press it.
    pub control: bool,
    /// Something Esc puts away first: a menu, a question, or the focus of a control.
    pub dismissable: bool,
    /// A question over everything else: the world behind it is out of reach.
    pub asking: bool,
}

/// Whether the single-key shortcuts may act: not while typing, nor behind a question, nor with
/// Ctrl, Alt or Super held (Ctrl+C copies). Space and Esc have more to ask, of `KeysInUse`.
pub fn keys_free(in_use: Res<KeysInUse>, keys: Res<ButtonInput<KeyCode>>) -> bool {
    in_use.free(&keys)
}

impl KeysInUse {
    fn of(ctx: &egui::Context) -> Self {
        let focused = ctx.memory(|m| m.focused());
        let asking = ctx.memory(|m| m.top_modal_layer().is_some());
        Self {
            // Only a text field keeps a cursor under its id.
            typing: focused.is_some_and(|id| egui::text_edit::TextEditState::load(ctx, id).is_some()),
            control: focused.is_some(),
            dismissable: focused.is_some() || ctx.is_popup_open() || asking,
            asking,
        }
    }

    pub fn free(&self, keys: &ButtonInput<KeyCode>) -> bool {
        !self.asking && self.unmixed(keys)
    }

    /// Neither typing nor holding Ctrl, Alt or Super.
    fn unmixed(&self, keys: &ButtonInput<KeyCode>) -> bool {
        use KeyCode::*;
        !self.typing && !keys.any_pressed([ControlLeft, ControlRight, AltLeft, AltRight, SuperLeft, SuperRight])
    }
}

fn keys_in_use(mut contexts: EguiContexts, mut in_use: ResMut<KeysInUse>) -> Result {
    *in_use = KeysInUse::of(contexts.ctx_mut()?);
    Ok(())
}

/// The narrowest the interface is laid out for, in its own points.
const NARROWEST: f32 = 640.0;

/// The size to draw at in a window this wide (in the desktop's points): the one picked, or the
/// biggest that leaves room for the toolbar.
fn fitting_scale(picked: f32, window_width: f32) -> f32 {
    picked.clamp(0.5, 3.0).min((window_width / NARROWEST).max(1.0))
}

/// Draws the interface as big as the settings ask, where it fits.
fn interface_scale(
    settings: Res<AppSettings>,
    window: Query<&Window, With<PrimaryWindow>>,
    mut st: ResMut<UiState>,
    mut contexts: Query<&mut bevy_egui::EguiContextSettings, With<bevy_egui::PrimaryEguiContext>>,
) {
    st.window_width = window.single().map_or(f32::MAX, |w| w.width());
    let scale = fitting_scale(settings.interface_scale, st.window_width);
    for mut c in &mut contexts {
        if c.scale_factor != scale {
            c.scale_factor = scale;
        }
    }
}

const SPEEDS: [(f32, &str); 7] = [
    (0.25, "¼×"),
    (0.5, "½×"),
    (1.0, "1×"),
    (2.0, "2×"),
    (4.0, "4×"),
    (8.0, "8×"),
    (0.0, "Max"),
];

fn quicksave_path() -> PathBuf {
    save::default_dir().join("quicksave.evo")
}

fn screenshot_dir() -> PathBuf {
    save::default_dir()
        .parent()
        .map(|p| p.join("screenshots"))
        .unwrap_or_else(|| PathBuf::from("screenshots"))
}

fn unix_time() -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Saves a picture of the window as it is, whoever is selected and whatever is open.
fn take_screenshot(commands: &mut Commands) {
    let dir = screenshot_dir();
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("evolve-{}.png", unix_time()));
    let said = format!("Picture saved in {}: {}", dir.display(), path.file_name().unwrap_or_default().to_string_lossy());
    save_picture(commands, path, said, 5);
}

/// Takes the picture and says so, once it's taken, so as not to be in it. If the window had
/// nothing to show just then (see `recording::drawn`), again, up to `tries` times.
fn save_picture(commands: &mut Commands, path: PathBuf, said: String, tries: u32) {
    let mut save = save_to_disk(path.clone());
    commands.spawn(Screenshot::primary_window()).observe(
        move |cap: On<ScreenshotCaptured>, mut commands: Commands, time: Res<Time<Real>>, mut st: ResMut<UiState>| {
            if cap.image.data.as_ref().is_some_and(|d| crate::recording::drawn(d)) {
                st.news.tell(said.clone(), time.elapsed_secs_f64());
                save(cap);
            } else if tries > 1 {
                save_picture(&mut commands, path.clone(), said.clone(), tries - 1);
            } else {
                st.news.tell("No picture: the window had nothing to show", time.elapsed_secs_f64());
            }
        },
    );
}

/// Saves the world to `path`, unless the last save is still being written.
fn save_world(link: &SimLink, news: &mut News, path: PathBuf, real: f64) {
    if news.save_asked(&path, real) {
        link.0.send(Control::Save(path));
    }
}

/// Seconds of a world that may be lost without a question when the window is closed.
const LOSE_AT_MOST: f64 = 120.0;

/// Seconds a question must have been in view before asking for the same thing again (closing the
/// window, or F9) answers it: a double click isn't an answer.
const READ_IN: f32 = 1.5;

/// What asking the window to close comes to, `so_far` having come of the last time.
fn on_closing(so_far: Option<Quitting>, nothing_lost: bool, read: bool) -> Quitting {
    match so_far {
        _ if nothing_lost => Quitting::Now,
        // It will go; at once, a save that fails would take the world with it.
        Some(Quitting::WhenSaved) => Quitting::WhenSaved,
        Some(Quitting::Asked) if !read => Quitting::Asked,
        Some(_) => Quitting::Now,
        None => Quitting::Asked,
    }
}

/// Closing the window ends the world in it, so that asks first, unless it was saved (or begun)
/// only just now. Closing it once more, the question read, goes at once.
#[allow(clippy::too_many_arguments)]
fn ask_before_quitting(
    mut asked: MessageReader<WindowCloseRequested>,
    window: Query<(), With<PrimaryWindow>>,
    args: Res<crate::Args>,
    shown: Res<crate::Shown>,
    link: Res<SimLink>,
    time: Res<Time<Real>>,
    mut st: ResMut<UiState>,
    mut exit: MessageWriter<AppExit>,
    _on_the_main_thread: NonSendMarker,
) {
    let real = time.elapsed_secs_f64();
    if st.quitting != Some(Quitting::Asked) && st.confirm_load.is_none() && st.last_world.is_none() {
        st.in_view = 0.0;
    } else if shown.0 {
        // A tenth of a second a frame at most: a hidden window's frames take a second each, and
        // the first of them aren't known for that yet.
        st.in_view += time.delta_secs().min(0.1);
    }
    if let Some(a) = asked.read().filter(|a| window.contains(a.window)).last() {
        let loading = link.0.busy().is_some_and(|(what, _)| what.starts_with("Loading"));
        let nothing_lost = args.no_ui || loading || !link.0.alive() || link.0.stand_in() || st.news.unsaved_for(real) < LOSE_AT_MOST;
        let before = st.quitting;
        st.quitting = Some(on_closing(before, nothing_lost, st.in_view >= READ_IN));
        if st.quitting == Some(Quitting::Asked) {
            if before.is_none() {
                st.in_view = 0.0;
            }
            if !shown.0 {
                // The question is in a window nobody sees: the desktop points it out.
                WINIT_WINDOWS.with_borrow(|all| {
                    if let Some(w) = all.get_window(a.window) {
                        w.request_user_attention(Some(default()));
                    }
                });
            }
        }
    }
    match st.quitting {
        // (The simulation finishes writing a save before it stops.)
        Some(Quitting::Now) => crate::guard::leave(&mut exit),
        Some(Quitting::WhenSaved) if !st.news.is_saving(real) => {
            // Written, or it failed: then the world is still here, and the news says why.
            st.quitting = (st.news.unsaved_for(real) < LOSE_AT_MOST).then_some(Quitting::Now);
        }
        _ => {}
    }
}

/// The keys that work behind a question too, none of them touching the world behind it: saving
/// (which it may speak of), a picture, and F9, which answers its own.
fn file_keys(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time<Real>>,
    link: Res<SimLink>,
    in_use: Res<KeysInUse>,
    mut st: ResMut<UiState>,
    mut commands: Commands,
) {
    if !in_use.unmixed(&keys) {
        return;
    }
    let now = time.elapsed_secs_f64();
    if keys.just_pressed(KeyCode::F5) {
        save_world(&link, &mut st.news, quicksave_path(), now);
    }
    if keys.just_pressed(KeyCode::F9) {
        let path = quicksave_path();
        if st.confirm_load.as_ref() == Some(&path) {
            // Pressed again at the question, once there was time to read it: yes.
            if st.in_view >= READ_IN {
                st.confirm_load = None;
                link.0.send(Control::Load(path));
            }
        } else if in_use.asking {
            // One question at a time.
        } else if path.exists() {
            st.confirm_load = Some(path);
        } else {
            st.news.tell("No quick save yet: F5 makes one", now);
        }
    }
    if keys.just_pressed(KeyCode::F12) {
        take_screenshot(&mut commands);
    }
}

#[allow(clippy::too_many_arguments)]
fn shortcuts(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time<Real>>,
    snap: Res<Snap>,
    link: Res<SimLink>,
    in_use: Res<KeysInUse>,
    mut st: ResMut<UiState>,
    mut director: ResMut<Director>,
    mut sound: ResMut<SoundSettings>,
) {
    if keys.just_pressed(KeyCode::KeyC) {
        director.toggle();
    }
    if keys.just_pressed(KeyCode::KeyM) {
        sound.muted = !sound.muted;
    }
    // Space easily lands by mistake: pausing takes it twice (running again, once). It presses the
    // control reached with Tab, if there is one.
    let now = time.elapsed_secs_f64();
    if keys.just_pressed(KeyCode::Space) && !in_use.control {
        if snap.0.paused {
            link.0.send(Control::Pause(false));
            st.pause_asked = None;
        } else if st.pause_asked.is_some_and(|t| now - t < PAUSE_CONFIRM) {
            link.0.send(Control::Pause(true));
            st.pause_asked = None;
        } else {
            st.pause_asked = Some(now);
        }
    }
    if keys.just_pressed(KeyCode::Period) {
        link.0.send(Control::StepOnce);
    }
    let i = SPEEDS.iter().position(|(s, _)| *s == snap.0.speed).unwrap_or(2);
    if keys.just_pressed(KeyCode::Equal) || keys.just_pressed(KeyCode::NumpadAdd) {
        link.0.send(Control::Speed(SPEEDS[(i + 1).min(SPEEDS.len() - 1)].0));
    }
    if keys.just_pressed(KeyCode::Minus) || keys.just_pressed(KeyCode::NumpadSubtract) {
        link.0.send(Control::Speed(SPEEDS[i.saturating_sub(1)].0));
    }
    if keys.just_pressed(KeyCode::KeyH) {
        st.show_help = !st.show_help;
    }
}

/// Seconds after a first press of Space in which a second one pauses.
const PAUSE_CONFIRM: f64 = 2.0;

/// While the world is held up (saving, loading, or anything else keeping new pictures of it from
/// coming), says so across the top of the screen, so a still picture doesn't look like a broken
/// app.
fn busy_banner(
    mut contexts: EguiContexts,
    link: Res<SimLink>,
    snap: Res<crate::Snap>,
    st: Res<UiState>,
    time: Res<Time<Real>>,
    mut seen: Local<(usize, f64)>,
    mut doing: Local<Option<String>>,
) -> Result {
    let now = time.elapsed_secs_f64();
    let latest = std::sync::Arc::as_ptr(&snap.0) as usize;
    if latest != seen.0 {
        *seen = (latest, now);
        *doing = None;
    }
    let still = now - seen.1;
    let text = match link.0.busy() {
        // It has stopped for good, which the toolbar says.
        _ if !link.0.alive() => return Ok(()),
        Some((what, for_)) => {
            let text = format!("{what}… {:.0} s", for_.as_secs_f32());
            *doing = Some(what);
            text
        }
        None if st.pause_asked.is_some_and(|t| now - t < PAUSE_CONFIRM) && !snap.0.paused => "Press Space again to pause".to_string(),
        None if st.quitting == Some(Quitting::WhenSaved) => "Closing once the world is saved…".to_string(),
        // What it was at still holds it up: a world just loaded isn't on screen at once.
        None if still > 1.5 && !snap.0.paused => format!("{}… {still:.0} s", doing.as_deref().unwrap_or("The simulation is busy")),
        None => return Ok(()),
    };
    let ctx = contexts.ctx_mut()?;
    // Under the toolbar, or the director's clock, and the paused notice.
    let free = ctx.available_rect().top() - ctx.content_rect().top();
    let top = if free > 0.0 { free + 10.0 } else { theme::below_clock(ctx) } + if snap.0.paused { 44.0 } else { 0.0 };
    egui::Area::new(egui::Id::new("busy banner")).anchor(egui::Align2::CENTER_TOP, [0.0, top]).interactable(false).show(ctx, |ui| {
        theme::overlay_frame().show(ui, |ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            ui.label(egui::RichText::new(text).size(18.0).color(theme::BRIGHT));
        });
    });
    Ok(())
}

pub(crate) fn ui_system(
    mut contexts: EguiContexts,
    snap: Res<Snap>,
    link: Res<SimLink>,
    mut st: ResMut<UiState>,
    mut tools: ResMut<ToolState>,
    mut view: ResMut<ViewSettings>,
    mut cam: ResMut<OrbitCam>,
    mut preview: ResMut<ZooPreview>,
    mut director: ResMut<Director>,
    mut sound: ResMut<SoundSettings>,
    mut gfx: ResMut<GraphicsSettings>,
    mut app_settings: ResMut<AppSettings>,
    diag: Res<DiagnosticsStore>,
    (time, real): (Res<Time>, Res<Time<Real>>),
    mut rec: ResMut<crate::recording::Recorder>,
) -> Result {
    let _cost = crate::FrameCost::start("ui_system");
    let ctx = contexts.ctx_mut()?;
    let fps = diag
        .get(&FrameTimeDiagnosticsPlugin::FPS)
        .and_then(|d| d.smoothed())
        .unwrap_or(0.0);
    let clock = Clock { now: time.elapsed_secs_f64(), real: real.elapsed_secs_f64(), fps };
    interface(
        ctx, &snap.0, &link, &mut st, &mut tools, &mut view, &mut cam, &mut preview, &mut director, &mut sound, &mut gfx, &mut app_settings, &mut rec,
        clock,
    );
    Ok(())
}

/// The time as the interface tells it, and how fast frames are drawn.
#[derive(Clone, Copy)]
struct Clock {
    /// The app's own time, which waits when a frame takes long, s.
    now: f64,
    /// The time on the wall, s.
    real: f64,
    fps: f64,
}

/// The whole interface, over a picture `ctx` wide and high.
#[allow(clippy::too_many_arguments)]
fn interface(
    ctx: &mut egui::Context,
    snap: &Snapshot,
    link: &SimLink,
    st: &mut UiState,
    tools: &mut ToolState,
    view: &mut ViewSettings,
    cam: &mut OrbitCam,
    preview: &mut ZooPreview,
    director: &mut Director,
    sound: &mut SoundSettings,
    gfx: &mut GraphicsSettings,
    app_settings: &mut AppSettings,
    rec: &mut crate::recording::Recorder,
    clock: Clock,
) {
    let Clock { now, real, fps } = clock;
    if now > st.hold_params_until && snap.terrain.res >= 3 {
        st.params = snap.params.clone();
    }
    st.news.follow(&snap.events, real);
    st.news.follow_recorder(rec.fresh_notice(), real);
    if !st.greeted && !snap.creatures.is_empty() {
        st.greeted = true;
        if save::list(&save::default_dir()).is_empty() {
            st.news.greet(real);
        }
    }
    mind_the_selected(snap, st, cam, link.0.busy().is_some(), real);
    questions(ctx, snap, link, st, real);

    if director.active && !director.panels {
        director_overlay(ctx, director, sound, rec, now);
        world_clock(ctx, snap);
        st.brain.ask(link, None);
        crate::away::card(ctx, snap, link, &mut st.away, &mut st.reports, cam, director, rec.elapsed().is_some());
        st.news.show(ctx, real, true, director.caption.is_some());
        return;
    }
    toolbar(ctx, snap, link, st, tools, view, cam, director, sound, rec, fps);
    params_panel(ctx, link, st, now);
    stats_panel(ctx, snap, st, clock, link, cam);
    if director.active {
        director_overlay(ctx, director, sound, rec, now);
    }
    if snap.paused {
        // Just below the toolbar, however many rows it takes.
        paused_badge(ctx, ctx.available_rect().top() + 10.0);
    }
    // The runner sketches the brain only while the brain view is open, to what it shows.
    let mut brain_wants = None;
    // Closing the inspector lets the creature go, as Esc does; its windows stay shut until the
    // world says it's gone, or that somebody else was picked since.
    if snap.selected.as_ref().map(|s| s.id) != st.let_go {
        st.let_go = None;
    }
    if let Some(sel) = snap.selected.as_ref().filter(|s| st.let_go != Some(s.id)) {
        // The brain view opens by itself while following, unless closed for this creature.
        let brain_shown = st.show_brain || (cam.follow && st.brain_closed_for != Some(sel.id));
        let mut show_brain = brain_shown;
        if !inspector(ctx, sel, link, cam, &mut show_brain, &mut st.show_genome) {
            link.cmd(Command::Select(None));
            cam.follow = false;
            st.let_go = Some(sel.id);
        }
        if show_brain != brain_shown {
            st.show_brain = show_brain;
            st.brain_closed_for = if show_brain { None } else { Some(sel.id) };
        }
        if st.show_genome {
            crate::genome_view::genome_window(ctx, sel, &mut st.show_genome, &snap.params);
        }
        let following = cam.follow && st.brain_closed_for != Some(sel.id);
        if st.show_brain || following {
            let mut open = true;
            brain_window(ctx, sel, &mut open, &mut st.brain, now);
            if open {
                brain_wants = Some(st.brain.wants(sel));
            } else {
                st.show_brain = false;
                st.brain_closed_for = Some(sel.id);
            }
        }
    }
    st.brain.ask(link, brain_wants);
    saves_window(ctx, snap, link, st, real);
    settings_window(ctx, snap, st.window_width, &mut st.show_settings, app_settings, gfx);
    crate::load_view::load_window(ctx, &mut st.load);
    zoo_window(ctx, snap, link, st, tools, preview);
    crate::help::help_window(ctx, &mut st.show_help, &mut st.help_topic, &st.params);
    crate::away::card(ctx, snap, link, &mut st.away, &mut st.reports, cam, director, rec.elapsed().is_some());
    crate::reports::reports_window(ctx, &mut st.reports, snap.world_uid, now);
    st.news.show(ctx, real, false, director.active && director.caption.is_some());
}

/// Seconds to follow nothing before giving up, and how many snapshots: a selection takes the world
/// a moment, and a big world's moments are long.
const FOLLOW_NOTHING: (f64, u32) = (1.0, 5);

/// Says so when the selected creature is gone, and stops following nothing: left on, the camera
/// would leap to the next creature clicked, however long after.
fn mind_the_selected(snap: &Snapshot, st: &mut UiState, cam: &mut OrbitCam, busy: bool, real: f64) {
    let selected = snap.selected.as_ref().map(|s| s.id);
    let (was, epoch) = std::mem::replace(&mut st.was_selected, (selected, snap.world_epoch));
    if let (Some(id), None) = (was, selected)
        && epoch == snap.world_epoch
        && !snap.creatures.iter().any(|c| c.id == id)
    {
        st.news.tell(format!("#{id} is no more"), real);
    }
    if was.is_none() && selected.is_some() {
        st.news.greeted();
    }
    // (While it saves or loads, the world has no time to hear who was clicked.)
    if selected.is_some() || !cam.follow || busy {
        st.follow_lost = None;
        return;
    }
    let here = std::ptr::from_ref(snap) as usize;
    let (since, heard, latest) = st.follow_lost.unwrap_or((real, 0, here));
    let heard = heard + (latest != here) as u32;
    st.follow_lost = Some((since, heard, here));
    if was.is_some() || real - since > FOLLOW_NOTHING.0 && heard >= FOLLOW_NOTHING.1 {
        cam.follow = false;
        if was.is_none() {
            st.news.tell("Nothing to follow: click a creature first", real);
        }
    }
}

/// Whether the world on screen can be had back, for the questions asked before it goes.
fn kept_text(snap: &Snapshot, news: &News, real: f64) -> String {
    let by_hand = news.kept_text(real);
    match snap.autosave.last.map(age) {
        Some(age) if (age as f64) < news.unsaved_for(real) => format!("{by_hand} It last saved itself {}.", ago(age)),
        _ => by_hand,
    }
}

/// What's asked about the world the last session left.
fn last_world_text(snap: &Snapshot, news: &News, last: &LastWorld, real: f64) -> String {
    let (name, size) = (world_name(&last.path.to_string_lossy()), size_text(last.bytes as f64 / 1e6));
    let mut text = format!("evolve ended without being closed. Your world from {} ({size}) is kept as \"{name}\", under Save / Load.", ago(age(last.at)));
    // The question may have waited for hours.
    if news.unsaved_for(real) > LOSE_AT_MOST {
        text += &format!(" The one on screen will be replaced. {}", kept_text(snap, news, real));
    }
    text
}

/// The questions asked before a world is lost, over whatever is on screen, and the one at the start
/// about the last.
fn questions(ctx: &egui::Context, snap: &Snapshot, link: &SimLink, st: &mut UiState, real: f64) {
    let another = st.confirm_new_world || st.confirm_load.is_some() || st.quitting.is_some();
    if let Some(last) = st.last_world.as_ref().filter(|_| !another) {
        let text = last_world_text(snap, &st.news, last, real);
        match confirm(ctx, "last world", "Go on with your last world?", &text, "Load it") {
            Some(true) => {
                link.0.send(Control::Load(last.path.clone()));
                st.last_world = None;
            }
            // It comes up by itself: a click meant for the world behind it is no answer.
            Some(false) if st.in_view >= READ_IN => {
                st.last_world = None;
                crate::session::heard();
            }
            _ => {}
        }
    }
    if st.confirm_new_world
        && let Some(yes) = confirm(
            ctx,
            "new world",
            "Start a new world?",
            &format!("This world and everything living in it will be gone. {} The new one is made from the current parameters.", kept_text(snap, &st.news, real)),
            "Start over",
        )
    {
        if yes {
            link.0.send(Control::NewWorld(Box::new(st.params.clone())));
        }
        st.confirm_new_world = false;
    }
    if let Some(path) = st.confirm_load.clone() {
        let quick = path == quicksave_path();
        let name = if quick { "the quick save".to_string() } else { world_name(&path.to_string_lossy()) };
        let from = std::fs::metadata(&path).ok().and_then(|m| Some((m.modified().ok()?, m.len())));
        let about = from.map_or(String::new(), |(at, size)| format!("It's from {} ({}). ", ago(age(at)), size_text(size as f64 / 1e6)));
        let text = format!("{about}The world on screen will be replaced. {}", kept_text(snap, &st.news, real));
        let yes = if quick { "Load (F9)" } else { "Load" };
        if let Some(yes) = confirm(ctx, "load world", &format!("Load {name}?"), &text, yes) {
            if yes {
                link.0.send(Control::Load(path));
            }
            st.confirm_load = None;
        }
    }
    if st.quitting == Some(Quitting::Asked) {
        let instead = if quicksave_path().exists() { ", in place of the last one" } else { "" };
        let text = format!("The world on screen goes with it. {} Saving it here makes it the quick save (F5){instead}.", kept_text(snap, &st.news, real));
        match ask(ctx, "quit", "Quit evolve?", &text, &["Save and quit", "Quit without saving"]) {
            Some(Some(0)) => {
                save_world(link, &mut st.news, quicksave_path(), real);
                st.quitting = Some(Quitting::WhenSaved);
            }
            Some(Some(_)) => st.quitting = Some(Quitting::Now),
            Some(None) => st.quitting = None,
            None => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn toolbar(
    ctx: &mut egui::Context,
    snap: &Snapshot,
    link: &SimLink,
    st: &mut UiState,
    tools: &mut ToolState,
    view: &mut ViewSettings,
    cam: &mut OrbitCam,
    director: &mut Director,
    sound: &mut SoundSettings,
    rec: &mut crate::recording::Recorder,
    fps: f64,
) {
    egui::TopBottomPanel::top("toolbar").frame(theme::bar_frame()).show(ctx, |ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.spacing_mut().button_padding.x = 6.0;
        if !link.0.alive() {
            ui.colored_label(
                theme::CORAL,
                "The simulation stopped with an error (the reason is in the terminal). Restart evolve to continue.",
            );
        }
        // Right to left: the windows at the far right, then the world's files, then watching.
        let mut windows = |ui: &mut egui::Ui| {
            window_toggle(ui, &mut st.show_help, "Help", "A guide to the controls and to how everything in the world works (H)");
            window_toggle(
                ui,
                &mut st.show_settings,
                "Settings",
                "This computer's settings: low priority mode, text size and graphics (the world's own are under Parameters)",
            );
            window_toggle(
                ui,
                &mut st.load.open,
                "Computer",
                "How much of the CPU, GPU and memory evolve uses against other programs, and how fast the world runs, over time",
            );
            window_toggle(
                ui,
                &mut st.reports.open,
                "Reports",
                "Graphs of how every world has done over time: travel, lifespans, births and sky spawns...",
            );
            window_toggle(
                ui,
                &mut st.show_zoo,
                &format!("Zoo ({})", snap.zoo.len()),
                "The best creatures from every world, kept across sessions",
            );
            ui.min_rect().width()
        };
        let mut world = |ui: &mut egui::Ui| {
            if ui
                .button("New world…")
                .on_hover_text("Start over with the current parameters (asks first)")
                .clicked()
            {
                st.confirm_new_world = true;
            }
            if window_toggle(
                ui,
                &mut st.show_saves,
                "Save / Load",
                "Save this world, or load a saved one (F5 quick save, F9 quick load)",
            ) {
                st.saves_refreshed = -100.0;
            }
            ui.separator();
            sound_controls(ui, sound);
            record_button(ui, rec);
            if ui
                .selectable_label(director.active, "Director")
                .on_hover_text("Watch hands-free: the camera finds fights, births, swimmers, sunsets and storms on its own (C)")
                .clicked()
            {
                director.toggle();
            }
            ui.min_rect().width()
        };
        let row = egui::Layout::right_to_left(egui::Align::Center);
        let right_id = egui::Id::new("toolbar right width");
        let mut right_width = ui.ctx().data(|d| d.get_temp::<f32>(right_id)).unwrap_or(0.0);
        let mut wrapped = false;
        // The clock's width is last frame's, as only drawing it tells.
        let clock_id = egui::Id::new("toolbar clock width");
        let clock_width = ui.ctx().data(|d| d.get_temp::<f32>(clock_id)).unwrap_or(180.0);
        let mut clock_shown = false;
        ui.horizontal(|ui| {
            let (label, tip) = if snap.paused {
                ("▶ Run", "Run the world (Space)")
            } else {
                ("⏸ Pause", "Pause the world (Space twice: one press only asks)")
            };
            if ui.button(label).on_hover_text(tip).clicked() {
                link.0.send(Control::Pause(!snap.paused));
            }
            if ui.button("Step").on_hover_text("Advance one physics step (.)").clicked() {
                link.0.send(Control::StepOnce);
            }
            ui.separator();
            ui.weak("Speed");
            for (s, name) in SPEEDS {
                if ui
                    .selectable_label(snap.speed == s, name)
                    .on_hover_text("How fast the world runs: Max is as fast as the computer can (+ and -)")
                    .clicked()
                {
                    link.0.send(Control::Speed(s));
                }
            }
            ui.separator();
            let pace = egui::RichText::new(format!(
                "{}   {:.1}× real time   {:.0} fps",
                fmt_time(snap.time),
                snap.steps_per_sec / 60.0,
                fps
            ));
            ui.add(egui::Label::new(pace.weak()).truncate()).on_hover_ui(|ui| {
                ui.label(format!(
                    "How long this world has run, in simulated time; how fast it runs now ({:.0} physics steps a second, 60 a simulated second); and frames drawn a second.",
                    snap.steps_per_sec
                ));
                ui.label(what_takes_the_time(snap));
            });
            if let Some(low) = snap.low_priority.as_ref().filter(|s| s.share < 1.0 || s.gpu_given_back) {
                ui.add(egui::Label::new(format!("Low priority {:.0}%", low.share * 100.0)).truncate()).on_hover_text(low.to_string());
            }
            // The rest goes at the right end of this row when it fits beside it, else on a row
            // of its own below, or two.
            if ui.available_width() >= right_width {
                right_width = ui.with_layout(row, |ui| both(ui, &mut windows, &mut world)).inner + 8.0;
            } else {
                wrapped = true;
                // That leaves room up here for the clock, which would else take a row below.
                let spare = ui.available_width() - clock_width;
                if spare > 0.0 {
                    ui.add_space(spare);
                    toolbar_clock(ui, snap, clock_id);
                    clock_shown = true;
                }
            }
        });
        if wrapped {
            right_width = if ui.available_width() >= right_width - 8.0 {
                ui.horizontal(|ui| ui.with_layout(row, |ui| both(ui, &mut windows, &mut world)).inner).inner + 8.0
            } else {
                let above = ui.horizontal(|ui| ui.with_layout(row, &mut world).inner).inner;
                above + ui.horizontal(|ui| ui.with_layout(row, &mut windows).inner).inner + 24.0
            };
        }
        ui.ctx().data_mut(|d| d.insert_temp(right_id, right_width));
        ui.horizontal_wrapped(|ui| {
            for (key, t) in Tool::ALL.into_iter().filter(|t| !t.is_power()).enumerate() {
                if ui
                    .selectable_label(tools.tool == t, t.label())
                    .on_hover_text(format!("{} ({})", t.hint(), key + 1))
                    .clicked()
                {
                    tools.tool = t;
                }
            }
            ui.separator();
            // The acts of god, in a menu of their own: the one in hand shows on the button.
            let title = if tools.tool.is_power() { format!("Powers: {} ⏷", tools.tool.label()) } else { "Powers ⏷".to_string() };
            let button = egui::Button::new(title).selected(tools.tool.is_power());
            egui::containers::menu::MenuButton::from_button(button).ui(ui, |ui| {
                for t in Tool::ALL.into_iter().filter(|t| t.is_power()) {
                    if ui.selectable_label(tools.tool == t, t.label()).on_hover_text(t.hint()).clicked() {
                        tools.tool = t;
                        ui.close();
                    }
                }
                ui.separator();
                let storm = if snap.storm_left > 0.0 {
                    let s = snap.storm_left as u32;
                    format!("Calm the storm ({}:{:02} left)", s / 60, s % 60)
                } else {
                    "Call a storm".to_string()
                };
                if ui
                    .button(storm)
                    .on_hover_text("A storm over the whole island for four minutes: wind, rain and lightning")
                    .clicked()
                {
                    link.cmd(if snap.storm_left > 0.0 { Command::CalmStorm } else { Command::SummonStorm { seconds: 240.0 } });
                    ui.close();
                }
            });
            if snap.storm_left > 0.0 {
                let s = snap.storm_left as u32;
                ui.label(egui::RichText::new(format!("storm {}:{:02}", s / 60, s % 60)).weak());
            }
            if matches!(tools.tool, Tool::Plant | Tool::Raise | Tool::Lower | Tool::Rock | Tool::Boulder | Tool::Totem) {
                ui.separator();
            }
            match tools.tool {
                Tool::Plant | Tool::Raise | Tool::Lower => {
                    ui.add(egui::Slider::new(&mut tools.brush, 0.5..=15.0).suffix(" m").text("Brush"))
                        .on_hover_text("How wide a sweep of the tool reaches");
                }
                Tool::Rock | Tool::Boulder => {
                    ui.add(egui::Slider::new(&mut tools.obstacle_size, 0.5..=10.0).suffix(" m").text("Size"));
                }
                Tool::Totem => {
                    use evolve_sim::acts::TotemKind;
                    for (k, name) in [(TotemKind::Love, "Love"), (TotemKind::War, "War"), (TotemKind::Fear, "Fear")] {
                        ui.selectable_value(&mut tools.totem, k, name);
                    }
                }
                _ => {}
            }
            // The list doesn't wrap by itself: it would push the clock off the screen.
            if ui.available_size_before_wrap().x < 190.0 {
                ui.end_row();
            } else {
                ui.separator();
            }
            ui.weak("Color by");
            egui::ComboBox::from_id_salt("color by")
                .selected_text(view.color_mode.label())
                .show_ui(ui, |ui| {
                    for m in ColorMode::ALL {
                        ui.selectable_value(&mut view.color_mode, m, m.label());
                    }
                });
            let any = snap.selected.is_some() || cam.follow;
            ui.add_enabled_ui(any, |ui| ui.toggle_value(&mut cam.follow, "Follow selected"))
                .inner
                .on_hover_text("Keep the camera on the selected creature (F)")
                .on_disabled_hover_text("Click a creature first: this keeps the camera on it (F)");
            if let Some((_, name, count)) = &tools.zoo_place {
                ui.separator();
                ui.colored_label(
                    theme::BRASS,
                    format!("Click the ground to drop {count} × {name} (Esc cancels)"),
                );
            }
            // The clock at the right end, or on a row of its own when there's no room left.
            if clock_shown {
                return;
            }
            let spare = ui.available_size_before_wrap().x - clock_width;
            if spare > 0.0 {
                ui.add_space(spare);
            } else {
                ui.end_row();
                ui.add_space((ui.available_size_before_wrap().x - clock_width).max(0.0));
            }
            toolbar_clock(ui, snap, clock_id);
        });
    });
}

/// The world's clock in the toolbar; keeps how wide it is under `id`.
fn toolbar_clock(ui: &mut egui::Ui, snap: &Snapshot, id: egui::Id) {
    let from = ui.cursor().left();
    ui.spacing_mut().item_spacing.x = 10.0;
    theme::clock_row(ui, snap.weather.time_of_day.rem_euclid(1.0), snap.day);
    // It wrapped, being wider than last frame: start again from a width that's sure to do.
    let width = ui.cursor().left() - from + 4.0;
    let width = if width > 100.0 { width } else { 300.0 };
    ui.ctx().data_mut(|d| d.insert_temp(id, width));
}

/// Two parts of the toolbar with a line between them; how wide they are.
fn both(ui: &mut egui::Ui, first: &mut impl FnMut(&mut egui::Ui) -> f32, second: &mut impl FnMut(&mut egui::Ui) -> f32) -> f32 {
    first(ui);
    ui.separator();
    second(ui)
}

/// A button that opens and closes a window, lit while the window is open. True when clicked.
fn window_toggle(ui: &mut egui::Ui, open: &mut bool, label: &str, tip: &str) -> bool {
    let clicked = ui.selectable_label(*open, label).on_hover_text(tip).clicked();
    if clicked {
        *open = !*open;
    }
    clicked
}

/// Asks before something that can't be undone, in a dialog over everything else: Some(true) once
/// confirmed, Some(false) once cancelled (Cancel, Esc, or a click outside), None while it waits.
fn confirm(ctx: &egui::Context, id: &str, title: &str, text: &str, yes: &str) -> Option<bool> {
    ask(ctx, id, title, text, &[yes]).map(|a| a.is_some())
}

/// A question with these answers and Cancel: Some(Some(which)) once answered, Some(None) once
/// cancelled, None while it waits.
fn ask(ctx: &egui::Context, id: &str, title: &str, text: &str, answers: &[&str]) -> Option<Option<usize>> {
    let mut answer = None;
    let modal = egui::Modal::new(egui::Id::new(id)).frame(egui::Frame::window(&ctx.style()).inner_margin(18.0)).show(ctx, |ui| {
        ui.set_max_width(420.0f32.min(ctx.content_rect().width() - 60.0));
        ui.heading(title);
        ui.add_space(4.0);
        ui.label(text);
        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            for (k, a) in answers.iter().enumerate() {
                if ui.button(*a).clicked() {
                    answer = Some(Some(k));
                }
            }
            if ui.button("Cancel").clicked() {
                answer = Some(None);
            }
        });
    });
    if answer.is_none() && modal.should_close() {
        answer = Some(None);
    }
    answer
}

/// How many seconds ago that was.
fn age(at: SystemTime) -> u64 {
    SystemTime::now().duration_since(at).map_or(0, |d| d.as_secs())
}

/// How long ago something was saved, from its age in seconds.
pub(crate) fn ago(secs: u64) -> String {
    match secs {
        s if s < 120 => format!("{s} s ago"),
        s if s < 7200 => format!("{} min ago", s / 60),
        s if s < 2 * 86400 => format!("{} h ago", s / 3600),
        s => format!("{} days ago", s / 86400),
    }
}

/// Why the world runs no faster: what's asked of it, and what each step of it goes on.
fn what_takes_the_time(snap: &Snapshot) -> String {
    let pace = snap.steps_per_sec / 60.0;
    let asked = match snap.speed {
        _ if snap.paused => "It's paused.".to_string(),
        s if s > 0.0 && pace > 0.9 * s => format!("It keeps up with the {s}× asked for."),
        s if s > 0.0 => format!("{s}× is asked for, and this is what the computer manages."),
        _ => "It runs as fast as the computer can.".to_string(),
    };
    let mut parts: Vec<(&str, f32)> = evolve_sim::sim::PHASE_NAMES.iter().copied().zip(snap.perf.phases.iter().copied()).filter(|p| p.1 >= 0.05).collect();
    parts.sort_by(|a, b| b.1.total_cmp(&a.1));
    let most: Vec<String> = parts.iter().take(3).map(|(n, ms)| format!("{} {ms:.1} ms", n.trim())).collect();
    if most.is_empty() { asked } else { format!("{asked} Most of a step goes on {}.", most.join(", ")) }
}

fn fmt_time(t: f64) -> String {
    let s = t as u64;
    if s >= 3600 {
        format!("{}h{:02}m{:02}s", s / 3600, (s / 60) % 60, s % 60)
    } else {
        format!("{}m{:02}s", s / 60, s % 60)
    }
}

/// A slider's label: the setting's name, said so that which way is faster can't be misread
/// (`wear_recovery` up means slower healing), with the unit of a duration.
pub(crate) fn param_label(info: &ParamInfo) -> String {
    let name = match info.name {
        "wear_recovery" => "wear heal time",
        "earth_recovery" => "earth heal time",
        "earth_rest" => "earth rest before healing",
        n => n,
    };
    let unit = match info.doc.split_whitespace().next() {
        Some("Minutes") => " (min)",
        Some("Seconds") => " (s)",
        _ => "",
    };
    format!("{}{unit}", capitalized(&name.replace('_', " ")))
}

/// `text` with a capital first letter: every control's label starts with one.
pub(crate) fn capitalized(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

/// A parameter's value, whatever its kind.
fn param_value(r: &ParamRef<'_>) -> f64 {
    match r {
        ParamRef::F32(x) => **x as f64,
        ParamRef::U32(x) => **x as f64,
        ParamRef::U64(x) => **x as f64,
        ParamRef::Bool(x) => **x as u8 as f64,
    }
}

/// One parameter: its name (brass once it's off its default), then a slider and its figure in
/// line with the ones above and below. Double-clicking the name sets it back.
fn param_widget(ui: &mut egui::Ui, info: &ParamInfo, r: ParamRef<'_>, default: f64) -> bool {
    let mut label = param_label(info);
    if info.kind == ParamKind::NewWorld {
        label.push_str(" ⟳");
    }
    let off = param_value(&r) != default;
    let undo = off && !matches!(r, ParamRef::Bool(_));
    // Written only for the parameter being hovered.
    let tip = |ui: &mut egui::Ui| {
        let mut tip = info.doc.trim().to_string();
        if info.kind == ParamKind::NewWorld {
            tip.push_str("\n\n⟳ Takes effect when you press Regenerate terrain (or New world).");
        }
        tip.push_str(&format!("\nDefault: {default}  (setting: {})", info.name));
        if undo {
            tip.push_str("\nDouble-click its name to set it back.");
        }
        ui.label(tip);
    };
    let text = egui::RichText::new(label).color(if off { theme::BRASS } else { theme::TEXT });
    if let ParamRef::Bool(x) = r {
        return ui.checkbox(x, text).on_hover_ui(tip).changed();
    }
    ui.horizontal(|ui| {
        let name_width = (ui.available_width() * 0.45).round();
        let size = egui::vec2(name_width, ui.spacing().interact_size.y);
        let name = ui.allocate_ui_with_layout(size, egui::Layout::left_to_right(egui::Align::Center), |ui| {
            ui.set_width(name_width);
            ui.add(egui::Label::new(text).wrap().sense(egui::Sense::click()))
        });
        let back = off && name.inner.double_clicked();
        // In a space of its own that can't be outgrown: a row wider than the panel, by a long
        // figure, would widen the panel, frame after frame, across the whole screen.
        let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), ui.spacing().interact_size.y), egui::Sense::hover());
        let ui = &mut ui.new_child(egui::UiBuilder::new().max_rect(rect).layout(egui::Layout::left_to_right(egui::Align::Center)));
        const FIGURE: f32 = 58.0;
        ui.spacing_mut().interact_size.x = FIGURE;
        ui.spacing_mut().slider_width = (rect.width() - FIGURE - ui.spacing().item_spacing.x).max(50.0);
        let resp = match r {
            ParamRef::F32(x) => {
                if back {
                    *x = default as f32;
                }
                let log = info.min >= 0.0 && default > 0.0 && info.max / default >= 30.0;
                let mut s = egui::Slider::new(x, info.min as f32..=info.max as f32);
                if log {
                    s = s.logarithmic(true).smallest_positive(default / 100.0);
                }
                ui.add(s)
            }
            ParamRef::U32(x) => {
                if back {
                    *x = default as u32;
                }
                let mut s = egui::Slider::new(x, info.min as u32..=info.max as u32);
                if info.min >= 1.0 && info.max / info.min >= 100.0 {
                    s = s.logarithmic(true);
                }
                ui.add(s)
            }
            ParamRef::U64(x) => {
                if back {
                    *x = default as u64;
                }
                ui.add(egui::DragValue::new(x).range(info.min as u64..=info.max as u64))
            }
            ParamRef::Bool(_) => return false,
        };
        let resp = resp.labelled_by(name.inner.id);
        name.inner.on_hover_ui(tip);
        resp.on_hover_ui(tip).changed() || back
    })
    .inner
}

/// How wide the side panels start: less on a small screen, so the island keeps the middle.
fn side_width(ctx: &egui::Context) -> f32 {
    (ctx.content_rect().width() * 0.225).clamp(290.0, 360.0)
}

fn params_panel(ctx: &mut egui::Context, link: &SimLink, st: &mut UiState, now: f64) {
    egui::SidePanel::left("params")
        .resizable(true)
        .show_separator_line(false)
        .frame(theme::panel_frame())
        .default_width(side_width(ctx))
        .min_width(260.0)
        .show(ctx, |ui| {
            ui.heading("Parameters");
            ui.horizontal(|ui| {
                ui.weak("Filter");
                ui.add(egui::TextEdit::singleline(&mut st.params_filter).hint_text("name or description").desired_width(180.0));
                if !st.params_filter.is_empty() && ui.small_button("Clear").on_hover_text("Show every parameter").clicked() {
                    st.params_filter.clear();
                }
            });
            let mut changed = false;
            // The groups, and how many of each one's parameters are off their defaults.
            let mut groups: Vec<(&'static str, usize)> = Vec::new();
            let defaults = &st.defaults;
            st.params.visit(&mut |info, r| {
                if groups.last().map(|g| g.0) != Some(info.group) {
                    groups.push((info.group, 0));
                }
                if let Some(g) = groups.last_mut()
                    && defaults.get(info.name).is_some_and(|d| *d != param_value(&r))
                {
                    g.1 += 1;
                }
            });
            let off: usize = groups.iter().map(|g| g.1).sum();
            ui.horizontal(|ui| {
                ui.checkbox(&mut st.params_changed, format!("Only changed ({off})"))
                    .on_hover_text("Show only the parameters off their defaults, whose names are in brass");
                if ui
                    .add_enabled(off > 0, egui::Button::new("Defaults…"))
                    .on_hover_text("Set every parameter back to its default (asks first)")
                    .clicked()
                {
                    st.confirm_defaults = true;
                }
            });
            if st.confirm_defaults
                && let Some(yes) = confirm(
                    ui.ctx(),
                    "default parameters",
                    "Set every parameter back?",
                    &format!("{off} of this world's parameters are off their defaults. Life goes on under the default ones."),
                    "Set back",
                )
            {
                if yes {
                    st.params = SimParams::for_new_world();
                    changed = true;
                }
                st.confirm_defaults = false;
            }
            ui.separator();
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                if st.params_changed && off == 0 {
                    theme::note(ui, "Every parameter is at its default.");
                }
                let filter = st.params_filter.to_lowercase();
                let only_changed = st.params_changed;
                let mut any = false;
                // The three sources of creatures from the sky are weights; show the share each gets.
                let sky = {
                    let p = &st.params;
                    let w = [p.rain_from_world, p.rain_from_zoo, p.rain_from_random].map(|x| x.max(0.0));
                    let total: f32 = w.iter().sum();
                    if total > 0.0 { w.map(|x| x / total) } else { [0.0, 0.0, 1.0] }
                };
                // As it's shown (`brain hz`) or as it's set (`brain_hz`), or by what it does.
                let matching = |info: &ParamInfo| {
                    filter.is_empty()
                        || info.name.contains(&filter)
                        || param_label(info).to_lowercase().contains(&filter)
                        || info.doc.to_lowercase().contains(&filter)
                };
                for (group, off) in groups {
                    if only_changed && off == 0 {
                        continue;
                    }
                    if !filter.is_empty() {
                        // No title over nothing.
                        let mut hit = false;
                        st.params.visit(&mut |info, r| {
                            let moved = defaults.get(info.name).is_some_and(|d| *d != param_value(&r));
                            hit |= info.group == group && matching(info) && (moved || !only_changed);
                        });
                        if !hit {
                            continue;
                        }
                    }
                    any = true;
                    // All folded at first: the titles are the table of contents of 150 sliders.
                    let aside = if off > 0 { format!("{off} changed") } else { String::new() };
                    theme::section_with(ui, group, group, &aside, false, only_changed || !filter.is_empty(), |ui| {
                            if group == "World" && !only_changed && filter.is_empty() {
                                theme::note(ui, "Those marked ⟳ shape the land when you press this, which keeps all life, or start a new world.");
                                if ui
                                    .button("Regenerate terrain")
                                    .on_hover_text("Rebuild the landscape from the ⟳ settings below, keeping all life")
                                    .clicked()
                                {
                                    link.cmd(Command::RegenerateTerrain);
                                }
                            }
                            st.params.visit(&mut |info, r| {
                                if info.group != group || !matching(info) {
                                    return;
                                }
                                let d = defaults.get(info.name).copied().unwrap_or(0.0);
                                if only_changed && param_value(&r) == d {
                                    return;
                                }
                                changed |= param_widget(ui, info, r, d);
                                let share = match info.name {
                                    "rain_from_world" => Some(sky[0]),
                                    "rain_from_zoo" => Some(sky[1]),
                                    "rain_from_random" => Some(sky[2]),
                                    _ => None,
                                };
                                if let Some(x) = share {
                                    theme::note(ui, format!("{:.0}% of creatures from the sky", 100.0 * x));
                                }
                            });
                    });
                }
                if !any && !filter.is_empty() {
                    theme::note(ui, "No parameter by that name.");
                }
            });
            if changed {
                st.hold_params_until = now + 0.5;
                link.cmd(Command::SetParams(Box::new(st.params.clone())));
            }
        });
}

/// This computer's settings, kept in the settings file (settings.rs): low priority mode and the
/// graphics. The world's own parameters are in the panel on the left, and saved with it.
fn settings_window(ctx: &mut egui::Context, snap: &Snapshot, window_width: f32, open: &mut bool, s: &mut AppSettings, gfx: &mut GraphicsSettings) {
    // It scrolls, so that the way back from a size too big for the screen stays within reach.
    theme::window(ctx, "Settings", Place::Middle, egui::vec2(480.0, 480.0)).open(open).resizable(false).vscroll(true).show(ctx, |ui| {
        theme::subheading(ui, "Low priority");
        theme::note(
            ui,
            "When other programs need the computer, evolve slows down and hands back GPU memory. \
             Only how fast the world runs changes, never the world itself.",
        );
        ui.horizontal(|ui| {
            ui.selectable_value(&mut s.low_priority, LowPriority::Never, "Never");
            ui.selectable_value(&mut s.low_priority, LowPriority::WhenMinimized, "When the window is minimized");
            ui.selectable_value(&mut s.low_priority, LowPriority::Always, "Always");
        });
        let percent = |ui: &mut egui::Ui, x: &mut f32, range: std::ops::RangeInclusive<f32>, text: &str, tip: &str| {
            let mut p = *x * 100.0;
            if ui.add(egui::Slider::new(&mut p, range).fixed_decimals(0).suffix("%").text(text)).on_hover_text(tip).changed() {
                *x = p / 100.0;
            }
        };
        percent(
            ui,
            &mut s.give_way_below,
            0.0..=50.0,
            "Slow down when less is free",
            "When less than this share of the CPU or of the GPU is free, and other programs are using some of it, \
             the worlds slow down. They speed up again once 15 points more than this is free.",
        );
        percent(
            ui,
            &mut s.slowest,
            1.0..=100.0,
            "Slowest pace",
            "The worlds never go slower than this share of their full pace, however busy the computer is.",
        );
        ui.add(egui::Slider::new(&mut s.vram_free_gb, 0.25..=8.0).max_decimals(2).suffix(" GB").text("Hand back GPU memory when less is free"))
            .on_hover_text(
                "When other programs leave less GPU memory free than this, brains move to the CPU (keeping what they learned) \
                 and their GPU memory is handed back. They return after 30 s with room for them.",
            );
        match &snap.low_priority {
            Some(status) => ui.label(capitalized(&status.to_string())),
            None => ui.weak("Off now"),
        };
        if ui.button("Defaults").on_hover_text("Set low priority mode back to its defaults").clicked() {
            let c = AppSettings::default();
            (s.low_priority, s.give_way_below, s.slowest, s.vram_free_gb) = (c.low_priority, c.give_way_below, c.slowest, c.vram_free_gb);
        }
        ui.separator();
        theme::subheading(ui, "Saving");
        ui.checkbox(&mut s.autosave, "The world saves itself");
        theme::note(ui, autosave_note(&snap.autosave));
        ui.separator();
        theme::subheading(ui, "Interface");
        ui.horizontal(|ui| {
            ui.label("Size of text and panels");
            // Choices, not a slider: a slider would slide out from under the pointer as it's drawn
            // bigger.
            for x in [0.9, 1.0, 1.25, 1.5, 2.0] {
                let fits = fitting_scale(x, window_width) == x;
                ui.add_enabled_ui(fits, |ui| ui.selectable_value(&mut s.interface_scale, x, format!("{:.0}%", x * 100.0)))
                    .inner
                    .on_disabled_hover_text("Needs a wider window");
            }
        });
        ui.separator();
        theme::subheading(ui, "Graphics");
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 14.0;
            ui.checkbox(&mut gfx.clouds, "Clouds");
            ui.checkbox(&mut gfx.rain, "Rain");
            ui.checkbox(&mut gfx.lightning, "Lightning");
            ui.checkbox(&mut gfx.bloom, "Bloom");
            ui.checkbox(&mut gfx.sway, "Swaying plants");
        });
        ui.horizontal(|ui| {
            ui.label("Shadows");
            for (q, name) in [(ShadowQuality::Off, "Off"), (ShadowQuality::Low, "Low"), (ShadowQuality::High, "High")] {
                ui.selectable_value(&mut gfx.shadows, q, name);
            }
            ui.checkbox(&mut gfx.soft_shadows, "Soft (by weather)");
        });
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 14.0;
            ui.checkbox(&mut gfx.flow, "Flowing water");
            ui.checkbox(&mut gfx.grass, "Grass").on_hover_text("Blades of grass near the camera");
            ui.checkbox(&mut gfx.lod_tint, "Tint terrain detail levels")
                .on_hover_text("Ground drawn coarser far away is tinted green, yellow, orange and red as its detail halves");
        });
        ui.separator();
        theme::note(ui, format!("Kept in {}", crate::settings::path().display()));
    });
}

fn stats_panel(
    ctx: &mut egui::Context,
    snap: &Snapshot,
    st: &mut UiState,
    clock: Clock,
    link: &SimLink,
    cam: &mut OrbitCam,
) {
    egui::SidePanel::right("stats")
        .resizable(true)
        .show_separator_line(false)
        .frame(theme::panel_frame())
        .default_width(side_width(ctx))
        .min_width(260.0)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                let s = &snap.stats;
                let n = snap.creatures.len();
                let mean_gen = if n > 0 {
                    snap.creatures.iter().map(|c| c.generation as f32).sum::<f32>() / n as f32
                } else {
                    0.0
                };
                section(ui, "world", "World", |ui| {
                    let mut row = |k: &str, v: String| theme::fact(ui, k, v);
                    row("Creatures", format!("{n} (kept to {}–{})", snap.params.min_population, snap.params.max_population));
                    row("Plants", format!("{}", snap.plants.len()));
                    row("Meat", format!("{}", snap.meat.len()));
                    row("Rocks and stones", format!("{}", snap.obstacles.len()));
                    row("Land", format!("{:.0} m, {} points a side", snap.terrain.size, snap.terrain.res));
                    row("Born / from sky", format!("{} / {}", s.births, s.rained));
                    let deaths: Vec<String> = [
                        (s.deaths_starved, "starved"),
                        (s.deaths_killed, "killed"),
                        (s.deaths_old, "of old age"),
                        (s.deaths_drowned, "drowned"),
                        (s.deaths_thirst, "of thirst"),
                        (s.deaths_other, "otherwise"),
                    ]
                    .into_iter()
                    .filter(|(n, _)| *n > 0)
                    .map(|(n, how)| format!("{n} {how}"))
                    .collect();
                    row("Deaths", if deaths.is_empty() { "none yet".into() } else { deaths.join(", ") });
                    row("Generation", format!("mean {mean_gen:.1}, max {}", s.max_generation));
                    row("Species (approx.)", format!("{}", snap.history.last().map(|h| h.species).unwrap_or(0)));
                    row("Gene pool", format!("{} genomes, best score {:.1}", snap.pool_size, snap.pool_best));
                    row(
                        "Recent lifetimes",
                        format!(
                            "{:.0} food, {:.0} m walked, {:.0} s, {:.2} children",
                            s.life_food, s.life_distance, s.life_age, s.life_children
                        ),
                    );
                });
                species_list(ui, snap, link, cam);
                leaders_list(ui, snap, link, cam);
                if snap.worlds.len() > 1 {
                    worlds_list(ui, snap);
                }
                section(ui, "history", "History", |ui| {
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut st.plot, PlotKind::Population, "Population");
                        ui.selectable_value(&mut st.plot, PlotKind::Progress, "Progress");
                        ui.selectable_value(&mut st.plot, PlotKind::Traits, "Traits");
                        ui.selectable_value(&mut st.plot, PlotKind::Generations, "Generations");
                    });
                    history_plot(ui, &snap.history, st.plot, &mut st.history);
                });
                section(ui, "events", "Events", |ui| st.news.list(ui, clock.real));
                // For whoever tunes the program, so folded away until asked for.
                theme::section(ui, "performance", "Performance", false, false, |ui| {
                    window_toggle(
                        ui,
                        &mut st.load.open,
                        "Graphs over time",
                        "The Computer window: CPU, GPU and memory, evolve against other programs, and how fast the world runs, over time",
                    );
                    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
                    let total_steps: f32 = snap.worlds.iter().map(|w| w.steps_per_sec).sum();
                    let p = &snap.perf;
                    let mut row = |k: &str, v: String| theme::fact(ui, k, v);
                    row("Render", format!("{:.0} fps", clock.fps));
                    row(
                        "CPU",
                        format!(
                            "{:.0}% of one core ({:.0}% of all {cores})",
                            snap.cpu_percent,
                            snap.cpu_percent / cores as f32
                        ),
                    );
                    row(
                        "All worlds",
                        format!("{total_steps:.0} steps/s ({} worlds)", snap.worlds.len().max(1)),
                    );
                    row("This world", format!("{:.0} steps/s", snap.steps_per_sec));
                    // Every phase of a step, so the slow parts show.
                    for (name, ms) in evolve_sim::sim::PHASE_NAMES.iter().zip(&p.phases) {
                        row(&format!("  {name}"), format!("{ms:.2} ms/step"));
                    }
                    row(
                        "  physics worlds",
                        format!("slowest {:.2} ms, all {:.1} ms", p.shard_slowest_ms, p.shard_total_ms),
                    );
                    row(
                        "  for the screen",
                        format!("snapshot {:.2} ms, terrain copy {:.2} ms", p.publish_ms, p.terrain_copy_ms),
                    );
                    row("Brains run on", snap.brain_backend.clone());
                    if let Some(low) = &snap.low_priority {
                        row("Low priority", low.to_string());
                    }
                    if snap.brain_memory_bytes > 0 {
                        let all_busy: f32 = snap.worlds.iter().map(|w| w.gpu_busy).sum();
                        row(
                            "  GPU busy (brains)",
                            format!(
                                "{:.0}% all worlds ({:.0}% this one, {:.2} ms per brain tick)",
                                all_busy * 100.0,
                                p.gpu_busy * 100.0,
                                p.gpu_ms
                            ),
                        );
                        if snap.params.gpu_target > 0.0 {
                            row(
                                "  brain price",
                                format!(
                                    "×{:.2}, steering toward {:.0}% GPU at Max speed",
                                    snap.brain_price,
                                    snap.params.gpu_target * 100.0
                                ),
                            );
                        }
                        row("  waiting on GPU", format!("{:.2} ms per brain tick", p.gpu_wait_ms));
                        row("  brain memory", format!("{:.0} MB", snap.brain_memory_bytes as f64 / 1e6));
                    }
                });
            });
        });
}

/// A part of the right panel under its title, open until folded away.
fn section(ui: &mut egui::Ui, id: &str, title: impl Into<String>, add: impl FnOnce(&mut egui::Ui)) {
    theme::section(ui, id, title, true, false, add);
}

/// The history graph's lines, worked out again only when there's a new sample or another graph is
/// picked: the history is thousands of samples long, and a new one comes every few seconds.
#[derive(Default)]
struct HistoryLines {
    /// The graph, and the history it was drawn from: where it is, its length and its last time.
    of: Option<(PlotKind, usize, usize, u32)>,
    lines: Vec<(&'static str, egui::Color32, Vec<PlotPoint>)>,
    /// Lines switched off by their names over the graph.
    hidden: HashSet<&'static str>,
}

impl HistoryLines {
    fn update(&mut self, h: &[Sample], kind: PlotKind) {
        let of = Some((kind, h.as_ptr() as usize, h.len(), h.last().map_or(0, |s| (s.time as f32).to_bits())));
        if self.of == of {
            return;
        }
        self.of = of;
        type Value = fn(&Sample) -> f64;
        let series: &[(&'static str, egui::Color32, Value)] = match kind {
            PlotKind::Population => &[
                ("creatures", theme::BRASS, |s| s.population as f64),
                ("plants / 10", theme::LEAF, |s| s.plants as f64 / 10.0),
                ("meat", theme::CORAL, |s| s.meat as f64),
                ("species", theme::VIOLET, |s| s.species as f64),
            ],
            PlotKind::Progress => &[
                ("food per life", theme::LEAF, |s| s.life_food as f64),
                ("meters per life", theme::SKY, |s| s.life_distance as f64),
            ],
            PlotKind::Traits => &[
                ("neurons", theme::VIOLET, |s| s.mean_neurons as f64),
                ("body parts", theme::BRASS, |s| s.mean_limbs as f64 + 1.0),
                ("diet x10 (meat)", theme::CORAL, |s| s.mean_diet as f64 * 10.0),
                ("mass / 10 kg", theme::SKY, |s| s.mean_mass as f64 / 10.0),
            ],
            PlotKind::Generations => &[
                ("mean generation", theme::SKY, |s| s.mean_generation as f64),
                ("max generation", theme::BRASS, |s| s.max_generation as f64),
            ],
        };
        self.lines = series
            .iter()
            .map(|&(name, color, f)| {
                let points = h.iter().map(|s| PlotPoint::new(s.time as f64 / 60.0, f(s))).collect();
                (name, color, theme::thin(points, 1000))
            })
            .collect();
    }
}

/// The history graph under the names of its lines. A name clicked hides its line or brings it back,
/// and the graph fits those still shown: plants by the thousand would press the rest flat. Gives
/// back what the graph spans.
fn history_plot(ui: &mut egui::Ui, h: &[Sample], kind: PlotKind, lines: &mut HistoryLines) -> PlotBounds {
    lines.update(h, kind);
    let HistoryLines { lines, hidden, .. } = lines;
    let clicked = theme::line_toggles(ui, lines.iter().map(|&(name, color, _)| (name, color, !hidden.contains(name))));
    if let Some(name) = clicked
        && !hidden.remove(name)
    {
        hidden.insert(name);
    }
    let plot = Plot::new(("history", kind as u8)).height(200.0).allow_scroll(false).x_axis_label("minutes").show(ui, |p| {
        // A graph that was dragged or zoomed keeps its scale until told otherwise.
        if clicked.is_some() {
            p.set_auto_bounds(true);
        }
        for (name, color, points) in lines.iter().filter(|l| !hidden.contains(l.0)) {
            p.line(Line::new(*name, PlotPoints::Borrowed(points)).color(*color).width(1.5));
        }
    });
    *plot.transform.bounds()
}

/// A cell per value, in the brain view's colors.
fn activity(ui: &mut egui::Ui, values: &[f32], label: impl Fn(usize) -> String) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(2.0, 2.0);
        ui.spacing_mut().interact_size.y = 11.0;
        for (i, v) in values.iter().enumerate() {
            let (rect, resp) = ui.allocate_exact_size(egui::vec2(11.0, 11.0), egui::Sense::hover());
            ui.painter().rect_filled(rect, 2.0, signal_color(*v, 255));
            // Written only for the cell being hovered: there are hundreds.
            resp.on_hover_ui(|ui| {
                ui.label(format!("{}: {:+.2}", label(i), v));
            });
        }
    });
}

/// A meter for a share of a whole (0..1), read as a percentage.
fn share_bar(ui: &mut egui::Ui, label: &str, share: f32, color: egui::Color32) {
    let share = share.clamp(0.0, 1.0);
    theme::meter(ui, label, share, format!("{:.0}%", share * 100.0), color);
}

fn bar(ui: &mut egui::Ui, label: &str, value: f32, max: f32, color: egui::Color32) {
    let share = if max > 0.0 { value / max } else { 0.0 };
    theme::meter(ui, label, share, format!("{value:.0} / {max:.0}"), color);
}

fn inspector(
    ctx: &mut egui::Context,
    c: &CreatureDetail,
    link: &SimLink,
    cam: &mut OrbitCam,
    show_brain: &mut bool,
    show_genome: &mut bool,
) -> bool {
    let mut open = true;
    theme::window(ctx, format!("Creature #{}", c.id), Place::Inspector, egui::vec2(350.0, f32::INFINITY))
        .id(theme::window_id(ctx, "inspector"))
        .open(&mut open)
        .resizable(true)
        .vscroll(true)
        .show(ctx, |ui| {
            let origin = match c.parents {
                Some((a, b)) if a == b => format!("budded from #{a}"),
                Some((a, b)) => format!("child of #{a} and #{b}"),
                None if c.rained && c.generation > 0 => "fell from the sky, bred from the gene pool".to_string(),
                None if c.rained => "fell from the sky, random genes".to_string(),
                None => "placed by hand".to_string(),
            };
            theme::note(ui, format!("Generation {}, {}, age {}", c.generation, origin, fmt_time(c.age as f64)));
            bar(ui, "Energy", c.energy, c.max_energy, theme::LEAF);
            bar(ui, "Health", c.health, c.max_health, theme::CORAL);
            share_bar(ui, "Breath", c.oxygen, theme::MIST);
            share_bar(ui, "Water", c.hydration, theme::SKY);
            share_bar(ui, "Mating drive", c.mate_drive, theme::VIOLET);
            let calling = ((c.outputs.get(evolve_sim::brain::output::CALL).copied().unwrap_or(-1.0) - 0.2) / 0.8).max(0.0);
            share_bar(ui, "Calling", calling, theme::DIM);
            // Looking at it; doing things for it; the end of it.
            ui.horizontal_wrapped(|ui| {
                ui.toggle_value(&mut cam.follow, "Follow").on_hover_text("Keep the camera on it (F)");
                if ui
                    .selectable_label(*show_brain, "Brain view")
                    .on_hover_text("A live picture of its neural network (opens by itself while following)")
                    .clicked()
                {
                    *show_brain = !*show_brain;
                }
                if ui
                    .selectable_label(*show_genome, "Genome")
                    .on_hover_text("Its genes, and what each one does")
                    .clicked()
                {
                    *show_genome = !*show_genome;
                }
            });
            ui.horizontal_wrapped(|ui| {
                if ui.button("Feed").on_hover_text("Fill energy and health").clicked() {
                    link.cmd(Command::FeedCreature(c.id));
                }
                if ui
                    .button("Clone")
                    .on_hover_text("Drop a mutated copy from the sky")
                    .clicked()
                {
                    link.cmd(Command::SpawnCreature {
                        pos: None,
                        from: Some(c.id),
                        count: 1,
                    });
                }
                let blessed = c.heaven.is_some();
                let tip = match c.heaven {
                    Some(left) => format!("Glows and can't die; changes (remade from a mutated copy of its genome) in {}. Click to lift the blessing.", crate::help::dur(left.max(0.0))),
                    None => "It glows, can't die (but by Kill or Remove), and every hour of simulated time it's remade from a mutated copy of its genome (heaven_mutation_interval)".to_string(),
                };
                if ui.add(egui::Button::new("Blessing of heaven").selected(blessed)).on_hover_text(tip).clicked() {
                    link.cmd(Command::Heaven { id: c.id, on: !blessed });
                }
                if ui
                    .button("Add to zoo")
                    .on_hover_text("Keep this creature's genome in the zoo (pinned)")
                    .clicked()
                {
                    link.0.send(Control::ZooAdd(c.id));
                }
            });
            ui.horizontal(|ui| {
                if ui.button("Kill").on_hover_text("It dies where it stands and leaves meat").clicked() {
                    link.cmd(Command::KillCreature(c.id));
                }
                if ui.button("Remove").on_hover_text("It's gone, leaving nothing behind (Delete)").clicked() {
                    link.cmd(Command::RemoveCreature(c.id));
                }
            });
            ui.separator();
            let t = &c.traits;
            let mut row = |k: &str, v: String| theme::fact(ui, k, v);
            row(
                "Body",
                format!(
                    "{:.0} kg, size {:.2}: {} body segment{}, {} limb segments",
                    c.mass,
                    t.size,
                    c.trunk,
                    if c.trunk == 1 { "" } else { "s" },
                    c.limbs
                ),
            );
            row("Joints", format!("{} hinges, {} swivels", c.hinges, c.swivels));
            row("Diet", format!("{:.0}% meat", t.diet * 100.0));
            row("Leanings", format!("aggression {:+.2}, mating {:+.2}, appetite {:+.2}", t.aggression, t.libido, t.appetite));
            row("Armor / lungs", format!("{:.2} / {:.2}", t.armor, t.breath));
            row("Rhythm", format!("{:.2} Hz", t.cpg_freq));
            row(
                "Brain",
                format!(
                    "{} neurons, {} connections, costs {:.4} energy/s",
                    c.neurons,
                    if c.synapses >= 1_000_000 {
                        format!("{:.2}M", c.synapses as f64 / 1e6)
                    } else {
                        format!("{:.1}k", c.synapses as f64 / 1e3)
                    },
                    c.brain_cost
                ),
            );
            row("Metabolism", format!("{:.3} energy/s at rest", c.basal_cost));
            row(
                "Learning",
                format!(
                    "rate {:.2}, explores {:.2}, remembers {:.1} s, seeks {:.2}",
                    t.plasticity, t.explore, t.trace_time, t.seek
                ),
            );
            row(
                "Learned",
                format!(
                    "{:.0}% of its inherited wiring (offsets {:.3} vs weights {:.3})",
                    100.0 * c.learned / c.inherited.max(1e-6),
                    c.learned,
                    c.inherited
                ),
            );
            row(
                "Lifetime",
                format!(
                    "ate {:.0} plant + {:.0} meat, walked {:.0} m",
                    c.life.plant_eaten, c.life.meat_eaten, c.life.distance
                ),
            );
            row(
                "Record",
                format!("{} children, {} kills, {} bites", c.life.children, c.life.kills, c.life.attacks),
            );
            row("Exertion", format!("{:.2} W per kg of body", c.exertion));
            row("Holding", c.holding.clone().unwrap_or_else(|| "nothing".to_string()));
            let [eat, hunt, breed, travel] = c.score;
            row(
                "Score",
                format!(
                    "{:.1}: eating {eat:.1}, hunting {hunt:.1}, breeding {breed:.1}, travelling {travel:.1}",
                    eat + hunt + breed + travel
                ),
            );
            let v = t.voice;
            row(
                "Voice",
                format!(
                    "{:.0} Hz, timbre {:.2}, rasp {:.2}, warble {:.2}",
                    110.0 * 10f32.powf(v[0].clamp(0.0, 1.0)),
                    v[1],
                    v[2],
                    v[3]
                ),
            );
            ui.separator();
            theme::subheading(ui, "Brain activity");
            theme::note(ui, "Orange is positive, blue negative. Hover a cell for its name.");
            theme::column_title(ui, "Senses");
            activity(ui, &c.inputs, input_label);
            const SHOWN: usize = 160;
            let more = c.hidden.len().saturating_sub(SHOWN);
            let title = if more > 0 {
                format!("Hidden (first {SHOWN} of {})", c.hidden.len())
            } else {
                format!("Hidden ({})", c.hidden.len())
            };
            theme::column_title(ui, &title);
            activity(ui, &c.hidden[..c.hidden.len().min(SHOWN)], |i| format!("neuron {i}"));
            theme::column_title(ui, "Actions");
            activity(ui, &c.outputs, output_label);
        });
    open
}

/// When the world saves itself, for the settings.
fn autosave_note(a: &autosave::Status) -> String {
    let at_speed = match a.bytes {
        Some(bytes) if a.on => {
            let size = size_text(bytes as f64 / 1e6);
            format!("This one takes {size}: to spare the disk it's saved every {} at most, so when days go by faster than that, some are left out.", span_text(a.pause))
        }
        _ => "To spare the disk, some days are left out when they go by very fast.".to_string(),
    };
    format!("Whenever a day begins in it, over the last time it did. {at_speed} Your own saves are never touched. If evolve is cut off, it offers the last one at the next start.")
}

/// A stretch of time the short way.
fn span_text(secs: f32) -> String {
    match (secs / 60.0).round() {
        m if m <= 1.0 => "minute".to_string(),
        m => format!("{m:.0} minutes"),
    }
}

/// How it stands with the world saving itself, and whether that's trouble.
fn autosave_text(a: &autosave::Status, off: Option<&str>) -> (String, bool) {
    if let Some(why) = off {
        return (why.to_string(), false);
    }
    if !a.on {
        return ("This world doesn't save itself.".to_string(), false);
    }
    let last = a.last.map(|at| format!("This world last saved itself {}", ago(age(at))));
    if let Some(why) = &a.trouble {
        return (last.map_or(format!("{why}."), |l| format!("{why}. {l}.")), true);
    }
    let next = a.next.map(|n| match n {
        Next::Day(day) => format!("when day {day} begins"),
        Next::In(s) if s < 90.0 => "soon".to_string(),
        Next::In(s) => format!("in about {:.0} min", s / 60.0),
    });
    let text = match (last, next) {
        (Some(last), Some(next)) => format!("{last}, and will again {next}."),
        (Some(last), None) => format!("{last}, and hasn't moved on since."),
        (None, Some(next)) => format!("This world saves itself {next}."),
        (None, None) => "This world saves itself once it moves on.".to_string(),
    };
    (text, false)
}

fn saves_window(ctx: &mut egui::Context, snap: &Snapshot, link: &SimLink, st: &mut UiState, real: f64) {
    if !st.show_saves {
        return;
    }
    let dir = save::default_dir();
    if real - st.saves_refreshed > 2.0 {
        st.saves = save::list(&dir);
        st.saves.extend(save::list(&autosave::folder(&dir)));
        st.saves.sort_by_key(|s| std::cmp::Reverse(s.1));
        st.saves_refreshed = real;
    }
    let mut open = true;
    theme::window(ctx, "Save / Load", Place::Middle, egui::vec2(420.0, 0.0))
        .open(&mut open)
        .show(ctx, |ui| {
            theme::note(ui, format!("Worlds are kept in {}", dir.display()));
            let (text, trouble) = autosave_text(&snap.autosave, st.no_autosave);
            let color = if trouble { theme::CORAL } else { theme::DIM };
            ui.add(egui::Label::new(egui::RichText::new(text).small().color(color)).wrap());
            ui.horizontal(|ui| {
                ui.weak("Name");
                ui.add(egui::TextEdit::singleline(&mut st.save_name).hint_text("world").desired_width(180.0));
                let name: String = st
                    .save_name
                    .chars()
                    .map(|ch| if ch.is_alphanumeric() || ch == '-' || ch == '_' { ch } else { '_' })
                    .collect();
                let name = if name.is_empty() { "world".to_string() } else { name };
                let path = dir.join(format!("{name}.{}", save::EXTENSION));
                let (label, tip) = if st.saves.iter().any(|(p, ..)| *p == path) {
                    ("Replace", format!("Save this world over the old {name}"))
                } else {
                    ("Save", format!("Save this world as {name} (F5 quick saves)"))
                };
                let ready = !st.news.is_saving(real);
                if ui
                    .add_enabled(ready, egui::Button::new(if ready { label } else { "Saving…" }))
                    .on_hover_text(tip)
                    .on_disabled_hover_text("The last save is still being written")
                    .clicked()
                {
                    save_world(link, &mut st.news, path, real);
                    st.saves_refreshed = real - 1.5;
                }
            });
            ui.separator();
            if st.saves.is_empty() {
                ui.label("No saves yet.");
            }
            // To the bottom of a small window at most.
            let room = ui.ctx().content_rect().bottom() - ui.cursor().top() - 24.0;
            egui::ScrollArea::vertical().max_height(room.clamp(60.0, 320.0)).show(ui, |ui| {
                let first = st.saves.iter().position(|s| is_autosave(&s.0));
                for (k, (path, modified, size)) in st.saves.iter().enumerate() {
                    ui.horizontal(|ui| {
                        if ui.button("Load…").on_hover_text("Replace the world on screen with this one (asks first)").clicked() {
                            st.confirm_load = Some(path.clone());
                        }
                        let name = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                        ui.label(name);
                        ui.weak(format!("{}, {}", size_text(*size as f64 / 1e6), ago(age(*modified))));
                    });
                    if is_rescued(path) {
                        theme::note(ui, "Kept by evolve when it ended unexpectedly: load it to go on from there.");
                    } else if first == Some(k) {
                        theme::note(ui, "The world saved itself. The next day takes this one's place: save it under a name of its own to keep it.");
                    }
                }
                if st.saves.iter().filter(|s| is_rescued(&s.0)).count() >= RESCUED {
                    theme::note(ui, format!("evolve keeps the last {RESCUED} of those: load one and save it under a name of your own to keep it for good."));
                }
            });
        });
    st.show_saves = open;
}

fn species_list(ui: &mut egui::Ui, snap: &Snapshot, link: &SimLink, cam: &mut OrbitCam) {
    section(ui, "species", format!("Species ({})", snap.species.len()), |ui| {
        theme::note(ui, "Creatures that can interbreed. Click one to follow its best-scoring member.");
        egui::Grid::new("species_grid").num_columns(6).striped(true).show(ui, |ui| {
            for h in ["", "alive", "gen", "meat", "limbs", "neurons"] {
                theme::column_title(ui, h);
            }
            ui.end_row();
            for s in snap.species.iter().take(12) {
                let (rect, resp) = ui.allocate_exact_size(egui::vec2(28.0, 14.0), egui::Sense::click());
                let [r, g, b] = s.color.map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8);
                ui.painter().rect_filled(rect, 3.0, egui::Color32::from_rgb(r, g, b));
                let resp = resp.on_hover_text(format!(
                    "{:.0} kg and {:.1} body parts on average, {} children among the living",
                    s.mean_mass,
                    s.mean_limbs + 1.0,
                    s.births
                ));
                let clicked = resp.clicked()
                    | ui.selectable_label(false, format!("{}", s.count)).clicked()
                    | ui.selectable_label(false, format!("{}", s.max_generation)).clicked()
                    | ui.selectable_label(false, format!("{:.0}%", s.mean_diet * 100.0)).clicked()
                    | ui.selectable_label(false, format!("{}", s.limbs)).clicked()
                    | ui.selectable_label(false, format!("{:.0}", s.mean_neurons)).clicked();
                if clicked {
                    link.cmd(Command::Select(Some(s.representative)));
                    cam.follow = true;
                }
                ui.end_row();
            }
        });
        if snap.species.len() > 12 {
            let more = snap.species.len() - 12;
            theme::note(ui, format!("and {more} smaller one{}", if more == 1 { "" } else { "s" }));
        }
    });
}

/// Who's ahead right now, in each way a creature can stand out; click to go and follow it.
fn leaders_list(ui: &mut egui::Ui, snap: &Snapshot, link: &SimLink, cam: &mut OrbitCam) {
    use evolve_sim::snapshot::CreatureView;
    type Measure = fn(&CreatureView) -> Option<f32>;
    // (title, how it's measured, the number shown)
    let records: [(&str, Measure, fn(f32) -> String); 11] = [
        ("Top score", |c| Some(c.score), |v| format!("{v:.1}")),
        ("Oldest", |c| Some(c.age), |v| fmt_time(v as f64)),
        ("Most evolved", |c| Some(c.generation as f32), |v| format!("generation {v:.0}")),
        ("Biggest brain", |c| Some(c.neurons as f32), |v| format!("{v:.0} neurons")),
        // Net progress over its life so far, once it has lived long enough to judge.
        ("Fastest", |c| (c.age > 30.0).then(|| c.distance / c.age), |v| format!("{v:.2} m/s")),
        ("Farthest travelled", |c| Some(c.distance), |v| format!("{v:.0} m")),
        ("Biggest eater", |c| Some(c.food), |v| format!("{v:.0} energy")),
        ("Most children", |c| Some(c.children as f32), |v| format!("{v:.0}")),
        ("Best hunter", |c| Some(c.kills as f32), |v| format!("{v:.0} kills")),
        ("Heaviest", |c| Some(c.mass), |v| format!("{v:.0} kg")),
        ("Best swimmer", |c| (c.in_water > 0.5 && !c.drowning).then_some(c.speed), |v| format!("{v:.2} m/s now")),
    ];
    section(ui, "leaders", "Leaders", |ui| {
        theme::note(ui, "Who's ahead right now. Click one to go and follow it.");
        egui::Grid::new("leaders_grid").num_columns(3).striped(true).show(ui, |ui| {
            for (title, measure, show) in records {
                let best = snap
                    .creatures
                    .iter()
                    .filter_map(|c| measure(c).map(|v| (c, v)))
                    .filter(|(_, v)| *v > 0.0)
                    .max_by(|a, b| a.1.total_cmp(&b.1));
                ui.weak(title);
                match best {
                    Some((c, v)) => {
                        let [r, g, b] = c.color.map(|x| (x.clamp(0.0, 1.0) * 255.0) as u8);
                        let picked = snap.selected.as_ref().is_some_and(|s| s.id == c.id);
                        let mut text = egui::RichText::new(format!("#{}", c.id));
                        // In its own color, but for the one selected: not every color reads on brass.
                        if !picked {
                            text = text.color(egui::Color32::from_rgb(r, g, b));
                        }
                        if ui
                            .selectable_label(picked, text)
                            .on_hover_text("Go and follow it")
                            .clicked()
                        {
                            link.cmd(Command::Select(Some(c.id)));
                            cam.follow = true;
                        }
                        ui.label(show(v));
                    }
                    None => {
                        ui.label("–");
                        ui.label("");
                    }
                }
                ui.end_row();
            }
        });
    });
}

fn worlds_list(ui: &mut egui::Ui, snap: &Snapshot) {
    section(ui, "worlds", format!("Worlds ({})", snap.worlds.len()), |ui| {
        ui.label(
            egui::RichText::new(
                "Background worlds evolve on spare cores; their best genomes migrate into this one's gene pool. Named ones are an experiment's arms, on settings of their own, trading with nobody.",
            )
            .small()
            .weak(),
        );
        egui::Grid::new("worlds_grid").num_columns(6).striped(true).show(ui, |ui| {
            for h in ["", "time", "alive", "max gen", "neurons", "steps/s"] {
                theme::column_title(ui, h);
            }
            ui.end_row();
            for w in &snap.worlds {
                ui.label(match (w.index, w.label.as_str()) {
                    (0, _) => "this".to_string(),
                    (k, "") => format!("#{k}"),
                    (k, arm) => format!("#{k} {arm}"),
                });
                if w.stopped {
                    ui.colored_label(theme::CORAL, "stopped")
                        .on_hover_text("This world's thread stopped with an error; the reason is in the terminal.");
                    ui.end_row();
                    continue;
                }
                ui.label(fmt_time(w.time));
                ui.label(format!("{}", w.population));
                ui.label(format!("{}", w.max_generation));
                ui.label(format!("{:.0}", w.mean_neurons));
                ui.label(format!("{:.0}", w.steps_per_sec));
                ui.end_row();
            }
        });
    });
}

fn zoo_window(
    ctx: &mut egui::Context,
    snap: &Snapshot,
    link: &SimLink,
    st: &mut UiState,
    tools: &mut ToolState,
    pv: &mut ZooPreview,
) {
    if !st.show_zoo {
        return;
    }
    let mut open = true;
    theme::window(ctx, "Zoo", Place::Middle, egui::vec2(1016.0, 800.0))
        .open(&mut open)
        .show(ctx, |ui| {
            theme::note(
                ui,
                format!(
                    "The best creatures of every world, kept from one session to the next. Each world adds its best every {:.0} simulated minutes; a pinned creature is never cleared out.",
                    snap.params.zoo_interval / 60.0
                ),
            )
            .on_hover_text(format!("Kept in {}", snap.zoo_dir));
            // Room for the table and what's told of the one picked beside it.
            let narrow = ui.available_width() < ZOO_COLUMNS.iter().sum::<f32>() + 330.0;
            ui.horizontal_wrapped(|ui| {
                ui.weak("Drop into");
                let label = |t: ZooTarget| match t {
                    ZooTarget::This => "this world".to_string(),
                    ZooTarget::World(k) => format!("background world {k}"),
                    ZooTarget::All => "every world".to_string(),
                };
                egui::ComboBox::from_id_salt("zoo_target")
                    .selected_text(label(st.zoo_target))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut st.zoo_target, ZooTarget::This, label(ZooTarget::This));
                        // Not into an experiment's arms: what they breed must be down to their settings.
                        for w in snap.worlds.iter().skip(1).filter(|w| w.label.is_empty()) {
                            ui.selectable_value(&mut st.zoo_target, ZooTarget::World(w.index), label(ZooTarget::World(w.index)));
                        }
                        ui.selectable_value(&mut st.zoo_target, ZooTarget::All, label(ZooTarget::All));
                    });
                ui.weak("Copies");
                for n in [1u32, 5, 10] {
                    ui.selectable_value(&mut st.zoo_count, n, format!("{n}"))
                        .on_hover_text("Each copy is a slightly mutated variant; they can breed with each other");
                }
                ui.separator();
                ui.weak("Sort by");
                ui.selectable_value(&mut st.zoo_sort_newest, false, "Best");
                ui.selectable_value(&mut st.zoo_sort_newest, true, "Newest");
                ui.separator();
                let unpinned = snap.zoo.iter().filter(|e| !e.pinned).count();
                let gone = unpinned.saturating_sub(st.zoo_keep as usize);
                ui.weak("Keep");
                ui.add(egui::DragValue::new(&mut st.zoo_keep).range(1..=500));
                let tip = if gone == 0 {
                    format!("Nothing to delete: there are {unpinned} unpinned creatures, keeping {}", st.zoo_keep)
                } else {
                    "Cut the zoo down to this many of the most different kinds, the best of each: \
                     the weaker of the two most alike goes, again and again (pinned ones always \
                     stay); asks first"
                        .to_string()
                };
                if ui.add_enabled(gone > 0, egui::Button::new("Compact…")).on_hover_text(&tip).on_disabled_hover_text(&tip).clicked() {
                    st.confirm_compact = true;
                }
            });
            if st.confirm_compact {
                let unpinned = snap.zoo.iter().filter(|e| !e.pinned).count();
                let pinned = snap.zoo.len() - unpinned;
                let gone = unpinned.saturating_sub(st.zoo_keep as usize);
                let text = format!(
                    "{gone} of its {} creatures will go, keeping {} of the most different kinds (the best of each) and the {pinned} pinned. Their genomes go to the zoo's trash folder.",
                    snap.zoo.len(),
                    st.zoo_keep
                );
                if let Some(yes) = confirm(ui.ctx(), "compact zoo", "Compact the zoo?", &text, &format!("Delete {gone}")) {
                    if yes && gone > 0 {
                        link.0.send(Control::ZooKeepBest(st.zoo_keep as usize));
                    }
                    st.confirm_compact = false;
                }
            }
            ui.separator();
            if snap.zoo.is_empty() {
                ui.label("The zoo is empty. Worlds add their best creature periodically, or use Add to zoo in a creature's inspector.");
                return;
            }
            let mut rows: Vec<&ZooMeta> = snap.zoo.iter().collect();
            if st.zoo_sort_newest {
                rows.sort_by(|a, b| b.saved_unix.cmp(&a.saved_unix));
            } else {
                // Scores worked out the old way don't compare with today's; they go last.
                rows.sort_by(|a, b| b.score_version.cmp(&a.score_version).then(b.score.total_cmp(&a.score)));
            }
            if !st.zoo_selected.is_some_and(|id| rows.iter().any(|e| e.id == id)) {
                st.zoo_selected = rows.first().map(|e| e.id);
            }
            let dir = PathBuf::from(&snap.zoo_dir);
            st.sketches.collect();
            let selected = rows.iter().find(|e| Some(e.id) == st.zoo_selected).copied();
            let sel_sketch = selected.and_then(|e| st.sketches.get(&dir, e.id));
            let now = SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            ui.horizontal_top(|ui| {
                ui.vertical(|ui| {
                    ui.set_width(zoo_columns(narrow).map(|c| c.1).sum());
                    zoo_row(ui, narrow, 18.0, false, |k, ui| {
                        let h = ["body (side)", "name", "score", "neurons", "parts", "meat", "", ""][k];
                        theme::column_title(ui, h);
                    });
                    // Only the rows in view are laid out, and only their genomes are read.
                    let most = theme::room_below(ui, 900.0);
                    egui::ScrollArea::vertical().max_height(most).show_rows(ui, ZOO_ROW, rows.len(), |ui, range| {
                        for (i, e) in rows[range.clone()].iter().enumerate() {
                            let sk = st.sketches.get(&dir, e.id);
                            let picked = st.zoo_selected == Some(e.id);
                            let stripe = (range.start + i) % 2 == 1;
                            ui.push_id(e.id, |ui| {
                                zoo_row(ui, narrow, ZOO_ROW, stripe, |k, ui| match k {
                                    0 => {
                                        if draw_sketch(ui, sk.as_deref(), e.color, picked, egui::vec2(84.0, ZOO_ROW))
                                            .on_hover_text("Show this creature")
                                            .clicked()
                                        {
                                            st.zoo_selected = Some(e.id);
                                        }
                                    }
                                    1 => {
                                        let pin = if e.pinned { " (pinned)" } else { "" };
                                        if ui.selectable_label(picked, format!("{}{pin}", e.name)).clicked() {
                                            st.zoo_selected = Some(e.id);
                                        }
                                    }
                                    2 => {
                                        if e.score_version == evolve_sim::zoo::SCORE_VERSION {
                                            ui.label(format!("{:.1}", e.score));
                                        } else {
                                            ui.label(egui::RichText::new(format!("{:.1}*", e.score)).weak())
                                                .on_hover_text("Scored the old way (4 points per child, however little it was given), so it doesn't compare with newer scores");
                                        }
                                    }
                                    3 => {
                                        ui.label(format!("{}", e.neurons));
                                    }
                                    4 => {
                                        ui.label(match &sk {
                                            Some(sk) => format!("{} + {}", sk.trunk, sk.limbs),
                                            None => format!("{}", e.limbs + 1),
                                        })
                                        .on_hover_text("body segments + limb segments");
                                    }
                                    5 => {
                                        ui.label(format!("{:.0}%", e.diet * 100.0));
                                    }
                                    6 => {
                                        if ui.button("Drop").on_hover_text("Drop from the sky at a random spot").clicked() {
                                            link.0.send(Control::ZooDrop {
                                                id: e.id,
                                                target: st.zoo_target,
                                                pos: None,
                                                count: st.zoo_count,
                                            });
                                        }
                                    }
                                    _ => {
                                        if ui.button("Place").on_hover_text("Click the ground in this world to drop it there").clicked() {
                                            tools.zoo_place = Some((e.id, e.name.clone(), st.zoo_count));
                                            tools.tool = Tool::Creature;
                                        }
                                    }
                                });
                            });
                        }
                    });
                });
                ui.separator();
                let most = theme::room_below(ui, 900.0);
                egui::ScrollArea::vertical().id_salt("zoo creature").max_height(most).show(ui, |ui| ui.vertical(|ui| {
                    let Some(e) = selected else {
                        return;
                    };
                    ui.heading(&e.name);
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .button(if e.pinned { "Unpin" } else { "Pin" })
                            .on_hover_text("A pinned creature is never cleared out")
                            .clicked()
                        {
                            link.0.send(Control::ZooPin(e.id, !e.pinned));
                        }
                        if ui
                            .button("Delete")
                            .on_hover_text("Its genome goes to the zoo's trash folder")
                            .clicked()
                        {
                            link.0.send(Control::ZooRemove(e.id));
                        }
                    });
                    match &sel_sketch {
                        Some(sk) => {
                            pv.want = Some((e.id, sk.clone(), e.color));
                            pv.visible = true;
                            // As wide as the window leaves it.
                            let full = egui::vec2(PREVIEW_SIZE[0] as f32, PREVIEW_SIZE[1] as f32);
                            let size = full * (ui.available_width() / full.x).clamp(0.3, 1.0);
                            match pv.texture {
                                Some(tex) => {
                                    let resp = ui
                                        .add(egui::Image::new((tex, size)).sense(egui::Sense::drag()))
                                        .on_hover_text("Drag to turn it");
                                    pv.dragging = resp.dragged();
                                    if resp.dragged() {
                                        pv.yaw += resp.drag_delta().x * 0.012;
                                    }
                                }
                                None => {
                                    ui.allocate_space(size);
                                }
                            }
                            theme::note(ui, "Yellow joints are hinges (one axis, cheap); pink ones are swivels (two axes, like a tentacle).");
                            {
                                let mut row = |k: &str, v: String| theme::fact(ui, k, v);
                                row(
                                    "Body",
                                    format!(
                                        "{} body segment{}, {} limb segments, {:.0} kg",
                                        sk.trunk,
                                        if sk.trunk == 1 { "" } else { "s" },
                                        sk.limbs,
                                        e.mass
                                    ),
                                );
                                row("Joints", format!("{} hinges, {} swivels", sk.hinges, sk.swivels));
                                row("Brain", format!("{} neurons", e.neurons));
                                row("Diet", format!("{:.0}% meat", e.diet * 100.0));
                                row("Score", format!("{:.1}, generation {}", e.score, e.generation));
                                row("From", format!("{}, saved {}", e.source, ago(now.saturating_sub(e.saved_unix))));
                            }
                        }
                        None => {
                            ui.label("Reading its genome…");
                        }
                    }
                }));
            });
        });
    st.show_zoo = open;
}

/// A side view of a body plan (forward to the right), fitted into a small box.
fn draw_sketch(ui: &mut egui::Ui, sk: Option<&Sketch>, color: [f32; 3], selected: bool, size: egui::Vec2) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let painter = ui.painter_at(rect);
    let bg = if selected {
        ui.visuals().selection.bg_fill
    } else {
        ui.visuals().extreme_bg_color
    };
    painter.rect_filled(rect, 3.0, bg);
    let Some(sk) = sk else {
        return resp;
    };
    enum Mark {
        Hull(Vec<Vec2>, bool),
        Stick(Vec2, Vec2, f32),
    }
    let mut marks = Vec::new();
    let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
    let mut grow = |p: Vec2, r: f32| {
        lo = lo.min(p - Vec2::splat(r));
        hi = hi.max(p + Vec2::splat(r));
    };
    for p in &sk.parts {
        let rot = Quat::from_array(p.rot);
        let at = Vec3::from_array(p.pos);
        match p.shape {
            evolve_sim::body::PartShape::Box { half } => {
                let h = Vec3::from_array(half);
                let mut pts = Vec::with_capacity(8);
                for c in 0..8 {
                    let s = Vec3::new(
                        if c & 1 == 0 { -1.0 } else { 1.0 },
                        if c & 2 == 0 { -1.0 } else { 1.0 },
                        if c & 4 == 0 { -1.0 } else { 1.0 },
                    );
                    let w = at + rot * (h * s);
                    let q = Vec2::new(w.x, w.y);
                    grow(q, 0.0);
                    pts.push(q);
                }
                marks.push(Mark::Hull(hull(pts), p.trunk));
            }
            evolve_sim::body::PartShape::Capsule { half_height, radius } => {
                let a = at + rot * Vec3::new(0.0, -half_height, 0.0);
                let b = at + rot * Vec3::new(0.0, half_height, 0.0);
                let (a, b) = (Vec2::new(a.x, a.y), Vec2::new(b.x, b.y));
                grow(a, radius);
                grow(b, radius);
                marks.push(Mark::Stick(a, b, radius));
            }
        }
    }
    let span = (hi - lo).max(Vec2::splat(1e-3));
    let inner = rect.shrink(4.0);
    let scale = (inner.width() / span.x).min(inner.height() / span.y);
    let mid = (lo + hi) * 0.5;
    let to_screen = |p: Vec2| inner.center() + egui::vec2((p.x - mid.x) * scale, (mid.y - p.y) * scale);
    let shade = |k: f32| {
        let [r, g, b] = color.map(|v| (v * k).clamp(0.0, 1.0));
        egui::Color32::from_rgb((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8)
    };
    // Limbs behind, body in front.
    for trunk_pass in [false, true] {
        for m in &marks {
            match m {
                Mark::Stick(a, b, r) if !trunk_pass => {
                    painter.line_segment([to_screen(*a), to_screen(*b)], egui::Stroke::new((r * 2.0 * scale).max(1.0), shade(0.75)));
                }
                Mark::Hull(pts, trunk) if *trunk == trunk_pass => {
                    let pts: Vec<egui::Pos2> = pts.iter().map(|p| to_screen(*p)).collect();
                    let fill = if *trunk { shade(1.0) } else { shade(0.75) };
                    painter.add(egui::Shape::convex_polygon(pts, fill, egui::Stroke::NONE));
                }
                _ => {}
            }
        }
    }
    for &(pos, swivel) in &sk.joints {
        let c = if swivel {
            egui::Color32::from_rgb(240, 90, 230)
        } else {
            egui::Color32::from_rgb(255, 215, 50)
        };
        painter.circle_filled(to_screen(Vec2::new(pos[0], pos[1])), 1.6, c);
    }
    resp
}

/// Convex hull, counterclockwise (monotone chain).
fn hull(mut pts: Vec<Vec2>) -> Vec<Vec2> {
    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    let cross = |o: Vec2, a: Vec2, b: Vec2| (a - o).perp_dot(b - o);
    let mut out: Vec<Vec2> = Vec::with_capacity(pts.len() * 2);
    for pass in 0..2 {
        let start = out.len();
        let iter: Box<dyn Iterator<Item = &Vec2>> = if pass == 0 { Box::new(pts.iter()) } else { Box::new(pts.iter().rev()) };
        for &p in iter {
            while out.len() >= start + 2 && cross(out[out.len() - 2], out[out.len() - 1], p) <= 0.0 {
                out.pop();
            }
            out.push(p);
        }
        out.pop();
    }
    out
}

/// Starts or stops recording the window (with whatever panels are open) to a video file.
fn record_button(ui: &mut egui::Ui, rec: &mut crate::recording::Recorder) {
    let red = theme::CORAL;
    // The mark is drawn (the font has no circle or square): a red dot to start, a white square
    // on red to stop.
    let (button, recording) = match rec.elapsed() {
        Some(t) => {
            let secs = t.as_secs();
            let text = egui::RichText::new(format!("     Stop {}:{:02}", secs / 60, secs % 60)).color(egui::Color32::WHITE);
            (egui::Button::new(text).fill(egui::Color32::from_rgb(190, 30, 30)), true)
        }
        None => (egui::Button::new(egui::RichText::new("     Record").color(red)), false),
    };
    let resp = ui.add(button).on_hover_text("Record the window to a video in ~/Videos, panels and all, with its sound even while that's muted here (R or F10)");
    let at = resp.rect.left_center() + egui::vec2(12.0, 0.0);
    if recording {
        ui.painter().rect_filled(egui::Rect::from_center_size(at, egui::vec2(9.0, 9.0)), 1.0, egui::Color32::WHITE);
    } else {
        ui.painter().circle_filled(at, 5.0, red);
    }
    if resp.clicked() {
        rec.toggle = true;
    }
}

fn sound_controls(ui: &mut egui::Ui, sound: &mut SoundSettings) {
    if let Some(e) = &sound.error {
        ui.label(egui::RichText::new("No sound").weak()).on_hover_text(e.as_str());
        return;
    }
    ui.spacing_mut().slider_width = if ui.ctx().content_rect().width() < 900.0 { 40.0 } else { 70.0 };
    ui.add(egui::Slider::new(&mut sound.volume, 0.0..=1.0).show_value(false))
        .on_hover_text("Volume");
    ui.toggle_value(&mut sound.muted, "Mute").on_hover_text("Turn the sound off (M)");
}

/// The world's clock over the director's view, which hides the toolbar that has it otherwise, with
/// the paused badge under it while the world is paused.
fn world_clock(ctx: &mut egui::Context, snap: &Snapshot) {
    let top = 10.0;
    if snap.paused {
        paused_badge(ctx, theme::below_clock(ctx) - 2.0);
    }
    let time = snap.weather.time_of_day.rem_euclid(1.0);
    // In the middle, or at the right where the director's bar reaches the middle.
    let (at, x) = if theme::narrow(ctx) { (egui::Align2::RIGHT_TOP, -12.0) } else { (egui::Align2::CENTER_TOP, 0.0) };
    egui::Area::new(egui::Id::new("clock"))
        .anchor(at, [x, top])
        .interactable(false)
        .show(ctx, |ui| {
            theme::overlay_frame().show(ui, |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    theme::clock_row(ui, time, snap.day);
                });
            });
        });
}

/// A reminder at the top of the screen while the world is paused (the director hides the
/// toolbar, so nothing else would say why nothing moves).
fn paused_badge(ctx: &mut egui::Context, top: f32) {
    // In the middle of what the panels leave of the picture.
    let free = ctx.available_rect();
    let text = if free.width() < 230.0 { "⏸ Paused" } else { "⏸ Paused: Space to run" };
    egui::Area::new(egui::Id::new("paused_badge"))
        // Under the windows: over one it would hide its title for as long as the world is paused.
        .order(egui::Order::Background)
        .pivot(egui::Align2::CENTER_TOP)
        .fixed_pos(egui::pos2(free.center().x, top))
        .interactable(false)
        .show(ctx, |ui| {
            theme::overlay_frame().show(ui, |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                ui.label(egui::RichText::new(text).size(16.0).color(theme::BRASS));
            });
        });
}

/// While the director runs: what it's showing, and how to take over. With the panels up it stays
/// clear of them, and leaves to the toolbar what the toolbar has.
fn director_overlay(
    ctx: &mut egui::Context,
    director: &mut Director,
    sound: &mut SoundSettings,
    rec: &mut crate::recording::Recorder,
    now: f64,
) {
    let free = ctx.available_rect();
    egui::Area::new(egui::Id::new("director_hint")).fixed_pos(free.min + egui::vec2(12.0, 10.0)).show(ctx, |ui| {
        theme::overlay_frame().show(ui, |ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Director").size(16.0).color(theme::BRIGHT));
                if !director.panels && ui.button("Stop").on_hover_text("Take the camera back (C)").clicked() {
                    director.toggle();
                }
                ui.checkbox(&mut director.panels, "Panels")
                    .on_hover_text("Keep the toolbar and the panels on screen while the director runs");
                if !director.panels {
                    record_button(ui, rec);
                    sound_controls(ui, sound);
                }
            });
            if !director.panels {
                ui.label(
                    egui::RichText::new("Press C or move the camera to take over, R to record.").small().color(theme::DIM),
                );
            }
        });
    });
    let Some(c) = &director.caption else {
        return;
    };
    // Fade in, hold, fade out.
    let alpha = ((now - c.started) / 0.8).min((c.until - now) / 1.2).clamp(0.0, 1.0) as f32;
    if alpha <= 0.0 {
        return;
    }
    // A film's caption: low at the left, off the creature in the middle, with a brass edge.
    egui::Area::new(egui::Id::new("director_caption"))
        .pivot(egui::Align2::LEFT_BOTTOM)
        .fixed_pos(free.left_bottom() + egui::vec2(28.0, -28.0))
        .interactable(false)
        .show(ctx, |ui| {
            ui.set_opacity(alpha);
            let frame = theme::overlay_frame().inner_margin(egui::Margin { left: 24, right: 20, top: 10, bottom: 12 });
            let shown = frame.show(ui, |ui| {
                // Laid out here to wrap clear of the panels: an area would wrap it to its own idea.
                let width = (free.width() - 100.0).max(200.0);
                for (text, size, color) in [(&c.title, 28.0, theme::BRIGHT), (&c.detail, 16.0, theme::TEXT)] {
                    let galley = ui.painter().layout(text.to_string(), egui::FontId::proportional(size), color, width);
                    ui.add(egui::Label::new(galley).extend());
                }
            });
            let r = shown.response.rect;
            let edge = egui::Rect::from_min_max(r.min + egui::vec2(11.0, 14.0), egui::pos2(r.left() + 14.0, r.bottom() - 14.0));
            ui.painter().rect_filled(edge, 1.5, theme::BRASS);
        });
}

/// Diagram labels: joint channels by limb and segment, everything else by name.
pub(crate) fn short_input(k: usize) -> String {
    if k >= evolve_sim::brain::input::JOINTS {
        format!("{} angle", evolve_sim::brain::motor_short_label(k - evolve_sim::brain::input::JOINTS))
    } else {
        input_label(k)
    }
}

pub(crate) fn short_output(k: usize) -> String {
    if k < evolve_sim::brain::output::EAT {
        format!("move {}", evolve_sim::brain::motor_short_label(k))
    } else {
        output_label(k)
    }
}

/// Orange for positive, blue for negative, grey near zero.
fn signal_color(v: f32, alpha: u8) -> egui::Color32 {
    let v = v.clamp(-1.0, 1.0);
    let grey = [90.0, 90.0, 96.0];
    let to = if v >= 0.0 { [255.0, 150.0, 40.0] } else { [60.0, 140.0, 255.0] };
    let t = v.abs();
    let c = |k: usize| (grey[k] + (to[k] - grey[k]) * t) as u8;
    egui::Color32::from_rgba_unmultiplied(c(0), c(1), c(2), alpha)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BrainTab {
    /// The wiring as a diagram.
    Network,
    /// The same wiring as tissue: neurons, dendrites and synapses, with spikes.
    Neural,
    /// Every neuron in a brain you can turn, with the strongest connections.
    ThreeD,
}

impl BrainTab {
    /// The most neurons and connections this picture draws smoothly, for a brain of `neurons`.
    fn most(self, neurons: usize) -> (usize, usize) {
        match self {
            BrainTab::Network => (neurons, 10_000),
            // Tissue grows a dendrite tree for every neuron and an axon for every connection, and
            // grows them again whenever learning changes which connections are the strongest.
            BrainTab::Neural => (neurons.min(300), 2_000),
            BrainTab::ThreeD => (neurons, 100_000),
        }
    }
}

/// The brain view's state, kept while the app runs.
struct BrainView {
    tab: BrainTab,
    /// How much of the brain each picture shows (by tab), as its sliders set it; usize::MAX
    /// neurons is all of them, whatever the brain.
    limits: [SketchLimits; 3],
    neural: crate::neural_view::NeuralView,
    solid: crate::brain3d::Brain3d,
    /// What the runner was last asked to sketch (None: nothing, the view is closed).
    asked: Option<SketchLimits>,
}

impl Default for BrainView {
    fn default() -> Self {
        Self {
            tab: BrainTab::Network,
            limits: [
                SketchLimits::default(),
                SketchLimits::default(),
                // More turn to a grey haze, the colors of one showing through another.
                SketchLimits { neurons: usize::MAX, connections: 4_000 },
            ],
            neural: Default::default(),
            solid: Default::default(),
            asked: None,
        }
    }
}

impl BrainView {
    /// What the picture on show wants sketched of `c`'s brain.
    fn wants(&self, c: &CreatureDetail) -> SketchLimits {
        let (neurons, connections) = self.tab.most(c.neurons);
        let l = self.limits[self.tab as usize];
        SketchLimits { neurons: l.neurons.min(neurons), connections: l.connections.min(connections) }
    }

    /// Asks the runner to sketch to `limits` (None: not at all), unless that's what it was last
    /// asked.
    fn ask(&mut self, link: &SimLink, limits: Option<SketchLimits>) {
        if limits != self.asked {
            link.0.send(Control::BrainView(limits));
            self.asked = limits;
        }
    }
}

/// The creature's brain, as a live diagram (senses on the left, the hidden neurons that matter
/// most in a ring, actions on the right, and the strongest connections between them), as living
/// tissue (see `neural_view`), or whole in 3D (see `brain3d`). Sliders set how many neurons and
/// connections each picture shows.
fn brain_window(ctx: &mut egui::Context, c: &CreatureDetail, open: &mut bool, view: &mut BrainView, now: f64) {
    use crate::brain3d::count;
    use evolve_sim::wiring::Node;
    theme::window(ctx, format!("Brain of #{}", c.id), Place::Brain, egui::vec2(600.0, f32::INFINITY))
        .id(theme::window_id(ctx, "brain_view"))
        .open(open)
        .resizable(true)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut view.tab, BrainTab::Network, "Network")
                    .on_hover_text("The wiring as a diagram");
                ui.selectable_value(&mut view.tab, BrainTab::Neural, "Neural")
                    .on_hover_text("The same wiring as living tissue, firing");
                ui.selectable_value(&mut view.tab, BrainTab::ThreeD, "3D")
                    .on_hover_text("Every neuron it has, in a brain you can turn, with its strongest connections");
            });
            let tab = view.tab;
            let (most_neurons, most_links) = tab.most(c.neurons);
            let limits = &mut view.limits[tab as usize];
            ui.horizontal(|ui| {
                if tab != BrainTab::ThreeD {
                    let mut n = limits.neurons.clamp(1, most_neurons.max(1));
                    if ui
                        .add(egui::Slider::new(&mut n, 1..=most_neurons.max(1)).logarithmic(true).text("Neurons"))
                        .on_hover_text("How many of its hidden neurons to show: those most strongly tied to its senses and actions first")
                        .changed()
                    {
                        // All the way up is all of them, in a bigger brain too.
                        limits.neurons = if n >= most_neurons { usize::MAX } else { n };
                    }
                }
                ui.add(egui::Slider::new(&mut limits.connections, 1..=most_links).logarithmic(true).text("Connections"))
                    .on_hover_text("How many connections to show, the strongest first: shared among senses into neurons, neurons into neurons, and neurons into actions by how many of each there are among the neurons shown");
            });
            let w = &*c.wiring;
            if w.creature != c.id || w.inputs.is_empty() {
                ui.label("Reading its wiring…");
                return;
            }
            if tab == BrainTab::ThreeD {
                ui.label(
                    egui::RichText::new(format!(
                        "{} neurons, {} connections; showing {}. Every neuron it has, glowing as it works, with its senses on the disc behind and its actions on the disc in front, and its strongest connections: orange excites, blue inhibits, fainter is weaker. Drag to turn it, scroll to zoom.",
                        count(w.total_hidden),
                        count(c.synapses),
                        count(w.edges.len())
                    ))
                    .small()
                    .weak(),
                );
                let size = ui.available_size().max(egui::vec2(460.0, 360.0));
                let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
                view.solid.show(ui, rect, &resp, c, now);
                return;
            }
            if tab == BrainTab::Neural {
                ui.label(
                    egui::RichText::new(format!(
                        "{} of its {} neurons and the strongest {} of {} connections, as tissue. Senses on the left, hidden neurons in the middle, motor neurons on the right. Each neuron fires as fast as it is active; spikes run down axons to synapses, warm ones exciting and cool ones inhibiting the next neuron. Hover a cell body for its name and value.",
                        count(w.hidden.len()),
                        count(w.total_hidden),
                        count(w.edges.len()),
                        count(c.synapses)
                    ))
                    .small()
                    .weak(),
                );
                let rows = w.inputs.len().max(w.outputs.len()) as f32;
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let width = ui.available_width().max(460.0);
                    let height = (rows * 14.0 + 28.0).max(ui.available_height()).max(360.0);
                    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
                    view.neural.show(ui, rect, &resp, c, now);
                });
                return;
            }
            ui.label(
                egui::RichText::new(format!(
                    "{} of its {} neurons and the strongest {} of {} connections. Orange excites, blue inhibits; brighter lines carry more signal right now. Hover for names and values.",
                    count(w.hidden.len()),
                    count(w.total_hidden),
                    count(w.edges.len()),
                    count(c.synapses)
                ))
                .small()
                .weak(),
            );
            let rows = w.inputs.len().max(w.outputs.len()) as f32;
            egui::ScrollArea::vertical().show(ui, |ui| {
                let width = ui.available_width().max(460.0);
                let height = (rows * 14.0 + 20.0).max(ui.available_height()).max(360.0);
                let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
                let painter = ui.painter_at(rect);
                let label_w = 124.0;
                let x_in = rect.left() + label_w;
                let x_out = rect.right() - label_w;
                let row_y = |i: usize, n: usize| rect.top() + 10.0 + (rect.height() - 20.0) * (i as f32 + 0.5) / n.max(1) as f32;
                let center = egui::pos2((x_in + x_out) * 0.5, rect.center().y);
                let radius = ((x_out - x_in) * 0.5 - 40.0).min(rect.height() * 0.42).max(40.0);
                let mut at: HashMap<Node, (egui::Pos2, f32)> = HashMap::new();
                for (i, &k) in w.inputs.iter().enumerate() {
                    at.insert(Node::Input(k), (egui::pos2(x_in, row_y(i, w.inputs.len())), c.inputs.get(k).copied().unwrap_or(0.0)));
                }
                for (i, &k) in w.outputs.iter().enumerate() {
                    at.insert(Node::Output(k), (egui::pos2(x_out, row_y(i, w.outputs.len())), c.outputs.get(k).copied().unwrap_or(0.0)));
                }
                let n = w.hidden.len().max(1) as f32;
                for (i, &k) in w.hidden.iter().enumerate() {
                    let a = -std::f32::consts::FRAC_PI_2 + i as f32 / n * std::f32::consts::TAU;
                    let p = center + egui::vec2(a.cos(), a.sin()) * radius;
                    at.insert(Node::Hidden(k), (p, c.hidden.get(k).copied().unwrap_or(0.0)));
                }
                // Smaller as the ring fills, down to dots for thousands.
                let hidden_r = (std::f32::consts::TAU * radius / n * 0.35).clamp(1.5, 6.0);
                // Weights are scaled per kind of link, so each layer's strongest reads as strong.
                let kind = |e: &evolve_sim::wiring::Edge| match (e.from, e.to) {
                    (Node::Input(_), _) => 0,
                    (_, Node::Output(_)) => 2,
                    _ => 1,
                };
                let mut max = [1e-6f32; 3];
                for e in &w.edges {
                    let k = kind(e);
                    max[k] = max[k].max(e.weight.abs());
                }
                // The lines go into one mesh: thousands of curves drawn one by one by egui would
                // take most of a frame. Fewer points to a curve when there are many.
                let mut lines = crate::brain3d::Lines::new(egui::Mesh::default(), ui.ctx().pixels_per_point(), true);
                let steps = if w.edges.len() > 2000 { 4 } else { 10 };
                let mut curve = Vec::with_capacity(steps + 1);
                for e in &w.edges {
                    let (Some(&(a, va)), Some(&(b, _))) = (at.get(&e.from), at.get(&e.to)) else {
                        continue;
                    };
                    let strength = e.weight.abs() / max[kind(e)];
                    let flow = va.abs().min(1.0);
                    let alpha = (25.0 + 210.0 * strength * (0.2 + 0.8 * flow)) as u8;
                    let color = signal_color(e.weight.signum(), alpha);
                    let width = 0.4 + 2.4 * strength;
                    if kind(e) == 1 {
                        if a == b {
                            // A neuron feeding itself: a small loop outside the ring.
                            let out = (a - center).normalized() * 9.0;
                            painter.circle_stroke(a + out, 6.0, egui::Stroke::new(width, color));
                        } else {
                            let ctrl = a + (b - a) * 0.5 + (center - (a + (b - a) * 0.5)) * 0.55;
                            curve.clear();
                            curve.extend((0..=steps).map(|i| {
                                let t = i as f32 / steps as f32;
                                let u = 1.0 - t;
                                let p = a.to_vec2() * (u * u) + ctrl.to_vec2() * (2.0 * u * t) + b.to_vec2() * (t * t);
                                (p.to_pos2(), color)
                            }));
                            lines.path(&curve, width);
                        }
                    } else {
                        lines.path(&[(a, color), (b, color)], width);
                    }
                }
                painter.add(egui::Shape::mesh(lines.mesh));
                let font = egui::FontId::proportional(12.0);
                let text = ui.visuals().text_color();
                for (&node, &(p, v)) in &at {
                    let r = if matches!(node, Node::Hidden(_)) { hidden_r } else { 4.0 };
                    let rim = if r >= 3.0 { egui::Stroke::new(0.8, egui::Color32::from_gray(30)) } else { egui::Stroke::NONE };
                    painter.circle(p, r, signal_color(v, 255), rim);
                    match node {
                        Node::Input(k) => {
                            painter.text(p - egui::vec2(8.0, 0.0), egui::Align2::RIGHT_CENTER, short_input(k), font.clone(), text);
                        }
                        Node::Output(k) => {
                            painter.text(p + egui::vec2(8.0, 0.0), egui::Align2::LEFT_CENTER, short_output(k), font.clone(), text);
                        }
                        Node::Hidden(_) => {}
                    }
                }
                if let Some(pointer) = resp.hover_pos()
                    && let Some((node, (p, v))) = at
                        .iter()
                        .map(|(n, x)| (*n, *x))
                        .min_by(|a, b| a.1.0.distance(pointer).total_cmp(&b.1.0.distance(pointer)))
                    && p.distance(pointer) < 10.0
                {
                    let name = match node {
                        Node::Input(k) => input_label(k),
                        Node::Output(k) => output_label(k),
                        Node::Hidden(k) => format!("neuron {k}"),
                    };
                    let links = w.edges.iter().filter(|e| e.from == node || e.to == node).count();
                    resp.on_hover_text_at_pointer(format!("{name}: {v:+.2}\n{links} connections shown"));
                }
            });
        });
}

#[cfg(test)]
#[path = "ui_pictures.rs"]
mod pictures;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_told_how_the_world_saves_itself() {
        let before = |secs| SystemTime::now().checked_sub(std::time::Duration::from_secs(secs));
        let a = autosave::Status { on: true, last: before(725), next: Some(Next::Day(5)), pause: 583.0, bytes: Some(3_500_000_000), trouble: None };
        let text = |a: &autosave::Status| autosave_text(a, None).0;
        assert_eq!(text(&a), "This world last saved itself 12 min ago, and will again when day 5 begins.");
        assert_eq!(text(&autosave::Status { last: None, ..a.clone() }), "This world saves itself when day 5 begins.");
        assert_eq!(text(&autosave::Status { last: None, next: Some(Next::In(300.0)), ..a.clone() }), "This world saves itself in about 5 min.");
        assert_eq!(text(&autosave::Status { next: None, ..a.clone() }), "This world last saved itself 12 min ago, and hasn't moved on since.");
        let trouble = autosave::Status { trouble: Some("Not autosaving: the disk has only 18 GB free. evolve leaves 20 GB free".into()), ..a.clone() };
        let (said, coral) = autosave_text(&trouble, None);
        assert!(coral && said == "Not autosaving: the disk has only 18 GB free. evolve leaves 20 GB free. This world last saved itself 12 min ago.", "{said}");
        assert_eq!(autosave_text(&a, Some("Off.")), ("Off.".to_string(), false));
        assert_eq!(text(&Default::default()), "This world doesn't save itself.");
        assert!(autosave_note(&a).contains("This one takes 3.5 GB: to spare the disk it's saved every 10 minutes at most,"), "{}", autosave_note(&a));
        assert!(autosave_note(&autosave::Status { pause: 60.0, ..a.clone() }).contains("saved every minute at most"));
        assert!(autosave_note(&Default::default()).starts_with("Whenever a day begins in it"));

        // Before the world goes: when it last saved itself, unless somebody saved it since.
        let mut snap = Snapshot::default();
        let mut news = News::default();
        assert_eq!(kept_text(&snap, &news, 3000.0), "It hasn't been saved.");
        snap.autosave = a;
        assert_eq!(kept_text(&snap, &news, 3000.0), "It hasn't been saved. It last saved itself 12 min ago.");
        news.follow(&["Saved /s/quicksave.evo (3571.5 MB; the world waited 2.1 s, writing took 12.4 s more)".to_string()], 2900.0);
        assert_eq!(kept_text(&snap, &news, 3000.0), "It was last saved 100 s ago, as quicksave.");

        let last = LastWorld { path: "/s/rescued.evo".into(), at: before(1510).unwrap(), bytes: 3_600_000_000 };
        assert_eq!(
            last_world_text(&snap, &news, &last, 2910.0),
            "evolve ended without being closed. Your world from 25 min ago (3.6 GB) is kept as \"rescued\", under Save / Load."
        );
        assert!(last_world_text(&snap, &news, &last, 3100.0).ends_with("The one on screen will be replaced. It was last saved 3 min ago, as quicksave."));
    }

    #[test]
    fn closing_twice_loses_nothing_unread() {
        use Quitting::*;
        let close = |so_far, read| on_closing(so_far, false, read);
        assert_eq!(close(None, false), Asked);
        assert_eq!(close(Some(Asked), false), Asked, "a double click, or in a window nobody sees");
        assert_eq!(close(Some(Asked), true), Now);
        assert_eq!(close(Some(WhenSaved), true), WhenSaved, "the save may yet fail");
        for so_far in [None, Some(Asked), Some(WhenSaved)] {
            assert_eq!(on_closing(so_far, true, false), Now, "nothing to lose");
        }
    }

    #[test]
    fn a_line_hidden_lets_the_history_fit_the_others() {
        // 30,000 plants over a hundred creatures.
        let h: Vec<Sample> =
            (0..50).map(|i| Sample { time: i as f32 * 60.0, population: 100 + i, plants: 30_000, meat: 20, species: 9, ..Default::default() }).collect();
        let (ctx, mut lines, mut at) = (egui::Context::default(), HistoryLines::default(), 0.0);
        let mut frame = |events: Vec<egui::Event>| {
            at += 0.1;
            let screen = Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 300.0)));
            let input = egui::RawInput { screen_rect: screen, time: Some(at), events, ..Default::default() };
            let (mut top, mut names) = (0.0, HashMap::new());
            let out = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| top = history_plot(ui, &h, PlotKind::Population, &mut lines).max()[1]);
            });
            for s in &out.shapes {
                if let egui::Shape::Text(t) = &s.shape {
                    names.insert(t.galley.text().to_string(), t.visual_bounding_rect().center());
                }
            }
            (top, names)
        };
        use egui::Event::{PointerButton, PointerMoved};
        let button = |pos, pressed| PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        frame(vec![]);
        let (all, names) = frame(vec![]);
        assert!(all > 2900.0, "{all}");
        let press = |from, to| [vec![PointerMoved(from)], vec![button(from, true)], vec![PointerMoved(to)], vec![button(to, false)], vec![]];
        let mut act = |from, to| press(from, to).map(&mut frame).last().unwrap().0;
        let plants = names["plants / 10"];
        let few = act(plants, plants);
        assert!((149.0..200.0).contains(&few), "the creatures fill it: {few}");
        assert!(act(plants, plants) > 2900.0, "back again");
        // A graph dragged out of the way fits the lines again too.
        let dragged = act(egui::pos2(200.0, 150.0), egui::pos2(230.0, 190.0));
        assert!((dragged - all).abs() > 100.0, "{dragged}");
        let few = act(plants, plants);
        assert!((149.0..200.0).contains(&few), "{few}");
        // With every line hidden there's still a graph, and the names to bring them back with.
        for name in ["creatures", "meat", "species"] {
            assert!(act(names[name], names[name]).is_finite());
        }
        assert!(act(names["creatures"], names["creatures"]) > 149.0);
    }

    #[test]
    fn a_question_keeps_the_keys_from_the_world() {
        let ctx = egui::Context::default();
        let keys = ButtonInput::default();
        let frame = |asking: bool| {
            let _ = ctx.run(Default::default(), |ctx| {
                if asking {
                    confirm(ctx, "a question", "Load it?", "", "Load");
                }
            });
            KeysInUse::of(&ctx)
        };
        assert!(frame(false).free(&keys));
        // (Drawn twice: egui knows a question for what it is from the frame before.)
        frame(true);
        let asked = frame(true);
        assert!(asked.asking && asked.dismissable && !asked.free(&keys) && asked.unmixed(&keys), "{asked:?}");
        frame(false);
        assert!(frame(false).free(&keys));
    }

    #[test]
    fn following_ends_with_the_one_followed() {
        let (mut st, mut cam, mut snap) = (UiState::default(), OrbitCam::default(), Snapshot::default());
        cam.follow = true;
        // Just clicked: the world takes a moment to tell who it is, or several with nothing heard.
        for t in 0..10 {
            mind_the_selected(&snap, &mut st, &mut cam, false, 10.0 + t as f64);
        }
        assert!(cam.follow);
        // It's been heard from again and again and nobody came: this doesn't lie in wait for the
        // next one clicked.
        let later = [snap.clone(), snap.clone()];
        for t in 0..10 {
            mind_the_selected(&later[t % 2], &mut st, &mut cam, false, 20.0 + 0.1 * t as f64);
        }
        assert!(!cam.follow);
        // One that dies is let go of at once, and not one from the world before.
        for (epoch, told) in [(0, "#7 is no more"), (1, "")] {
            cam.follow = true;
            st.news = News::default();
            (st.was_selected, st.follow_lost) = ((Some(7), 0), None);
            snap.world_epoch = epoch;
            mind_the_selected(&snap, &mut st, &mut cam, false, 20.0 + epoch as f64);
            assert!(!cam.follow);
            assert_eq!(st.news.latest(), told);
        }
    }

    #[test]
    fn the_pace_is_explained() {
        let mut snap = Snapshot { speed: 8.0, steps_per_sec: 120.0, paused: false, ..Default::default() };
        let names = evolve_sim::sim::PHASE_NAMES;
        snap.perf.phases[1] = 4.0;
        snap.perf.phases[2] = 70.0;
        let text = what_takes_the_time(&snap);
        assert!(text.starts_with("8× is asked for"), "{text}");
        assert!(text.contains(&format!("{} 70.0 ms, {} 4.0 ms", names[2].trim(), names[1].trim())), "the longest first: {text}");
        snap.steps_per_sec = 479.0;
        assert!(what_takes_the_time(&snap).starts_with("It keeps up"));
    }
}
