//! "While you were away": what the world did while nobody was at it. Left alone or behind other
//! windows it goes on for hours, and its news is only ever the last few things. So how things stood
//! is noted as somebody works the window (a few numbers, never the world itself), and when they
//! come back the two are compared, in a card that says in some lines what became of it. Each line
//! is a way in: to the creature, or to the graph.

use bevy::input::keyboard::KeyboardInput;
use bevy::input::mouse::{MouseButtonInput, MouseWheel};
use bevy::prelude::*;
use bevy_egui::egui;
use egui::collapsing_header::CollapsingState;
use evolve_sim::params::ParamRef;
use evolve_sim::snapshot::Snapshot;
use evolve_sim::species::{MANY, SpeciesInfo};
use evolve_sim::stats::{Best, Records, Stats};
use evolve_sim::weather::day_number;
use evolve_sim::{Command, SimParams, record};

use crate::camera::OrbitCam;
use crate::director::{Director, eater};
use crate::reports::Reports;
use crate::theme::{self, Place};
use crate::{Shown, SimLink, Snap};

pub struct AwayPlugin;

impl Plugin for AwayPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, watch);
    }
}

/// How long somebody must have been away for it to be worth a card, s by the clock, and how far
/// the world must have gone on meanwhile, s of its own.
const AWAY: i64 = 30 * 60;
const GONE_ON: f64 = 5.0 * 60.0;
/// How often, at most, it's noted how things stand, s.
const NOTE_EVERY: i64 = 10;
/// A card this new isn't made again when the mouse moves, s: it's being read.
const NEW: i64 = 5 * 60;
/// The window is in sight after this many frames in a row as quick as this (s): one odd frame of a
/// hidden window can look like one that's seen.
const STEADY: u32 = 3;
const QUICK: f32 = 0.6;

/// How things stood when somebody was last here.
#[derive(Clone)]
struct Mark {
    /// Unix time: a clock that goes on while the computer sleeps.
    wall: i64,
    epoch: u64,
    time: f64,
    alive: usize,
    /// The fewest and the most alive at once since, and when that was, in the world's time.
    low: (usize, f64),
    high: (usize, f64),
    stats: Stats,
    species: Vec<SpeciesInfo>,
    records: Records,
    params: SimParams,
}

impl Mark {
    fn of(snap: &Snapshot, wall: i64) -> Self {
        let alive = snap.creatures.len();
        Self {
            wall,
            epoch: snap.world_epoch,
            time: snap.time,
            alive,
            low: (alive, snap.time),
            high: (alive, snap.time),
            stats: snap.stats.clone(),
            species: snap.species.clone(),
            records: snap.records,
            params: snap.params.clone(),
        }
    }

    fn count(&mut self, alive: usize, time: f64) {
        if alive < self.low.0 {
            self.low = (alive, time);
        }
        if alive > self.high.0 {
            self.high = (alive, time);
        }
    }
}

/// What there is to go by in a frame.
pub struct Look<'a> {
    pub snap: &'a Snapshot,
    pub wall: i64,
    /// Whether the window is in sight, as far as can be told, and how long this frame took, s.
    pub shown: bool,
    pub frame: f32,
    /// The mouse was moved over the window, or a key pressed.
    pub touched: bool,
    /// The director is on: somebody may be watching without touching anything.
    pub directed: bool,
}

#[derive(Clone, Default)]
pub struct Away {
    mark: Option<Mark>,
    /// Touched since the mark was made.
    touched: bool,
    /// Out of sight, and not surely back yet.
    hidden: bool,
    steady: u32,
    card: Option<Card>,
    /// To try the card out: every world seems to have been left this long ago (s) when it's first
    /// seen, and needn't have gone on for long.
    pretend: Option<i64>,
}

impl Away {
    /// `EVOLVE_AWAY=190`: as if left 190 minutes ago.
    fn from_env() -> Self {
        let minutes = std::env::var("EVOLVE_AWAY").ok().and_then(|v| v.parse::<i64>().ok());
        Self { pretend: minutes.map(|m| m * 60), ..Self::default() }
    }

    /// Takes in a frame: notes how things stand while somebody is here, and makes the card when
    /// they come back.
    pub fn look(&mut self, now: Look) {
        let Look { snap, wall, .. } = now;
        let Some(mark) = self.mark.as_mut().filter(|m| m.epoch == snap.world_epoch) else {
            // Another world: nothing is known of it from before.
            self.card = None;
            self.touched = false;
            self.mark = (snap.world_epoch != 0).then(|| Mark::of(snap, wall - self.pretend.unwrap_or(0)));
            return;
        };
        mark.count(snap.creatures.len(), snap.time);
        self.steady = if now.shown && now.frame < QUICK { self.steady + 1 } else { 0 };
        self.touched |= now.touched;
        if !now.shown && !self.hidden {
            self.hidden = true;
            // Whatever was done last was done by somebody here.
            if self.touched {
                (*mark, self.touched) = (Mark::of(snap, wall), false);
            }
        }
        let back = self.hidden && self.steady >= STEADY;
        if self.hidden && !back {
            return;
        }
        self.hidden = false;
        let long_ago = wall - mark.wall >= AWAY && (snap.time - mark.time >= GONE_ON || self.pretend.is_some());
        let being_read = self.card.as_ref().is_some_and(|c| (0..NEW).contains(&(wall - c.made)));
        // (With the director on a moved mouse says nothing: they may have been watching all along.)
        if long_ago && (back || self.touched && !now.directed && !being_read) {
            self.card = Some(Card::new(mark, snap, wall));
        }
        // What somebody sees happen isn't news to them later. Noted again a while after the last
        // touch at the latest, so that nothing they did counts as having happened without them.
        if (self.touched || now.directed && self.card.is_none()) && (wall - mark.wall).abs() >= NOTE_EVERY {
            (*mark, self.touched) = (Mark::of(snap, wall), false);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn watch(
    mut moves: MessageReader<CursorMoved>,
    mut buttons: MessageReader<MouseButtonInput>,
    mut wheels: MessageReader<MouseWheel>,
    mut keys: MessageReader<KeyboardInput>,
    snap: Res<Snap>,
    shown: Res<Shown>,
    director: Res<Director>,
    time: Res<Time<Real>>,
    mut st: ResMut<crate::ui::UiState>,
    mut begun: Local<bool>,
) {
    if !std::mem::replace(&mut *begun, true) {
        st.away = Away::from_env();
    }
    let touched = [moves.read().count(), buttons.read().count(), wheels.read().count(), keys.read().count()].iter().any(|&n| n > 0);
    st.away.look(Look { snap: &snap.0, wall: record::now_wall(), shown: shown.0, frame: time.delta_secs(), touched, directed: director.active });
}

/// Where a line leads.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Goes {
    /// To the best of a species.
    Species(u32),
    Creature(u64),
    /// To these graphs in Reports.
    Reports(&'static [&'static str]),
}

/// A line of the card: what it's about, the figure, which stands out, and the rest of what there is
/// to say, which goes on from the figure (with the space or comma between them).
#[derive(Clone, PartialEq, Debug)]
struct Line {
    label: &'static str,
    /// A species goes by its color.
    color: Option<[f32; 3]>,
    figure: String,
    rest: String,
    goes: Option<Goes>,
}

/// Some lines under a title (the first ones have none).
#[derive(Clone)]
struct Part {
    title: String,
    lines: Vec<Line>,
}

#[derive(Clone)]
struct Card {
    epoch: u64,
    made: i64,
    /// Since when it tells what happened, by the clock and in the world's time; and how long that
    /// was, in words.
    since: (i64, f64),
    when: String,
    parts: Vec<Part>,
    /// Not on screen yet.
    unseen: bool,
}

impl Card {
    fn new(mark: &Mark, snap: &Snapshot, wall: i64) -> Self {
        let span = (wall - mark.wall, snap.time - mark.time);
        let days = (day_number(&snap.params, mark.time), day_number(&snap.params, snap.time));
        Self { epoch: snap.world_epoch, made: wall, since: (mark.wall, mark.time), when: when_text(span, days), parts: summary(mark, snap), unseen: true }
    }
}

/// How long it was, by both clocks if they differ, and which days of the world's.
fn when_text((wall, world): (i64, f64), (first, last): (u64, u64)) -> String {
    let days = if first == last { format!("day {last}") } else { format!("day {first} to {last}") };
    let wall = wall as f64;
    if (wall - world).abs() < 0.1 * wall {
        format!("{}, {days}", span_text(wall))
    } else {
        format!("{} by the clock, {} in the world: {days}", span_text(wall), span_text(world))
    }
}

/// How long something took, in words short enough for a line: to the minute from ten minutes on.
fn span_text(s: f64) -> String {
    let (s, m, h) = (s as u64, s as u64 / 60, s as u64 / 3600);
    match s {
        0..120 => format!("{s} s"),
        120..600 => format!("{m} min {} s", s % 60),
        600..3600 => format!("{m} min"),
        3600..172_800 if m % 60 == 0 => format!("{h} h"),
        3600..172_800 => format!("{h} h {} min", m % 60),
        _ => format!("{} days {} h", h / 24, h % 24),
    }
}

/// What something was before: "up from 12". (Words: the font has no arrow.)
fn from_text(then: u64, now: u64) -> String {
    let way = if now > then { "up" } else { "down" };
    if then == 0 { "up from none".into() } else { format!("{way} from {}", count_text(then)) }
}

/// A count with its thousands set apart.
fn count_text(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, d) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(d);
    }
    out
}

/// What happened between `mark` and `snap`, as far as it's worth telling.
fn summary(mark: &Mark, snap: &Snapshot) -> Vec<Part> {
    let world = [alive(mark, snap), born(mark, snap), died(mark, snap), generation(mark, snap), settings(mark, snap)];
    let mut parts = vec![Part { title: String::new(), lines: world.into_iter().flatten().collect() }];
    let species = species(mark, snap);
    if !species.is_empty() {
        parts.push(Part { title: "Species".into(), lines: species });
    }
    let records = records(mark, snap);
    if !records.is_empty() {
        // In a world saved before they were kept, they're only the records since it was loaded.
        let since = match snap.records.since {
            Some(t) if t > 0.0 => format!(" (kept since day {})", day_number(&snap.params, t)),
            _ => String::new(),
        };
        parts.push(Part { title: format!("New records{since}"), lines: records });
    }
    parts
}

/// How many there were and are, and how few or many there were between, if that was far off both.
fn alive(mark: &Mark, snap: &Snapshot) -> Option<Line> {
    let (then, now) = (mark.alive, snap.creatures.len());
    if then == 0 && now == 0 && mark.high.0 == 0 {
        return None;
    }
    let (mut low, mut high) = (mark.low, mark.high);
    for s in snap.history.iter().rev().take_while(|s| s.time as f64 > mark.time) {
        let (n, at) = (s.population as usize, s.time as f64);
        low = if n < low.0 { (n, at) } else { low };
        high = if n > high.0 { (n, at) } else { high };
    }
    let count = |n: usize| if n == 0 { "none".to_string() } else { count_text(n as u64) };
    let day = |t: f64| day_number(&snap.params, t);
    let on = |t: f64| if day(mark.time) == day(snap.time) { String::new() } else { format!(" on day {}", day(t)) };
    let (least, most) = (then.min(now), then.max(now));
    let mut between = Vec::new();
    if (low.0 as f32) < 0.8 * least as f32 && least - low.0 >= 5 {
        between.push(format!("a low of {}{}", count(low.0), on(low.1)));
    }
    if high.0 as f32 > 1.25 * most as f32 && high.0 - most >= 5 {
        between.push(format!("a high of {}{}", count(high.0), on(high.1)));
    }
    Some(Line {
        label: "Alive",
        color: None,
        figure: count(now),
        rest: {
            let before = if then == now { "as before".to_string() } else { from_text(then as u64, now as u64) };
            let after = if between.is_empty() { String::new() } else { format!(", after {}", between.join(" and ")) };
            format!(", {before}{after}")
        },
        goes: Some(Goes::Reports(&["alive"])),
    })
}

fn born(mark: &Mark, snap: &Snapshot) -> Option<Line> {
    let born = snap.stats.births.saturating_sub(mark.stats.births);
    let fell = snap.stats.rained.saturating_sub(mark.stats.rained);
    let (figure, rest) = match (born, fell) {
        (0, 0) => return None,
        (_, 0) => (count_text(born), String::new()),
        (0, _) => ("none".into(), format!(", but {} fell from the sky", count_text(fell))),
        _ => (count_text(born), format!(", and {} fell from the sky", count_text(fell))),
    };
    Some(Line { label: "Born", color: None, figure, rest, goes: Some(Goes::Reports(&["births", "sky"])) })
}

fn died(mark: &Mark, snap: &Snapshot) -> Option<Line> {
    let (was, is) = (&mark.stats, &snap.stats);
    let died = is.deaths().saturating_sub(was.deaths());
    if died == 0 {
        return None;
    }
    let mut causes: [(u64, &str, &'static [&'static str]); 5] = [
        (is.deaths_starved.saturating_sub(was.deaths_starved), "starved", &["deaths", "starved"]),
        (is.deaths_killed.saturating_sub(was.deaths_killed), "killed", &["deaths", "killed"]),
        (is.deaths_old.saturating_sub(was.deaths_old), "of old age", &["deaths", "old_age"]),
        (is.deaths_drowned.saturating_sub(was.deaths_drowned), "drowned", &["deaths", "drowned"]),
        (is.deaths_thirst.saturating_sub(was.deaths_thirst), "of thirst", &["deaths"]),
    ];
    causes.sort_by_key(|c| std::cmp::Reverse(c.0));
    let rest = if causes[0].0 == died {
        if died == 1 { format!(": {}", causes[0].1) } else { format!(", all {}", causes[0].1) }
    } else {
        // Of a few, how many; of many, what share (never all of them, or it would have said so).
        let share = |n: u64| if died < 20 { n.to_string() } else { format!("{:.0}%", (100.0 * n as f64 / died as f64).min(99.0)) };
        let main: Vec<String> = causes.iter().filter(|c| c.0 * 10 >= died).take(2).map(|c| format!("{} {}", share(c.0), c.1)).collect();
        if main.is_empty() { String::new() } else { format!(": {}", main.join(", ")) }
    };
    Some(Line { label: "Died", color: None, figure: count_text(died), rest, goes: Some(Goes::Reports(causes[0].2)) })
}

fn generation(mark: &Mark, snap: &Snapshot) -> Option<Line> {
    let (then, now) = (mark.stats.max_generation as u64, snap.stats.max_generation as u64);
    let rest = format!(", {}", from_text(then, now));
    // (A single one more is next to nothing, and may have come from the zoo.)
    (now > then + 1).then(|| Line { label: "Generation", color: None, figure: count_text(now), rest, goes: Some(Goes::Reports(&["generation"])) })
}

/// Settings that aren't what they were: somebody else has been at them (over MCP).
fn settings(mark: &Mark, snap: &Snapshot) -> Option<Line> {
    let values = |p: &SimParams| {
        let mut all = Vec::new();
        p.clone().visit(&mut |info, r| {
            let value = match r {
                ParamRef::F32(x) => x.to_string(),
                ParamRef::U32(x) => x.to_string(),
                ParamRef::U64(x) => x.to_string(),
                ParamRef::Bool(x) => if *x { "on" } else { "off" }.to_string(),
            };
            all.push((crate::ui::param_label(info), value));
        });
        all
    };
    let (then, now) = (values(&mark.params), values(&snap.params));
    let changed: Vec<_> = then.iter().zip(&now).filter(|(a, b)| a != b).collect();
    let (figure, rest) = match changed.as_slice() {
        [] => return None,
        [(a, b)] => (format!("{} {}", b.0, b.1), format!(", was {}", a.1)),
        [(a, _), (b, _), more @ ..] => (format!("{} changed", changed.len()), format!(": {}, {}{}", a.0, b.0, if more.is_empty() { "" } else { "…" })),
    };
    Some(Line { label: "Settings", color: None, figure, rest, goes: None })
}

/// Lines on species and on records there's room for, each.
const MOST: usize = 3;
/// The share of all there are that a species has at its height for its rise or fall to be worth
/// telling (and it has `MANY` members).
const SHARE: f32 = 0.03;

/// The species that came, went, or are three times as many or as few, the biggest change first.
fn species(mark: &Mark, snap: &Snapshot) -> Vec<Line> {
    if mark.params.species_threshold != snap.params.species_threshold {
        return Vec::new(); // told apart another way now
    }
    let many = (MANY as u32).max((SHARE * mark.alive.max(snap.creatures.len()) as f32) as u32);
    // One that goes on in another (having grown into it, or come again) didn't die out: they're
    // counted as one all along.
    let is_now = |old: &SpeciesInfo, s: &SpeciesInfo| s.id == old.id || s.took_in.contains(&old.id);
    let then = |s: &SpeciesInfo| mark.species.iter().filter(|old| is_now(old, s)).map(|old| old.count).sum();
    let gone = mark.species.iter().filter(|old| !snap.species.iter().any(|s| is_now(old, s))).map(|s| (s, s.count, 0));
    let mut all: Vec<(&SpeciesInfo, u32, u32)> = snap.species.iter().map(|s| (s, then(s), s.count)).chain(gone).collect();
    all.retain(|&(_, a, b)| a.max(b) >= many && a.max(b) >= 3 * a.min(b));
    all.sort_by_key(|&(_, a, b)| std::cmp::Reverse(a.abs_diff(b)));
    all.truncate(MOST);
    all.into_iter()
        .map(|(s, a, b)| {
            let kind = format!(" {}", kind_text(s, if b > 0 { b } else { a }));
            let from = || format!("{kind}, {}", from_text(a as u64, b as u64));
            let (label, figure, rest) = match (a, b) {
                (_, 0) => ("Gone", format!("all {}", count_text(a as u64)), kind),
                (0, _) if s.since > mark.time => {
                    let day = |t: f64| day_number(&snap.params, t);
                    let since = if day(mark.time) == day(snap.time) { String::new() } else { format!(", since day {}", day(s.since)) };
                    ("New", count_text(b as u64), format!("{kind}{since}"))
                }
                _ => (if a < b { "Risen" } else { "Fallen" }, count_text(b as u64), from()),
            };
            Line { label, color: Some(s.color), figure, rest, goes: (b > 0).then_some(Goes::Species(s.id)) }
        })
        .collect()
}

/// What a species, so many of it, is like: "plant-eaters with 4 limbs".
fn kind_text(s: &SpeciesInfo, count: u32) -> String {
    let eaters = format!("{}{}", eater(s.mean_diet), if count == 1 { "" } else { "s" });
    match s.limbs {
        0 => format!("limbless {eaters}"),
        1 => format!("{eaters} with 1 limb"),
        n => format!("{eaters} with {n} limbs"),
    }
}

/// The records that were beaten, and by a good deal, the most outdone first.
fn records(mark: &Mark, snap: &Snapshot) -> Vec<Line> {
    if mark.records.since.is_none() {
        return Vec::new();
    }
    let (was, is) = (&mark.records, &snap.records);
    let plain = |v: f32| count_text(v as u64);
    // (One child or one kill is no feat, though there were none before.)
    let all: [(&'static str, Best, Best, &dyn Fn(f32) -> String); 6] = [
        ("Oldest", was.age, is.age, &|v| span_text(v as f64)),
        ("Most children", was.children, is.children, &plain),
        ("Most kills", was.kills, is.kills, &plain),
        ("Farthest", was.distance, is.distance, &|v| format!("{} m", plain(v))),
        ("Biggest brain", was.neurons, is.neurons, &|v| format!("{} neurons", plain(v))),
        ("Heaviest", was.mass, is.mass, &|v| format!("{} kg", plain(v))),
    ];
    let mut beaten: Vec<(f32, Line)> = Vec::new();
    for (label, was, is, text) in all {
        // One who already held it going on a little is no news.
        let (outdone, enough) = (is.value / was.value.max(1e-6), if is.id == was.id { 1.5 } else { 1.1 });
        if outdone < enough || is.value < 2.0 || text(is.value) == text(was.value) {
            continue;
        }
        let before = if was.value > 0.0 { format!("{} before", text(was.value)) } else { "none before".into() };
        let living = snap.creatures.iter().any(|c| c.id == is.id);
        // What one is born with is no feat: much that falls from the sky is huge, and dead at once.
        if !living && matches!(label, "Biggest brain" | "Heaviest") {
            continue;
        }
        let rest = format!(" ({before}), #{}{}", is.id, if living { "" } else { ", now dead" });
        beaten.push((outdone, Line { label, color: None, figure: text(is.value), rest, goes: living.then_some(Goes::Creature(is.id)) }));
    }
    beaten.sort_by(|a, b| b.0.total_cmp(&a.0));
    beaten.into_iter().take(MOST).map(|b| b.1).collect()
}

const TITLE: &str = "While you were away";
const WIDTH: f32 = 430.0;
/// Round the text of a line, which lights up under the mouse.
const PAD: egui::Vec2 = egui::vec2(6.0, 2.5);

/// The card, until it's closed. A line that leads somewhere goes there and folds the card out of
/// the way, to be opened again for the next. It keeps out of a film being made.
#[allow(clippy::too_many_arguments)]
pub fn card(
    ctx: &egui::Context,
    snap: &Snapshot,
    link: &SimLink,
    away: &mut Away,
    reports: &mut Reports,
    cam: &mut OrbitCam,
    director: &mut Director,
    recording: bool,
) {
    let Some(card) = away.card.as_mut().filter(|c| c.epoch == snap.world_epoch && !recording) else {
        return;
    };
    let mut window = theme::window(ctx, TITLE, Place::Middle, egui::vec2(WIDTH, 0.0));
    if director.active && !director.panels {
        // Under the clock, which with the panels up is in the toolbar, and the paused notice.
        let left = ctx.content_rect().center().x - 0.5 * WIDTH - 13.0;
        let paused = if snap.paused { 44.0 } else { 0.0 };
        window = window.default_pos(egui::pos2(left.max(6.0), theme::below_clock(ctx) + paused));
    }
    let fold = |open: bool| {
        let mut state = CollapsingState::load_with_default_open(ctx, theme::window_id(ctx, TITLE).with("collapsing"), true);
        state.set_open(open);
        state.store(ctx);
    };
    if std::mem::replace(&mut card.unseen, false) {
        fold(true);
    }
    let mut open = true;
    let shown = window.open(&mut open).show(ctx, |ui| {
        aligned(ui, |ui| theme::note(ui, card.when.as_str()));
        let room = ui.ctx().content_rect().bottom() - ui.cursor().top() - 24.0;
        egui::ScrollArea::vertical().max_height(room.max(80.0)).show(ui, |ui| lines(ui, card, snap)).inner
    });
    let went = shown.and_then(|s| s.inner).flatten();
    if let Some(goes) = went {
        fold(false);
        // Its clean screen has no windows, and the camera is no longer its own.
        if director.active {
            director.toggle();
        }
        match goes {
            // (Up to now: the card may have been open for hours.)
            Goes::Reports(metrics) => {
                reports.show(metrics, (record::now_wall() - card.since.0) as f64 / 3600.0, (snap.time - card.since.1) / 60.0);
            }
            Goes::Species(_) | Goes::Creature(_) => {
                link.cmd(Command::Select(whom(goes, snap)));
                cam.follow = true;
            }
        }
    }
    if !open {
        away.card = None;
    }
}

/// The creature a line leads to, if it's still there: a card may stand open for hours.
fn whom(goes: Goes, snap: &Snapshot) -> Option<u64> {
    let id = match goes {
        Goes::Species(id) => snap.species.iter().find(|s| s.id == id)?.representative,
        Goes::Creature(id) => id,
        Goes::Reports(_) => return None,
    };
    snap.creatures.iter().any(|c| c.id == id).then_some(id)
}

/// All the lines; the one clicked says where to.
fn lines(ui: &mut egui::Ui, card: &Card, snap: &Snapshot) -> Option<Goes> {
    let mut went = None;
    ui.spacing_mut().item_spacing.y = 0.0;
    for part in &card.parts {
        ui.add_space(5.0);
        if !part.title.is_empty() {
            ui.separator();
            ui.add_space(4.0);
            aligned(ui, |ui| theme::column_title(ui, &part.title));
            ui.add_space(2.0);
        }
        for line in &part.lines {
            let leads = line.goes.filter(|g| matches!(g, Goes::Reports(_)) || whom(*g, snap).is_some());
            let clicked = row(ui, line, leads);
            went = went.or(leads.filter(|_| clicked));
        }
    }
    if card.parts.iter().all(|p| p.lines.is_empty()) {
        ui.label("Nothing worth telling happened.");
    }
    ui.add_space(2.0);
    went
}

/// Something that begins where the text of the lines does.
fn aligned(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> egui::Response) {
    egui::Frame::NONE.inner_margin(egui::Margin { left: PAD.x as i8, ..Default::default() }).show(ui, add);
}

/// One line, the figure standing out. True when it's clicked, if it leads anywhere.
fn row(ui: &mut egui::Ui, line: &Line, leads: Option<Goes>) -> bool {
    const LABEL: f32 = 104.0;
    const SWATCH: f32 = 18.0;
    const ARROW: f32 = 14.0;
    let pad = PAD;
    let font = egui::TextStyle::Body.resolve(ui.style());
    let width = ui.available_width();
    let left = pad.x + LABEL + if line.color.is_some() { SWATCH } else { 0.0 };
    let mut text = egui::text::LayoutJob::default();
    let part = |color| egui::TextFormat::simple(font.clone(), color);
    text.append(&line.figure, 0.0, part(theme::BRIGHT));
    text.append(&line.rest, 0.0, part(theme::TEXT));
    text.wrap.max_width = width - left - pad.x - ARROW;
    let text = ui.painter().layout_job(text);
    let sense = if leads.is_some() { egui::Sense::click() } else { egui::Sense::hover() };
    let (rect, mut response) = ui.allocate_exact_size(egui::vec2(width, text.size().y + 2.0 * pad.y), sense);
    let lit = leads.is_some() && (response.hovered() || response.has_focus());
    if lit {
        ui.painter().rect_filled(rect, 5.0, ui.visuals().widgets.hovered.weak_bg_fill);
    }
    let top = rect.top() + pad.y;
    ui.painter().text(egui::pos2(rect.left() + pad.x, top), egui::Align2::LEFT_TOP, line.label, font.clone(), theme::DIM);
    let first_line = text.rows.first().map_or(14.0, |r| r.height());
    if let Some([r, g, b]) = line.color.map(|c| c.map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8)) {
        let at = egui::Rect::from_center_size(egui::pos2(rect.left() + pad.x + LABEL + 5.5, top + 0.5 * first_line), egui::vec2(11.0, 11.0));
        ui.painter().rect_filled(at, 3.0, egui::Color32::from_rgb(r, g, b));
    }
    ui.painter().galley(egui::pos2(rect.left() + left, top), text, theme::TEXT);
    let Some(goes) = leads else {
        return false;
    };
    let arrow = if lit { theme::BRASS } else { theme::DIM };
    ui.painter().text(egui::pos2(rect.right() - pad.x, top), egui::Align2::RIGHT_TOP, "›", font, arrow);
    response = response.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(match goes {
        Goes::Reports(_) => "See it in Reports",
        Goes::Species(_) => "Go and follow its best",
        Goes::Creature(_) => "Go and follow it",
    });
    response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, format!("{} {}", line.label, line.figure)));
    response.clicked()
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::tools::tests::creature;
    use evolve_sim::stats::Sample;

    impl Away {
        /// As if the world had been left when it was first seen, for however short a while.
        pub fn trying() -> Self {
            Self { pretend: Some(0), ..Self::default() }
        }

        /// What the card says, a line each.
        pub fn said(&self) -> Vec<String> {
            let Some(c) = &self.card else { return Vec::new() };
            let lines = c.parts.iter().flat_map(|p| {
                let title = (!p.title.is_empty()).then(|| p.title.clone());
                title.into_iter().chain(p.lines.iter().map(|l| format!("{}  {}{}", l.label, l.figure, l.rest)))
            });
            std::iter::once(c.when.clone()).chain(lines).collect()
        }

        /// A card with next to nothing to tell.
        pub fn uneventful(snap: &Snapshot) -> Self {
            let mark = Mark { time: snap.time - 2460.0, ..Mark::of(snap, 0) };
            Self { card: Some(Card::new(&mark, &Snapshot { history: Default::default(), ..snap.clone() }, 2460)), mark: Some(mark), ..Self::default() }
        }

        /// A card with much to tell, made up round a real world: for looking at.
        pub fn eventful(snap: &Snapshot) -> Self {
            let mut now = snap.clone();
            let mut mark = Mark::of(snap, 0);
            mark.time = snap.time - 9660.0;
            mark.alive = now.creatures.len() * 9 / 10;
            mark.low = (mark.alive * 6 / 10, snap.time - 5000.0);
            now.history = Default::default();
            let s = &mut now.stats;
            (s.births, s.rained, s.deaths_starved, s.deaths_killed, s.deaths_drowned) =
                (s.births + 812, s.rained + 1904, s.deaths_starved + 1727, s.deaths_killed + 610, s.deaths_drowned + 361);
            s.max_generation += 13;
            now.params.lifespan *= 1.5;
            if let Some(s) = mark.species.first_mut() {
                s.count /= 9;
            }
            let mut gone = mark.species[0].clone();
            (gone.id, gone.count, gone.limbs, gone.mean_diet, gone.color) = (9999, 88, 2, 0.5, [0.8, 0.4, 0.3]);
            if mark.species.len() > 1 {
                mark.species.remove(1);
                (now.species[1].count, now.species[1].since) = (96, snap.time - 4000.0);
            }
            mark.species.push(gone);
            let living = snap.creatures[0].id;
            let best = |value: f32, id: u64| Best { value, id, time: snap.time };
            mark.records = Records { since: Some(0.0), age: best(1980.0, 1), children: best(6.0, 1), mass: best(300.0, 1), ..now.records };
            now.records = Records { age: best(2460.0, living), children: best(9.0, 48211), mass: best(412.0, living), ..mark.records };
            Self { card: Some(Card::new(&mark, &now, 11_520)), mark: Some(mark), ..Self::default() }
        }
    }

    fn world(alive: u64, time: f64) -> Snapshot {
        let creatures = (1..=alive).map(|id| creature(id, Vec3::ZERO)).collect();
        Snapshot { world_epoch: 1, time, creatures, ..Snapshot::default() }
    }

    const MIN: i64 = 60;

    /// Some frames, all alike, of a window in sight or not, touched in the first of them or not.
    fn frames(a: &mut Away, n: usize, snap: &Snapshot, wall: i64, shown: bool, touched: bool, directed: bool) {
        for k in 0..n {
            a.look(Look { snap, wall, shown, frame: if shown { 0.016 } else { 1.01 }, touched: touched && k == 0, directed });
        }
    }

    /// Somebody at it, last at `wall`; the world is 1000 s old.
    fn left(wall: i64) -> Away {
        let mut a = Away::default();
        frames(&mut a, 5, &world(50, 0.0), wall - 60, true, true, false);
        frames(&mut a, 5, &world(50, 1000.0), wall, true, true, false);
        assert!(a.card.is_none() && a.mark.as_ref().unwrap().wall == wall);
        a
    }

    #[test]
    fn the_card_comes_when_the_window_is_back_in_sight() {
        let mut a = left(0);
        frames(&mut a, 9, &world(39, 1100.0), 2 * MIN, false, false, false);
        let later = world(60, 5000.0);
        // Frames of a hidden window that look like one that's seen, but for how slowly they come.
        for _ in 0..5 {
            a.look(Look { snap: &later, wall: 50 * MIN, shown: true, frame: 1.4, touched: false, directed: false });
        }
        frames(&mut a, 2, &later, 50 * MIN, true, true, false);
        assert!(a.card.is_none(), "not surely back yet, though the mouse moved");
        frames(&mut a, 1, &later, 50 * MIN, true, false, false);
        assert_eq!(a.said()[..2], ["50 min by the clock, 1 h 6 min in the world: day 2 to 6".to_string(), "Alive  60, up from 50, after a low of 39 on day 2".into()]);
        // Being read, it stays as it is, and from now on there's nothing missed.
        frames(&mut a, 9, &world(61, 5060.0), 51 * MIN, true, true, false);
        assert_eq!(a.card.as_ref().unwrap().made, 50 * MIN);
        assert_eq!(a.mark.as_ref().unwrap().wall, 51 * MIN);
    }

    #[test]
    fn it_tells_of_the_whole_time_if_nobody_touched_it_in_between() {
        let mut a = left(0);
        for (hidden, back) in [(10, 45), (46, 100)] {
            frames(&mut a, 3, &world(50, hidden as f64 * 60.0 + 1000.0), hidden * MIN, false, false, false);
            frames(&mut a, 9, &world(50, back as f64 * 60.0 + 1000.0), back * MIN, true, false, false);
            let card = a.card.as_ref().unwrap();
            assert_eq!((card.made, card.since), (back * MIN, (0, 1000.0)));
        }
    }

    #[test]
    fn it_comes_when_a_window_left_alone_is_touched_again() {
        let mut a = left(0);
        let later = world(50, 9000.0);
        frames(&mut a, 9, &later, 31 * MIN, true, false, false);
        assert!(a.card.is_none(), "nobody there");
        frames(&mut a, 1, &later, 31 * MIN, true, true, false);
        assert!(a.card.is_some());
        // Not when it was only a short while, or the world stood still.
        for (wall, time) in [(29 * MIN, 9000.0), (300 * MIN, 1200.0)] {
            let mut a = left(0);
            frames(&mut a, 3, &world(50, time), wall, true, true, false);
            assert!(a.card.is_none(), "{wall} {time}");
            assert_eq!(a.mark.as_ref().unwrap().wall, wall);
        }
    }

    #[test]
    fn with_the_director_on_only_a_window_out_of_sight_was_left() {
        let mut a = left(0);
        for minute in 1..90 {
            frames(&mut a, 3, &world(50, 1000.0 + 60.0 * minute as f64), minute * MIN, true, minute == 80, true);
        }
        assert!(a.card.is_none());
        frames(&mut a, 3, &world(50, 8000.0), 90 * MIN, false, false, true);
        frames(&mut a, 3, &world(50, 9000.0), 130 * MIN, true, false, true);
        assert_eq!(a.card.as_ref().unwrap().since.0, 89 * MIN, "since it was last in sight");
        frames(&mut a, 3, &world(50, 9000.0), 131 * MIN, true, false, true);
        assert_eq!(a.mark.as_ref().unwrap().wall, 89 * MIN, "nobody has seen the card yet, for all that's known");
    }

    #[test]
    fn another_world_is_a_new_start() {
        let mut a = left(0);
        let mut other = world(9, 80_000.0);
        other.world_epoch = 2;
        frames(&mut a, 5, &other, 40 * MIN, false, false, false);
        frames(&mut a, 5, &other, 41 * MIN, true, true, false);
        assert!(a.card.is_none());
        other.time += 9000.0;
        frames(&mut a, 5, &other, 99 * MIN, true, true, false);
        assert!(a.card.is_some());
        frames(&mut a, 1, &world(5, 0.0), 99 * MIN, true, true, false);
        assert!(a.card.is_none(), "the world it told of is gone");
    }

    #[test]
    fn what_was_done_last_was_not_done_by_somebody_else() {
        let mut a = left(0);
        let mut snap = world(50, 1005.0);
        snap.params.lifespan += 100.0;
        frames(&mut a, 2, &snap, 5, true, true, false);
        assert_eq!(a.mark.as_ref().unwrap().wall, 0, "noted only every so often");
        frames(&mut a, 5, &snap, 7, false, false, false);
        snap.time = 9000.0;
        frames(&mut a, 5, &snap, 60 * MIN, true, false, false);
        assert!(!a.said().iter().any(|l| l.starts_with("Settings")), "{:?}", a.said());
    }

    fn told(mark: &Mark, snap: &Snapshot) -> Vec<String> {
        Away { card: Some(Card::new(mark, snap, 4000)), ..Away::default() }.said()
    }

    #[test]
    fn nothing_worth_telling_makes_a_short_card() {
        let snap = world(50, 5000.0);
        let mark = Mark { time: 1000.0, ..Mark::of(&snap, 0) };
        assert_eq!(told(&mark, &snap), ["1 h 6 min, day 2 to 6", "Alive  50, as before"]);
    }

    #[test]
    fn births_and_deaths_are_told_with_their_causes() {
        let mut snap = world(760, 5000.0);
        let mut mark = Mark::of(&snap, 0);
        (mark.alive, mark.low, mark.high) = (742, (742, 0.0), (742, 0.0));
        let sample = |time, population| Sample { time, population, ..Sample::default() };
        snap.history = vec![sample(-5.0, 3), sample(900.0, 412), sample(1000.0, 1310)].into();
        (mark.time, snap.time) = (0.0, 1000.0);
        (snap.stats.births, snap.stats.rained) = (812, 1904);
        (snap.stats.deaths_starved, snap.stats.deaths_killed, snap.stats.deaths_old) = (1727, 600, 371);
        snap.stats.max_generation = 131;
        mark.stats.max_generation = 118;
        assert_eq!(told(&mark, &snap)[1..], [
            "Alive  760, up from 742, after a low of 412 on day 2 and a high of 1,310 on day 2",
            "Born  812, and 1,904 fell from the sky",
            "Died  2,698: 64% starved, 22% killed",
            "Generation  131, up from 118",
        ]);
        let deaths = |starved, killed, other| {
            let mut s = snap.clone();
            s.stats = Stats { deaths_starved: starved, deaths_killed: killed, deaths_other: other, ..Stats::default() };
            died(&Mark::of(&world(1, 0.0), 0), &s).map(|l| l.figure + &l.rest)
        };
        assert_eq!(deaths(0, 0, 0), None);
        assert_eq!(deaths(1, 0, 0).unwrap(), "1: starved");
        assert_eq!(deaths(0, 31, 0).unwrap(), "31, all killed");
        assert_eq!(deaths(5, 2, 0).unwrap(), "7: 5 starved, 2 killed");
        assert_eq!(deaths(4999, 1, 0).unwrap(), "5,000: 99% starved");
        assert_eq!(deaths(0, 0, 40).unwrap(), "40");
    }

    #[test]
    fn species_that_came_went_or_changed_much_are_told() {
        let mut snap = world(400, 5000.0);
        let kind = |id, count, limbs, mean_diet, since| SpeciesInfo { id, count, limbs, mean_diet, since, representative: id as u64, ..SpeciesInfo::default() };
        let mut mark = Mark { time: 1000.0, ..Mark::of(&snap, 0) };
        mark.species = vec![kind(1, 100, 4, 0.1, 0.0), kind(2, 88, 2, 0.5, 0.0), kind(3, 20, 6, 0.9, 0.0), kind(4, 11, 0, 0.1, 0.0), kind(5, 1, 3, 0.1, 0.0)];
        snap.species = vec![kind(1, 210, 4, 0.1, 0.0), kind(3, 96, 6, 0.9, 0.0), kind(9, 60, 1, 0.1, 3000.0), kind(5, 14, 3, 0.1, 0.0)];
        let lines = species(&mark, &snap);
        let said: Vec<String> = lines.iter().map(|l| format!("{} {}{}", l.label, l.figure, l.rest)).collect();
        assert_eq!(said, ["Gone all 88 omnivores with 2 limbs", "Risen 96 meat-eaters with 6 limbs, up from 20", "New 60 plant-eaters with 1 limb, since day 4"]);
        assert_eq!(lines.iter().map(|l| l.goes).collect::<Vec<_>>(), [None, Some(Goes::Species(3)), Some(Goes::Species(9))]);
        // The omnivores grew into the meat-eaters: they aren't gone, and those haven't risen.
        let mut joined = snap.clone();
        joined.species[1].took_in = [2].into();
        assert_eq!(species(&mark, &joined).iter().map(|l| l.label).collect::<Vec<_>>(), ["New", "Risen"]);
        // All on one day, which the card's first line gives.
        let mut sudden = snap.clone();
        (sudden.time, sudden.species[2].since) = (1010.0, 1005.0);
        assert_eq!(species(&mark, &sudden)[2].rest, " plant-eaters with 1 limb");
        // One left of a kind is one.
        let mut fallen = snap.clone();
        fallen.species[0].count = 1;
        assert_eq!(species(&mark, &fallen)[0].rest, " plant-eater with 4 limbs, down from 100");
        // It leads to whoever is the best of it by the time it's clicked.
        assert_eq!((whom(Goes::Species(9), &snap), whom(Goes::Species(2), &snap)), (Some(9), None));
        snap.params.species_threshold *= 2.0;
        assert!(species(&mark, &snap).is_empty(), "they aren't told apart as they were");
    }

    #[test]
    fn records_are_told_when_well_beaten() {
        let mut snap = world(20, 50_000.0);
        let best = |value, id| Best { value, id, time: 1.0 };
        let mut mark = Mark::of(&snap, 0);
        assert!(records(&mark, &snap).is_empty(), "none were kept when they left");
        mark.records = Records { since: Some(0.0), age: best(1980.0, 1), kills: best(5.0, 2), distance: best(400.0, 3), neurons: best(64.0, 4), mass: best(300.0, 5), ..Records::default() };
        snap.records = Records { age: best(2460.0, 7), children: best(2.0, 8), kills: best(9.0, 99), distance: best(410.0, 9), neurons: best(64.0, 4), mass: best(400.0, 5), ..mark.records };
        let lines = records(&mark, &snap);
        let said: Vec<String> = lines.iter().map(|l| format!("{} {}{}", l.label, l.figure, l.rest)).collect();
        assert_eq!(said, ["Most children 2 (none before), #8", "Most kills 9 (5 before), #99, now dead", "Oldest 41 min (33 min before), #7"]);
        assert_eq!((lines[0].goes, lines[1].goes), (Some(Goes::Creature(8)), None));
        // What one was born with is told of the living only.
        for (id, told) in [(5, true), (77, false)] {
            snap.records.mass = best(900.0, id);
            assert_eq!(records(&mark, &snap).iter().any(|l| l.label == "Heaviest"), told);
        }
        assert_eq!(summary(&mark, &snap).last().unwrap().title, "New records");
        snap.records.since = Some(40_000.0);
        assert_eq!(summary(&mark, &snap).last().unwrap().title, "New records (kept since day 45)");
    }

    #[test]
    fn settings_changed_by_somebody_else_are_told() {
        let mut snap = world(5, 10.0);
        let mark = Mark::of(&snap, 0);
        let said = |snap: &Snapshot| settings(&mark, snap).map(|l| l.figure + &l.rest);
        assert_eq!(said(&snap), None);
        snap.params.lifespan = 800.0;
        assert_eq!(said(&snap).unwrap(), "Lifespan 800, was 500");
        snap.params.species_threshold = 0.4;
        assert!(said(&snap).unwrap().starts_with("2 changed: "));
        snap.params.plant_lifespan += 1.0;
        assert!(said(&snap).unwrap().starts_with("3 changed: ") && said(&snap).unwrap().ends_with('…'));
    }

    #[test]
    fn every_graph_it_leads_to_is_kept() {
        let snap = world(5, 10.0);
        let mark = Mark::of(&snap, 0);
        for cause in 0..5 {
            let mut s = snap.clone();
            let t = &mut s.stats;
            (t.births, t.max_generation) = (1, 2);
            *[&mut t.deaths_starved, &mut t.deaths_killed, &mut t.deaths_old, &mut t.deaths_drowned, &mut t.deaths_thirst][cause] = 1;
            s.params.lifespan += 1.0;
            let parts = summary(&mark, &s);
            assert_eq!(parts[0].lines.len(), 5);
            for l in parts[0].lines.iter().filter(|l| l.label != "Settings") {
                let Some(Goes::Reports(metrics)) = l.goes else { panic!("{l:?}") };
                assert!(metrics.iter().all(|m| record::metric(m).is_some()), "{metrics:?}");
            }
        }
    }

    /// Of what's missing in the font the screen shows an empty box.
    #[test]
    fn the_font_has_all_it_says() {
        let mut snap = world(60, 9000.0);
        let kind = |id, count, since| SpeciesInfo { id, count, since, ..SpeciesInfo::default() };
        snap.species = vec![kind(1, 40, 0.0), kind(2, 20, 5000.0)];
        let mut mark = Mark { time: 0.0, alive: 90, ..Mark::of(&snap, 0) };
        mark.species = vec![kind(1, 4, 0.0), kind(3, 80, 0.0)];
        mark.records.since = Some(100.0);
        snap.records = Records { age: Best { value: 2460.0, id: 3, time: 1.0 }, mass: Best { value: 400.0, id: 99, time: 1.0 }, ..mark.records };
        (snap.stats.births, snap.stats.rained, snap.stats.deaths_starved, snap.stats.max_generation) = (1200, 9, 70, 12);
        snap.params.lifespan = 900.0;
        let mut said = told(&mark, &snap);
        assert!(said.len() > 11, "{said:?}");
        snap.params.plant_lifespan += 1.0;
        snap.params.day_length *= 2.0;
        said.extend(told(&mark, &snap));
        said.push(format!("{TITLE}›"));
        let ctx = egui::Context::default();
        theme::apply(&ctx);
        let _ = ctx.run(Default::default(), |_| {});
        let font = egui::FontId::proportional(14.0);
        for s in said {
            assert!(ctx.fonts_mut(|f| f.has_glyphs(&font, &s)), "{s}");
        }
        assert!(!ctx.fonts_mut(|f| f.has_glyphs(&font, "→")));
    }

    #[test]
    fn spans_and_counts_read_well() {
        assert_eq!([95.0, 500.0, 2460.0, 11_520.0, 14_400.0, 190_800.0].map(span_text), ["95 s", "8 min 20 s", "41 min", "3 h 12 min", "4 h", "2 days 5 h"]);
        assert_eq!([0, 999, 1000, 26_981, 1_234_567].map(count_text), ["0", "999", "1,000", "26,981", "1,234,567"]);
        assert_eq!(when_text((11_520, 11_000.0), (41, 41)), "3 h 12 min, day 41");
        assert_eq!(when_text((11_520, 9660.0), (41, 44)), "3 h 12 min by the clock, 2 h 41 min in the world: day 41 to 44");
    }
}
