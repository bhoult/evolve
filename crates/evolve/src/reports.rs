//! The Reports window: graphs of the stats record (`evolve_sim::record`) over time, for any
//! world it holds, filtered by metric, kind of creature and time range, with settings changes,
//! loads and experiments marked.

use bevy_egui::egui;
use egui_plot::{GridInput, GridMark, Line, Plot, PlotPoint, PlotPoints, Points, VLine};
use evolve_sim::record::{self, Connection, METRICS, WorldRow};

use crate::theme::{self, Place};

/// How far back the graphs go, in hours of wall clock (None: everything).
const RANGES: [(Option<f64>, &str); 5] = [(Some(6.0), "6 h"), (Some(24.0), "24 h"), (Some(48.0), "48 h"), (Some(168.0), "7 days"), (None, "All")];
/// Simulated minutes per point.
const BUCKETS: [(f64, &str); 5] = [(5.0, "5 min"), (15.0, "15 min"), (30.0, "30 min"), (60.0, "1 h"), (120.0, "2 h")];
/// Real seconds between rereading the record while the window is open.
const REFRESH: f64 = 15.0;

/// Per metric shown: per kind of creature, its line, ready to draw.
type Graphs = Vec<(&'static str, Vec<(&'static str, Vec<PlotPoint>)>)>;

pub struct Reports {
    pub open: bool,
    /// Behind a lock only because the UI's state must be shareable between threads.
    conn: Option<std::sync::Mutex<Connection>>,
    worlds: Vec<WorldRow>,
    /// The record's id of the world shown; None follows the world on screen.
    world: Option<i64>,
    metrics: Vec<&'static str>,
    groups: Vec<&'static str>,
    range: usize,
    bucket: usize,
    /// Against the wall clock, or against the world's own (simulated) time.
    by_clock: bool,
    series: Graphs,
    /// Whether `series` was laid out against the wall clock (`by_clock` may have changed since).
    series_by_clock: bool,
    events: Vec<(f64, i64, String)>,
    shown: Option<i64>,
    read_at: f64,
    dirty: bool,
}

impl Default for Reports {
    fn default() -> Self {
        Self {
            open: false,
            conn: None,
            worlds: Vec::new(),
            world: None,
            metrics: vec!["travel", "cost", "age_mean", "births", "sky"],
            groups: vec!["all", "pool", "born"],
            range: 2,
            bucket: 2,
            by_clock: true,
            series: Vec::new(),
            series_by_clock: true,
            events: Vec::new(),
            shown: None,
            read_at: f64::NEG_INFINITY,
            dirty: true,
        }
    }
}

/// A steady color for each kind of creature, the same in every graph.
fn group_color(grp: &str) -> egui::Color32 {
    let rgb = egui::Color32::from_rgb;
    match grp {
        "all" => rgb(230, 230, 230),
        "sky" => rgb(120, 170, 255),
        "born" => rgb(250, 160, 60),
        "pool" => rgb(110, 210, 110),
        "pool_copy" => rgb(60, 160, 90),
        "pool_cross" => rgb(170, 230, 120),
        "random" => rgb(200, 120, 220),
        "zoo" => rgb(240, 220, 90),
        "retest" => rgb(120, 220, 220),
        "dropped" => rgb(220, 110, 120),
        _ => rgb(200, 200, 200),
    }
}

const HOUR: f64 = 3600.0;
const DAY: f64 = 24.0 * HOUR;

/// Seconds the local clock is ahead of UTC (0 to a day; behind counts as nearly a day ahead).
fn clock_offset(wall: f64) -> f64 {
    let text = record::local_time_text((wall / DAY).floor() as i64 * DAY as i64);
    let (h, m) = text.rsplit(' ').next().and_then(|t| t.split_once(':')).unwrap_or(("0", "0"));
    h.parse().unwrap_or(0.0) * HOUR + m.parse().unwrap_or(0.0) * 60.0
}

/// Grid lines for a clock axis: at round hours or midnights of the local clock, eight at most, so
/// their labels never run into each other.
fn clock_grid(g: GridInput) -> Vec<GridMark> {
    let (from, to) = g.bounds;
    let steps = [60.0, 300.0, 900.0, 1800.0, HOUR, 3.0 * HOUR, 6.0 * HOUR, 12.0 * HOUR, DAY, 2.0 * DAY, 7.0 * DAY, 14.0 * DAY, 30.0 * DAY];
    let step = steps.into_iter().find(|s| (to - from) / s <= 8.0).unwrap_or((to - from) / 8.0).max(1.0);
    let offset = clock_offset(from);
    let first = ((from + offset) / step).ceil() as i64;
    (first..first + 9).map(|k| GridMark { value: k as f64 * step - offset, step_size: step }).take_while(|m| m.value <= to).collect()
}

/// The time of day, or at midnight the date.
fn clock_mark(wall: f64) -> String {
    let text = record::local_time_text(wall.round() as i64);
    match text.split_once(' ') {
        Some((date, "00:00")) => date.to_string(),
        Some((_, time)) => time.to_string(),
        None => text,
    }
}

impl Reports {
    /// Opens on these graphs of the world on screen, back over the last `hours` at least, in which
    /// it went on for `minutes` of its own time.
    pub fn show(&mut self, metrics: &[&'static str], hours: f64, minutes: f64) {
        self.open = true;
        self.world = None;
        self.by_clock = true;
        self.metrics = metrics.to_vec();
        if !self.groups.contains(&"all") {
            self.groups.insert(0, "all");
        }
        self.range = RANGES.iter().position(|r| r.0.is_none_or(|h| h >= hours)).unwrap_or(RANGES.len() - 1);
        // As smooth as leaves a dozen points to see what happened by.
        self.bucket = BUCKETS.iter().rposition(|b| minutes / b.0 >= 12.0).unwrap_or(0);
        self.dirty = true;
    }

    /// Rereads the record if the filters changed or it's been a while.
    fn read(&mut self, current_uid: u64, now: f64) {
        let unseen = crate::guard::UNSEEN.load(std::sync::atomic::Ordering::Relaxed);
        if !self.dirty && (unseen || now - self.read_at < REFRESH) {
            return;
        }
        self.read_at = now;
        self.dirty = false;
        if self.conn.is_none() {
            self.conn = record::open_read(&record::default_path()).map(std::sync::Mutex::new);
        }
        let Some(Ok(conn)) = self.conn.as_ref().map(|c| c.lock()) else {
            return;
        };
        let conn = &*conn;
        self.worlds = record::worlds(conn);
        let following = record::world_by_uid(conn, current_uid).or_else(|| self.worlds.iter().find(|w| w.kind == "main").map(|w| w.id));
        let Some(world) = self.world.or(following) else {
            return;
        };
        self.shown = Some(world);
        let since = RANGES[self.range].0.map_or(0, |h| record::now_wall() - (h * 3600.0) as i64);
        let bucket = BUCKETS[self.bucket].0;
        let by_clock = self.by_clock;
        self.series_by_clock = by_clock;
        self.series = self
            .metrics
            .iter()
            .filter_map(|&key| {
                let m = record::metric(key)?;
                let groups: Vec<&'static str> = if m.world { vec!["world"] } else { self.groups.clone() };
                let lines = groups.into_iter().map(|g| {
                        let points = record::series(conn, world, m, g, bucket, since);
                        (g, points.iter().map(|q| PlotPoint::new(if by_clock { q.wall } else { q.sim_min / 60.0 }, q.value)).collect())
                    }).collect();
                Some((key, lines))
            })
            .collect();
        self.events = record::events(conn, world, since);
    }
}

pub fn reports_window(ctx: &egui::Context, st: &mut Reports, current_uid: u64, now: f64) {
    if !st.open {
        return;
    }
    st.read(current_uid, now);
    let mut open = st.open;
    theme::window(ctx, "Reports", Place::Left, egui::vec2(theme::REPORTS_WIDTH, 1000.0))
        .open(&mut open)
        .vscroll(true)
        .show(ctx, |ui| filters_and_graphs(ui, st));
    st.open = open;
}

/// A world by its name (and its kind, unless the name says it) and when it was recorded, with
/// nothing said twice.
fn world_text(w: &WorldRow) -> String {
    let kind = if w.kind == "main" || w.name.to_lowercase().contains(&w.kind.to_lowercase()) { String::new() } else { format!(" ({})", w.kind) };
    let (from, to) = (record::local_time_text(w.first_wall), record::local_time_text(w.last_wall));
    let to = match (from.split_once(' '), to.split_once(' ')) {
        _ if from == to => String::new(),
        (Some((a, _)), Some((b, time))) if a == b => format!(" to {time}"),
        _ => format!(" to {to}"),
    };
    format!("{}{kind}, {from}{to}", w.name)
}

fn filters_and_graphs(ui: &mut egui::Ui, st: &mut Reports) {
    if st.conn.is_none() {
        ui.label(format!(
            "Nothing recorded yet: the record ({}) starts with the first five simulated minutes.",
            record::default_path().display()
        ));
        return;
    }
    let mut dirty = false;
    ui.horizontal_wrapped(|ui| {
        ui.weak("World");
        let current = st.worlds.iter().find(|w| Some(w.id) == st.shown).map(world_text).unwrap_or_default();
        egui::ComboBox::from_id_salt("reports world").width(380.0).height(400.0).selected_text(current).show_ui(ui, |ui| {
            dirty |= ui.selectable_value(&mut st.world, None, "The world on screen").changed();
            for w in &st.worlds {
                dirty |= ui.selectable_value(&mut st.world, Some(w.id), world_text(w)).changed();
            }
        });
        dirty |= ui.selectable_value(&mut st.by_clock, true, "By clock").on_hover_text("Graphs run along the computer's clock").changed();
        dirty |= ui
            .selectable_value(&mut st.by_clock, false, "By world time")
            .on_hover_text("Graphs run along the world's own time, however fast it ran")
            .changed();
    });
    ui.horizontal_wrapped(|ui| {
        ui.weak("Last");
        for (k, (_, name)) in RANGES.iter().enumerate() {
            dirty |= ui.selectable_value(&mut st.range, k, *name).changed();
        }
        ui.separator();
        ui.weak("Points every");
        for (k, (_, name)) in BUCKETS.iter().enumerate() {
            dirty |= ui.selectable_value(&mut st.bucket, k, *name).changed();
        }
        ui.weak("of world time");
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        ui.weak("Creatures");
        for &(g, label) in record::GROUPS {
            let mut on = st.groups.contains(&g);
            let text = egui::RichText::new(crate::ui::capitalized(label)).color(group_color(g));
            if ui.checkbox(&mut on, text).changed() {
                st.groups.retain(|&x| x != g);
                if on {
                    st.groups.push(g);
                }
                dirty = true;
            }
        }
    });
    egui::CollapsingHeader::new(format!("Metrics ({} shown)", st.metrics.len())).id_salt("reports metrics").show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            for m in METRICS {
                let mut on = st.metrics.contains(&m.key);
                if ui.checkbox(&mut on, crate::ui::capitalized(m.label)).changed() {
                    st.metrics.retain(|&x| x != m.key);
                    if on {
                        // Keep the order of the list, so graphs don't jump about.
                        st.metrics.push(m.key);
                        st.metrics.sort_by_key(|k| METRICS.iter().position(|x| x.key == *k));
                    }
                    dirty = true;
                }
            }
        });
    });
    st.dirty |= dirty;
    if st.series.is_empty() {
        ui.label("Pick a metric to graph.");
        return;
    }
    if st.series.iter().all(|(_, lines)| lines.iter().all(|(_, points)| points.is_empty())) {
        ui.add_space(8.0);
        ui.label("Nothing recorded for this world in this time.");
        theme::note(
            ui,
            format!(
                "A world that has just started gets its first point after {} of its own time. Look further back, or pick another world above.",
                BUCKETS[st.bucket].1
            ),
        );
        return;
    }

    let by_clock = st.series_by_clock;
    // Event times on the graphs' x axis.
    let marks: Vec<(f64, &str)> = st.events.iter().map(|(sim_min, wall, text)| (if by_clock { *wall as f64 } else { sim_min / 60.0 }, text.as_str())).collect();
    for (key, lines) in &st.series {
        let Some(m) = record::metric(key) else {
            continue;
        };
        theme::subheading(ui, crate::ui::capitalized(m.label));
        let named = |grp: &'static str| {
            let name = if grp == "world" { m.label } else { record::GROUPS.iter().find(|g| g.0 == grp).map_or(grp, |g| g.1) };
            (crate::ui::capitalized(name), if grp == "world" { theme::BRASS } else { group_color(grp) })
        };
        if lines.iter().all(|(_, points)| points.is_empty()) {
            theme::note(ui, "Nothing recorded in this time.");
            continue;
        }
        // One line needs no name: the title is it.
        if lines.len() > 1 {
            theme::line_names(ui, lines.iter().filter(|l| !l.1.is_empty()).map(|l| named(l.0)).map(|(name, color)| (name.into(), color)));
        }
        let near_event = |x: f64, span: f64| -> Option<&str> {
            marks.iter().filter(|(t, _)| (t - x).abs() < span).min_by(|a, b| (a.0 - x).abs().total_cmp(&(b.0 - x).abs())).map(|e| e.1)
        };
        let span = if by_clock { 1800.0 } else { 0.5 };
        let mut plot = Plot::new(("reports", *key))
            .height(170.0)
            .allow_scroll(false)
            .link_axis("reports x", [true, false])
            .link_cursor("reports x", [true, false])
            .label_formatter(move |name, p| {
                let at = if by_clock { record::local_time_text(p.x as i64) } else { format!("{:.1} h", p.x) };
                let mut s = if name.is_empty() { format!("{at}\n{:.2}", p.y) } else { format!("{name}\n{at}\n{:.2}", p.y) };
                if let Some(e) = near_event(p.x, span) {
                    s.push_str(&format!("\n⚑ {e}"));
                }
                s
            });
        plot = if by_clock {
            plot.x_grid_spacer(clock_grid).x_axis_formatter(|mark, _| clock_mark(mark.value))
        } else {
            plot.x_axis_label("world time, hours")
        };
        plot.show(ui, |p| {
            // Marks a hair apart are drawn as one: a day of changes would be a grey wall.
            let xs = || lines.iter().flat_map(|l| l.1.iter().map(|q| q.x));
            let hair = (xs().fold(f64::MIN, f64::max) - xs().fold(f64::MAX, f64::min)).max(0.0) / 150.0;
            let mut times: Vec<f64> = marks.iter().map(|m| m.0).collect();
            times.sort_by(f64::total_cmp);
            let mut last = f64::NEG_INFINITY;
            for x in &times {
                if x - last < hair {
                    continue;
                }
                last = *x;
                p.vline(VLine::new("", *x).color(egui::Color32::from_rgba_unmultiplied(255, 255, 255, 40)));
            }
            for (grp, points) in lines {
                if points.is_empty() {
                    continue;
                }
                let (name, color) = named(*grp);
                // A few points make a line too short to see, or none.
                if points.len() < 30 {
                    p.points(Points::new(name.clone(), PlotPoints::Borrowed(points)).color(color).radius(2.5));
                }
                p.line(Line::new(name, PlotPoints::Borrowed(points)).color(color).width(1.5));
            }
        });
    }
    if !st.events.is_empty() {
        ui.add_space(6.0);
        egui::CollapsingHeader::new(format!("Changes and events ({})", st.events.len())).id_salt("reports events").show(ui, |ui| {
            for (sim_min, wall, text) in st.events.iter().rev() {
                ui.label(format!("{}  (world {:.1} h)  {text}", record::local_time_text(*wall), sim_min / 60.0));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_opens_on_what_was_asked_for() {
        let mut r = Reports { world: Some(3), groups: vec!["born"], by_clock: false, dirty: false, ..Reports::default() };
        for (hours, minutes, range, bucket) in [(0.7, 30.0, "6 h", "5 min"), (9.4, 540.0, "24 h", "30 min"), (45.0, 7000.0, "48 h", "2 h"), (300.0, 9000.0, "All", "2 h")] {
            r.show(&["deaths", "starved"], hours, minutes);
            assert_eq!((RANGES[r.range].1, BUCKETS[r.bucket].1), (range, bucket), "{hours} h");
        }
        assert!(r.open && r.dirty && r.by_clock && r.world.is_none());
        assert_eq!((r.metrics, r.groups), (vec!["deaths", "starved"], vec!["all", "born"]));
    }

    #[test]
    fn clock_axis_marks_round_times_and_few() {
        for hours in [0.5, 6.0, 24.0, 48.0, 168.0, 2000.0] {
            let to = 1_798_070_000.0;
            let marks = clock_grid(GridInput { bounds: (to - hours * HOUR, to), base_step_size: 1.0 });
            assert!((2..=9).contains(&marks.len()), "{hours} h: {} marks", marks.len());
            for m in &marks {
                assert!(m.value >= to - hours * HOUR && m.value <= to);
                let text = record::local_time_text(m.value as i64);
                assert!(["0", "5"].iter().any(|e| text.ends_with(e)), "{hours} h: {text}");
            }
        }
    }
}
