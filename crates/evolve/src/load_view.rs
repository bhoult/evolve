//! The Computer window: how much of the CPU, the GPU, RAM and GPU memory this program uses against
//! everything else, and how fast the world runs, over the last minutes or hours (from
//! `evolve_sim::machine`, which looks every second or two).

use std::collections::HashMap;
use std::time::SystemTime;

use bevy_egui::egui;
use egui_plot::{Line, Plot, PlotPoint, PlotPoints};
use evolve_sim::machine::{self, Sample};

use crate::theme::{self, Place};

/// evolve's part and everything else's, the same in every graph (a pair that stays apart for
/// colour-blind eyes and on the dark theme). Text keeps the theme's own colours.
const OURS: egui::Color32 = egui::Color32::from_rgb(0x4F, 0x8B, 0xF0);
const OTHERS: egui::Color32 = egui::Color32::from_rgb(0xC9, 0x76, 0x28);
const SINGLE: egui::Color32 = theme::TEXT;

pub struct LoadView {
    pub open: bool,
    /// Minutes shown.
    span: f64,
    samples: Vec<Sample>,
    looks: u64,
    /// When the graphs end: the time of the latest look.
    now: f64,
    /// Each graph's lines (the lower part, and the whole), worked out again when there's a new
    /// look or another span is picked, not every frame: two hours is thousands of looks.
    lines: HashMap<&'static str, [Vec<PlotPoint>; 2]>,
}

impl Default for LoadView {
    fn default() -> Self {
        Self { open: false, span: 10.0, samples: Vec::new(), looks: u64::MAX, now: 0.0, lines: HashMap::new() }
    }
}

pub fn load_window(ctx: &egui::Context, v: &mut LoadView) {
    machine::watched(v.open);
    if !v.open {
        return;
    }
    // Copied again only when there's a new look (every second or two), not every frame.
    let looks = machine::looks();
    if looks != v.looks {
        v.samples = machine::history();
        v.looks = looks;
        v.now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        v.lines.clear();
    }
    let mut open = v.open;
    theme::window(ctx, "Computer", Place::Right, egui::vec2(500.0, 800.0)).open(&mut open).show(ctx, |ui| {
        ui.horizontal(|ui| {
            ui.weak("Last");
            for (minutes, name) in [(2.0, "2 min"), (10.0, "10 min"), (60.0, "1 hour"), (120.0, "2 hours")] {
                if ui.selectable_value(&mut v.span, minutes, name).changed() {
                    v.lines.clear();
                }
            }
        });
        // One key for every graph, above them: inside, it would hide what it names.
        theme::line_names(ui, [("evolve".into(), OURS), ("other programs, on top of it".into(), OTHERS)]);
        let span = v.span;
        let now = v.now;
        let Some(last) = v.samples.last().copied().filter(|s| now - s.at <= span * 60.0) else {
            ui.label("Looking at the computer (every second or two)…");
            return;
        };
        let mut graph = Graph { samples: &v.samples, now, span, lines: &mut v.lines };
        egui::ScrollArea::vertical().show(ui, |ui| {
            let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
            graph.stacked(
                ui,
                "cpu",
                &format!(
                    "CPU, % of all {cores} cores: evolve {:.0}%, other programs {:.0}%",
                    last.cpu_ours * 100.0,
                    last.cpu_others * 100.0
                ),
                |s| Some((s.cpu_ours as f64 * 100.0, s.cpu_others as f64 * 100.0)),
                Some(100.0),
                "%",
            );
            match last.gpu_ours.zip(last.gpu_others) {
                Some((ours, others)) => graph.stacked(
                    ui,
                    "gpu",
                    &format!("GPU, % of its time: evolve {:.0}%, other programs {:.0}%", ours * 100.0, others * 100.0),
                    |s| s.gpu_ours.zip(s.gpu_others).map(|(o, r)| (o as f64 * 100.0, r as f64 * 100.0)),
                    Some(100.0),
                    "%",
                ),
                None => {
                    ui.weak("GPU: not known (it's read through nvidia-smi)");
                }
            }
            graph.stacked(
                ui,
                "ram",
                &format!(
                    "RAM, GB of {:.0}: evolve {:.1}, other programs {:.1}",
                    last.ram_total, last.ram_ours, last.ram_others
                ),
                |s| Some((s.ram_ours as f64, s.ram_others as f64)),
                Some(last.ram_total as f64),
                " GB",
            );
            if let (Some(ours), Some(others), Some(total)) = (last.vram_ours, last.vram_others, last.vram_total) {
                graph.stacked(
                    ui,
                    "vram",
                    &format!("GPU memory, GB of {total:.0}: evolve {ours:.1}, other programs {others:.1}"),
                    |s| s.vram_ours.zip(s.vram_others).map(|(o, r)| (o as f64, r as f64)),
                    Some(total as f64),
                    " GB",
                );
            }
            graph.single(
                ui,
                "speed",
                &format!("Speed of the world, × real time: {:.2}×", last.speed),
                |s| s.speed as f64,
                None,
                "×",
            );
            graph.single(
                ui,
                "pace",
                &format!("Low priority's pace, % of full speed: {:.0}%", last.pace * 100.0),
                |s| s.pace as f64 * 100.0,
                Some(100.0),
                "%",
            );
            theme::note(ui, "Time runs left to right, in minutes before now. Hover a graph to read it.");
        });
    });
    v.open = open;
}

struct Graph<'a> {
    samples: &'a [Sample],
    now: f64,
    span: f64,
    lines: &'a mut HashMap<&'static str, [Vec<PlotPoint>; 2]>,
}

impl Graph<'_> {
    fn plot(&self, id: &str, top: Option<f64>, unit: &'static str) -> Plot<'static> {
        let mut plot = Plot::new(("load", id.to_string()))
            .height(110.0)
            .allow_drag(false)
            .allow_zoom(false)
            .allow_scroll(false)
            .allow_boxed_zoom(false)
            .link_cursor("load x", [true, false])
            .include_x(-self.span)
            .include_x(0.0)
            .include_y(0.0)
            // (+ 0.0 so the right end reads 0, not -0.)
            .x_axis_formatter(|mark, _| format!("{:.0}", -mark.value + 0.0))
            .label_formatter(move |name, p| {
                let value = if unit == "×" { format!("{:.2}×", p.y) } else { format!("{:.1}{unit}", p.y) };
                let at = format!("{:.1} min ago", -p.x + 0.0);
                if name.is_empty() { format!("{at}\n{value}") } else { format!("{name}\n{at}\n{value}") }
            });
        if let Some(t) = top {
            plot = plot.include_y(t);
        }
        plot
    }

    /// The graph's lines, from the samples it shows if they aren't worked out yet: `parts` gives
    /// the lower part and what's stacked on it.
    fn lines(&mut self, id: &'static str, parts: impl Fn(&Sample) -> Option<(f64, f64)>) -> &[Vec<PlotPoint>; 2] {
        let (samples, now, span) = (self.samples, self.now, self.span);
        self.lines.entry(id).or_insert_with(|| {
            let points = |f: fn(f64, f64) -> f64| {
                let shown = samples.iter().filter(|s| now - s.at <= span * 60.0);
                theme::thin(shown.filter_map(|s| parts(s).map(|(a, b)| PlotPoint::new((s.at - now) / 60.0, f(a, b)))).collect(), 1000)
            };
            [points(|a, _| a), points(|a, b| a + b)]
        })
    }

    /// evolve's part and the other programs' stacked on it: everything is drawn filled, then
    /// evolve's part over its lower part, so the orange left showing is the rest's.
    fn stacked(
        &mut self,
        ui: &mut egui::Ui,
        id: &'static str,
        title: &str,
        parts: impl Fn(&Sample) -> Option<(f64, f64)>,
        top: Option<f64>,
        unit: &'static str,
    ) {
        theme::subheading(ui, title);
        let plot = self.plot(id, top, unit);
        let [ours, all] = self.lines(id, parts);
        plot.show(ui, |p| {
            p.line(Line::new("other programs", PlotPoints::Borrowed(all)).color(OTHERS).width(1.5).fill(0.0).fill_alpha(0.55));
            p.line(Line::new("evolve", PlotPoints::Borrowed(ours)).color(OURS).width(1.5).fill(0.0).fill_alpha(1.0));
        });
    }

    /// One series: the title names it, so no legend.
    fn single(&mut self, ui: &mut egui::Ui, id: &'static str, title: &str, value: impl Fn(&Sample) -> f64, top: Option<f64>, unit: &'static str) {
        theme::subheading(ui, title);
        let plot = self.plot(id, top, unit);
        let [line, _] = self.lines(id, |s| Some((value(s), 0.0)));
        plot.show(ui, |p| {
            p.line(Line::new("", PlotPoints::Borrowed(line)).color(SINGLE).width(1.5));
        });
    }
}
