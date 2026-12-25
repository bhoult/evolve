//! What has just happened, said in a few words over the bottom of the picture for some seconds,
//! and kept with its time in the right panel's list. The simulation reports in whole file paths
//! and to the terminal; here it's cut to what somebody at the screen wants to know, and a save is
//! followed from the asking until it's on the disk, which for a big world takes a while.

use std::collections::VecDeque;

use bevy::prelude::Resource;
use bevy_egui::egui;

use crate::theme;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// Something in the world.
    World,
    /// What came of something asked for: a save, a recording, a picture.
    Answer,
    /// Something went wrong.
    Trouble,
    /// How to begin, for somebody new.
    Hint,
}

impl Kind {
    fn of(text: &str) -> Self {
        let starts = |of: &[&str]| of.iter().any(|s| text.starts_with(s));
        if starts(&["Save failed", "Autosave failed", "Not autosaving", "Load failed", "New world failed", "Recording failed", "Couldn't", "Zoo: "]) && !text.contains(" deleted") || text.contains("with an error") {
            Kind::Trouble
        } else if starts(&["Saved ", "Loaded ", "Recording", "Picture", "New world", "No quick save", "Nothing to follow", "Still saving"]) {
            Kind::Answer
        } else {
            Kind::World
        }
    }

    /// Seconds it's shown.
    fn shown(self) -> f64 {
        match self {
            Kind::World => 7.0,
            Kind::Answer => 10.0,
            Kind::Trouble => 25.0,
            Kind::Hint => 30.0,
        }
    }
}

struct Item {
    /// As it's shown, and as it was reported.
    text: String,
    full: String,
    kind: Kind,
    at: f64,
    /// How many like it came right after one another.
    times: u32,
}

/// A save asked for that isn't on the disk yet.
struct Saving {
    name: String,
    since: f64,
}

/// How the world on screen is kept.
#[derive(Clone, PartialEq, Debug)]
enum Kept {
    Saved { name: String, at: f64 },
    Loaded { at: f64 },
    /// A new world, never saved.
    Begun { at: f64 },
}

#[derive(Resource, Default)]
pub struct News {
    /// Newest last.
    items: VecDeque<Item>,
    /// The world's own events, as of the last look.
    seen: Vec<String>,
    /// The recorder's latest word, already passed on.
    recorder: String,
    saving: Option<Saving>,
    kept: Option<Kept>,
    /// How long the last save took from the asking, s.
    took: Option<f64>,
}

/// A save not heard of for this long, s, is taken for done: its word was lost among others.
const FORGET_SAVE: f64 = 300.0;
/// How many are kept for the list.
const KEPT: usize = 30;
/// How many are shown over the picture at once.
const SHOWN: usize = 3;

/// The events in `now` that weren't in `before`: the simulation keeps the last few, dropping the
/// oldest as new ones come, and may say the same thing twice.
fn fresh<'a>(before: &[String], now: &'a [String]) -> &'a [String] {
    // The old ones still there are the end of `before` and the start of `now`: as many as can be.
    let kept = (0..=before.len().min(now.len())).rev().find(|&k| before[before.len() - k..] == now[..k]).unwrap_or(0);
    &now[kept..]
}

/// The name a saved world goes by: its file's, without the folder and the ending.
pub fn world_name(path: &str) -> String {
    let file = path.rsplit('/').next().unwrap_or(path);
    file.strip_suffix(".evo").unwrap_or(file).to_string()
}

/// A size in megabytes, said in MB or GB.
pub fn size_text(mb: f64) -> String {
    if mb >= 1000.0 { format!("{:.1} GB", mb / 1000.0) } else if mb >= 10.0 { format!("{mb:.0} MB") } else { format!("{mb:.1} MB") }
}

/// `text` with every file in it cut to its name.
fn without_folders(text: &str) -> String {
    let short = |word: &str| match word.rfind('/') {
        Some(k) if word.starts_with('/') && k + 1 < word.len() => word[k + 1..].to_string(),
        _ => word.to_string(),
    };
    text.split(' ').map(short).collect::<Vec<_>>().join(" ")
}

/// What the simulation or the recorder reports, in the words shown on screen.
fn short(full: &str) -> String {
    if let Some(path) = full.strip_prefix("Loaded /") {
        return format!("Loaded {}", world_name(path));
    }
    // Saved /…/world.evo (3571.5 MB; the world waited 2.1 s, writing took 12.4 s more)
    if let Some((path, rest)) = full.strip_prefix("Saved ").and_then(|r| r.rsplit_once(" ("))
        && let Some(mb) = rest.split(' ').next().and_then(|n| n.parse::<f64>().ok())
    {
        return format!("Saved {}, {}", world_name(path), size_text(mb));
    }
    if let Some(files) = full.strip_prefix("Recording saved: ") {
        let first = files.split(", ").next().unwrap_or(files);
        let folder = first.rsplit('/').nth(1).unwrap_or_default();
        let names: Vec<&str> = files.split(", ").map(|f| f.rsplit('/').next().unwrap_or(f)).collect();
        return format!("Recording saved in {folder}: {}", names.join(", "));
    }
    without_folders(full)
}

/// Whether two say the same but for their numbers.
fn alike(a: &str, b: &str) -> bool {
    let plain = |s: &str| s.chars().filter(|c| !c.is_ascii_digit()).collect::<String>();
    plain(a) == plain(b)
}

impl News {
    /// Says something.
    pub fn tell(&mut self, full: impl Into<String>, now: f64) {
        let full = full.into();
        let (text, kind) = (short(&full), Kind::of(&full));
        // A run of the same (every creature whose brain was cut down) stays one line.
        if let Some(last) = self.items.back_mut()
            && now - last.at < kind.shown()
            && alike(&last.text, &text)
        {
            (last.text, last.full, last.at, last.times) = (text, full, now, last.times + 1);
            return;
        }
        self.items.push_back(Item { text, full, kind, at: now, times: 1 });
        if self.items.len() > KEPT {
            self.items.pop_front();
        }
    }

    /// The first words to somebody who has never saved a world: what there is to do.
    pub fn greet(&mut self, now: f64) {
        let text = "Click a creature to see how it's doing.   C: be shown around.   H: the guide.".to_string();
        self.items.push_back(Item { full: text.clone(), text, kind: Kind::Hint, at: now, times: 1 });
    }

    /// The app ended last time without anybody choosing to, and saved the world on the way: where
    /// it is.
    pub fn rescued(&mut self, name: &str, age: &str, now: f64) {
        let text = format!("evolve ended unexpectedly, but saved your world {age}: load \"{name}\" under Save / Load");
        self.items.push_back(Item { full: text.clone(), text, kind: Kind::Trouble, at: now, times: 1 });
    }

    /// The first words have done their work once a creature is picked: they go.
    pub fn greeted(&mut self) {
        self.items.retain(|i| i.kind != Kind::Hint);
    }

    /// Takes in what the world has said since the last look.
    pub fn follow(&mut self, events: &[String], now: f64) {
        let new: Vec<String> = fresh(&self.seen, events).to_vec();
        if new.is_empty() {
            return;
        }
        self.seen = events.to_vec();
        for e in new {
            if e.starts_with("Saved ") {
                let asked = self.saving.take();
                self.took = asked.as_ref().map(|s| now - s.since).or(self.took);
                let name = e.strip_prefix("Saved ").and_then(|r| r.rsplit_once(" (")).map_or("a file".into(), |(p, _)| world_name(p));
                self.kept = Some(Kept::Saved { name, at: now });
            } else if e.starts_with("Save failed") {
                self.saving = None;
            } else if e.starts_with("Loaded /") {
                self.kept = Some(Kept::Loaded { at: now });
            } else if e == "New world" {
                self.kept = Some(Kept::Begun { at: now });
            }
            self.tell(e, now);
        }
    }

    /// Passes on what the recorder has to say. That it has started, its red button shows; said
    /// over the picture it would be in the film.
    pub fn follow_recorder(&mut self, notice: Option<&str>, now: f64) {
        if let Some(n) = notice.filter(|n| *n != self.recorder) {
            self.recorder = n.to_string();
            if !n.starts_with("Recording to ") {
                self.tell(n, now);
            }
        }
    }

    /// A save was asked for. False, and nothing should be sent, while the last one is still on its
    /// way: the world would stand still until that was written.
    pub fn save_asked(&mut self, path: &std::path::Path, now: f64) -> bool {
        if let Some(s) = self.saving.as_ref().filter(|_| self.is_saving(now)) {
            let text = format!("Still saving {}", s.name);
            self.tell(text, now);
            return false;
        }
        self.saving = Some(Saving { name: world_name(&path.to_string_lossy()), since: now });
        true
    }

    pub fn is_saving(&self, now: f64) -> bool {
        self.saving.as_ref().is_some_and(|s| now - s.since < FORGET_SAVE)
    }

    /// How the save under way is getting on, once it's worth a word.
    pub fn saving_text(&self, now: f64) -> Option<String> {
        let s = self.saving.as_ref().filter(|_| self.is_saving(now))?;
        let so_far = now - s.since;
        let last = self.took.filter(|t| *t > 3.0).map(|t| format!(" (the last one took {t:.0} s)")).unwrap_or_default();
        (so_far > 0.7).then(|| format!("Writing {} to disk… {so_far:.0} s{last}", s.name))
    }

    /// How long the world on screen has gone on without being on the disk, s.
    pub fn unsaved_for(&self, now: f64) -> f64 {
        match &self.kept {
            Some(Kept::Saved { at, .. } | Kept::Loaded { at } | Kept::Begun { at }) => now - at,
            None => now,
        }
    }

    /// Whether the world on screen can be had back, for the questions asked before it goes.
    pub fn kept_text(&self, now: f64) -> String {
        match &self.kept {
            Some(Kept::Saved { name, at }) => format!("It was last saved {}, as {name}.", crate::ui::ago((now - at) as u64)),
            Some(Kept::Loaded { at }) => format!("It hasn't been saved since it was loaded, {}.", crate::ui::ago((now - at) as u64)),
            Some(Kept::Begun { .. }) | None => "It hasn't been saved.".into(),
        }
    }

    /// The latest over the bottom of the picture, for a while. With `watching` (the director's
    /// clean screen) only what was asked for and what went wrong, and higher, off its captions.
    pub fn show(&self, ctx: &egui::Context, now: f64, watching: bool, raised: bool) {
        let fade = |i: &Item| ((now - i.at) / 0.15).min((i.at + i.kind.shown() - now) / 1.0).clamp(0.0, 1.0) as f32;
        let mut lines: Vec<(String, egui::Color32, f32)> = self
            .items
            .iter()
            .filter(|i| fade(i) > 0.0 && !(watching && i.kind == Kind::World))
            .map(|i| {
                let color = if i.kind == Kind::Trouble { theme::CORAL } else { theme::TEXT };
                (i.shown_text(), color, fade(i))
            })
            .collect();
        lines.drain(..lines.len().saturating_sub(SHOWN));
        if let Some(t) = self.saving_text(now) {
            lines.push((t, theme::BRASS, 1.0));
        }
        if lines.is_empty() {
            return;
        }
        // Painted, not made of controls: nothing over the world may catch the mouse.
        let mut paint = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("news")));
        let (full, free) = (ctx.content_rect(), ctx.available_rect());
        let pad = egui::vec2(14.0, 6.0);
        let mut foot = free.bottom() - if raised { 130.0 } else { 14.0 };
        let windows: Vec<egui::Rect> = ctx.memory(|m| {
            let windows = m.areas().visible_layer_ids().into_iter().filter(|l| l.order == egui::Order::Middle);
            windows.filter_map(|l| m.area_rect(l.id)).filter(|r| r.bottom() > foot - 90.0 && r.top() < foot).collect()
        });
        let open = widest_gap(free.x_range(), windows.iter().map(|r| r.x_range()));
        // As wide as the open part of the picture, or somewhat over the panels in a small window.
        let widest = (open.span() - 40.0).max(360.0).min(full.width() - 40.0);
        for (text, color, alpha) in lines.into_iter().rev() {
            let galley = paint.layout(text, egui::FontId::proportional(14.0), color, widest - 2.0 * pad.x);
            let size = galley.size() + 2.0 * pad;
            let left = (open.center() - 0.5 * size.x).clamp(full.left() + 8.0, (full.right() - 8.0 - size.x).max(full.left() + 8.0));
            let slip = egui::Rect::from_min_size(egui::pos2(left, foot - size.y), size);
            paint.set_opacity(alpha);
            paint.rect(slip, 9.0, theme::SLIP, egui::Stroke::new(1.0, theme::SLIP_EDGE), egui::StrokeKind::Inside);
            paint.galley(slip.min + pad, galley, color);
            foot = slip.top() - 5.0;
        }
    }

    #[cfg(test)]
    pub fn latest(&self) -> &str {
        self.items.back().map_or("", |i| &i.text)
    }

    /// Everything lately, newest first, each with how long ago; the whole of it by hovering.
    pub fn list(&self, ui: &mut egui::Ui, now: f64) {
        if self.items.is_empty() {
            theme::note(ui, "Nothing yet.");
        }
        for i in self.items.iter().rev() {
            let color = if i.kind == Kind::Trouble { theme::CORAL } else { theme::TEXT };
            ui.horizontal_top(|ui| {
                ui.allocate_ui_with_layout(egui::vec2(74.0, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                    ui.set_width(74.0);
                    ui.label(egui::RichText::new(crate::ui::ago((now - i.at) as u64)).small().color(theme::DIM));
                });
                ui.add(egui::Label::new(egui::RichText::new(i.shown_text()).small().color(color)).wrap()).on_hover_text(&i.full);
            });
        }
    }
}

/// The widest stretch of `free` with none of the `windows` over it, so that news doesn't cover
/// what's being read; all of `free` when none has room for a line of it.
fn widest_gap(free: egui::Rangef, windows: impl Iterator<Item = egui::Rangef>) -> egui::Rangef {
    let mut taken: Vec<egui::Rangef> = windows.collect();
    taken.sort_by(|a, b| a.min.total_cmp(&b.min));
    let mut best = egui::Rangef::new(free.min, free.min);
    let mut from = free.min;
    for w in taken.iter().chain([&egui::Rangef::new(free.max, free.max)]) {
        let to = w.min.min(free.max);
        if to - from > best.span() {
            best = egui::Rangef::new(from, to);
        }
        from = from.max(w.max);
    }
    if best.span() < 300.0 { free } else { best }
}

impl Item {
    fn shown_text(&self) -> String {
        if self.times > 1 { format!("{} (and {} more)", self.text, self.times - 1) } else { self.text.clone() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(of: &[&str]) -> Vec<String> {
        of.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn only_new_events_are_news() {
        let was = all(&["a", "b", "b"]);
        assert_eq!(fresh(&was, &was), &[] as &[String]);
        assert_eq!(fresh(&was, &all(&["a", "b", "b", "b"])), all(&["b"]).as_slice());
        // The oldest were dropped to make room.
        assert_eq!(fresh(&was, &all(&["b", "b", "c", "d"])), all(&["c", "d"]).as_slice());
        assert_eq!(fresh(&was, &all(&["x", "y"])), all(&["x", "y"]).as_slice());
        assert_eq!(fresh(&[], &was).len(), 3);
    }

    #[test]
    fn reports_are_cut_to_what_matters() {
        let s = "Saved /home/me/.local/share/evolve/saves/my world.evo (3571.5 MB; the world waited 2.1 s, writing took 12.4 s more)";
        assert_eq!(short(s), "Saved my world, 3.6 GB");
        assert_eq!(short("Loaded /home/me/saves/old one.evo"), "Loaded old one");
        assert_eq!(short("Loaded a save from an older version: creatures were rebuilt from their genomes"), "Loaded a save from an older version: creatures were rebuilt from their genomes");
        assert_eq!(short("Load failed: open /home/me/saves/quicksave.evo: No such file"), "Load failed: open quicksave.evo: No such file");
        assert_eq!(short("Recording saved: /home/me/Videos/evolve-1.mp4, /home/me/Videos/evolve-1-2.mp4"), "Recording saved in Videos: evolve-1.mp4, evolve-1-2.mp4");
        assert_eq!(short("A meteor strikes"), "A meteor strikes");
        assert_eq!((size_text(2.05), size_text(412.3), size_text(3571.5)), ("2.0 MB".into(), "412 MB".into(), "3.6 GB".into()));
    }

    #[test]
    fn a_save_is_followed_until_it_is_written() {
        let mut n = News::default();
        assert_eq!(n.kept_text(5.0), "It hasn't been saved.");
        let path = std::path::Path::new("/s/quicksave.evo");
        assert!(n.save_asked(path, 10.0));
        assert!(!n.save_asked(path, 11.0), "one at a time");
        assert_eq!(n.saving_text(10.2), None, "a small world is saved before it's worth a word");
        assert_eq!(n.saving_text(18.0).unwrap(), "Writing quicksave to disk… 8 s");
        n.follow(&all(&["Saved /s/quicksave.evo (3571.5 MB; the world waited 2.1 s, writing took 12.4 s more)"]), 25.0);
        assert!(!n.is_saving(30.0) && n.saving_text(30.0).is_none());
        assert_eq!(n.kept_text(85.0), "It was last saved 60 s ago, as quicksave.");
        // The next one says how long it may take.
        assert!(n.save_asked(path, 100.0));
        assert_eq!(n.saving_text(104.0).unwrap(), "Writing quicksave to disk… 4 s (the last one took 15 s)");
        let mut events = n.seen.clone();
        events.push("Save failed: write /s/quicksave.evo: No space left on device".into());
        n.follow(&events, 110.0);
        assert!(!n.is_saving(110.0));
        let last = n.items.back().unwrap();
        assert_eq!((last.kind, last.text.as_str()), (Kind::Trouble, "Save failed: write quicksave.evo: No space left on device"));
        assert!(n.kept_text(110.0).starts_with("It was last saved 85 s ago"), "the older one is still there");
        // A word that got lost doesn't put an end to saving.
        assert!(n.save_asked(path, 200.0) && !n.save_asked(path, 400.0));
        assert!(n.save_asked(path, 501.0));
    }

    #[test]
    fn what_closing_would_lose() {
        let mut n = News::default();
        assert_eq!(n.unsaved_for(400.0), 400.0, "a new world, since the start");
        n.follow(&all(&["Loaded /s/a.evo"]), 500.0);
        assert_eq!(n.unsaved_for(560.0), 60.0);
        n.follow(&all(&["Loaded /s/a.evo", "Saved /s/a.evo (7.8 MB; the world waited 0.1 s, writing took 0.1 s more)"]), 900.0);
        assert_eq!(n.unsaved_for(905.0), 5.0);
        // Another world takes its place while it's still being written: the save was the old one's.
        assert!(n.save_asked(std::path::Path::new("/s/b.evo"), 1000.0));
        let mut events = n.seen.clone();
        events.extend(all(&["Saved /s/b.evo (7.8 MB; the world waited 0.1 s, writing took 9.0 s more)", "New world"]));
        n.follow(&events, 1010.0);
        assert!(!n.is_saving(1010.0));
        assert_eq!(n.kept_text(1010.0), "It hasn't been saved.");
    }

    #[test]
    fn a_run_of_the_same_news_is_one_line() {
        let mut n = News::default();
        for id in 0..40 {
            n.tell(format!("creature #{id}'s brain was trimmed to fit the GPU"), id as f64 * 0.1);
        }
        assert_eq!(n.items.len(), 1);
        assert_eq!(n.items[0].shown_text(), "creature #39's brain was trimmed to fit the GPU (and 39 more)");
        n.tell("A meteor strikes", 5.0);
        n.tell("creature #7's brain was trimmed to fit the GPU", 5.0);
        assert_eq!(n.items.len(), 3);
    }

    #[test]
    fn the_greeting_goes_once_a_creature_is_picked() {
        let mut n = News::default();
        n.greet(1.0);
        n.tell("A meteor strikes", 2.0);
        n.greeted();
        assert_eq!(n.items.iter().map(|i| i.text.as_str()).collect::<Vec<_>>(), ["A meteor strikes"]);
    }

    #[test]
    fn news_keeps_off_the_windows() {
        let r = egui::Rangef::new;
        let gap = |w: &[egui::Rangef]| widest_gap(r(300.0, 1200.0), w.iter().copied());
        assert_eq!(gap(&[]), r(300.0, 1200.0));
        assert_eq!(gap(&[r(310.0, 600.0)]), r(600.0, 1200.0), "beside the inspector");
        assert_eq!(gap(&[r(900.0, 1300.0), r(310.0, 500.0)]), r(500.0, 900.0), "between two");
        assert_eq!(gap(&[r(310.0, 700.0), r(650.0, 1100.0)]), r(300.0, 1200.0), "no room beside them");
    }

    #[test]
    fn a_recording_beginning_is_not_said_in_its_own_picture() {
        let mut n = News::default();
        n.follow_recorder(Some("Recording to /home/me/Videos/a.mp4"), 1.0);
        assert!(n.items.is_empty());
        for _ in 0..3 {
            n.follow_recorder(Some("Recording saved: /home/me/Videos/a.mp4"), 2.0);
        }
        assert_eq!(n.items.len(), 1);
    }
}
