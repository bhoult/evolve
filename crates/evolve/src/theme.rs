//! How the interface looks: one palette, type scale and set of parts for every panel and window,
//! so they read as one instrument. Lagoon-dark glass over the island, pale lichen text, and brass
//! for the one accent: what's lit, picked or changed. Orange and blue are left to the brain's
//! signals, which mean something.

use bevy_egui::egui::{
    self, Align, Align2, Color32, CornerRadius, FontFamily, FontId, Frame, Layout, Margin, Pos2, Rect, RichText, Sense, Shadow, Stroke,
    TextStyle, Vec2, pos2, text::{LayoutJob, TextFormat}, vec2,
};
use bevy_egui::{EguiContexts, egui::epaint::Shape};
use egui_plot::PlotPoint;

/// Text, brightest first: titles, reading, and labels and notes.
pub const BRIGHT: Color32 = Color32::from_rgb(249, 251, 243);
pub const TEXT: Color32 = Color32::from_rgb(222, 229, 217);
pub const DIM: Color32 = Color32::from_rgb(163, 183, 175);
/// The one accent.
pub const BRASS: Color32 = Color32::from_rgb(227, 184, 97);
/// Something wrong, or red by custom (recording).
pub const CORAL: Color32 = Color32::from_rgb(236, 112, 92);
pub const LEAF: Color32 = Color32::from_rgb(126, 190, 112);
pub const SKY: Color32 = Color32::from_rgb(108, 178, 224);
pub const MIST: Color32 = Color32::from_rgb(170, 214, 214);
pub const VIOLET: Color32 = Color32::from_rgb(182, 152, 228);

/// Glass, from the wells sunk into it to the buttons standing on it.
pub const WELL: Color32 = Color32::from_rgb(9, 21, 24);
const RAISED: Color32 = Color32::from_rgb(35, 60, 64);
const HOVER: Color32 = Color32::from_rgb(47, 78, 82);
const LINE: Color32 = Color32::from_rgb(49, 78, 81);
/// What's lit: brass deep enough for pale text to read on.
const LIT: Color32 = Color32::from_rgb(98, 76, 32);
const ON_LIT: Color32 = Color32::from_rgb(255, 235, 188);

/// Behind a name pointed out in the world.
pub const TAG: Color32 = glass(225);

/// Behind a line of news and round it: it may lie over a window's text, so nothing shows through.
pub const SLIP: Color32 = glass(255);
pub const SLIP_EDGE: Color32 = LINE;

const fn glass(alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied_const(17, 35, 39, alpha)
}

/// Sets the look up, once: egui keeps it.
pub fn install(mut contexts: EguiContexts, mut done: bevy::prelude::Local<bool>) -> bevy::prelude::Result {
    if !*done {
        apply(contexts.ctx_mut()?);
        *done = true;
    }
    Ok(())
}

pub(crate) fn apply(ctx: &egui::Context) {
    // One look, whatever the desktop's.
    ctx.set_theme(egui::Theme::Dark);
    let mut style = (*ctx.style_of(egui::Theme::Dark)).clone();
    let font = |size: f32| FontId::new(size, FontFamily::Proportional);
    style.text_styles = [
        (TextStyle::Small, font(12.0)),
        (TextStyle::Body, font(14.0)),
        (TextStyle::Button, font(14.0)),
        (TextStyle::Heading, font(18.0)),
        (TextStyle::Monospace, FontId::new(13.0, FontFamily::Monospace)),
    ]
    .into();

    let s = &mut style.spacing;
    s.item_spacing = vec2(7.0, 5.0);
    s.button_padding = vec2(7.0, 2.0);
    s.interact_size = vec2(44.0, 22.0);
    s.window_margin = Margin::same(12);
    s.menu_margin = Margin::same(8);
    s.slider_rail_height = 5.0;
    s.icon_width = 15.0;
    s.icon_spacing = 6.0;
    s.tooltip_width = 380.0;
    // Room of their own for scroll bars, so they don't lie over the values at the right.
    s.scroll.floating_allocated_width = 8.0;

    let v = &mut style.visuals;
    v.selection.bg_fill = LIT;
    v.selection.stroke = Stroke::new(1.0, ON_LIT);
    v.hyperlink_color = BRASS;
    v.warn_fg_color = BRASS;
    v.error_fg_color = CORAL;
    v.weak_text_color = Some(DIM);
    v.faint_bg_color = Color32::from_rgba_unmultiplied(190, 230, 220, 9);
    v.extreme_bg_color = WELL;
    v.code_bg_color = WELL;
    v.panel_fill = glass(246);
    // Solid, unlike what lies over the world: text showing through text can't be read. Menus and
    // tooltips use this too.
    v.window_fill = glass(255);
    v.window_stroke = Stroke::new(1.0, LINE);
    v.window_corner_radius = CornerRadius::same(10);
    v.menu_corner_radius = CornerRadius::same(8);
    v.window_shadow = Shadow { offset: [0, 6], blur: 20, spread: 0, color: Color32::from_black_alpha(90) };
    v.popup_shadow = Shadow { offset: [0, 4], blur: 12, spread: 0, color: Color32::from_black_alpha(80) };
    v.text_cursor.stroke.color = BRASS;
    v.slider_trailing_fill = true;
    v.indent_has_left_vline = false;
    let w = &mut v.widgets;
    for (state, fill, edge, text) in [
        (&mut w.noninteractive, glass(255), LINE, TEXT),
        (&mut w.inactive, RAISED, LINE, TEXT),
        (&mut w.hovered, HOVER, DIM, BRIGHT),
        // Pressed, and reached with the keyboard: ringed in brass.
        (&mut w.active, HOVER, BRASS, BRIGHT),
        (&mut w.open, RAISED, LINE, BRIGHT),
    ] {
        state.bg_fill = fill;
        state.weak_bg_fill = fill;
        state.bg_stroke = Stroke::new(1.0, edge);
        state.fg_stroke = Stroke::new(1.0, text);
        state.corner_radius = CornerRadius::same(5);
        state.expansion = 0.0;
    }
    ctx.set_style_of(egui::Theme::Dark, style);
}

/// The toolbar's frame, across the top of the screen.
pub fn bar_frame() -> Frame {
    Frame::new().fill(glass(246)).inner_margin(Margin::symmetric(10, 6))
}

/// A side panel's frame: a sheet of glass with the island showing round it.
pub fn panel_frame() -> Frame {
    Frame::new()
        .fill(glass(246))
        .stroke(Stroke::new(1.0, LINE))
        .corner_radius(10.0)
        .inner_margin(Margin { left: 12, right: 6, top: 10, bottom: 8 })
        .outer_margin(Margin::same(6))
}

/// What lies straight over the world (the clock, captions, notices): lighter glass.
pub fn overlay_frame() -> Frame {
    Frame::new().fill(glass(240)).corner_radius(10.0).inner_margin(Margin::symmetric(14, 7))
}

/// Whether the director's bar, at the left, reaches the middle of the top of the screen.
pub fn narrow(ctx: &egui::Context) -> bool {
    ctx.content_rect().width() < 1060.0
}

/// How far down from the top of the screen the clock (and the director's bar, where it's in the
/// way) reaches in the director's view, with a gap: where notices may start.
pub fn below_clock(ctx: &egui::Context) -> f32 {
    if narrow(ctx) { 92.0 } else { 58.0 }
}

/// Where a window opens. The creature's windows (inspector, genome, brain) sit side by side with
/// the creature in view, and Reports and Computer do too. Any can be moved anywhere below the
/// toolbar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Inspector,
    Genome,
    Brain,
    Left,
    Middle,
    Right,
}

/// A window's margins, both sides, and its title bar.
const CHROME: Vec2 = vec2(26.0, 71.0);
/// The strip of island round the panels, and round the windows.
const EDGE: f32 = 6.0;
const GAP: f32 = 8.0;
const INSPECTOR_WIDTH: f32 = 350.0;
/// Reports makes room for Computer beside it.
pub const REPORTS_WIDTH: f32 = 760.0;
const COMPUTER_WIDTH: f32 = 500.0;
/// How much of the view the creature's windows leave open between them where there's room.
const OPEN_VIEW: f32 = 480.0;

/// Where a window opens and how big its contents are, on a screen `full` of which the panels
/// leave `free`. Beside the panels when there's room; else right over a whole panel, from its top
/// to its bottom, as half a panel's text sticking out from under a window reads as a fault. A
/// wanted height of 0 is as high as its contents.
fn placed(full: Rect, free: Rect, place: Place, want: Vec2) -> (Pos2, Vec2) {
    let (left_end, right_end) = (full.left() + EDGE, full.right() - EDGE);
    let top = free.top() + EDGE;
    let height = want.y.min((free.bottom() - EDGE - top - CHROME.y).max(160.0));
    let brain_width = (full.width() * 0.375).clamp(480.0, 600.0);
    let inspector_outer = INSPECTOR_WIDTH + CHROME.x;
    let creature_fits = free.width() >= inspector_outer + brain_width + CHROME.x + OPEN_VIEW;
    let brain_left = if creature_fits { free.right() - EDGE } else { right_end } - brain_width - CHROME.x;
    // Beside the parameters if that leaves the middle of the view clear, else over them.
    let beside = free.left() + EDGE + inspector_outer + 30.0 <= full.center().x;
    let inspector_left = if beside { free.left() + EDGE } else { left_end };
    // Reports and Computer, judged together so they agree on whether both fit.
    let graphs_fit = free.width() >= REPORTS_WIDTH + COMPUTER_WIDTH + 2.0 * (CHROME.x + GAP);
    let (left, width) = match place {
        Place::Inspector => (inspector_left, INSPECTOR_WIDTH),
        Place::Brain => (brain_left, brain_width),
        Place::Genome => {
            let after = inspector_left + inspector_outer + GAP;
            let (from, to) = if after + want.x + CHROME.x + 30.0 <= full.center().x {
                (after, brain_left - GAP)
            } else if beside {
                (left_end, inspector_left - GAP)
            } else {
                (after, brain_left - GAP)
            };
            // No room between the two: over the inspector it's opened from, clear of the brain.
            let from = if to - from - CHROME.x < 260.0 { left_end } else { from };
            (from, (to - from - CHROME.x).clamp(260.0, want.x.max(260.0)))
        }
        Place::Left => {
            let most = full.width() - 2.0 * (EDGE + CHROME.x) - COMPUTER_WIDTH - GAP;
            (if graphs_fit { free.left() + EDGE } else { left_end }, want.x.min(most))
        }
        Place::Middle => {
            let outer = want.x + CHROME.x;
            if outer + 2.0 * EDGE <= free.width() {
                (free.center().x - outer / 2.0, want.x)
            } else if left_end + outer + EDGE <= free.right() {
                (left_end, want.x)
            } else {
                (left_end, right_end - left_end - CHROME.x)
            }
        }
        Place::Right => {
            let w = want.x.min(COMPUTER_WIDTH);
            (if graphs_fit { free.right() - EDGE } else { right_end } - w - CHROME.x, w)
        }
    };
    (pos2(left, top).round(), vec2(width, height).round())
}

/// How many sizes the screen has settled at (after a moment without change, not at every step of
/// a drag).
fn screen_sizes(ctx: &egui::Context) -> u32 {
    #[derive(Clone, Copy)]
    struct Seen {
        settled: Vec2,
        latest: Vec2,
        since: f64,
        count: u32,
    }
    let (size, now) = (ctx.content_rect().size(), ctx.input(|i| i.time));
    ctx.data_mut(|d| {
        let seen = d.get_temp_mut_or_insert_with(egui::Id::new("screen sizes"), || Seen { settled: size, latest: size, since: now, count: 0 });
        if seen.latest != size {
            (seen.latest, seen.since) = (size, now);
        } else if seen.settled != size && now - seen.since > 0.25 {
            seen.settled = size;
            seen.count += 1;
        }
        seen.count
    })
}

/// The id of the window called `name`: a new one once the screen has changed size, so the windows
/// open afresh where they fit now, rather than stay in a heap where they fitted before.
pub fn window_id(ctx: &egui::Context, name: &str) -> egui::Id {
    egui::Id::new((name, screen_sizes(ctx)))
}

/// A window that opens at `place`, with contents of `size` (height 0: as high as they are). Call
/// it after the panels, which it goes by.
pub fn window<'a>(ctx: &egui::Context, title: impl Into<egui::WidgetText>, place: Place, size: Vec2) -> egui::Window<'a> {
    let (full, free) = (ctx.content_rect(), ctx.available_rect());
    let (pos, size) = placed(full, free, place, size);
    // Held there whatever the screen does later: egui slides a window that no longer fits up.
    let below_toolbar = Rect::from_min_max(pos2(full.left(), free.top()), full.max);
    let title = title.into();
    let id = window_id(ctx, title.text());
    let mut w = egui::Window::new(title)
        .id(id)
        .default_pos(pos)
        .default_width(size.x)
        // Never bigger than the screen, also once the screen has shrunk: the title bar, and the
        // way to close it, would be out of reach.
        .max_size((below_toolbar.size() - CHROME).max(vec2(200.0, 120.0)))
        .constrain_to(below_toolbar);
    if size.y > 0.0 {
        w = w.default_height(size.y);
    }
    w
}

/// How high a list may be so the window it ends stays clear of the bottom of the screen.
pub fn room_below(ui: &egui::Ui, most: f32) -> f32 {
    (ui.ctx().available_rect().bottom() - ui.cursor().top() - EDGE - 14.0).clamp(120.0, most)
}

/// A part of a panel or window under its title, folded away with a click on the title. `id` keeps
/// it folded or open while a count in the title changes; `force` holds it open.
pub fn section(ui: &mut egui::Ui, id: impl std::hash::Hash, title: impl Into<String>, open: bool, force: bool, add: impl FnOnce(&mut egui::Ui)) {
    section_with(ui, id, title, "", open, force, add);
}

/// A `section` with something small in brass after its title.
pub fn section_with(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash,
    title: impl Into<String>,
    aside: &str,
    open: bool,
    force: bool,
    add: impl FnOnce(&mut egui::Ui),
) {
    ui.add_space(4.0);
    let mut text = LayoutJob::default();
    let part = |size: f32, color: Color32| TextFormat { valign: Align::Center, ..TextFormat::simple(FontId::proportional(size), color) };
    text.append(&title.into(), 0.0, part(16.0, BRIGHT));
    if !aside.is_empty() {
        text.append(aside, 8.0, part(12.0, BRASS));
    }
    egui::CollapsingHeader::new(text)
        .id_salt(id)
        .default_open(open)
        .open(force.then_some(true))
        .show_unindented(ui, |ui| {
            add(ui);
            ui.add_space(4.0);
        });
}

/// A title inside a window or a page.
pub fn subheading(ui: &mut egui::Ui, title: impl Into<String>) -> egui::Response {
    ui.add_space(6.0);
    ui.label(RichText::new(title.into()).size(15.0).color(BRIGHT))
}

/// A quiet line of explanation.
pub fn note(ui: &mut egui::Ui, text: impl Into<String>) -> egui::Response {
    ui.add(egui::Label::new(RichText::new(text.into()).small().color(DIM)).wrap())
}

/// What a column of a table holds.
pub fn column_title(ui: &mut egui::Ui, text: &str) -> egui::Response {
    ui.label(RichText::new(text).small().color(DIM))
}

/// One fact: its name, and its value beside it, wrapped to fit so a long one can't push the panel
/// wider.
pub fn fact(ui: &mut egui::Ui, name: &str, value: impl Into<String>) {
    const NAME: f32 = 114.0;
    ui.horizontal_top(|ui| {
        ui.spacing_mut().interact_size.y = 0.0;
        ui.allocate_ui_with_layout(vec2(NAME, 0.0), Layout::top_down(Align::Min), |ui| {
            ui.set_width(NAME);
            ui.add(egui::Label::new(RichText::new(name).color(DIM)).wrap());
        });
        ui.add(egui::Label::new(value.into()).wrap());
    });
}

/// A thin bar filled to `share` (0..1).
pub fn paint_bar(painter: &egui::Painter, rect: Rect, share: f32, color: Color32) {
    let round = rect.height() / 2.0;
    painter.rect_filled(rect, round, WELL);
    let share = share.clamp(0.0, 1.0);
    if share > 0.0 {
        let fill = Rect::from_min_size(rect.min, vec2((rect.width() * share).max(rect.height()), rect.height()));
        painter.rect_filled(fill, round, color);
    }
}

/// How full something is: its name, a bar, and the figure, each in line with the ones above.
pub fn meter(ui: &mut egui::Ui, name: &str, share: f32, value: String, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 18.0), Sense::hover());
    let font = TextStyle::Body.resolve(ui.style());
    let painter = ui.painter();
    let y = rect.center().y;
    painter.text(pos2(rect.left(), y), Align2::LEFT_CENTER, name, font.clone(), DIM);
    painter.text(pos2(rect.right(), y), Align2::RIGHT_CENTER, value, font, TEXT);
    let track = Rect::from_min_max(pos2(rect.left() + 92.0, y - 3.5), pos2((rect.right() - 84.0).max(rect.left() + 112.0), y + 3.5));
    paint_bar(painter, track, share, color);
}

/// The sky at a glance: the sun riding its arc from sunrise at the left to sunset at the right,
/// and at night the moon along the same way. `time` is the share of the day gone, 0.5 noon.
pub fn sky_dial(ui: &mut egui::Ui, time: f32) {
    let (rect, _) = ui.allocate_exact_size(vec2(44.0, 22.0), Sense::hover());
    let painter = ui.painter();
    let center = pos2(rect.center().x, rect.bottom() - 3.0);
    let radius = 15.0;
    let on_arc = |t: f32| {
        let a = std::f32::consts::PI * (1.0 - t);
        center + vec2(a.cos(), -a.sin()) * radius
    };
    let arc = (0..=20).map(|i| on_arc(i as f32 / 20.0)).collect();
    painter.add(Shape::line(arc, Stroke::new(1.0, DIM.gamma_multiply(0.75))));
    painter.line_segment([pos2(rect.left(), center.y), pos2(rect.right(), center.y)], Stroke::new(1.0, DIM));
    let day = (time - 0.25) * 2.0;
    if (0.0..1.0).contains(&day) {
        painter.circle_filled(on_arc(day), 7.5, BRASS.gamma_multiply(0.25));
        painter.circle_filled(on_arc(day), 4.5, BRASS);
    } else {
        painter.circle_filled(on_arc(((time - 0.75) * 2.0).rem_euclid(2.0)), 3.5, Color32::from_rgb(214, 226, 240));
    }
}

/// The world's clock in one row: the sky at a glance, the day (counting from the first) and the
/// time of day.
pub fn clock_row(ui: &mut egui::Ui, time: f32, day: impl std::fmt::Display) {
    let minutes = (time * 24.0 * 60.0) as u32;
    sky_dial(ui, time);
    ui.label(RichText::new(format!("Day {day}")).size(15.0).color(DIM));
    ui.label(RichText::new(format!("{:02}:{:02}", minutes / 60, minutes % 60)).size(19.0).color(BRIGHT));
}

/// What a graph's lines are, over the graph: a legend inside it hides the lines it names.
pub fn line_names<'a>(ui: &mut egui::Ui, names: impl IntoIterator<Item = (std::borrow::Cow<'a, str>, Color32)>) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        ui.spacing_mut().interact_size.y = 14.0;
        for (name, color) in names {
            let (rect, _) = ui.allocate_exact_size(vec2(12.0, 12.0), Sense::hover());
            ui.painter().line_segment([rect.left_center(), rect.right_center()], Stroke::new(3.0, color));
            ui.label(RichText::new(name).small());
            ui.add_space(8.0);
        }
    });
}

/// `line_names` that can be clicked: each line, and whether it's shown. Gives back the one clicked.
pub fn line_toggles(ui: &mut egui::Ui, names: impl IntoIterator<Item = (&'static str, Color32, bool)>) -> Option<&'static str> {
    let mut clicked = None;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        ui.spacing_mut().interact_size.y = 18.0;
        for (name, color, shown) in names {
            let galley = ui.painter().layout_no_wrap(name.into(), egui::TextStyle::Small.resolve(ui.style()), Color32::PLACEHOLDER);
            let (rect, resp) = ui.allocate_exact_size(vec2(17.0 + galley.size().x, 18.0), Sense::click());
            resp.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::Checkbox, true, shown, name));
            let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(if shown {
                "Click to hide this line: the scale then fits the others"
            } else {
                "Hidden. Click to show this line again"
            });
            let y = rect.center().y;
            let line = [egui::pos2(rect.left(), y), egui::pos2(rect.left() + 12.0, y)];
            let mut ink = if shown { ui.visuals().text_color() } else { DIM.gamma_multiply(0.7) };
            if resp.hovered() || resp.has_focus() {
                ink = BRIGHT;
            }
            let at = egui::pos2(rect.left() + 17.0, y - galley.size().y / 2.0);
            let across = [egui::pos2(at.x, y + 1.0), egui::pos2(at.x + galley.size().x, y + 1.0)];
            ui.painter().line_segment(line, Stroke::new(if shown { 3.0 } else { 1.0 }, if shown { color } else { color.gamma_multiply(0.5) }));
            ui.painter().galley(at, galley, ink);
            if !shown {
                ui.painter().line_segment(across, Stroke::new(1.0, ink));
            }
            if resp.clicked() {
                clicked = Some(name);
            }
        }
    });
    clicked
}

/// At most about `most` of `points`: the lowest and highest of each stretch, so peaks survive. A
/// graph a few hundred pixels wide needn't draw thousands of points every frame.
pub fn thin(points: Vec<PlotPoint>, most: usize) -> Vec<PlotPoint> {
    if points.len() <= most.max(4) {
        return points;
    }
    let stretch = (2 * points.len()).div_ceil(most.max(4));
    let mut out = Vec::with_capacity(most + 4);
    for part in points.chunks(stretch) {
        let by = |a: &(usize, &PlotPoint), b: &(usize, &PlotPoint)| a.1.y.total_cmp(&b.1.y);
        let lo = part.iter().enumerate().min_by(by).map_or(0, |p| p.0);
        let hi = part.iter().enumerate().max_by(by).map_or(0, |p| p.0);
        out.push(part[lo.min(hi)]);
        if lo != hi {
            out.push(part[lo.max(hi)]);
        }
    }
    // The ends stay where they were.
    if let (Some(first), Some(last)) = (points.first(), points.last()) {
        out.insert(0, *first);
        out.push(*last);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outer(full: Rect, free: Rect, place: Place) -> Rect {
        let (pos, size) = placed(full, free, place, vec2(760.0, 2000.0));
        Rect::from_min_size(pos, size + CHROME)
    }

    #[test]
    fn windows_open_clear_of_each_other() {
        for (size, side, bar) in [
            (vec2(4096.0, 2160.0), 372.0, 62.0),
            (vec2(1600.0, 900.0), 372.0, 62.0),
            (vec2(1280.0, 720.0), 302.0, 92.0),
        ] {
            let full = Rect::from_min_size(Pos2::ZERO, size);
            let free = Rect::from_min_max(pos2(side, bar), pos2(size.x - side, size.y - 50.0));
            for group in [&[Place::Inspector, Place::Genome, Place::Brain][..], &[Place::Left, Place::Right][..]] {
                for (i, &a) in group.iter().enumerate() {
                    let r = outer(full, free, a);
                    assert!(full.contains_rect(r), "{a:?} fits {size}: {r}");
                    assert!(r.top() >= bar, "{a:?} is below the toolbar");
                    // Over the whole width of a side panel or clear of it, never over a part.
                    for (l, right) in [(EDGE, side - EDGE), (size.x - side + EDGE, size.x - EDGE)] {
                        let (clear, over) = (r.right() <= l || r.left() >= right, r.left() <= l && r.right() >= right);
                        assert!(clear || over, "{a:?} cuts a panel on {size}: {r}");
                    }
                    for &b in &group[i + 1..] {
                        assert!(!r.intersects(outer(full, free, b)), "{a:?} and {b:?} on {size}");
                    }
                }
            }
        }
    }

    #[test]
    fn genome_leaves_the_brain_clear_on_a_small_screen() {
        let full = Rect::from_min_size(Pos2::ZERO, vec2(1024.0, 663.0));
        let free = Rect::from_min_max(pos2(302.0, 92.0), pos2(722.0, 613.0));
        let (genome, brain) = (outer(full, free, Place::Genome), outer(full, free, Place::Brain));
        assert!(full.contains_rect(genome) && !genome.intersects(brain), "{genome} {brain}");
    }

    #[test]
    fn big_windows_cover_whole_panels() {
        let full = Rect::from_min_size(Pos2::ZERO, vec2(1600.0, 900.0));
        let free = Rect::from_min_max(pos2(372.0, 62.0), pos2(1228.0, 850.0));
        for (want, left, right) in [(480.0, 372.0, 1228.0), (1000.0, EDGE, 1228.0), (1300.0, EDGE, 1600.0 - EDGE)] {
            let (pos, size) = placed(full, free, Place::Middle, vec2(want, 0.0));
            assert!(pos.x >= left && pos.x + size.x + CHROME.x <= right, "{want}: {pos:?} {size:?}");
        }
    }

    #[test]
    fn thinning_keeps_peaks_and_ends() {
        let mut points: Vec<PlotPoint> = (0..5000).map(|i| PlotPoint::new(i as f64, 1.0)).collect();
        points[2345].y = 9.0;
        points[3456].y = -9.0;
        let thinned = thin(points, 500);
        assert!(thinned.len() <= 504, "{}", thinned.len());
        assert!(thinned.iter().any(|p| p.y == 9.0) && thinned.iter().any(|p| p.y == -9.0));
        assert_eq!((thinned[0].x, thinned[thinned.len() - 1].x), (0.0, 4999.0));
        assert!(thinned.windows(2).all(|w| w[0].x <= w[1].x));
    }
}
