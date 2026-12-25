//! A curtain over the world until the graphics card is ready to draw all of it.
//!
//! What's drawn needs its shaders prepared by the driver first, which goes on beside the first
//! frames: a second or so, and several the first time a new version starts (after that the driver
//! has them on the disk). Until then the island was shown in pieces: trees in the air over ground
//! that wasn't there yet. The panels are there from the start; only the view waits.
//!
//! A world loaded at the start is waited for too: a big one takes ten seconds to read, and until
//! then there's only sea, which doesn't ask for the shaders of land.

use std::sync::atomic::{AtomicUsize, Ordering};

use bevy::prelude::*;
use bevy::render::render_resource::PipelineCache;
use bevy::render::{Render, RenderApp, RenderSystems};
use bevy_egui::{EguiContexts, EguiPrimaryContextPass, egui};

use crate::scene::TerrainMesh;
use crate::{Args, SimLink, Snap, theme};

/// Shaders being prepared, as of the last frame drawn.
static WAITING: AtomicUsize = AtomicUsize::new(0);

/// It goes up once nothing has been waited for this long, s: what's drawn first asks for more.
const QUIET: f64 = 0.3;
/// ...but not before this many frames, in which things come on screen for the first time.
const FRAMES: u32 = 12;
/// And this long after the world is there whatever is still missing, s: better pieces than nothing.
const LONGEST: f64 = 25.0;
/// How long it takes to go up, s.
const RISES: f64 = 0.5;

pub struct CurtainPlugin;

impl Plugin for CurtainPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            EguiPrimaryContextPass,
            // Before the interface, which is drawn over it.
            draw.after(theme::install).before(crate::ui::ui_system).run_if(|args: Res<Args>| !args.no_ui && args.screenshot.is_none()),
        );
        if let Some(render) = app.get_sub_app_mut(RenderApp) {
            render.add_systems(Render, count.in_set(RenderSystems::Cleanup));
        }
    }
}

fn count(pipelines: Res<PipelineCache>) {
    WAITING.store(pipelines.waiting_pipelines().count(), Ordering::Relaxed);
}

#[derive(Default)]
struct Curtain {
    began: Option<f64>,
    frames: u32,
    /// Since when nothing is waited for.
    quiet: Option<f64>,
    /// When it began to go up.
    rises: Option<f64>,
}

impl Curtain {
    /// How much of it there still is, 1..0, at a frame drawn at `now`, with so much `waiting` to be
    /// got ready; None once it's gone.
    fn look(&mut self, loading: bool, waiting: usize, now: f64) -> Option<f32> {
        if loading && self.rises.is_none() {
            // What it's to show isn't there yet: it starts over once that is.
            *self = Self::default();
            return Some(1.0);
        }
        let began = *self.began.get_or_insert(now);
        self.frames = self.frames.saturating_add(1);
        self.quiet = if waiting > 0 { None } else { self.quiet.or(Some(now)) };
        let complete = self.frames > FRAMES && self.quiet.is_some_and(|q| now - q >= QUIET);
        if self.rises.is_none() && (complete || now - began >= LONGEST) {
            self.rises = Some(now);
        }
        let left = self.rises.map_or(1.0, |r| 1.0 - (now - r) / RISES);
        (left > 0.0).then_some(left as f32)
    }
}

fn draw(
    mut contexts: EguiContexts,
    time: Res<Time<Real>>,
    (link, snap): (Res<SimLink>, Res<Snap>),
    ground: Query<(), With<TerrainMesh>>,
    mut curtain: Local<Curtain>,
    mut gone: Local<bool>,
) -> Result {
    if *gone {
        return Ok(());
    }
    let loading = link.0.busy().is_some_and(|(what, _)| what.starts_with("Loading"));
    // (Before the first world there's a terrain of 2 points a side. Where one didn't load, whatever
    // keeps its place will do.)
    let land = link.0.stand_in() || snap.0.terrain.res > 2 && !ground.is_empty();
    let waiting = WAITING.load(Ordering::Relaxed) + !land as usize;
    let Some(left) = curtain.look(loading, waiting, time.elapsed_secs_f64()) else {
        *gone = true;
        return Ok(());
    };
    let ctx = contexts.ctx_mut()?;
    let painter = ctx.layer_painter(egui::LayerId::background());
    let screen = ctx.content_rect();
    painter.rect_filled(screen, 0.0, theme::SLIP.gamma_multiply(left));
    let at = screen.center();
    let text = |dy: f32, text: &str, size: f32, color: egui::Color32| {
        painter.text(at + egui::vec2(0.0, dy), egui::Align2::CENTER_CENTER, text, egui::FontId::proportional(size), color.gamma_multiply(left));
    };
    text(-34.0, "evolve", 34.0, theme::BRIGHT);
    // (While a world loads, a notice says so, and for how long.)
    if !loading {
        text(0.0, "Getting the view ready. The first start of a new version takes longer.", 14.0, theme::DIM);
    }
    let bar = egui::Rect::from_center_size(at + egui::vec2(0.0, 28.0), egui::vec2(220.0, 4.0));
    painter.rect_filled(bar, 2.0, theme::WELL.gamma_multiply(left));
    // (Only that something goes on: how much there is to do shows as it's done.)
    let there = (time.elapsed_secs() * 2.5).sin() * 0.5 + 0.5;
    let lit = egui::Rect::from_min_size(bar.min + egui::vec2(bar.width() * 0.7 * there, 0.0), egui::vec2(bar.width() * 0.3, bar.height()));
    painter.rect_filled(lit, 2.0, theme::BRASS.gamma_multiply(left));
    ctx.request_repaint();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_curtain_goes_up_once_everything_is_ready() {
        let mut c = Curtain::default();
        let mut now = 0.0;
        let mut frame = |c: &mut Curtain, waiting: usize| {
            now += 0.02;
            c.look(false, waiting, now)
        };
        // Nothing asked for yet isn't the same as everything being ready.
        (0..5).for_each(|_| assert_eq!(frame(&mut c, 0), Some(1.0)));
        (0..200).for_each(|k| assert_eq!(frame(&mut c, 100 - k / 2), Some(1.0)));
        // What came on screen asks for more.
        (0..8).for_each(|_| assert_eq!(frame(&mut c, 0), Some(1.0)));
        (0..20).for_each(|_| assert_eq!(frame(&mut c, 30), Some(1.0)));
        let frames = (0..200).take_while(|_| frame(&mut c, 0).is_some()).count();
        assert!((36..=44).contains(&frames), "{frames}: 0.3 s and 0.5 s");
    }

    #[test]
    fn a_shader_that_never_comes_doesnt_hide_the_world() {
        let mut c = Curtain::default();
        assert_eq!(c.look(false, 1, 10.0), Some(1.0));
        assert_eq!(c.look(false, 1, 10.0 + LONGEST - 1.0), Some(1.0));
        assert_eq!(c.look(false, 1, 10.0 + LONGEST), Some(1.0));
        assert_eq!(c.look(false, 1, 10.0 + LONGEST + 1.0), None);
    }

    #[test]
    fn a_world_being_loaded_is_waited_for() {
        let mut c = Curtain::default();
        // Longer than it would ever wait for a shader, with nothing to get ready meanwhile.
        for k in 0..2000 {
            assert_eq!(c.look(true, 0, k as f64 * 0.02), Some(1.0));
        }
        // Then the shaders of the land, and only then it goes up.
        for k in 0..400 {
            assert_eq!(c.look(false, 1, 40.0 + k as f64 * 0.02), Some(1.0));
        }
        let frames = (0..200).take_while(|k| c.look(false, 0, 48.0 + *k as f64 * 0.02).is_some()).count();
        assert!((36..=44).contains(&frames), "{frames}");
        // Another world loaded later on doesn't bring it back.
        assert_eq!(c.look(true, 0, 60.0), None);
    }
}
