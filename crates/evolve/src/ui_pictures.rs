//! Pictures of every window at every text size, laid out and drawn without the app or the
//! graphics card, to look over for things that overlap, are cut off or can't be reached. It starts
//! a world of its own, so it runs only when asked for, with folders of its own:
//!
//! EVOLVE_UI_PICTURES=/some/folder EVOLVE_UI_WORLD=/some/world.evo XDG_DATA_HOME=/a/private/folder
//! XDG_CONFIG_HOME=/another cargo test --release -p evolve pictures

use std::collections::HashMap;
use std::sync::Arc;

use super::*;
use egui::{Pos2, Rect, vec2};

/// Draws what egui lays out, one triangle after another.
#[derive(Default)]
struct Easel {
    textures: HashMap<egui::TextureId, egui::ColorImage>,
}

impl Easel {
    fn take(&mut self, delta: &egui::TexturesDelta) {
        for (id, d) in &delta.set {
            let egui::ImageData::Color(new) = &d.image;
            match d.pos {
                None => {
                    self.textures.insert(*id, (**new).clone());
                }
                Some([x, y]) => {
                    if let Some(t) = self.textures.get_mut(id) {
                        for row in 0..new.size[1] {
                            let to = (y + row) * t.size[0] + x;
                            t.pixels[to..to + new.size[0]].copy_from_slice(&new.pixels[row * new.size[0]..(row + 1) * new.size[0]]);
                        }
                    }
                }
            }
        }
    }

    fn draw(&self, shapes: &[egui::ClippedPrimitive], scale: f32, size: [usize; 2]) -> Vec<u8> {
        let mut out = vec![[74.0f32, 112.0, 70.0]; size[0] * size[1]];
        for s in shapes {
            let egui::epaint::Primitive::Mesh(mesh) = &s.primitive else { continue };
            let Some(tex) = self.textures.get(&mesh.texture_id) else { continue };
            let clip = [s.clip_rect.min.x, s.clip_rect.min.y, s.clip_rect.max.x, s.clip_rect.max.y].map(|v| (v * scale).round());
            for t in mesh.indices.chunks_exact(3) {
                let v = [0, 1, 2].map(|k| mesh.vertices[t[k] as usize]);
                let p = v.map(|v| (v.pos.x * scale, v.pos.y * scale));
                let area = (p[1].0 - p[0].0) * (p[2].1 - p[0].1) - (p[2].0 - p[0].0) * (p[1].1 - p[0].1);
                if area.abs() < 1e-6 {
                    continue;
                }
                let bound = |f: fn(f32, f32) -> f32, of: [f32; 3]| f(f(of[0], of[1]), of[2]);
                let (xs, ys) = (p.map(|p| p.0), p.map(|p| p.1));
                let x0 = bound(f32::min, xs).max(clip[0]).max(0.0).floor() as usize;
                let x1 = bound(f32::max, xs).min(clip[2]).min(size[0] as f32).ceil().max(0.0) as usize;
                let y0 = bound(f32::min, ys).max(clip[1]).max(0.0).floor() as usize;
                let y1 = bound(f32::max, ys).min(clip[3]).min(size[1] as f32).ceil().max(0.0) as usize;
                for y in y0..y1 {
                    for x in x0..x1 {
                        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                        if px < clip[0] || px >= clip[2] || py < clip[1] || py >= clip[3] {
                            continue;
                        }
                        let side = |a: (f32, f32), b: (f32, f32)| ((b.0 - a.0) * (py - a.1) - (b.1 - a.1) * (px - a.0)) / area;
                        let w = [side(p[1], p[2]), side(p[2], p[0]), side(p[0], p[1])];
                        // A pixel on an edge two triangles share belongs to one of them.
                        if w.iter().any(|&w| w < 0.0) || w.contains(&0.0) && area < 0.0 {
                            continue;
                        }
                        let mix = |f: fn(&egui::epaint::Vertex) -> f32| w[0] * f(&v[0]) + w[1] * f(&v[1]) + w[2] * f(&v[2]);
                        let texel = {
                            let at = (mix(|v| v.uv.x) * tex.size[0] as f32 - 0.5, mix(|v| v.uv.y) * tex.size[1] as f32 - 0.5);
                            let (fx, fy) = (at.0 - at.0.floor(), at.1 - at.1.floor());
                            let one = |dx: f32, dy: f32| {
                                let x = (at.0.floor() + dx).clamp(0.0, tex.size[0] as f32 - 1.0) as usize;
                                let y = (at.1.floor() + dy).clamp(0.0, tex.size[1] as f32 - 1.0) as usize;
                                tex.pixels[y * tex.size[0] + x].to_array().map(|c| c as f32 / 255.0)
                            };
                            let (a, b, c, d) = (one(0.0, 0.0), one(1.0, 0.0), one(0.0, 1.0), one(1.0, 1.0));
                            [0, 1, 2, 3].map(|k| (a[k] * (1.0 - fx) + b[k] * fx) * (1.0 - fy) + (c[k] * (1.0 - fx) + d[k] * fx) * fy)
                        };
                        let color = [mix(|v| v.color.r() as f32), mix(|v| v.color.g() as f32), mix(|v| v.color.b() as f32), mix(|v| v.color.a() as f32)];
                        let left = 1.0 - (color[3] / 255.0 * texel[3]).clamp(0.0, 1.0);
                        let to = &mut out[y * size[0] + x];
                        for k in 0..3 {
                            to[k] = (color[k] * texel[k] + to[k] * left).min(255.0);
                        }
                    }
                }
            }
        }
        out.iter().flatten().map(|c| *c as u8).collect()
    }
}

/// The app's interface with a world behind it, and hands to work it by what's written on it.
struct Screen {
    ctx: egui::Context,
    easel: Easel,
    size: [usize; 2],
    scale: f32,
    time: f64,
    events: Vec<egui::Event>,
    texts: Vec<(String, Rect, Rect)>,
    shapes: Vec<egui::ClippedPrimitive>,
    snap: Arc<Snapshot>,
    link: SimLink,
    st: UiState,
    tools: ToolState,
    view: ViewSettings,
    cam: OrbitCam,
    preview: ZooPreview,
    director: Director,
    sound: SoundSettings,
    gfx: GraphicsSettings,
    settings: AppSettings,
    rec: crate::recording::Recorder,
    away: crate::away::Away,
}

impl Screen {
    /// Starts again on a screen this big, with text this many times its size.
    fn fresh(&mut self, size: [usize; 2], picked: f32) {
        self.ctx = egui::Context::default();
        theme::apply(&self.ctx);
        self.easel = Easel::default();
        self.size = size;
        self.scale = fitting_scale(picked, size[0] as f32);
        self.settings.interface_scale = picked;
        // The world's own events were news once, for the first picture.
        self.st = UiState { window_width: size[0] as f32, greeted: true, ..UiState::default() };
        self.st.news.follow(&self.snap.events, self.time - 60.0);
        (self.tools, self.cam, self.director) = Default::default();
        self.events.clear();
        self.run(3);
    }

    fn run(&mut self, frames: usize) {
        for _ in 0..frames {
            self.time += 0.1;
            let mut input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(self.size[0] as f32, self.size[1] as f32) / self.scale)),
                time: Some(self.time),
                max_texture_side: Some(8192),
                events: std::mem::take(&mut self.events),
                ..Default::default()
            };
            input.viewports.entry(egui::ViewportId::ROOT).or_default().native_pixels_per_point = Some(self.scale);
            let clock = Clock { now: self.time, real: self.time, fps: 60.0 };
            let snap = self.snap.clone();
            // Drawn into the pass's own context, as the app does.
            self.ctx.begin_pass(input);
            let mut ctx = self.ctx.clone();
            interface(
                &mut ctx, &snap, &self.link, &mut self.st, &mut self.tools, &mut self.view, &mut self.cam, &mut self.preview, &mut self.director,
                &mut self.sound, &mut self.gfx, &mut self.settings, &mut self.rec, clock,
            );
            let out = self.ctx.end_pass();
            self.easel.take(&out.textures_delta);
            self.texts.clear();
            for s in &out.shapes {
                gather(&s.shape, s.clip_rect, &mut self.texts);
            }
            self.shapes = self.ctx.tessellate(out.shapes, out.pixels_per_point);
        }
    }

    /// Clicks on the last thing drawn that says this.
    fn click(&mut self, says: &str) {
        let Some(&(_, at, clip)) = self.texts.iter().rev().find(|t| t.0.trim() == says && t.1.intersects(t.2)) else {
            println!("NOT FOUND: {says}, of {:?}", self.texts.iter().map(|t| t.0.trim()).take(60).collect::<Vec<_>>());
            return;
        };
        let pos = at.intersect(clip).center();
        let button = |pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        self.events = vec![egui::Event::PointerMoved(pos)];
        self.run(1);
        self.events = vec![button(true)];
        self.run(1);
        self.events = vec![button(false)];
        self.run(6);
    }

    /// As if the world saved itself, a big one.
    fn autosave(&mut self, trouble: Option<&str>) {
        let mut snap = (*self.snap).clone();
        snap.autosave = autosave::Status {
            on: true,
            last: Some(SystemTime::now() - std::time::Duration::from_secs(725)),
            next_in: Some(2770.0),
            every: 3570.0,
            bytes: Some(3_570_000_000),
            trouble: trouble.map(str::to_string),
        };
        self.snap = Arc::new(snap);
    }

    fn rest_pointer(&mut self) {
        self.events = vec![egui::Event::PointerGone];
        self.run(1);
    }

    /// Saves the picture, and says what's wrong with it as far as that can be told.
    fn keep(&mut self, dir: &std::path::Path, name: &str) {
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(self.size[0] as f32, self.size[1] as f32) / self.scale);
        for layer in self.ctx.memory(|m| m.areas().visible_layer_ids()) {
            if let Some(r) = self.ctx.memory(|m| m.area_rect(layer.id)).filter(|r| !screen.expand(1.0).contains_rect(*r)) {
                println!("{name}: {:?} reaches off the screen: {r:?} of {screen:?}", layer.id);
            }
        }
        // Text cut at its side, where nothing scrolls sideways.
        for (text, at, clip) in &self.texts {
            if at.intersects(*clip) && (at.right() > clip.right() + 1.0 || at.left() < clip.left() - 1.0) {
                println!("{name}: cut off at the side: {:?}", text.chars().take(60).collect::<String>());
            }
        }
        let rgb = self.easel.draw(&self.shapes, self.scale, self.size);
        let png = evolve_sim::mcp::png_rgb(self.size[0] as u32, self.size[1] as u32, &rgb);
        std::fs::write(dir.join(format!("{name}.png")), png).unwrap();
    }
}

/// Every text drawn, where, and what it's cut to.
fn gather(shape: &egui::Shape, clip: Rect, to: &mut Vec<(String, Rect, Rect)>) {
    match shape {
        egui::Shape::Vec(v) => v.iter().for_each(|s| gather(s, clip, to)),
        egui::Shape::Text(t) if !t.galley.is_empty() => to.push((t.galley.text().to_string(), t.visual_bounding_rect(), clip)),
        _ => {}
    }
}

#[test]
fn every_window_at_every_size() {
    let Some(dir) = std::env::var_os("EVOLVE_UI_PICTURES").map(PathBuf::from) else {
        return;
    };
    let own = |name: &str| {
        let d = PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} must name a folder of its own")));
        assert!(!d.ends_with(".local/share") && !d.ends_with(".config"), "{name} is the owner's");
        std::fs::create_dir_all(&d).unwrap();
    };
    own("XDG_DATA_HOME");
    own("XDG_CONFIG_HOME");
    assert!(std::env::var_os("EVOLVE_ZOO_DIR").is_none());
    std::fs::create_dir_all(&dir).unwrap();

    let sim = match std::env::var_os("EVOLVE_UI_WORLD") {
        Some(p) => save::load(std::path::Path::new(&p)).unwrap(),
        None => evolve_sim::Sim::new(SimParams { world_size: 80.0, ..SimParams::default() }),
    };
    let link = SimLink(evolve_sim::Runner::start(sim));
    let wait = |what: &str, ok: &dyn Fn(&Snapshot) -> bool| {
        for _ in 0..1200 {
            let s = link.0.snapshot();
            if ok(&s) {
                return s;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        panic!("no {what}");
    };
    let s = wait("world", &|s| !s.creatures.is_empty() && s.terrain.res >= 3);
    let best = s.creatures.iter().max_by(|a, b| a.neurons.cmp(&b.neurons)).unwrap().id;
    for c in s.creatures.iter().take(12) {
        link.0.send(Control::ZooAdd(c.id));
    }
    for name in ["quicksave", "an island with a rather long name, kept since the summer", "world"] {
        link.0.send(Control::Save(save::default_dir().join(format!("{name}.evo"))));
    }
    link.cmd(Command::Select(Some(best)));
    link.0.send(Control::BrainView(Some(Default::default())));
    wait("zoo", &|s| s.zoo.len() > 4 && s.selected.is_some() && s.events.iter().any(|e| e.starts_with("Saved") && e.contains("world")));
    // Left alone at full speed for as long as EVOLVE_UI_AWAY says (s), for the card that tells of it.
    let alone: u64 = std::env::var("EVOLVE_UI_AWAY").map_or(5, |s| s.parse().unwrap());
    let mut away = crate::away::Away::trying();
    let mut look = |shown: bool, wall: i64| {
        let (snap, frame) = (link.0.snapshot(), if shown { 0.01 } else { 1.0 });
        away.look(crate::away::Look { snap: &snap, wall, shown, frame, touched: false, directed: false });
        snap
    };
    let before = look(true, 0);
    if alone > 5 {
        link.0.send(Control::Speed(0.0));
    }
    for _ in 0..alone * 10 {
        std::thread::sleep(std::time::Duration::from_millis(100));
        look(false, 1);
    }
    link.0.send(Control::Speed(1.0));
    link.0.send(Control::Pause(true));
    while !link.0.snapshot().paused {
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let after = (0..3).map(|_| look(true, 4 * 3600)).last().unwrap();
    println!("the card says {:#?}", away.said());
    for s in [&before, &after] {
        let kinds: Vec<_> = s.species.iter().map(|k| (k.id, k.count, k.limbs, k.mean_diet, k.since, k.took_in.to_vec())).collect();
        println!("at {:.0} s, day {}: {} alive, {:?}\n{:?}\n{kinds:?}", s.time, s.day, s.creatures.len(), s.stats, s.records);
    }
    if alone > 5 {
        // Whoever was selected may be long dead.
        link.cmd(Command::Select(after.creatures.iter().max_by_key(|c| c.neurons).map(|c| c.id)));
    }
    let selected = wait("pause", &|s| s.paused && s.selected.is_some());
    link.cmd(Command::Select(None));
    let nobody = wait("nobody", &|s| s.selected.is_none());

    let mut sc = Screen {
        ctx: egui::Context::default(),
        easel: Easel::default(),
        size: [0, 0],
        scale: 1.0,
        time: 0.0,
        events: vec![],
        texts: vec![],
        shapes: vec![],
        snap: nobody.clone(),
        link,
        st: UiState::default(),
        tools: ToolState::default(),
        view: ViewSettings::default(),
        cam: OrbitCam::default(),
        preview: ZooPreview::default(),
        director: Director::default(),
        sound: SoundSettings::default(),
        gfx: GraphicsSettings::default(),
        settings: AppSettings::default(),
        rec: Default::default(),
        away,
    };
    // Following somebody from the list of species leaves the keys to the world: Esc lets go at once.
    sc.fresh([1600, 831], 1.0);
    let first = format!("{}", sc.snap.species[0].count);
    sc.click(&first);
    sc.snap = selected.clone();
    sc.run(6);
    let keys = KeysInUse::of(&sc.ctx);
    assert!(sc.cam.follow && !keys.dismissable && !keys.control && !keys.typing, "{keys:?}");
    // A line of the card of what happened while nobody was here leads there, and folds the card.
    for (line, creature) in [("Died", false), ("Oldest", true)] {
        sc.fresh([1600, 831], 1.0);
        sc.st.away = crate::away::Away::eventful(&sc.snap);
        sc.run(2);
        assert!(!sc.st.reports.open && !sc.cam.follow && sc.texts.iter().any(|t| t.0.starts_with("3 h 12 min")));
        sc.click(line);
        assert_eq!((sc.st.reports.open, sc.cam.follow), (!creature, creature), "{line}");
        assert!(!sc.texts.iter().any(|t| t.0.starts_with("3 h 12 min")) && sc.texts.iter().any(|t| t.0 == "While you were away"));
        let first = sc.snap.creatures[0].id;
        if creature {
            let followed = |s: &Snapshot| s.selected.as_ref().is_some_and(|d| d.id == first);
            assert!((0..100).any(|_| {
                std::thread::sleep(std::time::Duration::from_millis(100));
                followed(&sc.link.0.snapshot())
            }));
        }
    }
    let only = std::env::var("EVOLVE_UI_ONLY").unwrap_or_default();
    let sizes: [(&str, [usize; 2], f32); 9] = [
        ("090", [1600, 831], 0.9),
        ("100", [1600, 831], 1.0),
        ("150", [1600, 831], 1.5),
        ("200", [1600, 831], 2.0),
        ("half", [800, 831], 1.0),
        ("half150", [800, 831], 1.5),
        ("small", [1000, 560], 1.0),
        ("2k200", [2560, 1380], 2.0),
        ("tall", [1600, 2600], 1.0),
    ];
    type Act = fn(&mut Screen);
    let scenes: [(&str, bool, Act); 25] = [
        ("start", false, |s| s.run(4)),
        ("creature", true, |s| s.cam.follow = true),
        ("genome", true, |s| s.st.show_genome = true),
        ("saves", false, |s| s.click("Save / Load")),
        ("rescued", false, |s| {
            let ago = |secs| SystemTime::now() - std::time::Duration::from_secs(secs);
            let save = |name: &str, secs| (save::default_dir().join(format!("{name}.evo")), ago(secs), 3_570_000_000);
            s.st.saves = vec![save("rescued-3", 200), save("rescued-2", 9000), save("quicksave", 90_000), save("rescued", 400_000)];
            s.st.saves_refreshed = f64::MAX;
            s.st.show_saves = true;
            let now = s.time;
            s.st.news.rescued("rescued-3", "3 min ago", now);
        }),
        ("autosaves", false, |s| {
            let ago = |secs| SystemTime::now() - std::time::Duration::from_secs(secs);
            let save = |name: &str, secs| (save::default_dir().join(format!("{name}.evo")), ago(secs), 3_570_000_000);
            s.st.saves = vec![save("autosaves/autosave-2", 725), save("autosaves/autosave-1", 4200), save("quicksave", 9000), save("rescued", 400_000)];
            s.st.saves_refreshed = f64::MAX;
            s.st.show_saves = true;
            s.autosave(None);
        }),
        ("autosave-trouble", false, |s| {
            s.click("Save / Load");
            s.autosave(Some("Not autosaving: the disk has only 22 GB free. This world takes 3.6 GB, and evolve leaves 20 GB free"));
            let (now, why) = (s.time, s.snap.autosave.trouble.clone().unwrap());
            s.st.news.tell(why, now);
        }),
        ("last-asked", false, |s| {
            let at = SystemTime::now() - std::time::Duration::from_secs(1510);
            s.st.offer(crate::session::LastWorld { path: "/s/rescued-2.evo".into(), at, bytes: 3_600_000_000 }, true, 0.0);
        }),
        ("load-asked", false, |s| s.st.confirm_load = Some(quicksave_path())),
        ("new-asked", false, |s| s.st.confirm_new_world = true),
        ("quit-asked", false, |s| s.st.quitting = Some(Quitting::Asked)),
        ("zoo", false, |s| s.st.show_zoo = true),
        ("reports", false, |s| s.click("Reports")),
        ("computer", false, |s| s.click("Computer")),
        ("settings", false, |s| {
            s.autosave(None);
            s.click("Settings")
        }),
        ("help", false, |s| s.click("Help")),
        ("powers", false, |s| s.click("Powers ⏷")),
        ("greeting", false, |s| {
            let now = s.time;
            s.st.news.greet(now)
        }),
        ("director", false, |s| s.director.toggle()),
        ("away", false, |s| s.st.away = crate::away::Away::eventful(&s.snap)),
        ("away-little", false, |s| s.st.away = crate::away::Away::uneventful(&s.snap)),
        ("away-truly", false, |s| s.st.away = s.away.clone()),
        ("away-director", false, |s| {
            s.director.toggle();
            s.st.away = crate::away::Away::eventful(&s.snap)
        }),
        ("tool", false, |s| {
            s.tools.tool = Tool::Creature;
            s.tools.zoo_place = Some((1, "Nagato g44".into(), 10));
        }),
        ("news", false, |s| {
            let now = s.time;
            s.st.news.save_asked(std::path::Path::new("/s/quicksave.evo"), now - 14.0);
            s.st.news.tell("Picture saved in /home/somebody/.local/share/evolve/screenshots: evolve-1798147513.png", now);
            s.st.news.tell("Couldn't load /home/somebody/saves/old.evo: it was cut short", now);
            s.st.news.tell("A meteor strikes", now);
        }),
    ];
    for (size, [w, h], scale) in sizes {
        for (name, picked, act) in &scenes {
            let name = format!("{name}-{size}");
            if !only.is_empty() && !only.split(',').any(|o| name.contains(o)) {
                continue;
            }
            sc.snap = if *picked { selected.clone() } else { nobody.clone() };
            sc.fresh([w, h], scale);
            act(&mut sc);
            sc.run(5);
            if !name.starts_with("powers") {
                sc.rest_pointer();
            }
            sc.run(3);
            sc.keep(&dir, &name);
        }
    }
}
