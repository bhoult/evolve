//! Whole scenes played through the real thing, `feed_audio` and the synth, frame by frame as the
//! app runs them: what a minute or two of the mix is like, rather than one sound alone. Nobody
//! hears them; they're written as WAV files to listen to or measure:
//!
//! `EVOLVE_SCENES=dir EVOLVE_SCENE_WORLD=save.evo cargo test --release -p evolve scenes -- --ignored`

use std::path::Path;

use bevy::ecs::system::SystemId;
use evolve_sim::Sim;
use evolve_sim::acts::TotemKind;
use evolve_sim::snapshot::{Highlight, Snapshot};

use super::*;

const RATE: usize = 48_000;
const FRAME: f32 = 1.0 / 60.0;

/// The app, as far as sound goes: a world, a camera, and the synth they're heard through.
struct Stage {
    app: World,
    feed: SystemId,
    eye: Entity,
    synth: Synth,
    sim: Option<Sim>,
    snap: Arc<Snapshot>,
    rng: u32,
    /// Seconds played.
    t: f32,
    out: Vec<f32>,
    /// How far the limiter has turned things down at most, and for how long (by 1 dB or more), seconds.
    limited: (f32, f32),
}

impl Stage {
    /// In a saved world.
    fn new(world: &Path) -> Self {
        let sim = evolve_sim::save::load(world).expect("a saved world");
        let snap = sim.snapshot(Arc::new(sim.terrain.clone()), Arc::default());
        Self { sim: Some(sim), ..Self::on(snap) }
    }

    /// On an island where nothing lives.
    fn empty() -> Self {
        let p = evolve_sim::params::SimParams::default();
        Self::on(Snapshot { terrain: Arc::new(Terrain::generate(&p, 1)), params: p, ..default() })
    }

    fn on(mut snap: Snapshot) -> Self {
        let mut app = World::new();
        let levels = Arc::new(Levels::default());
        let (events, rx) = mpsc::sync_channel(256);
        app.insert_resource(Sound { levels: levels.clone(), events, status: Arc::new(Mutex::new(Ok("none".into()))) });
        app.insert_resource(SoundSettings { volume: 1.0, ..default() });
        // (Its first update only starts the clock.)
        let mut time = Time::<Real>::default();
        time.update_with_duration(Duration::ZERO);
        app.insert_resource(time);
        app.init_resource::<Snap>();
        app.insert_resource(crate::streams::Streams::of(&snap.terrain, snap.params.water_level));
        app.init_resource::<Tape>();
        app.init_resource::<Messages<PlaySound>>();
        app.init_resource::<Messages<LightningStrike>>();
        let eye = app.spawn((MainCamera, GlobalTransform::IDENTITY)).id();
        let feed = app.register_system(feed_audio);
        snap.weather = Default::default();
        snap.world_epoch = 1;
        Self { app, feed, eye, synth: Synth::new(RATE as f32, levels, rx), sim: None, snap: Arc::new(snap), rng: 77, t: 0.0, out: Vec::new(), limited: (1.0, 0.0) }
    }

    fn snap(&mut self) -> &mut Snapshot {
        self.app.resource_mut::<Snap>().0 = Arc::default();
        Arc::make_mut(&mut self.snap)
    }

    fn weather(&mut self, wind: f32, rain: f32, storm: f32, daylight: f32) {
        let w = &mut self.snap().weather;
        (w.wind, w.rain, w.storm, w.daylight) = ([wind, 0.0], rain, storm, daylight);
    }

    fn rand(&mut self) -> f32 {
        rand(&mut self.rng)
    }

    /// Whether something that happens `rate` times a second does in this frame.
    fn chance(&mut self, rate: f32) -> bool {
        self.rand() < rate * FRAME
    }

    fn happens(&mut self, kind: HighlightKind, subject: u64, at: Vec3, strength: f32) {
        let snap = self.snap();
        let list = Arc::make_mut(&mut snap.highlights);
        let seq = list.last().map_or(1, |h| h.seq + 1);
        list.push(Highlight { seq, kind, subject, other: None, pos: at.to_array(), strength });
        if list.len() > 112 {
            list.remove(0);
        }
    }

    /// Lets the world itself run on, `steps` of its steps.
    fn live(&mut self, steps: usize) {
        let sim = self.sim.as_mut().expect("a saved world");
        for _ in 0..steps {
            sim.step();
        }
        let new = std::mem::take(&mut sim.highlights);
        let fresh = sim.snapshot(self.snap.terrain.clone(), Arc::default());
        let snap = self.snap();
        snap.creatures = fresh.creatures;
        for h in new {
            self.happens(h.kind, h.subject, Vec3::from_array(h.pos), h.strength);
        }
    }

    /// Plays one frame, seen from `eye`.
    fn frame(&mut self, eye: Vec3, look: Vec3) {
        self.long_frame(eye, look, FRAME);
    }

    /// Plays one frame of `pace` seconds.
    fn long_frame(&mut self, eye: Vec3, look: Vec3, pace: f32) {
        self.app.resource_mut::<Time<Real>>().update_with_duration(Duration::from_secs_f32(pace));
        self.app.resource_mut::<Snap>().0 = self.snap.clone();
        *self.app.get_mut::<GlobalTransform>(self.eye).unwrap() = Transform::from_translation(eye).looking_at(look, Vec3::Y).into();
        self.app.run_system(self.feed).unwrap();
        self.app.resource_mut::<Messages<PlaySound>>().update();
        self.app.resource_mut::<Messages<LightningStrike>>().update();
        let from = self.out.len();
        self.out.resize(from + (pace * RATE as f32).round() as usize * 2, 0.0);
        self.synth.render(&mut self.out[from..], 2);
        let g = self.synth.limiting();
        self.limited = (self.limited.0.min(g), self.limited.1 + if g < 0.89 { pace } else { 0.0 });
        self.t += pace;
    }

    fn play(&mut self, sfx: Sfx, at: Vec3, gain: f32, floor: f32) {
        self.app.resource_mut::<Messages<PlaySound>>().write(PlaySound { sfx, at, gain, floor });
    }

    fn strike(&mut self, at: Vec3) {
        self.app.resource_mut::<Messages<LightningStrike>>().write(LightningStrike { at });
    }

    fn ground(&self, x: f32, z: f32) -> Vec3 {
        let t = &self.snap.terrain;
        Vec3::new(x, t.height_at(x, z).max(self.snap.params.water_level), z)
    }

    /// The best spot of ground by `score` (its place, and how much water stands on it).
    fn find(&self, score: impl Fn(Vec3, f32) -> f32) -> Vec3 {
        let t = &self.snap.terrain;
        let half = t.half() * 0.9;
        let mut best = (f32::MIN, Vec3::ZERO);
        for i in 0..160 {
            for j in 0..160 {
                let (x, z) = ((i as f32 / 159.0 * 2.0 - 1.0) * half, (j as f32 / 159.0 * 2.0 - 1.0) * half);
                let at = Vec3::new(x, t.height_at(x, z), z);
                let s = score(at, if t.water.len() == t.heights.len() { t.water_at(x, z) } else { 0.0 });
                if s > best.0 {
                    best = (s, at);
                }
            }
        }
        best.1
    }

    /// Where the most creatures are.
    fn crowd(&self) -> Vec3 {
        let all: Vec<Vec3> = self.snap.creatures.iter().filter_map(|c| c.parts.first()).map(|p| Vec3::from_array(p.pos)).collect();
        all.iter().copied().max_by_key(|a| all.iter().filter(|b| a.distance(**b) < 15.0).count()).unwrap_or_default()
    }
}

/// Writes `out` to `name`.wav in the folder `EVOLVE_SCENES` names, if it does.
fn save(out: &[f32], name: &str) {
    let Some(dir) = std::env::var_os("EVOLVE_SCENES") else {
        return;
    };
    let bytes = out.len() as u32 * 2;
    let mut wav = Vec::with_capacity(44 + bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt \x10\0\0\0\x01\0\x02\0");
    wav.extend_from_slice(&(RATE as u32).to_le_bytes());
    wav.extend_from_slice(&(RATE as u32 * 4).to_le_bytes());
    wav.extend_from_slice(b"\x04\0\x10\0data");
    wav.extend_from_slice(&bytes.to_le_bytes());
    for x in out {
        wav.extend_from_slice(&((x * 32_767.0).round() as i16).to_le_bytes());
    }
    std::fs::write(Path::new(&dir).join(format!("{name}.wav")), wav).unwrap();
}

/// A slow turn around `at` from `far` away.
fn orbit(at: Vec3, far: f32, turn: f32) -> (Vec3, Vec3) {
    (at + Vec3::new(turn.cos() * far * 0.8, far * 0.6, turn.sin() * far * 0.8), at)
}

fn smooth(t: f32, a: f32, b: f32) -> f32 {
    let u = ((t - a) / (b - a)).clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[test]
#[ignore = "writes WAV files, to listen to"]
fn render_scenes() {
    let Some(path) = std::env::var_os("EVOLVE_SCENE_WORLD") else {
        println!("EVOLVE_SCENE_WORLD: the saved world to play them in");
        return;
    };
    let only = std::env::var("EVOLVE_SCENE").unwrap_or_default();
    type Scene = (&'static str, f32, fn(&mut Stage));
    // (name, seconds, what happens in a frame of it)
    let scenes: [Scene; 9] = [
        ("meadow", 90.0, |s| {
            // A fair day by a stream, the world going about its business.
            s.weather(3.0 + 1.5 * (s.t * 0.1).sin(), 0.0, 0.0, 1.0);
            s.live(1);
            let wl = s.snap.params.water_level;
            let at = if s.t < FRAME * 1.5 { s.find(|p, w| if p.y > wl + 2.0 { w.min(0.3) - (p.y - wl) * 0.01 } else { -9.0 }) } else { s.mark() };
            s.set_mark(at);
            let (eye, look) = orbit(at, 14.0, s.t * 0.03);
            s.frame(eye, look);
        }),
        ("night", 90.0, |s| {
            s.weather(2.0, 0.0, 0.0, 0.0);
            s.live(1);
            let at = if s.t < FRAME * 1.5 { s.crowd() } else { s.mark() };
            s.set_mark(at);
            let (eye, look) = orbit(at, 20.0, s.t * 0.02);
            s.frame(eye, look);
        }),
        ("storm", 120.0, |s| {
            // It builds, breaks, and dies away.
            let storm = smooth(s.t, 0.0, 35.0) * (1.0 - smooth(s.t, 70.0, 100.0));
            s.weather(3.0 + 17.0 * storm, storm, storm, 1.0 - 0.6 * storm);
            let at = s.ground(0.0, 0.0);
            let (eye, look) = orbit(at, 30.0, s.t * 0.02);
            if s.chance(((storm - 0.4) / 0.6).max(0.0).powf(1.5) * 0.4) {
                let (a, d) = (s.rand() * 1.4 - 0.7, 140.0 + 280.0 * s.rand());
                let to = (look - eye).normalize();
                let dir = Vec2::from_angle(a).rotate(Vec2::new(to.x, to.z).normalize());
                s.strike(eye + Vec3::new(dir.x, 0.0, dir.y) * d);
            }
            s.frame(eye, look);
        }),
        ("shore", 90.0, |s| {
            s.weather(5.0, 0.0, 0.0, 1.0);
            let wl = s.snap.params.water_level;
            let at = s.find(|p, _| -(p.y - wl).abs() - p.length() * 0.001);
            let (eye, look) = orbit(at, 12.0, 0.5);
            s.frame(eye, look);
        }),
        ("flight", 90.0, |s| {
            // From the hills down to the shore, out low over the sea, and back; then straight up
            // and down again, and cut from place to place as the director does.
            s.weather(5.0, 0.0, 0.0, 1.0);
            let wl = s.snap.params.water_level;
            let (hill, shore) = (s.find(|p, _| p.y), s.find(|p, _| -(p.y - wl).abs()));
            let sea = shore + (shore - hill).with_y(0.0).normalize_or(Vec3::X) * 60.0;
            let a = hill.lerp(shore, smooth(s.t, 3.0, 25.0)).lerp(sea, smooth(s.t, 28.0, 38.0)).lerp(shore, smooth(s.t, 42.0, 50.0));
            let a = s.ground(a.x, a.z);
            let up = 12.0 + 500.0 * smooth(s.t, 52.0, 54.0) * (1.0 - smooth(s.t, 60.0, 62.0)) - 10.0 * smooth(s.t, 28.0, 38.0) * (1.0 - smooth(s.t, 42.0, 50.0));
            let a = if s.t > 66.0 { [hill, sea, shore][(s.t / 4.0) as usize % 3] } else { a };
            s.frame(a + Vec3::new(4.0, up, 4.0), a);
        }),
        ("fight", 60.0, |s| {
            s.weather(3.0, 0.0, 0.0, 1.0);
            let at = s.crowd();
            let ids: Vec<(u64, Vec3)> = s.snap.creatures.iter().take(12).enumerate().map(|(k, c)| (c.id, at + Vec3::new((k as f32 * 2.4).sin(), 0.0, (k as f32 * 2.4).cos()) * (2.0 + k as f32))).collect();
            for (k, &(id, p)) in ids.iter().enumerate() {
                // Each cries out for a second or two at a time, as they do.
                let on = (s.t * 0.4 + k as f32 * 0.37).fract() < 0.35;
                if on && ((s.t + k as f32 * 0.113) / 0.5).fract() < FRAME / 0.5 {
                    s.happens(HighlightKind::Call, id, p, 0.8);
                }
                if s.chance(0.4) {
                    s.happens(HighlightKind::Attack, id, p, 0.0);
                }
                if s.chance(0.7) {
                    let hard = 0.2 + 0.8 * s.rand();
                    s.happens(HighlightKind::Impact, id, p, hard);
                }
                if s.chance(0.04) {
                    s.happens(HighlightKind::Kill, id, p, 0.0);
                }
            }
            let (eye, look) = orbit(at, 14.0, s.t * 0.1);
            s.frame(eye, look);
        }),
        ("speed1", 60.0, |s| s.crowd_live(1)),
        ("speed8", 60.0, |s| s.crowd_live(8)),
        ("powers", 120.0, |s| {
            s.weather(3.0, 0.0, 0.0, 1.0);
            let at = s.ground(0.0, 0.0);
            let id = s.snap.creatures[0].id;
            let now = |s: &Stage, when: f32| s.t <= when && s.t + FRAME > when;
            let (eye, look) = orbit(at, 40.0, s.t * 0.02);
            for (k, when) in [(0, 2.0), (1, 5.0), (2, 8.0)] {
                if now(s, when) {
                    s.happens([HighlightKind::Blessing, HighlightKind::Ascension, HighlightKind::Manna][k], id, at, 2.0);
                }
            }
            if now(s, 12.0) {
                s.strike(at);
            }
            if now(s, 20.0) {
                s.play(Sfx::Whoosh, at, 1.0, 0.35);
            }
            if now(s, 21.9) {
                s.happens(HighlightKind::Meteor, 0, at, 20.0);
            }
            if now(s, 30.0) {
                s.play(Sfx::Whoosh, at, 0.8, 0.3);
            }
            if now(s, 31.9) {
                s.happens(HighlightKind::Landfall, 0, at, 10.0);
            }
            if now(s, 40.0) {
                s.play(Sfx::Rumble, at, 1.0, 0.4);
            }
            for (when, kind) in [(48.0, TotemKind::Love), (52.0, TotemKind::War), (56.0, TotemKind::Fear)] {
                if now(s, when) {
                    s.snap().totems.push((at.to_array(), kind));
                }
            }
            // A whirlwind wanders past, then a tsunami rolls through.
            let u = (s.t - 61.0) / 24.0;
            s.snap().whirlwinds = if (0.0..1.0).contains(&u) { vec![([u * 160.0 - 80.0, 20.0], (u * 8.0).min(1.0).min((1.0 - u) * 8.0), 1)] } else { vec![] };
            if now(s, 86.0) {
                s.play(Sfx::Rumble, at, 1.0, 0.5);
            }
            let u = (s.t - 88.0) / 26.0;
            s.snap().tsunami = (0.0..1.0).contains(&u).then(|| ([1.0, 0.0], u * 260.0 - 170.0, TSUNAMI_HEIGHT * (u / 0.1).min(1.0) * (1.0 - u * u)));
            s.frame(eye, look);
        }),
    ];
    for (name, seconds, act) in scenes {
        if !only.is_empty() && !only.split(',').any(|o| o == name) {
            continue;
        }
        let mut s = Stage::new(Path::new(&path));
        while s.t < seconds {
            act(&mut s);
        }
        println!("{name}: {seconds} s, turned down by up to {:.1} dB, {:.1} s of it by more than 1 dB", -20.0 * s.limited.0.log10(), s.limited.1);
        save(&s.out, name);
    }
}

/// Every sort of voice, one after another: each calls low, as it naturally would, and high; then
/// the same again from three of its kin and from a body eight times as heavy.
#[test]
#[ignore = "writes a WAV file, to listen to"]
fn render_voices() {
    let voices = [[0.0; 4], [0.1, 0.8, 0.2, 0.3], [0.35, 0.1, 0.9, 0.1], [0.5, 0.5, 0.3, 0.9], [0.7, 0.05, 0.1, 0.5], [0.9, 0.9, 0.5, 0.2], [1.0, 0.3, 0.0, 1.0], [0.25, 0.45, 0.5, 0.0], [0.6, 0.7, 0.0, 0.6]];
    let (mut rng, mut out) = (5, Vec::new());
    for (n, voice) in voices.into_iter().enumerate() {
        for (k, pitch) in [0.7, 1.0, 1.45, 1.0, 1.0, 1.0, 1.0].into_iter().enumerate() {
            let levels = Arc::new(Levels::default());
            store(&levels.master, 1.0);
            let mut synth = Synth::new(RATE as f32, levels, mpsc::sync_channel(1).1);
            synth.settle();
            let voice = if (3..6).contains(&k) { voice.map(|g| (g + 0.12 * (rand(&mut rng) - 0.5)).clamp(0.0, 1.0)) } else { voice };
            let e = SoundEvent { sfx: Sfx::Call, gain: 1.0, pan: 0.0, dist: 6.0, under: false, pitch, voice, size: if k == 6 { 2.0 } else { 1.0 }, wait: 0.0 };
            (0..n * 7 + k).for_each(|_| synth.start(&SoundEvent { gain: 0.0, ..e }));
            synth.start(&e);
            let from = out.len();
            out.resize(from + RATE * 6, 0.0);
            synth.render(&mut out[from..], 2);
        }
    }
    println!("{} s", out.len() / RATE / 2);
    save(&out, "voices");
}

#[derive(Resource)]
struct Mark(Vec3);

impl Stage {
    /// A place kept from one frame to the next.
    fn mark(&self) -> Vec3 {
        self.app.resource::<Mark>().0
    }

    fn set_mark(&mut self, at: Vec3) {
        self.app.insert_resource(Mark(at));
    }

    /// The camera over the busiest place, with the world running at `speed`.
    fn crowd_live(&mut self, speed: usize) {
        self.weather(3.0, 0.0, 0.0, 1.0);
        self.live(speed);
        let at = if self.t < FRAME * 1.5 { self.crowd() } else { self.mark() };
        self.set_mark(at);
        let (eye, look) = orbit(at, 20.0, self.t * 0.03);
        self.frame(eye, look);
    }
}

#[test]
fn a_recording_has_sound_though_the_app_is_muted_and_has_no_device() {
    let mut s = Stage::empty();
    s.app.resource_mut::<SoundSettings>().muted = true;
    *s.app.resource::<Sound>().status.lock().unwrap() = Err("no device".into());
    let mut sound = s.app.resource_mut::<Tape>().start(Instant::now());
    let at = s.ground(0.0, 0.0);
    let (eye, look) = orbit(at, 20.0, 0.0);
    s.weather(0.0, 0.0, 0.0, 1.0);
    s.frame(eye, look);
    let loudest = |x: &[f32]| x.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    std::thread::sleep(Duration::from_millis(30));
    sound.play_to(Duration::from_millis(20));
    let before = sound.take(None);
    assert_eq!(before.len(), 960 * 2);
    assert!(loudest(&before) < 0.05, "a calm day: {}", loudest(&before));
    s.happens(HighlightKind::Meteor, 0, at, 20.0);
    s.frame(eye, look);
    s.app.resource_mut::<Tape>().stop();
    sound.play_to(Duration::from_secs(2));
    let after = sound.take(None);
    assert_eq!(after.len() + before.len(), 2 * 2 * RATE);
    assert!(loudest(&after) > 0.2, "a meteor: {}", loudest(&after));
    assert_eq!(loudest(&s.out), 0.0, "the speakers are muted");
}

#[test]
fn a_window_drawn_once_a_second_is_no_drum() {
    let mut s = Stage::empty();
    let at = s.ground(0.0, 0.0);
    let (eye, look) = orbit(at, 14.0, 0.0);
    s.weather(0.0, 0.0, 0.0, 1.0);
    s.long_frame(eye, look, 1.0);
    s.long_frame(eye, look, 1.0);
    let from = s.out.len();
    // Twelve bodies land in every second, and the app hears of them together.
    for _ in 0..6 {
        for k in 0..12 {
            s.happens(HighlightKind::Impact, k, at, 0.8);
        }
        s.long_frame(eye, look, 1.0);
    }
    // How loud each tenth of a second is: before, one in ten had everything.
    let power: Vec<f32> = s.out[from..].chunks(RATE / 10 * 2).map(|c| c.iter().map(|x| x * x).sum()).collect();
    let all: f32 = power.iter().sum();
    let beat = (0..10).map(|k| power.iter().skip(k).step_by(10).sum::<f32>() / all).fold(0.0, f32::max);
    println!("the loudest tenth of the second has {:.0}% of the sound", beat * 100.0);
    assert!(beat < 0.35, "a beat once a second: {beat}");
}
