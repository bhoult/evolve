//! The synth: turns ambience levels and one-shot sound events into samples.
//!
//! It runs inside the audio device's callback, so nothing here allocates, locks or waits once
//! it's made. It works in short blocks: filters and envelopes are worked out once a block and
//! every loudness glides between blocks, so nothing clicks and little costs much.
//!
//! Each one-shot is made in stereo, dulled and panned by where it happened, and sent to a shared
//! reverb that a far sound feeds more of itself than a near one. Everything then goes through a
//! limiter that sees peaks coming.

use std::f32::consts::{PI, TAU};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::Receiver;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sfx {
    Bite,
    Kill,
    Birth,
    Record,
    Splash,
    Bubbles,
    /// `near` thunder cracks before it rumbles.
    Thunder { near: bool },
    /// A body hitting the ground: a thud, deeper for heavier parts (see `SoundEvent::pitch`).
    Impact,
    /// A creature calling, in its voice (`SoundEvent::voice`) at a pitch its brain picked and
    /// from a body of its size (`SoundEvent::size`).
    Call,
    /// A miracle: a choir's chord swelling in, with bells (feeding by the hand of god).
    Blessing,
    /// A shimmer rising away (a creature taken out of the world).
    Ascend,
    /// A meteor's roar as it comes down.
    Whoosh,
    /// A meteor's impact: a crack, a deep thump and a long rumble.
    Explosion,
    /// An earthquake: a deep, shuddering rumble with the ground cracking in it.
    Rumble,
    /// A totem driven into the ground: a deep drum, and a hum after it that says what it stirs
    /// (`SoundEvent::pitch`: sweet above 1, a bare growl at 1, uneasy below).
    Totem,
}

impl Sfx {
    /// Loudness trim per sound so they sit together in the mix, checked by `the_mix_is_balanced`
    /// (targets in LUFS at gain 1, close up).
    fn trim(self) -> f32 {
        match self {
            Sfx::Bite => 0.803,
            Sfx::Kill => 1.426,
            Sfx::Birth => 0.547,
            Sfx::Record => 0.390,
            Sfx::Splash => 1.02,
            Sfx::Bubbles => 0.425,
            Sfx::Thunder { near: true } => 1.492,
            Sfx::Thunder { near: false } => 1.388,
            Sfx::Impact => 2.41,
            Sfx::Call => 0.636,
            Sfx::Blessing => 0.618,
            Sfx::Ascend => 0.792,
            Sfx::Whoosh => 0.579,
            Sfx::Explosion => 1.844,
            Sfx::Rumble => 2.143,
            Sfx::Totem => 1.408,
        }
    }

    /// How much of it the reverb gets, close up. Chimes and miracles aren't quite of this world,
    /// so they ring in a bigger space; long rumbles are their own echo.
    fn space(self) -> f32 {
        match self {
            Sfx::Birth | Sfx::Record | Sfx::Blessing | Sfx::Ascend => 0.35,
            Sfx::Call => 0.16,
            Sfx::Thunder { .. } | Sfx::Explosion => 0.2,
            Sfx::Rumble | Sfx::Whoosh => 0.08,
            _ => 0.12,
        }
    }

    /// How far a meter of air counts for its highs. Thunder and explosions are built to be heard
    /// from afar and already have their distance in them.
    fn air(self) -> f32 {
        match self {
            Sfx::Thunder { .. } => 0.2,
            Sfx::Explosion | Sfx::Rumble | Sfx::Whoosh => 0.3,
            _ => 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SoundEvent {
    pub sfx: Sfx,
    pub gain: f32,
    /// -1 left .. 1 right.
    pub pan: f32,
    /// Meters from the listener: far sounds lose their highs and echo more (`gain` already has
    /// the loss of loudness in it).
    pub dist: f32,
    /// Made under water, so only its lows come through.
    pub under: bool,
    /// Pitch multiplier (1 normal).
    pub pitch: f32,
    /// A caller's voice genes (see `Traits::voice`); unused by other sounds.
    pub voice: [f32; 4],
    /// How big a caller is, for the hollows of its head and throat (1: an ordinary creature); how
    /// hard an impact is (1: a creature landing from the sky, a tenth: a footfall). Unused by the
    /// rest.
    pub size: f32,
    /// How long until it's to be heard, seconds: a window drawn once a second hears of a whole
    /// second's sounds at once.
    pub wait: f32,
}

/// How a creature calls, worked out from its voice genes. Nothing here jumps as they change, so
/// kin call alike, while lineages a few mutations apart soon don't: one barks in threes, another
/// lets out a single long wail.
struct Manner {
    /// How many cries in a call, how long each is, the rest after it (seconds), and how much
    /// longer every next one takes.
    cries: u32,
    long: f32,
    rest: f32,
    drag: f32,
    /// When in a cry its pitch peaks (0..1), and how far it climbs to there and falls after,
    /// octaves.
    peak: f32,
    climb: f32,
    fall: f32,
    /// How quickly the voice comes in, as a part of a cry.
    onset: f32,
    /// How far forward the tongue is as a cry begins and ends (oo to ee), and how wide the
    /// mouth opens.
    tongue: [f32; 2],
    wide: f32,
}

impl Manner {
    fn of([vp, timbre, rasp, warble]: [f32; 4]) -> Self {
        // Up and down again, never a jump.
        let fold = |x: f32| (x.rem_euclid(2.0) - 1.0).abs();
        let a = fold(0.9 * vp + 1.1 * timbre + 0.7 * rasp + 0.8 * warble);
        let b = fold(1.1 * vp - 0.8 * timbre + 0.9 * rasp - 0.7 * warble + 0.4);
        let c = fold(-0.7 * vp + 0.9 * timbre + 1.1 * rasp + 0.9 * warble + 0.9);
        let d = fold(0.8 * vp + 0.7 * timbre - 1.1 * rasp + 1.2 * warble + 1.3);
        // Little throats are quicker.
        let long = (0.62 - 0.46 * a.sqrt()) * (1.3 - 0.5 * vp);
        Self {
            cries: 1 + (a * a * 4.99) as u32,
            long,
            rest: long * (0.3 + 0.9 * b),
            drag: 0.9 + 0.25 * c,
            peak: 0.12 + 0.55 * c,
            climb: 0.06 + 0.45 * d,
            fall: 0.1 + 0.75 * b,
            onset: 0.05 + 0.22 * d,
            tongue: [0.1 + 0.8 * d, 0.9 - 0.8 * c],
            wide: 0.45 + 0.55 * b,
        }
    }

    /// How long a call takes at most, seconds.
    fn length(&self) -> f32 {
        let each = (self.long * 1.24 + self.rest) * 1.1;
        (0..self.cries).map(|k| each * self.drag.powi(k as i32)).sum::<f32>() + 0.02
    }
}

/// One cry of a call, no two of them quite alike.
#[derive(Default, Clone, Copy)]
struct Cry {
    /// When it began, how long it lasts, and when the next is due, seconds.
    began: f32,
    long: f32,
    next: f32,
    /// How high it is among the others (octaves), how loud, and how far its pitch moves.
    high: f32,
    loud: f32,
    sweep: f32,
    peak: f32,
}

/// How long a call in this voice takes at most, seconds.
pub fn call_length(voice: [f32; 4]) -> f32 {
    Manner::of(voice).length()
}

/// Loudness trims for the ambience, at full intensity (see `Sfx::trim`).
const WIND_TRIM: f32 = 0.294;
const RAIN_TRIM: f32 = 0.410;
const SURF_TRIM: f32 = 1.172;
const STREAM_TRIM: f32 = 2.12;
/// How the wind's loudness, and the leaves', goes with its strength: well short of in proportion.
/// A gale is as loud as it was made; a fair day's breeze, some 4 dB louder than in proportion, is
/// what there is to hear between two thuds.
const WIND_CURVE: f32 = 0.86;
const LEAF_CURVE: f32 = 0.7;

/// The air: how loud everything that goes on all the time is, 0..1.
#[derive(Default, Clone, Copy, Debug)]
pub struct Air {
    pub wind: f32,
    pub rain: f32,
    pub surf: f32,
    /// How much foliage there is around for the wind to rustle.
    pub leaves: f32,
    /// How far off the ground is: rain and surf are heard dulled from high above.
    pub far: f32,
    /// Where the surf is, -1 left .. 1 right.
    pub surf_pan: f32,
    /// Running water nearby, and where it is.
    pub stream: f32,
    pub stream_pan: f32,
    /// How dark it is: the night's wind is lower, hollower and stirs the leaves less.
    pub night: f32,
}

impl Air {
    fn all(&self) -> [f32; 9] {
        [self.wind, self.rain, self.surf, self.leaves, self.far, self.surf_pan, self.stream, self.stream_pan, self.night]
    }
}

/// The volume and the air, written by Bevy and read by the synth.
#[derive(Default)]
pub struct Levels {
    pub master: AtomicU32,
    air: [AtomicU32; 9],
}

impl Levels {
    pub fn set(&self, air: &Air) {
        for (a, v) in self.air.iter().zip(air.all()) {
            store(a, v);
        }
    }

    /// The volume, then the air.
    fn all(&self) -> [f32; 10] {
        std::array::from_fn(|k| load(if k == 0 { &self.master } else { &self.air[k - 1] }))
    }
}

pub fn store(a: &AtomicU32, v: f32) {
    a.store(v.to_bits(), Ordering::Relaxed);
}

fn load(a: &AtomicU32) -> f32 {
    let v = f32::from_bits(a.load(Ordering::Relaxed));
    if v.is_finite() { v.clamp(-2.0, 2.0) } else { 0.0 }
}

// ── Building blocks ────────────────────────────────────────────────────

/// Frames worked out at a time (1.3 ms at 48 kHz).
const BLOCK: usize = 64;
type Buf = [f32; BLOCK];

/// Below this a filter's or echo's leftovers count as silence. Left to fade on, they become
/// denormal numbers, which are many times slower to work with.
const SILENT: f32 = 1e-15;

fn settle(x: f32) -> f32 {
    if x.abs() < SILENT { 0.0 } else { x }
}

/// How strong noise is made at a device's sample rate. Its power is spread up to half of that, so
/// at 96 kHz as much noise puts half as much into what can be heard, and against the chimes and
/// calls, which have no such trouble, wind, rain and thuds would be 3 dB down.
fn noise_level(rate: f32) -> f32 {
    (rate / 48_000.0).sqrt()
}

/// Dice, and noise to be heard, whose strength comes second (see `noise_level`).
struct Noise(u32, f32);

impl Noise {
    #[inline(always)]
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 as i32 as f32 * (1.0 / 2_147_483_648.0)
    }

    #[inline(always)]
    fn hiss(&mut self) -> f32 {
        self.next() * self.1
    }

    fn unit(&mut self) -> f32 {
        self.next() * 0.5 + 0.5
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

/// Noise by the block, eight at a time: the ambience needs a lot of it, all the time. How strong
/// it is comes second (see `noise_level`).
struct Hiss([u32; 8], f32);

impl Hiss {
    fn new(seed: u32, level: f32) -> Self {
        // Each of the eight starts far from the others in the one long sequence they all follow.
        // Started a few steps apart they'd echo each other, and the noise would ring with notes.
        let seeds = std::array::from_fn(|k| {
            let mut h = seed.wrapping_add((k as u32 + 1).wrapping_mul(0x9e37_79b9));
            h = (h ^ (h >> 16)).wrapping_mul(0x85eb_ca6b);
            h = (h ^ (h >> 13)).wrapping_mul(0xc2b2_ae35);
            (h ^ (h >> 16)) | 1
        });
        Self(seeds, level)
    }

    /// One block of noise for each of `N` listeners, side by side.
    #[inline(always)]
    fn block<const N: usize>(&mut self) -> [[f32; N]; BLOCK] {
        let mut out = [[0.0; N]; BLOCK];
        let level = self.1 * (1.0 / 2_147_483_648.0);
        for eight in out.as_flattened_mut().chunks_mut(8) {
            for x in &mut self.0 {
                *x ^= *x << 13;
                *x ^= *x >> 17;
                *x ^= *x << 5;
            }
            for (o, x) in eight.iter_mut().zip(&self.0) {
                *o = *x as i32 as f32 * level;
            }
        }
        out
    }
}

/// A sine of `x` turns, within 0.1% (much cheaper than `sin`).
#[inline(always)]
fn sin1(x: f32) -> f32 {
    let x = x - x as i32 as f32;
    // Fold -1..1 into -0.5..0.5.
    let x = if x > 0.5 {
        x - 1.0
    } else if x < -0.5 {
        x + 1.0
    } else {
        x
    };
    let y = 8.0 * x - 16.0 * x * x.abs();
    0.225 * (y * y.abs() - y) + y
}

/// Moves a phase on by `inc` turns (less than one).
#[inline(always)]
fn turn(phase: &mut f32, inc: f32) -> f32 {
    *phase += inc;
    if *phase >= 1.0 {
        *phase -= 1.0;
    }
    *phase
}

/// A value gliding over a block, from where the last block left it.
#[derive(Clone, Copy)]
struct Ramp {
    v: f32,
    d: f32,
}

impl Ramp {
    fn to(state: &mut f32, target: f32) -> Self {
        let r = Self { v: *state, d: (target - *state) * (1.0 / BLOCK as f32) };
        *state = target;
        r
    }

    #[inline(always)]
    fn next(&mut self) -> f32 {
        self.v += self.d;
        self.v
    }
}

/// One-pole low-pass, its coefficient from `Lp::coef`.
#[derive(Default, Clone, Copy)]
struct Lp(f32);

impl Lp {
    fn coef(cutoff: f32, rate: f32) -> f32 {
        1.0 - (-TAU * cutoff / rate).exp()
    }

    #[inline(always)]
    fn run(&mut self, x: f32, a: f32) -> f32 {
        self.0 += a * (x - self.0);
        self.0
    }
}

/// A resonant two-pole filter (a trapezoidal state-variable filter, which stays stable however
/// its cutoff moves).
#[derive(Default, Clone, Copy)]
struct Svf(f32, f32);

#[derive(Clone, Copy)]
struct Tune {
    a1: f32,
    a2: f32,
    a3: f32,
    k: f32,
}

impl Tune {
    fn new(freq: f32, q: f32, rate: f32) -> Self {
        let g = (PI * (freq / rate).clamp(0.0002, 0.45)).tan();
        let k = 1.0 / q;
        let a1 = 1.0 / (1.0 + g * (g + k));
        Self { a1, a2: g * a1, a3: g * g * a1, k }
    }
}

impl Svf {
    /// (low, band, high); the band peaks at gain 1.
    #[inline(always)]
    fn run(&mut self, x: f32, c: &Tune) -> (f32, f32, f32) {
        let v3 = x - self.1;
        let v1 = c.a1 * self.0 + c.a2 * v3;
        let v2 = self.1 + c.a2 * self.0 + c.a3 * v3;
        self.0 = 2.0 * v1 - self.0;
        self.1 = 2.0 * v2 - self.1;
        let band = c.k * v1;
        (v2, band, x - band - v2)
    }

    fn settle(&mut self) {
        self.0 = settle(self.0);
        self.1 = settle(self.1);
    }
}

/// Four filters run side by side (see `Svf`), for about the price of one.
#[derive(Default, Clone, Copy)]
struct Four {
    a: [f32; 4],
    b: [f32; 4],
}

impl Four {
    /// Each filter's (low, band) of its own input.
    #[inline(always)]
    fn run(&mut self, x: [f32; 4], c: &FourTune) -> ([f32; 4], [f32; 4]) {
        let (mut low, mut band) = ([0.0; 4], [0.0; 4]);
        for k in 0..4 {
            let v3 = x[k] - self.b[k];
            let v1 = c.a1[k] * self.a[k] + c.a2[k] * v3;
            let v2 = self.b[k] + c.a2[k] * self.a[k] + c.a3[k] * v3;
            self.a[k] = 2.0 * v1 - self.a[k];
            self.b[k] = 2.0 * v2 - self.b[k];
            low[k] = v2;
            band[k] = c.k[k] * v1;
        }
        (low, band)
    }

    fn settle(&mut self) {
        for x in self.a.iter_mut().chain(&mut self.b) {
            *x = settle(*x);
        }
    }
}

struct FourTune {
    a1: [f32; 4],
    a2: [f32; 4],
    a3: [f32; 4],
    k: [f32; 4],
}

impl FourTune {
    fn new(t: [Tune; 4]) -> Self {
        Self { a1: t.map(|t| t.a1), a2: t.map(|t| t.a2), a3: t.map(|t| t.a3), k: t.map(|t| t.k) }
    }
}

/// Four loudnesses gliding over a block (see `Ramp`).
struct FourRamp {
    v: [f32; 4],
    d: [f32; 4],
}

impl FourRamp {
    fn to(state: &mut [f32; 4], target: [f32; 4]) -> Self {
        let d = std::array::from_fn(|k| (target[k] - state[k]) * (1.0 / BLOCK as f32));
        Self { v: std::mem::replace(state, target), d }
    }

    #[inline(always)]
    fn next(&mut self) -> [f32; 4] {
        for k in 0..4 {
            self.v[k] += self.d[k];
        }
        self.v
    }
}

/// A smooth random wander within 0..1: eases to a new spot, then picks another.
#[derive(Default, Clone, Copy)]
struct Drift {
    from: f32,
    to: f32,
    t: f32,
    len: f32,
}

impl Drift {
    /// Moves on by `dt` seconds, taking `lo..hi` seconds from each spot to the next.
    fn next(&mut self, n: &mut Noise, dt: f32, lo: f32, hi: f32) -> f32 {
        self.t += dt;
        if self.t >= self.len {
            self.t = 0.0;
            self.len = n.range(lo, hi);
            self.from = self.to;
            self.to = n.unit();
        }
        let u = self.t / self.len.max(1e-6);
        self.from + (self.to - self.from) * u * u * (3.0 - 2.0 * u)
    }
}

/// A ping that dies away: a bubble, a raindrop, a tooth's click, a pebble.
#[derive(Default, Clone, Copy)]
struct Ping {
    phase: f32,
    inc: f32,
    /// Change of `inc` a sample (bubbles rise in pitch as they shrink).
    rise: f32,
    amp: f32,
    fade: f32,
    left: f32,
    right: f32,
}

/// Starts a ping if one is free (they're many and short, so one missed isn't missed). `rise` is
/// how much its pitch grows in a second, `decay` the seconds it takes to fade to a third.
#[allow(clippy::too_many_arguments)]
fn ping(pool: &mut [Ping], rate: f32, freq: f32, rise: f32, decay: f32, amp: f32, pan: f32) {
    if let Some(p) = pool.iter_mut().find(|p| p.amp == 0.0) {
        let inc = (freq / rate).min(0.4);
        let a = (pan.clamp(-1.0, 1.0) + 1.0) * 0.25 * PI;
        // The sine starts from zero, so it needs no attack.
        *p = Ping {
            phase: 0.0,
            inc,
            rise: inc * rise / rate,
            amp,
            fade: (-1.0 / (decay * rate)).exp(),
            left: a.cos() * std::f32::consts::SQRT_2,
            right: a.sin() * std::f32::consts::SQRT_2,
        };
    }
}

fn run_pings(pool: &mut [Ping], l: &mut Buf, r: &mut Buf) {
    for p in pool.iter_mut().filter(|p| p.amp != 0.0) {
        for (l, r) in l.iter_mut().zip(r.iter_mut()) {
            let s = sin1(turn(&mut p.phase, p.inc)) * p.amp;
            p.amp *= p.fade;
            *l += s * p.left;
            *r += s * p.right;
        }
        p.inc = (p.inc + p.rise * BLOCK as f32).clamp(0.0, 0.45);
        if p.amp < 1e-4 {
            p.amp = 0.0;
        }
    }
}

// ── One-shot sounds ────────────────────────────────────────────────────

/// The chimes' notes, all of one scale (A major pentatonic), so that any of them can ring over
/// any other, and over the choir's A major chord.
const A4: f32 = 440.0;
const B4: f32 = 493.9;
const CS5: f32 = 554.4;
const E5: f32 = 659.3;
const FS5: f32 = 740.0;
const A5: f32 = 880.0;

/// A one-shot sound in progress.
struct Voice {
    sfx: Sfx,
    t: f32,
    gain: f32,
    /// What each side gets of it, and how much of its highs (`Lp::coef`).
    sides: [f32; 2],
    dull: [f32; 2],
    dull_lp: [Lp; 2],
    /// How much of it goes to the reverb.
    send: f32,
    /// Per-voice randomness (pitch, timing).
    seed: f32,
    n: Noise,
    pitch: f32,
    voice: [f32; 4],
    size: f32,
    manner: Manner,
    cry: Cry,
    /// Oscillators' phases, and the loudness each was left at.
    phase: [f32; 16],
    amp: [f32; 16],
    /// Other loudnesses in glide.
    env: [f32; 6],
    filter: [Svf; 6],
    drift: [Drift; 3],
    pings: [Ping; 6],
    /// Bursts so far, when the next is due, and what's left of the last one.
    bursts: u32,
    due: f32,
    burst: f32,
    /// The edge fade, and how loud it has been lately.
    edge: f32,
    loud: f32,
    /// Stolen by a louder sound: fading out over a few milliseconds.
    stolen: bool,
}

impl Voice {
    fn new(e: &SoundEvent, seed: u32, rate: f32) -> Self {
        let ok = |x: f32, lo: f32, hi: f32, or: f32| if x.is_finite() { x.clamp(lo, hi) } else { or };
        let mut n = Noise(seed | 1, noise_level(rate));
        let pan = ok(e.pan, -1.0, 1.0, 0.0);
        let dist = ok(e.dist, 0.0, 5000.0, 0.0);
        let a = (pan + 1.0) * 0.25 * PI;
        // Air soaks up the highs with distance, and the head shades the far ear.
        let air = 18_000.0 / (1.0 + dist * e.sfx.air() / 45.0);
        let air = if e.under { air.min(700.0) } else { air };
        let dull = [pan, -pan].map(|away| Lp::coef(air.min(20_000.0 * 0.2f32.powf(away.max(0.0))), rate));
        let voice = e.voice.map(|g| ok(g, 0.0, 1.0, 0.5));
        Self {
            sfx: e.sfx,
            t: 0.0,
            gain: ok(e.gain, 0.0, 4.0, 0.0),
            // A little reaches the far ear however far to one side it is.
            sides: [a.cos().max(0.12), a.sin().max(0.12)],
            dull,
            dull_lp: [Lp::default(); 2],
            // Its own sound falls off faster with distance than its echoes do.
            send: e.sfx.space() * (1.0 + 5.0 * dist / (dist + 70.0)),
            // (The first number out of the generator follows its seed too closely to use.)
            seed: (n.unit(), n.unit()).1,
            n,
            pitch: ok(e.pitch, 0.1, 8.0, 1.0),
            voice,
            size: ok(e.size, 0.05, 2.5, 1.0),
            manner: Manner::of(voice),
            cry: Cry::default(),
            phase: [0.0; 16],
            amp: [0.0; 16],
            env: [0.0; 6],
            filter: [Svf::default(); 6],
            drift: [Drift::default(); 3],
            pings: [Ping::default(); 6],
            bursts: 0,
            due: 0.0,
            burst: 0.0,
            edge: 1.0,
            loud: 0.0,
            stolen: false,
        }
    }

    fn length(&self) -> f32 {
        match self.sfx {
            Sfx::Bite => 0.3,
            Sfx::Kill => 0.75,
            Sfx::Birth => 1.8,
            Sfx::Record => 2.0,
            Sfx::Splash => 1.2,
            Sfx::Bubbles => 1.1,
            Sfx::Thunder { near: true } => 8.0,
            Sfx::Thunder { near: false } => 9.0,
            Sfx::Impact => 0.45,
            Sfx::Call => self.manner.length(),
            Sfx::Blessing => 3.6,
            Sfx::Ascend => 2.2,
            Sfx::Whoosh => 1.9,
            Sfx::Explosion => 6.0,
            Sfx::Rumble => 6.5,
            Sfx::Totem => 2.8,
        }
    }

    /// How loud it is now, roughly, for deciding which to steal. A new one hasn't shown yet.
    fn loudness(&self) -> f32 {
        if self.t < 0.1 { self.loud.max(self.gain * 0.3) } else { self.loud }
    }

    /// Adds a sine, gliding to loudness `amp` (each side times its share).
    #[allow(clippy::too_many_arguments)]
    fn sine(&mut self, k: usize, freq: f32, amp: f32, share: [f32; 2], rate: f32, l: &mut Buf, r: &mut Buf) {
        if self.amp[k] == 0.0 && amp < 1e-5 {
            return;
        }
        let mut a = Ramp::to(&mut self.amp[k], if amp < 1e-5 { 0.0 } else { amp });
        let inc = (freq / rate).clamp(0.0, 0.45);
        let p = &mut self.phase[k];
        for (l, r) in l.iter_mut().zip(r.iter_mut()) {
            let s = sin1(turn(p, inc)) * a.next();
            *l += s * share[0];
            *r += s * share[1];
        }
    }

    /// A struck bar, `u` seconds after it's hit: a string in the middle, one a hair higher that
    /// drifts from side to side against it, and a little of the octave and of the mallet's knock.
    /// (The second is upside down on one side, so on a single speaker it cancels itself rather
    /// than, twice a second, the note.) Uses sines `k` to `k + 3`.
    #[allow(clippy::too_many_arguments)]
    fn chime(&mut self, k: usize, freq: f32, u: f32, amp: f32, hold: f32, rate: f32, l: &mut Buf, r: &mut Buf) {
        if u <= 0.0 {
            return;
        }
        let rise = 1.0 - (-u * 350.0).exp();
        let a = amp * rise * (-u / hold).exp();
        self.sine(k, freq, a, [1.0; 2], rate, l, r);
        self.sine(k + 1, freq * 1.0024, a, [0.4, -0.4], rate, l, r);
        self.sine(k + 2, freq * 2.001, a * 0.3 * (-u / hold).exp(), [1.0; 2], rate, l, r);
        self.sine(k + 3, freq * 3.93, amp * 0.22 * rise * (-u * 26.0).exp(), [1.0; 2], rate, l, r);
    }

    /// A block of a creature's call. It's made as animals make theirs: folds in the throat clap
    /// together at the pitch, which gives a row of overtones, the more of them the harder it
    /// cries; and the hollows of the throat and mouth ring at pitches of their own, set by the
    /// caller's size and moving as the mouth opens and shuts. The rasp gene makes the folds
    /// flutter and let breath through, the timbre gene brightens them and sets a second part of
    /// them going at a pitch of its own, and the warble gene makes the whole waver.
    fn call(&mut self, rate: f32, l: &mut Buf, r: &mut Buf) {
        let dt = BLOCK as f32 / rate;
        let [vp, timbre, rasp, warble] = self.voice;
        let size = self.size.max(0.4);
        let Manner { cries, long, rest, drag, peak, climb, fall, onset, tongue, wide } = self.manner;
        if self.bursts < cries && self.t >= self.cry.next {
            let k = self.bursts as i32;
            let slow = drag.powi(k);
            self.bursts += 1;
            // The last of several is let go: longer, lower and falling further.
            let last = self.bursts == cries && cries > 1;
            let long = long * slow * self.n.range(0.85, 1.1) * if last { 1.12 } else { 1.0 };
            self.cry = Cry {
                began: self.t,
                long,
                next: self.t + long + rest * slow * self.n.range(0.8, 1.1),
                high: self.n.range(-0.07, 0.07) - 0.05 * k as f32 * fall,
                loud: if k == 0 { 1.0 } else { self.n.range(0.65, 0.95) },
                sweep: self.n.range(0.65, 1.2) * if last { 1.25 } else { 1.0 },
                peak: (peak * self.n.range(0.75, 1.25)).min(0.8),
            };
        }
        let Cry { began, long, high, loud, sweep, peak, .. } = self.cry;
        let u = (self.t - began) / long;
        if u >= 1.0 && self.amp[0] == 0.0 {
            if self.bursts == cries {
                self.t = self.length();
            }
            return;
        }
        let u = u.min(1.0);
        // The pitch: up to its peak and down again, further the way its brain bends it, never
        // quite steady.
        let bend = sweep * if u < peak { -climb * (1.0 - u / peak).powi(2) } else { -fall * ((u - peak) / (1.0 - peak)).powi(2) };
        let slip = self.drift[0].next(&mut self.n, dt, 0.02, 0.07) - 0.5;
        let rough = self.n.next() * rasp * rasp * 0.05;
        let pace = 0.8 + 0.4 * self.drift[1].next(&mut self.n, dt, 0.1, 0.3);
        let waver = sin1(turn(&mut self.phase[3], ((4.5 + 15.0 * warble) * pace * dt).min(0.5)));
        // It takes a moment to get going.
        let warbling = warble * (0.3 + 0.7 * (u * 3.0).min(1.0));
        let octaves = high + bend + 0.3 * self.pitch.log2() * u + 0.13 * warbling * waver + slip * (0.02 + 0.05 * rasp) + rough;
        let f = (110.0 * 10f32.powf(vp) * self.pitch * 2f32.powf(octaves)).min(rate * 0.2);
        // How hard it cries.
        let come = (u / onset).min(1.0);
        let go = ((1.0 - u) / 0.42).min(1.0);
        let shake = self.drift[2].next(&mut self.n, dt, 0.015, 0.06) - 0.5;
        let hard = come * come * (3.0 - 2.0 * come) * go * go * (3.0 - 2.0 * go);
        let loud = hard * loud * (1.0 - 0.3 * u) * (1.0 + (0.12 + 0.5 * rasp) * shake) * (1.0 - 0.45 * warbling * (0.5 - 0.5 * waver));
        // Overtones fall off evenly above the pitch, a little for each hertz.
        let bright = (420.0 + 2300.0 * timbre * timbre.sqrt()) * (0.45 + 0.55 * hard) / size.sqrt();
        let a = (-f / bright).exp().clamp(0.02, 0.97);
        let (num, den, twice) = (1.0 - a * a, 1.0 + a * a, 2.0 * a);
        let even = ((1.0 - a * a) / (2.0 * a * a)).sqrt();
        // The hollows it rings in: lower in a big head, higher as the mouth opens.
        let small = (0.72 + 0.75 * vp) / size;
        let open = wide * hard;
        let front = tongue[0] + (tongue[1] - tongue[0]) * u;
        let f1 = ((290.0 + 560.0 * open) * small).max(f * 1.03);
        let f2 = ((780.0 + 1350.0 * front + 200.0 * open) * small).min(3300.0).max(f1 * 1.35);
        let f3 = (2500.0 * small).min(4600.0).max(f2 * 1.2);
        // (Each hollow's pitch, how sharply it rings, and how much of it is heard; the last is no
        // hollow but the chest, humming along.)
        let rings = [(f1, 4.5, 1.0), (f2, 7.0, 0.62), (f3, 7.0, 0.3), (f * 1.05, 1.2, 0.35)];
        let c = FourTune::new(rings.map(|(f, q, _)| Tune::new(f, q, rate)));
        // Whether an overtone happens to sit on a hollow makes a big difference to how loud it
        // is: most of that is taken out again, or some creatures would drown out the rest.
        let (mut power, mut part) = (0.0, 1.0);
        for n in 1..=16 {
            part *= a * a;
            let f = n as f32 * f;
            power += part * rings.iter().map(|&(ring, q, much)| much * much / (1.0 + (q * (f / ring - ring / f)).powi(2))).sum::<f32>();
        }
        let level = (0.45 * (2.0 * power * even * even + 1e-3).powf(-0.425)).min(3.0);
        let mut amp = Ramp::to(&mut self.amp[0], if u >= 1.0 { 0.0 } else { loud * level });
        let mut hollows = Four { a: std::array::from_fn(|k| self.filter[k].0), b: std::array::from_fn(|k| self.filter[k].1) };
        // Breath: a puff as it starts, then as much as the folds let by.
        let mut air = Ramp::to(&mut self.env[0], 0.05 + 0.5 * (-u * 14.0).exp() + 1.1 * rasp * rasp);
        let mut hoarse = Ramp::to(&mut self.env[1], 0.75 * rasp * (0.6 + 0.8 * shake.abs()));
        let mut split = Ramp::to(&mut self.env[2], 0.7 * ((timbre - 0.45) / 0.55).clamp(0.0, 1.0) * hard);
        let (inc, half, other) = (f / rate, 0.5 * f / rate, f * (0.62 + 0.75 * timbre) / rate);
        let [p, p2, p3, ..] = &mut self.phase;
        for (l, r) in l.iter_mut().zip(r.iter_mut()) {
            let clap = sin1(turn(p, inc) + 0.25);
            let folds = (num / (den - twice * clap) - 1.0) * even;
            let folds = folds * (1.0 + hoarse.next() * sin1(turn(p2, half)) + split.next() * sin1(turn(p3, other)));
            let breath = self.n.hiss() * air.next() * (0.65 + 0.35 * clap);
            let x = folds + breath;
            let (_, [r1, r2, r3, body]) = hollows.run([x, x, x, folds], &c);
            let e = amp.next();
            let mid = r1 + 0.35 * body - 0.62 * r2;
            *l += (mid + 0.34 * r3) * e;
            *r += (mid + 0.22 * r3 - 0.1 * r2) * e;
        }
        hollows.settle();
        for k in 0..4 {
            self.filter[k] = Svf(hollows.a[k], hollows.b[k]);
        }
    }

    /// Fills a block.
    fn block(&mut self, rate: f32, l: &mut Buf, r: &mut Buf) {
        l.fill(0.0);
        r.fill(0.0);
        let dt = BLOCK as f32 / rate;
        self.t += dt;
        let t = self.t;
        let len = self.length();
        match self.sfx {
            Sfx::Bite => {
                // Teeth meet, then grind shut through something wet, over the jaw's knock.
                let close = 0.035 + 0.03 * self.seed;
                if (self.bursts == 0) || (self.bursts == 1 && t >= close) {
                    let first = self.bursts == 0;
                    for _ in 0..2 {
                        let (f, pan) = (self.n.range(1500.0, 3200.0), self.n.next() * 0.3);
                        ping(&mut self.pings, rate, f, 0.0, 0.004, if first { 0.5 } else { 0.35 }, pan);
                    }
                    self.bursts += 1;
                    self.burst = if first { 0.8 } else { 1.0 };
                }
                let wet = self.burst * self.n.range(0.35, 1.0);
                self.burst *= (-dt * 26.0).exp();
                let mut g = Ramp::to(&mut self.env[0], wet * 3.0);
                let c = Tune::new(500.0 + 1500.0 * self.burst, 0.9, rate);
                for (l, r) in l.iter_mut().zip(r.iter_mut()) {
                    let s = self.filter[0].run(self.n.hiss(), &c).1 * g.next();
                    *l += s;
                    *r += s;
                }
                let knock = (1.0 - (-t * 500.0).exp()) * (-t * 34.0).exp();
                let jaw = 0.75 + 0.6 * self.seed;
                self.sine(0, jaw * (120.0 + 40.0 * (-t * 30.0).exp()), knock * 0.6, [1.0; 2], rate, l, r);
                self.sine(1, jaw * (215.0 + 70.0 * (-t * 30.0).exp()), knock * 0.5, [1.0; 2], rate, l, r);
            }
            Sfx::Kill => {
                // Bones giving way at uneven moments, flesh, and the weight behind it.
                if self.bursts < 7 && t >= self.due {
                    let hit = if self.bursts == 0 { 1.0 } else { self.n.range(0.35, 0.9) };
                    for _ in 0..2 {
                        let (f, d, pan) = (self.n.range(450.0, 2100.0), self.n.range(0.005, 0.014), self.n.next() * 0.35);
                        ping(&mut self.pings, rate, f, 0.0, d, hit * 0.45, pan);
                    }
                    self.burst = self.burst.max(hit);
                    self.bursts += 1;
                    self.due = t + self.n.range(0.012, 0.07);
                }
                let crunch = self.burst * self.n.range(0.4, 1.0);
                self.burst *= (-dt * 38.0).exp();
                let mut g = Ramp::to(&mut self.env[0], crunch * 2.4);
                let mut flesh = Ramp::to(&mut self.env[1], (-t * 9.0).exp() * self.n.range(0.7, 1.0) * 3.2);
                let (hi, lo) = (Tune::new(1300.0, 0.7, rate), Tune::new(260.0 + 300.0 * (-t * 14.0).exp(), 0.7, rate));
                for (l, r) in l.iter_mut().zip(r.iter_mut()) {
                    let (g, f) = (g.next(), flesh.next());
                    let body = self.filter[2].run(self.n.hiss(), &lo).0 * f;
                    *l += self.filter[0].run(self.n.hiss(), &hi).1 * g + body;
                    *r += self.filter[1].run(self.n.hiss(), &hi).1 * g + body;
                }
                let thud = (1.0 - (-t * 400.0).exp()) * (-t * 11.0).exp();
                let f = (62.0 + 30.0 * (-t * 18.0).exp()) * (0.85 + 0.35 * self.seed);
                self.sine(0, f, thud * 0.45, [1.0; 2], rate, l, r);
                self.sine(1, f * 1.59, thud * 0.25, [1.0; 2], rate, l, r);
            }
            Sfx::Birth => {
                // Two soft notes, a different pair each time but always of the one scale, with a
                // low note swelling under them.
                let (a, b) = [(A4, E5), (CS5, A5), (B4, FS5), (E5, A5), (A4, CS5)][((self.seed * 5.0) as usize).min(4)];
                self.chime(0, a, t, 0.4, 0.42, rate, l, r);
                self.chime(4, b, t - 0.15, 0.34, 0.5, rate, l, r);
                let warm = (1.0 - (-t * 9.0).exp()) * (-t * 2.6).exp();
                self.sine(8, a * 0.5, warm * 0.22, [1.0; 2], rate, l, r);
            }
            Sfx::Record => {
                // A rising arpeggio, its last note left to ring.
                for (k, f) in [A4, CS5, E5].into_iter().enumerate() {
                    self.chime(k * 4, f, t - k as f32 * 0.1, 0.3, 0.32, rate, l, r);
                }
                self.chime(12, A5, t - 0.3, 0.36, 0.6, rate, l, r);
            }
            Sfx::Splash => {
                // The slap, the hole it makes in the water, the spray thrown up, then bubbles
                // and the spray falling back in.
                let slap = (-t * 38.0).exp();
                let spray = (1.0 - (-t * 45.0).exp()) * (-t * 6.0).exp();
                let mut low = Ramp::to(&mut self.env[0], slap * 1.6 + spray * 1.3);
                let flutter = self.n.range(0.75, 1.0);
                let mut high = Ramp::to(&mut self.env[1], (slap * 0.8 + spray * 1.0) * flutter);
                let (lo, hi) = (Tune::new(320.0 + 1500.0 * (-t * 9.0).exp(), 0.7, rate), Tune::new(2600.0, 0.6, rate));
                for (l, r) in l.iter_mut().zip(r.iter_mut()) {
                    let (a, b) = (low.next(), high.next());
                    let (x, y) = (self.n.hiss(), self.n.hiss());
                    *l += self.filter[0].run(x, &lo).0 * a + self.filter[2].run(x, &hi).2 * b * 0.5;
                    *r += self.filter[1].run(y, &lo).0 * a + self.filter[3].run(y, &hi).2 * b * 0.5;
                }
                let plunge = (1.0 - (-t * 60.0).exp()) * (-t * 13.0).exp();
                self.sine(0, 95.0 + 130.0 * (-t * 16.0).exp(), plunge * 0.4, [1.0; 2], rate, l, r);
                let busy = if t < 0.08 { 0.0 } else { 75.0 * (-(t - 0.08) * 3.6).exp() };
                if self.n.unit() < busy * dt {
                    let small = self.n.unit();
                    let (f, pan) = (380.0 + 1700.0 * small * small, self.n.next() * 0.7);
                    let (amp, rise) = (self.n.range(0.04, 0.2) * (1.0 - 0.5 * small), self.n.range(2.0, 7.0));
                    ping(&mut self.pings, rate, f, rise, 0.02 - 0.012 * small, amp, pan);
                }
            }
            Sfx::Bubbles => {
                // Air glugging up: strings of bubbles, each rising in pitch as it nears the top.
                if t >= self.due && t < len - 0.15 {
                    self.bursts += 1;
                    let gap = if self.bursts.is_multiple_of(4) { self.n.range(0.12, 0.2) } else { self.n.range(0.035, 0.08) };
                    self.due = t + gap;
                    let (f, d) = (self.n.range(260.0, 820.0), self.n.range(0.018, 0.04));
                    let (amp, rise, pan) = (self.n.range(0.25, 0.6), self.n.range(6.0, 16.0), self.n.next() * 0.4);
                    ping(&mut self.pings, rate, f, rise, d, amp, pan);
                    self.burst = 1.0;
                }
                self.burst *= (-dt * 22.0).exp();
                let mut g = Ramp::to(&mut self.env[0], self.burst * 0.35);
                let c = Tune::new(330.0 + 250.0 * self.seed, 2.5, rate);
                for (l, r) in l.iter_mut().zip(r.iter_mut()) {
                    let s = self.filter[0].run(self.n.hiss(), &c).1 * g.next();
                    *l += s;
                    *r += s;
                }
            }
            Sfx::Thunder { near } => {
                // Close by, a handful of cracks tearing across the sky and a boom; then claps
                // rolling in from different parts of the bolt, ever duller. There's enough
                // midrange in it to carry on small speakers, not just sub-bass.
                if near {
                    if self.bursts < 8 && t >= self.due {
                        self.burst = if self.bursts == 0 { 1.0 } else { self.n.range(0.3, 0.9) * (1.0 - 0.08 * self.bursts as f32) };
                        self.bursts += 1;
                        self.due = t + self.n.range(0.02, 0.11);
                    }
                    let mut crack = Ramp::to(&mut self.env[0], self.burst * 1.2);
                    self.burst *= (-dt * 32.0).exp();
                    let rough = self.n.range(0.5, 1.0);
                    let mut tear = Ramp::to(&mut self.env[1], (-t * 4.2).exp() * rough * 2.3);
                    let (hi, mid) = (Tune::new(2000.0, 0.7, rate), Tune::new(500.0 + 1300.0 * (-t * 5.0).exp(), 0.6, rate));
                    for (l, r) in l.iter_mut().zip(r.iter_mut()) {
                        let (c, e) = (crack.next(), tear.next());
                        let (x, y) = (self.n.hiss(), self.n.hiss());
                        *l += self.filter[2].run(x, &hi).2 * c + self.filter[4].run(x, &mid).1 * e;
                        *r += self.filter[3].run(y, &hi).2 * c + self.filter[5].run(y, &mid).1 * e;
                    }
                    let boom = (1.0 - (-t * 30.0).exp()) * (-t * 2.6).exp();
                    self.sine(0, 44.0 + 26.0 * (-t * 5.0).exp(), boom * 0.4, [1.0; 2], rate, l, r);
                }
                let shared = self.drift[0].next(&mut self.n, dt, 0.25, 0.7);
                let (rise, fall, bright) = if near { (14.0, 0.5, 420.0) } else { (1.6, 0.42, 260.0) };
                let swell = (1.0 - (-t * rise).exp()) * (-t * fall).exp();
                let cut = 120.0 + bright * (0.7 + 0.6 * self.seed) * (-t * 0.45).exp();
                for (side, out) in [&mut *l, &mut *r].into_iter().enumerate() {
                    let own = self.drift[1 + side].next(&mut self.n, dt, 0.2, 0.6);
                    let roll = 0.6 * shared + 0.4 * own;
                    let mut g = Ramp::to(&mut self.env[2 + side], swell * (0.4 + 1.4 * roll * roll) * 4.5);
                    let c = Tune::new(cut * (0.75 + 0.6 * roll), 0.6, rate);
                    let f = &mut self.filter[side];
                    for x in out.iter_mut() {
                        let (low, band, _) = f.run(self.n.hiss(), &c);
                        *x += (low + 0.35 * band) * g.next();
                    }
                }
            }
            Sfx::Call => return self.call(rate, l, r),
            Sfx::Blessing => {
                // A soft "ah" on a major chord, each note two voices a little out of tune with
                // each other and gently wavering, swelling in and dying away, with high bells.
                let swell = (t / 0.7).min(1.0).powf(1.5) * ((len - t) / 1.8).clamp(0.0, 1.0);
                let mut choir = [[0.0; BLOCK]; 2];
                for (k, f) in [220.0f32, 277.2, 329.6, 440.0, 554.4].into_iter().enumerate() {
                    for (side, out) in choir.iter_mut().enumerate() {
                        let d = side as f32 * 2.0 - 1.0;
                        let waver = 1.0 + 0.004 * (TAU * (4.6 + 0.4 * k as f32 + 0.3 * d) * t + k as f32).sin();
                        let inc = f * (1.0 + d * 0.003) * waver / rate;
                        let p = &mut self.phase[k * 2 + side];
                        for x in out.iter_mut() {
                            // Overtones 2 and 3 by the sum formulas.
                            let s = sin1(turn(p, inc));
                            let c = sin1(*p + 0.25);
                            *x += s + 0.9 * s * c + 0.3 * s * (3.0 - 4.0 * s * s);
                        }
                    }
                }
                let mut g = Ramp::to(&mut self.env[0], swell * 0.1);
                let mut air = Ramp::to(&mut self.env[1], swell * 0.5);
                let (ah1, ah2) = (Tune::new(780.0, 2.0, rate), Tune::new(1180.0, 3.0, rate));
                for i in 0..BLOCK {
                    let (g, air) = (g.next(), air.next());
                    for (side, out) in [&mut *l, &mut *r].into_iter().enumerate() {
                        let x = choir[side][i] + self.n.hiss() * air;
                        let (low, a, _) = self.filter[side].run(x, &ah1);
                        let b = self.filter[2 + side].run(x, &ah2).1;
                        out[i] += (0.75 * low + 1.1 * a + 0.8 * b) * g;
                    }
                }
                for (k, f) in [1760.0f32, 2217.5, 2637.0, 3520.0].into_iter().enumerate() {
                    let u = t - 0.15 - k as f32 * 0.22;
                    if u > 0.0 {
                        let a = 0.1 * (1.0 - (-u * 250.0).exp()) * (-u * 2.3).exp();
                        self.sine(10 + k, f, a, if k % 2 == 0 { [1.0, 0.5] } else { [0.5, 1.0] }, rate, l, r);
                    }
                }
            }
            Sfx::Ascend => {
                // Bell partials gliding up an octave as they fade, over a breath of rising air,
                // with sparks flying off.
                let u = (t / len).min(1.0);
                let env = (t / 0.04).min(1.0) * (1.0 - u).powf(1.5);
                let up = 2f32.powf(u);
                for (k, f) in [660.0f32, 990.0, 1320.0, 1980.0].into_iter().enumerate() {
                    let a = env * 0.2 / (k as f32 + 1.0);
                    // (As in `chime`: the second drifts from side to side, and leaves mono alone.)
                    self.sine(k * 2, f * up, a, [1.0; 2], rate, l, r);
                    self.sine(k * 2 + 1, f * up * 1.004, a, [0.5, -0.5], rate, l, r);
                }
                if self.n.unit() < 16.0 * (1.0 - u) * dt {
                    let f = [E5, A5, CS5 * 2.0, E5 * 2.0][(self.n.unit() * 3.99) as usize] * 2.0;
                    let pan = self.n.next();
                    ping(&mut self.pings, rate, f, 0.0, 0.07, 0.09 * (1.0 - u), pan);
                }
                let mut g = Ramp::to(&mut self.env[0], env * (1.0 - u) * 0.5);
                let c = Tune::new(1800.0 + 3500.0 * u, 0.8, rate);
                for (l, r) in l.iter_mut().zip(r.iter_mut()) {
                    let g = g.next();
                    *l += self.filter[0].run(self.n.hiss(), &c).1 * g;
                    *r += self.filter[1].run(self.n.hiss(), &c).1 * g;
                }
            }
            Sfx::Whoosh => {
                // Roaring noise, louder and brighter as it comes, cut off by the impact.
                let u = (t / len).min(1.0);
                let come = (0.05 + u * u) * ((len - t) / 0.05).clamp(0.0, 1.0);
                let cut = 220.0 + 2000.0 * u * u;
                let (roar, deep) = (Tune::new(cut, 0.9, rate), Tune::new(90.0 + 130.0 * u, 0.7, rate));
                for (side, out) in [&mut *l, &mut *r].into_iter().enumerate() {
                    let flutter = 0.6 + 0.7 * self.drift[side].next(&mut self.n, dt, 0.015, 0.05);
                    let mut g = Ramp::to(&mut self.env[side], come * flutter * 2.0);
                    for x in out.iter_mut() {
                        let w = self.n.hiss();
                        *x += (self.filter[side].run(w, &roar).1 + 2.2 * self.filter[2 + side].run(w, &deep).0) * g.next();
                    }
                }
            }
            Sfx::Explosion => {
                // A crack, a thump in the chest, a roar closing down, and what it threw up
                // pattering back to earth. Falling land (a lower `pitch`) has no crack, only weight.
                let sharp = ((self.pitch - 0.7) / 0.3).clamp(0.0, 1.0);
                let crack = Ramp::to(&mut self.env[0], (-t * 26.0).exp() * 1.3 * sharp);
                let hi = Tune::new(2600.0, 0.7, rate);
                let swell = (1.0 - (-t * 60.0).exp()) * (0.6 * (-t * 1.4).exp() + 0.4 * (-t * 0.65).exp());
                for (side, out) in [&mut *l, &mut *r].into_iter().enumerate() {
                    let roll = 0.55 + 0.8 * self.drift[side].next(&mut self.n, dt, 0.08, 0.35);
                    let mut g = Ramp::to(&mut self.env[1 + side], swell * roll * 4.0);
                    let c = Tune::new(150.0 + (700.0 + 1200.0 * sharp) * (-t * 1.7).exp(), 0.6, rate);
                    let mut crack = crack;
                    for x in out.iter_mut() {
                        let w = self.n.hiss();
                        let (low, band, _) = self.filter[side].run(w, &c);
                        *x += self.filter[2 + side].run(w, &hi).2 * crack.next() + (low + 0.7 * band) * g.next();
                    }
                }
                let thump = (1.0 - (-t * 250.0).exp()) * (-t * 3.2).exp();
                let f = (30.0 + 45.0 * (-t * 7.0).exp()) * (0.8 + 0.2 * sharp);
                self.sine(0, f, thump * 1.0, [1.0; 2], rate, l, r);
                self.sine(1, f * 2.01, thump * 0.6, [1.0; 2], rate, l, r);
                let falling = if t < 0.5 { 0.0 } else { 38.0 * (-(t - 0.5) * 1.1).exp() };
                if self.n.unit() < falling * dt {
                    let (f, d, amp, pan) = (self.n.range(180.0, 1500.0), self.n.range(0.004, 0.012), self.n.range(0.05, 0.3), self.n.next());
                    ping(&mut self.pings, rate, f, 0.0, d, amp, pan);
                }
            }
            Sfx::Rumble => {
                let env = (t / 0.3).min(1.0) * ((len - t) / 2.0).clamp(0.0, 1.0);
                let shudder = 0.6 + 0.4 * (t * 9.0).sin() * (t * 3.1 + self.seed).sin();
                let c = Tune::new(105.0, 0.8, rate);
                // Cracks: sharp bursts at uneven moments.
                if t >= self.due {
                    if self.due > 0.0 {
                        self.burst = self.n.range(0.4, 1.0);
                        let (f, pan) = (self.n.range(250.0, 900.0), self.n.next() * 0.8);
                        ping(&mut self.pings, rate, f, 0.0, 0.012, 0.5 * env, pan);
                    }
                    self.due = t + self.n.range(0.12, 0.6);
                }
                let crack = Ramp::to(&mut self.env[2], self.burst * env * 1.1);
                self.burst *= (-dt * 42.0).exp();
                let hi = Tune::new(1100.0, 0.6, rate);
                for (side, out) in [&mut *l, &mut *r].into_iter().enumerate() {
                    let own = 0.7 + 0.6 * self.drift[side].next(&mut self.n, dt, 0.06, 0.2);
                    let mut g = Ramp::to(&mut self.env[side], env * shudder * own * 7.0);
                    let mut crack = crack;
                    for x in out.iter_mut() {
                        let w = self.n.hiss();
                        let (low, band, _) = self.filter[side].run(w, &c);
                        *x += (low + 0.25 * band) * g.next() + self.filter[2 + side].run(w, &hi).1 * crack.next();
                    }
                }
            }
            Sfx::Totem => {
                // A post struck home, skin and wood, then its hum: a fifth, with the note between
                // them that makes it sweet (love), bare and beating (war) or uneasy (fear).
                let knock = (1.0 - (-t * 400.0).exp()) * (-t * 7.0).exp();
                let f = 65.0 + 60.0 * (-t * 24.0).exp();
                self.sine(0, f, knock * 0.8, [1.0; 2], rate, l, r);
                self.sine(1, f * 2.3, knock * 0.4, [1.0; 2], rate, l, r);
                let mut slap = Ramp::to(&mut self.env[0], (-t * 48.0).exp() * 1.4);
                let c = Tune::new(620.0, 0.8, rate);
                for (l, r) in l.iter_mut().zip(r.iter_mut()) {
                    let s = self.filter[0].run(self.n.hiss(), &c).1 * slap.next();
                    *l += s;
                    *r += s;
                }
                let (third, fifth) = if self.pitch > 1.05 {
                    (1.26, 1.5)
                } else if self.pitch < 0.95 {
                    (1.189, 1.414)
                } else {
                    (1.02, 1.5)
                };
                let hum = (t / 0.25).min(1.0).powi(2) * (-t * 1.3).exp() * 0.2;
                for (k, (f, a)) in [(1.0, 1.0), (third, 0.7), (fifth, 0.8), (2.0, 0.5), (2.0 * third, 0.25), (2.0 * fifth, 0.2)].into_iter().enumerate() {
                    let share = if k % 2 == 0 { [1.0, 0.7] } else { [0.7, 1.0] };
                    self.sine(2 + k, 147.0 * f, hum * a, share, rate, l, r);
                }
            }
            Sfx::Impact => {
                // A body's weight landing: a dull thud, the slap of skin over it, and a little grit
                // thrown up. `pitch` drops for heavy parts. The thud is mostly noise: flesh has no
                // note to it, and a tone sagging in pitch is a kick drum. A light one is a footfall:
                // all pat and no weight, or a herd on the move would be one long rumble.
                let hard = self.size.min(1.0);
                // No two land quite alike.
                let p = self.pitch * (0.8 + 0.42 * self.seed);
                let f = (74.0 + 30.0 * (-t * 30.0).exp()) * p;
                let knock = hard * (1.0 - (-t * 500.0).exp()) * (-t * 26.0).exp();
                self.sine(0, f, knock * 0.4, [1.0; 2], rate, l, r);
                self.sine(1, f * 1.59, knock * 0.3, [1.0; 2], rate, l, r);
                let mut slap = Ramp::to(&mut self.env[0], (-t * (62.0 - 20.0 * hard)).exp() * 2.6);
                let mut thud = Ramp::to(&mut self.env[1], hard * (1.0 - (-t * 400.0).exp()) * (-t * (17.0 + 9.0 * self.seed)).exp() * 5.0);
                let (hi, lo) = (Tune::new((420.0 + 260.0 * hard) * p, 0.7, rate), Tune::new((135.0 + 120.0 * (-t * 25.0).exp()) * p, 0.9, rate));
                for (l, r) in l.iter_mut().zip(r.iter_mut()) {
                    let w = self.n.hiss();
                    let s = self.filter[0].run(w, &hi).1 * slap.next() + self.filter[1].run(w, &lo).1 * thud.next();
                    *l += s;
                    *r += s;
                }
                if t < 0.25 && self.n.unit() < 55.0 * hard * dt {
                    let (f, amp, pan) = (self.n.range(900.0, 3200.0), hard * self.n.range(0.03, 0.13), self.n.next() * 0.6);
                    ping(&mut self.pings, rate, f, 0.0, 0.003, amp, pan);
                }
            }
        }
        run_pings(&mut self.pings, l, r);
        for f in &mut self.filter {
            f.settle();
        }
    }

    /// Makes a block and mixes it into the output and the reverb's input. False once it's over.
    fn mix(&mut self, rate: f32, out: &mut [Buf; 2], send: &mut [Buf; 2]) -> bool {
        let (mut l, mut r) = ([0.0; BLOCK], [0.0; BLOCK]);
        self.block(rate, &mut l, &mut r);
        // Whatever is left of a sound at its end fades out: long ones ebb away, short ones, calls
        // and the whoosh (which the impact cuts off) just don't click.
        let len = self.length();
        let left = len - self.t;
        let ebb = if len > 1.5 && !matches!(self.sfx, Sfx::Whoosh | Sfx::Call) { 0.3 * len } else { 0.012 };
        let mut edge = (left / ebb).clamp(0.0, 1.0);
        if self.stolen {
            edge = edge.min((self.edge - BLOCK as f32 / (0.006 * rate)).max(0.0));
        }
        let mut edge = Ramp::to(&mut self.edge, edge);
        let gain = self.gain * self.sfx.trim();
        let mut peak = 0.0f32;
        for i in 0..BLOCK {
            let g = edge.next() * gain;
            let pair = [l[i], r[i]];
            for side in 0..2 {
                let x = self.dull_lp[side].run(pair[side] * g, self.dull[side]) * self.sides[side];
                out[side][i] += x;
                send[side][i] += x * self.send;
                peak = peak.max(x.abs());
            }
        }
        for lp in &mut self.dull_lp {
            lp.0 = settle(lp.0);
        }
        self.loud = peak.max(self.loud * 0.97);
        left > 0.0 && !(self.stolen && self.edge <= 0.0)
    }
}

// ── Ambience ───────────────────────────────────────────────────────────

/// One wave coming in: it swells, breaks, and its foam hisses back down the beach.
#[derive(Default, Clone, Copy)]
struct Wave {
    /// Seconds since it began (`WAVE` and up: none).
    age: f32,
    size: f32,
    /// How far the right side runs behind the left, seconds: it breaks along the beach.
    skew: f32,
    /// Where else along the beach it breaks: how long after, and how heavily.
    more: [(f32, f32); 2],
    /// Its roll, left and right, then its foam.
    filter: Four,
    env: [f32; 4],
}

/// How long a wave lasts, and when in that it breaks.
const WAVE: f32 = 11.0;
const BREAK: f32 = 3.0;

/// What each side gets of something `pan` to one side (-1..1), never all to one ear.
fn lean(pan: f32) -> [f32; 2] {
    let a = (pan.clamp(-1.0, 1.0) * 0.75 + 1.0) * 0.25 * PI;
    [a.cos(), a.sin()].map(|x| x * std::f32::consts::SQRT_2)
}

/// Wind, rain, surf and streams. Each side has noise of its own, so they surround the listener.
struct Ambience {
    hiss: Hiss,
    /// Drops, bubbles, gusts and waves take their timing from here.
    pace: Noise,
    gust: Drift,
    squall: [Drift; 2],
    /// The gust the leaves are still answering.
    leaf_gust: [f32; 2],
    tune: [Drift; 2],
    flutter: [Drift; 2],
    /// The wind's body, left and right, then its hollow note; and the leaves.
    wind: [Four; 2],
    wind_env: [[f32; 4]; 2],
    sheet: [Drift; 2],
    /// The rain's hiss, left and right, then its patter lower down.
    rain: Four,
    rain_env: [f32; 4],
    drops: [Ping; 24],
    waves: [Wave; 3],
    next_wave: f32,
    /// The sea beyond, left and right.
    bed: Four,
    bed_env: [f32; 4],
    pan: [f32; 2],
    /// A stream's rush, left and right, then its chatter over the stones.
    stream: Four,
    stream_env: [f32; 4],
    chatter: [Drift; 4],
    bubbles: [Ping; 12],
    dull: [Lp; 2],
}

impl Ambience {
    fn new(rate: f32) -> Self {
        Self {
            hiss: Hiss::new(0x1234_5678, noise_level(rate)),
            pace: Noise(0x0bad_5eed, 1.0),
            gust: Drift::default(),
            squall: [Drift::default(); 2],
            leaf_gust: [0.0; 2],
            tune: [Drift::default(); 2],
            flutter: [Drift::default(); 2],
            wind: [Four::default(); 2],
            wind_env: [[0.0; 4]; 2],
            sheet: [Drift::default(); 2],
            rain: Four::default(),
            rain_env: [0.0; 4],
            drops: [Ping::default(); 24],
            waves: [Wave { age: WAVE, ..Wave::default() }; 3],
            next_wave: 0.0,
            bed: Four::default(),
            bed_env: [0.0; 4],
            pan: [1.0; 2],
            stream: Four::default(),
            stream_env: [0.0; 4],
            chatter: [Drift::default(); 4],
            bubbles: [Ping::default(); 12],
            dull: [Lp::default(); 2],
        }
    }

    /// Forgets what is still sounding (it was muted).
    fn hush(&mut self) {
        self.drops = [Ping::default(); 24];
        self.bubbles = [Ping::default(); 12];
        self.dull = [Lp::default(); 2];
    }

    fn wind(&mut self, wind: f32, leaves: f32, night: f32, rate: f32, out: &mut [Buf; 2]) {
        let dt = BLOCK as f32 / rate;
        let gust = self.gust.next(&mut self.pace, dt, 1.4, 4.5);
        let (mut tunes, mut loud, mut leaf) = ([Tune::new(100.0, 0.5, rate); 4], [0.0; 4], [0.0; 4]);
        for side in 0..2 {
            let squall = self.squall[side].next(&mut self.pace, dt, 0.4, 1.6);
            let gust = 0.6 * gust + 0.4 * squall;
            // Leaves take a moment to stir and longer to settle.
            let leaf_gust = &mut self.leaf_gust[side];
            *leaf_gust += (gust - *leaf_gust) * (dt / if gust > *leaf_gust { 0.25 } else { 0.9 }).min(1.0);
            let blow = wind * (0.5 + 0.9 * gust) * (1.0 - 0.3 * night);
            let air = wind.powf(WIND_CURVE) * (0.35 + 1.3 * gust * gust) * WIND_TRIM * (1.0 - 0.25 * night);
            // The hollow note in it slides about with the gusts, differently on each side.
            let tune = self.tune[side].next(&mut self.pace, dt, 1.2, 3.5);
            let flutter = self.flutter[side].next(&mut self.pace, dt, 0.03, 0.14);
            tunes[side] = Tune::new(100.0 + 210.0 * blow, 0.5, rate);
            tunes[2 + side] = Tune::new((260.0 - 50.0 * night) * 2f32.powf(0.9 * blow + 1.0 * tune), 3.5, rate);
            loud[side] = air * 1.8;
            loud[2 + side] = air * (0.3 + 1.2 * tune) * (0.8 + 0.4 * night);
            leaf[side] = leaves * wind.powf(LEAF_CURVE) * (0.1 + 1.6 * *leaf_gust * *leaf_gust) * (0.35 + 0.9 * flutter) * (1.0 - 0.5 * night) * 0.1 * WIND_TRIM;
        }
        let c = FourTune::new(tunes);
        let mut g = FourRamp::to(&mut self.wind_env[0], loud);
        let [f, rustle] = &mut self.wind;
        let noise = self.hiss.block::<2>();
        for (i, [w, v]) in noise.into_iter().enumerate() {
            let ((_, x), g) = (f.run([w, v, w, v], &c), g.next());
            out[0][i] += x[0] * g[0] + x[2] * g[2];
            out[1][i] += x[1] * g[1] + x[3] * g[3];
        }
        f.settle();
        if leaf[0] + leaf[1] + self.wind_env[1][0] + self.wind_env[1][1] < 1e-7 {
            return;
        }
        // Leaf on leaf: a rustle low enough to be soft, with a drier edge over it.
        let (low, high) = (Tune::new(2100.0, 0.5, rate), Tune::new(4600.0, 0.5, rate));
        let c = FourTune::new([low, low, high, high]);
        let mut g = FourRamp::to(&mut self.wind_env[1], [leaf[0], leaf[1], leaf[0] * 0.6, leaf[1] * 0.6]);
        let noise = self.hiss.block::<2>();
        for (i, [w, v]) in noise.into_iter().enumerate() {
            let ((_, x), g) = (rustle.run([w, v, w, v], &c), g.next());
            out[0][i] += x[0] * g[0] + x[2] * g[2];
            out[1][i] += x[1] * g[1] + x[3] * g[3];
        }
        rustle.settle();
    }

    fn rain(&mut self, rain: f32, rate: f32, out: &mut [Buf; 2]) {
        let dt = BLOCK as f32 / rate;
        // The wash: countless drops too far off to tell apart, in sheets. Heavier rain sounds
        // lower and fuller, not just louder.
        let (hi, low) = (Tune::new(3600.0, 0.4, rate), Tune::new(900.0, 0.45, rate));
        let c = FourTune::new([hi, hi, low, low]);
        let sheet = [0, 1].map(|side| (0.8 + 0.4 * self.sheet[side].next(&mut self.pace, dt, 0.5, 2.0)) * rain * RAIN_TRIM);
        let patter = 0.09 + 0.09 * rain;
        let mut g = FourRamp::to(&mut self.rain_env, [sheet[0] * 0.13, sheet[1] * 0.13, sheet[0] * patter, sheet[1] * patter]);
        let noise = self.hiss.block::<4>();
        for (i, w) in noise.into_iter().enumerate() {
            let ((_, x), g) = (self.rain.run(w, &c), g.next());
            out[0][i] += x[0] * g[0] + x[2] * g[2];
            out[1][i] += x[1] * g[1] + x[3] * g[3];
        }
        self.rain.settle();
        // Over it, the ones close enough to hear land: ticks on the ground, plinks and the odd
        // fat drop, most of them faint. The ticks are too short to have a note: ones that did
        // sounded like crickets.
        for _ in 0..2 {
            let n = &mut self.pace;
            if n.unit() >= (15.0 + 90.0 * rain) * dt * 0.5 {
                continue;
            }
            let kind = n.unit();
            let (f, rise, d, amp) = if kind < 0.8 {
                (n.range(900.0, 3400.0), 0.0, n.range(0.0003, 0.0009), 0.8)
            } else if kind < 0.95 {
                (n.range(600.0, 1500.0), 6.0, n.range(0.003, 0.008), 0.32)
            } else {
                (n.range(280.0, 600.0), 9.0, n.range(0.01, 0.018), 0.45)
            };
            let near = n.unit();
            let loud = (0.12 + near * near * near) * amp * 0.34 * (0.3 + 0.7 * rain) * rain.min(0.2) * 5.0 * RAIN_TRIM;
            let pan = n.next();
            ping(&mut self.drops, rate, f, rise, d, loud, pan);
        }
    }

    fn surf(&mut self, surf: f32, pan: f32, rate: f32, out: &mut [Buf; 2]) {
        let dt = BLOCK as f32 / rate;
        self.next_wave -= dt;
        if self.next_wave <= 0.0
            && let Some(w) = self.waves.iter_mut().find(|w| w.age >= WAVE)
        {
            self.next_wave = self.pace.range(4.0, 9.0);
            let more = [(0.35, 1.0), (0.9, 2.2)].map(|(a, b)| (self.pace.range(a, b), self.pace.range(0.15, 0.75)));
            // Most are middling; now and then comes a big one.
            let size = 0.5 + 0.55 * self.pace.unit() * self.pace.unit() + 0.12 * self.pace.unit();
            *w = Wave { size, skew: self.pace.next() * 0.9, more, ..Wave::default() };
        }
        let sides = lean(pan);
        // The sea beyond, always there.
        let c = FourTune::new([Tune::new(240.0, 0.5, rate); 4]);
        let mut g = FourRamp::to(&mut self.bed_env, [surf * 0.3 * SURF_TRIM; 4]);
        let mut pans = [0, 1].map(|s| Ramp::to(&mut self.pan[s], sides[s]));
        let mut sum = [[0.0f32; BLOCK]; 2];
        for (i, [w, v]) in self.hiss.block::<2>().into_iter().enumerate() {
            let ((_, x), g) = (self.bed.run([w, v, 0.0, 0.0], &c), g.next());
            sum[0][i] = x[0] * g[0];
            sum[1][i] = x[1] * g[1];
        }
        self.bed.settle();
        for w in self.waves.iter_mut().filter(|w| w.age < WAVE) {
            w.age += dt;
            let (mut tunes, mut loud) = ([Tune::new(100.0, 0.6, rate); 4], [0.0; 4]);
            for side in 0..2 {
                let t = (w.age - w.skew * (side as f32 - 0.5)).max(0.0);
                let x = t - BREAK;
                let rise = (t / BREAK).min(1.0);
                let swell = rise * rise * rise * if x > 0.0 { (-x * 1.3).exp() } else { 1.0 };
                let (crash, foam) = if x > 0.0 {
                    let y = (x - 0.3).max(0.0);
                    let fall = |x: f32| if x > 0.0 { (1.0 - (-x * 6.0).exp()) * (-x * 1.4).exp() } else { 0.0 };
                    let crash = w.more.iter().fold(fall(x), |all, &(late, heavy)| all.max(heavy * fall(x - late)));
                    (crash, (1.0 - (-y * 2.2).exp()) * (-y * 0.6).exp())
                } else {
                    (0.0, 0.0)
                };
                // Out by the end, however slowly it ebbs.
                let end = ((WAVE - 0.6 - w.age) / 2.0).clamp(0.0, 1.0);
                let size = surf * w.size * end * SURF_TRIM;
                // Foam fizzes unevenly as it drains through the sand.
                let fizz = 0.8 + 0.4 * self.pace.unit();
                loud[side] = (0.75 * swell + 0.8 * crash) * size;
                loud[2 + side] = foam * fizz * size * 0.16;
                tunes[side] = Tune::new(150.0 + 170.0 * swell + 3200.0 * crash * crash, 0.6, rate);
                tunes[2 + side] = Tune::new(4600.0 - 2300.0 * (x / 6.0).clamp(0.0, 1.0), 0.6, rate);
            }
            let (c, mut g) = (FourTune::new(tunes), FourRamp::to(&mut w.env, loud));
            for (i, [n, m]) in self.hiss.block::<2>().into_iter().enumerate() {
                let ((low, band), g) = (w.filter.run([n, m, n, m], &c), g.next());
                sum[0][i] += low[0] * g[0] + band[2] * g[2];
                sum[1][i] += low[1] * g[1] + band[3] * g[3];
            }
            w.filter.settle();
        }
        for ((out, sum), pan) in out.iter_mut().zip(&sum).zip(&mut pans) {
            for (o, s) in out.iter_mut().zip(sum) {
                *o += s * pan.next();
            }
        }
    }

    /// Running water: a soft rush, two bands of it chattering as the water finds its way round
    /// stones, and bubbles that never fall into a pattern.
    fn stream(&mut self, stream: f32, pan: f32, rate: f32, out: &mut [Buf; 2]) {
        let dt = BLOCK as f32 / rate;
        let sides = lean(pan);
        let [a, b, c, d] = std::array::from_fn(|k| {
            let (lo, hi) = if k < 2 { (0.2, 0.7) } else { (0.05, 0.2) };
            self.chatter[k].next(&mut self.pace, dt, lo, hi)
        });
        let tune = |f: f32, q: f32| Tune::new(f, q, rate);
        let tunes = FourTune::new([
            tune(420.0 + 160.0 * a, 0.5),
            tune(420.0 + 160.0 * b, 0.5),
            tune(850.0 + 900.0 * c, 1.6),
            tune(850.0 + 900.0 * d, 1.6),
        ]);
        let g = stream * STREAM_TRIM;
        let mut g = FourRamp::to(
            &mut self.stream_env,
            [
                g * (0.05 + 0.02 * a) * sides[0],
                g * (0.05 + 0.02 * b) * sides[1],
                g * (0.015 + 0.05 * c * c) * sides[0],
                g * (0.015 + 0.05 * d * d) * sides[1],
            ],
        );
        for (i, [w, v]) in self.hiss.block::<2>().into_iter().enumerate() {
            let ((_, x), g) = (self.stream.run([w, v, w, v], &tunes), g.next());
            out[0][i] += x[0] * g[0] + x[2] * g[2];
            out[1][i] += x[1] * g[1] + x[3] * g[3];
        }
        self.stream.settle();
        let n = &mut self.pace;
        if n.unit() < 26.0 * dt {
            let small = n.unit();
            let (f, rise, d) = (330.0 + 900.0 * small * small, n.range(2.0, 9.0), n.range(0.008, 0.024));
            let (near, side) = (n.unit(), n.next() * 0.35 + pan * 0.6);
            ping(&mut self.bubbles, rate, f, rise, d, stream * STREAM_TRIM * (0.01 + 0.05 * near * near), side);
        }
    }

    /// Adds a block of everything. `levels` are wind, rain, surf, leaves, height, surf's side,
    /// stream, its side and night. None of it goes to the reverb: noise that never stops has no
    /// echo to hear, only a cost.
    fn mix(&mut self, levels: &[f32; 9], rate: f32, out: &mut [Buf; 2]) {
        let [wind, rain, surf, leaves, far, surf_pan, stream, stream_pan, night] = *levels;
        if wind > 1e-3 {
            self.wind(wind, leaves, night.clamp(0.0, 1.0), rate, out);
        }
        // What comes from the ground.
        let mut low = [[0.0f32; BLOCK]; 2];
        if rain > 1e-3 {
            self.rain(rain, rate, &mut low);
        }
        if surf > 1e-3 {
            self.surf(surf, surf_pan, rate, &mut low);
        }
        if stream > 1e-3 {
            self.stream(stream, stream_pan, rate, &mut low);
        }
        let [l, r] = &mut low;
        run_pings(&mut self.drops, l, r);
        run_pings(&mut self.bubbles, l, r);
        if self.dull.iter().all(|lp| lp.0 == 0.0) && low.iter().flatten().all(|x| *x == 0.0) {
            return;
        }
        let dull = Lp::coef(18_000.0 * 0.07f32.powf(far.clamp(0.0, 1.0)), rate);
        let [a, b] = &mut self.dull;
        for i in 0..BLOCK {
            out[0][i] += a.run(low[0][i], dull);
            out[1][i] += b.run(low[1][i], dull);
        }
        a.0 = settle(a.0);
        b.0 = settle(b.0);
    }
}

// ── The space around it ────────────────────────────────────────────────

/// The highest sample rate the reverb's delays are sized for (higher ones only shorten it).
const MAX_RATE: f32 = 192_000.0;
/// Early echoes off the ground, slopes and trunks: (seconds, loudness) for each side.
const ECHOES: [[(f32, f32); 4]; 2] = [
    [(0.0113, 0.5), (0.0231, 0.4), (0.0379, 0.32), (0.0533, 0.24)],
    [(0.0137, 0.5), (0.0197, 0.4), (0.0413, 0.32), (0.0599, 0.24)],
];
/// The late reverb's delays, seconds, unrelated so that no pitch rings.
const DELAYS: [f32; 8] = [0.0312, 0.0370, 0.0428, 0.0500, 0.0565, 0.0648, 0.0739, 0.0831];
/// What the tail is fed through first, for each side: short delays (seconds) that smear a sharp
/// sound, so that its echoes come as a wash and not as a rattle of separate knocks.
const SMEAR: [[f32; 2]; 2] = [[0.0047, 0.0083], [0.0053, 0.0071]];
const SMEARING: f32 = 0.62;
/// How long it takes to die away (by 60 dB), seconds: open country with hills, not a hall.
const REVERB_TIME: f32 = 1.5;

/// A light outdoor reverb: a few separate echoes, then a soft tail (eight delays feeding each
/// other).
struct Reverb {
    early: [Vec<f32>; 2],
    early_at: usize,
    taps: [[(usize, f32); 4]; 2],
    smear: [[(Vec<f32>, usize, usize); 2]; 2],
    lines: [Vec<f32>; 8],
    at: [usize; 8],
    len: [usize; 8],
    keep: [f32; 8],
    damp: [Lp; 8],
    damp_coef: f32,
    cut: [Lp; 2],
    cut_coef: f32,
    /// Blocks since anything was heard in it; it rests once it has emptied.
    quiet: u32,
    rest_after: u32,
}

impl Reverb {
    fn new(rate: f32) -> Self {
        let room = |secs: f32| vec![0.0; (secs * MAX_RATE) as usize + 2 * BLOCK];
        let mut s = Self {
            early: [room(0.06), room(0.06)],
            early_at: 0,
            taps: [[(0, 0.0); 4]; 2],
            smear: SMEAR.map(|side| side.map(|secs| (room(secs), 0, 1))),
            lines: DELAYS.map(room),
            at: [0; 8],
            len: [BLOCK; 8],
            keep: [0.0; 8],
            damp: [Lp::default(); 8],
            damp_coef: 0.0,
            cut: [Lp::default(); 2],
            cut_coef: 0.0,
            quiet: 0,
            rest_after: 0,
        };
        s.set_rate(rate);
        s
    }

    fn set_rate(&mut self, rate: f32) {
        let r = rate.min(MAX_RATE);
        self.clear();
        self.taps = ECHOES.map(|side| side.map(|(secs, g)| ((secs * r) as usize, g)));
        for (side, secs) in self.smear.iter_mut().zip(SMEAR) {
            for ((_, at, len), secs) in side.iter_mut().zip(secs) {
                (*at, *len) = (0, ((secs * r) as usize).max(1));
            }
        }
        for k in 0..8 {
            // Never shorter than a block, so a block can be read before it's written.
            self.len[k] = ((DELAYS[k] * r) as usize).max(BLOCK);
            self.at[k] = 0;
            self.keep[k] = 10f32.powf(-3.0 * self.len[k] as f32 / r / REVERB_TIME);
        }
        self.damp_coef = Lp::coef(3800.0, rate);
        self.cut_coef = Lp::coef(140.0, rate);
        self.rest_after = (0.15 * rate / BLOCK as f32) as u32;
    }

    fn clear(&mut self) {
        self.early.iter_mut().chain(&mut self.lines).for_each(|b| b.fill(0.0));
        self.smear.iter_mut().flatten().for_each(|(b, ..)| b.fill(0.0));
        self.damp = [Lp::default(); 8];
        self.cut = [Lp::default(); 2];
        self.quiet = u32::MAX;
    }

    /// Adds the echoes of `send` to `out`.
    fn run(&mut self, send: &mut [Buf; 2], out: &mut [Buf; 2]) {
        let loudest = |b: &[Buf; 2]| b.iter().flatten().fold(0.0f32, |m, x| m.max(x.abs()));
        if loudest(send) > 1e-6 {
            self.quiet = 0;
        } else if self.quiet > self.rest_after {
            return;
        }
        // The deepest lows stay dry, or thunder would turn to mud.
        for (b, lp) in send.iter_mut().zip(&mut self.cut) {
            for x in b.iter_mut() {
                *x -= lp.run(*x, self.cut_coef);
            }
            lp.0 = settle(lp.0);
        }
        let mut wet = [[0.0f32; BLOCK]; 2];
        let size = self.early[0].len();
        for i in 0..BLOCK {
            let at = (self.early_at + i) % size;
            self.early[0][at] = send[0][i];
            self.early[1][at] = send[1][i];
        }
        for side in 0..2 {
            for (k, &(delay, g)) in self.taps[side].iter().enumerate() {
                // Every other echo comes from across.
                let from = &self.early[(side + k) % 2];
                let mut at = (self.early_at + size - delay) % size;
                for w in wet[side].iter_mut() {
                    *w += from[at] * g;
                    at += 1;
                    if at == size {
                        at = 0;
                    }
                }
            }
        }
        self.early_at = (self.early_at + BLOCK) % size;

        for (b, smear) in send.iter_mut().zip(&mut self.smear) {
            for (line, at, len) in smear {
                let line = &mut line[..*len];
                for x in b.iter_mut() {
                    let late = line[*at];
                    let v = settle(*x + late * SMEARING);
                    line[*at] = v;
                    *x = late - v * SMEARING;
                    *at += 1;
                    if *at == line.len() {
                        *at = 0;
                    }
                }
            }
        }

        let mut d = [[0.0f32; BLOCK]; 8];
        for (k, d) in d.iter_mut().enumerate() {
            let (line, mut at) = (&self.lines[k][..self.len[k]], self.at[k]);
            for x in d.iter_mut() {
                *x = line[at];
                at += 1;
                if at == line.len() {
                    at = 0;
                }
            }
        }
        for k in 0..8 {
            let g = if k < 4 { 0.42 } else { -0.42 };
            for (w, x) in wet[k % 2].iter_mut().zip(&d[k]) {
                *w += x * g;
            }
        }
        // Mix the lines into each other without gaining or losing anything (a Hadamard matrix).
        for step in [1, 2, 4] {
            for k in (0..8).filter(|k| k & step == 0) {
                let (a, b) = d.split_at_mut(k + step);
                for (x, y) in a[k].iter_mut().zip(b[0].iter_mut()) {
                    (*x, *y) = (*x + *y, *x - *y);
                }
            }
        }
        for (k, d) in d.iter().enumerate() {
            let line = &mut self.lines[k][..self.len[k]];
            let (g, lp) = (self.keep[k] * 0.353_553_4, &mut self.damp[k]);
            // It's fed by the later echoes' source, so it builds up behind them.
            let input = &send[k % 2];
            let mut at = self.at[k];
            for (x, s) in d.iter().zip(input) {
                line[at] = settle(lp.run(x * g + s * 0.5, self.damp_coef));
                at += 1;
                if at == line.len() {
                    at = 0;
                }
            }
            lp.0 = settle(lp.0);
            self.at[k] = at;
        }
        self.quiet = if loudest(&wet) > 1e-6 { 0 } else { self.quiet.saturating_add(1) };
        for (o, w) in out.iter_mut().flatten().zip(wet.iter().flatten()) {
            *o += w;
        }
    }
}

// ── The limiter ────────────────────────────────────────────────────────

/// Peaks below this pass untouched.
const KNEE: f32 = 0.55;
/// None ever gets past this.
const CEILING: f32 = 0.97;

/// How much to turn a peak down: not at all below the knee, then ever more, so that louder
/// always stays louder but never reaches the ceiling.
fn duck(peak: f32) -> f32 {
    if peak <= KNEE {
        1.0
    } else {
        let room = CEILING - KNEE;
        (KNEE + room * (1.0 - (-(peak - KNEE) / room).exp())) / peak
    }
}

/// Turns both sides down together ahead of a peak and eases back after it. Unlike clipping, it
/// changes the loudness for a moment rather than the shape of the wave. It works two blocks
/// behind (3 ms) to see peaks coming.
struct Limiter {
    held: [[Buf; 2]; 2],
    need: [f32; 2],
    gain: f32,
}

impl Limiter {
    fn new() -> Self {
        Self { held: [[[0.0; BLOCK]; 2]; 2], need: [1.0; 2], gain: 1.0 }
    }

    fn run(&mut self, io: &mut [Buf; 2], rate: f32) {
        let peak = io.iter().flatten().fold(0.0f32, |m, x| m.max(x.abs()));
        let coming = duck(peak);
        let [now, next] = self.need;
        // By the end of this block: low enough for it and the next, halfway for the one after,
        // otherwise back up over a fifth of a second.
        let ease = self.gain + (1.0 - self.gain) * (BLOCK as f32 / (0.2 * rate)).min(1.0);
        let target = ease.min(now).min(next).min(0.5 * (self.gain + coming).max(2.0 * coming));
        let mut g = Ramp::to(&mut self.gain, target);
        let [mut out, after] = self.held;
        self.held = [after, *io];
        self.need = [next, coming];
        for i in 0..BLOCK {
            let g = g.next();
            out[0][i] *= g;
            out[1][i] *= g;
        }
        *io = out;
    }
}

// ── All of it ──────────────────────────────────────────────────────────

/// Most one-shot sounds playing at once, and most of those that are calls (a crowd calling at
/// once could otherwise take every voice). Past that, a new sound takes the quietest one's place.
const MAX_VOICES: usize = 24;
const MAX_CALLS: usize = 8;
/// Room for stolen voices still fading out.
const MAX_FADING: usize = 8;
/// Most sounds told of ahead of their time, and how far ahead, seconds.
const MAX_LATER: usize = 128;
const MAX_WAIT: f32 = 3.0;

pub struct Synth {
    rate: f32,
    seeds: Noise,
    levels: Arc<Levels>,
    events: Receiver<SoundEvent>,
    voices: Vec<Voice>,
    /// Sounds whose time is still to come (see `SoundEvent::wait`).
    later: Vec<SoundEvent>,
    /// Smoothed copies of the levels (master first), so nothing jumps when they change.
    smooth: [f32; 10],
    ambience: Ambience,
    reverb: Reverb,
    /// Takes out what's too low to hear, which would only eat headroom.
    sub: [Lp; 2],
    limiter: Limiter,
    /// Blocks in a row that came out empty, with nothing playing.
    idle: u32,
    /// The block being played, and how much of it has been.
    out: [Buf; 2],
    played: usize,
}

impl Synth {
    pub fn new(rate: f32, levels: Arc<Levels>, events: Receiver<SoundEvent>) -> Self {
        Self {
            rate,
            seeds: Noise(0x2468_ace1, 1.0),
            levels,
            events,
            voices: Vec::with_capacity(MAX_VOICES + MAX_FADING),
            later: Vec::with_capacity(MAX_LATER),
            smooth: [0.0; 10],
            ambience: Ambience::new(rate),
            reverb: Reverb::new(rate),
            sub: [Lp::default(); 2],
            limiter: Limiter::new(),
            idle: 0,
            out: [[0.0; BLOCK]; 2],
            played: BLOCK,
        }
    }

    /// How far the limiter is turning everything down just now (1: not at all).
    #[cfg(test)]
    pub fn limiting(&self) -> f32 {
        self.limiter.gain
    }

    /// Changes the sample rate, to suit a device.
    pub fn set_rate(&mut self, rate: f32) {
        if rate != self.rate {
            self.rate = rate;
            self.reverb.set_rate(rate);
            self.ambience.hiss.1 = noise_level(rate);
        }
    }

    /// Forgets the sounds nobody has heard yet: their moment has passed while there was no device.
    pub fn forget_waiting(&mut self) {
        while self.events.try_recv().is_ok() {}
        self.later.clear();
    }

    /// Takes the levels as they are now, rather than gliding to them.
    pub fn settle(&mut self) {
        self.smooth = self.levels.all();
    }

    /// Takes in a sound, to start when it's due.
    pub fn hear(&mut self, e: SoundEvent) {
        if e.wait > 0.0 && self.later.len() < MAX_LATER {
            self.later.push(SoundEvent { wait: e.wait.min(MAX_WAIT), ..e });
        } else {
            self.start(&e);
        }
    }

    /// Starts a sound, in the place of the quietest if there are too many, unless it's quieter.
    pub fn start(&mut self, e: &SoundEvent) {
        let seed = (self.seeds.unit() * u32::MAX as f32) as u32;
        let new = Voice::new(e, seed, self.rate);
        let playing = |v: &&mut Voice| !v.stolen;
        let calls = self.voices.iter().filter(|v| !v.stolen && v.sfx == Sfx::Call).count();
        let all = self.voices.iter().filter(|v| !v.stolen).count();
        let crowd = e.sfx == Sfx::Call && calls >= MAX_CALLS;
        if crowd || all >= MAX_VOICES {
            let quietest = self
                .voices
                .iter_mut()
                .filter(playing)
                .filter(|v| !crowd || v.sfx == Sfx::Call)
                .min_by(|a, b| a.loudness().total_cmp(&b.loudness()));
            match quietest {
                Some(v) if v.loudness() < new.loudness() => v.stolen = true,
                _ => return,
            }
        }
        // Never grows past the room set aside: this is the audio thread.
        if self.voices.len() < self.voices.capacity() {
            self.voices.push(new);
        }
    }

    /// Works out the next block into `out`.
    fn block(&mut self) {
        let rate = self.rate;
        let mut k = 0;
        while k < self.later.len() {
            self.later[k].wait -= BLOCK as f32 / rate;
            if self.later[k].wait <= 0.0 {
                let e = self.later.swap_remove(k);
                self.start(&e);
            } else {
                k += 1;
            }
        }
        while let Ok(e) = self.events.try_recv() {
            self.hear(e);
        }
        let target = self.levels.all();
        let before = self.smooth[0];
        // The volume answers at once; the world around takes its time, or every cut of the
        // camera would be a jolt.
        let quick = 1.0 - (-(BLOCK as f32) / (0.052 * rate)).exp();
        let slow = 1.0 - (-(BLOCK as f32) / (0.35 * rate)).exp();
        for (k, (s, t)) in self.smooth.iter_mut().zip(target).enumerate() {
            *s += (t - *s) * if k == 0 { quick } else { slow };
            // Land on the target rather than creeping towards it forever.
            if (t - *s).abs() < 1e-5 {
                *s = t;
            }
        }
        let [master, ambience @ ..] = self.smooth;
        let mut out = [[0.0; BLOCK]; 2];
        if before.max(master) > 0.0 {
            let mut send = [[0.0; BLOCK]; 2];
            self.ambience.mix(&ambience, rate, &mut out);
            self.voices.retain_mut(|v| v.mix(rate, &mut out, &mut send));
            self.reverb.run(&mut send, &mut out);
            // Nothing in it, and nothing left in the limiter either: silence costs nothing.
            if out.iter().flatten().all(|x| *x == 0.0) {
                self.idle = self.idle.saturating_add(1);
                if self.idle > (0.2 * rate / BLOCK as f32) as u32 {
                    self.sub = [Lp::default(); 2];
                    self.out = out;
                    self.played = 0;
                    return;
                }
            } else {
                self.idle = 0;
            }
            let sub = Lp::coef(24.0, rate);
            for (out, lp) in out.iter_mut().zip(&mut self.sub) {
                let mut from = before;
                let mut g = Ramp::to(&mut from, master);
                for x in out.iter_mut() {
                    *x = (*x - lp.run(*x, sub)) * g.next();
                }
                lp.0 = settle(lp.0);
            }
        } else {
            // Muted: sounds pass unheard, and leave no echoes to come back to.
            let dt = BLOCK as f32 / rate;
            self.voices.retain_mut(|v| {
                v.t += dt;
                v.t < v.length()
            });
            if self.reverb.quiet != u32::MAX {
                self.reverb.clear();
                self.sub = [Lp::default(); 2];
                self.ambience.hush();
            }
        }
        self.limiter.run(&mut out, rate);
        self.out = out;
        self.played = 0;
    }

    /// Fills interleaved frames of `channels` channels (stereo in the first two).
    pub fn render(&mut self, out: &mut [f32], channels: usize) {
        let channels = channels.max(1);
        for frame in out.chunks_mut(channels) {
            if self.played == BLOCK {
                self.block();
            }
            let (l, r) = (self.out[0][self.played], self.out[1][self.played]);
            self.played += 1;
            match frame {
                [one] => *one = (l + r) * 0.5,
                [a, b, rest @ ..] => {
                    (*a, *b) = (l, r);
                    rest.fill(0.0);
                }
                [] => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{self, SyncSender};

    const ALL: [Sfx; 16] = [
        Sfx::Bite,
        Sfx::Kill,
        Sfx::Birth,
        Sfx::Record,
        Sfx::Splash,
        Sfx::Bubbles,
        Sfx::Thunder { near: true },
        Sfx::Thunder { near: false },
        Sfx::Impact,
        Sfx::Call,
        Sfx::Blessing,
        Sfx::Ascend,
        Sfx::Whoosh,
        Sfx::Explosion,
        Sfx::Rumble,
        Sfx::Totem,
    ];

    fn event(sfx: Sfx) -> SoundEvent {
        SoundEvent { sfx, gain: 1.0, pan: 0.0, dist: 0.0, under: false, pitch: 1.0, voice: [0.5; 4], size: 1.0, wait: 0.0 }
    }

    /// A synth at these levels (master, wind, rain, surf, stream), and what sends it sounds.
    fn synth(rate: f32, levels: [f32; 5]) -> (Synth, SyncSender<SoundEvent>) {
        let lv = Arc::new(Levels::default());
        let [master, wind, rain, surf, stream] = levels;
        store(&lv.master, master);
        lv.set(&Air { wind, rain, surf, stream, leaves: 0.6, ..Default::default() });
        let (tx, rx) = mpsc::sync_channel(256);
        (Synth::new(rate, lv, rx), tx)
    }

    fn play(s: &mut Synth, seconds: f32) -> Vec<f32> {
        let mut out = vec![0.0; (s.rate * seconds) as usize * 2];
        // An odd size, so that it doesn't line up with the synth's blocks.
        for chunk in out.chunks_mut(1000) {
            s.render(chunk, 2);
        }
        out
    }

    fn peak(out: &[f32]) -> f32 {
        assert!(out.iter().all(|x| x.is_finite()), "not a number");
        out.iter().fold(0.0f32, |m, x| m.max(x.abs()))
    }

    #[test]
    fn everything_at_once_stays_finite_and_never_clips() {
        let (mut s, tx) = synth(48_000.0, [1.0; 5]);
        for gain in [1.0, 4.0] {
            for sfx in ALL {
                tx.send(SoundEvent { gain, pan: 0.3, ..event(sfx) }).unwrap();
            }
        }
        let out = play(&mut s, 10.0);
        assert!(peak(&out) <= CEILING + 1e-4, "peak {}", peak(&out));
        let rms = (out.iter().map(|x| x * x).sum::<f32>() / out.len() as f32).sqrt();
        assert!(rms > 0.02, "should be audible: rms {rms}");
    }

    #[test]
    fn nonsense_in_does_not_break_the_sound() {
        let (mut s, tx) = synth(48_000.0, [f32::NAN, 1.0, f32::INFINITY, 0.5, f32::NAN]);
        for sfx in ALL {
            tx.send(SoundEvent { sfx, gain: f32::NAN, pan: f32::INFINITY, dist: f32::NAN, under: false, pitch: 0.0, voice: [f32::NAN; 4], size: f32::NAN, wait: f32::NAN }).unwrap();
            tx.send(SoundEvent { sfx, gain: 1.0, pan: -9.0, dist: 1e9, under: true, pitch: 1e9, voice: [7.0, -3.0, 9.0, 1.0], size: 1e9, wait: 1e9 }).unwrap();
        }
        peak(&play(&mut s, 1.0));
        store(&s.levels.master, 1.0);
        assert!(peak(&play(&mut s, 1.0)) > 0.01);
    }

    #[test]
    fn each_sound_makes_a_sound() {
        for sfx in ALL {
            let (mut s, tx) = synth(48_000.0, [1.0, 0.0, 0.0, 0.0, 0.0]);
            play(&mut s, 0.5);
            tx.send(event(sfx)).unwrap();
            let p = peak(&play(&mut s, 1.5));
            assert!(p > 0.05, "{sfx:?} is too quiet: peak {p}");
        }
        for k in 1..5 {
            let mut lv = [1.0, 0.0, 0.0, 0.0, 0.0];
            lv[k] = 1.0;
            let p = peak(&play(&mut synth(48_000.0, lv).0, 12.0));
            assert!(p > 0.01, "ambience {k} is silent: peak {p}");
        }
    }

    #[test]
    fn muting_silences_everything_and_leaves_no_echo() {
        let (mut s, tx) = synth(48_000.0, [0.0, 1.0, 1.0, 1.0, 1.0]);
        tx.send(event(Sfx::Kill)).unwrap();
        assert_eq!(peak(&play(&mut s, 2.0)), 0.0);
        // Muted in the middle of things: down smoothly, then nothing at all.
        store(&s.levels.master, 1.0);
        tx.send(event(Sfx::Thunder { near: true })).unwrap();
        assert!(peak(&play(&mut s, 1.0)) > 0.1);
        store(&s.levels.master, 0.0);
        play(&mut s, 1.0);
        assert_eq!(peak(&play(&mut s, 1.0)), 0.0);
        // Back on once it's all over: what was playing is gone.
        s.levels.set(&Air::default());
        play(&mut s, 9.0);
        store(&s.levels.master, 1.0);
        let p = peak(&play(&mut s, 1.0));
        assert!(p < 1e-3, "an echo from before: {p}");
    }

    #[test]
    fn every_sound_dies_away_to_true_silence() {
        for sfx in ALL {
            let (mut s, tx) = synth(48_000.0, [1.0, 0.0, 0.0, 0.0, 0.0]);
            tx.send(event(sfx)).unwrap();
            play(&mut s, 13.0);
            assert!(s.voices.is_empty());
            // The reverb has come to rest rather than working on ever smaller numbers.
            assert!(s.reverb.quiet > s.reverb.rest_after, "{sfx:?} still echoing");
            let p = peak(&play(&mut s, 0.5));
            assert!(p < 1e-6, "{sfx:?} left {p}");
        }
    }

    #[test]
    fn tones_start_and_end_without_a_click() {
        // Smooth sounds only: noise jumps about by nature.
        for (sfx, most) in [(Sfx::Birth, 0.06), (Sfx::Record, 0.06), (Sfx::Blessing, 0.12), (Sfx::Bubbles, 0.06)] {
            let (mut s, tx) = synth(48_000.0, [1.0, 0.0, 0.0, 0.0, 0.0]);
            play(&mut s, 0.5);
            tx.send(event(sfx)).unwrap();
            let out = play(&mut s, 5.0);
            let step = out.windows(3).map(|w| (w[2] - w[0]).abs()).fold(0.0, f32::max);
            assert!(step < most, "{sfx:?} jumps by {step}");
        }
        // Nor does turning the volume right down in the middle of one.
        let (mut s, tx) = synth(48_000.0, [1.0, 0.0, 0.0, 0.0, 0.0]);
        play(&mut s, 0.5);
        tx.send(event(Sfx::Blessing)).unwrap();
        play(&mut s, 1.5);
        store(&s.levels.master, 0.0);
        let out = play(&mut s, 0.5);
        assert!(out.windows(3).all(|w| (w[2] - w[0]).abs() < 0.12));
    }

    #[test]
    fn a_louder_sound_takes_the_quietest_ones_place() {
        let (mut s, tx) = synth(48_000.0, [1.0, 0.0, 0.0, 0.0, 0.0]);
        for k in 0..MAX_VOICES {
            tx.send(SoundEvent { gain: 0.2 + 0.01 * k as f32, ..event(Sfx::Blessing) }).unwrap();
        }
        play(&mut s, 0.01);
        let quietest = |s: &Synth| s.voices.iter().filter(|v| !v.stolen).map(|v| v.gain).fold(9.0, f32::min);
        tx.send(SoundEvent { gain: 0.1, ..event(Sfx::Impact) }).unwrap();
        play(&mut s, 0.01);
        assert_eq!((s.voices.len(), quietest(&s)), (MAX_VOICES, 0.2), "a quieter one is left out");
        tx.send(SoundEvent { gain: 1.0, ..event(Sfx::Impact) }).unwrap();
        play(&mut s, 0.02);
        assert_eq!((s.voices.len(), quietest(&s)), (MAX_VOICES, 0.2 + 0.01));
        // However many come at once, there's never more than there was room for.
        let room = s.voices.capacity();
        for k in 0..200 {
            tx.send(SoundEvent { gain: 1.0 + 0.01 * k as f32, ..event(if k % 2 == 0 { Sfx::Call } else { Sfx::Bite }) }).unwrap();
        }
        play(&mut s, 0.002);
        assert_eq!(s.voices.capacity(), room);
        let calls = s.voices.iter().filter(|v| !v.stolen && v.sfx == Sfx::Call).count();
        assert!(calls <= MAX_CALLS && s.voices.iter().filter(|v| !v.stolen).count() <= MAX_VOICES);
    }

    #[test]
    fn far_sounds_lose_their_highs_and_echo_more() {
        // Brightness (how much it changes from sample to sample for its loudness), and the share
        // of its energy that comes after the sound itself has ended.
        let hear = |dist: f32| {
            let (mut s, tx) = synth(48_000.0, [1.0, 0.0, 0.0, 0.0, 0.0]);
            play(&mut s, 0.5);
            tx.send(SoundEvent { dist, ..event(Sfx::Bite) }).unwrap();
            let out = play(&mut s, 2.0);
            let power = |x: &[f32]| x.iter().map(|x| x * x).sum::<f32>();
            let change: Vec<f32> = out.windows(3).map(|w| w[2] - w[0]).collect();
            (power(&change) / power(&out), power(&out[(0.35 * 96_000.0) as usize..]) / power(&out))
        };
        let (near, far) = (hear(3.0), hear(150.0));
        assert!(far.0 < near.0 * 0.6, "brightness {} near, {} far", near.0, far.0);
        assert!(far.1 > near.1 * 3.0, "echo {} near, {} far", near.1, far.1);
    }

    #[test]
    fn plays_at_any_rate_and_number_of_channels() {
        for rate in [8_000.0, 44_100.0, 96_000.0, 192_000.0, 384_000.0] {
            for channels in [1usize, 2, 6] {
                let (mut s, tx) = synth(48_000.0, [1.0; 5]);
                s.set_rate(rate);
                for sfx in ALL {
                    tx.send(event(sfx)).unwrap();
                }
                let mut out = vec![9.0; rate as usize / 2 * channels];
                for c in out.chunks_mut(441 * channels) {
                    s.render(c, channels);
                }
                let p = peak(&out);
                assert!((0.05..=1.0).contains(&p), "{rate} Hz, {channels} channels: peak {p}");
                assert!(channels < 3 || out.chunks(channels).all(|f| f[2..].iter().all(|x| *x == 0.0)));
            }
        }
    }

    #[test]
    fn noise_is_as_loud_at_any_sample_rate() {
        let rms = |x: &[f32]| (x.iter().map(|x| (x * x) as f64).sum::<f64>() / x.len() as f64).sqrt();
        let at = |rate: f32| {
            let bed = |levels| {
                let mut s = synth(rate, levels).0;
                play(&mut s, 2.0);
                rms(&play(&mut s, 30.0))
            };
            let thud = |k: u32| {
                let (mut s, _tx) = synth(rate, [1.0, 0.0, 0.0, 0.0, 0.0]);
                for _ in 0..k {
                    s.seeds.next();
                }
                play(&mut s, 0.5);
                s.hear(event(Sfx::Impact));
                rms(&play(&mut s, 0.4)).powi(2)
            };
            let thuds = ((0..12).map(thud).sum::<f64>() / 12.0).sqrt();
            [bed([1.0, 0.0, 1.0, 0.0, 0.0]), bed([1.0, 0.0, 0.0, 0.0, 1.0]), thuds]
        };
        // (Not the wind, which has the same noise as the rain: no two runs of its gusts are alike.)
        let names = ["rain", "stream", "thuds"];
        let usual = at(48_000.0);
        for rate in [44_100.0, 96_000.0, 192_000.0] {
            for (k, (x, y)) in at(rate).into_iter().zip(usual).enumerate() {
                let off = 20.0 * (x / y).log10();
                println!("{} at {rate} Hz: {off:+.1} dB", names[k]);
                assert!(off.abs() < 1.5, "{} at {rate} Hz: {off:+.1} dB", names[k]);
            }
        }
    }

    #[test]
    fn a_sound_told_of_ahead_waits_for_its_time() {
        let (mut s, tx) = synth(48_000.0, [1.0, 0.0, 0.0, 0.0, 0.0]);
        play(&mut s, 0.5);
        for k in 0..4 {
            tx.send(SoundEvent { wait: 0.25 * k as f32, ..event(Sfx::Bite) }).unwrap();
        }
        // The voices begun by the end of each eighth of a second.
        let begun: Vec<usize> = (0..8).map(|_| { play(&mut s, 0.125); s.voices.len() + s.later.len() }).collect();
        assert!(s.later.is_empty() && begun[0] == 4, "{begun:?}");
        let (mut s, tx) = synth(48_000.0, [1.0, 0.0, 0.0, 0.0, 0.0]);
        tx.send(SoundEvent { wait: 0.5, ..event(Sfx::Bite) }).unwrap();
        assert_eq!(peak(&play(&mut s, 0.45)), 0.0, "it's early");
        assert!(peak(&play(&mut s, 0.2)) > 0.05, "it never came");
        // However many are told of, there's never more than there was room for.
        let room = s.later.capacity();
        for k in 0..250 {
            tx.send(SoundEvent { wait: 2.0 + 0.001 * k as f32, ..event(Sfx::Impact) }).unwrap();
        }
        play(&mut s, 0.01);
        assert_eq!((s.later.len(), s.later.capacity()), (MAX_LATER, room));
        // The device is lost, and comes back.
        tx.send(event(Sfx::Explosion)).unwrap();
        s.voices.clear();
        s.forget_waiting();
        play(&mut s, 3.0);
        assert!(s.voices.is_empty() && s.later.is_empty(), "sounds from before");
    }

    #[test]
    fn one_speaker_hears_every_note_through() {
        // The loudest moment of each tenth of a second, both sides added together: a note dies
        // away without ever dipping and coming back, as it would if its two sides cancelled.
        let (mut s, tx) = synth(48_000.0, [1.0, 0.0, 0.0, 0.0, 0.0]);
        play(&mut s, 0.5);
        tx.send(event(Sfx::Record)).unwrap();
        let out = play(&mut s, 1.6);
        let tenth: Vec<f32> = out
            .chunks(9600)
            .map(|c| c.chunks(2).map(|f| (f[0] + f[1]).abs()).fold(0.0, f32::max))
            .collect();
        for w in tenth[5..].windows(2) {
            assert!(w[1] < w[0] * 1.15, "it dips: {tenth:?}");
        }
    }

    #[test]
    fn the_ambience_noise_has_no_notes_in_it() {
        // Noise is like nothing earlier in itself, nor like the other side; if its eight parts
        // echoed each other it would be, a few samples back.
        let mut h = Hiss::new(0x1234_5678, 1.0);
        let all: Vec<[f32; 2]> = (0..1000).flat_map(|_| h.block::<2>()).collect();
        let power: f32 = all.iter().map(|x| x[0] * x[0]).sum();
        for lag in 0..200 {
            let like = |a: usize, b: usize| all.iter().zip(&all[lag..]).map(|(x, y)| x[a] * y[b]).sum::<f32>() / power;
            if lag > 0 {
                assert!(like(0, 0).abs() < 0.03, "echoes itself {lag} samples on: {}", like(0, 0));
            }
            assert!(like(0, 1).abs() < 0.03 && like(1, 0).abs() < 0.03, "one side echoes the other {lag} samples on");
        }
    }

    #[test]
    fn a_cut_of_the_camera_is_no_jolt() {
        let (mut s, _tx) = synth(48_000.0, [1.0, 1.0, 0.0, 0.0, 0.0]);
        play(&mut s, 3.0);
        let rms = |x: &[f32]| (x.iter().map(|x| x * x).sum::<f32>() / x.len() as f32).sqrt();
        let before = rms(&play(&mut s, 0.1));
        s.levels.set(&Air::default());
        let after = rms(&play(&mut s, 0.1));
        assert!(after > 0.4 * before, "from {before} to {after} in a tenth of a second");
        play(&mut s, 5.0);
        assert_eq!(peak(&play(&mut s, 0.5)), 0.0, "but it does go quiet");
    }

    #[test]
    fn under_water_only_the_lows_come_through() {
        let bright = |under: bool| {
            let (mut s, tx) = synth(48_000.0, [1.0, 0.0, 0.0, 0.0, 0.0]);
            play(&mut s, 0.5);
            tx.send(SoundEvent { under, ..event(Sfx::Bite) }).unwrap();
            let out = play(&mut s, 0.5);
            let power = |x: &[f32]| x.iter().map(|x| x * x).sum::<f32>();
            let change: Vec<f32> = out.windows(3).map(|w| w[2] - w[0]).collect();
            power(&change) / power(&out)
        };
        assert!(bright(true) < 0.3 * bright(false));
    }

    /// Loudness in LUFS (ITU-R BS.1770 K-weighting, 48 kHz coefficients), over the whole buffer.
    fn lufs(out: &[f32]) -> f32 {
        let mut ms = 0.0f64;
        for ch in 0..2 {
            let (mut x1, mut x2, mut y1, mut y2) = (0.0f64, 0.0, 0.0, 0.0);
            let (mut u1, mut u2, mut z1, mut z2) = (0.0f64, 0.0, 0.0, 0.0);
            let mut sum = 0.0;
            let mut n = 0;
            for f in out.chunks(2) {
                let x = f[ch] as f64;
                let y = 1.53512485958697 * x - 2.69169618940638 * x1 + 1.19839281085285 * x2
                    + 1.69065929318241 * y1
                    - 0.73248077421585 * y2;
                x2 = x1;
                x1 = x;
                y2 = y1;
                y1 = y;
                let z = y - 2.0 * u1 + u2 + 1.99004745483398 * z1 - 0.99007225036621 * z2;
                u2 = u1;
                u1 = y;
                z2 = z1;
                z1 = z;
                sum += z * z;
                n += 1;
            }
            ms += sum / n.max(1) as f64;
        }
        (-0.691 + 10.0 * ms.max(1e-12).log10()) as f32
    }

    /// How loud a sound is over `seconds`, on average over a few of it, as no two are the same.
    /// The master volume is up before it starts: measured while that fades in, short sounds seem
    /// quieter than they are.
    fn loudness(e: SoundEvent, seconds: f32) -> f32 {
        let one = |skip| {
            let (mut s, tx) = synth(48_000.0, [1.0, 0.0, 0.0, 0.0, 0.0]);
            for _ in 0..skip {
                s.seeds.next();
            }
            play(&mut s, 0.5);
            tx.send(e).unwrap();
            lufs(&play(&mut s, seconds))
        };
        (0..6).map(one).sum::<f32>() / 6.0
    }

    #[test]
    fn voices_vary_without_any_being_much_louder() {
        let mut levels = Vec::new();
        for voice in [[0.0; 4], [1.0; 4], [0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0], [0.5, 0.2, 0.8, 0.1], [0.2, 0.9, 0.1, 0.6]] {
            for pitch in [0.66, 1.0, 1.5] {
                let l = loudness(SoundEvent { pitch, voice, ..event(Sfx::Call) }, 0.4);
                println!("voice {voice:?} pitch {pitch}: {l:.1} LUFS");
                levels.push(l);
            }
        }
        let (lo, hi) = levels.iter().fold((f32::MAX, f32::MIN), |(a, b), &l| (a.min(l), b.max(l)));
        assert!(hi - lo < 12.0 && hi < -12.0, "calls range {lo:.1}..{hi:.1} LUFS");
    }

    #[test]
    fn the_mix_is_balanced() {
        // (what, target LUFS, measured LUFS)
        let mut all = Vec::new();
        for (k, (name, target)) in [("wind", -22.0), ("rain", -27.0), ("surf", -24.0), ("stream", -26.0)].into_iter().enumerate() {
            let mut lv = [1.0, 0.0, 0.0, 0.0, 0.0];
            lv[k + 1] = 1.0;
            let mut s = synth(48_000.0, lv).0;
            // Skip the first second while it fades in, then take in several gusts and waves.
            play(&mut s, 1.0);
            all.push((name.to_string(), target, lufs(&play(&mut s, 40.0))));
        }
        for (sfx, target) in [
            (Sfx::Thunder { near: true }, -12.0),
            (Sfx::Thunder { near: false }, -18.0),
            (Sfx::Impact, -19.0),
            (Sfx::Kill, -16.0),
            (Sfx::Bite, -16.5),
            (Sfx::Splash, -20.0),
            (Sfx::Birth, -22.0),
            (Sfx::Record, -24.0),
            (Sfx::Bubbles, -26.0),
            (Sfx::Call, -20.0),
            (Sfx::Blessing, -18.0),
            (Sfx::Ascend, -20.0),
            (Sfx::Whoosh, -18.0),
            (Sfx::Explosion, -10.0),
            (Sfx::Rumble, -13.0),
            (Sfx::Totem, -18.0),
        ] {
            // Over the sound itself (the first two seconds of long ones).
            let e = event(sfx);
            let seconds = Voice::new(&e, 1, 48_000.0).length().min(2.0);
            all.push((format!("{sfx:?}"), target, loudness(e, seconds)));
        }
        let mut worst = 0.0f32;
        for (name, target, got) in all {
            println!("{name:>24}: {got:6.1} LUFS (target {target:5.1}, off by {:+5.1} dB)", got - target);
            worst = worst.max((got - target).abs());
        }
        assert!(worst < 1.5, "a sound is {worst:.1} dB off its target loudness");
    }
}
