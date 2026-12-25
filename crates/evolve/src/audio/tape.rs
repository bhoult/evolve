//! The sound of a recording (see `recording.rs`).
//!
//! It isn't taken from the speakers: a synth of its own is told everything the speakers' synth is
//! told, with the time each thing came, and works the sound out on a thread of the recording's
//! own. So the audio callback has nothing to do with it, it needs no device, and it keeps to the
//! video's clock whatever a device's does. Nor does it listen to the volume or the mute, which
//! are about the room the player sits in: a video can be turned down later, but silence can't be
//! turned up.

use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bevy::prelude::*;

use super::synth::{Air, Levels, SoundEvent, Synth, store};

/// Something the speakers were told.
pub(super) enum Heard {
    Air(Air),
    Sound(SoundEvent),
}

/// Where `feed_audio` repeats what it tells the speakers, while a recording is being made.
#[derive(Resource, Default)]
pub struct Tape(Option<SyncSender<(Instant, Heard)>>);

/// Notes waiting for the encoder: over a minute's worth, should it fall behind.
const NOTES: usize = 16_384;
/// How loud a video is: the volume slider all the way up, as videos are played next to louder ones.
const VOLUME: f32 = 1.0;
/// Room above the loudest peaks: compressing the sound for the file makes some of them higher
/// (by 0.7 dB, measured), and a player cuts off what passes full scale.
const HEADROOM: f32 = 0.8;
/// How long the world has been sounding when a recording begins, so that it opens with waves
/// already rolling in.
const BEFORE: usize = 12;

impl Tape {
    /// Starts a recording's sound, whose time runs from `began`.
    pub fn start(&mut self, began: Instant) -> Soundtrack {
        let (tx, notes) = mpsc::sync_channel(NOTES);
        self.0 = Some(tx);
        let levels = Arc::new(Levels::default());
        store(&levels.master, VOLUME);
        Soundtrack { notes, next: None, began, synth: None, levels, kept: Vec::new(), made: 0, given: 0 }
    }

    pub fn stop(&mut self) {
        self.0 = None;
    }

    pub(super) fn note(&self, at: Instant, heard: Heard) {
        if let Some(tx) = &self.0 {
            let _ = tx.try_send((at, heard));
        }
    }
}

/// A recording's sound, worked out as the app tells what there is to hear.
pub struct Soundtrack {
    notes: Receiver<(Instant, Heard)>,
    /// The next thing to come, if it's after what has been made so far.
    next: Option<(Instant, Heard)>,
    began: Instant,
    /// Made at the first note, in the air it tells of.
    synth: Option<Synth>,
    levels: Arc<Levels>,
    /// The last of the sound made, how much has been made and how much has been taken, all in
    /// frames since it began (left and right in each).
    kept: Vec<f32>,
    made: u64,
    given: u64,
}

/// The frame of sound that plays `at` after the start.
fn frame(at: Duration) -> u64 {
    (at.as_secs_f64() * Soundtrack::RATE as f64).round() as u64
}

impl Soundtrack {
    /// Frames of sound a second.
    pub const RATE: u32 = 48_000;
    /// How much stays within reach of `seek`, seconds: pictures arrive a little after the sound.
    const REACH: usize = 4;
    /// How long after it happened a thing is told of at the very latest.
    const LATE: Duration = Duration::from_millis(100);

    /// Waits a moment for something new and makes the sound up to it. False once the app has no
    /// more to tell.
    ///
    /// Without anything new (its world is still loading, or it has said its last) the sound goes
    /// on by the clock, which no picture is ahead of. ffmpeg takes pictures only as far as it has
    /// sound for them: if the sound stopped short of the last one, ffmpeg would wait for sound,
    /// the pictures for ffmpeg, and the sound to be told where the pictures end, for ever.
    pub fn listen(&mut self) -> bool {
        let note = match self.next.take() {
            Some(n) => Ok(n),
            None => self.notes.recv_timeout(Duration::from_millis(50)),
        };
        match note {
            Ok((at, heard)) => self.hear(frame(at.saturating_duration_since(self.began)), heard),
            Err(e) => {
                self.render(frame(self.began.elapsed().saturating_sub(Self::LATE)));
                return e == RecvTimeoutError::Timeout;
            }
        }
        true
    }

    /// Makes the sound up to `end` after the start, by what has been told of it.
    pub fn play_to(&mut self, end: Duration) {
        let end = frame(end);
        while let Some((at, heard)) = self.next.take().or_else(|| self.notes.try_recv().ok()) {
            let when = frame(at.saturating_duration_since(self.began));
            if when > end {
                self.next = Some((at, heard));
                break;
            }
            self.hear(when, heard);
        }
        self.render(end);
    }

    /// The sound made since the last taken, up to `end` after the start if there is one.
    pub fn take(&mut self, end: Option<Duration>) -> Vec<f32> {
        let end = end.map_or(self.made, |e| frame(e).min(self.made));
        let oldest = self.made - self.kept.len() as u64 / 2;
        let at = |frame: u64| (frame.max(oldest) - oldest) as usize * 2;
        let out = if end > self.given { self.kept[at(self.given)..at(end)].to_vec() } else { Vec::new() };
        self.given = self.given.max(end);
        let spare = self.kept.len().saturating_sub(Self::REACH * Self::RATE as usize * 2);
        // (Now and then, not for every piece.)
        if spare > Self::RATE as usize {
            self.kept.drain(..spare);
        }
        out
    }

    /// Takes from `at` after the start next, forward or back.
    pub fn seek(&mut self, at: Duration) {
        self.given = frame(at);
    }

    fn hear(&mut self, when: u64, heard: Heard) {
        self.render(when);
        match heard {
            Heard::Air(air) => {
                self.levels.set(&air);
                if self.synth.is_none() {
                    let mut synth = Synth::new(Self::RATE as f32, self.levels.clone(), mpsc::sync_channel(1).1);
                    synth.settle();
                    synth.render(&mut vec![0.0; BEFORE * Self::RATE as usize * 2], 2);
                    self.synth = Some(synth);
                }
            }
            Heard::Sound(e) => {
                if let Some(s) = &mut self.synth {
                    s.hear(e);
                }
            }
        }
    }

    fn render(&mut self, to: u64) {
        let from = self.kept.len();
        self.kept.resize(from + to.saturating_sub(self.made) as usize * 2, 0.0);
        self.made = self.made.max(to);
        if let Some(s) = &mut self.synth {
            s.render(&mut self.kept[from..], 2);
            self.kept[from..].iter_mut().for_each(|x| *x *= HEADROOM);
        }
    }
}

/// For the recording's own tests: a moment of quiet, and a bang.
#[cfg(test)]
pub fn still_air_note(tape: &Tape, at: Instant) {
    tape.note(at, Heard::Air(Air::default()));
}

#[cfg(test)]
pub fn explosion_note(tape: &Tape, at: Instant) {
    let e = SoundEvent { sfx: super::Sfx::Explosion, gain: 1.0, pan: 0.0, dist: 0.0, under: false, pitch: 1.0, voice: [0.0; 4], size: 1.0, wait: 0.0 };
    tape.note(at, Heard::Sound(e));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sound_goes_on_while_the_app_has_nothing_to_say() {
        let mut tape = Tape::default();
        // The recording began two seconds ago, and the world is still loading.
        let mut sound = tape.start(Instant::now() - Duration::from_secs(2));
        assert!(sound.listen());
        let made = sound.take(None).len() as f32 / 96_000.0;
        assert!((1.8..2.5).contains(&made), "{made} s of sound");
        // Then there is something to hear, from here on (and there's sound past the last of it).
        still_air_note(&tape, Instant::now());
        explosion_note(&tape, Instant::now());
        while sound.next.is_some() || sound.take(None).iter().all(|x| x.abs() < 0.05) {
            assert!(sound.listen() && sound.began.elapsed() < Duration::from_secs(8), "the bang never came");
        }
        tape.stop();
        while sound.listen() {}
        let made = sound.made;
        std::thread::sleep(Duration::from_millis(300));
        assert!(!sound.listen() && sound.made > made + 4800, "the last pictures would wait for ever");
    }
}
