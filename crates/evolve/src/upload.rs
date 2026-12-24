//! Keeps big GPU buffers current without holding up a frame. The ground of a big world is 25
//! million points, 100 MB in each of the buffers the shaders read it from, and a new copy of it
//! comes from the simulation every second: packing what changed and handing it over in the frame
//! it was found took about a tenth of a second, a pause the eye catches every time. So what
//! changed is found and packed on another thread (see `scene::scan`), waits here in pieces, and
//! goes out a little each frame.
//!
//! Old copies are let go of on another thread too (`let_go`): the last one to drop a big world's
//! ground hands several hundred MB back to the system (12 to 18 ms, in
//! `scene::tests::big_ground_costs`).

use std::any::Any;
use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::mpsc::{Sender, channel};

/// What's sent a second while something waits, bytes: the whole of a 5000-a-side buffer in half
/// a second, at under a millisecond a frame.
const RATE: f32 = 200.0e6;
/// The least and the most sent in a frame, however short or long the last one was.
const LEAST: usize = 1 << 20;
const MOST: usize = 8 << 20;
/// What a write costs beside its bytes, as if it were this many more of them: each has a buffer of
/// its own made for the trip (measured: see `scene::tests::sending_costs`).
pub const WRITE_COST: usize = 16 << 10;
/// The biggest piece, bytes, so a frame's share can be kept to.
const PIECE: usize = 512 << 10;

/// A run of a buffer of 4-byte values to write: where it starts, in values, and what goes there.
pub struct Piece {
    pub at: usize,
    pub values: Vec<u32>,
}

/// Pieces waiting for their frame, sent in the order they were queued, so what's sent last is
/// what was found last.
#[derive(Default)]
pub struct Uploads(VecDeque<Piece>);

impl Uploads {
    pub fn queue(&mut self, pieces: Vec<Piece>) {
        self.0.extend(pieces);
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Forgets what's waiting (the buffer has been written afresh).
    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// Hands `write` up to `share` bytes' worth of pieces (whole ones, so a little over), each with
    /// the byte it starts at; returns what's left of the share.
    pub fn send(&mut self, share: usize, mut write: impl FnMut(u64, &[u8])) -> usize {
        let mut left = share;
        while left > 0
            && let Some(p) = self.0.pop_front()
        {
            let bytes = bytemuck::cast_slice(&p.values);
            write(p.at as u64 * 4, bytes);
            left = left.saturating_sub(bytes.len() + WRITE_COST);
        }
        left
    }
}

/// How many bytes to send in a frame `dt` seconds after the last.
pub fn share(dt: f32) -> usize {
    ((dt * RATE) as usize).clamp(LEAST, MOST)
}

/// The runs `[start, end)` of `n` values that `changed` picks out, run together where fewer than
/// `gap` unchanged ones lie between: sending those costs less than another write. `same` says
/// quickly whether nothing changed in a whole block of them.
pub fn changed_runs(n: usize, gap: usize, same: impl Fn(usize, usize) -> bool, changed: impl Fn(usize) -> bool) -> Vec<(usize, usize)> {
    const BLOCK: usize = 512;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for from in (0..n).step_by(BLOCK) {
        let to = (from + BLOCK).min(n);
        if same(from, to) {
            continue;
        }
        for k in (from..to).filter(|&k| changed(k)) {
            match runs.last_mut() {
                Some(r) if k - r.1 < gap => r.1 = k + 1,
                _ => runs.push((k, k + 1)),
            }
        }
    }
    runs
}

/// The runs of a buffer of 4-byte values as pieces to send, each value worked out by `value`.
pub fn pieces(runs: &[(usize, usize)], value: impl Fn(usize) -> u32) -> Vec<Piece> {
    let mut out = Vec::new();
    for &(start, end) in runs {
        for from in (start..end).step_by(PIECE / 4) {
            let to = (from + PIECE / 4).min(end);
            out.push(Piece { at: from, values: (from..to).map(&value).collect() });
        }
    }
    out
}

/// Drops something big on a thread kept for it, not on this one.
pub fn let_go<T: Send + 'static>(old: T) {
    static DROPPER: OnceLock<Option<Sender<Box<dyn Any + Send>>>> = OnceLock::new();
    let to = DROPPER.get_or_init(|| {
        let (tx, rx) = channel::<Box<dyn Any + Send>>();
        std::thread::Builder::new().name("evolve-let-go".into()).spawn(move || rx.into_iter().for_each(drop)).ok()?;
        Some(tx)
    });
    if let Some(to) = to {
        // (If the thread is gone, it comes back in the error and is dropped here.)
        let _ = to.send(Box::new(old));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_join_across_small_gaps_and_leave_out_the_rest() {
        let marked = [3, 4, 9, 600, 5000, 5001];
        let same = |a: usize, b: usize| !marked.iter().any(|&k| k >= a && k < b);
        let find = |gap: usize| changed_runs(6000, gap, same, |k| marked.contains(&k));
        assert_eq!(find(1), vec![(3, 5), (9, 10), (600, 601), (5000, 5002)]);
        assert_eq!(find(6), vec![(3, 10), (600, 601), (5000, 5002)]);
        assert_eq!(find(1000), vec![(3, 601), (5000, 5002)]);
        assert!(changed_runs(0, 8, |_, _| false, |_| true).is_empty());
        // Every value, the last block short.
        assert_eq!(changed_runs(1300, 1, |_, _| false, |_| true), vec![(0, 1300)]);
    }

    /// Sent a share at a time, in order, with newer changes queued behind older ones: the buffer
    /// ends up as if it had been written whole, and no frame sends much more than its share.
    #[test]
    fn a_buffer_sent_in_shares_ends_up_whole() {
        let n = 700_000;
        let value = |version: u32, k: usize| (k as u32).wrapping_mul(2654435761) ^ version;
        let old: Vec<u32> = (0..n).map(|k| value(0, k)).collect();
        let mut gpu: Vec<u8> = bytemuck::cast_slice(&old).to_vec();
        // Two sets of changes that overlap.
        let mut newer = old.clone();
        let mut up = Uploads::default();
        for (version, range) in [(1u32, 1000..400_000), (2, 200_000..650_000)] {
            let before = newer.clone();
            for k in range.step_by(3) {
                newer[k] = value(version, k);
            }
            let runs = changed_runs(n, 64, |a, b| before[a..b] == newer[a..b], |k| before[k] != newer[k]);
            up.queue(pieces(&runs, |k| newer[k]));
        }
        let share = 1 << 20;
        let mut frames = 0;
        while !up.is_empty() {
            let mut sent = 0;
            up.send(share, |at, bytes| {
                gpu[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
                sent += bytes.len();
            });
            assert!(sent > 0 && sent <= share + PIECE, "{sent} in one frame");
            frames += 1;
        }
        assert!(frames >= 3, "{frames} frames");
        assert!(gpu == bytemuck::cast_slice::<u32, u8>(&newer), "the buffer isn't what a whole write would leave");
    }

    #[test]
    fn a_frames_share_follows_its_length_within_bounds() {
        assert_eq!(share(0.0), LEAST);
        assert_eq!(share(10.0), MOST);
        let s = share(1.0 / 60.0);
        assert!(s > 3_000_000 && s < 3_600_000, "{s}");
        // Nothing to send leaves the whole share to whoever is next.
        assert_eq!(Uploads::default().send(s, |_, _| panic!("nothing waits")), s);
    }

    #[test]
    fn letting_go_drops_on_another_thread() {
        struct Tell(Sender<std::thread::ThreadId>);
        impl Drop for Tell {
            fn drop(&mut self) {
                let _ = self.0.send(std::thread::current().id());
            }
        }
        let (tx, rx) = channel();
        let_go(Tell(tx));
        let dropped_on = rx.recv_timeout(std::time::Duration::from_secs(10)).expect("dropped");
        assert_ne!(dropped_on, std::thread::current().id());
    }
}
