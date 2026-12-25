//! evolve-sim: the headless core of the evolution simulator. No rendering in here, so it builds
//! fast and can run (and be tested) without a window.

pub mod acts;
pub mod autosave;
pub mod body;
pub mod carry;
pub mod brain;
pub mod commands;
pub mod forest;
pub mod genome;
pub mod grid;
pub mod islands;
pub mod journal;
pub mod knock;
pub mod low_priority;
pub mod machine;
pub mod gpu;
pub mod hydro;
mod life;
pub mod math;
pub mod mcp;
pub mod noise;
pub mod observe;
pub mod params;
pub mod record;
pub mod rng;
pub mod runner;
pub mod save;
pub mod sim;
pub mod snapshot;
pub mod species;
pub mod stats;
pub mod terrain;
pub mod weather;
pub mod wiring;
pub mod zoo;

pub use commands::Command;
pub use params::SimParams;
pub use runner::{Control, Runner, ZooTarget};
pub use sim::Sim;
pub use snapshot::Snapshot;

/// CPU time used by this process so far (user + system), in seconds. Linux only.
pub fn process_cpu_seconds() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // Fields after the parenthesized command name; utime and stime are fields 14 and 15.
    let rest = stat.rsplit_once(')')?.1;
    let f: Vec<&str> = rest.split_whitespace().collect();
    let utime: f64 = f.get(11)?.parse().ok()?;
    let stime: f64 = f.get(12)?.parse().ok()?;
    Some((utime + stime) / 100.0)
}

/// Sizes the shared rayon pool that physics and brains of every world run on, unless
/// `RAYON_NUM_THREADS` is set. One world's physics stops getting faster past about 8 threads, so
/// the rest of the cores go to the background worlds, which share this pool.
/// Hands big allocations (256 KB and up) straight back to the system when freed. Brains' weights
/// are blocks of several MB, made and freed some 80 times a minute as creatures are born and die;
/// with glibc's default, which raises its threshold to the largest block freed so far, they're
/// carved from the heap instead and the holes they leave never shrink back: the app levelled off
/// at 17-18 GB, against about 6 GB with this. `MALLOC_MMAP_THRESHOLD_` in the environment wins.
pub fn tune_allocator() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    if std::env::var_os("MALLOC_MMAP_THRESHOLD_").is_none() {
        // Safe: only changes a malloc setting, before any threads are started.
        unsafe {
            libc::mallopt(libc::M_MMAP_THRESHOLD, 256 * 1024);
        }
    }
}

pub fn init_thread_pool() {
    if std::env::var_os("RAYON_NUM_THREADS").is_some() {
        return;
    }
    let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|i| format!("evolve-worker-{i}"))
        .build_global();
}
