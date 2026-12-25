//! Save files: the whole `Sim`, physics state included, as MessagePack in zstd-compressed blocks.
//! Saving mid-stride and loading resumes exactly where it left off.
//!
//! The world is cut into sections (the terrain, the gene pool, each physics world, the creatures
//! a few at a time, and the rest), each turned into bytes on a core of its own, and each section
//! is compressed in blocks, also in parallel; loading undoes both the same way. The world waits
//! only while it is turned into bytes: `begin` hands back a `Saving` that compresses and writes
//! the file on other threads while the world runs on.

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use flate2::read::GzDecoder;
use rapier3d::prelude::PhysicsWorld;
use rayon::prelude::*;
use serde::Deserialize;

use crate::body::PartRef;
use crate::genome::Genome;
use crate::params::SimParams;
use crate::rng::Rng;
use crate::sim::{Creature, Food, LifeStats, Obstacle, Shard, Sim};
use crate::stats::{GenePool, Sample, Stats};
use crate::terrain::Terrain;

/// EVOLVE07: the world in sections, compressed in blocks.
const MAGIC: &[u8; 8] = b"EVOLVE07";
/// EVOLVE06: the same world as one gzipped stream. Written on one core a few bytes at a time, a
/// 2.7 GB save held the world up for 100 s.
const GZIP_MAGIC: &[u8; 8] = b"EVOLVE06";
/// Older saves still load, their creatures rebuilt from their genomes where they stood (see
/// `import_legacy`): EVOLVE05 had one physics world, EVOLVE04 separate joint constraints (which
/// pumped energy into bodies with many joints), EVOLVE03 single-block bodies with one-hinge
/// limbs.
const LEGACY_MAGICS: [&[u8; 8]; 3] = [b"EVOLVE05", b"EVOLVE04", b"EVOLVE03"];
pub const EXTENSION: &str = "evo";

/// Bytes of a section compressed as one piece.
const BLOCK: usize = 16 << 20;
/// Creatures turned into bytes together, as one section.
const CREATURES_PER_SECTION: usize = 16;
/// zstd's fastest level: on a save, level 3 was half again as slow for under 1% smaller.
const LEVEL: i32 = 1;

/// Saves the whole world and waits until it's written. Takes `&mut` because brain state is
/// first pulled back from the GPU.
pub fn save(sim: &mut Sim, path: &Path) -> Result<u64, String> {
    begin(sim, path)?.wait().map(|(_, bytes)| bytes)
}

/// A save being compressed and written on other threads.
pub struct Saving {
    /// How long the world waited while it was turned into bytes.
    pub held: Duration,
    /// When the world was let go to run on while this is written.
    pub let_go: Instant,
    /// The world's own time as it was saved, s.
    pub time: f64,
    /// How many bytes it was turned into, before they're compressed.
    pub raw: u64,
    orders: Arc<Orders>,
    thread: JoinHandle<Result<(PathBuf, u64), String>>,
}

/// What those who write a save are told meanwhile.
#[derive(Default)]
struct Orders {
    hurry: AtomicBool,
    stop: AtomicBool,
}

impl Saving {
    pub fn is_finished(&self) -> bool {
        self.thread.is_finished()
    }

    /// Somebody waits for this one after all: a quiet save goes on with all speed.
    pub fn hurry(&self) {
        self.orders.hurry.store(true, Ordering::Relaxed);
    }

    /// Nobody wants this one any more: it stops within a moment and clears its file away, unless
    /// it was as good as done.
    pub fn stop(&self) {
        self.orders.stop.store(true, Ordering::Relaxed);
    }

    /// Waits for the file to be written: where it is, and its size in bytes.
    pub fn wait(self) -> Result<(PathBuf, u64), String> {
        self.thread.join().unwrap_or_else(|_| Err("writing it panicked".into()))
    }
}

/// Starts saving the whole world: turns it into bytes (the world waits for that, a second or so
/// for a big one), then compresses and writes them on other threads.
pub fn begin(sim: &mut Sim, path: &Path) -> Result<Saving, String> {
    begin_to(sim, Goes::To(path.to_path_buf()))
}

/// The same on the way down, to go among the rescued worlds in `dir`.
pub fn begin_rescue(sim: &mut Sim, dir: &Path) -> Result<Saving, String> {
    begin_to(sim, Goes::AmongRescued(dir.to_path_buf()))
}

/// The same for a save nobody asked for, which gets in nobody's way: two threads at low priority
/// write it, a little at a time, and it's given up rather than leave the disk with less than
/// `keep_free` bytes.
pub fn begin_quietly(sim: &mut Sim, path: &Path, keep_free: u64) -> Result<Saving, String> {
    begin_to(sim, Goes::Quietly(path.to_path_buf(), keep_free))
}

/// Where a save goes once it's written.
enum Goes {
    To(PathBuf),
    /// Like `To`, taking its time (see `begin_quietly`).
    Quietly(PathBuf, u64),
    /// Under one of the names in this folder that are kept for rescued worlds, and in a hurry: the
    /// desktop gives an app five seconds to end when it closes itself.
    AmongRescued(PathBuf),
}

fn begin_to(sim: &mut Sim, goes: Goes) -> Result<Saving, String> {
    let start = Instant::now();
    sim.sync_brains();
    let dir = match &goes {
        Goes::To(path) | Goes::Quietly(path, _) => path.parent(),
        Goes::AmongRescued(dir) => Some(dir.as_path()),
    };
    if let Some(dir) = dir {
        std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    }
    let sections = encode(sim)?;
    let held = start.elapsed();
    let raw = sections.bytes.iter().map(|b| b.len() as u64).sum();
    let orders = Arc::new(Orders::default());
    let told = orders.clone();
    let thread = std::thread::Builder::new()
        .name("evolve-save".into())
        .spawn(move || write(&goes, sections, &told))
        .map_err(|e| format!("start writing: {e}"))?;
    Ok(Saving {
        held,
        let_go: Instant::now(),
        time: sim.time,
        raw,
        orders,
        thread,
    })
}

/// A world turned into bytes: the rest of it, the terrain, the gene pool, each physics world, then
/// the creatures `CREATURES_PER_SECTION` at a time.
struct Sections {
    shards: u32,
    creature_sections: u32,
    bytes: Vec<Vec<u8>>,
}

fn encode(sim: &mut Sim) -> Result<Sections, String> {
    // The big parts come out of the world while the rest of it is turned into bytes, and go back
    // before anything else can happen to it.
    let terrain = std::mem::take(&mut sim.terrain);
    let pool = std::mem::take(&mut sim.pool);
    let shards = std::mem::take(&mut sim.shards);
    let creatures = std::mem::take(&mut sim.creatures);
    let rest = rmp_serde::to_vec_named(&*sim);
    let chunks: Vec<&[Creature]> = creatures.chunks(CREATURES_PER_SECTION).collect();
    let parts: Result<Vec<Vec<u8>>, _> = (0..2 + shards.len() + chunks.len())
        .into_par_iter()
        .map(|k| match k {
            0 => rmp_serde::to_vec_named(&terrain),
            1 => rmp_serde::to_vec_named(&pool),
            k if k < 2 + shards.len() => rmp_serde::to_vec_named(&shards[k - 2]),
            k => rmp_serde::to_vec_named(chunks[k - 2 - shards.len()]),
        })
        .collect();
    let counts = (shards.len() as u32, chunks.len() as u32);
    drop(chunks);
    sim.terrain = terrain;
    sim.pool = pool;
    sim.shards = shards;
    sim.creatures = creatures;
    let mut bytes = vec![rest.map_err(|e| format!("encode: {e}"))?];
    bytes.extend(parts.map_err(|e| format!("encode: {e}"))?);
    Ok(Sections {
        shards: counts.0,
        creature_sections: counts.1,
        bytes,
    })
}

/// Threads that compress saves: a quarter of the cores, so the world running on meanwhile keeps
/// the rest.
fn save_threads() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(1, |n| n.get() / 4).max(1);
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("evolve-save-{i}"))
            .build()
            .expect("save threads")
    })
}

/// Threads for the saves nobody asked for: two, that give way to everything else. The 3.5 GB of a
/// 5000-a-side island take them most of a minute, which nobody waits for.
fn quiet_threads() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| crate::islands::pool("evolve-autosave", 2, true))
}

/// Some bytes compressed `block` at a time, on these threads or else on every core.
fn compress(raw: &[u8], block: usize, threads: Option<&rayon::ThreadPool>) -> std::io::Result<Vec<Vec<u8>>> {
    let all = || raw.par_chunks(block).map(|b| zstd::bulk::compress(b, LEVEL)).collect();
    match threads {
        Some(pool) => pool.install(all),
        None => all(),
    }
}

/// Undoes `compress`: `len` bytes from blocks of `block` bytes each (the last one shorter).
fn decompress(len: usize, blocks: &[&[u8]], block: usize) -> Result<Vec<u8>, String> {
    if blocks.len() != len.div_ceil(block) {
        return Err(format!("{} blocks for {len} bytes", blocks.len()));
    }
    let mut raw = vec![0u8; len];
    raw.par_chunks_mut(block).zip(blocks.par_iter()).try_for_each(|(out, z)| {
        match zstd::bulk::decompress_to_buffer(z, out) {
            Ok(n) if n == out.len() => Ok(()),
            Ok(n) => Err(format!("a block came out {n} bytes, not {}", out.len())),
            Err(e) => Err(format!("decompress: {e}")),
        }
    })?;
    Ok(raw)
}

/// Blocks compressed at a time for each thread at it, before they're written: enough to keep the
/// threads busy, few enough that a save soon hears its orders and the compressed bytes of a big
/// section (the terrain's are gigabytes) are never all in memory.
const BLOCKS_EACH: usize = 4;
/// A quiet save hands the disk this many bytes at a time and waits for it. Left to pile up, they'd
/// go out in one burst that holds up every other program's writing.
const HAND_OVER: usize = 256 << 20;

/// Writes the file: the magic; the block size, the counts of physics worlds and creature sections
/// and the number of sections; then each section as its length, its number of blocks and each
/// block's length and bytes (all little-endian). Each section's bytes are dropped once written, so
/// a save never holds the whole world twice over besides the world itself. Returns where it is,
/// and its size.
fn write(goes: &Goes, sections: Sections, orders: &Orders) -> Result<(PathBuf, u64), String> {
    let beside = match goes {
        Goes::To(path) | Goes::Quietly(path, _) => path.clone(),
        Goes::AmongRescued(dir) => dir.join(RESCUED_NAME),
    };
    if let Some(dir) = beside.parent() {
        clear_unfinished(dir);
    }
    // Written beside the target and renamed, so a crash never leaves a half-written save; each
    // evolve to a file of its own, so two that save under one name don't write into each other's.
    let tmp = beside.with_extension(format!("{}.{UNFINISHED}", std::process::id()));
    let hurried = || orders.hurry.load(Ordering::Relaxed);
    let wanted = || if orders.stop.load(Ordering::Relaxed) { Err(std::io::Error::other("it was stopped")) } else { Ok(()) };
    let result = (|| -> std::io::Result<PathBuf> {
        let mut w = BufWriter::new(File::create(&tmp)?);
        w.write_all(MAGIC)?;
        for n in [BLOCK as u32, sections.shards, sections.creature_sections, sections.bytes.len() as u32] {
            w.write_all(&n.to_le_bytes())?;
        }
        let mut in_hand = 0;
        for raw in sections.bytes {
            w.write_all(&(raw.len() as u64).to_le_bytes())?;
            w.write_all(&(raw.len().div_ceil(BLOCK) as u32).to_le_bytes())?;
            let mut rest = &raw[..];
            while !rest.is_empty() {
                // (A test holds a quiet one up with a file of this name beside it.)
                #[cfg(test)]
                while matches!(goes, Goes::Quietly(..)) && beside.with_file_name("hold").exists() && !hurried() && wanted().is_ok() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                wanted()?;
                let threads = match goes {
                    Goes::To(_) => Some(save_threads()),
                    Goes::Quietly(..) if !hurried() => Some(quiet_threads()),
                    _ => None,
                };
                let n = threads.map_or_else(rayon::current_num_threads, |t| t.current_num_threads());
                let (now, later) = rest.split_at(rest.len().min(n * BLOCKS_EACH * BLOCK));
                rest = later;
                for b in compress(now, BLOCK, threads)? {
                    w.write_all(&(b.len() as u32).to_le_bytes())?;
                    w.write_all(&b)?;
                    in_hand += b.len();
                }
                if let Goes::Quietly(path, keep_free) = goes
                    && in_hand >= HAND_OVER
                    && !hurried()
                {
                    in_hand = 0;
                    w.flush()?;
                    w.get_ref().sync_data()?;
                    // (Others write to the disk as well.)
                    if path.parent().and_then(crate::machine::disk_free).is_some_and(|free| free < *keep_free) {
                        return Err(std::io::Error::other("the disk is nearly full"));
                    }
                }
            }
        }
        let file = w.into_inner().map_err(|e| e.into_error())?;
        match goes {
            Goes::To(path) | Goes::Quietly(path, _) if !hurried() => {
                file.sync_all()?;
                wanted()?;
                std::fs::rename(&tmp, path)?;
                Ok(path.clone())
            }
            // In its place first: from then on it's safe from evolve being killed, though from a
            // power cut only once it's synced.
            Goes::To(path) | Goes::Quietly(path, _) => {
                std::fs::rename(&tmp, path)?;
                file.sync_all()?;
                Ok(path.clone())
            }
            Goes::AmongRescued(dir) => {
                let path = put_among_rescued(&tmp, dir)?;
                file.sync_all()?;
                Ok(path)
            }
        }
    })();
    let path = result.map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("write {}: {e}", tmp.display())
    })?;
    // That it has its name must reach the disk too: a power cut could leave the old file there, or
    // none. (Not every system lets a folder be opened.)
    if let Some(dir) = path.parent().and_then(|d| File::open(d).ok()) {
        let _ = dir.sync_all();
    }
    let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    Ok((path, bytes))
}

/// How the file of a save being written ends, after the number of the process writing it.
const UNFINISHED: &str = "evo.tmp";

/// Clears away what evolves that are no more (killed, or the power went) left half written in
/// `dir`: gigabytes, under names nobody looks for.
pub fn clear_unfinished(dir: &Path) {
    // (Only where it can be told who still runs.)
    if !Path::new("/proc/self").exists() {
        return;
    }
    for file in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = file.file_name();
        let stem = name.to_str().and_then(|n| n.strip_suffix(UNFINISHED)?.strip_suffix('.'));
        let writer = stem.and_then(|s| s.rsplit_once('.')?.1.parse::<u32>().ok());
        if writer.is_some_and(|pid| !Path::new(&format!("/proc/{pid}")).exists()) {
            let _ = std::fs::remove_file(file.path());
        }
    }
}

/// The most worlds saved on the way down that are kept: a big one is several GB, and an app
/// started again and again by the system would fill the disk with them.
pub const RESCUED: usize = 3;
const RESCUED_NAME: &str = "rescued";

/// The names kept for them. Nobody else can save under these (see the runner), so whatever has one
/// may be replaced by a newer.
fn rescued_names(dir: &Path) -> impl Iterator<Item = PathBuf> {
    let name = |k| if k == 1 { RESCUED_NAME.to_string() } else { format!("{RESCUED_NAME}-{k}") };
    (1..=RESCUED).map(move |k| dir.join(name(k)).with_extension(EXTENSION))
}

/// Whether a save is one of them, by its name.
pub fn is_rescued(path: &Path) -> bool {
    path.parent().is_some_and(|dir| rescued_names(dir).any(|p| p == path))
}

/// Moves a finished save among the rescued worlds in `dir`: to a free name, or in place of the
/// oldest of them once all are taken. Returns where it is.
pub fn put_among_rescued(file: &Path, dir: &Path) -> std::io::Result<PathBuf> {
    for path in rescued_names(dir) {
        // Unlike renaming, linking fails when the name is taken, also by another evolve that goes
        // down in the same moment. (Not every disk can link.)
        match std::fs::hard_link(file, &path) {
            Ok(()) => {
                let _ = std::fs::remove_file(file);
                return Ok(path);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(_) if path.exists() => {}
            Err(_) => return std::fs::rename(file, &path).map(|()| path),
        }
    }
    let age = |p: &PathBuf| p.metadata().and_then(|m| m.modified()).ok();
    let oldest = rescued_names(dir).min_by_key(age).expect("there are names");
    std::fs::rename(file, &oldest).map(|()| oldest)
}

/// Left free on the disk by a world that's rescued: it may have grown since anybody knew its size,
/// and whatever else is ending wants to write too.
const SPARE: u64 = 1_000_000_000;

/// Sees to it that a world of this size fits among the rescued ones in `dir`, on a disk with
/// `free` bytes left. Where there's only room for it in place of the oldest of them, that one goes
/// now and not once this is written, but never the last world evolve has kept by itself: this one
/// may not get finished. Or else, why it doesn't fit.
pub fn room_to_rescue(dir: &Path, bytes: u64, free: Option<u64>) -> Result<(), String> {
    let needed = bytes.saturating_add(SPARE);
    let Some(free) = free.filter(|f| *f < needed) else {
        return Ok(());
    };
    let all = list(dir);
    let mut rescued = all.iter().filter(|s| is_rescued(&s.0));
    // (Newest first.)
    let oldest = rescued.next_back();
    let mut another = || rescued.next().is_some() || list(&crate::autosave::folder(dir)).iter().any(|s| crate::autosave::is_autosave(&s.0));
    match oldest {
        Some((path, _, size)) if free.saturating_add(*size) >= needed && another() => {
            std::fs::remove_file(path).map_err(|e| format!("{} can't make room for it: {e}", path.display()))
        }
        _ => Err(format!("there's no room, the disk has only {} free", crate::autosave::gb(free))),
    }
}

pub fn load(path: &Path) -> Result<Sim, String> {
    let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic).map_err(|e| format!("read: {e}"))?;
    let mut sim = if &magic == MAGIC {
        let mut data = Vec::new();
        file.read_to_end(&mut data).map_err(|e| format!("read: {e}"))?;
        read_sections(&data)?
    } else if &magic == GZIP_MAGIC || LEGACY_MAGICS.contains(&&magic) {
        // Unpacked whole before decoding: decoding straight from the gzip stream read it a few
        // bytes at a time.
        let mut data = Vec::new();
        GzDecoder::new(std::io::BufReader::new(file))
            .read_to_end(&mut data)
            .map_err(|e| format!("read: {e}"))?;
        if &magic != GZIP_MAGIC {
            let old: LegacySim = rmp_serde::from_slice(&data).map_err(|e| format!("decode: {e}"))?;
            return Ok(import_legacy(old));
        }
        rmp_serde::from_slice(&data).map_err(|e| format!("decode: {e}"))?
    } else {
        return Err(if magic.starts_with(b"EVOLVE") {
            format!("{} was saved by a different version of evolve", path.display())
        } else {
            format!("{} is not an evolve save", path.display())
        });
    };
    sim.after_load();
    Ok(sim)
}

/// A section decoded.
enum Part {
    Rest(Box<Sim>),
    Terrain(Box<Terrain>),
    Pool(GenePool),
    Shard(Box<Shard>),
    Creatures(Vec<Creature>),
}

/// The world from what `write` wrote after the magic.
fn read_sections(data: &[u8]) -> Result<Sim, String> {
    let mut at = 0usize;
    let mut take = |n: usize| -> Result<&[u8], String> {
        let s = data.get(at..at + n).ok_or("the save is cut short")?;
        at += n;
        Ok(s)
    };
    let mut u32_at = || -> Result<u32, String> { Ok(u32::from_le_bytes(take(4)?.try_into().unwrap())) };
    let block = u32_at()? as usize;
    let shards = u32_at()? as usize;
    let creature_sections = u32_at()? as usize;
    let count = u32_at()? as usize;
    if block == 0 || count != 3 + shards + creature_sections {
        return Err(format!("a save of {count} sections, for {shards} physics worlds and {creature_sections} lots of creatures"));
    }
    // Where each section's blocks lie.
    let mut sections: Vec<(usize, Vec<&[u8]>)> = Vec::with_capacity(count);
    for _ in 0..count {
        let len = u64::from_le_bytes(take(8)?.try_into().unwrap()) as usize;
        let n = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
        let mut blocks = Vec::with_capacity(n);
        for _ in 0..n {
            let z = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
            blocks.push(take(z)?);
        }
        sections.push((len, blocks));
    }
    let parts: Vec<Part> = sections
        .par_iter()
        .enumerate()
        .map(|(k, (len, blocks))| {
            let raw = decompress(*len, blocks, block)?;
            let decoded = match k {
                0 => rmp_serde::from_slice(&raw).map(|s| Part::Rest(Box::new(s))),
                1 => rmp_serde::from_slice(&raw).map(|t| Part::Terrain(Box::new(t))),
                2 => rmp_serde::from_slice(&raw).map(Part::Pool),
                k if k < 3 + shards => rmp_serde::from_slice(&raw).map(|s| Part::Shard(Box::new(s))),
                _ => rmp_serde::from_slice(&raw).map(Part::Creatures),
            };
            decoded.map_err(|e| format!("decode: {e}"))
        })
        .collect::<Result<_, String>>()?;
    let mut parts = parts.into_iter();
    let Some(Part::Rest(sim)) = parts.next() else { unreachable!("the first section is the rest of the world") };
    let mut sim = *sim;
    for part in parts {
        match part {
            Part::Terrain(t) => sim.terrain = *t,
            Part::Pool(p) => sim.pool = p,
            Part::Shard(s) => sim.shards.push(*s),
            Part::Creatures(c) => sim.creatures.extend(c),
            Part::Rest(_) => unreachable!("only the first section is the rest of the world"),
        }
    }
    Ok(sim)
}

/// The parts of an older save worth keeping. Its creatures' joints (and, for EVOLVE03, brain
/// states) don't fit today's bodies, so they are rebuilt from their (upgraded) genomes where they
/// stood.
#[derive(Deserialize)]
struct LegacySim {
    params: SimParams,
    world: PhysicsWorld,
    terrain: Terrain,
    creatures: Vec<LegacyCreature>,
    plants: Vec<Food>,
    meat: Vec<Food>,
    obstacles: Vec<Obstacle>,
    rng: Rng,
    tick: u64,
    time: f64,
    next_id: u64,
    stats: Stats,
    history: Vec<Sample>,
    pool: GenePool,
}

#[derive(Deserialize)]
struct LegacyCreature {
    genome: Genome,
    parts: Vec<PartRef>,
    generation: u32,
    parents: Option<(u64, u64)>,
    energy: f32,
    age: f32,
    life: LifeStats,
}

fn import_legacy(old: LegacySim) -> Sim {
    let mut params = old.params;
    // Water drag used to be all linear at 400; it's now 150 plus drag that grows with speed.
    if params.water_drag == 400.0 {
        params.water_drag = SimParams::default().water_drag;
    }
    let mut sim = Sim::new(params);
    sim.install_terrain(old.terrain);
    sim.plants = old.plants;
    sim.meat = old.meat;
    sim.rng = old.rng;
    sim.tick = old.tick;
    sim.time = old.time;
    sim.next_id = old.next_id;
    sim.stats = old.stats;
    sim.history = old.history;
    // Nobody kept them until now.
    sim.records = Default::default();
    sim.pool = old.pool;
    for e in &mut sim.pool.entries {
        e.genome.upgrade();
    }
    for o in &old.obstacles {
        if let Some(b) = old.world.bodies.get(o.body) {
            let (axis, angle) = b.rotation().to_axis_angle();
            let yaw = if axis.y >= 0.0 { angle } else { -angle };
            sim.add_obstacle(b.translation(), o.shape, o.dynamic, yaw);
        }
    }
    for c in old.creatures {
        let Some(at) = c.parts.first().and_then(|p| old.world.bodies.get(p.body)).map(|b| b.translation())
        else {
            continue;
        };
        let mut genome = c.genome;
        genome.upgrade();
        let id = sim.spawn_creature(genome, at, 0.3, c.energy, c.generation, c.parents);
        if let Some(n) = sim.creature_mut(id) {
            n.age = c.age;
            n.life = c.life;
        }
    }
    sim.refresh_weather();
    sim.log("Loaded a save from an older version: creatures were rebuilt from their genomes");
    sim
}

/// `$XDG_DATA_HOME/evolve/saves`, or `~/.local/share/evolve/saves`.
pub fn default_dir() -> PathBuf {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("evolve").join("saves")
}

/// Save files in `dir`, newest first.
pub fn list(dir: &Path) -> Vec<(PathBuf, std::time::SystemTime, u64)> {
    let mut out: Vec<_> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == EXTENSION))
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            Some((e.path(), m.modified().ok()?, m.len()))
        })
        .collect();
    out.sort_by(|a, b| b.1.cmp(&a.1));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_come_back_as_they_went() {
        let mut rng = Rng::new(3);
        // Random bytes don't compress, so each block is stored about as it was; a long run of one
        // byte does.
        let mut raw: Vec<u8> = (0..2500).map(|_| rng.range(0.0, 256.0) as u8).collect();
        raw.extend(std::iter::repeat_n(7u8, 2000));
        for block in [1000, 4500, 10_000] {
            let blocks = compress(&raw, block, Some(save_threads())).unwrap();
            assert_eq!(blocks.len(), raw.len().div_ceil(block));
            let refs: Vec<&[u8]> = blocks.iter().map(|b| b.as_slice()).collect();
            assert_eq!(decompress(raw.len(), &refs, block).unwrap(), raw);
        }
        assert!(compress(&[], 1000, Some(quiet_threads())).unwrap().is_empty(), "an empty section has no blocks");
        assert_eq!(decompress(0, &[], 1000).unwrap(), Vec::<u8>::new());
        let blocks = compress(&raw, 1000, None).unwrap();
        let refs: Vec<&[u8]> = blocks.iter().map(|b| b.as_slice()).collect();
        assert!(decompress(raw.len(), &refs[1..], 1000).is_err(), "a block missing is an error");
        assert!(decompress(raw.len() - 1, &refs, 1000).is_err(), "and so is a wrong length");
    }

    /// An empty folder of this test's own.
    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("evolve-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Sections longer than what's compressed at a time come out the same whoever writes them, and
    /// as `read_sections` wants them.
    #[test]
    fn a_save_is_the_same_file_however_it_is_written() {
        let dir = folder("quietly");
        let world = || Sections {
            shards: 0,
            creature_sections: 0,
            bytes: vec![vec![1; 10], (0..150 << 20).map(|k: usize| (k >> 12) as u8).collect(), vec![]],
        };
        let hurried = Orders { hurry: AtomicBool::new(true), stop: AtomicBool::new(false) };
        let all = [
            (Goes::To(dir.join("a.evo")), Orders::default()),
            (Goes::Quietly(dir.join("b.evo"), 0), Orders::default()),
            (Goes::Quietly(dir.join("c.evo"), 0), hurried),
            (Goes::AmongRescued(dir.clone()), Orders::default()),
        ]
        .map(|(goes, orders)| std::fs::read(write(&goes, world(), &orders).unwrap().0).unwrap());
        assert!(all.iter().all(|f| *f == all[0]));
        // After the magic and four numbers, the first section: its length, one block, that
        // block's length and bytes. Then the second.
        let number = |at: usize| u32::from_le_bytes(all[0][at..at + 4].try_into().unwrap()) as usize;
        assert_eq!((number(24), number(32)), (10, 1));
        let second = 24 + 16 + number(36);
        let (len, n) = (number(second), number(second + 8));
        assert_eq!((len, n), (150 << 20, 10));
        let (mut at, mut blocks) = (second + 12, Vec::new());
        for _ in 0..n {
            blocks.push(&all[0][at + 4..at + 4 + number(at)]);
            at += 4 + number(at);
        }
        assert!(decompress(len, &blocks, BLOCK).unwrap() == world().bytes[1]);
        assert_eq!(all[0].len(), at + 12, "and an empty one");
        // Stopped: nothing is left of it, and what was there still is.
        let stopped = Orders { hurry: AtomicBool::new(false), stop: AtomicBool::new(true) };
        assert!(write(&Goes::Quietly(dir.join("b.evo"), 0), world(), &stopped).is_err());
        assert!(std::fs::read(dir.join("b.evo")).unwrap() == all[0]);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 4);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_rescued_world_replaces_only_the_oldest_rescued_one() {
        let dir = folder("rescued");
        let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
        let old = |name: &str, secs| {
            let f = File::options().write(true).open(dir.join(name)).unwrap();
            f.set_modified(std::time::SystemTime::now() - Duration::from_secs(secs)).unwrap();
        };
        std::fs::write(dir.join("quicksave.evo"), "his own").unwrap();
        old("quicksave.evo", 90_000);
        let rescue = |text: &str| {
            std::fs::write(dir.join("a.tmp"), text).unwrap();
            let at = put_among_rescued(&dir.join("a.tmp"), &dir).unwrap();
            assert!(!dir.join("a.tmp").exists() && is_rescued(&at));
            at.file_name().unwrap().to_str().unwrap().to_string()
        };
        assert_eq!([rescue("1"), rescue("2"), rescue("3")], ["rescued.evo", "rescued-2.evo", "rescued-3.evo"]);
        (old("rescued.evo", 100), old("rescued-2.evo", 300), old("rescued-3.evo", 200));
        assert_eq!(rescue("4"), "rescued-2.evo");
        assert_eq!([read("rescued.evo"), read("rescued-2.evo"), read("rescued-3.evo"), read("quicksave.evo")], ["1", "4", "3", "his own"]);
        assert!(!is_rescued(&dir.join("rescued-4.evo")) && !is_rescued(&dir.join("rescued by hand.evo")));
        // On a full disk the oldest goes first, if that helps and it isn't the last.
        const GB: u64 = 1_000_000_000;
        let big = |name: &str| File::options().write(true).create(true).truncate(false).open(dir.join(name)).unwrap().set_len(3 * GB).unwrap();
        let there = || ["rescued.evo", "rescued-2.evo", "rescued-3.evo", "quicksave.evo"].map(|f| dir.join(f).exists() as u8);
        (big("rescued.evo"), big("rescued-2.evo"), big("rescued-3.evo"), big("quicksave.evo"));
        (old("rescued.evo", 100), old("rescued-2.evo", 50), old("rescued-3.evo", 200), old("quicksave.evo", 900));
        let room = |free: u64| room_to_rescue(&dir, 3 * GB, Some(free));
        assert!(room(4 * GB).is_ok() && room_to_rescue(&dir, 3 * GB, None).is_ok());
        assert_eq!(room(GB / 2).unwrap_err(), "there's no room, the disk has only 0.5 GB free", "nor without the oldest");
        assert_eq!(there(), [1, 1, 1, 1]);
        assert!(room(GB).is_ok());
        assert_eq!(there(), [1, 1, 0, 1]);
        assert!(room(GB).is_ok());
        assert_eq!(there(), [0, 1, 0, 1]);
        assert!(room(GB).is_err(), "it's the last");
        assert_eq!(there(), [0, 1, 0, 1]);
        std::fs::create_dir_all(dir.join("autosaves")).unwrap();
        big("autosaves/autosave-1.evo");
        assert!(room(GB).is_ok());
        assert_eq!(there(), [0, 0, 0, 1]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn what_a_dead_evolve_left_half_written_goes() {
        let dir = folder("unfinished");
        // No process has a number this high.
        let (dead, mine) = (dir.join("quicksave.4294967295.evo.tmp"), dir.join(format!("world.{}.evo.tmp", std::process::id())));
        let others = [mine, dir.join("quicksave.evo"), dir.join("notes.7.txt"), dir.join("quicksave.evo.tmp")];
        std::fs::write(&dead, "half").unwrap();
        others.iter().for_each(|p| std::fs::write(p, "whole").unwrap());
        clear_unfinished(&dir);
        assert!(!dead.exists());
        assert!(others.iter().all(|p| p.exists()));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
