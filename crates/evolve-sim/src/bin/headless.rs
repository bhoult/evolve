//! Run a world without a window, as fast as the CPU allows, printing progress.
//!
//!     evolve-headless --minutes 10 --report 30 --save run.evo
//!     evolve-headless --load run.evo --minutes 5
//!     evolve-headless --set min_population=60 --set mutation_rate=0.1

use std::path::PathBuf;
use std::time::Instant;

use evolve_sim::params::ParamRef;
use evolve_sim::sim::TICKS_PER_SECOND;
use evolve_sim::{Sim, SimParams, save};

fn main() {
    evolve_sim::tune_allocator();
    evolve_sim::init_thread_pool();
    // Experiments shouldn't fill the real zoo; `EVOLVE_ZOO_DIR=...` picks one on purpose.
    if std::env::var_os("EVOLVE_ZOO_DIR").is_none() {
        let dir = std::env::temp_dir().join(format!("evolve-headless-zoo-{}", std::process::id()));
        // Safe: nothing else is running yet.
        unsafe { std::env::set_var("EVOLVE_ZOO_DIR", &dir) };
    }
    let mut minutes = 5.0f64;
    let mut report = 30.0f64;
    let mut save_to: Option<PathBuf> = None;
    let mut load_from: Option<PathBuf> = None;
    let mut sets: Vec<(String, String)> = Vec::new();
    let mut changes: Vec<(f64, String, String)> = Vec::new();
    let mut zoo: Option<PathBuf> = None;
    let mut islands: Option<u32> = None;
    let mut mcp: Option<u16> = None;
    let mut wall: f64 = 60.0;
    let mut profile_to: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| die(&format!("{a} needs a value")));
        match a.as_str() {
            "--minutes" => minutes = val().parse().unwrap_or_else(|_| die("bad --minutes")),
            "--report" => report = val().parse().unwrap_or_else(|_| die("bad --report")),
            "--save" => save_to = Some(val().into()),
            "--islands" => islands = Some(val().parse().unwrap_or_else(|_| die("bad --islands"))),
            "--mcp" => mcp = Some(val().parse().unwrap_or_else(|_| die("bad --mcp"))),
            "--wall-seconds" => wall = val().parse().unwrap_or_else(|_| die("bad --wall-seconds")),
            "--load" => load_from = Some(val().into()),
            "--zoo" => zoo = Some(val().into()),
            "--profile" => profile_to = Some(val().into()),
            "--set" => {
                let v = val();
                let (k, x) = v.split_once('=').unwrap_or_else(|| die("--set wants name=value"));
                sets.push((k.to_string(), x.to_string()));
            }
            "--at" => {
                let v = val();
                let (at, set) = v.split_once(':').unwrap_or_else(|| die("--at wants minute:name=value"));
                let (k, x) = set.split_once('=').unwrap_or_else(|| die("--at wants minute:name=value"));
                changes.push((at.parse().unwrap_or_else(|_| die("bad --at")), k.to_string(), x.to_string()));
            }
            "-h" | "--help" => {
                println!(
                    "evolve-headless [--minutes M] [--report SECONDS] [--save FILE] [--load FILE] [--set name=value]... [--at MINUTE:name=value]... [--zoo DIR]\n                [--islands N --wall-seconds S [--mcp PORT]]"
                );
                return;
            }
            _ => die(&format!("unknown argument {a}")),
        }
    }

    // The settings go in before a new world is made, so those that shape it (the terrain, how
    // many stones) count too.
    let with_sets = |params: SimParams| sets.iter().fold(params, |p, (k, v)| with_set(p, k, v));
    changes.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut sim = match &load_from {
        Some(p) => {
            let mut sim = save::load(p).unwrap_or_else(|e| die(&e));
            let params = with_sets(sim.params.clone());
            sim.set_params(params);
            // EVOLVE_REGEN_RES: the same world on a new landscape at that many points a side,
            // keeping every creature, to compare costs on the same creatures.
            if let Some(res) = std::env::var("EVOLVE_REGEN_RES").ok().and_then(|s| s.parse().ok()) {
                sim.params.terrain_resolution = res;
                sim.regenerate_terrain();
            }
            sim
        }
        None => Sim::new(with_sets(SimParams::default())),
    };

    // A new world starts from this zoo (a copy: its records are kept up to date), and rains from
    // it, as the app's do.
    if let Some(dir) = zoo {
        let zoo = evolve_sim::zoo::Zoo::shared(dir);
        if load_from.is_none() {
            evolve_sim::zoo::seed_world(&zoo, &mut sim);
        }
        evolve_sim::zoo::refresh_rain_sample(&zoo, &mut sim);
        println!("# zoo: {} creatures at the start, {} to rain from", sim.creatures.len(), sim.zoo_sample.len());
    }
    if let Some(n) = islands {
        run_islands(sim, n, wall, report, save_to, mcp);
        return;
    }
    println!(
        "{:>7} {:>4} {:>5} {:>4} {:>6} {:>6} {:>6} {:>5} {:>5} {:>6} {:>6} {:>5} {:>6} {:>4} {:>6} {:>6} {:>6} {:>7} {:>6} {:>5} {:>6} {:>5}",
        "sim_s", "pop", "plant", "meat", "births", "rained", "deaths", "maxG", "meanG", "food", "dist", "age", "neur", "spec", "think", "phys", "other", "steps/s", "gpu_ms", "gpu%", "wait", "cpu%"
    );
    println!("# brains: {}", sim.brain_backend);
    let mut cpu_last = (Instant::now(), evolve_sim::process_cpu_seconds().unwrap_or(0.0));
    let total_ticks = (minutes * 60.0 * TICKS_PER_SECOND as f64) as u64;
    let report_ticks = ((report * TICKS_PER_SECOND as f64) as u64).max(1);
    #[cfg(feature = "profile")]
    let profiler = profile_to.as_ref().map(|_| {
        pprof::ProfilerGuardBuilder::default()
            .frequency(997)
            .blocklist(&["libc", "libgcc", "pthread", "vdso"])
            .build()
            .unwrap_or_else(|e| die(&format!("profiler: {e}")))
    });
    #[cfg(not(feature = "profile"))]
    if profile_to.is_some() {
        die("--profile needs a build with --features profile");
    }
    let start = Instant::now();
    let mut last = (Instant::now(), sim.tick);
    for _ in 0..total_ticks {
        while changes.first().is_some_and(|c| sim.time >= c.0 * 60.0) {
            let (at, k, v) = changes.remove(0);
            let params = with_set(sim.params.clone(), &k, &v);
            sim.set_params(params);
            println!("# at {at} min: {k}={v}");
        }
        sim.step();
        for e in sim.events.drain(..) {
            println!("# {e}");
        }
        if sim.tick % report_ticks == 0 {
            let s = &sim.stats;
            let n = sim.creatures.len().max(1) as f32;
            let mean_gen = sim.creatures.iter().map(|c| c.generation as f32).sum::<f32>() / n;
            let neurons = sim.creatures.iter().map(|c| c.genome.brain.h as f32).sum::<f32>() / n;
            let rate = (sim.tick - last.1) as f64 / last.0.elapsed().as_secs_f64();
            last = (Instant::now(), sim.tick);
            let cpu_now = evolve_sim::process_cpu_seconds().unwrap_or(0.0);
            let cpu_pct = (cpu_now - cpu_last.1) / cpu_last.0.elapsed().as_secs_f64() * 100.0;
            cpu_last = (Instant::now(), cpu_now);
            println!(
                "{:>7.0} {:>4} {:>5} {:>4} {:>6} {:>6} {:>6} {:>5} {:>5.1} {:>6.1} {:>6.1} {:>5.0} {:>6.1} {:>4} {:>6.2} {:>6.2} {:>6.2} {:>7.0} {:>6.2} {:>5.0} {:>6.2} {:>5.0}",
                sim.time,
                sim.creatures.len(),
                sim.plants.len(),
                sim.meat.len(),
                s.births,
                s.rained,
                format!("{}", s.deaths()),
                s.max_generation,
                mean_gen,
                s.life_food,
                s.life_distance,
                s.life_age,
                neurons,
                sim.count_species(),
                sim.perf.think_ms,
                sim.perf.physics_ms,
                sim.perf.other_ms,
                rate,
                sim.perf.gpu_ms,
                sim.perf.gpu_busy * 100.0,
                sim.perf.gpu_wait_ms,
                cpu_pct
            );
            for grp in ["born", "pool", "random"] {
                lives(&sim, grp, report);
            }
        }
    }
    println!("# world: {}", fingerprint(&mut sim));
    println!("# ground: {}", slopes(&sim));
    println!("# {}", evolve_sim::journal::Journal::default().ten_minutes(&mut sim.notes));
    let s = &sim.stats;
    println!("# step: {}", sim.perf.phases_line());
    println!(
        "# physics: forces {:.2} ms, slowest world {:.2} ms, all worlds {:.2} ms",
        sim.perf.forces_ms, sim.perf.shard_slowest_ms, sim.perf.shard_total_ms
    );
    // Each physics world: creatures, their parts, colliders in all, and its time to step.
    let mut line = String::new();
    for (k, shard) in sim.shards.iter().enumerate() {
        let here: Vec<_> = sim.creatures.iter().filter(|c| c.shard == k).collect();
        line.push_str(&format!(
            " [{k}: {} creatures, {} parts, {} colliders, {:.2} ms]",
            here.len(),
            here.iter().map(|c| c.parts.len()).sum::<usize>(),
            shard.world.colliders.len(),
            sim.shard_ms.get(k).copied().unwrap_or(0.0)
        ));
    }
    println!("# physics worlds:{line}");
    // Loose stones and boulders: how many are still moving (or never settled), and how many
    // ended up under the ground.
    let (mut awake, mut buried) = (0, 0);
    for o in sim.obstacles.iter().filter(|o| o.dynamic) {
        if let Some(b) = sim.shards[o.shard].world.bodies.get(o.body) {
            awake += usize::from(!b.is_sleeping());
            let t = b.translation();
            buried += usize::from(t.y < sim.terrain.height_at(t.x, t.z) - 0.05);
        }
    }
    println!("# obstacles: {} loose, {awake} awake, {buried} under the ground", sim.obstacles.iter().filter(|o| o.dynamic).count());
    println!(
        "done: {:.0} sim-seconds in {:.1}s. deaths: starved {} killed {} old {} drowned {} thirst {} other {}",
        sim.time,
        start.elapsed().as_secs_f64(),
        s.deaths_starved,
        s.deaths_killed,
        s.deaths_old,
        s.deaths_drowned,
        s.deaths_thirst,
        s.deaths_other
    );
    #[cfg(feature = "profile")]
    if let (Some(guard), Some(path)) = (profiler, &profile_to) {
        write_profile(&guard, path);
    }
    if let Some(p) = save_to {
        match save::save(&mut sim, &p) {
            Ok(bytes) => println!("saved {} ({} bytes)", p.display(), bytes),
            Err(e) => die(&e),
        }
    }
}

fn with_set(mut params: SimParams, k: &str, v: &str) -> SimParams {
    let mut hit = false;
    params.visit(&mut |info, r| {
        if info.name != k {
            return;
        }
        hit = true;
        match r {
            ParamRef::F32(x) => *x = v.parse().unwrap_or_else(|_| die(&format!("bad {k}"))),
            ParamRef::U32(x) => *x = v.parse().unwrap_or_else(|_| die(&format!("bad {k}"))),
            ParamRef::U64(x) => *x = v.parse().unwrap_or_else(|_| die(&format!("bad {k}"))),
            ParamRef::Bool(x) => *x = v.parse().unwrap_or_else(|_| die(&format!("bad {k}"))),
        }
    });
    if !hit {
        die(&format!("no param named {k}"));
    }
    params
}

/// How the lives of one origin that ended in the last `window` seconds went (`children` a life, for
/// those born here, is what has to reach 1 for the population to do without the sky).
fn lives(sim: &Sim, grp: &str, window: f64) {
    let rows = sim.window_rows(sim.time - window);
    let get = |key: &str| rows.iter().find(|r| r.0 == grp && r.1 == key).map_or(0.0, |r| r.2);
    let (deaths, lived) = (get("deaths").max(1e-9), get("lived_min").max(1e-9));
    let here = sim.creatures.iter().filter(|c| !c.rained);
    println!(
        "@ {grp} min {:.0} arrivals {} deaths {} children {} age {:.0} travel {:.2} away {:.2} mass {:.0} starved {:.0} alive_born {} line {} steer {:.2}",
        sim.time / 60.0,
        get("arrivals"),
        get("deaths"),
        get("children"),
        lived * 60.0 / deaths,
        get("distance") / lived,
        get("eaten_away") / lived,
        get("mass") / deaths,
        get("starved") / deaths * 100.0,
        here.clone().count(),
        here.map(|c| c.lineage).max().unwrap_or(0),
        sim.creatures.iter().map(|c| c.genome.traits.steer).sum::<f32>() / sim.creatures.len().max(1) as f32,
    );
}

/// The world boiled down to a few numbers, for telling whether two builds make the same world of
/// the same save: they match to the bit or they don't.
fn fingerprint(sim: &mut Sim) -> String {
    let mix = |h: u64, x: u64| (h ^ x).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(23);
    let of = |v: &[f32]| v.iter().fold(0xcbf2_9ce4_8422_2325, |h, x| mix(h, x.to_bits() as u64));
    sim.sync_brains();
    let (mut bodies, mut minds) = (0xcbf2_9ce4_8422_2325u64, 0xcbf2_9ce4_8422_2325u64);
    for c in &sim.creatures {
        bodies = mix(mix(mix(bodies, c.id), c.energy.to_bits() as u64), c.health.to_bits() as u64);
        for p in &c.parts {
            let t = sim.shards[c.shard].world.bodies[p.body].translation();
            bodies = [t.x, t.y, t.z].iter().fold(bodies, |h, x| mix(h, x.to_bits() as u64));
        }
        minds = [&c.brain.hidden, &c.brain.plastic, &c.brain.outputs].iter().fold(minds, |h, v| mix(h, of(v.as_slice())));
    }
    let pool = sim.pool.entries.iter().fold(0xcbf2_9ce4_8422_2325, |h, e| {
        let w = e.genome.brain.w_out.0.iter().fold(h, |h, x| mix(h, x.to_bits() as u64));
        mix(mix(w, e.score.to_bits() as u64), e.generation as u64)
    });
    let t = &sim.terrain;
    format!(
        "tick {}, {} creatures {bodies:016x}, brains {minds:016x}, pool {pool:016x}, heights {:016x}, eroded {:016x}, water {:016x}, moisture {:016x}, wear {:016x}, next random {:016x}",
        sim.tick,
        sim.creatures.len(),
        of(&t.heights),
        of(&t.eroded),
        of(&t.water),
        of(&t.moisture),
        of(&t.wear),
        sim.rng.clone().next_u64()
    )
}

/// Where the sampled time went: by kind of thread, then the functions most often on the CPU
/// (themselves, and with what they call), over all threads and over the physics threads alone.
#[cfg(feature = "profile")]
fn write_profile(guard: &pprof::ProfilerGuard, path: &std::path::Path) {
    use std::collections::HashMap;
    use std::fmt::Write;
    let report = guard.report().build().unwrap_or_else(|e| die(&format!("profiler: {e}")));
    // Thread names without their number ("evolve-physics-3" -> "evolve-physics").
    let kind = |name: &str| name.trim_end_matches(|c: char| c.is_ascii_digit() || c == '-').to_string();
    let mut threads: HashMap<String, isize> = HashMap::new();
    let mut own: [HashMap<String, isize>; 2] = Default::default();
    let mut within: [HashMap<String, isize>; 2] = Default::default();
    let mut total = [0isize; 2];
    for (frames, &n) in &report.data {
        let k = kind(&frames.thread_name);
        *threads.entry(k.clone()).or_default() += n;
        let names: Vec<String> = frames.frames.iter().flatten().map(|s| s.name()).collect();
        for (i, on) in [true, k == "evolve-physics"].into_iter().enumerate() {
            if !on {
                continue;
            }
            total[i] += n;
            if let Some(leaf) = names.first() {
                *own[i].entry(leaf.clone()).or_default() += n;
            }
            let mut seen = std::collections::HashSet::new();
            for f in &names {
                if seen.insert(f.as_str()) {
                    *within[i].entry(f.clone()).or_default() += n;
                }
            }
        }
    }
    let mut o = String::new();
    let top = |m: &HashMap<String, isize>, all: isize, n: usize| {
        let mut v: Vec<(&String, &isize)> = m.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        v.into_iter()
            .take(n)
            .map(|(f, &c)| format!("{:5.1}%  {}\n", c as f64 * 100.0 / all.max(1) as f64, f.chars().take(160).collect::<String>()))
            .collect::<String>()
    };
    let all: isize = threads.values().sum();
    let _ = writeln!(o, "{all} samples. By thread:\n{}", top(&threads, all, 20));
    for (i, label) in ["all threads", "the physics threads"].iter().enumerate() {
        let _ = writeln!(o, "Own time, {label}:\n{}", top(&own[i], total[i], 40));
        let _ = writeln!(o, "Including what they call, {label}:\n{}", top(&within[i], total[i], 60));
    }
    std::fs::write(path, o).unwrap_or_else(|e| die(&format!("write {}: {e}", path.display())));
    println!("profile written to {}", path.display());
}

/// Runs the world through the real `Runner` at maximum speed with `n` background worlds, for
/// `wall` seconds of real time, reporting every `report` seconds: how hard the hardware works.
fn run_islands(mut sim: Sim, n: u32, wall: f64, report: f64, save_to: Option<PathBuf>, mcp: Option<u16>) {
    let mut p = sim.params.clone();
    p.parallel_worlds = n;
    sim.set_params(p);
    println!("# brains: {}; {} background worlds", sim.brain_backend, n);
    let runner = evolve_sim::Runner::start(sim);
    runner.send(evolve_sim::Control::Speed(0.0));
    if let Some(port) = mcp {
        match evolve_sim::mcp::serve(port, runner.sender(), None) {
            Ok(port) => println!("# MCP server at http://127.0.0.1:{port}/mcp"),
            Err(e) => println!("# no MCP server on port {port} ({e})"),
        }
    }
    let start = Instant::now();
    let mut cpu_last = (Instant::now(), evolve_sim::process_cpu_seconds().unwrap_or(0.0));
    while start.elapsed().as_secs_f64() < wall {
        std::thread::sleep(std::time::Duration::from_secs_f64(report.min(wall)));
        let snap = runner.snapshot();
        let cpu_now = evolve_sim::process_cpu_seconds().unwrap_or(0.0);
        let cpu = (cpu_now - cpu_last.1) / cpu_last.0.elapsed().as_secs_f64() * 100.0;
        cpu_last = (Instant::now(), cpu_now);
        let gpu = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"])
            .output()
            .ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default();
        println!(
            "t={:>4.0}s  process cpu {:>5.0}%  nvidia-smi gpu [{}]  brain price x{:.3}",
            start.elapsed().as_secs_f64(),
            cpu,
            gpu,
            snap.brain_price
        );
        for w in &snap.worlds {
            println!(
                "   world {:>2}: sim {:>6.0}s  pop {:>3}  maxG {:>3}  neurons {:>7.1}  {:>5.0} steps/s  brain gpu busy {:>3.0}%",
                w.index, w.time, w.population, w.max_generation, w.mean_neurons, w.steps_per_sec, w.gpu_busy * 100.0
            );
        }
    }
    if let Some(p) = save_to {
        // Saving happens on the runner's thread, ahead of the quit that dropping it sends.
        let modified = |p: &PathBuf| std::fs::metadata(p).and_then(|m| m.modified()).ok();
        let before = modified(&p);
        runner.send(evolve_sim::Control::Save(p.clone()));
        drop(runner);
        match std::fs::metadata(&p) {
            Ok(m) if modified(&p) != before => println!("saved {} ({} bytes)", p.display(), m.len()),
            _ => die(&format!("couldn't save {}", p.display())),
        }
    }
}

fn die(msg: &str) -> ! {
    eprintln!("evolve-headless: {msg}");
    std::process::exit(2)
}

/// How the loose ground stands: how much earth has been moved, and how many neighbouring points
/// of it are steeper than earth should hold (`slump_angle`) by over a millimeter, and by how much.
fn slopes(sim: &Sim) -> String {
    let (t, p) = (&sim.terrain, &sim.params);
    let (n, lim) = (t.res, p.slump_angle.to_radians().tan() * t.cell());
    let (mut loose, mut steep, mut over, mut worst) = (0usize, 0usize, 0.0f64, 0.0f32);
    let moved: f64 = (0..n * n).map(|k| t.disturbance(k).abs() as f64).sum::<f64>() * (t.cell() * t.cell()) as f64;
    for i in 0..n {
        for j in 0..n {
            let k = i * n + j;
            for k2 in [(j + 1 < n).then(|| k + 1), (i + 1 < n).then(|| k + n)].into_iter().flatten() {
                let (hi, lo) = if t.heights[k] > t.heights[k2] { (k, k2) } else { (k2, k) };
                // What `Terrain::slump` would still have slide here.
                let free = t.disturbance(hi).max(0.0) + (-t.disturbance(lo)).max(0.0);
                loose += usize::from(free > 0.01);
                let fall = ((t.heights[hi] - t.heights[lo] - lim) * 0.5)
                    .min(free)
                    .min(t.disturbance(hi) + p.dig_depth)
                    .min(p.pile_height - t.disturbance(lo));
                if fall > 1e-3 {
                    steep += 1;
                    over += fall as f64;
                    worst = worst.max(fall);
                }
            }
        }
    }
    format!("{moved:.0} m3 dug or piled, {loose} loose slopes, {steep} still to slide ({:.3} m on average, {worst:.3} m at most)", over / steep.max(1) as f64)
}
