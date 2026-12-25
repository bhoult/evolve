//! The terrain: the ground drawn as square chunks of the heightfield, each at a level of detail
//! for its distance from the camera, with the water on it painted from a buffer the shader
//! samples smoothly per pixel, and a second surface over deep water. The sky, sun, ocean and
//! weather live in their own modules.
//!
//! A terrain can be millions of points a side's square (25 million at 5000 a side), and a new copy
//! of it comes several times a second (once, at that size), so nothing here walks the grid on the
//! main thread: what changed is found, and packed for the GPU, on a thread of its own (`scan`);
//! it's sent a little each frame (upload.rs); and only the chunks that changed are rebuilt, nearest
//! first, on another thread (`Builder`). Old copies are dropped off the main thread too.

use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::{Arc, Mutex};

use bevy::asset::RenderAssetUsages;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin};
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, Buffer, BufferInitDescriptor, BufferUsages};
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::shader::ShaderRef;
use evolve_sim::terrain::{Layer, Terrain};

use crate::camera::MainCamera;
use crate::env::{Env, EnvGpu, GraphicsSettings, shader};
use crate::streams::{Net, Streams};
use crate::upload::{self, Piece, Uploads, let_go};
use crate::water::{Heights, WaterSystems};
use crate::{Shown, Snap};

/// Fallback clear color before the sky has drawn.
pub const SKY: Color = Color::srgb(0.62, 0.75, 0.88);

pub struct ScenePlugin;

#[derive(Component)]
pub struct TerrainMesh;

/// Water deeper than this gets a surface of its own (the lake mesh) above the ground; shallower
/// water is painted on the ground.
const SURFACE_DEPTH: f32 = 0.1;

/// Cells along each side of a terrain chunk.
const CHUNK: usize = 128;
/// The coarsest a distant chunk gets: every this many grid points.
const MAX_STRIDE: usize = 16;
/// Terrains up to this many points a side are drawn at full detail everywhere: a few hundred
/// thousand vertices cost nothing, and every close-up keeps exactly the physics surface.
const LOD_FROM: usize = 513;
/// A chunk is drawn coarser while one of its cells, at that stride, spans less than this much of
/// the view (its width over its distance, in radians; a pixel is about 0.0005).
const LOD_ANGLE: f32 = 0.012;
/// Vertices asked of the builder and not back yet, at most: what a frame may have to take in and
/// send to the GPU at once (four chunks at full detail, some 4 MB).
const ASKED: usize = 70_000;
/// Heights and depths show from a step of this many to the meter: ground that crept less than 5 mm
/// isn't sent or rebuilt (erosion wears every stream bed by less than that every update, which kept
/// every chunk with a stream in it building all the time).
const HEIGHT_STEPS: f32 = 200.0;
/// Unchanged points sent along rather than starting another write (see `upload::WRITE_COST`).
const GAP: usize = upload::WRITE_COST / 4;

/// Beaches, rock, grass, sea floor and cloud shadows, all from world position in the shader, so
/// changing the water level needs no rebuild.
#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub struct TerrainExt {
    #[storage(100, read_only, buffer)]
    env: Buffer,
    /// Water depth and soil moisture at every grid point (see `pack_surface`), which the shader
    /// interpolates smoothly per pixel: interpolated per vertex across triangles, stream banks
    /// zigzagged with the triangulation.
    #[storage(101, read_only, buffer)]
    surface: Buffer,
    /// Where creatures stir the water (splash.rs), for ripples on lakes, ponds and streams.
    #[storage(102, read_only, buffer)]
    ripples: Buffer,
    /// Where streams run, and which water the sea's waves get to (streams.rs).
    #[storage(103, read_only, buffer)]
    streams: Buffer,
}

impl MaterialExtension for TerrainExt {
    fn fragment_shader() -> ShaderRef {
        shader("terrain.wgsl")
    }

    // Used only when the scene is drawn deferred (ray-traced lighting, see raytracing.rs).
    fn deferred_fragment_shader() -> ShaderRef {
        shader("terrain.wgsl")
    }
}

pub type TerrainMaterial = ExtendedMaterial<StandardMaterial, TerrainExt>;

/// A chunk's place on the grid: its first row and column, and how many cells it spans each way.
#[derive(Clone, Copy)]
struct Square {
    i0: usize,
    j0: usize,
    ni: usize,
    nj: usize,
}

/// A square of the terrain, drawn as one mesh (and another over its deep water, if it has any).
struct Chunk {
    at: Square,
    /// The stride its ground mesh was built at, 0 before it has been.
    stride: usize,
    /// The ground (heights, dug earth, trampling) or the deep water changed since it was last
    /// asked of the builder.
    stale: bool,
    lake_stale: bool,
    /// The builder is at it.
    asked: bool,
    ground: Option<(Entity, Handle<Mesh>)>,
    lake: Option<(Entity, Handle<Mesh>)>,
}

#[derive(Resource, Default)]
struct TerrainState {
    /// The terrain the chunks and buffers stand for, once what's queued has been sent. Compared by
    /// identity, not version number: every freshly generated world starts at version 1. A scan
    /// takes it along, and drops it.
    built_from: Option<Arc<Terrain>>,
    epoch: u64,
    /// Goes up with every new set of chunks, so meshes asked for the last one are known.
    set: u64,
    chunks: Vec<Chunk>,
    material: Option<Handle<TerrainMaterial>>,
    /// Ground drawn tinted by its detail level (see `GraphicsSettings::lod_tint`).
    lod_tint: bool,
    /// The surface of deep water: the same material, blended, drawing its own branch.
    lake_material: Option<Handle<TerrainMaterial>>,
    surface: Option<Buffer>,
    /// What's still to be sent of the water and wetness, and of the heights (`water::Heights`).
    surface_uploads: Uploads,
    height_uploads: Uploads,
    /// A comparison of `built_from` with a newer copy of the same world, running on a thread of
    /// its own: the newer copy, and where the answer comes back.
    scan: Option<(Arc<Terrain>, Mutex<Receiver<Scan>>)>,
    builder: Option<Builder>,
}

/// What changed between two copies of the same world: per chunk whether its ground and its deep
/// water did, and the runs of water and wetness, and of heights, to send.
struct Scan {
    chunks: Vec<(bool, bool)>,
    surface: Vec<Piece>,
    heights: Vec<Piece>,
    /// Another network of streams, and its words that changed.
    net: Option<(Arc<Net>, Vec<Piece>)>,
    /// How long finding it took, ms.
    took: f32,
}

/// Builds chunk meshes on a thread of its own, in the order they're asked for.
struct Builder {
    ask: Sender<Ask>,
    built: Mutex<Receiver<Built>>,
    /// Vertices asked for and not back yet.
    asked: usize,
}

/// A chunk to build: number `chunk` of set `set`, from `terrain`, at `stride`; its ground too, or
/// only its deep water.
struct Ask {
    set: u64,
    chunk: usize,
    at: Square,
    terrain: Arc<Terrain>,
    stride: usize,
    ground: bool,
    tint: bool,
}

struct Built {
    set: u64,
    chunk: usize,
    stride: usize,
    /// None if only the deep water was asked for.
    ground: Option<Mesh>,
    lake: Option<Mesh>,
    vertices: usize,
}

impl Builder {
    fn start() -> Self {
        let (ask, asked) = channel::<Ask>();
        let (tx, built) = channel();
        std::thread::Builder::new()
            .name("evolve-ground".into())
            .spawn(move || {
                for a in asked {
                    let mesh = a.ground.then(|| ground_mesh(&a.terrain, a.at, a.stride, a.tint));
                    // The deep water's surface sits on the ground, so it's rebuilt with it.
                    let lake = lake_mesh(&a.terrain, a.at, a.stride);
                    let vertices = vertices(a.at, a.stride);
                    // Dropped here, not after the answer is out: this may be the last to hold it.
                    drop(a.terrain);
                    if tx.send(Built { set: a.set, chunk: a.chunk, stride: a.stride, ground: mesh, lake, vertices }).is_err() {
                        break;
                    }
                }
            })
            .expect("a thread for the ground");
        Self { ask, built: Mutex::new(built), asked: 0 }
    }
}

/// How many vertices a chunk's ground has at a stride (about: skirts aside).
fn vertices(at: Square, stride: usize) -> usize {
    (at.ni / stride + 2) * (at.nj / stride + 2)
}

impl Plugin for ScenePlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(MaterialPlugin::<TerrainMaterial>::default())
            .init_resource::<TerrainState>()
            // After the heights buffer has been made anew for a terrain of another size.
            .add_systems(Update, update_terrain.after(WaterSystems));
    }
}

/// How often a window nobody sees takes in the ground, s: a picture asked for over MCP shows it
/// then, and coming back to the window shows no long-gone landscape.
const HIDDEN_EVERY: f64 = 10.0;

#[allow(clippy::too_many_arguments)]
fn update_terrain(
    mut commands: Commands,
    snap: Res<Snap>,
    gpu: Res<EnvGpu>,
    (heights, ripples): (Res<Heights>, Res<crate::water::RippleBuffer>),
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    settings: Res<GraphicsSettings>,
    (time, shown, env): (Res<Time<Real>>, Res<Shown>, Res<Env>),
    mut streams: ResMut<Streams>,
    mut state: ResMut<TerrainState>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<TerrainMaterial>>,
    camera: Query<&GlobalTransform, With<MainCamera>>,
    mut taken_in: Local<f64>,
) {
    let _cost = crate::FrameCost::start("update_terrain");
    let t = &snap.0.terrain;
    if t.res < 3 {
        return;
    }
    let state = &mut *state;
    if let Some((net, changed)) = state.finish_scan() {
        let bytes = streams.show(net, &changed, env.time, &queue);
        crate::tally(|t| t.ground_bytes += bytes);
    }
    let now = time.elapsed_secs_f64();
    let level = snap.0.params.water_level;
    let news = !state.built_from.as_ref().is_some_and(|b| Arc::ptr_eq(b, t));
    // (Another network waits till the last one has settled, though no newer terrain comes.)
    let settled = streams.settled(env.time);
    if state.new_world(t, snap.0.world_epoch) {
        streams.start_over(Net::new(t, level, None), &device, &queue);
        state.start_over(&mut commands, t, &device, &queue, &heights);
        state.epoch = snap.0.world_epoch;
        state.dress(&gpu, &ripples.0, &streams.buffer, &mut materials);
    } else if (news || settled && streams.net.outdated(t, level))
        && state.scan.is_none()
        && state.sent()
        && (shown.0 || now - *taken_in > HIDDEN_EVERY)
    {
        *taken_in = now;
        state.look_for_changes(t, level, streams.net.clone(), settled);
    }
    if let Some(surface) = &state.surface
        && !state.sent()
    {
        let _cost = crate::FrameCost::start("sending the ground");
        let share = upload::share(time.delta_secs());
        let mut bytes = 0;
        let mut send = |to: &Buffer, at: u64, b: &[u8]| {
            queue.write_buffer(to, at, b);
            bytes += b.len();
        };
        let left = state.surface_uploads.send(share, |at, b| send(surface, at, b));
        state.height_uploads.send(left, |at, b| send(&heights.buffer, at, b));
        crate::tally(|t| t.ground_bytes += bytes);
    }
    if state.lod_tint != settings.lod_tint {
        state.lod_tint = settings.lod_tint;
        for c in &mut state.chunks {
            c.stale = true;
        }
    }
    state.take_built(&mut commands, &mut meshes);
    if let Some(cam) = camera.iter().next() {
        state.ask_for_chunks(t, cam.translation());
    }
}

impl TerrainState {
    /// Whether everything found so far has gone to the GPU. No newer copy is looked at before
    /// then, or a world that changes faster than it's sent would queue up without end.
    fn sent(&self) -> bool {
        self.surface_uploads.is_empty() && self.height_uploads.is_empty()
    }

    /// Whether `t` isn't a newer copy of the world the chunks were built from.
    fn new_world(&self, t: &Terrain, epoch: u64) -> bool {
        let last = self.built_from.as_ref().or(self.scan.as_ref().map(|s| &s.0));
        !last.is_some_and(|o| o.res == t.res && o.size == t.size && self.epoch == epoch && same_ground(o, t))
    }

    /// Looks for what changed since `built_from` (which goes along, to be dropped there), on a
    /// thread of its own; in the streams too, `net` being those shown, if they've `settled`.
    fn look_for_changes(&mut self, t: &Arc<Terrain>, water_level: f32, net: Arc<Net>, settled: bool) {
        let Some(old) = self.built_from.take() else {
            return;
        };
        let squares: Vec<Square> = self.chunks.iter().map(|c| c.at).collect();
        let (tx, rx) = channel();
        let newer = t.clone();
        std::thread::spawn(move || {
            let mut found = scan(&old, &newer, &squares);
            if settled && net.outdated(&newer, water_level) {
                let next = Net::new(&newer, water_level, Some(&net));
                let changed = next.changed(&net);
                found.net = Some((Arc::new(next), changed));
            }
            drop((old, newer, net));
            let _ = tx.send(found);
        });
        self.scan = Some((t.clone(), Mutex::new(rx)));
    }

    /// Takes in what a scan found, once it's done: marks the chunks that changed, and queues the
    /// water and heights that did. The chunks now stand for the newer copy. Returns the streams, if
    /// they're others now.
    fn finish_scan(&mut self) -> Option<(Arc<Net>, Vec<Piece>)> {
        let (newer, rx) = self.scan.as_ref()?;
        let scan = match rx.lock().map_or(Err(TryRecvError::Disconnected), |rx| rx.try_recv()) {
            Ok(scan) => scan,
            Err(TryRecvError::Empty) => return None,
            // It panicked (which is on stderr), and took the older copy with it: start over.
            Err(TryRecvError::Disconnected) => {
                self.scan = None;
                return None;
            }
        };
        self.built_from = Some(newer.clone());
        for (c, &(ground, lake)) in self.chunks.iter_mut().zip(&scan.chunks) {
            c.stale |= ground;
            c.lake_stale |= lake;
        }
        crate::tally(|t| {
            t.scans += 1;
            t.scan_ms += scan.took;
            t.chunks_changed += scan.chunks.iter().filter(|c| c.0 || c.1).count();
        });
        self.surface_uploads.queue(scan.surface);
        self.height_uploads.queue(scan.heights);
        self.scan = None;
        scan.net
    }

    /// A new world: a fresh set of chunks, and its water, wetness and heights sent whole.
    fn start_over(&mut self, commands: &mut Commands, t: &Arc<Terrain>, device: &RenderDevice, queue: &RenderQueue, heights: &Res<Heights>) {
        let_go((self.built_from.replace(t.clone()), self.scan.take()));
        for c in self.chunks.drain(..) {
            for (e, _) in c.ground.into_iter().chain(c.lake) {
                commands.entity(e).despawn();
            }
        }
        self.chunks = layout(t.res);
        self.set += 1;
        self.surface_uploads.clear();
        self.height_uploads.clear();
        let packed: Vec<u32> = {
            use rayon::prelude::*;
            (0..t.res * t.res).into_par_iter().map(|k| pack_surface(t, k)).collect()
        };
        let bytes: &[u8] = bytemuck::cast_slice(&packed);
        match &self.surface {
            Some(b) if b.size() == bytes.len() as u64 => queue.write_buffer(b, 0, bytes),
            // A new size: a new buffer, which the materials have to be told about (`dress`).
            _ => {
                self.surface = Some(device.create_buffer_with_data(&BufferInitDescriptor {
                    label: Some("evolve terrain surface"),
                    contents: bytes,
                    usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                }));
            }
        }
        // A buffer made this frame was made from this terrain.
        if !heights.is_changed() && heights.buffer.size() == (t.heights.len() * 4) as u64 {
            queue.write_buffer(&heights.buffer, 0, bytemuck::cast_slice(&t.heights));
        }
    }

    /// Makes the materials, or hands them the buffers of water and streams if they're others.
    fn dress(&mut self, gpu: &EnvGpu, ripples: &Buffer, streams: &Buffer, materials: &mut Assets<TerrainMaterial>) {
        let surface = self.surface.clone().expect("made with the first terrain");
        for h in self.material.iter().chain(&self.lake_material) {
            if materials.get(h).is_some_and(|m| m.extension.surface.id() != surface.id() || m.extension.streams.id() != streams.id())
                && let Some(m) = materials.get_mut(h)
            {
                m.extension.surface = surface.clone();
                m.extension.streams = streams.clone();
            }
        }
        let ext = || TerrainExt { env: gpu.buffer.clone(), surface: surface.clone(), ripples: ripples.clone(), streams: streams.clone() };
        if self.material.is_none() {
            self.material = Some(materials.add(ExtendedMaterial {
                base: StandardMaterial {
                    base_color: Color::WHITE,
                    perceptual_roughness: 0.9,
                    reflectance: 0.3,
                    ..default()
                },
                extension: ext(),
            }));
        }
        if self.lake_material.is_none() {
            self.lake_material = Some(materials.add(ExtendedMaterial {
                base: StandardMaterial {
                    base_color: Color::WHITE,
                    alpha_mode: AlphaMode::Blend,
                    ..default()
                },
                extension: ext(),
            }));
        }
    }

    /// Asks for the chunks that changed or want another level of detail, nearest first, as far as
    /// `ASKED` goes.
    fn ask_for_chunks(&mut self, t: &Arc<Terrain>, eye: Vec3) {
        let builder = self.builder.get_or_insert_with(Builder::start);
        if builder.asked >= ASKED {
            return;
        }
        let lod = t.res > LOD_FROM;
        let cell = t.cell();
        let mut todo: Vec<(f32, usize, usize)> = self
            .chunks
            .iter()
            .enumerate()
            .filter(|(_, ch)| !ch.asked)
            .filter_map(|(c, ch)| {
                let distance = chunk_distance(t, ch.at, eye);
                let want = if lod { stride_for(cell, distance, ch.stride) } else { 1 };
                (ch.stride != want || ch.stale || ch.lake_stale).then_some((distance, c, want))
            })
            .collect();
        todo.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, c, stride) in todo {
            let ch = &mut self.chunks[c];
            let vertices = vertices(ch.at, stride);
            if builder.asked > 0 && builder.asked + vertices > ASKED {
                break;
            }
            let ground = ch.stride != stride || ch.stale;
            let ask = Ask { set: self.set, chunk: c, at: ch.at, terrain: t.clone(), stride, ground, tint: self.lod_tint };
            if builder.ask.send(ask).is_err() {
                self.builder_gone();
                return;
            }
            builder.asked += vertices;
            (ch.asked, ch.stale, ch.lake_stale) = (true, false, false);
        }
    }

    /// Takes in the meshes the builder has finished.
    fn take_built(&mut self, commands: &mut Commands, meshes: &mut Assets<Mesh>) {
        let Some(builder) = &mut self.builder else {
            return;
        };
        let (mut done, mut gone) = (Vec::new(), false);
        if let Ok(rx) = builder.built.lock() {
            loop {
                match rx.try_recv() {
                    Ok(b) => done.push(b),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        gone = true;
                        break;
                    }
                }
            }
        }
        let (Some(material), Some(lake_material)) = (&self.material, &self.lake_material) else {
            return;
        };
        for b in done {
            builder.asked = builder.asked.saturating_sub(b.vertices);
            // One asked for a world that's gone.
            if b.set != self.set {
                continue;
            }
            crate::tally(|t| t.chunks_built += 1);
            let ch = &mut self.chunks[b.chunk];
            ch.asked = false;
            if let Some(mesh) = b.ground {
                ch.stride = b.stride;
                match &ch.ground {
                    Some((_, h)) => {
                        let _ = meshes.insert(h, mesh);
                    }
                    None => {
                        let h = meshes.add(mesh);
                        let e = commands.spawn((Mesh3d(h.clone()), MeshMaterial3d(material.clone()), Transform::default(), TerrainMesh)).id();
                        ch.ground = Some((e, h));
                    }
                }
            }
            match (b.lake, &ch.lake) {
                (Some(mesh), Some((_, h))) => {
                    let _ = meshes.insert(h, mesh);
                }
                (Some(mesh), None) => {
                    let h = meshes.add(mesh);
                    let e = commands
                        .spawn((
                            Mesh3d(h.clone()),
                            MeshMaterial3d(lake_material.clone()),
                            Transform::default(),
                            TerrainMesh,
                            bevy::light::NotShadowCaster,
                        ))
                        .id();
                    ch.lake = Some((e, h));
                }
                (None, Some((e, _))) => {
                    commands.entity(*e).despawn();
                    ch.lake = None;
                }
                (None, None) => {}
            }
        }
        if gone {
            self.builder_gone();
        }
    }

    /// The thread that builds has ended (it panicked, which is on stderr): another is started for the
    /// next chunk, and what this one had been asked for is wanted again.
    fn builder_gone(&mut self) {
        self.builder = None;
        for c in self.chunks.iter_mut().filter(|c| c.asked) {
            (c.asked, c.stale, c.lake_stale) = (false, true, true);
        }
    }
}

/// The layers of two copies of a terrain that they don't share: the only ones that can differ.
type Pairs<'a> = Vec<(&'a [f32], &'a [f32])>;

fn unshared<'a, const N: usize>(layers: [(&'a Layer, &'a Layer); N]) -> Pairs<'a> {
    layers.into_iter().filter(|(a, b)| !a.same(b)).map(|(a, b)| (&a[..], &b[..])).collect()
}

/// Whether any of the layers differs at all from point `a` up to `b`. Compared as whole numbers,
/// which goes many at a time: nearly every point of a big terrain is as it was.
fn differ(layers: &Pairs, a: usize, b: usize) -> bool {
    fn bits(l: &[f32], a: usize, b: usize) -> Option<&[u32]> {
        l.get(a..b).map(bytemuck::cast_slice)
    }
    layers.iter().any(|&(old, new)| bits(old, a, b) != bits(new, a, b))
}

/// What changed between two copies of the same world (see `Scan`).
fn scan(old: &Terrain, t: &Terrain, squares: &[Square]) -> Scan {
    let started = std::time::Instant::now();
    let ground = unshared([(&old.heights, &t.heights), (&old.eroded, &t.eroded), (&old.wear, &t.wear)]);
    let water = unshared([(&old.water, &t.water)]);
    let surface = unshared([(&old.water, &t.water), (&old.moisture, &t.moisture)]);
    let heights = unshared([(&old.heights, &t.heights)]);
    let n = t.res * t.res;
    // All of it if a layer has just appeared (an older save's first hydrology).
    let grown = old.water.len() != t.water.len() || old.moisture.len() != t.moisture.len();
    let surface_runs = if grown {
        vec![(0, n)]
    } else {
        upload::changed_runs(n, GAP, |a, b| !differ(&surface, a, b), |k| surface_changed(old, t, k))
    };
    let height_runs = upload::changed_runs(n, GAP, |a, b| !differ(&heights, a, b), |k| stepped(old.heights[k], t.heights[k], HEIGHT_STEPS));
    Scan {
        chunks: squares.iter().map(|&r| chunk_changes(old, t, (&ground, &water), r)).collect(),
        surface: upload::pieces(&surface_runs, |k| pack_surface(t, k)),
        heights: upload::pieces(&height_runs, |k| t.heights[k].to_bits()),
        net: None,
        took: started.elapsed().as_secs_f32() * 1000.0,
    }
}

/// Whether two copies of a terrain on the same grid are the same world, judged from a few
/// thousand points of the ground as the world made it. A regenerated terrain differs nearly
/// everywhere; land raised by hand, split by an earthquake or fallen from the sky is a patch of it,
/// which the scan finds (taken for another world, the whole ground vanished for some frames).
fn same_ground(a: &Terrain, b: &Terrain) -> bool {
    let n = a.ground.len().min(b.ground.len());
    if a.ground.len() != b.ground.len() {
        return false;
    }
    if a.ground.same(&b.ground) && a.fertility.same(&b.fertility) {
        return true;
    }
    let step = (n / 4096).max(1);
    let (mut looked, mut apart) = (0, 0);
    for k in (0..n).step_by(step) {
        looked += 1;
        apart += (a.ground[k] != b.ground[k] || a.fertility[k] != b.fertility[k]) as usize;
    }
    apart * 4 < looked
}

/// The chunks covering a grid of `res` points a side, row by row.
fn layout(res: usize) -> Vec<Chunk> {
    let cells = res - 1;
    let starts: Vec<(usize, usize)> = (0..cells).step_by(CHUNK).map(|a| (a, CHUNK.min(cells - a))).collect();
    let mut chunks = Vec::with_capacity(starts.len() * starts.len());
    for &(i0, ni) in &starts {
        for &(j0, nj) in &starts {
            chunks.push(Chunk {
                at: Square { i0, j0, ni, nj },
                stride: 0,
                stale: true,
                lake_stale: true,
                asked: false,
                ground: None,
                lake: None,
            });
        }
    }
    chunks
}

/// Whether a value went from one step of `steps` to the unit to another.
fn stepped(a: f32, b: f32, steps: f32) -> bool {
    a != b && (a * steps) as i32 != (b * steps) as i32
}

/// Whether a grid point's ground visibly changed between two copies of the same world: its
/// height, the earth dug or piled there (which only moves with the height or with erosion), or
/// how trampled it looks (trampling fades a little everywhere every update, so only a visible
/// step counts). Cheap comparisons first: this runs over every point of a big terrain.
fn ground_changed(old: &Terrain, t: &Terrain, k: usize) -> bool {
    let layer = |l: &[f32], k: usize| l.get(k).copied().unwrap_or(0.0);
    stepped(old.heights[k], t.heights[k], HEIGHT_STEPS)
        || stepped(layer(&old.eroded, k), layer(&t.eroded, k), HEIGHT_STEPS)
        || layer(&old.wear, k) != layer(&t.wear, k) && stepped(old.worn(k), t.worn(k), 64.0)
}

/// Whether a point's water visibly changed where it's deep enough to have a surface of its own
/// (or nearly): what the lake mesh shows.
fn lake_changed(old: &Terrain, t: &Terrain, k: usize) -> bool {
    let depth = |t: &Terrain| t.water.get(k).copied().filter(|&w| w > SURFACE_DEPTH * 0.5).unwrap_or(0.0);
    stepped(depth(old), depth(t), 200.0)
}

/// Whether a point's water or wetness visibly changed on the ground (wetness drifts a little
/// everywhere; a coarse step of it is what shows).
fn surface_changed(old: &Terrain, t: &Terrain, k: usize) -> bool {
    let layer = |l: &[f32]| l.get(k).copied().unwrap_or(0.0);
    stepped(layer(&old.water), layer(&t.water), 400.0) || stepped(layer(&old.moisture), layer(&t.moisture), 64.0)
}

/// Whether a chunk's ground (heights or look) and its deep water changed between two copies of
/// the same world, whose `layers` of either differ. Its points and the ring around them, whose
/// heights shape its normals.
fn chunk_changes(old: &Terrain, t: &Terrain, layers: (&Pairs, &Pairs), Square { i0, j0, ni, nj }: Square) -> (bool, bool) {
    let n = t.res;
    let (i_lo, i_hi) = (i0.saturating_sub(1), (i0 + ni + 1).min(n - 1));
    let (j_lo, j_hi) = (j0.saturating_sub(1), (j0 + nj + 1).min(n - 1));
    let (mut ground, mut lake) = (false, false);
    for i in i_lo..=i_hi {
        let (a, b) = (i * n + j_lo, i * n + j_hi + 1);
        ground = ground || differ(layers.0, a, b) && (a..b).any(|k| ground_changed(old, t, k));
        lake = lake || differ(layers.1, a, b) && (a..b).any(|k| lake_changed(old, t, k));
        if ground && lake {
            break;
        }
    }
    (ground, lake)
}

/// Water depth and soil moisture of one grid point as two half floats in a u32, the layout the
/// shader unpacks with `unpack2x16float`.
fn pack_surface(t: &Terrain, k: usize) -> u32 {
    let w = half::f16::from_f32(t.water.get(k).copied().unwrap_or(0.0)).to_bits() as u32;
    let m = half::f16::from_f32(t.moisture.get(k).copied().unwrap_or(0.0)).to_bits() as u32;
    w | (m << 16)
}

/// The stride a chunk at `distance` should be drawn at, sticking with `current` near the
/// thresholds so a chunk on the boundary doesn't flip back and forth as the camera drifts.
fn stride_for(cell: f32, distance: f32, current: usize) -> usize {
    let pick = |angle: f32| {
        let mut s = 1;
        while s * 2 <= MAX_STRIDE && cell * (s * 2) as f32 / distance.max(1e-3) < angle {
            s *= 2;
        }
        s
    };
    let (fine, coarse) = (pick(LOD_ANGLE * 0.8), pick(LOD_ANGLE * 1.25));
    if current >= fine && current <= coarse { current } else { pick(LOD_ANGLE) }
}

/// How far the camera is from a chunk's square (in the plane, and in height from its middle).
fn chunk_distance(t: &Terrain, c: Square, eye: Vec3) -> f32 {
    let (x0, z0) = grid_point_xz(t, c.i0, c.j0);
    let (x1, z1) = grid_point_xz(t, c.i0 + c.ni, c.j0 + c.nj);
    let dx = (x0 - eye.x).max(eye.x - x1).max(0.0);
    let dz = (z0 - eye.z).max(eye.z - z1).max(0.0);
    let mid = t.heights[(c.i0 + c.ni / 2) * t.res + c.j0 + c.nj / 2];
    Vec3::new(dx, eye.y - mid, dz).length()
}

/// The grid lines a chunk is drawn along at `stride`: every `stride`-th from its first, and its
/// last whether or not the stride lands on it (so neighbouring chunks share their edges).
fn lines(start: usize, cells: usize, stride: usize) -> Vec<usize> {
    let mut v: Vec<usize> = (start..start + cells).step_by(stride).collect();
    v.push(start + cells);
    v
}

/// Where grid point (i, j) sits on the ground plane.
fn grid_point_xz(t: &Terrain, i: usize, j: usize) -> (f32, f32) {
    let n = (t.res - 1) as f32;
    ((j as f32 / n - 0.5) * t.size, (i as f32 / n - 0.5) * t.size)
}

/// The ground's normal at a spot, from heights `e` m either side: a cell either side at full
/// detail, wider for a coarser stride so distant chunks don't shimmer with detail they can't show.
fn normal(t: &Terrain, x: f32, z: f32, e: f32) -> [f32; 3] {
    let dx = t.height_at(x + e, z) - t.height_at(x - e, z);
    let dz = t.height_at(x, z + e) - t.height_at(x, z - e);
    Vec3::new(-dx, 2.0 * e, -dz).normalize().to_array()
}

/// Fertility in red, moved earth in green, blue set where it was dug rather than piled, and
/// how trampled the ground is in alpha.
fn vertex_color(t: &Terrain, k: usize) -> [f32; 4] {
    let d = t.disturbance(k);
    [t.fertility[k], (d.abs() / 0.6).min(1.0), if d < 0.0 { 1.0 } else { 0.0 }, t.worn(k)]
}

/// How far a chunk's skirt must hang below its edges to cover the gap to a neighbour drawn at
/// another detail level: the most its edges' heights stray from the straight lines between the
/// points the coarsest stride keeps, and a little more.
fn skirt_depth(t: &Terrain, c: Square) -> f32 {
    let n = t.res;
    let h = |i: usize, j: usize| t.heights[i * n + j];
    let mut most = 0.0f32;
    let mut edge = |len: usize, at: &dyn Fn(usize) -> f32| {
        let keep = lines(0, len, MAX_STRIDE);
        for w in keep.windows(2) {
            let (a, b) = (w[0], w[1]);
            let (ha, hb) = (at(a), at(b));
            for k in a..=b {
                let f = (k - a) as f32 / (b - a).max(1) as f32;
                most = most.max((at(k) - (ha + (hb - ha) * f)).abs());
            }
        }
    };
    edge(c.nj, &|k| h(c.i0, c.j0 + k));
    edge(c.nj, &|k| h(c.i0 + c.ni, c.j0 + k));
    edge(c.ni, &|k| h(c.i0 + k, c.j0));
    edge(c.ni, &|k| h(c.i0 + k, c.j0 + c.nj));
    most + 0.05 + t.cell() * 0.5
}

/// A chunk's ground mesh at `stride`, triangulated exactly like the physics heightfield
/// (diagonal from (x0, z1) to (x1, z0)), so at full detail it is the physics surface. A skirt
/// hangs down from its edges (both faces drawn) to hide the cracks where a neighbour drawn at
/// another stride has its edge vertices elsewhere. With `tint`, its detail level goes in UV x for
/// the shader to tint (debugging).
fn ground_mesh(t: &Terrain, c: Square, stride: usize, tint: bool) -> Mesh {
    let n = t.res;
    let rows = lines(c.i0, c.ni, stride);
    let cols = lines(c.j0, c.nj, stride);
    let (nr, nc) = (rows.len(), cols.len());
    let e = t.cell() * 0.5 * stride as f32;
    let mut positions = Vec::with_capacity(nr * nc + 2 * (nr + nc));
    let mut normals = Vec::with_capacity(positions.capacity());
    let mut colors = Vec::with_capacity(positions.capacity());
    for &i in &rows {
        for &j in &cols {
            let k = i * n + j;
            let (x, z) = grid_point_xz(t, i, j);
            positions.push([x, t.heights[k], z]);
            normals.push(normal(t, x, z, e));
            colors.push(vertex_color(t, k));
        }
    }
    let idx = |a: usize, b: usize| (a * nc + b) as u32;
    let mut indices = Vec::with_capacity((nr - 1) * (nc - 1) * 6 + 24 * (nr + nc));
    for a in 0..nr - 1 {
        for b in 0..nc - 1 {
            indices.extend_from_slice(&[idx(a, b), idx(a + 1, b), idx(a, b + 1)]);
            indices.extend_from_slice(&[idx(a + 1, b), idx(a + 1, b + 1), idx(a, b + 1)]);
        }
    }
    // The skirt, only where a neighbour may be drawn at another stride (large terrains).
    if n > LOD_FROM {
        let depth = skirt_depth(t, c);
        let edges: [Vec<u32>; 4] = [
            (0..nc).map(|b| idx(0, b)).collect(),
            (0..nc).map(|b| idx(nr - 1, b)).collect(),
            (0..nr).map(|a| idx(a, 0)).collect(),
            (0..nr).map(|a| idx(a, nc - 1)).collect(),
        ];
        for edge in edges {
            let first = positions.len() as u32;
            for &v in &edge {
                let [x, y, z] = positions[v as usize];
                positions.push([x, y - depth, z]);
                normals.push(normals[v as usize]);
                colors.push(colors[v as usize]);
            }
            for w in 0..edge.len() - 1 {
                let (t0, t1, b0, b1) = (edge[w], edge[w + 1], first + w as u32, first + w as u32 + 1);
                indices.extend_from_slice(&[t0, t1, b0, t1, b1, b0, t0, b0, t1, t1, b0, b1]);
            }
        }
    }
    let count = positions.len();
    let mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
        .with_inserted_indices(Indices::U32(indices));
    if tint {
        mesh.with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, vec![[stride.trailing_zeros() as f32, 0.0f32]; count])
    } else {
        mesh
    }
}

/// The surface of a chunk's water deeper than `SURFACE_DEPTH`, on its grid at `stride`: the
/// ground plus the water there, or tucked just under the ground where there's none (so it meets
/// the bank in between). Its UV is (depth, -1), the -1 telling the shader it's a water surface.
/// Lakes and ponds lie level; deep streams follow their bed. None if the chunk has no deep water.
fn lake_mesh(t: &Terrain, c: Square, stride: usize) -> Option<Mesh> {
    let n = t.res;
    let water = |k: usize| t.water.get(k).copied().unwrap_or(0.0);
    let (i_lo, i_hi) = (c.i0.saturating_sub(1), (c.i0 + c.ni + 1).min(n - 1));
    let (j_lo, j_hi) = (c.j0.saturating_sub(1), (c.j0 + c.nj + 1).min(n - 1));
    let any = (i_lo..=i_hi).any(|i| (j_lo..=j_hi).any(|j| water(i * n + j) > SURFACE_DEPTH));
    if !any {
        return None;
    }
    let surface = |k: usize| (water(k) > SURFACE_DEPTH).then(|| t.heights[k] + water(k));
    let rows = lines(c.i0, c.ni, stride);
    let cols = lines(c.j0, c.nj, stride);
    let (nr, nc) = (rows.len(), cols.len());
    let mut positions = Vec::with_capacity(nr * nc);
    let mut normals = Vec::with_capacity(nr * nc);
    let mut uvs = Vec::with_capacity(nr * nc);
    let e = t.cell() * 0.5 * stride as f32;
    for &i in &rows {
        for &j in &cols {
            let k = i * n + j;
            let (x, z) = grid_point_xz(t, i, j);
            let w = water(k);
            let pooled = t.pooled.get(k).copied().unwrap_or(0.0);
            let deep = w > SURFACE_DEPTH;
            // Next to water, a dry point whose ground rises above it keeps the water's level, so
            // the surface meets the bank where the bank crosses it (the ground hides the rest)
            // instead of slanting up the bank in a bright sliver. Elsewhere it sits under the
            // ground. (Neighbours at full detail, whatever the stride.)
            let height = if deep {
                t.heights[k] + w
            } else {
                let mut level = f32::MIN;
                for ii in i.saturating_sub(1)..(i + 2).min(n) {
                    for jj in j.saturating_sub(1)..(j + 2).min(n) {
                        if let Some(l) = surface(ii * n + jj) {
                            level = level.max(l);
                        }
                    }
                }
                if level > f32::MIN && t.heights[k] >= level { level } else { t.heights[k] - 0.3 }
            };
            positions.push([x, height, z]);
            normals.push(if pooled >= w - 1e-3 { [0.0, 1.0, 0.0] } else { normal(t, x, z, e) });
            uvs.push([if deep { w } else { 0.0 }, -1.0]);
        }
    }
    let idx = |a: usize, b: usize| (a * nc + b) as u32;
    let mut indices = Vec::with_capacity((nr - 1) * (nc - 1) * 6);
    for a in 0..nr - 1 {
        for b in 0..nc - 1 {
            indices.extend_from_slice(&[idx(a, b), idx(a + 1, b), idx(a, b + 1)]);
            indices.extend_from_slice(&[idx(a + 1, b), idx(a + 1, b + 1), idx(a, b + 1)]);
        }
    }
    Some(
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, vec![[0.0f32; 4]; nr * nc])
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
            .with_inserted_indices(Indices::U32(indices)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use evolve_sim::SimParams;
    use std::time::Instant;

    fn terrain(res: u32, size: f32) -> Terrain {
        let p = SimParams { terrain_resolution: res, world_size: size, ..SimParams::default() };
        Terrain::generate(&p, 1)
    }

    /// Land raised by hand, split or fallen from the sky is the same world with a patch changed;
    /// a regenerated one isn't.
    #[test]
    fn a_landfall_is_no_new_world() {
        for (res, size) in [(177, 220.0), (1201, 600.0)] {
            let t = terrain(res, size);
            let mut fell = t.clone();
            fell.lift(3.0, -5.0, 15.0, true, |d, _| 3.0 * (1.0 - d / 15.0).max(0.0));
            assert!(fell.ground[..] != t.ground[..]);
            assert!(same_ground(&t, &fell) && same_ground(&t, &t.clone()));
            let p = SimParams { terrain_resolution: res, world_size: size, seed: 99, ..SimParams::default() };
            assert!(!same_ground(&t, &Terrain::generate(&p, 2)));
        }
    }

    /// The chunks tile the grid exactly, and at full detail a chunk's triangles are the physics
    /// surface's: same points, same diagonal.
    #[test]
    fn chunks_tile_the_grid_and_match_the_physics_surface() {
        let t = terrain(177, 220.0);
        let chunks = layout(t.res);
        let cells: usize = chunks.iter().map(|c| c.at.ni * c.at.nj).sum();
        assert_eq!(cells, (t.res - 1) * (t.res - 1));
        let c = chunks[0].at;
        let m = ground_mesh(&t, c, 1, false);
        let Some(bevy::mesh::VertexAttributeValues::Float32x3(p)) = m.attribute(Mesh::ATTRIBUTE_POSITION) else {
            panic!("positions")
        };
        let Some(Indices::U32(ix)) = m.indices() else { panic!("indices") };
        // The surface's height at the middle of each triangle is the physics surface's.
        for tri in ix.chunks(3).take(2000) {
            let v: Vec<Vec3> = tri.iter().map(|&k| Vec3::from_array(p[k as usize])).collect();
            let mid = (v[0] + v[1] + v[2]) / 3.0;
            assert!((t.height_at(mid.x, mid.z) - mid.y).abs() < 1e-3, "{mid} vs {}", t.height_at(mid.x, mid.z));
        }
        // Small terrains have no skirts.
        assert_eq!(p.len(), (c.ni + 1) * (c.nj + 1));
    }

    #[test]
    fn distant_chunks_get_coarser_and_stay_put_near_the_thresholds() {
        let cell = 0.16;
        assert_eq!(stride_for(cell, 5.0, 0), 1);
        assert_eq!(stride_for(cell, 1000.0, 0), MAX_STRIDE);
        let s = stride_for(cell, 60.0, 0);
        assert_eq!(stride_for(cell, 60.0 * 1.1, s), s, "a little farther keeps it");
        assert_eq!(stride_for(cell, 60.0 / 1.1, s), s, "a little nearer too");
    }

    #[test]
    fn packed_water_unpacks_to_what_it_was() {
        let mut t = terrain(65, 100.0);
        t.water = vec![0.0; t.res * t.res].into();
        t.moisture = vec![0.0; t.res * t.res].into();
        t.water[10] = 0.37;
        t.moisture[10] = 0.8;
        let v = pack_surface(&t, 10);
        let w = half::f16::from_bits((v & 0xffff) as u16).to_f32();
        let m = half::f16::from_bits((v >> 16) as u16).to_f32();
        assert!((w - 0.37).abs() < 1e-3 && (m - 0.8).abs() < 1e-3);
    }

    /// What a second does to a big world's ground (see `hydro::spread_back`): every stream a little
    /// deeper or shallower and its bed worn by a hair, a stripe of rows wetter and their trampling
    /// faded, and here and there a creature digging or treading. `k` picks which second.
    fn a_second_later(was: &Terrain, k: usize) -> Terrain {
        let mut t = was.clone();
        t.ensure_layers();
        let n = t.res;
        let deeper = 0.02 * ((k % 5) as f32 - 2.0);
        for i in 0..n {
            for stream in 0..n / 125 {
                let j = (stream * 125 + 30 + ((i as f32 * 0.02 + stream as f32).sin() * 25.0) as usize) % n;
                for at in i * n + j..(i * n + j + 8).min(n * n) {
                    t.water[at] = (0.1 + deeper + 0.0005 * (at % 7) as f32).max(0.0);
                    t.heights[at] -= 0.0001;
                    t.eroded[at] += 0.0001;
                }
            }
        }
        let rows = (k * 293) % n..(k * 293 % n + 293).min(n);
        for at in rows.start * n..rows.end * n {
            t.moisture[at] = (t.moisture[at] + 0.13) % 1.0;
            t.wear[at] *= 0.97;
        }
        for c in 0..300 {
            let at = (c * 7919 + k * 104_729) * 31 % (n * n - 6 * n);
            for d in 0..5 {
                t.heights[at + d * n + d] -= 0.04;
                t.wear[at + d * n] += 400.0;
            }
        }
        t
    }

    fn squares(t: &Terrain) -> Vec<Square> {
        layout(t.res).iter().map(|c| c.at).collect()
    }

    /// The two buffers as writing them whole would leave them.
    fn whole(t: &Terrain) -> [Vec<u32>; 2] {
        [(0..t.res * t.res).map(|k| pack_surface(t, k)).collect(), t.heights.iter().map(|h| h.to_bits()).collect()]
    }

    /// A frame's share of what waits, written to buffers that stand in for the GPU's.
    fn send(up: [&mut Uploads; 2], gpu: &mut [Vec<u32>; 2], share: usize) {
        for (up, buffer) in up.into_iter().zip(gpu) {
            up.send(share, |at, b| bytemuck::cast_slice_mut::<u32, u8>(buffer)[at as usize..at as usize + b.len()].copy_from_slice(b));
        }
    }

    /// No point of the buffers is a visible step from the terrain.
    fn assert_current([surface, heights]: &[Vec<u32>; 2], t: &Terrain) {
        for at in 0..t.res * t.res {
            let [w, m] = [surface[at] as u16, (surface[at] >> 16) as u16].map(|b| half::f16::from_bits(b).to_f32());
            assert!((w - t.water[at]).abs() < 1.0 / 400.0 + 1e-3, "water at {at}: {w}, really {}", t.water[at]);
            assert!((m - t.moisture[at]).abs() < 1.0 / 64.0 + 1e-3, "wetness at {at}: {m}, really {}", t.moisture[at]);
            let h = f32::from_bits(heights[at]);
            assert!((h - t.heights[at]).abs() < 2.0 / HEIGHT_STEPS, "height at {at}: {h}, really {}", t.heights[at]);
        }
    }

    /// The buffers sent piece by piece, second after second, are never a visible step from what
    /// writing them whole would leave, and a layer that has just appeared is sent whole.
    #[test]
    fn what_a_scan_sends_keeps_the_buffers_current() {
        let mut t = terrain(600, 220.0);
        t.water = Vec::new().into();
        let squares = squares(&t);
        let mut gpu = whole(&t);
        for k in 0..30 {
            let next = a_second_later(&t, k);
            let found = scan(&t, &next, &squares);
            let (mut surface, mut heights) = (Uploads::default(), Uploads::default());
            surface.queue(found.surface);
            heights.queue(found.heights);
            while !(surface.is_empty() && heights.is_empty()) {
                send([&mut surface, &mut heights], &mut gpu, 100_000);
            }
            t = next;
            if k == 0 {
                assert!(gpu[0] == whole(&t)[0], "a new layer is sent whole");
            }
            assert_current(&gpu, &t);
        }
    }

    /// Copies of the ground that come faster than they can be compared and sent: some are passed
    /// over, and what changed in them isn't lost.
    #[test]
    fn copies_passed_over_lose_nothing() {
        let mut first = terrain(600, 220.0);
        first.ensure_layers();
        let mut latest = Arc::new(first);
        let mut gpu = whole(&latest);
        let mut state = TerrainState { chunks: layout(latest.res), built_from: Some(latest.clone()), ..default() };
        let (mut copies, mut scans, mut frame) = (0, 0, 0);
        loop {
            if copies < 25 && frame % 2 == 0 {
                latest = Arc::new(a_second_later(&latest, copies));
                copies += 1;
            }
            state.finish_scan();
            let current = state.built_from.as_ref().is_some_and(|b| Arc::ptr_eq(b, &latest));
            if current && state.sent() && copies == 25 {
                break;
            }
            if !current && state.scan.is_none() && state.sent() {
                state.look_for_changes(&latest, 5.0, Arc::default(), false);
                scans += 1;
            }
            send([&mut state.surface_uploads, &mut state.height_uploads], &mut gpu, 50_000);
            std::thread::sleep(std::time::Duration::from_millis(1));
            frame += 1;
            assert!(frame < 60_000, "never caught up");
        }
        assert!(scans > 1 && scans < copies, "{scans} comparisons of {copies} copies");
        assert_current(&gpu, &latest);
    }

    /// A scan marks the chunks whose ground or lakes visibly changed, neighbours that share the
    /// spot's edge among them, and no others.
    #[test]
    fn a_scan_marks_the_chunks_that_changed() {
        let mut was = terrain(600, 220.0);
        was.ensure_layers();
        let squares = squares(&was);
        let side = (was.res - 1).div_ceil(CHUNK);
        let marks = |t: &Terrain| -> Vec<(usize, bool, bool)> {
            let found = scan(&was, t, &squares).chunks;
            found.iter().enumerate().filter(|(_, c)| c.0 || c.1).map(|(k, c)| (k, c.0, c.1)).collect()
        };
        let spot = |i: usize, j: usize| i * was.res + j;
        assert!(marks(&was.clone()).is_empty());
        // Worn by a hair: nothing to see.
        let mut t = was.clone();
        let deep = (was.heights[spot(50, 60)] * HEIGHT_STEPS).fract().abs() / HEIGHT_STEPS;
        t.heights[spot(50, 60)] -= was.heights[spot(50, 60)].signum() * deep * 0.5;
        assert!(marks(&t).is_empty());
        t.heights[spot(50, 60)] -= 0.1;
        assert_eq!(marks(&t), vec![(0, true, false)]);
        // Dug right where four chunks meet.
        let mut t = was.clone();
        t.heights[spot(CHUNK, CHUNK)] -= 0.1;
        assert_eq!(marks(&t).iter().map(|m| m.0).collect::<Vec<_>>(), vec![0, 1, side, side + 1]);
        // A pond, and a film too thin for a surface.
        let mut t = was.clone();
        t.water[spot(300, 300)] = 0.4;
        t.water[spot(10, 10)] = 0.02;
        assert_eq!(marks(&t), vec![(2 * side + 2, false, true)]);
        // Trodden bare.
        let mut t = was.clone();
        t.wear[spot(200, 50)] += 3000.0;
        assert_eq!(marks(&t), vec![(side, true, false)]);
    }

    /// The builder's thread hands back what building on this one would have made.
    #[test]
    fn the_builder_builds_the_same_meshes() {
        let mut t = terrain(600, 220.0);
        t.ensure_layers();
        t.water[70 * 600 + 200] = 0.5;
        let t = Arc::new(t);
        let b = Builder::start();
        let chunks = layout(t.res);
        for (chunk, stride, ground) in [(0, 1, true), (1, 4, true), (1, 4, false)] {
            let at = chunks[chunk].at;
            b.ask.send(Ask { set: 7, chunk, at, terrain: t.clone(), stride, ground, tint: false }).unwrap();
            let got = b.built.lock().unwrap().recv().unwrap();
            assert_eq!((got.set, got.chunk, got.stride), (7, chunk, stride));
            let count = |m: Option<&Mesh>| m.map(|m| m.count_vertices());
            assert_eq!(count(got.ground.as_ref()), ground.then(|| ground_mesh(&t, at, stride, false).count_vertices()));
            assert_eq!(count(got.lake.as_ref()), count(lake_mesh(&t, at, stride).as_ref()));
        }
    }

    /// What a second of a big world costs, step by step, on which thread:
    /// `cargo test --release -p evolve big_ground_costs -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn big_ground_costs() {
        let ms = |s: Instant| s.elapsed().as_secs_f32() * 1e3;
        let mut was = terrain(5000, 800.0);
        was.ensure_layers();
        let squares = squares(&was);
        let mut was = Arc::new(a_second_later(&was, 0));
        for k in 1..5 {
            let s = Instant::now();
            let t = Arc::new(a_second_later(&was, k));
            println!("-- a second on (made in {:.0} ms)", ms(s));
            let found = scan(&was, &t, &squares);
            let size = |p: &[Piece]| p.iter().map(|p| p.values.len() * 4).sum::<usize>() as f32 / 1e6;
            let changed = |f: fn(&Terrain, &Terrain, usize) -> bool| (0..t.res * t.res).filter(|&k| f(&was, &t, k)).count();
            println!(
                "scan thread: {:.0} ms; water and wetness {:.1} MB in {} pieces ({} points changed), heights {:.1} MB in {} ({} changed); {} of {} chunks' ground, {} lakes",
                found.took,
                size(&found.surface),
                found.surface.len(),
                changed(surface_changed),
                size(&found.heights),
                found.heights.len(),
                changed(|a, b, k| stepped(a.heights[k], b.heights[k], HEIGHT_STEPS)),
                found.chunks.iter().filter(|c| c.0).count(),
                found.chunks.len(),
                found.chunks.iter().filter(|c| c.1).count(),
            );
            let s = Instant::now();
            for at in squares.iter().take(400).step_by(20) {
                std::hint::black_box((ground_mesh(&t, *at, 1, false), lake_mesh(&t, *at, 1)));
            }
            println!("builder thread: {:.1} ms for a chunk at full detail", ms(s) / 20.0);
            let s = Instant::now();
            drop(std::mem::replace(&mut was, t));
            println!("dropping the last copy of the old ground: {:.0} ms", ms(s));
        }
    }

    /// What `RenderQueue::write_buffer` costs the thread that calls it, by the size of the writes
    /// (what `upload::WRITE_COST` and `upload::RATE` are set by). Needs a GPU, but no window.
    /// `cargo test --release -p evolve sending_costs -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn sending_costs() {
        use bevy::render::render_resource::{BufferDescriptor, PollType};
        use bevy::render::settings::{Backends, WgpuSettings};
        let gpu = bevy::tasks::block_on(bevy::render::renderer::initialize_renderer(Backends::VULKAN, None, &WgpuSettings::default()));
        let (device, queue) = (&gpu.0, &gpu.1);
        let size = 100_000_000usize;
        let buffer = device.create_buffer(&BufferDescriptor {
            label: None,
            size: size as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let data = vec![7u8; size];
        for (what, bytes, writes, frames) in [
            ("all at once", size, 1, 5),
            ("in 2 MB runs of rows", 2_000_000, 50, 5),
            ("4 MB a frame in 512 KB pieces", 512 << 10, 8, 30),
            ("1000 writes of 64 KB", 64 << 10, 1000, 5),
            ("1000 writes of 16 KB", 16 << 10, 1000, 5),
            ("1000 writes of 1 KB", 1 << 10, 1000, 5),
            ("1000 writes of 64 B", 64, 1000, 5),
        ] {
            let mut took = Vec::new();
            for _ in 0..frames {
                let s = Instant::now();
                for w in 0..writes {
                    queue.write_buffer(&buffer, (w * size / writes / 4 * 4) as u64, &data[..bytes]);
                }
                let writing = s.elapsed().as_secs_f32() * 1e3;
                queue.submit([]);
                let submitting = s.elapsed().as_secs_f32() * 1e3 - writing;
                let _ = device.poll(PollType::Wait { submission_index: None, timeout: None });
                took.push((writing, submitting, s.elapsed().as_secs_f32() * 1e3));
            }
            let text: Vec<String> = took.iter().take(6).map(|t| format!("{:.2}+{:.2} ({:.1})", t.0, t.1, t.2)).collect();
            println!("{what}: writing + submitting (until done), ms: {}", text.join(", "));
        }
    }
}
