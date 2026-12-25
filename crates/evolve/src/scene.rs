//! The terrain: the ground drawn as square chunks of the heightfield, each at a level of detail
//! for its distance from the camera, with ponds and streams painted on it by the shader, from a
//! buffer it samples smoothly per pixel and from the network streams.rs keeps, and a second surface
//! over deep water. The sky, sun, ocean and weather live in their own modules.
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
use crate::streams::{Net, NetBuffer, Ponds, Streams};
use crate::upload::{self, Piece, Uploads, let_go};
use crate::water::{Heights, WaterSystems};
use crate::{Shown, Snap};

/// Fallback clear color before the sky has drawn.
pub const SKY: Color = Color::srgb(0.62, 0.75, 0.88);

pub struct ScenePlugin;

#[derive(Component)]
pub struct TerrainMesh;

/// The coarsest stride at which deep streams have surfaces of their own (`Net::surfaces`): farther
/// off nobody sees that they stand over their beds.
const STREAM_STRIDE: usize = 8;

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
/// Heights show from a step of this many to the meter: ground that crept less than 5 mm isn't sent
/// or rebuilt (erosion wears every stream bed by less than that every update, which kept every chunk
/// with a stream in it building all the time).
const HEIGHT_STEPS: f32 = 200.0;
/// So do the depths of ponds, and how wet the ground is.
const DEPTH_STEPS: f32 = 400.0;
const WET_STEPS: f32 = 64.0;
/// Unchanged points sent along rather than starting another write (see `upload::WRITE_COST`).
const GAP: usize = upload::WRITE_COST / 4;

/// Beaches, rock, grass, sea floor and cloud shadows, all from world position in the shader, so
/// changing the water level needs no rebuild.
#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub struct TerrainExt {
    #[storage(100, read_only, buffer)]
    env: Buffer,
    /// The depth of ponds and soil moisture at every grid point (see `pack_surface`), which the
    /// shader interpolates smoothly per pixel: interpolated per vertex across triangles, banks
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
    /// The ground (heights, dug earth, trampling) or the surface of its water changed since it was
    /// last asked of the builder.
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
    /// The ponds of the newer copy, and another network of streams with its words that changed.
    ponds: Arc<Ponds>,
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
    net: Arc<Net>,
    ponds: Arc<Ponds>,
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
                    let lake = lake_mesh(&a.terrain, &a.net, &a.ponds, a.at, a.stride);
                    let vertices = vertices(a.at, a.stride);
                    // Dropped here, not after the answer is out: this may be the last to hold it.
                    drop((a.terrain, a.net, a.ponds));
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
    (mut streams, mut net_buffer): (ResMut<Streams>, ResMut<NetBuffer>),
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
    if let Some((ponds, net)) = state.finish_scan() {
        streams.ponds = ponds;
        if let Some((net, changed)) = net {
            let bytes = streams.show(net, &changed, env.time, &net_buffer, &queue);
            crate::tally(|t| t.ground_bytes += bytes);
        }
    }
    let now = time.elapsed_secs_f64();
    let level = snap.0.params.water_level;
    let news = !state.built_from.as_ref().is_some_and(|b| Arc::ptr_eq(b, t));
    // (Another network waits till the last one has settled, though no newer terrain comes.)
    let settled = streams.settled(env.time);
    if state.new_world(t, snap.0.world_epoch) {
        *streams = Streams::of(t, level);
        *net_buffer = streams.buffer(&device, &queue);
        state.start_over(&mut commands, t, &streams.ponds, &device, &queue, &heights);
        state.epoch = snap.0.world_epoch;
        state.dress(&gpu, &ripples.0, &net_buffer.0, &mut materials);
    } else if (news || settled && streams.net.outdated(t, level))
        && state.scan.is_none()
        && state.sent()
        && (shown.0 || now - *taken_in > HIDDEN_EVERY)
    {
        *taken_in = now;
        state.look_for_changes(t, level, (streams.net.clone(), streams.ponds.clone()), settled);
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
        state.ask_for_chunks(t, &streams, cam.translation());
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
    /// thread of its own; in the ponds too, and in the streams if those shown have `settled`.
    fn look_for_changes(&mut self, t: &Arc<Terrain>, water_level: f32, (net, was): (Arc<Net>, Arc<Ponds>), settled: bool) {
        let Some(old) = self.built_from.take() else {
            return;
        };
        let squares: Vec<Square> = self.chunks.iter().map(|c| c.at).collect();
        let (tx, rx) = channel();
        let newer = t.clone();
        std::thread::spawn(move || {
            let ponds = if was.of(&newer, water_level) { was.clone() } else { Arc::new(Ponds::new(&newer, water_level)) };
            let mut found = scan(&old, &newer, (&was, ponds), &squares);
            if settled && net.outdated(&newer, water_level) {
                let mut next = Net::new(&newer, water_level, Some(&net));
                let changed = next.changed(&net);
                // Streams deep enough to have surfaces, higher or lower or elsewhere now.
                for (low, high) in next.rebuilt(&net) {
                    for (at, chunk) in squares.iter().zip(&mut found.chunks) {
                        let (a, b) = corners(&newer, *at);
                        chunk.1 |= low.cmple(b).all() && high.cmpge(a).all();
                    }
                }
                found.net = Some((Arc::new(next), changed));
            }
            drop((old, newer, net, was));
            let _ = tx.send(found);
        });
        self.scan = Some((t.clone(), Mutex::new(rx)));
    }

    /// Takes in what a scan found, once it's done: marks the chunks that changed, and queues the
    /// water and heights that did. The chunks now stand for the newer copy. Returns its ponds, and
    /// the streams if they're others now.
    #[allow(clippy::type_complexity)]
    fn finish_scan(&mut self) -> Option<(Arc<Ponds>, Option<(Arc<Net>, Vec<Piece>)>)> {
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
        Some((scan.ponds, scan.net))
    }

    /// A new world: a fresh set of chunks, and its water, wetness and heights sent whole.
    fn start_over(
        &mut self,
        commands: &mut Commands,
        t: &Arc<Terrain>,
        ponds: &Ponds,
        device: &RenderDevice,
        queue: &RenderQueue,
        heights: &Res<Heights>,
    ) {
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
            (0..t.res * t.res).into_par_iter().map(|k| pack_surface(t, ponds, k)).collect()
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
    fn ask_for_chunks(&mut self, t: &Arc<Terrain>, streams: &Streams, eye: Vec3) {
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
            let (net, ponds) = (streams.net.clone(), streams.ponds.clone());
            let ask = Ask { set: self.set, chunk: c, at: ch.at, terrain: t.clone(), net, ponds, stride, ground, tint: self.lod_tint };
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

/// The rows of a grid `n` a side that its points `a` up to `b` fall in, each with its first column
/// among them and the one past its last.
fn rows(n: usize, a: usize, b: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    (a / n..b.div_ceil(n)).map(move |i| (i, a.max(i * n) - i * n, b.min((i + 1) * n) - i * n))
}

/// What changed between two copies of the same world (see `Scan`), whose ponds were and are `ponds`.
fn scan(old: &Terrain, t: &Terrain, ponds: (&Ponds, Arc<Ponds>), squares: &[Square]) -> Scan {
    let started = std::time::Instant::now();
    let now = ponds.1;
    let ponds = (ponds.0, &*now);
    let ground = unshared([(&old.heights, &t.heights), (&old.eroded, &t.eroded), (&old.wear, &t.wear)]);
    let wetness = unshared([(&old.moisture, &t.moisture)]);
    let heights = unshared([(&old.heights, &t.heights)]);
    let n = t.res * t.res;
    // All of it if a layer has just appeared (an older save's first hydrology).
    let grown = old.moisture.len() != t.moisture.len();
    let surface_runs = if grown {
        vec![(0, n)]
    } else {
        let same = |a, b| !differ(&wetness, a, b) && !rows(t.res, a, b).any(|(i, j0, j1)| ponds_differ(&heights, ponds, t.res, i, j0, j1));
        upload::changed_runs(n, GAP, same, |k| surface_changed(old, t, ponds, k))
    };
    let height_runs = upload::changed_runs(n, GAP, |a, b| !differ(&heights, a, b), |k| stepped(old.heights[k], t.heights[k], HEIGHT_STEPS));
    Scan {
        chunks: squares.iter().map(|&r| chunk_changes(old, t, (&ground, &heights), ponds, r)).collect(),
        surface: upload::pieces(&surface_runs, |k| pack_surface(t, ponds.1, k)),
        heights: upload::pieces(&height_runs, |k| t.heights[k].to_bits()),
        ponds: now,
        net: None,
        took: started.elapsed().as_secs_f32() * 1000.0,
    }
}

/// Whether the depth of any pond may have changed at the points of row `i` from column `a` up to
/// `b`: its water, or its bed.
fn ponds_differ(heights: &Pairs, (was, now): (&Ponds, &Ponds), res: usize, i: usize, a: usize, b: usize) -> bool {
    now.differ(was, i, a, b) || now.any(i, a, b) && differ(heights, i * res + a, i * res + b)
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

/// Whether the depth of a pond, or how far its bank rises over it, or the soil's wetness changed
/// visibly at a point (wetness drifts a little everywhere; a coarse step of it is what shows).
fn surface_changed(old: &Terrain, t: &Terrain, (was, now): (&Ponds, &Ponds), k: usize) -> bool {
    let (i, j) = (k / t.res, k % t.res);
    let wet = |t: &Terrain| t.moisture.get(k).copied().unwrap_or(0.0);
    stepped(was.depth(old, i, j), now.depth(t, i, j), DEPTH_STEPS) || stepped(wet(old), wet(t), WET_STEPS)
}

/// Whether a chunk's ground (heights or look) and the ponds in it changed between two copies of
/// the same world, whose `layers` (all that shapes the ground, and the heights alone) differ. Its
/// points and the ring around them, whose heights shape its normals.
fn chunk_changes(old: &Terrain, t: &Terrain, layers: (&Pairs, &Pairs), ponds: (&Ponds, &Ponds), Square { i0, j0, ni, nj }: Square) -> (bool, bool) {
    let n = t.res;
    let (i_lo, i_hi) = (i0.saturating_sub(1), (i0 + ni + 1).min(n - 1));
    let (j_lo, j_hi) = (j0.saturating_sub(1), (j0 + nj + 1).min(n - 1));
    let deep = |p: &Ponds, t: &Terrain, i, j| p.depth(t, i, j).max(0.0);
    let (mut ground, mut lake) = (false, false);
    for i in i_lo..=i_hi {
        let (a, b) = (i * n + j_lo, i * n + j_hi + 1);
        ground = ground || differ(layers.0, a, b) && (a..b).any(|k| ground_changed(old, t, k));
        lake = lake
            || ponds_differ(layers.1, ponds, n, i, j_lo, j_hi + 1)
                && (j_lo..=j_hi).any(|j| stepped(deep(ponds.0, old, i, j), deep(ponds.1, t, i, j), HEIGHT_STEPS));
        if ground && lake {
            break;
        }
    }
    (ground, lake)
}

/// The depth of a pond (below 0 on its bank, see `Ponds::depth`) and soil moisture at one grid
/// point as two half floats in a u32, the layout the shader unpacks with `unpack2x16float`.
fn pack_surface(t: &Terrain, ponds: &Ponds, k: usize) -> u32 {
    let w = half::f16::from_f32(ponds.depth(t, k / t.res, k % t.res)).to_bits() as u32;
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

/// A chunk's corners on the map, low and high.
fn corners(t: &Terrain, c: Square) -> (Vec2, Vec2) {
    let ((x0, z0), (x1, z1)) = (grid_point_xz(t, c.i0, c.j0), grid_point_xz(t, c.i0 + c.ni, c.j0 + c.nj));
    (Vec2::new(x0, z0), Vec2::new(x1, z1))
}

/// The surfaces of a chunk's water that stand over the ground, None if there are none. Ponds and
/// lakes lie level, on the chunk's grid at `stride`, in the cells with a corner under water; where
/// the bank rises out of them the ground hides the rest. Their UV is (depth, -1). Deep streams are
/// strips along the way they run (`Net::surfaces`), UV (0, -2).
fn lake_mesh(t: &Terrain, net: &Net, ponds: &Ponds, c: Square, stride: usize) -> Option<Mesh> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let rows = lines(c.i0, c.ni, stride);
    let cols = lines(c.j0, c.nj, stride);
    let dry = -1.0;
    let depths: Vec<Vec<f32>> = rows
        .iter()
        .map(|&i| if ponds.any(i, c.j0, c.j0 + c.nj + 1) { cols.iter().map(|&j| ponds.depth(t, i, j)).collect() } else { vec![dry; cols.len()] })
        .collect();
    let mut made = vec![u32::MAX; rows.len() * cols.len()];
    for a in 0..rows.len() - 1 {
        for b in 0..cols.len() - 1 {
            let cell = [(a, b), (a, b + 1), (a + 1, b), (a + 1, b + 1)];
            if cell.iter().all(|&(a, b)| depths[a][b] <= 0.0) {
                continue;
            }
            let [p00, p01, p10, p11] = cell.map(|(a, b)| {
                let at = &mut made[a * cols.len() + b];
                if *at == u32::MAX {
                    *at = positions.len() as u32;
                    let (i, j) = (rows[a], cols[b]);
                    let (x, z) = grid_point_xz(t, i, j);
                    let ground = t.heights[i * t.res + j];
                    positions.push([x, ponds.level_at(i, j).unwrap_or(ground - 0.3), z]);
                    normals.push([0.0, 1.0, 0.0]);
                    uvs.push([depths[a][b].max(0.0), -1.0]);
                }
                *at
            });
            indices.extend_from_slice(&[p00, p10, p01, p10, p11, p01]);
        }
    }
    if stride <= STREAM_STRIDE {
        let (low, high) = corners(t, c);
        net.surfaces(t, low, high, |points, across| {
            let first = positions.len() as u32;
            for p in points {
                positions.push(*p);
                normals.push(normal(t, p[0], p[2], t.cell().max(0.4)));
                uvs.push([0.0, -2.0]);
            }
            for row in 0..points.len() / across - 1 {
                for k in 0..across - 1 {
                    let a = first + (row * across + k) as u32;
                    let next = a + across as u32;
                    indices.extend_from_slice(&[a, a + 1, next, next, a + 1, next + 1]);
                }
            }
        });
    }
    if indices.is_empty() {
        return None;
    }
    let count = positions.len();
    Some(
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, vec![[0.0f32; 4]; count])
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
            .with_inserted_indices(Indices::U32(indices)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use evolve_sim::SimParams;
    use evolve_sim::hydro::{self, Runs};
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
        t.ensure_layers();
        let k = (0..t.heights.len()).find(|&k| t.heights[k] > SEA + 1.0 && k % 65 > 2).expect("land");
        t.moisture[k] = 0.8;
        t.runs = pond(&t, k, 1, 0.37);
        let v = pack_surface(&t, &Ponds::new(&t, SEA), k);
        let w = half::f16::from_bits((v & 0xffff) as u16).to_f32();
        let m = half::f16::from_bits((v >> 16) as u16).to_f32();
        assert!((w - 0.37).abs() < 1e-3 && (m - 0.8).abs() < 1e-3);
        // Far from it there's none, and on its bank how far that rises over the water.
        let depths: Vec<f32> = (0..65 * 65).map(|k| Ponds::new(&t, SEA).depth(&t, k / 65, k % 65)).collect();
        assert_eq!(depths[65 * 64], crate::streams::DRY);
        assert!(depths.iter().any(|&d| d < 0.0 && d > crate::streams::DRY));
    }

    /// The sea's level in these tests.
    const SEA: f32 = 5.0;

    /// Water `deep` m deep at the point of the coarse grid nearest to point `k` of the ground, and
    /// standing over whatever lies lower than that within `reach` points of it; no streams.
    fn pond(t: &Terrain, k: usize, reach: isize, deep: f32) -> Option<Arc<Runs>> {
        let res = hydro::grid_res(t);
        let step = t.size / (res - 1) as f32;
        let ground = |i: usize, j: usize| t.height_at(j as f32 * step - t.half(), i as f32 * step - t.half());
        let near = |v: usize| ((v as f32 * t.cell() / step).round() as usize).min(res - 1);
        let (ci, cj) = (near(k / t.res), near(k % t.res));
        let top = ground(ci, cj) + deep;
        let mut level = t.runs.as_ref().map_or_else(|| vec![f32::MIN; res * res], |r| r.level.clone());
        for i in ci.saturating_add_signed(-reach)..(ci + reach as usize + 1).min(res) {
            for j in cj.saturating_add_signed(-reach)..(cj + reach as usize + 1).min(res) {
                let h = ground(i, j);
                level[i * res + j] = if h < top && h > SEA { top } else { f32::MIN };
            }
        }
        let count = res * res;
        Some(Arc::new(Runs { res, receiver: vec![hydro::NONE; count], order: (0..count as u32).collect(), flow: vec![0.0; count], rain: 0.0, level }))
    }

    /// What a second does to a big world's ground (see `hydro::spread_back`): every pond a little
    /// deeper or shallower, every stream's bed worn by a hair, a stripe of rows wetter and their
    /// trampling faded, and here and there a creature digging or treading. `k` picks which second.
    fn a_second_later(was: &Terrain, k: usize) -> Terrain {
        let mut t = was.clone();
        t.ensure_layers();
        let n = t.res;
        let land: Vec<usize> = (0..n * n).step_by(n * n / 997).filter(|&at| t.heights[at] > SEA + 0.5).step_by(7).collect();
        for &at in &land {
            t.runs = pond(&t, at, 4, 0.4 + 0.02 * ((k % 5) as f32 - 2.0));
        }
        for i in 0..n {
            for stream in 0..n / 125 {
                let j = (stream * 125 + 30 + ((i as f32 * 0.02 + stream as f32).sin() * 25.0) as usize) % n;
                for at in i * n + j..(i * n + j + 8).min(n * n) {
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
        let ponds = Ponds::new(t, SEA);
        [(0..t.res * t.res).map(|k| pack_surface(t, &ponds, k)).collect(), t.heights.iter().map(|h| h.to_bits()).collect()]
    }

    /// A frame's share of what waits, written to buffers that stand in for the GPU's.
    fn send(up: [&mut Uploads; 2], gpu: &mut [Vec<u32>; 2], share: usize) {
        for (up, buffer) in up.into_iter().zip(gpu) {
            up.send(share, |at, b| bytemuck::cast_slice_mut::<u32, u8>(buffer)[at as usize..at as usize + b.len()].copy_from_slice(b));
        }
    }

    /// No point of the buffers is a visible step from the terrain.
    fn assert_current([surface, heights]: &[Vec<u32>; 2], t: &Terrain) {
        let ponds = Ponds::new(t, SEA);
        assert!(ponds.any(0, 0, t.res) || (0..t.res).any(|i| ponds.any(i, 0, t.res)), "no ponds to go by");
        for at in 0..t.res * t.res {
            let [w, m] = [surface[at] as u16, (surface[at] >> 16) as u16].map(|b| half::f16::from_bits(b).to_f32());
            let deep = ponds.depth(t, at / t.res, at % t.res);
            assert!((w - deep).abs() < 2.0 / DEPTH_STEPS + 1e-3, "water at {at}: {w}, really {deep}");
            assert!((m - t.moisture[at]).abs() < 1.0 / WET_STEPS + 1e-3, "wetness at {at}: {m}, really {}", t.moisture[at]);
            let h = f32::from_bits(heights[at]);
            assert!((h - t.heights[at]).abs() < 2.0 / HEIGHT_STEPS, "height at {at}: {h}, really {}", t.heights[at]);
        }
    }

    /// The buffers sent piece by piece, second after second, are never a visible step from what
    /// writing them whole would leave, and a layer that has just appeared is sent whole.
    #[test]
    fn what_a_scan_sends_keeps_the_buffers_current() {
        let mut t = terrain(600, 220.0);
        t.moisture = Vec::new().into();
        let squares = squares(&t);
        let mut gpu = whole(&t);
        for k in 0..30 {
            let next = a_second_later(&t, k);
            let found = scan(&t, &next, (&Ponds::new(&t, SEA), Arc::new(Ponds::new(&next, SEA))), &squares);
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
        let mut ponds = Arc::new(Ponds::new(&latest, SEA));
        let (mut copies, mut scans, mut frame) = (0, 0, 0);
        loop {
            if copies < 25 && frame % 2 == 0 {
                latest = Arc::new(a_second_later(&latest, copies));
                copies += 1;
            }
            if let Some((newer, _)) = state.finish_scan() {
                ponds = newer;
            }
            let current = state.built_from.as_ref().is_some_and(|b| Arc::ptr_eq(b, &latest));
            if current && state.sent() && copies == 25 {
                break;
            }
            if !current && state.scan.is_none() && state.sent() {
                state.look_for_changes(&latest, SEA, (Arc::default(), ponds.clone()), false);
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
            let found = scan(&was, t, (&Ponds::new(&was, SEA), Arc::new(Ponds::new(t, SEA))), &squares).chunks;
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
        // A pond, and one that's hardly any deeper than it was.
        let mut t = was.clone();
        let dry = was.heights[spot(300, 300)] <= SEA;
        assert!(!dry, "the spot isn't on land");
        t.runs = pond(&t, spot(300, 300), 1, 0.4);
        assert_eq!(marks(&t), vec![(2 * side + 2, false, true)]);
        let ponds = |t: &Terrain| Ponds::new(t, SEA);
        let mut later = t.clone();
        later.runs = pond(&t, spot(300, 300), 1, 0.4005);
        let found = scan(&t, &later, (&ponds(&t), Arc::new(ponds(&later))), &squares);
        assert!(found.chunks.iter().filter(|c| c.0 || c.1).count() <= 1);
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
        let k = (0..600 * 600).find(|&k| k % 600 > 40 && k % 600 < 200 && t.heights[k] > SEA + 0.5).expect("land");
        t.runs = pond(&t, k, 6, 0.5);
        let t = Arc::new(t);
        let (net, ponds) = (Arc::new(Net::new(&t, SEA, None)), Arc::new(Ponds::new(&t, SEA)));
        let b = Builder::start();
        let chunks = layout(t.res);
        for (chunk, stride, ground) in [(0, 1, true), (1, 4, true), (1, 4, false)] {
            let at = chunks[chunk].at;
            b.ask.send(Ask { set: 7, chunk, at, terrain: t.clone(), net: net.clone(), ponds: ponds.clone(), stride, ground, tint: false }).unwrap();
            let got = b.built.lock().unwrap().recv().unwrap();
            assert_eq!((got.set, got.chunk, got.stride), (7, chunk, stride));
            let count = |m: Option<&Mesh>| m.map(|m| m.count_vertices());
            assert_eq!(count(got.ground.as_ref()), ground.then(|| ground_mesh(&t, at, stride, false).count_vertices()));
            assert_eq!(count(got.lake.as_ref()), count(lake_mesh(&t, &net, &ponds, at, stride).as_ref()));
        }
        let lakes: Vec<Mesh> = chunks.iter().filter_map(|c| lake_mesh(&t, &net, &ponds, c.at, 1)).collect();
        assert!(!lakes.is_empty(), "no pond in any chunk");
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
            let before = Ponds::new(&was, SEA);
            let s = Instant::now();
            let t = Arc::new(a_second_later(&was, k));
            println!("-- a second on (made in {:.0} ms)", ms(s));
            let s = Instant::now();
            let now = Arc::new(Ponds::new(&t, SEA));
            println!("its ponds: {:.1} ms", ms(s));
            let net = Net::new(&t, SEA, None);
            let s = Instant::now();
            let next = Net::new(&t, SEA, Some(&net));
            println!("its streams: {:.1} ms, {} words to send", ms(s), next.changed(&net).iter().map(|p| p.values.len()).sum::<usize>());
            let found = scan(&was, &t, (&before, now.clone()), &squares);
            let size = |p: &[Piece]| p.iter().map(|p| p.values.len() * 4).sum::<usize>() as f32 / 1e6;
            let changed = |f: fn(&Terrain, &Terrain, usize) -> bool| (0..t.res * t.res).filter(|&k| f(&was, &t, k)).count();
            println!(
                "scan thread: {:.0} ms; water and wetness {:.1} MB in {} pieces ({} points changed), heights {:.1} MB in {} ({} changed); {} of {} chunks' ground, {} lakes",
                found.took,
                size(&found.surface),
                found.surface.len(),
                (0..t.res * t.res).filter(|&k| surface_changed(&was, &t, (&before, &now), k)).count(),
                size(&found.heights),
                found.heights.len(),
                changed(|a, b, k| stepped(a.heights[k], b.heights[k], HEIGHT_STEPS)),
                found.chunks.iter().filter(|c| c.0).count(),
                found.chunks.len(),
                found.chunks.iter().filter(|c| c.1).count(),
            );
            let s = Instant::now();
            for at in squares.iter().take(400).step_by(20) {
                std::hint::black_box((ground_mesh(&t, *at, 1, false), lake_mesh(&t, &net, &now, *at, 1)));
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
