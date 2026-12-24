//! Blades of grass on the ground near the camera, for a sense of scale up close. A square of
//! ground's worth of blades is one mesh, drawn on a grid of tiles that follows the camera; where
//! each blade stands, how tall it is, its color and its sway are worked out by the vertex shader
//! (grass.wgsl) from a small window of the terrain around the camera, so nothing here touches
//! single blades. Tiles farther away are drawn with fewer of the same blades.

use std::sync::{Arc, Weak};

use bevy::asset::RenderAssetUsages;
use bevy::camera::primitives::Aabb;
use bevy::camera::visibility::NoAutoAabb;
use bevy::light::NotShadowCaster;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin};
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, Buffer, BufferDescriptor, BufferUsages};
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::shader::ShaderRef;
use bevy::tasks::{AsyncComputeTaskPool, Task, block_on};
use evolve_sim::terrain::Terrain;

use crate::camera::MainCamera;
use crate::env::{EnvGpu, EnvSystems, GraphicsSettings, shader};
use crate::{Args, Snap};

pub struct GrassPlugin;

/// How far from the camera grass grows, m, and how close it's at its thickest. As in grass.wgsl.
const REACH: f32 = 36.0;
const FULL: f32 = 8.0;
/// Width of a tile, m.
const TILE: f32 = 8.0;
/// Tiles along a side of the grid: enough to cover the reach wherever the camera is in its tile.
const TILES: i32 = 2 * (REACH / TILE) as i32 + 3;
/// Blades to the square meter where they're thickest.
const DENSITY: f32 = 130.0;
/// The share of the blades in each of the meshes a tile can be drawn with, and how many joints
/// each blade has between its root and its tip.
const LEVELS: [(f32, usize); 5] = [(1.0, 2), (0.75, 1), (0.5, 1), (0.32, 1), (0.2, 0)];
/// Points along a side of the terrain window at most. A finer terrain is sampled every few points.
const WINDOW: usize = 256;
/// The window reaches this much past the grass, m, so it needn't move with every step.
const MARGIN: f32 = 6.0;
/// Seconds between looks at a terrain that has changed (creatures dig and trample all the time).
const REFRESH: f64 = 0.25;

#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub struct GrassExt {
    #[storage(100, read_only, buffer)]
    env: Buffer,
    /// The terrain around the camera (see `window`).
    #[storage(101, read_only, buffer)]
    ground: Buffer,
}

impl MaterialExtension for GrassExt {
    fn vertex_shader() -> ShaderRef {
        shader("grass.wgsl")
    }

    fn fragment_shader() -> ShaderRef {
        shader("grass.wgsl")
    }

    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }
}

type GrassMaterial = ExtendedMaterial<StandardMaterial, GrassExt>;

#[derive(Resource)]
struct Grass {
    /// One per entry of `LEVELS`.
    meshes: Vec<Handle<Mesh>>,
    buffer: Buffer,
    /// What the buffer holds: the terrain (only to know it by: kept, an old copy of a big one is
    /// 100s of MB) and its points a side, the spot it's centered on, and when it was filled.
    from: Option<(Weak<Terrain>, usize, Vec2, f64)>,
    window: Window,
    /// The next window, being filled off the main thread (60,000 points of a big terrain, each a
    /// trip to memory: 5 to 50 ms), for the terrain and the spot it's for.
    next: Option<(Weak<Terrain>, usize, Vec2, Task<Window>)>,
}

/// A tile's place in the grid. It covers whichever square of the world within reach falls on that
/// place, so tiles stay put as the camera moves and only those left behind are moved ahead.
#[derive(Component)]
struct Tile {
    slot: IVec2,
    square: Option<IVec2>,
    level: usize,
}

/// A square piece of the terrain, as the shader gets it.
#[derive(Default)]
pub(crate) struct Window {
    origin: Vec2,
    step: f32,
    n: usize,
    points: Vec<[u32; 2]>,
}

impl Plugin for GrassPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(MaterialPlugin::<GrassMaterial>::default())
            .add_systems(Startup, spawn_grass)
            .add_systems(Update, update_grass.after(EnvSystems));
    }
}

fn spawn_grass(
    mut commands: Commands,
    args: Res<Args>,
    device: Res<RenderDevice>,
    gpu: Res<EnvGpu>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<GrassMaterial>>,
) {
    // Ray-traced lighting draws everything opaque deferred, and its rays can't see the blades.
    if args.raytracing {
        return;
    }
    let buffer = device.create_buffer(&BufferDescriptor {
        label: Some("evolve grass ground"),
        size: (16 + WINDOW * WINDOW * 8) as u64,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let material = materials.add(ExtendedMaterial {
        base: StandardMaterial {
            perceptual_roughness: 0.95,
            reflectance: 0.3,
            cull_mode: None,
            ..default()
        },
        extension: GrassExt { env: gpu.buffer.clone(), ground: buffer.clone() },
    });
    let meshes: Vec<_> = LEVELS.iter().map(|&(share, joints)| meshes.add(blades(share, joints))).collect();
    for i in 0..TILES * TILES {
        commands.spawn((
            Mesh3d(meshes[0].clone()),
            MeshMaterial3d(material.clone()),
            Transform::default(),
            Visibility::Hidden,
            Aabb::default(),
            NoAutoAabb,
            NotShadowCaster,
            Tile { slot: IVec2::new(i % TILES, i / TILES), square: None, level: 0 },
        ));
    }
    commands.insert_resource(Grass { meshes, buffer, from: None, window: Window::default(), next: None });
}

/// Scattered numbers for the blades, the same every run.
fn rand(k: u32) -> f32 {
    let mut h = k.wrapping_mul(0x9E37_79B9) ^ 0x5BD1_E995;
    h = (h ^ (h >> 16)).wrapping_mul(0x7FEB_352D);
    h = (h ^ (h >> 15)).wrapping_mul(0x846C_A68B);
    (h ^ (h >> 16)) as f32 / u32::MAX as f32
}

/// The first `share` of a tile's blades. A blade's place depends only on its number, so a tile
/// drawn with fewer is the same tile without its last blades. See grass.wgsl for what the
/// attributes hold.
fn blades(share: f32, joints: usize) -> Mesh {
    let all = (DENSITY * TILE * TILE) as u32;
    let count = (all as f32 * share) as u32;
    let each = joints * 2 + 3;
    let mut positions = Vec::with_capacity(count as usize * each);
    let mut normals = Vec::with_capacity(positions.capacity());
    let mut uvs = Vec::with_capacity(positions.capacity());
    let mut indices = Vec::new();
    for b in 0..count {
        let (x, z) = ((rand(b * 5) - 0.5) * TILE, (rand(b * 5 + 1) - 0.5) * TILE);
        let own = [rand(b * 5 + 2), rand(b * 5 + 3), rand(b * 5 + 4)];
        let rank = b as f32 / all as f32;
        let first = positions.len() as u32;
        for j in 0..=joints {
            let up = j as f32 / (joints + 1) as f32;
            for side in [-1.0f32, 1.0] {
                positions.push([x, up, z]);
                uvs.push([side, rank]);
            }
            let a = first + 2 * j as u32;
            if j < joints {
                indices.extend_from_slice(&[a, a + 1, a + 2, a + 1, a + 3, a + 2]);
            } else {
                indices.extend_from_slice(&[a, a + 1, a + 2]);
            }
        }
        positions.push([x, 1.0, z]);
        uvs.push([0.0, rank]);
        normals.resize(positions.len(), own);
    }
    let white = vec![[1.0f32; 4]; positions.len()];
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, white)
        .with_inserted_indices(Indices::U32(indices))
}

/// The share of the blades still standing at a distance. As in grass.wgsl.
fn kept(distance: f32) -> f32 {
    (FULL / distance.max(1e-3)).min(1.0).powf(1.15)
}

/// The coarsest mesh that has every blade a tile this far off (at its nearest) still shows.
fn level_for(distance: f32) -> usize {
    LEVELS.iter().rposition(|&(share, _)| share >= kept(distance)).unwrap_or(0)
}

/// The square the tile at `slot` covers with the camera over square `at`: the one nearest the
/// camera among those that fall on its slot.
fn square_for(slot: IVec2, at: IVec2) -> IVec2 {
    let low = at - IVec2::splat(TILES / 2);
    low + (slot - low).rem_euclid(IVec2::splat(TILES))
}

/// The terrain within reach of `at`: height, fertility, how bare feet and digging have left it,
/// water and moisture.
pub(crate) fn window(t: &Terrain, at: Vec2) -> Window {
    let cell = t.cell();
    let across = 2.0 * (REACH + MARGIN);
    let stride = (across / cell / (WINDOW - 2) as f32).ceil().max(1.0) as usize;
    let step = cell * stride as f32;
    // One more than spans it, as `first` rounds the start down by up to a step.
    let n = ((across / step).ceil() as usize + 2).min(WINDOW).min((t.res - 1) / stride + 1);
    let first = |c: f32| {
        let g = ((c - across * 0.5 + t.half()) / step).floor().max(0.0) as usize;
        g.min((t.res - 1) / stride + 1 - n) * stride
    };
    let (j0, i0) = (first(at.x), first(at.y));
    let layer = |l: &[f32], k: usize| l.get(k).copied().unwrap_or(0.0);
    let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u32;
    let mut points = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            let k = (i0 + i * stride) * t.res + j0 + j * stride;
            // Dug or piled earth shows as bare soil sooner than wear does.
            let bare = t.worn(k).max(t.disturbance(k).abs() * 4.0);
            let look = byte(t.fertility[k])
                | byte(bare) << 8
                | byte(layer(&t.water, k) * 20.0) << 16
                | byte(layer(&t.moisture, k)) << 24;
            points.push([t.heights[k].to_bits(), look]);
        }
    }
    Window { origin: Vec2::new(j0 as f32 * cell - t.half(), i0 as f32 * cell - t.half()), step, n, points }
}

impl Window {
    fn bytes(&self) -> Vec<u8> {
        let mut b: Vec<u8> = bytemuck::cast_slice(&[self.origin.x, self.origin.y, self.step, self.n as f32]).to_vec();
        b.extend_from_slice(bytemuck::cast_slice(&self.points));
        b
    }

    /// The lowest and highest ground in a square of the world, or None if it's outside the window.
    fn heights(&self, low: Vec2, high: Vec2) -> Option<(f32, f32)> {
        let last = self.n.checked_sub(1)? as f32;
        let (a, b) = ((low - self.origin) / self.step, (high - self.origin) / self.step);
        if b.x < 0.0 || b.y < 0.0 || a.x > last || a.y > last {
            return None;
        }
        let (a, b) = (a.floor().max(Vec2::ZERO).as_uvec2(), b.ceil().min(Vec2::splat(last)).as_uvec2());
        let mut range = (f32::MAX, f32::MIN);
        for i in a.y..=b.y {
            for j in a.x..=b.x {
                let h = f32::from_bits(self.points[i as usize * self.n + j as usize][0]);
                range = (range.0.min(h), range.1.max(h));
            }
        }
        Some(range)
    }
}

/// Keeps the window of terrain current and the tiles around the camera, each at the level of
/// detail for its distance; those over water or out of reach are hidden.
#[allow(clippy::type_complexity)]
fn update_grass(
    time: Res<Time<Real>>,
    snap: Res<Snap>,
    settings: Res<GraphicsSettings>,
    queue: Res<RenderQueue>,
    grass: Option<ResMut<Grass>>,
    camera: Single<&Transform, (With<MainCamera>, Without<Tile>)>,
    mut tiles: Query<(&mut Tile, &mut Transform, &mut Visibility, &mut Mesh3d, &mut Aabb)>,
) {
    let _cost = crate::FrameCost::start("update_grass");
    let Some(mut grass) = grass else {
        return;
    };
    let t = &snap.0.terrain;
    let eye = camera.translation;
    let flat = eye.xz();
    // From high up there's none to see.
    let near = settings.grass && t.res >= 3 && eye.y - t.height_at(eye.x, eye.z) < REACH * 1.5;
    if !near {
        for (mut tile, _, mut vis, _, _) in &mut tiles {
            tile.square = None;
            vis.set_if_neq(Visibility::Hidden);
        }
        grass.next = None;
        return;
    }
    let now = time.elapsed_secs_f64();
    let stale = grass.from.as_ref().is_none_or(|(from, res, at, when)| {
        at.distance(flat) > MARGIN * 0.7 || from.as_ptr() != Arc::as_ptr(t) && (now - when > REFRESH || *res != t.res)
    });
    let mut fresh = false;
    if let Some((from, res, at, task)) = grass.next.take() {
        if task.is_finished() {
            grass.window = block_on(task);
            queue.write_buffer(&grass.buffer, 0, &grass.window.bytes());
            grass.from = Some((from, res, at, now));
            fresh = true;
        } else {
            grass.next = Some((from, res, at, task));
        }
    } else if stale {
        let terrain = t.clone();
        let task = AsyncComputeTaskPool::get().spawn(async move { window(&terrain, flat) });
        grass.next = Some((Arc::downgrade(t), t.res, flat, task));
    }
    let at = (flat / TILE).floor().as_ivec2();
    for (mut tile, mut transform, mut vis, mut mesh, mut aabb) in &mut tiles {
        let square = square_for(tile.slot, at);
        if fresh || tile.square != Some(square) {
            tile.square = Some(square);
            let low = square.as_vec2() * TILE;
            let middle = low + TILE * 0.5;
            // A quarter turn or three, so neighbouring tiles aren't copies side by side.
            let turn = (rand((square.x as u32).wrapping_mul(7919) ^ square.y as u32) * 4.0).floor();
            *transform = Transform::from_xyz(middle.x, 0.0, middle.y)
                .with_rotation(Quat::from_rotation_y(turn * std::f32::consts::FRAC_PI_2));
            // Empty when there's no land in it: the sea, or past the edge of the world.
            *aabb = match grass.window.heights(low, low + TILE) {
                Some((lo, hi)) if hi > snap.0.params.water_level => {
                    Aabb::from_min_max(Vec3::new(-TILE * 0.55, lo - 0.1, -TILE * 0.55), Vec3::new(TILE * 0.55, hi + 0.4, TILE * 0.55))
                }
                _ => Aabb::default(),
            };
        }
        let gap = ((eye - transform.translation - Vec3::from(aabb.center) * Vec3::Y).abs() - Vec3::from(aabb.half_extents)).max(Vec3::ZERO);
        let distance = gap.length();
        let shown = aabb.half_extents.x > 0.0 && distance < REACH;
        vis.set_if_neq(if shown { Visibility::Inherited } else { Visibility::Hidden });
        let level = level_for(distance);
        if shown && tile.level != level {
            tile.level = level;
            mesh.0 = grass.meshes[level].clone();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_the_reach_without_overlapping() {
        for at in [IVec2::ZERO, IVec2::new(-7, 23)] {
            let mut squares: Vec<(i32, i32)> = (0..TILES * TILES)
                .map(|i| square_for(IVec2::new(i % TILES, i / TILES), at))
                .map(|s| (s.x - at.x, s.y - at.y))
                .collect();
            squares.sort();
            squares.dedup();
            assert_eq!(squares.len(), (TILES * TILES) as usize);
            // From anywhere in its square, the camera's reach ends inside the grid.
            let covered = (TILES / 2) as f32 * TILE;
            assert!(squares.iter().all(|s| s.0.abs() <= TILES / 2 && s.1.abs() <= TILES / 2));
            assert!(covered >= REACH);
        }
    }

    #[test]
    fn a_tile_has_every_blade_its_distance_shows() {
        for d in 0..=REACH as i32 {
            assert!(LEVELS[level_for(d as f32)].0 >= kept(d as f32));
        }
        assert_eq!(level_for(0.0), 0);
        assert_eq!(level_for(REACH), LEVELS.len() - 1);
    }

    #[test]
    fn the_window_covers_the_reach_on_every_side() {
        for (terrain_resolution, world_size) in [(33, 800.0), (177, 220.0), (1500, 220.0)] {
            let p = evolve_sim::params::SimParams { terrain_resolution, world_size, ..default() };
            let t = Terrain::generate(&p, 1);
            for k in 0..40 {
                let at = Vec2::new(k as f32 * 1.3 - 26.0, 26.0 - k as f32 * 0.9);
                let w = window(&t, at);
                let end = w.origin + (w.n - 1) as f32 * w.step;
                let (low, high) = (at - (REACH + MARGIN), at + (REACH + MARGIN));
                assert!(w.origin.cmple(low + 1e-2).all() && end.cmpge(high - 1e-2).all(), "{terrain_resolution} {at}: {} to {end}", w.origin);
            }
        }
    }

    #[test]
    fn the_window_matches_the_terrain() {
        for terrain_resolution in [33, 177, 1500] {
            let p = evolve_sim::params::SimParams { terrain_resolution, ..default() };
            let t = Terrain::generate(&p, 1);
            for at in [Vec2::ZERO, Vec2::new(-t.half(), t.half()), Vec2::splat(500.0)] {
                let w = window(&t, at);
                assert!(w.n <= WINDOW && w.n >= 2 && w.points.len() == w.n * w.n);
                for (i, j) in [(0, 0), (w.n / 2, 1), (w.n - 1, w.n - 1)] {
                    let (x, z) = (w.origin.x + j as f32 * w.step, w.origin.y + i as f32 * w.step);
                    let h = f32::from_bits(w.points[i * w.n + j][0]);
                    assert!((h - t.height_at(x, z)).abs() < 0.02, "{terrain_resolution} {x} {z}");
                }
            }
        }
    }
}
