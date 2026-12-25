//! The cut sides of the island: where land reaches the edge of the map above the sea, a wall down
//! to the water, with turf and soil on top and beds of rock below (`cut_earth` in ground.wgsl).
//!
//! The sea's shader paints one as well, but as far off as the sea behind it, so wherever the land
//! fell away behind the rim it was drawn over the top of the wall, and the soil never showed. This
//! one stands where it is and hides that.

use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::sync::{Arc, Mutex, Weak};

use bevy::asset::RenderAssetUsages;
use bevy::light::NotShadowCaster;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin};
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, Buffer};
use bevy::shader::ShaderRef;
use evolve_sim::terrain::Terrain;

use crate::Snap;
use crate::env::{EnvGpu, shader};

pub struct CutPlugin;

#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub struct CutExt {
    #[storage(100, read_only, buffer)]
    env: Buffer,
}

impl MaterialExtension for CutExt {
    fn fragment_shader() -> ShaderRef {
        shader("cut.wgsl")
    }

    // Used only when the scene is drawn deferred (ray-traced lighting, see raytracing.rs).
    fn deferred_fragment_shader() -> ShaderRef {
        shader("cut.wgsl")
    }
}

type CutMaterial = ExtendedMaterial<StandardMaterial, CutExt>;

impl Plugin for CutPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(MaterialPlugin::<CutMaterial>::default()).add_systems(Update, update_cut);
    }
}

/// How far under the sea the wall goes on, for the troughs of waves, m.
const BELOW: f32 = 1.5;

/// The least time between two looks at the edge, s.
const EVERY: f64 = 0.5;

/// The wall as last built.
#[derive(Default)]
struct Built {
    wall: Option<Entity>,
    /// What it was built from: the edge of the ground and the sea's level, in one number.
    from: u64,
    /// The ground (only to know it by) and the sea's level last looked at, and when.
    seen: (Weak<Terrain>, f32),
    looked: f64,
    /// A look being taken: what the edge is now, and the wall for it if that's news.
    coming: Option<Mutex<Receiver<Option<(u64, Option<Mesh>)>>>>,
}

/// Builds the wall again when the ground along the edge or the sea's level changes. On a thread of
/// its own: down the edge of a big world every point is a trip to memory, 10,000 of them.
fn update_cut(
    mut commands: Commands,
    time: Res<Time<Real>>,
    snap: Res<Snap>,
    gpu: Res<EnvGpu>,
    mut built: Local<Built>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<CutMaterial>>,
) {
    if let Some(rx) = &built.coming {
        let got = rx.lock().map_or(Err(TryRecvError::Disconnected), |rx| rx.try_recv());
        if let Err(TryRecvError::Empty) = got {
            return;
        }
        built.coming = None;
        if let Ok(Some((from, mesh))) = got {
            built.from = from;
            if let Some(old) = built.wall.take() {
                commands.entity(old).despawn();
            }
            if let Some(mesh) = mesh {
                let material = materials.add(CutMaterial {
                    base: StandardMaterial { perceptual_roughness: 0.95, reflectance: 0.2, ..default() },
                    extension: CutExt { env: gpu.buffer.clone() },
                });
                built.wall = Some(commands.spawn((Mesh3d(meshes.add(mesh)), MeshMaterial3d(material), NotShadowCaster)).id());
            }
        }
    }
    let now = time.elapsed_secs_f64();
    let (t, sea) = (&snap.0.terrain, snap.0.params.water_level);
    if t.res < 3 || now - built.looked < EVERY || built.seen.0.as_ptr() == Arc::as_ptr(t) && built.seen.1 == sea {
        return;
    }
    (built.looked, built.seen) = (now, (Arc::downgrade(t), sea));
    let (tx, rx) = channel();
    let (t, was) = (t.clone(), built.from);
    std::thread::spawn(move || {
        let from = look_of(&t, sea);
        let _ = tx.send((from != was).then(|| (from, wall(&t, sea - BELOW))));
    });
    built.coming = Some(Mutex::new(rx));
}

/// The edge of the ground and the sea's level in one number: while it's the same, so is the wall.
fn look_of(t: &Terrain, sea: f32) -> u64 {
    let mix = |h: u64, v: f32| (h ^ v.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
    sides(t).iter().flatten().fold(mix(mix(1, sea), t.size), |h, p| mix(h, p.y))
}

/// The ground along each side of the map, going round so that the way on turned a quarter about the
/// vertical points out of the map.
fn sides(t: &Terrain) -> [Vec<Vec3>; 4] {
    let (last, half, cell) = (t.res - 1, t.half(), t.cell());
    let at = |i: usize, j: usize| Vec3::new(j as f32 * cell - half, t.heights[i * t.res + j], i as f32 * cell - half);
    [
        (0..=last).map(|k| at(k, last)).collect(),
        (0..=last).map(|k| at(last - k, 0)).collect(),
        (0..=last).map(|k| at(last, last - k)).collect(),
        (0..=last).map(|k| at(0, k)).collect(),
    ]
}

/// The wall from the ground at the edge down to `floor`, if any of it stands above that. Its UVs
/// are how far along the side and how far under the ground, m.
fn wall(t: &Terrain, floor: f32) -> Option<Mesh> {
    let (mut positions, mut normals, mut uvs, mut indices) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (side, out) in sides(t).iter().zip([Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z]) {
        for pair in side.windows(2).filter(|p| p[0].y > floor || p[1].y > floor) {
            let first = positions.len() as u32;
            for p in pair {
                let along = if out.x != 0.0 { p.z } else { p.x };
                for y in [p.y.max(floor), floor] {
                    positions.push([p.x, y, p.z]);
                    normals.push(out.to_array());
                    uvs.push([along, p.y.max(floor) - y]);
                }
            }
            // (Top and bottom here, then top and bottom a step on.)
            indices.extend([0, 2, 3, 0, 3, 1].map(|k| first + k));
        }
    }
    (!indices.is_empty()).then(|| {
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
            .with_inserted_indices(Indices::U32(indices))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::mesh::VertexAttributeValues::{Float32x2, Float32x3};
    use evolve_sim::params::SimParams;
    use evolve_sim::sim::Sim;

    #[test]
    fn the_wall_faces_out_and_ends_at_the_ground() {
        let t = Sim::new(SimParams { seed: 2, ..Default::default() }).terrain;
        let lowest = t.heights.iter().copied().fold(f32::MAX, f32::min);
        let mesh = wall(&t, lowest - 1.0).expect("land all along the edge");
        let Some(Float32x3(at)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else { panic!() };
        let Some(Float32x3(out)) = mesh.attribute(Mesh::ATTRIBUTE_NORMAL) else { panic!() };
        let Some(Float32x2(uv)) = mesh.attribute(Mesh::ATTRIBUTE_UV_0) else { panic!() };
        for ((p, n), uv) in at.iter().zip(out).zip(uv) {
            let (p, n) = (Vec3::from(*p), Vec3::from(*n));
            assert!((p.dot(n) - t.half()).abs() < 0.01);
            assert!((t.height_at(p.x, p.z) - p.y - uv[1]).abs() < 0.02, "{p} is {} under the ground", uv[1]);
        }
        let Some(Indices::U32(corners)) = mesh.indices() else { panic!() };
        assert_eq!(corners.len(), 4 * (t.res - 1) * 6);
        for c in corners.chunks(3) {
            let [a, b, d] = [c[0], c[1], c[2]].map(|k| Vec3::from(at[k as usize]));
            assert!((b - a).cross(d - a).dot(Vec3::from(out[c[0] as usize])) > 0.0, "a side is inside out");
        }
        assert!(wall(&t, 1e4).is_none(), "nothing stands above that");
        // Built again when the edge changes, and only then.
        let mut dug = t.clone();
        dug.heights[(t.res / 2) * t.res + t.res / 2] -= 0.5;
        assert_eq!(look_of(&dug, 0.0), look_of(&t, 0.0));
        dug.heights[t.res * 7] -= 0.5;
        assert!(look_of(&dug, 0.0) != look_of(&t, 0.0) && look_of(&t, 0.1) != look_of(&t, 0.0));
    }
}
