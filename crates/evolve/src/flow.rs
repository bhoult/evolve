//! Flecks of foam riding the streams, so running water looks like it runs: up to a few thousand
//! small streaks lying on the water, carried down the streams as they're drawn (streams.rs), faster
//! where it's deeper and falls more steeply. They're born on streams near what the camera looks at,
//! and fade out where the water pools, runs dry or they've had their few seconds. Drawn as one mesh
//! rebuilt every frame.

use std::collections::HashMap;
use std::sync::Arc;

use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::light::{NotShadowCaster, NotShadowReceiver};
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;

use crate::Snap;
use crate::camera::OrbitCam;
use crate::env::GraphicsSettings;
use crate::streams::{self, Net, Stretch, Streams};

pub struct FlowPlugin;

/// Most flecks at once.
const MAX_FLECKS: usize = 3000;
/// Streams with less flowing in them than this carry no flecks, m² of hillside.
const MIN_FLOW: f32 = 30.0;
/// Water whose surface falls less steeply than this (m per m) is still: a pond or a lake.
const MIN_FALL: f32 = 0.004;
/// Flecks to the meter of stream: where it hardly falls, and how many more where it tumbles.
const CALM: f32 = 0.5;
const TUMBLING: f32 = 1.6;
/// Manning's roughness of a stream bed: speed = depth^(2/3) * sqrt(fall) / this, m/s.
const ROUGHNESS: f32 = 0.035;
/// Fastest a fleck goes, m/s.
const TOP_SPEED: f32 = 3.0;

struct Fleck {
    /// The point whose stretch of stream it's on, how far down that it is (0 to 1), and how far to
    /// the side of the middle (-1 to 1, the edges).
    on: u32,
    along: f32,
    lane: f32,
    speed: f32,
    age: f32,
    life: f32,
    /// Its width, m (flecks vary).
    width: f32,
    /// How much longer than wide, how far it's turned from the way it drifts (radians), how
    /// opaque at most, and which of the foam patches (`FOAM_KINDS`) it looks like.
    stretch: f32,
    turn: f32,
    opacity: f32,
    kind: u32,
}

/// Foam patches in the texture, along each side of its grid.
const FOAM_GRID: u32 = 3;
/// Pixels along a side of each foam patch in the texture.
const FOAM_PX: u32 = 64;

/// Patches of foam to draw flecks with: a soft-edged blob broken up by noise into lacy bits,
/// each patch a different seed, so no two flecks look the same shape (flat quads looked like
/// little white rectangles).
fn foam_image() -> Image {
    let side = FOAM_GRID * FOAM_PX;
    let mut data = Vec::with_capacity((side * side * 4) as usize);
    // Value noise from a hash of the lattice point.
    let hash = |x: i32, y: i32, s: u32| {
        let mut h = (x as u32).wrapping_mul(0x8DA6_B343) ^ (y as u32).wrapping_mul(0xD816_3841) ^ s.wrapping_mul(0xCB1A_B31F);
        h ^= h >> 13;
        h = h.wrapping_mul(0x5BD1_E995);
        (h ^ (h >> 15)) as f32 / u32::MAX as f32
    };
    let noise = |x: f32, y: f32, s: u32| {
        let (xi, yi) = (x.floor() as i32, y.floor() as i32);
        let (fx, fy) = (x - xi as f32, y - yi as f32);
        let (u, v) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
        let a = hash(xi, yi, s) + (hash(xi + 1, yi, s) - hash(xi, yi, s)) * u;
        let b = hash(xi, yi + 1, s) + (hash(xi + 1, yi + 1, s) - hash(xi, yi + 1, s)) * u;
        a + (b - a) * v
    };
    for py in 0..side {
        for px in 0..side {
            let kind = (py / FOAM_PX) * FOAM_GRID + px / FOAM_PX;
            let (x, y) = ((px % FOAM_PX) as f32 / FOAM_PX as f32 * 2.0 - 1.0, (py % FOAM_PX) as f32 / FOAM_PX as f32 * 2.0 - 1.0);
            // A lumpy outline, fading out well inside the patch so no edge shows.
            let wobble = 0.75 + 0.5 * noise(x * 2.0 + 7.0, y * 2.0 + 3.0, kind * 3 + 1);
            let r = (x * x + y * y).sqrt() / wobble.max(0.3);
            let body = 1.0 - smoothstep(0.35, 0.95, r);
            // Lace: two octaves of noise, cut so most of it is gaps between bubbles.
            let n = 0.65 * noise(x * 4.0 + 11.0, y * 4.0 + 5.0, kind * 3 + 2) + 0.35 * noise(x * 9.0, y * 9.0, kind * 3 + 3);
            let lace = smoothstep(0.42, 0.68, n);
            let a = (body * lace * 255.0) as u8;
            data.extend_from_slice(&[255, 255, 255, a]);
        }
    }
    Image::new(
        bevy::render::render_resource::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
        bevy::render::render_resource::TextureDimension::D2,
        data,
        bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    )
}

#[derive(Resource)]
struct Flow {
    flecks: Vec<Fleck>,
    rng: u64,
    mesh: Handle<Mesh>,
    entity: Entity,
    /// The stretches of stream around the camera, each with how many flecks all up to and with it
    /// are to have; and the network, spot and radius they were looked up for.
    near: Vec<(u32, f32)>,
    near_for: Option<(Arc<Net>, Vec2, f32)>,
    /// How high the water stands along the stretches that flecks have come by since: working it out
    /// afresh for every fleck in every frame would take milliseconds.
    stands: HashMap<u32, Option<[f32; streams::ALONG + 1]>>,
}

impl Flow {
    /// xorshift: plenty for scattering flecks.
    fn rand(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 40) as f32 / (1u64 << 24) as f32
    }
}

impl Plugin for FlowPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, spawn_flow)
            .add_systems(Update, update_flow.after(crate::env::EnvSystems));
    }
}

fn spawn_flow(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let mesh = meshes.add(flecks_mesh(Vec::new(), Vec::new(), Vec::new(), Vec::new()));
    let material = materials.add(StandardMaterial {
        base_color: Color::srgb(0.86, 0.91, 0.92),
        base_color_texture: Some(images.add(foam_image())),
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 0.5,
        reflectance: 0.2,
        double_sided: true,
        cull_mode: None,
        ..default()
    });
    let entity = commands
        .spawn((
            Mesh3d(mesh.clone()),
            MeshMaterial3d(material),
            Transform::default(),
            Visibility::Hidden,
            NoFrustumCulling,
            NotShadowCaster,
            NotShadowReceiver,
        ))
        .id();
    commands.insert_resource(Flow {
        flecks: Vec::with_capacity(MAX_FLECKS),
        rng: 0x9E37_79B9_7F4A_7C15,
        mesh,
        entity,
        near: Vec::new(),
        near_for: None,
        stands: HashMap::new(),
    });
}

/// How fast running water `depth` m deep goes down a surface falling `fall` m per m.
fn stream_speed(depth: f32, fall: f32) -> f32 {
    (depth.max(0.0).powf(2.0 / 3.0) * fall.max(0.0).sqrt() / ROUGHNESS).min(TOP_SPEED)
}

/// How fast a stream runs partway down a stretch of it, m/s, and whether it falls enough to.
fn speed_on(s: &Stretch, along: f32) -> (f32, bool) {
    let mix = |v: [f32; 2]| v[0] + (v[1] - v[0]) * along;
    let fall = mix(s.fall);
    (stream_speed(streams::stream_depth(mix(s.flow)).max(0.004), fall), fall > MIN_FALL)
}

fn update_flow(
    time: Res<Time>,
    snap: Res<Snap>,
    settings: Res<GraphicsSettings>,
    streams: Res<Streams>,
    cam: Res<OrbitCam>,
    mut flow: ResMut<Flow>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut visibility: Query<&mut Visibility>,
) {
    let _cost = crate::FrameCost::start("update_flow");
    let t = &snap.0.terrain;
    let on = settings.flow && t.res >= 3 && t.water.len() == t.heights.len();
    if !on {
        flow.flecks.clear();
    }
    if let Ok(mut v) = visibility.get_mut(flow.entity) {
        let want = if on && !flow.flecks.is_empty() { Visibility::Inherited } else { Visibility::Hidden };
        v.set_if_neq(want);
    }
    if !on {
        return;
    }
    let dt = time.delta_secs().min(0.1);
    let flow = &mut *flow;
    let net = &streams.net;

    // Carry the flecks along; let them go where the stream ends or stops falling.
    let k = 1.0 - (-dt / 0.3).exp();
    flow.flecks.retain_mut(|f| {
        let Some(s) = net.stretch(f.on) else {
            return false;
        };
        let (speed, falls) = speed_on(&s, f.along);
        f.speed += (speed - f.speed) * k;
        f.along += f.speed * dt / s.way(f.along).length().max(0.05);
        let mut stops = !falls;
        if f.along >= 1.0 {
            match net.next(f.on) {
                Some(next) => (f.on, f.along) = (next, (f.along - 1.0).min(0.9)),
                None => (f.along, stops) = (1.0, true),
            }
        }
        f.age += dt * if stops { 4.0 } else { 1.0 };
        f.age < f.life
    });

    // New ones on the streams near where the camera looks.
    let radius = (cam.distance * 1.2).clamp(25.0, 250.0);
    let center = Vec2::new(cam.focus.x, cam.focus.z);
    let current = flow.near_for.as_ref().is_some_and(|(n, at, r)| {
        Arc::ptr_eq(n, net) && at.distance(center) < radius * 0.1 && (r / radius - 1.0).abs() < 0.1
    });
    if !current {
        flow.near.clear();
        flow.stands.clear();
        let mut sum = 0.0;
        for &c in &net.channels {
            let Some(s) = net.stretch(c).filter(|s| s.flow[1] > MIN_FLOW && s.by.distance(center) < radius) else { continue };
            let (speed, falls) = speed_on(&s, 0.5);
            if falls {
                sum += s.from.distance(s.to) * (CALM + TUMBLING * smoothstep(0.4, 2.0, speed));
                flow.near.push((c, sum));
            }
        }
        flow.near_for = Some((net.clone(), center, radius));
    }
    let all = flow.near.last().map_or(0.0, |n| n.1);
    // (A few at a time, or they'd all fade out together.)
    let missing = (all.min(MAX_FLECKS as f32) - flow.flecks.len() as f32).max(0.0) * dt / 1.5;
    let births = missing.floor() as usize + (flow.rand() < missing.fract()) as usize;
    for _ in 0..births {
        let pick = flow.rand() * all;
        let on = flow.near[flow.near.partition_point(|n| n.1 < pick).min(flow.near.len() - 1)].0;
        let Some(s) = net.stretch(on) else { continue };
        let along = flow.rand();
        let lane = (flow.rand() + flow.rand() - 1.0) * 0.75;
        let life = 4.0 + 5.0 * flow.rand();
        let width = 0.08 + 0.22 * flow.rand() * flow.rand();
        let stretch = 1.2 + 1.8 * flow.rand();
        let turn = (flow.rand() - 0.5) * 0.35;
        let opacity = 0.12 + 0.3 * flow.rand() * flow.rand();
        let kind = ((flow.rand() * (FOAM_GRID * FOAM_GRID) as f32) as u32).min(FOAM_GRID * FOAM_GRID - 1);
        flow.flecks.push(Fleck { on, along, lane, speed: speed_on(&s, along).0, age: 0.0, life, width, stretch, turn, opacity, kind });
    }

    // Each a streak lying on the water along its way, raised a little at both ends to follow the
    // surface down a falling stream.
    let mut positions = Vec::with_capacity(flow.flecks.len() * 4);
    let mut colors = Vec::with_capacity(flow.flecks.len() * 4);
    let mut uvs = Vec::with_capacity(flow.flecks.len() * 4);
    let mut indices = Vec::with_capacity(flow.flecks.len() * 6);
    for f in &flow.flecks {
        let Some(s) = net.stretch(f.on) else { continue };
        let speed = f.speed;
        let way = s.way(f.along).normalize_or(Vec2::X);
        let mix = |v: [f32; 2]| v[0] + (v[1] - v[0]) * f.along;
        let (half, deep) = (mix(s.half), mix(s.flow));
        let pos = streams::drawn_at(s.at(f.along) + way.perp() * f.lane * half);
        // On the stream's own surface, where it's deep enough to have one.
        let stands = *flow.stands.entry(f.on).or_insert_with(|| streams::surface(t, &s));
        let stands = stands.map_or(0.0, |up| {
            let row = (f.along * streams::ALONG as f32) as usize;
            let row = row.min(streams::ALONG - 1);
            up[row] + (up[row + 1] - up[row]) * (f.along * streams::ALONG as f32 - row as f32)
        });
        let over = stands * (1.0 - 0.5 * f.lane * f.lane) + 0.02;
        let width = f.width.min(half * 0.7);
        // Drawn turned a little from the way it drifts, and stretched more the faster it goes.
        let along = Vec2::from_angle(f.turn).rotate(way);
        let side = Vec2::new(-along.y, along.x);
        let len = width * f.stretch * (1.0 + 0.5 * speed.min(2.0));
        let fade = smoothstep(0.0, 1.0, f.age) * (1.0 - smoothstep(f.life - 1.5, f.life, f.age));
        let alpha = f.opacity * fade * smoothstep(MIN_FLOW * 0.5, MIN_FLOW * 2.0, deep);
        let base = positions.len() as u32;
        let cell = 1.0 / FOAM_GRID as f32;
        let (u0, v0) = ((f.kind % FOAM_GRID) as f32 * cell, (f.kind / FOAM_GRID) as f32 * cell);
        for (u, v) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
            let p = pos + along * len * u + side * width * v;
            positions.push([p.x, t.height_at(p.x, p.y) + over, p.y]);
            colors.push([1.0, 1.0, 1.0, alpha]);
            uvs.push([u0 + (u + 0.5) * cell, v0 + (v + 0.5) * cell]);
        }
        indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
    }
    let _ = meshes.insert(&flow.mesh, flecks_mesh(positions, colors, uvs, indices));
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn flecks_mesh(positions: Vec<[f32; 3]>, colors: Vec<[f32; 4]>, uvs: Vec<[f32; 2]>, indices: Vec<u32>) -> Mesh {
    let normals = vec![[0.0f32, 1.0, 0.0]; positions.len()];
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_indices(Indices::U32(indices))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deeper_and_steeper_water_runs_faster_but_not_without_limit() {
        assert_eq!(stream_speed(0.0, 0.1), 0.0);
        assert_eq!(stream_speed(0.1, 0.0), 0.0);
        assert!(stream_speed(0.2, 0.05) > stream_speed(0.1, 0.05));
        assert!(stream_speed(0.1, 0.1) > stream_speed(0.1, 0.02));
        assert_eq!(stream_speed(5.0, 1.0), TOP_SPEED);
        // A 10 cm stream falling 5 cm a metre runs at about a metre a second.
        let v = stream_speed(0.1, 0.05);
        assert!(v > 0.8 && v < 1.6, "{v}");
    }
}
