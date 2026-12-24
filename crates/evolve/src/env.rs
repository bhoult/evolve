//! The visual environment: the sim's time of day and weather, optionally overridden from the
//! command line and smoothed per frame, driving the sun and moon light, ambient light, fog, ocean
//! waves and one GPU buffer that every custom shader reads.

use std::str::FromStr;

use bevy::asset::{RenderAssetUsages, embedded_asset};
use bevy::light::{CascadeShadowConfig, CascadeShadowConfigBuilder, DirectionalLightShadowMap, EnvironmentMapLight};
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::post_process::bloom::Bloom;
use bevy::prelude::*;
use bevy::render::render_resource::{
    Buffer, BufferDescriptor, BufferInitDescriptor, BufferUsages, Extent3d, ShaderType, TextureDimension, TextureFormat,
    TextureViewDescriptor, TextureViewDimension, encase,
};
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::render::view::ColorGrading;
use bevy::shader::load_shader_library;
use evolve_sim::terrain::Terrain;
use evolve_sim::weather;

use crate::camera::{MainCamera, OrbitCam};
use crate::{Args, Snap};

pub struct EnvPlugin;

/// Command-line overrides for what the visuals show, for repeatable screenshots.
#[derive(Resource, Clone, Default)]
pub struct VisualOverride {
    /// Time of day 0..1 (0 midnight, 0.5 noon).
    pub time_of_day: Option<f32>,
    pub weather: Option<WeatherPreset>,
    /// Strike lightning just before the screenshot.
    pub lightning: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WeatherPreset {
    Clear,
    Cloudy,
    Rain,
    Storm,
}

impl FromStr for WeatherPreset {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, ()> {
        Ok(match s {
            "clear" => Self::Clear,
            "cloudy" => Self::Cloudy,
            "rain" => Self::Rain,
            "storm" => Self::Storm,
            _ => return Err(()),
        })
    }
}

impl WeatherPreset {
    /// Cloud cover, rain, storm and wind speed.
    fn values(self) -> (f32, f32, f32, f32) {
        match self {
            Self::Clear => (0.12, 0.0, 0.0, 3.0),
            Self::Cloudy => (0.55, 0.0, 0.0, 6.0),
            Self::Rain => (0.82, 0.8, 0.15, 9.0),
            Self::Storm => (1.0, 1.0, 1.0, 18.0),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum ShadowQuality {
    Off,
    Low,
    High,
}

/// Graphics toggles the UI can expose. Read every frame; kept in the settings file (settings.rs).
#[derive(Resource, Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct GraphicsSettings {
    /// Clouds in the sky and their shadows on the ground.
    pub clouds: bool,
    pub rain: bool,
    pub lightning: bool,
    pub bloom: bool,
    /// Plants bending in the wind.
    pub sway: bool,
    pub shadows: ShadowQuality,
    /// Shadows that blur with distance from what casts them, more under cloud (percentage-closer
    /// soft shadows: dearer for the GPU, and a little grainy).
    pub soft_shadows: bool,
    /// Flecks of foam riding the streams (flow.rs).
    pub flow: bool,
    /// Blades of grass on the ground near the camera (grass.rs).
    pub grass: bool,
    /// Ground tinted by its level of detail (scene.rs): green, yellow, orange and red as the
    /// stride doubles. For checking what the camera gets at full detail.
    pub lod_tint: bool,
}

impl Default for GraphicsSettings {
    fn default() -> Self {
        Self {
            clouds: true,
            rain: true,
            lightning: true,
            bloom: true,
            sway: true,
            shadows: ShadowQuality::High,
            soft_shadows: true,
            flow: true,
            grass: true,
            lod_tint: false,
        }
    }
}

/// Seconds between gradual changes to the sun or moon (brightness, colour, direction; see
/// `update_env`).
const LIGHT_EVERY: f64 = 3.0;

/// How far the sun or moon goes before their shadows follow, rad: a few centimeters at the tip of a
/// tall tree's.
const SUN_STEP: f32 = 0.003;

/// The size of the light for soft shadows (see `GraphicsSettings::soft_shadows`) in a clear sky
/// and under full cloud.
const SOFT_CLEAR: f32 = 4.0;
const SOFT_OVERCAST: f32 = 30.0;

/// Marks the directional light: the sun by day, the moon by night.
#[derive(Component)]
pub struct SkyLight;

/// What the visuals show right now, smoothed so fast sim speeds don't strobe.
#[derive(Resource)]
pub struct Env {
    ready: bool,
    epoch: u64,
    pub sun_dir: Vec3,
    /// Toward the light that casts shadows: the sun by day, the moon by night.
    pub light_dir: Vec3,
    pub cloud: f32,
    pub rain: f32,
    pub storm: f32,
    pub wind: Vec2,
    /// How wet the ground is; lags the rain.
    pub wetness: f32,
    pub cloud_offset: bevy::math::DVec2,
    /// Wall time in seconds, wrapped (see `TIME_WRAP`).
    pub time: f32,
    pub flash: f32,
    pub flash_dir: Vec3,
    /// How high the wave crests reach above the water level in open water, m.
    pub wave_crest: f32,
    /// The waves as the ocean shader gets them: direction, wavenumber, phase; and amplitudes.
    pub waves: [Vec4; 8],
    pub wave_amps: [f32; 8],
    /// How far the rain has fallen, wrapped to the box of rain around the camera, and seconds of
    /// rain for the streaks' own extra speed (see weather_fx.rs).
    rain_fall: bevy::math::DVec3,
    rain_time: f64,
    wave_phase: [f32; 8],
    shadow_key: (u32, u32),
}

/// The shaders' clock wraps here. Wrapping makes animations jump, so it also restarts with each
/// new world (when everything changes anyway); this is the backstop, long enough to be rare and
/// short enough that f32 keeps millisecond steps.
const TIME_WRAP: f32 = 16_384.0;
/// Cloud scroll wraps here, m: the clouds jump then, but only after hours of wind.
const CLOUD_WRAP: f64 = 4.0e6;

impl Default for Env {
    fn default() -> Self {
        Self {
            ready: false,
            epoch: u64::MAX,
            sun_dir: Vec3::from_array(weather::sun_direction(0.36)),
            light_dir: Vec3::Y,
            cloud: 0.2,
            rain: 0.0,
            storm: 0.0,
            wind: Vec2::new(2.0, 0.5),
            wetness: 0.0,
            cloud_offset: bevy::math::DVec2::ZERO,
            time: 0.0,
            flash: 0.0,
            flash_dir: Vec3::Y,
            wave_crest: 0.0,
            waves: [Vec4::ZERO; 8],
            wave_amps: [0.0; 8],
            rain_fall: bevy::math::DVec3::ZERO,
            rain_time: 0.0,
            wave_phase: [0.0; 8],
            shadow_key: (0, 0),
        }
    }
}

impl Env {
    /// Height of the sea surface above the water level at a point in water `depth` m deep, as the
    /// ocean shader moves it (vertically; the sideways chop is left out).
    pub fn wave_height(&self, xz: Vec2, depth: f32) -> f32 {
        // Waves die down in the shallows, as in water.wgsl.
        let shore = 0.2 + 0.8 * smoothstep(0.0, 5.0, depth);
        let mut y = 0.0;
        for (w, a) in self.waves.iter().zip(&self.wave_amps) {
            y += a * shore * (w.z * Vec2::new(w.x, w.y).dot(xz) - w.w).sin();
        }
        y
    }
}

/// Mirrors `Env` in shaders/env.wgsl, up to the shade at its end, which shade.rs writes.
#[derive(ShaderType, Clone, Copy, Default)]
pub struct EnvUniform {
    sun: Vec4,
    sun_color: Vec4,
    moon: Vec4,
    moon_color: Vec4,
    light: Vec4,
    zenith: Vec4,
    horizon: Vec4,
    ambient: Vec4,
    weather: Vec4,
    wind: Vec4,
    world: Vec4,
    sea: Vec4,
    stars: Vec4,
    flash_dir: Vec4,
    fog_sun: Vec4,
    misc: Vec4,
    rain: Vec4,
    dusk: Vec4,
    waves: [Vec4; 8],
    wave_amp: [Vec4; 2],
}

/// The GPU side of `EnvUniform`, bound by every custom material at binding 100.
#[derive(Resource, Clone)]
pub struct EnvGpu {
    pub buffer: Buffer,
    /// Where in it the shade of what stands on the ground begins (shade.rs), bytes.
    pub shade_at: u64,
}

impl Plugin for EnvPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "shaders/env.wgsl");
        load_shader_library!(app, "shaders/heights.wgsl");
        load_shader_library!(app, "shaders/ground.wgsl");
        load_shader_library!(app, "shaders/inland.wgsl");
        embedded_asset!(app, "shaders/grass.wgsl");
        embedded_asset!(app, "shaders/sky.wgsl");
        embedded_asset!(app, "shaders/water.wgsl");
        embedded_asset!(app, "shaders/terrain.wgsl");
        embedded_asset!(app, "shaders/tree.wgsl");
        embedded_asset!(app, "shaders/cut.wgsl");
        embedded_asset!(app, "shaders/rain.wgsl");
        embedded_asset!(app, "shaders/skin.wgsl");
        app.init_resource::<Env>()
            .init_resource::<VisualOverride>()
            .add_systems(PreStartup, (create_env_buffer, create_sky_fill, init_settings))
            .add_systems(Startup, spawn_light)
            .add_systems(
                Update,
                (update_env, apply_settings).chain().in_set(EnvSystems).after(crate::camera::apply_camera),
            );
    }
}

/// Runs after the camera has moved and before anything that reads `Env` this frame.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct EnvSystems;

pub fn shader(name: &'static str) -> bevy::shader::ShaderRef {
    bevy::shader::ShaderRef::Path(format!("embedded://evolve/shaders/{name}").into())
}

fn create_env_buffer(mut commands: Commands, device: Res<RenderDevice>) {
    let shade_at = EnvUniform::min_size().get();
    let buffer = device.create_buffer(&BufferDescriptor {
        label: Some("evolve env"),
        size: shade_at + crate::shade::SHADE_BYTES as u64,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    commands.insert_resource(EnvGpu { buffer, shade_at });
}

/// The light of the sky by direction: brighter and bluer from above than from below, and warm from
/// where the sun is rising or setting. A tiny cubemap on the camera, so every material gets it;
/// the ambient light on top is what comes from all around, the ground included.
#[derive(Resource)]
pub struct SkyFill {
    image: Handle<Image>,
    drawn: [Vec3; 3],
}

impl SkyFill {
    /// The camera's component that lights the scene with it.
    pub fn light(&self) -> EnvironmentMapLight {
        EnvironmentMapLight {
            diffuse_map: self.image.clone(),
            specular_map: self.image.clone(),
            ..default()
        }
    }
}

/// Texels along a side of the sky fill's faces.
const FILL_RES: u32 = 8;

fn create_sky_fill(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    let drawn = [Vec3::ONE, Vec3::ZERO, Vec3::X];
    let mut image = Image::new(
        Extent3d {
            width: FILL_RES,
            height: FILL_RES,
            depth_or_array_layers: 6,
        },
        TextureDimension::D2,
        fill_texels(drawn),
        TextureFormat::Rgba16Float,
        RenderAssetUsages::default(),
    );
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..default()
    });
    commands.insert_resource(SkyFill {
        image: images.add(image),
        drawn,
    });
}

/// The sky fill falling on a surface facing `n`, from the sky's colour, the dusk glow's and the
/// level direction toward that glow.
fn fill_toward(n: Vec3, [sky, glow, toward]: [Vec3; 3]) -> Vec3 {
    sky * (0.5 + 0.5 * n.y) + glow * n.dot(toward).max(0.0)
}

fn fill_texels(light: [Vec3; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity((FILL_RES * FILL_RES * 6 * 8) as usize);
    for face in 0..6 {
        for y in 0..FILL_RES {
            for x in 0..FILL_RES {
                let u = (x as f32 + 0.5) / FILL_RES as f32 * 2.0 - 1.0;
                let v = (y as f32 + 0.5) / FILL_RES as f32 * 2.0 - 1.0;
                let d = match face {
                    0 => Vec3::new(1.0, -v, -u),
                    1 => Vec3::new(-1.0, -v, u),
                    2 => Vec3::new(u, 1.0, v),
                    3 => Vec3::new(u, -1.0, -v),
                    4 => Vec3::new(u, -v, 1.0),
                    _ => Vec3::new(-u, -v, -1.0),
                };
                // Cubemaps are left-handed: Bevy looks them up with z flipped.
                let c = fill_toward((d * Vec3::new(1.0, 1.0, -1.0)).normalize(), light);
                for k in [c.x, c.y, c.z, 1.0] {
                    out.extend_from_slice(&half::f16::from_f32(k).to_le_bytes());
                }
            }
        }
    }
    out
}

/// The graphics settings from the settings file (settings.rs), or the defaults, with the command
/// line's say on top.
fn init_settings(mut commands: Commands, args: Res<Args>, existing: Option<Res<GraphicsSettings>>) {
    let mut s = existing.map(|s| s.clone()).unwrap_or_default();
    // Ray-traced lighting casts its own shadows.
    if args.no_shadows || args.raytracing {
        s.shadows = ShadowQuality::Off;
    }
    commands.insert_resource(s);
}

/// A terrain's heights as the bytes of the shaders' heights buffer.
pub fn heights_bytes(t: &Terrain) -> Vec<u8> {
    if t.heights.is_empty() {
        vec![0; 16]
    } else {
        t.heights.iter().flat_map(|h| h.to_le_bytes()).collect()
    }
}

/// A storage buffer holding a terrain's heights, for the water and rain shaders. Rewritten in
/// place while the terrain keeps its size.
pub fn heights_buffer(device: &RenderDevice, t: &Terrain) -> Buffer {
    device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("evolve heights"),
        contents: &heights_bytes(t),
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
    })
}

fn spawn_light(mut commands: Commands) {
    commands.spawn((
        DirectionalLight {
            illuminance: 9_000.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(70.0, 120.0, 30.0).looking_at(Vec3::ZERO, Vec3::Y),
        cascades(150.0, ShadowQuality::High),
        SkyLight,
    ));
}

/// Shadow cascades sized to what the camera can see, so close-ups stay crisp and overviews still
/// get shadows.
fn cascades(distance: f32, q: ShadowQuality) -> CascadeShadowConfig {
    // Far shadows cost CPU time per entity and cascade, and plants' shadows are sub-pixel from
    // far away, so the reach is capped.
    let (n, reach, cap) = match q {
        ShadowQuality::High => (4, 2.0, 320.0),
        _ => (3, 1.6, 220.0),
    };
    CascadeShadowConfigBuilder {
        num_cascades: n,
        minimum_distance: 0.1,
        first_cascade_far_bound: (distance * 0.45).clamp(5.0, 120.0),
        maximum_distance: (distance * reach).clamp(50.0, cap),
        overlap_proportion: 0.2,
    }
    .build()
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

/// Sunlight color after passing through the air, normalized to its brightest channel, and its
/// relative brightness.
fn sun_tint(elev: f32) -> (Vec3, f32) {
    let alt = elev.clamp(-0.05, 1.0).asin().to_degrees();
    // Kasten and Young's relative air mass.
    let airmass = 1.0 / (elev.max(-0.02) + 0.50572 * (alt + 6.07995).max(0.5).powf(-1.6364)).max(0.03);
    let beta = Vec3::new(0.022, 0.055, 0.13);
    let t = Vec3::new(
        (-beta.x * airmass).exp(),
        (-beta.y * airmass).exp(),
        (-beta.z * airmass).exp(),
    );
    let noon = Vec3::new((-beta.x).exp(), (-beta.y).exp(), (-beta.z).exp());
    let rel = t / noon;
    let m = rel.max_element().max(1e-4);
    (rel / m, (rel.x * 0.3 + rel.y * 0.6 + rel.z * 0.1).min(1.0))
}

const WAVE_SPREAD: [f32; 8] = [0.0, 0.62, -0.51, 1.15, -1.05, 0.31, -1.5, 1.7];
/// Fixed wavelengths, m. Changing them with the wind would make distant waves slide.
const WAVE_LEN: [f32; 8] = [37.0, 28.5, 22.0, 16.5, 12.0, 8.8, 6.4, 4.6];
const WAVE_WEIGHT: [f32; 8] = [1.0, 0.9, 0.8, 0.7, 0.65, 0.6, 0.55, 0.5];

#[allow(clippy::too_many_arguments)]
fn update_env(
    time: Res<Time>,
    snap: Res<Snap>,
    over: Res<VisualOverride>,
    settings: Res<GraphicsSettings>,
    cam: Res<OrbitCam>,
    mut env: ResMut<Env>,
    gpu: Res<EnvGpu>,
    queue: Res<RenderQueue>,
    light: Single<(&mut DirectionalLight, &mut Transform, &mut CascadeShadowConfig), With<SkyLight>>,
    mut last_light: Local<f64>,
    mut ambient: ResMut<GlobalAmbientLight>,
    mut clear: ResMut<ClearColor>,
    view: Single<(&mut DistanceFog, &mut ColorGrading, &mut EnvironmentMapLight), With<MainCamera>>,
    mut fill: ResMut<SkyFill>,
    mut images: ResMut<Assets<Image>>,
) {
    let _cost = crate::FrameCost::start("update_env");
    let (mut fog, mut grading, mut fill_light) = view.into_inner();
    let env = &mut *env;
    let dt = time.delta_secs().min(0.1);
    let w = &snap.0.weather;
    let p = &snap.0.params;
    let valid = Vec3::from_array(w.sun_dir).length_squared() > 0.5;

    // Targets: the sim's weather unless overridden.
    let tod = over.time_of_day.or(valid.then_some(w.time_of_day));
    let target_sun = tod.map(|t| Vec3::from_array(weather::sun_direction(t.rem_euclid(1.0))));
    let sim_wind = Vec2::from_array(w.wind);
    let (cloud, rain, storm, wind) = match over.weather {
        Some(preset) => {
            let (c, r, s, speed) = preset.values();
            let dir = if sim_wind.length() > 0.1 { sim_wind.normalize() } else { Vec2::new(0.9, 0.44) };
            (c, r, s, dir * speed)
        }
        None if valid => (w.cloud, w.rain, w.storm, sim_wind),
        None => (env.cloud, env.rain, env.storm, env.wind),
    };

    let new_world = snap.0.world_epoch != env.epoch && valid;
    if !env.ready || new_world {
        // Jump straight to the first real weather instead of fading in from defaults.
        if let Some(s) = target_sun {
            env.sun_dir = s;
            env.cloud = cloud;
            env.rain = rain;
            env.storm = storm;
            env.wind = wind;
            env.wetness = rain;
            env.time = 0.0;
            env.cloud_offset = bevy::math::DVec2::ZERO;
            env.ready = valid || over.time_of_day.is_some();
            if valid {
                env.epoch = snap.0.world_epoch;
            }
        }
    }
    let k = 1.0 - (-dt / 0.4).exp();
    if let Some(s) = target_sun {
        env.sun_dir = (env.sun_dir + (s - env.sun_dir) * k).normalize_or(s);
    }
    env.cloud += (cloud - env.cloud) * k;
    env.rain += (rain - env.rain) * k;
    env.storm += (storm - env.storm) * k;
    let kw = 1.0 - (-dt / 1.0).exp();
    env.wind += (wind - env.wind) * kw;
    let wet_tau = if env.rain > env.wetness { 6.0 } else { 25.0 };
    env.wetness += (env.rain - env.wetness) * (1.0 - (-dt / wet_tau).exp());
    env.time = (env.time + dt) % TIME_WRAP;
    let wind_now = env.wind;
    env.cloud_offset = (env.cloud_offset - (wind_now * dt * 4.0).as_dvec2()) % CLOUD_WRAP;
    // Rain falls by the integral of its speed, so a change of wind or storm changes how fast the
    // streaks move, not where they are. Wrapped to the far streaks' box, a whole number of near ones.
    let fall = crate::weather_fx::rain_velocity(env.wind, env.storm).as_dvec3() * dt as f64;
    let rain_box = crate::weather_fx::RAIN_BOX.as_dvec3() * crate::weather_fx::RAIN_FAR as f64;
    env.rain_fall = (env.rain_fall + fall).rem_euclid(rain_box);
    env.rain_time = (env.rain_time + dt as f64) % crate::weather_fx::RAIN_EXTRA_PERIOD;

    let sun = env.sun_dir;
    let elev = sun.y;
    let daylight = weather::daylight(elev);
    let overcast = smoothstep(0.45, 1.0, env.cloud);
    let storm = env.storm;
    let flash = env.flash;
    let exposure = bevy::camera::Exposure::default().exposure();

    // Sun and moon.
    let (tint, sun_lum) = sun_tint(elev);
    // How near sunrise or sunset it is. A low sun is a deeper orange than the air alone makes it.
    let warm = (1.0 - smoothstep(0.02, 0.4, elev)) * smoothstep(-0.2, -0.02, elev);
    let tint = tint.powf(1.0 + 0.4 * warm);
    let sun_vis = smoothstep(-0.03, 0.1, elev);
    let cloud_dim = (1.0 - 0.82 * env.cloud.powf(1.6)) * (1.0 - 0.3 * storm);
    let sun_lux = 8_800.0 * sun_vis * (0.3 + 0.7 * sun_lum) * cloud_dim;
    let moon = -sun;
    let moon_vis = smoothstep(0.03, 0.16, moon.y);
    // Silver rather than blue: the shadows keep the sky's blue, so the two differ in colour as well
    // as brightness and a night isn't all one teal.
    let moon_tint = Vec3::new(0.76, 0.80, 1.0);
    let moon_lux = 2_000.0 * moon_vis * (1.0 - 0.7 * env.cloud.powf(1.5));
    let use_sun = elev > -0.03;
    let (ldir, lcolor, lux) = if use_sun { (sun, tint, sun_lux) } else { (moon, moon_tint, moon_lux) };
    env.light_dir = ldir;
    let (mut dl, mut tf, mut casc) = light.into_inner();
    // Touch the light only when it really changes, and gradual changes at most every
    // `LIGHT_EVERY` seconds: a changed light makes Bevy redo its shadow cascades' visibility for
    // every caster, and with twenty thousand plants and bodies that's a hitch you can see (with
    // drifting clouds it came every couple of seconds).
    let since = time.elapsed_secs_f64() - *last_light;
    let old = dl.color.to_linear();
    let color_moved = (Vec3::new(old.red, old.green, old.blue) - lcolor).abs().max_element();
    let lux_moved = (dl.illuminance - lux).abs() / lux.max(1.0);
    let sudden = lux_moved > 0.25;
    if sudden || (since > LIGHT_EVERY && (lux_moved > 0.03 || color_moved > 0.01)) {
        dl.illuminance = lux;
        dl.color = Color::linear_rgb(lcolor.x, lcolor.y, lcolor.z);
        *last_light = time.elapsed_secs_f64();
    }
    // Its direction goes in steps too small to see (a degree at a time, every shadow on the island
    // jumped at once).
    let off = tf.forward().cross(-ldir).length() + if tf.forward().dot(-ldir) < 0.0 { 1.0 } else { 0.0 };
    let steps = SUN_STEP;
    if off > steps {
        let up = if ldir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        *tf = Transform::default().looking_to(-ldir, up);
    }
    let shadows_on = settings.shadows != ShadowQuality::Off;
    if dl.shadows_enabled != shadows_on {
        dl.shadows_enabled = shadows_on;
    }
    // Soft shadows: the penumbra grows with the light's size, a small bright disc in a clear sky
    // and the whole glowing cloud deck when it's overcast or stormy. Stepped, so the light (and
    // with it every caster's shadow visibility) changes only now and then.
    let soft = (settings.soft_shadows && shadows_on).then(|| {
        let cover = smoothstep(0.15, 1.0, env.cloud).max(storm);
        ((SOFT_CLEAR + (SOFT_OVERCAST - SOFT_CLEAR) * cover) * 2.0).round() / 2.0
    });
    if dl.soft_shadow_size != soft {
        dl.soft_shadow_size = soft;
    }
    // Rebuild cascades only when the zoom changes noticeably.
    let key = ((cam.distance.max(1.0).ln() * 12.0) as u32, settings.shadows as u32);
    if key != env.shadow_key {
        env.shadow_key = key;
        *casc = cascades(cam.distance, settings.shadows);
    }

    let shadows_reach = if shadows_on { casc.bounds.last().copied().unwrap_or(0.0) } else { 0.0 };

    // Sky colors, in display units. The sky stays lit a while after sunset.
    let sky_day = smoothstep(-0.2, 0.12, elev);
    let day_z = Vec3::new(0.065, 0.20, 0.64);
    let day_h = Vec3::new(0.46, 0.66, 0.92);
    let dusk_z = Vec3::new(0.09, 0.13, 0.38);
    let dusk_h = Vec3::new(0.34, 0.20, 0.29);
    let night_z = Vec3::new(0.003, 0.006, 0.020);
    let night_h = Vec3::new(0.020, 0.027, 0.058);
    // With the sun just under the horizon the glow is left to the low sky, and the rest goes blue.
    let sunk = 1.0 - smoothstep(-0.13, 0.03, elev);
    let dusk_z = mix3(dusk_z, Vec3::new(0.055, 0.115, 0.36), sunk);
    let dusk_h = mix3(dusk_h, Vec3::new(0.21, 0.23, 0.44), sunk);
    let clear_z = mix3(night_z, mix3(day_z, dusk_z, warm), sky_day);
    let clear_h = mix3(night_h, mix3(day_h, dusk_h, warm), sky_day);
    // Under a storm the deck overhead is dark and the distance paler, so the land stands out
    // against it instead of sinking into one murk.
    let grey_day = mix3(Vec3::new(0.56, 0.61, 0.68), Vec3::new(0.225, 0.295, 0.365), storm);
    let grey = mix3(night_h * 0.8, grey_day, sky_day);
    let mut zenith = mix3(clear_z, grey * (0.7 - 0.5 * storm), overcast);
    let mut horizon = mix3(clear_h, grey, overcast);
    let dusk = Vec3::new(0.98, 0.25, 0.025) * warm * (1.0 - overcast);
    // Lightning lights the clouds it's in (env.wgsl) far more than the air all around.
    let flash_light = Vec3::new(0.55, 0.6, 0.8) * flash * 0.3;
    zenith += flash_light;
    horizon += flash_light;
    let night = (1.0 - smoothstep(-0.2, 0.0, elev)) * (1.0 - overcast);

    // Ambient: a little from all around (bounced off the ground), and more from the sky above, so
    // shadows are filled with blue and undersides stay darker than tops. Dim by night, never black.
    let open_sky = 1.0 - overcast;
    let around_day = 230.0 * (1.0 + 0.2 * env.cloud) * (1.0 - 0.4 * storm);
    let around = 42.0 + (around_day - 42.0) * daylight + flash * 2500.0;
    let around_col = mix3(Vec3::new(1.0, 0.96, 0.84), Vec3::new(0.95, 0.78, 0.74), warm * open_sky);
    let around_col = mix3(Vec3::new(0.46, 0.54, 1.0), around_col, daylight);
    ambient.color = Color::linear_rgb(around_col.x, around_col.y, around_col.z);
    // Between sun and moon neither lights the land: the sky's afterglow has to, or dusk and dawn
    // would be darker than midnight.
    let twilight = smoothstep(-0.36, -0.1, elev) * (1.0 - smoothstep(0.0, 0.2, elev)) * (1.0 - 0.4 * overcast);
    let around = around + 45.0 * twilight;
    ambient.brightness = around;
    let above_day = 620.0 * (1.0 + 0.15 * env.cloud) * (1.0 - 0.42 * storm);
    let above = 105.0 + (above_day - 105.0) * daylight + 260.0 * twilight;
    let above_col = mix3(Vec3::new(0.58, 0.78, 1.12), Vec3::new(0.70, 0.66, 0.95), warm);
    let above_col = mix3(above_col, Vec3::new(0.80, 0.87, 1.0), overcast);
    let above_col = mix3(Vec3::new(0.44, 0.54, 1.08), above_col, daylight.max(0.6 * twilight));
    fill_light.intensity = above;
    let drawn = [
        above_col,
        Vec3::new(1.0, 0.48, 0.2) * (0.6 * warm * open_sky),
        Vec3::new(sun.x, 0.0, sun.z).normalize_or(Vec3::X),
    ];
    // Redrawn only when it would show.
    let moved = drawn.iter().zip(&fill.drawn).any(|(a, b)| (*a - *b).abs().max_element() > 0.01);
    if moved && let Some(image) = images.get_mut(&fill.image) {
        image.data = Some(fill_texels(drawn));
        fill.drawn = drawn;
    }

    // Fog: hazy far off, thick in rain and storms. It thickens some more as the camera comes down
    // among the trees, so the distance pales behind them there too, and thins out again for an
    // overview, which has to stay clear.
    let far_vis = 4500.0 * (1.0 - 0.5 * env.cloud) * (1.0 - 0.5 * env.rain) * (1.0 - 0.45 * storm);
    let near_vis = far_vis * (0.5 + 0.22 * storm);
    let vis = near_vis + (far_vis - near_vis) * smoothstep(20.0, 160.0, cam.distance);
    let density = 1.7308 / vis.max(80.0);
    let glow_k = (0.05 - 0.01 * warm) * (1.0 - overcast) * if use_sun { 1.0 } else { 0.5 };
    let glow_exp = 8.0 + 20.0 * smoothstep(0.0, 0.5, ldir.y);
    let haze = horizon + dusk * 0.25;
    fog.color = Color::linear_rgb(haze.x, haze.y, haze.z);
    fog.falloff = FogFalloff::ExponentialSquared { density };
    fog.directional_light_color = Color::linear_rgba(glow_k, glow_k, glow_k, 1.0);
    fog.directional_light_exponent = glow_exp;
    clear.0 = Color::linear_rgb(horizon.x, horizon.y, horizon.z);

    // Moonlight reads blue and pale; low suns rich.
    let dark = 1.0 - smoothstep(-0.25, -0.04, elev);
    grading.global.post_saturation = (1.0 + 0.12 * warm - 0.37 * dark) * (1.0 - 0.04 * storm);
    grading.global.temperature = -0.10 * dark;

    // Waves: longer and steeper with the wind, phases advancing in wall time.
    let speed = env.wind.length();
    let wdir = if speed > 0.05 { env.wind / speed } else { Vec2::X };
    let sea = smoothstep(1.0, 17.0, speed).max(storm);
    // The wind sets the longest waves present; longer ones fade out instead of changing length.
    let peak = 7.0 + 30.0 * sea;
    let steep = 0.05 + 0.08 * sea;
    let mut waves = [Vec4::ZERO; 8];
    let mut amps = [0.0f32; 8];
    for i in 0..8 {
        let len = WAVE_LEN[i];
        let kk = std::f32::consts::TAU / len;
        let over_peak = (len / peak).ln().max(0.0);
        let present = (-over_peak * over_peak / (2.0 * 0.35 * 0.35)).exp();
        // Turning a wave turns it about the middle of the map, sweeping it past far out: each keeps
        // to a fixed heading and dies down before taking the next (as water.wgsl's `heading`).
        let step = std::f32::consts::TAU / 12.0;
        let at = wdir.to_angle() / step + i as f32 * 0.618;
        let x = 2.0 * at.rem_euclid(1.0) - 1.0;
        let d = Vec2::from_angle((at.floor() + 0.5 - i as f32 * 0.618) * step + WAVE_SPREAD[i]);
        let omega = (9.81 * kk).sqrt();
        env.wave_phase[i] = (env.wave_phase[i] + omega * dt) % std::f32::consts::TAU;
        waves[i] = Vec4::new(d.x, d.y, kk, env.wave_phase[i]);
        amps[i] = steep * len / std::f32::consts::TAU * WAVE_WEIGHT[i] * 0.8 * present * 1.18 * (1.0 - x.powi(4));
    }
    env.wave_crest = amps.iter().sum();
    env.waves = waves;
    env.wave_amps = amps;

    // Stars turn with the sun around the celestial pole.
    let lat = 0.5f32;
    let axis = Vec3::new(0.0, -lat.sin(), lat.cos());
    let hour = (sun.y / lat.cos()).atan2(sun.x);

    let sun_disp = tint * sun_lux * exposure;
    let moon_disp = moon_tint * moon_lux * exposure;
    let light_disp = lcolor * lux * exposure;
    let amb_disp = (around_col * around + above_col * above * 0.5) * exposure;
    let t = &snap.0.terrain;
    let u = EnvUniform {
        sun: sun.extend(sun_vis),
        sun_color: sun_disp.extend(daylight),
        moon: moon.extend(moon_vis),
        moon_color: moon_disp.extend(night),
        light: ldir.extend(shadows_reach),
        zenith: zenith.extend(0.0),
        horizon: horizon.extend(density),
        ambient: amb_disp.extend(flash),
        weather: Vec4::new(env.cloud, env.rain, env.storm, env.wetness),
        wind: Vec4::new(env.wind.x, env.wind.y, env.cloud_offset.x as f32, env.cloud_offset.y as f32),
        world: Vec4::new(p.water_level, t.size, t.res as f32, p.terrain_height),
        sea: Vec4::new(0.35 + 0.5 * sea, sea, smoothstep(0.3, 0.8, sea), 0.0),
        stars: axis.extend(hour),
        flash_dir: env.flash_dir.extend(0.0),
        fog_sun: (light_disp * glow_k).extend(glow_exp),
        misc: Vec4::new(settings.clouds as u32 as f32, settings.sway as u32 as f32, 0.0, env.time),
        rain: env.rain_fall.as_vec3().extend(env.rain_time as f32),
        dusk: dusk.extend(warm * (1.0 - overcast)),
        waves,
        wave_amp: [
            Vec4::new(amps[0], amps[1], amps[2], amps[3]),
            Vec4::new(amps[4], amps[5], amps[6], amps[7]),
        ],
    };
    let mut bytes = encase::StorageBuffer::new(Vec::<u8>::new());
    if bytes.write(&u).is_ok() {
        queue.write_buffer(&gpu.buffer, 0, &bytes.into_inner());
    }
}

fn apply_settings(
    mut commands: Commands,
    settings: Res<GraphicsSettings>,
    camera: Single<(Entity, Has<Bloom>), With<MainCamera>>,
    mut map: ResMut<DirectionalLightShadowMap>,
) {
    if !settings.is_changed() {
        return;
    }
    let (e, has_bloom) = *camera;
    if settings.bloom && !has_bloom {
        commands.entity(e).insert(crate::camera::bloom());
    } else if !settings.bloom && has_bloom {
        commands.entity(e).remove::<Bloom>();
    }
    let size = if settings.shadows == ShadowQuality::Low { 2048 } else { 4096 };
    if map.size != size {
        map.size = size;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sky fill is brightest from above, and each cube face faces the way Bevy looks it up.
    #[test]
    fn sky_fill_faces() {
        let light = [Vec3::splat(0.5), Vec3::ONE, Vec3::Z];
        let texels = fill_texels(light);
        assert_eq!(texels.len(), (FILL_RES * FILL_RES * 6 * 8) as usize);
        let mean = |face: usize| {
            let n = (FILL_RES * FILL_RES) as usize;
            (0..n)
                .map(|i| {
                    let at = (face * n + i) * 8;
                    half::f16::from_le_bytes([texels[at], texels[at + 1]]).to_f32()
                })
                .sum::<f32>()
                / n as f32
        };
        // +y over -y; and world +z, which is the cube's -z face (5), toward the glow.
        assert!(mean(2) > mean(3) + 0.2);
        assert!(mean(5) > mean(4) + 0.4);
    }
}
