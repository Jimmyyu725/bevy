use bevy_app::App;
use bevy_math::{DVec3, Quat};
use farlamp_bevy::*;
use std::sync::Arc;

pub const RADIUS: f64 = 50_000.0;
struct Surface;
impl Relief for Surface {
    fn height(&self, _: usize, dir: DVec3, _: f64) -> f64 {
        100.0 * dir.y * dir.z
    }
    fn skin(&self, _: usize, _: DVec3, _: f64, _: f32, _: f64) -> Skin {
        Skin { colour: [0.5, 0.25, 0.125], ..Default::default() }
    }
    fn highest(&self, _: usize) -> f64 {
        100.0
    }
    fn litter(&self, _: usize, _: DVec3, _: f64, _: f64) -> Vec<Stone> {
        vec![]
    }
}
pub fn view(distance: f64) -> PlanetView {
    PlanetView {
        at: DVec3::Z * distance,
        origin: DVec3::Z * distance,
        ahead: DVec3::ZERO,
        rotation: Quat::IDENTITY,
        vertical_fov: 1.0,
        viewport: [1280, 720],
    }
}
pub fn setup() -> App {
    let mut app = App::new();
    app.add_plugins((bevy_app::TaskPoolPlugin::default(), bevy_asset::AssetPlugin::default(), bevy_mesh::MeshPlugin))
        .insert_resource(view(16.0 * RADIUS))
        .add_plugins(PlanetLodPlugin {
            globe: Globe {
                radius: RADIUS,
                lowest: -100.0,
                highest: 100.0,
                finest: 5,
                has_ground: true,
                ..Default::default()
            },
            relief: Arc::new(Surface),
            workers: Arc::new(rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap()),
        });
    app
}
