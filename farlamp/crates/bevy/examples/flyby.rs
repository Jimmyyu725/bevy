mod support;
use bevy_math::{DVec3, Vec3};
use farlamp_bevy::{LodStats, PlanetView};
use farlamp_camera::{Camera, View};
use farlamp_orbit::Conic;
use std::time::{Duration, Instant};
use support::*;

fn main() {
    let mut app = setup();
    // Five samples of the same ellipse, from apoapsis through periapsis and back.
    let (mu, peri, apo) = (1.0e10, 1.1 * RADIUS, 16.0 * RADIUS);
    let speed = (mu * (2.0 / peri - 2.0 / (peri + apo))).sqrt();
    let orbit = Conic::from_state(mu, DVec3::X * peri, DVec3::Y * speed, 0.0).expect("elliptic orbit");
    let half_period = orbit.period() * 0.5;
    let crossing = orbit.time_rising_through(4.0 * RADIUS, 0.0).expect("intermediate radius");
    for t in [-half_period, -crossing, 0.0, crossing, half_period] {
        let pos = orbit.position(t);
        let distance = pos.length() / RADIUS;
        let camera = Camera { pos, forward: -pos.normalize().as_vec3(), up: Vec3::Z, fov: 1.0, near: 0.1 };
        let frame = View::new(&camera, [1280, 720], t);
        app.insert_resource(PlanetView::from_view(&frame, pos, orbit.position(t + 0.1) - pos));
        let start = Instant::now();
        loop {
            app.update();
            let stats = app.world().resource::<LodStats>();
            if stats.settled {
                assert!(stats.visible > 0);
                println!(
                    "distance={distance:.1}R visible={} level={} cached={}",
                    stats.visible, stats.max_level, stats.cached_meshes
                );
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(30), "{stats:?}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}
