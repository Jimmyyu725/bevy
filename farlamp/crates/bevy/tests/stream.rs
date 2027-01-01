use bevy_app::App;
use bevy_asset::Assets;
use bevy_math::DVec3;
use bevy_mesh::{Mesh, Mesh3d};
use bevy_transform::components::Transform;
use farlamp_bevy::*;
use std::{
    collections::BTreeSet,
    time::{Duration, Instant},
};

#[path = "../examples/support/mod.rs"]
mod support;
use support::*;

fn settle(app: &mut App) -> (usize, u8) {
    let start = Instant::now();
    loop {
        app.update();
        let stats = app.world().resource::<LodStats>();
        assert!(stats.families_uploaded <= 4);
        if stats.settled {
            assert!(stats.visible > 0);
            eprintln!(
                "settled: visible={}, max_level={}, cached={}",
                stats.visible, stats.max_level, stats.cached_meshes
            );
            return (stats.visible, stats.max_level);
        }
        assert!(start.elapsed() < Duration::from_secs(30), "{stats:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn approach_and_retreat_reuse_tile_handles_and_validate_meshes() {
    let mut app = setup();
    let far = settle(&mut app);
    let far_ids = |app: &mut App| {
        let world = app.world_mut();
        let mut query = world.query::<(&PlanetTile, &Mesh3d)>();
        query.iter(world).map(|(tile, mesh)| (tile.node, mesh.0.id())).collect::<BTreeSet<_>>()
    };
    let ids = far_ids(&mut app);
    app.insert_resource(view(1.1 * RADIUS));
    let near = settle(&mut app);
    assert!(near.1 > far.1);
    {
        let world = app.world_mut();
        let mut q = world.query::<(&PlanetTile, &Mesh3d, &Transform)>();
        let assets = world.resource::<Assets<Mesh>>();
        let mut nodes = BTreeSet::new();
        for (tile, handle, transform) in q.iter(world) {
            assert!(nodes.insert(tile.node));
            assert_eq!(transform.translation, (tile.centre - view(1.1 * RADIUS).origin).as_vec3());
            let mesh = assets.get(&handle.0).unwrap();
            assert_eq!(mesh.count_vertices(), 725);
            assert!(mesh.indices().unwrap().iter().all(|idx| idx < 725));
            assert_eq!(mesh.indices().unwrap().len(), 4032);
            assert!(mesh.contains_attribute(Mesh::ATTRIBUTE_NORMAL));
            assert!(mesh.contains_attribute(Mesh::ATTRIBUTE_COLOR));
        }
        assert_eq!(nodes.len(), near.0);
    }
    app.insert_resource(view(16.0 * RADIUS));
    assert_eq!(settle(&mut app), far);
    assert_eq!(far_ids(&mut app), ids);
}

#[test]
fn rebase_suspend_resume_and_detach() {
    let mut app = setup();
    let (count, _) = settle(&mut app);
    let mut v = view(16.0 * RADIUS);
    v.origin += DVec3::X * 1024.0;
    app.insert_resource(v);
    app.update();
    let world = app.world_mut();
    let mut q = world.query::<(&PlanetTile, &Transform)>();
    assert_eq!(q.iter(world).count(), count);
    for (tile, transform) in q.iter(world) {
        assert_eq!(transform.translation, (tile.centre - v.origin).as_vec3());
    }
    v.viewport = [0, 0];
    app.insert_resource(v);
    app.update();
    assert!(!app.world().resource::<LodStats>().settled);
    assert_eq!(q.iter(app.world()).count(), count);
    app.world_mut().remove_resource::<PlanetView>();
    app.update();
    assert_eq!(q.iter(app.world()).count(), 0);
    app.insert_resource(view(16.0 * RADIUS));
    assert_eq!(settle(&mut app).0, count);
}

#[test]
fn a_camera_turn_replaces_visible_tiles_and_keeps_the_same_cache() {
    let mut app = setup();
    let (count, _) = settle(&mut app);
    let previous = app.world().resource::<LodStats>().cached_meshes;
    let mut v = view(16.0 * RADIUS);
    v.rotation = bevy_math::Quat::from_rotation_y(std::f32::consts::PI);
    app.insert_resource(v);
    app.update();
    assert_eq!(app.world().resource::<LodStats>().visible, 0);
    assert_eq!(app.world().resource::<LodStats>().cached_meshes, previous);
    app.insert_resource(view(16.0 * RADIUS));
    assert_eq!(settle(&mut app).0, count);
}

#[test]
fn orbital_camera_tracks_the_same_surface_in_both_engines() {
    use bevy_math::Vec3;
    use bevy_transform::components::GlobalTransform;
    use camera::{CameraProjection, PerspectiveProjection};
    use farlamp_camera::{Camera, View};
    use farlamp_orbit::Conic;

    let mut app = setup();
    let (mu, peri, apo) = (1.0e10, 1.1 * RADIUS, 16.0 * RADIUS);
    let speed = (mu * (2.0 / peri - 2.0 / (peri + apo))).sqrt();
    let orbit = Conic::from_state(mu, DVec3::X * peri, DVec3::Y * speed, 0.0).unwrap();
    let half = orbit.period() * 0.5;
    let crossing = orbit.time_rising_through(4.0 * RADIUS, 0.0).unwrap();
    let mut levels = Vec::new();
    for t in [-half, -crossing, 0.0, crossing, half] {
        let pos = orbit.position(t);
        let cam = Camera { pos, forward: -pos.normalize().as_vec3(), up: Vec3::Z, fov: 1.0, near: 0.1 };
        let view = View::new(&cam, [1280, 720], t);
        // Exercise a non-zero camera translation and a moving floating origin.
        let origin = pos.round() - DVec3::new(1024.0, -512.0, 128.0);
        let v = PlanetView::from_view(&view, origin, orbit.position(t + 0.1) - pos);
        assert!((v.rotation * Vec3::NEG_Z).dot(view.forward) > 0.99999);
        assert!((v.rotation * Vec3::Y).dot(view.up) > 0.99999);
        let mut bevy = camera::Camera::default();
        bevy.computed.clip_from_view = PerspectiveProjection {
            fov: v.vertical_fov,
            aspect_ratio: v.viewport[0] as f32 / v.viewport[1] as f32,
            near: cam.near,
            far: 2.0e6,
            ..Default::default()
        }
        .get_clip_from_view();
        let pose = GlobalTransform::from(v.camera_transform());
        app.insert_resource(v);
        let (count, level) = settle(&mut app);
        levels.push(level);
        eprintln!("orbit={:.1}R visible={count} level={level}", pos.length() / RADIUS);
        let world = app.world_mut();
        let mut tiles = world.query::<(&PlanetTile, &Transform)>();
        let mut compared = 0;
        for (tile, transform) in tiles.iter(world) {
            assert_eq!(transform.translation, (tile.centre - origin).as_vec3());
            let relative = view.relative(tile.centre);
            if relative.dot(view.forward) <= cam.near {
                continue;
            }
            let expected = view.clip.project_point3(relative);
            let actual = bevy.world_to_ndc(&pose, transform.translation).unwrap();
            assert!(actual.abs_diff_eq(expected, 2.0e-5), "{actual:?} vs {expected:?}");
            compared += 1;
        }
        assert!(compared > 0);
    }
    assert!(levels[0] < levels[1] && levels[1] < levels[2]);
    assert!(levels[2] > levels[3] && levels[3] > levels[4]);
    assert_eq!(levels[0], levels[4]);
}
