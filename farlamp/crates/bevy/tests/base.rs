#[test]
fn bare_app_has_no_planet_mesh() {
    let mut app = bevy_app::App::new();
    app.update();
    let world = app.world_mut();
    let mut q = world.query::<&bevy_mesh::Mesh3d>();
    assert_eq!(q.iter(world).count(), 0);
}
