#![forbid(unsafe_code)]
//! One camera-relative planet. Add a material to newly spawned PlanetTile entities.

use bevy_app::{App, Plugin, Update};
use bevy_asset::{Assets, Handle, RenderAssetUsages};
use bevy_ecs::prelude::*;
use bevy_math::{DVec3, Quat, Vec3};
use bevy_mesh::{Indices, Mesh, Mesh3d, PrimitiveTopology};
use bevy_transform::components::Transform;
use farlamp_planet::chunk::{self, QUADS, Quarter, SIDE, VERTS};
use farlamp_planet::tree::{Eye, Tree};
use std::collections::BTreeMap;
use std::sync::Arc;

#[cfg(feature = "render")]
pub mod gpu;

pub use bevy_camera as camera;
pub use farlamp_planet::{Relief, Skin, Stone, cube::Node, tree::Globe};
pub use rayon::ThreadPool;
#[cfg(feature = "render")]
pub use {bevy_light as light, bevy_render as render};

#[derive(Resource, Clone, Copy)]
pub struct PlanetView {
    /// Planet-local position and predicted displacement in metres.
    pub at: DVec3,
    pub ahead: DVec3,
    /// Subtract this before the conversion to Bevy's f32 transforms.
    pub origin: DVec3,
    /// Bevy axes: -Z forward, +Y up.
    pub rotation: Quat,
    pub vertical_fov: f32,
    pub viewport: [u32; 2],
}

impl PlanetView {
    /// Convert a planet-local Farlamp view, retaining its world axes (+Z north).
    /// Bevy looks down local -Z. Both origin and predicted displacement are in metres.
    pub fn from_view(view: &farlamp_camera::View, origin: DVec3, ahead: DVec3) -> Self {
        let axes = bevy_math::Mat3::from_cols(view.right, view.up, -view.forward);
        Self {
            at: view.eye,
            origin,
            ahead,
            rotation: Quat::from_mat3(&axes).normalize(),
            vertical_fov: 2.0 * view.tan.y.atan(),
            viewport: view.size.to_array(),
        }
    }

    /// Camera pose in the same rebased frame as the tile transforms.
    pub fn camera_transform(&self) -> Transform {
        Transform::from_rotation(self.rotation).with_translation((self.at - self.origin).as_vec3())
    }

    fn eye(self) -> Option<Eye> {
        let [width, height] = self.viewport;
        if width == 0
            || height == 0
            || !self.at.is_finite()
            || self.at.length_squared() == 0.0
            || !self.origin.is_finite()
            || !self.ahead.is_finite()
            || !self.rotation.is_normalized()
            || !(self.vertical_fov > 0.0 && self.vertical_fov < std::f32::consts::PI)
        {
            return None;
        }
        let y = (self.vertical_fov * 0.5).tan();
        Some(Eye {
            world: 0,
            at: self.at,
            soon: self.at + self.ahead,
            right: self.rotation * Vec3::X,
            up: self.rotation * Vec3::Y,
            forward: self.rotation * Vec3::NEG_Z,
            tan: [y * width as f32 / height as f32, y],
            sharp: f64::from(height) / (2.0 * f64::from(y)),
        })
    }
}

#[derive(Component, Clone, Copy, Debug)]
pub struct PlanetTile {
    pub node: Node,
    pub centre: DVec3,
}

#[derive(Default, Resource, Debug)]
pub struct LodStats {
    pub settled: bool,
    pub visible: usize,
    pub max_level: u8,
    pub cached_meshes: usize,
    pub families_uploaded: usize,
}

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlanetStreaming;

pub struct PlanetLodPlugin {
    pub globe: Globe,
    pub relief: Arc<dyn Relief>,
    pub workers: Arc<ThreadPool>,
}

struct Streaming {
    tree: Tree,
    // A family slot is recycled by the terrain scheduler. Replace all four handles together.
    meshes: BTreeMap<u32, (Node, Handle<Mesh>)>,
}

impl Plugin for PlanetLodPlugin {
    fn build(&self, app: &mut App) {
        assert!(self.globe.radius.is_finite() && self.globe.radius > 0.0);
        assert!((1..=24).contains(&self.globe.finest));
        assert!(app.is_plugin_added::<bevy_asset::AssetPlugin>(), "add AssetPlugin before PlanetLodPlugin");
        assert!(app.is_plugin_added::<bevy_mesh::MeshPlugin>(), "add MeshPlugin before PlanetLodPlugin");
        let tree = Tree::new(self.relief.clone(), vec![self.globe.clone()], self.workers.clone());
        app.insert_non_send(Streaming { tree, meshes: BTreeMap::new() })
            .init_resource::<LodStats>()
            .add_systems(Update, stream.in_set(PlanetStreaming));
    }
}

const UPLOAD_BUDGET: usize = 4;

fn stream(
    mut commands: Commands,
    state: NonSendMut<Streaming>,
    view: Option<Res<PlanetView>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut tiles: Query<(Entity, &PlanetTile, &mut Transform)>,
    mut stats: ResMut<LodStats>,
) {
    let Some(view) = view else {
        for (entity, _, _) in &mut tiles {
            commands.entity(entity).despawn();
        }
        *stats = LodStats { cached_meshes: state.meshes.len(), ..Default::default() };
        return;
    };
    let Some(eye) = view.eye() else {
        stats.settled = false;
        stats.families_uploaded = 0;
        return;
    };
    let state = state.into_inner();
    let radius = state.tree.globe(0).radius;
    let arrivals = state.tree.arrivals(UPLOAD_BUDGET);
    stats.families_uploaded = arrivals.len();
    for (slot, family) in arrivals {
        for (i, quarter) in family.quarters.iter().enumerate() {
            let node = family.of.child(i as u8);
            let mesh = meshes.add(tile_mesh(quarter, node.metres(radius) / QUADS as f64, radius));
            state.meshes.insert(slot * 4 + i as u32, (node, mesh));
        }
    }

    let mut pieces = Vec::new();
    state.tree.choose(&eye, 0.0, true, &mut pieces);
    state.tree.send();
    let mut wanted: BTreeMap<_, _> = pieces.into_iter().filter(|p| p.on_screen).map(|p| (p.node, p)).collect();
    stats.settled = state.tree.settled();
    stats.visible = wanted.len();
    stats.max_level = wanted.keys().map(|n| n.level).max().unwrap_or(0);
    stats.cached_meshes = state.meshes.len();

    for (entity, tile, mut transform) in &mut tiles {
        if wanted.remove(&tile.node).is_some() {
            let position = (tile.centre - view.origin).as_vec3();
            if transform.translation != position {
                transform.translation = position;
            }
        } else {
            commands.entity(entity).despawn();
        }
    }
    for (node, piece) in wanted {
        let (key, mesh) = &state.meshes[&piece.place];
        debug_assert_eq!(node, *key);
        let centre = piece.extent.centre;
        commands.spawn((
            PlanetTile { node, centre },
            Mesh3d(mesh.clone()),
            Transform::from_translation((centre - view.origin).as_vec3()),
        ));
    }
}

fn decode_normal(packed: u32) -> Vec3 {
    let x = packed as i16 as f32 / 32767.0;
    let y = (packed >> 16) as i16 as f32 / 32767.0;
    let z = 1.0 - x.abs() - y.abs();
    let t = (-z).max(0.0);
    Vec3::new(x - t * x.signum(), y - t * y.signum(), z).normalize()
}

fn tile_mesh(quarter: &Quarter, spacing: f64, radius: f64) -> Mesh {
    let len = VERTS + 4 * SIDE;
    let mut positions = Vec::with_capacity(len);
    let mut normals = Vec::with_capacity(len);
    let mut colours = Vec::with_capacity(len);
    for v in &quarter.verts {
        positions.push(v.at);
        normals.push(decode_normal(v.normal).to_array());
        let [r, g, b, _] = v.colour.to_le_bytes();
        let linear = |c: u8| (f32::from(c) / 255.0).powi(2);
        colours.push([linear(r), linear(g), linear(b), 1.0]);
    }
    // The engine's topology references a separate ring of skirt vertices.
    let depth = (spacing * 0.05 + spacing * spacing / radius).min(radius * 0.25);
    for edge in 0..4 {
        for i in 0..SIDE {
            let source = [i, i * SIDE + QUADS, QUADS * SIDE + i, i * SIDE][edge];
            let at = DVec3::from(Vec3::from(positions[source]));
            let inward = (quarter.centre + at).normalize_or_zero() * depth;
            positions.push((at - inward).as_vec3().to_array());
            normals.push(normals[source]);
            colours.push(colours[source]);
        }
    }
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colours)
        .with_inserted_indices(Indices::U16(chunk::triangles(1)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn normal_roundtrip_both_hemispheres() {
        for n in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::NEG_Z, Vec3::new(-0.1, 0.2, -0.8).normalize()] {
            assert!(decode_normal(chunk::octahedral(n)).abs_diff_eq(n, 0.0001));
        }
    }
}
