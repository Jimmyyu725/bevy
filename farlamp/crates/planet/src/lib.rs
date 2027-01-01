//! Cubed-sphere terrain streaming. Applications supply the surface via [Relief].
use glam::DVec3;

pub mod chunk;
pub mod cube;
pub mod folds;
pub mod noise;
pub mod tree;
pub use chunk::Relief;
pub use farlamp_camera::View;
pub type Rgb = [f32; 3];

/// How a spot of ground looks from close by and from far away.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Skin {
    pub colour: Rgb,
    /// 0 dull to 1 mirror.
    pub shine: f32,
    pub glow: Rgb,
}

/// A loose thing on the ground, always the same for the same place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stone {
    /// Caller-defined kind of object.
    pub kind: usize,
    pub dir: DVec3,
    pub size: f32,
    /// Turn about the upright, radians, and a number of its own for its shape.
    pub turn: f32,
    pub seed: u32,
}

/// Degrees north and east of a direction.
pub fn lat_lon(dir: DVec3) -> (f64, f64) {
    (dir.z.clamp(-1.0, 1.0).asin().to_degrees(), dir.y.atan2(dir.x).to_degrees())
}

/// The direction of a place given in degrees north and east.
pub fn direction(lat: f64, lon: f64) -> DVec3 {
    let (slat, clat) = lat.to_radians().sin_cos();
    let (slon, clon) = lon.to_radians().sin_cos();
    DVec3::new(clat * clon, clat * slon, slat)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_come_back() {
        for (lat, lon) in [(0.0, 0.0), (45.0, 90.0), (-30.0, -170.0), (89.0, 12.0)] {
            let (a, b) = lat_lon(direction(lat, lon));
            assert!((a - lat).abs() < 1e-9 && (b - lon).abs() < 1e-9);
        }
    }
}
