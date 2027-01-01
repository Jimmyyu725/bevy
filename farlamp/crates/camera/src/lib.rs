//! Camera-relative projection, picking and clipping for large scenes.
use glam::{DVec3, Vec2, Vec3};

pub mod view;
pub use view::View;

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub pos: DVec3,
    /// Looks along `forward`; `up` need not be square to it.
    pub forward: Vec3,
    pub up: Vec3,
    /// Height of the view in radians.
    pub fov: f32,
    /// Nearest distance that is drawn, metres. There is no farthest.
    pub near: f32,
}

/// How a point of the frame lands on the screen; the interface uses it for markers and picking.
#[derive(Clone, Copy, Debug)]
pub struct Lens {
    pub camera: Camera,
    /// Size of the view in points.
    pub size: Vec2,
}

impl Lens {
    fn axes(&self) -> (Vec3, Vec3, Vec3) {
        let f = self.camera.forward.normalize_or(Vec3::X);
        let r = f.cross(self.camera.up).normalize_or(f.any_orthonormal_vector());
        (f, r, r.cross(f))
    }

    /// Screen place in points from the top left, and the distance in front of the camera. None if it is behind.
    pub fn project(&self, p: DVec3) -> Option<(Vec2, f64)> {
        let d = p - self.camera.pos;
        let (f, r, u) = self.axes();
        let z = d.dot(f.as_dvec3());
        if z <= f64::from(self.camera.near) {
            return None;
        }
        let k = 0.5 * f64::from(self.size.y) / f64::from(0.5 * self.camera.fov).tan();
        let x = d.dot(r.as_dvec3()) / z * k;
        let y = d.dot(u.as_dvec3()) / z * k;
        Some((Vec2::new(0.5 * self.size.x + x as f32, 0.5 * self.size.y - y as f32), z))
    }

    /// The direction into the scene under a place on the screen.
    pub fn ray(&self, at: Vec2) -> Vec3 {
        let (f, r, u) = self.axes();
        let k = (0.5 * self.camera.fov).tan() / (0.5 * self.size.y);
        (f + r * ((at.x - 0.5 * self.size.x) * k) - u * ((at.y - 0.5 * self.size.y) * k)).normalize()
    }

    /// How many points a length of `metres` covers at a distance.
    pub fn points(&self, metres: f64, distance: f64) -> f32 {
        (metres / distance.max(1e-6) * 0.5 * f64::from(self.size.y) / f64::from(0.5 * self.camera.fov).tan()) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ray_goes_back_through_the_point_it_came_from() {
        let camera = Camera {
            pos: DVec3::new(1e7, 5.0, -3.0),
            forward: Vec3::new(0.3, 1.0, 0.2),
            up: Vec3::Z,
            fov: 1.0,
            near: 0.1,
        };
        let lens = Lens { camera, size: Vec2::new(1512.0, 950.0) };
        let p = camera.pos + DVec3::new(20.0, 90.0, 10.0);
        let (at, z) = lens.project(p).unwrap();
        assert!(z > 0.0);
        let d = lens.ray(at);
        assert!(d.dot((p - camera.pos).as_vec3().normalize()) > 0.999_999);
        assert!(lens.project(camera.pos - DVec3::new(20.0, 90.0, 10.0)).is_none());
    }
}
