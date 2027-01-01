//! The camera of one frame, ready for the card: everything is relative to the eye, so that nothing jitters however far
//! from the origin the scene lies.

use crate::Camera;
use glam::{DVec3, Mat4, UVec2, Vec2, Vec3, Vec4};

#[derive(Clone, Copy, Debug)]
pub struct View {
    /// Where the camera is, in the frame's own coordinates.
    pub eye: DVec3,
    /// Its axes; unit vectors, square to each other.
    pub right: Vec3,
    pub up: Vec3,
    pub forward: Vec3,
    /// Tangents of half the view's width and height.
    pub tan: Vec2,
    pub near: f32,
    /// Pixels of the picture that is drawn, before it is scaled to the window.
    pub size: UVec2,
    /// From metres relative to the eye to clip space. Depth is `near / distance along forward`: 1 at the near plane, 0
    /// infinitely far.
    pub clip: Mat4,
    /// Seconds, wrapped so that it keeps its precision as an `f32`.
    pub clock: f32,
}

/// The clock starts again after this many seconds.
pub const CLOCK_WRAP: f64 = 4096.0;

impl View {
    pub fn new(camera: &Camera, size: [u32; 2], clock: f64) -> Self {
        let forward = camera.forward.normalize_or(Vec3::X);
        let right = forward.cross(camera.up).normalize_or(forward.any_orthonormal_vector());
        let up = right.cross(forward);
        let size = UVec2::from(size).max(UVec2::ONE);
        let high = (0.5 * camera.fov.clamp(1e-4, 3.0)).tan();
        let tan = Vec2::new(high * size.x as f32 / size.y as f32, high);
        let near = camera.near.max(1e-4);
        let (r, u) = (right / tan.x, up / tan.y);
        let clip = Mat4::from_cols(
            Vec4::new(r.x, u.x, 0.0, forward.x),
            Vec4::new(r.y, u.y, 0.0, forward.y),
            Vec4::new(r.z, u.z, 0.0, forward.z),
            Vec4::new(0.0, 0.0, near, 0.0),
        );
        Self { eye: camera.pos, right, up, forward, tan, near, size, clip, clock: clock.rem_euclid(CLOCK_WRAP) as f32 }
    }

    /// A place of the frame as the card sees it.
    pub fn relative(&self, p: DVec3) -> Vec3 {
        (p - self.eye).as_vec3()
    }

    /// How much of the picture's height a ball fills: 1 for all of it, 0 if it is out of sight.
    pub fn share(&self, middle: DVec3, radius: f32) -> f32 {
        let p = self.relative(middle);
        let z = p.dot(self.forward);
        let beside = |axis: Vec3, tan: f32| p.dot(axis).abs() < z * tan + radius;
        let seen = z > 0.0 && beside(self.right, self.tan.x) && beside(self.up, self.tan.y);
        if seen { radius / (z * self.tan.y) } else { 0.0 }
    }

    /// How many metres one pixel covers at a distance.
    pub fn metres_per_pixel(&self, distance: f32) -> f32 {
        2.0 * self.tan.y * distance / self.size.y as f32
    }

    /// The part of the picture that a ball can cover: left, top, right and bottom in shares of the picture, which may lie
    /// outside it.
    pub fn area(&self, centre: Vec3, radius: f32) -> [f32; 4] {
        let z = centre.dot(self.forward);
        let (near, far) = (z - radius, z + radius);
        if near <= self.near {
            // Around the camera or beside it: it could be anywhere.
            return [0.0, 0.0, 1.0, 1.0];
        }
        let span = |axis: Vec3, tan: f32| {
            let (low, high) = (centre.dot(axis) - radius, centre.dot(axis) + radius);
            ((low / near).min(low / far) / tan, (high / near).max(high / far) / tan)
        };
        let (left, right) = span(self.right, self.tan.x);
        let (low, high) = span(self.up, self.tan.y);
        [0.5 + 0.5 * left, 0.5 - 0.5 * high, 0.5 + 0.5 * right, 0.5 - 0.5 * low]
    }

    /// Whether any of a ball (its centre relative to the eye) can be on the screen.
    pub fn sees(&self, centre: Vec3, radius: f32) -> bool {
        let z = centre.dot(self.forward);
        if z < self.near - radius {
            return false;
        }
        let side = |axis: Vec3, tan: f32| {
            // Distance outside the slanted wall of the view.
            (centre.dot(axis).abs() - z * tan) / (1.0 + tan * tan).sqrt() < radius
        };
        side(self.right, self.tan.x) && side(self.up, self.tan.y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera() -> Camera {
        Camera {
            pos: DVec3::new(1e11, -3e10, 5.0),
            forward: Vec3::new(0.3, 1.0, -0.2),
            up: Vec3::Z,
            fov: 0.9,
            near: 0.1,
        }
    }

    #[test]
    fn clip_space_agrees_with_the_lens_of_the_interface() {
        let camera = camera();
        let view = View::new(&camera, [1512, 950], 0.0);
        let lens = crate::Lens { camera, size: Vec2::new(1512.0, 950.0) };
        let p = camera.pos + DVec3::new(6.0, 40.0, -5.0);
        let c = view.clip * view.relative(p).extend(1.0);
        let at = Vec2::new((c.x / c.w * 0.5 + 0.5) * 1512.0, (0.5 - c.y / c.w * 0.5) * 950.0);
        let (want, distance) = lens.project(p).expect("in front of the camera");
        assert!((at - want).length() < 1e-2, "{at} is not {want}");
        assert!((f64::from(c.z / c.w) - 0.1 / distance).abs() < 1e-7);
    }

    #[test]
    fn the_area_of_a_ball_holds_all_its_points() {
        let view = View::new(&camera(), [1512, 950], 0.0);
        let centre = view.forward * 12.0 + view.right * 3.0 - view.up * 2.0;
        let [left, top, right, bottom] = view.area(centre, 2.0);
        for i in 0..200 {
            let a = i as f32 * 2.4;
            let z = 1.0 - (2.0 * i as f32 + 1.0) / 200.0;
            let d = Vec3::new(a.cos() * (1.0 - z * z).sqrt(), a.sin() * (1.0 - z * z).sqrt(), z);
            let c = view.clip * (centre + d * 2.0).extend(1.0);
            let at = Vec2::new(0.5 + 0.5 * c.x / c.w, 0.5 - 0.5 * c.y / c.w);
            assert!(at.x >= left && at.x <= right && at.y >= top && at.y <= bottom, "{at}");
        }
        assert!(right - left < 0.5, "and it is not the whole picture");
        assert_eq!(view.area(view.forward, 2.0), [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn a_ball_is_seen_until_it_has_left_the_screen() {
        let view = View::new(&camera(), [1000, 1000], 0.0);
        assert!(view.sees(view.forward * 50.0, 1.0));
        assert!(!view.sees(view.forward * -50.0, 1.0));
        let edge = view.forward + view.right * view.tan.x;
        assert!(view.sees(edge * 50.0 + view.right * 0.5, 1.0));
        assert!(!view.sees(edge * 50.0 + view.right * 5.0, 1.0));
        // Around the camera itself.
        assert!(view.sees(Vec3::ZERO, 3.0));
    }
}
