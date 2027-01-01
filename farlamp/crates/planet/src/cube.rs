//! A sphere cut into squares: six faces of a cube, each a tree of quarters.
//!
//! A place on a face is (u, v), both from -1 to 1. They are angles, not lengths on the cube, so that the squares come
//! out nearly alike in size: 45 degrees along the middle of a face is u = 1.

use glam::{DVec2, DVec3};
use std::f64::consts::FRAC_PI_4;

pub const FACES: u8 = 6;

/// Outward axis of a face, then the directions in which u and v grow. The three are right-handed, so a square walked
/// u first and then v turns to the left when seen from outside. Face 0 looks to 0° N 0° E.
const AXES: [[DVec3; 3]; 6] = [
    [DVec3::X, DVec3::Y, DVec3::Z],
    [DVec3::NEG_X, DVec3::NEG_Y, DVec3::Z],
    [DVec3::Y, DVec3::NEG_X, DVec3::Z],
    [DVec3::NEG_Y, DVec3::X, DVec3::Z],
    [DVec3::Z, DVec3::Y, DVec3::NEG_X],
    [DVec3::NEG_Z, DVec3::Y, DVec3::X],
];

/// The direction of a place on a face. Works a little way past the edge too, which the borders of chunks rely on.
pub fn direction(face: u8, uv: DVec2) -> DVec3 {
    let [n, a, b] = AXES[usize::from(face)];
    (n + a * (uv.x * FRAC_PI_4).tan() + b * (uv.y * FRAC_PI_4).tan()).normalize()
}

/// The face under a direction, and the place on it.
pub fn place(dir: DVec3) -> (u8, DVec2) {
    let mut best = 0;
    for f in 1..FACES {
        if dir.dot(AXES[usize::from(f)][0]) > dir.dot(AXES[usize::from(best)][0]) {
            best = f;
        }
    }
    (best, place_on(best, dir))
}

/// Where a direction falls on the plane of a given face. Only sensible within 90 degrees of the face's middle.
pub fn place_on(face: u8, dir: DVec3) -> DVec2 {
    let [n, a, b] = AXES[usize::from(face)];
    let d = dir.dot(n);
    DVec2::new((dir.dot(a) / d).atan(), (dir.dot(b) / d).atan()) / FRAC_PI_4
}

/// Outward axis of a face and the directions in which u and v grow.
pub fn axes(face: u8) -> [DVec3; 3] {
    AXES[usize::from(face)]
}

/// One square of the tree: a whole face at level 0, a quarter of it at level 1 and so on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Node {
    /// Index of the world in the catalog.
    pub world: u8,
    pub face: u8,
    pub level: u8,
    pub x: u32,
    pub y: u32,
}

impl Node {
    pub fn root(world: u8, face: u8) -> Self {
        Self { world, face, level: 0, x: 0, y: 0 }
    }

    /// Quarters in the order (0,0), (1,0), (0,1), (1,1).
    pub fn child(self, i: u8) -> Self {
        debug_assert!(i < 4);
        Self { level: self.level + 1, x: self.x * 2 + u32::from(i & 1), y: self.y * 2 + u32::from(i >> 1), ..self }
    }

    /// Width of the square in u and v.
    pub fn width(self) -> f64 {
        2.0 / f64::from(1u32 << self.level)
    }

    /// Its corner with the smallest u and v.
    pub fn corner(self) -> DVec2 {
        DVec2::new(f64::from(self.x), f64::from(self.y)) * self.width() - DVec2::ONE
    }

    pub fn middle(self) -> DVec3 {
        direction(self.face, self.corner() + DVec2::splat(0.5 * self.width()))
    }

    /// Width in metres along the middle lines of the face, on a sphere of this radius.
    pub fn metres(self, radius: f64) -> f64 {
        self.width() * FRAC_PI_4 * radius
    }

    /// Largest angle between the middle and a corner, radians.
    pub fn half_angle(self) -> f64 {
        let (c, w, m) = (self.corner(), self.width(), self.middle());
        [DVec2::ZERO, DVec2::X, DVec2::Y, DVec2::ONE]
            .into_iter()
            .map(|k| m.angle_between(direction(self.face, c + k * w)))
            .fold(0.0, f64::max)
    }

    pub fn holds(self, dir: DVec3) -> bool {
        let (face, uv) = place(dir);
        let at = (uv - self.corner()) / self.width();
        face == self.face && (0.0..1.0).contains(&at.x) && (0.0..1.0).contains(&at.y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_and_directions_are_each_others_inverse() {
        for face in 0..FACES {
            for (u, v) in [(0.0, 0.0), (0.3, -0.7), (-0.99, 0.99), (0.5, 0.001)] {
                let uv = DVec2::new(u, v);
                let (f, back) = place(direction(face, uv));
                assert_eq!(f, face);
                assert!((back - uv).length() < 1e-12);
            }
        }
    }

    #[test]
    fn the_equator_crosses_the_middle_of_the_first_face_with_east_along_u_and_north_along_v() {
        let near = |d: DVec3, lat, lon| (d - crate::direction(lat, lon)).length() < 1e-12;
        assert!(near(direction(0, DVec2::ZERO), 0.0, 0.0));
        assert!(near(direction(0, DVec2::new(0.5, 0.0)), 0.0, 22.5));
        assert!(near(direction(0, DVec2::new(0.0, 0.5)), 22.5, 0.0));
    }

    #[test]
    fn every_face_turns_to_the_left_seen_from_outside() {
        for face in 0..FACES {
            let e = 1e-3;
            let (o, a, b) = (
                direction(face, DVec2::ZERO),
                direction(face, DVec2::new(e, 0.0)),
                direction(face, DVec2::new(0.0, e)),
            );
            assert!((a - o).cross(b - o).dot(o) > 0.0, "face {face}");
        }
    }

    #[test]
    fn quarters_cover_their_parent_and_nothing_else() {
        let node = Node { world: 0, face: 3, level: 4, x: 5, y: 11 };
        for (i, k) in [(0.1, 0.2), (0.9, 0.3), (0.2, 0.8), (0.7, 0.6)].into_iter().enumerate() {
            let dir = direction(3, node.corner() + DVec2::new(k.0, k.1) * node.width());
            assert!(node.holds(dir));
            let inside: Vec<u8> = (0..4).filter(|&c| node.child(c).holds(dir)).collect();
            assert_eq!(inside, [i as u8]);
        }
    }

    #[test]
    fn squares_of_one_level_are_nearly_alike() {
        let areas: Vec<f64> = (0..16 * 16)
            .map(|i| {
                let n = Node { world: 0, face: 0, level: 4, x: i % 16, y: i / 16 };
                let (c, w) = (n.corner(), n.width());
                let at = |u: f64, v: f64| direction(0, c + DVec2::new(u, v) * w);
                (at(1.0, 0.0) - at(0.0, 0.0)).cross(at(0.0, 1.0) - at(0.0, 0.0)).length()
            })
            .collect();
        let (least, most) = areas.iter().fold((f64::MAX, 0.0f64), |(a, b), &x| (a.min(x), b.max(x)));
        assert!(most / least < 1.5, "{least} to {most}");
    }
}
