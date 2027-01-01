//! Two-body orbits and trajectory solvers in SI units.
//!
//! The inertial frame is right-handed with north along +Z. Angles are radians unless marked with `_deg`.
//! The tests use synthetic trajectories and an independent high-precision solver in `tests/truth.py`.

use glam::DVec3;

mod anomaly;
mod conic;
mod encounter;
mod entry;
mod lambert;
mod solve;

pub use anomaly::{eccentric_anomaly, hyperbolic_anomaly};
pub use conic::{Conic, Elements};
pub use encounter::{Encounter, encounter_from_relative, find_encounter};
pub use entry::{Entry, first_entry};
pub use lambert::{escape_velocity, lambert};
pub use solve::{golden_min, nelder_mead, newton};

/// The axes a burn is given along: outward, square to the plane, and forward.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BurnAxes {
    pub radial: DVec3,
    pub normal: DVec3,
    pub prograde: DVec3,
}

impl BurnAxes {
    /// On a path straight up or down, which lies in no plane of its own, the one of least tilt is taken.
    pub fn at(r: DVec3, v: DVec3) -> Self {
        let prograde = unit(v);
        let across = r.cross(v);
        let straight = v != DVec3::ZERO && across.length() <= 1e-15 * r.length() * v.length();
        let normal = if straight { plane_through(prograde) } else { unit(across) };
        Self { radial: prograde.cross(normal), normal, prograde }
    }

    /// From (radial, normal, prograde) components to a vector.
    pub fn vector(&self, c: DVec3) -> DVec3 {
        self.radial * c.x + self.normal * c.y + self.prograde * c.z
    }

    /// From a vector to (radial, normal, prograde) components.
    pub fn components(&self, dv: DVec3) -> DVec3 {
        DVec3::new(dv.dot(self.radial), dv.dot(self.normal), dv.dot(self.prograde))
    }
}

/// The unit vector along `a`, or zero for a zero vector.
pub fn unit(a: DVec3) -> DVec3 {
    let n = a.length();
    if n > 0.0 { DVec3::new(a.x / n, a.y / n, a.z / n) } else { DVec3::ZERO }
}

/// The normal of the plane of least tilt that holds the direction `along` (a unit vector).
fn plane_through(along: DVec3) -> DVec3 {
    let up = DVec3::Z.reject_from_normalized(along);
    unit(if up.length() > 1e-6 { up } else { DVec3::X.reject_from_normalized(along) })
}

/// Speed on a circular orbit of radius `r`.
pub fn circular_speed(mu: f64, r: f64) -> f64 {
    (mu / r).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Synthetic reference: circular speed 2,600 m/s at 900 km.
    const MU: f64 = 6.084e12;

    #[test]
    fn a_state_comes_back_after_a_round_trip() {
        for (r, v) in [
            (DVec3::new(9e5, 0.0, 0.0), DVec3::new(0.0, 2601.0, 0.0)),
            (DVec3::new(9e5, 1e5, -2e5), DVec3::new(300.0, 2500.0, 900.0)),
            (DVec3::new(9e5, 0.0, 1e4), DVec3::new(500.0, 4100.0, -300.0)),
        ] {
            let c = Conic::from_state(MU, r, v, 1234.5).unwrap();
            let (r2, v2) = c.state(1234.5);
            assert!((r - r2).length() < 1e-5, "{r:?} {r2:?}");
            assert!((v - v2).length() < 1e-8);
            let back = Conic::from_elements(MU, &c.elements());
            let (r3, v3) = back.state(1234.5 + 500.0);
            let (r4, v4) = c.state(1234.5 + 500.0);
            assert!((r3 - r4).length() < 1e-4);
            assert!((v3 - v4).length() < 1e-7);
        }
    }

    #[test]
    fn a_closed_orbit_does_not_drift_over_a_million_turns() {
        let c = Conic::from_state(MU, DVec3::new(9e5, 0.0, 0.0), DVec3::new(0.0, 2700.0, 200.0), 0.0).unwrap();
        let (r, _) = c.state(c.period() * 1e6);
        assert!((r - DVec3::new(9e5, 0.0, 0.0)).length() < 1.0);
    }

    #[test]
    fn times_through_a_radius_are_on_that_radius() {
        let c = Conic::from_state(MU, DVec3::new(9e5, 0.0, 0.0), DVec3::new(0.0, 3300.0, 0.0), 0.0).unwrap();
        let up = c.time_rising_through(2e6, 10.0).unwrap();
        let down = c.time_falling_through(2e6, 10.0).unwrap();
        assert!(up < down);
        assert!((c.position(up).length() - 2e6).abs() < 1e-3);
        assert!((c.position(down).length() - 2e6).abs() < 1e-3);
        let (r, v) = c.state(up);
        assert!(r.dot(v) > 0.0);
        let apo = c.time_of_apoapsis(0.0).unwrap();
        assert!((c.position(apo).length() - c.apoapsis()).abs() < 1e-3);
    }

    #[test]
    fn burn_axes_are_square_and_reversible() {
        let ax = BurnAxes::at(DVec3::new(9e5, 1e5, 0.0), DVec3::new(-100.0, 2500.0, 400.0));
        let dv = DVec3::new(12.0, -7.0, 30.0);
        assert!((ax.vector(ax.components(dv)) - dv).length() < 1e-10);
        assert!(ax.radial.dot(DVec3::new(9e5, 1e5, 0.0)) > 0.0);
    }
}
