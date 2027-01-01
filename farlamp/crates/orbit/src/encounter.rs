//! How a trajectory meets a body that moves on an orbit about the same centre.

use crate::{Conic, golden_min};
use glam::DVec3;

/// A meeting with a body: the entry into its sphere of influence, or else the closest approach.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Encounter {
    /// Time of the entry into the sphere of influence; None for a miss, and for a ship that is inside at the start and
    /// only moves outward.
    pub t_enter: Option<f64>,
    /// Time and distance of the closest approach along the path as if the body did not pull.
    pub t_closest: f64,
    pub closest: f64,
    /// Periapsis radius of the arrival orbit about the body.
    pub periapsis: f64,
    pub inclination_deg: f64,
    /// Orbital energy about the body, per kilogram.
    pub energy: f64,
}

impl Encounter {
    pub fn hits(&self) -> bool {
        self.t_enter.is_some()
    }
}

/// Periapsis radius, inclination and energy of the orbit about a body, from the place and velocity relative to it.
pub fn encounter_from_relative(mu: f64, r: DVec3, v: DVec3) -> (f64, f64, f64) {
    let h = r.cross(v);
    let hh = h.length();
    let speed = v.length();
    let energy = 0.5 * speed * speed - mu / r.length().max(f64::MIN_POSITIVE);
    let e = (1.0 + 2.0 * energy * hh * hh / (mu * mu)).max(0.0).sqrt();
    let periapsis = hh * hh / mu / (1.0 + e);
    let inc = if hh > 0.0 { (h.z / hh).clamp(-1.0, 1.0).acos().to_degrees() } else { 90.0 };
    (periapsis, inc, energy)
}

fn distance(a: &Conic, b: &Conic, t: f64) -> f64 {
    (a.position(t) - b.position(t)).length()
}

/// The time of least distance in `[ta, tb]`, across which it falls and then rises.
fn refine_closest(ship: &Conic, moon: &Conic, mut ta: f64, mut tb: f64) -> f64 {
    let slope = |t: f64| {
        let (r1, v1) = ship.state(t);
        let (r2, v2) = moon.state(t);
        let (dr, dv) = (r1 - r2, v1 - v2);
        let (n1, n2) = (r1.length(), r2.length());
        let da = r1 * (-ship.mu / n1.powi(3)) - r2 * (-moon.mu / n2.powi(3));
        (dr.dot(dv), dv.dot(dv) + dr.dot(da))
    };
    if slope(ta).0 > 0.0 || slope(tb).0 < 0.0 {
        return golden_min(|t| distance(ship, moon, t), ta, tb, 1e-3);
    }
    let mut t = 0.5 * (ta + tb);
    for _ in 0..80 {
        let (val, der) = slope(t);
        if val < 0.0 {
            ta = t;
        } else {
            tb = t;
        }
        let step = t - val / der;
        let next = if der > 0.0 && ta < step && step < tb { step } else { 0.5 * (ta + tb) };
        if (next - t).abs() < 1e-5 || tb - ta < 1e-5 {
            return next;
        }
        t = next;
    }
    t
}

/// The time in `[ta, tb]` at which the distance falls through `soi`: above it at `ta`, below it at `tb`.
fn solve_entry(ship: &Conic, moon: &Conic, soi: f64, mut ta: f64, mut tb: f64) -> f64 {
    let mut t = tb;
    for _ in 0..100 {
        let (r1, v1) = ship.state(t);
        let (r2, v2) = moon.state(t);
        let (dr, dv) = (r1 - r2, v1 - v2);
        let g = dr.dot(dr) - soi * soi;
        if g > 0.0 {
            ta = t;
        } else {
            tb = t;
        }
        let der = 2.0 * dr.dot(dv);
        let step = t - g / der;
        let next = if der != 0.0 && ta < step && step < tb { step } else { 0.5 * (ta + tb) };
        if (next - t).abs() < 1e-4 || tb - ta < 1e-4 {
            return next;
        }
        t = next;
    }
    t
}

/// Whether the distance grows at a time.
fn parting(ship: &Conic, moon: &Conic, t: f64) -> bool {
    let ((r1, v1), (r2, v2)) = (ship.state(t), moon.state(t));
    (r1 - r2).dot(v1 - v2) > 0.0
}

/// How the trajectory `ship` meets the body moving on `moon` (both about the same centre) between `t0` and `t1`: its
/// first entry into the sphere of influence, or else its closest approach. `samples` even steps are looked at first,
/// so a pass between two looks can go unseen: whoever must not miss any asks [`crate::first_entry`].
pub fn find_encounter(
    ship: &Conic,
    moon: &Conic,
    moon_mu: f64,
    soi: f64,
    t0: f64,
    t1: f64,
    samples: usize,
) -> Encounter {
    let n = samples.max(2);
    let ts: Vec<f64> = (0..=n).map(|k| t0 + (t1 - t0) * k as f64 / n as f64).collect();
    let ds: Vec<f64> = ts.iter().map(|&t| distance(ship, moon, t)).collect();
    let mut best: Option<(f64, f64)> = None;
    for k in 0..=n {
        let left = if k > 0 { ds[k - 1] } else { f64::INFINITY };
        let right = if k < n { ds[k + 1] } else { f64::INFINITY };
        if !(ds[k] <= left && ds[k] <= right) {
            continue;
        }
        // At either end of the span the nearest look is the nearest point only if the distance grows from there on
        // inwards; otherwise that lies between this look and the one beside it.
        let tca = if k == 0 && parting(ship, moon, ts[0]) || k == n && !parting(ship, moon, ts[n]) {
            ts[k]
        } else {
            refine_closest(ship, moon, ts[k.saturating_sub(1)], ts[(k + 1).min(n)])
        };
        let dca = distance(ship, moon, tca);
        if dca < soi && !(k == 0 && tca == t0) {
            // Walk back to the last look outside the sphere; none means the span starts inside it.
            let t_in = match (0..=k).rev().find(|&j| ts[j] < tca && ds[j] > soi) {
                Some(j) => solve_entry(ship, moon, soi, ts[j], tca),
                None => t0,
            };
            let ((r1, v1), (r2, v2)) = (ship.state(t_in), moon.state(t_in));
            let (periapsis, inclination_deg, energy) = encounter_from_relative(moon_mu, r1 - r2, v1 - v2);
            return Encounter { t_enter: Some(t_in), t_closest: tca, closest: dca, periapsis, inclination_deg, energy };
        }
        if best.is_none_or(|(d, _)| dca < d) {
            best = Some((dca, tca));
        }
    }
    // The least of a finite list always has neighbours no smaller, so `best` is set unless every distance is NaN.
    let (closest, t_closest) = best.unwrap_or((f64::NAN, t0));
    let ((r1, v1), (r2, v2)) = (ship.state(t_closest), moon.state(t_closest));
    let (periapsis, inclination_deg, energy) = encounter_from_relative(moon_mu, r1 - r2, v1 - v2);
    Encounter { t_enter: None, t_closest, closest, periapsis, inclination_deg, energy }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_transfer_aimed_at_a_moon_enters_its_sphere() {
        let mu = 6.084e12;
        let moon = Conic::from_state(mu, DVec3::new(1.44e7, 0.0, 0.0), DVec3::new(0.0, 650.0, 0.0), 0.0).unwrap();
        let start = DVec3::new(9e5, 0.0, 0.0);
        let tof = 32_000.0;
        let (v, _) = crate::lambert(mu, start, moon.position(tof), tof, DVec3::Z).unwrap();
        let ship = Conic::from_state(mu, start, v, 0.0).unwrap();
        let hit = find_encounter(&ship, &moon, 9.0e10, 2.64e6, 0.0, 60_000.0, 120);
        let t = hit.t_enter.expect("no entry");
        assert!(((ship.position(t) - moon.position(t)).length() - 2.64e6).abs() < 1.0);
        assert!(hit.closest < 10.0, "{hit:?}");
        let miss = find_encounter(&ship, &moon, 9.0e10, 2.64e6, 0.0, 5_000.0, 120);
        assert!(!miss.hits());
    }
}
