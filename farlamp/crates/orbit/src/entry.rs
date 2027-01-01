//! When a trajectory first comes into the reach of a body that moves about the same centre.
//!
//! Looking at even steps misses a fast ship that is through a small sphere between two looks. Here no look is taken
//! later than the ship could be there at all: that follows from the gap, the speed at which it closes, and the
//! strongest pull either of the two can feel meanwhile. Far away that makes long steps, close by short ones, and a ship
//! that only just grazes the sphere is still seen.

use crate::Conic;
use glam::DVec3;

/// What came of looking for an entry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Entry {
    /// It comes in at this time.
    At(f64),
    /// It does not come in before this time: the end of the span, or as far as was looked.
    NotBefore(f64),
}

/// The shortest step, seconds. A ship that is in and out again within it goes no deeper than some millimetres.
const SHORT: f64 = 0.01;
/// So many looks are enough for hundreds of turns. A ship that creeps along the very edge for longer is looked at again
/// from there.
const LOOKS: u32 = 50_000;
/// Slower than this in m/s on the very edge, in or out is only a matter of rounding.
const CREEP: f64 = 1e-6;

/// The first time from `from` on, and before `to`, at which `ship` is nearer than `reach` to the body on `moon` and
/// coming nearer still. A ship that starts inside and moves outward is not coming in.
pub fn first_entry(ship: &Conic, moon: &Conic, reach: f64, from: f64, to: f64) -> Entry {
    // Only at these distances from the centre can the two meet. The margin keeps rounding out of the decision.
    let margin = 1e-3 * reach;
    let near = moon.periapsis() - reach - margin;
    let far = moon.apoapsis() + reach + margin;
    let (lowest, highest) = (ship.periapsis(), ship.apoapsis());
    if highest < near || lowest > far {
        return Entry::NotBefore(to);
    }
    let (dives, climbs) = (lowest < near, highest > far);
    let least = near.max(lowest);
    let pull = 1.01 * ship.mu * (1.0 / (least * least) + 1.0 / (moon.periapsis() * moon.periapsis()));
    let search = Search { ship, moon, reach, pull };

    let r = ship.position(from).length();
    let mut start = if r < near {
        ship.time_rising_through(near, from)
    } else if r > far {
        ship.time_falling_through(far, from)
    } else {
        Some(from)
    };
    let mut looks = LOOKS;
    while let Some(t) = start.filter(|&t| t < to) {
        // From one end of the ring in which they can meet to the other.
        let down = if dives { ship.time_falling_through(near, t) } else { None };
        let up = if climbs { ship.time_rising_through(far, t) } else { None };
        let end = [down, up].into_iter().flatten().fold(to, f64::min);
        match search.along(t, end, &mut looks) {
            Entry::NotBefore(t) if t >= end => {}
            found => return found,
        }
        start = if end >= to {
            None
        } else if down == Some(end) {
            ship.time_rising_through(near, end)
        } else {
            ship.time_falling_through(far, end)
        };
    }
    Entry::NotBefore(to)
}

struct Search<'a> {
    ship: &'a Conic,
    moon: &'a Conic,
    reach: f64,
    /// More than the two can ever be pulled apart or together, m/s².
    pull: f64,
}

/// How things stand between the ship and the moon at one moment.
#[derive(Clone, Copy)]
struct Look {
    /// From the edge of the sphere, below 0 inside.
    gap: f64,
    /// Speed at which the distance shrinks.
    closing: f64,
}

impl Look {
    fn comes_in(&self) -> bool {
        self.gap < 0.0 && self.closing > 0.0
    }
}

impl Search<'_> {
    fn apart(&self, t: f64) -> (DVec3, DVec3) {
        let ((r1, v1), (r2, v2)) = (self.ship.state(t), self.moon.state(t));
        (r1 - r2, v1 - v2)
    }

    fn look(&self, t: f64) -> Look {
        let (dr, dv) = self.apart(t);
        let d = dr.length();
        Look { gap: d - self.reach, closing: -dr.dot(dv) / d.max(f64::MIN_POSITIVE) }
    }

    /// Seconds in which it certainly does not come in.
    fn safe(&self, now: Look) -> f64 {
        let Look { gap, closing } = now;
        if gap < 0.0 {
            // Inside and on the way out: so long at least it goes on moving outward.
            return -closing / self.pull;
        }
        let root = (closing * closing + 2.0 * self.pull * gap).sqrt();
        if closing > 0.0 { 2.0 * gap / (closing + root) } else { (root - closing) / self.pull }
    }

    fn along(&self, start: f64, end: f64, looks: &mut u32) -> Entry {
        let (mut t, mut now) = (start, self.look(start));
        // A ship that has just been handed over stands on the very edge, where the sign of a tiny speed means nothing.
        let on_edge = now.gap.abs() < 1e-9 * self.reach && now.closing.abs() < CREEP;
        if now.comes_in() && !on_edge {
            return Entry::At(start);
        }
        while t < end {
            let next = (t + self.safe(now).max(SHORT)).min(end);
            let then = self.look(next);
            if then.comes_in() {
                return Entry::At(if now.gap >= 0.0 { self.edge(t, next) } else { next });
            }
            (t, now) = (next, then);
            *looks -= 1;
            if *looks == 0 {
                break;
            }
        }
        Entry::NotBefore(t)
    }

    /// The time at which it comes over the edge: outside at `a`, inside at `b`. It is inside then, by a hair.
    fn edge(&self, mut a: f64, mut b: f64) -> f64 {
        let fine = (4.0 * f64::EPSILON * b.abs()).max(1e-9);
        let mut t = b;
        for _ in 0..80 {
            let now = self.look(t);
            if now.gap >= 0.0 {
                a = t;
            } else {
                b = t;
            }
            if b - a <= fine {
                break;
            }
            // A Newton step, a hair too long so that the edge is shut in from both sides.
            let step = t + now.gap / now.closing + if now.gap >= 0.0 { 0.5 * fine } else { -0.5 * fine };
            t = if a < step && step < b { step } else { 0.5 * (a + b) };
        }
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circular_speed;

    const MU: f64 = 6.084e12;
    const REACH: f64 = 2.64e6;

    fn moon() -> Conic {
        Conic::from_state(MU, DVec3::new(1.44e7, 0.0, 0.0), DVec3::new(0.0, 640.0, 30.0), 0.0).unwrap()
    }

    /// A ship that is at `dr` from the moon with velocity `dv` past it at time `t`.
    fn beside(t: f64, dr: DVec3, dv: DVec3) -> Conic {
        let (r, v) = moon().state(t);
        Conic::from_state(MU, r + dr, v + dv, t).unwrap()
    }

    fn gap(ship: &Conic, t: f64) -> f64 {
        (ship.position(t) - moon().position(t)).length() - REACH
    }

    #[test]
    fn it_comes_in_where_the_distance_falls_through_the_edge() {
        let ship = beside(50_000.0, DVec3::new(1e5, -2e5, 0.0), DVec3::new(700.0, 300.0, 0.0));
        let Entry::At(t) = first_entry(&ship, &moon(), REACH, 30_000.0, 80_000.0) else { panic!("missed") };
        assert!(gap(&ship, t).abs() < 1e-3 && gap(&ship, t) <= 0.0, "{}", gap(&ship, t));
        assert!(gap(&ship, t - 1.0) > 0.0 && t < 50_000.0);
        // Not before the edge, and not after it.
        assert_eq!(first_entry(&ship, &moon(), REACH, 30_000.0, t - 1e-3), Entry::NotBefore(t - 1e-3));
        assert_eq!(
            first_entry(&ship, &moon(), REACH, t + 1.0, 80_000.0),
            Entry::At(t + 1.0),
            "inside and coming nearer"
        );
    }

    #[test]
    fn grazes_are_told_from_misses_to_a_fraction_of_a_metre() {
        let across = |d: f64| {
            let (r, v) = moon().state(50_000.0);
            let (out, on) = (r.normalize(), v.normalize());
            beside(50_000.0, out * (REACH + d), on * 600.0)
        };
        // Beside the moon the least distance is found by going through it finely.
        let least = |ship: &Conic| {
            let near = |c: f64, w: f64| {
                (0..=400)
                    .map(|i| c + w * (f64::from(i) / 200.0 - 1.0))
                    .min_by(|a, b| gap(ship, *a).total_cmp(&gap(ship, *b)))
            };
            let mut c = 50_000.0;
            for w in [2000.0, 20.0, 0.2] {
                c = near(c, w).unwrap();
            }
            gap(ship, c)
        };
        for d in [-1000.0, -1.0, -0.01, 0.01, 1.0, 1000.0] {
            // The nearest point is not quite where the ship is put beside the moon: move it until it is right.
            let mut beside = d;
            for _ in 0..4 {
                beside += d - least(&across(beside));
            }
            let ship = across(beside);
            assert!((least(&ship) - d).abs() < 1e-3, "{d}: {}", least(&ship));
            let found = first_entry(&ship, &moon(), REACH, 45_000.0, 55_000.0);
            assert_eq!(matches!(found, Entry::At(_)), d < 0.0, "{d}: {found:?}");
        }
    }

    #[test]
    fn going_out_is_not_coming_in() {
        let ship = beside(0.0, DVec3::new(0.9 * REACH, 0.0, 0.0), DVec3::new(500.0, 0.0, 0.0));
        assert!(matches!(first_entry(&ship, &moon(), REACH, 0.0, 20_000.0), Entry::NotBefore(_)));
        // One that has not the speed to get out turns round inside, and only then comes in.
        let slow = beside(0.0, DVec3::new(0.0, 0.0, 0.8 * REACH), DVec3::new(0.0, 0.0, 5.0));
        let Entry::At(t) = first_entry(&slow, &moon(), REACH, 0.0, 20_000.0) else { panic!("never turned") };
        assert!(t > 10.0 && gap(&slow, t) < 0.0, "{t}");
        assert!(gap(&slow, t) >= gap(&slow, t - 5.0) && gap(&slow, t) >= gap(&slow, t + 5.0));
    }

    #[test]
    fn a_ship_on_the_very_edge_does_not_come_in_at_once() {
        for closing in [1e-12, -1e-12] {
            let (r, _) = moon().state(0.0);
            let ship = beside(0.0, r.normalize() * REACH, r.normalize() * -closing);
            match first_entry(&ship, &moon(), REACH, 0.0, 1000.0) {
                Entry::At(t) => assert!(t >= SHORT, "{t}"),
                Entry::NotBefore(t) => assert_eq!(t, 1000.0),
            }
        }
    }

    #[test]
    fn a_fast_ship_through_a_small_sphere_after_years_is_not_missed() {
        // Straight through the middle of a sphere that it crosses in minutes, looked for from three years before.
        let (mu, reach) = (1.61728e18, 1.5e7);
        let planet = Conic::from_state(mu, DVec3::new(7e9, 0.0, 0.0), DVec3::new(0.0, 15_200.0, 0.0), 0.0).unwrap();
        let hit = 3.0 * 365.0 * 86_400.0;
        let (r, v) = planet.state(hit);
        let ship = Conic::from_state(mu, r, v * -1.3 + r.normalize() * 9000.0, hit).unwrap();
        assert!(!ship.is_closed());
        let Entry::At(t) = first_entry(&ship, &planet, reach, 0.0, 4e9) else { panic!("missed") };
        assert!(hit - t < 2000.0 && t < hit);
    }

    #[test]
    fn looking_ahead_for_turns_takes_few_looks() {
        // Beside the moon's own path: never in, always near.
        let r = 1.44e7 + 1.2 * REACH;
        let ship =
            Conic::from_state(MU, DVec3::new(-r, 0.0, 0.0), DVec3::new(0.0, -circular_speed(MU, r), 0.0), 0.0).unwrap();
        let (m, mut looks) = (moon(), LOOKS);
        let pull = 2.0 * MU / (1.1e7f64 * 1.1e7);
        let search = Search { ship: &ship, moon: &m, reach: REACH, pull };
        let end = 4.0 * ship.period();
        assert_eq!(search.along(0.0, end, &mut looks), Entry::NotBefore(end));
        assert!(LOOKS - looks < 300, "{} looks", LOOKS - looks);
    }
}
