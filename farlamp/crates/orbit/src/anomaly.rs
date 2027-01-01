//! Kepler's equation: where on its orbit a body is, given the time since it was lowest.
//!
//! Far from a parabola the usual form is solved by Newton's method. Near one, 1 - e and the mean anomaly lose their
//! digits together, and an ellipse and a hyperbola are hardly to be told apart. There the equation is written with the
//! Stumpff functions, which take no nearly equal numbers from each other and hold on both sides alike.

use std::f64::consts::{PI, TAU};

/// Closer to a parabola than this in eccentricity, orbits go by the universal form. At the edge both agree to thirteen
/// digits; the usual form loses about one and a half more for every tenth part it comes nearer.
pub(crate) const NEAR: f64 = 0.02;

/// The Stumpff functions of `z`, the square of an angle: cos, sin/angle, (1 - cos)/angle² and (angle - sin)/angle³,
/// and the same with cosh and sinh where `z` is negative.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stumpff {
    pub c0: f64,
    pub c1: f64,
    pub c2: f64,
    pub c3: f64,
}

impl Stumpff {
    pub fn of(z: f64) -> Self {
        if z.abs() < 1.0 {
            // Nine terms reach the last digit: the tenth is less than 1e-18 of the first.
            let (mut c2, mut c3) = (0.0, 0.0);
            for k in (0..9).rev() {
                let k = f64::from(k);
                c2 = 1.0 - z * c2 / ((2.0 * k + 3.0) * (2.0 * k + 4.0));
                c3 = 1.0 - z * c3 / ((2.0 * k + 4.0) * (2.0 * k + 5.0));
            }
            let (c2, c3) = (c2 / 2.0, c3 / 6.0);
            return Self { c0: 1.0 - z * c2, c1: 1.0 - z * c3, c2, c3 };
        }
        let x = z.abs().sqrt();
        if z > 0.0 {
            let (s, c) = x.sin_cos();
            Self { c0: c, c1: s / x, c2: (1.0 - c) / z, c3: (x - s) / (x * z) }
        } else {
            let (s, c) = (x.sinh(), x.cosh());
            Self { c0: c, c1: s / x, c2: (1.0 - c) / z, c3: (x - s) / (x * z) }
        }
    }
}

/// The universal anomaly `x` at which `low x + e x³ c3(alpha x²)` is `w`: with the lowest distance, the eccentricity
/// and one over the semi-major axis, `w` is the time since the lowest point times the root of mu. On a closed orbit
/// `w` must lie within half a turn of it.
pub(crate) fn universal(low: f64, e: f64, alpha: f64, w: f64) -> f64 {
    let goal = w.abs();
    if goal == 0.0 {
        return w;
    }
    // The left side grows with x and bends upwards only. The parabola with the same lowest point has the cubic
    // `low x + e x³ / 6`, which lies above it on an ellipse and below it on a hyperbola.
    let (p, q) = (2.0 * low / e, 3.0 * goal / e);
    let u2 = (q + q.hypot(p * p.sqrt())).cbrt().powi(2);
    let mut x = 2.0 * q / (u2 + p + p * p / u2);
    let (mut least, mut most) = (0.0, f64::INFINITY);
    if alpha > 0.0 {
        most = PI / alpha.sqrt();
        x = x.min(most);
    } else if -alpha * x * x > 1.0 {
        // Far out on a hyperbola the time grows like an exponential: the cubic is much too far off there.
        let k = (-alpha).sqrt();
        x = x.min(((goal * k * k * k + k * x) / e).asinh() / k);
    }
    // Halley's method, held between two bounds. It gains three times the digits at each turn.
    for _ in 0..60 {
        let c = Stumpff::of(alpha * x * x);
        let off = x * (low + e * x * x * c.c3) - goal;
        if off > 0.0 {
            most = x;
        } else {
            least = x;
        }
        let r = low + e * x * x * c.c2;
        let step = off / (r - 0.5 * off * (e * x * c.c1) / r);
        if step.abs() <= 1e-6 * x {
            x -= step;
            break;
        }
        let next = x - step;
        x = if next > least && next < most { next } else { 0.5 * (least + most) };
    }
    x.copysign(w)
}

/// The mean anomaly within half a turn of the periapsis.
pub(crate) fn within_half_a_turn(mean: f64) -> f64 {
    mean - TAU * ((mean + PI) / TAU).floor()
}

/// Sine and cosine of the eccentric anomaly, and the anomaly itself, for a mean anomaly within half a turn.
pub(crate) fn elliptic(m: f64, e: f64) -> (f64, f64, f64) {
    let mut x = if e < 0.8 {
        m + e * m.sin()
    } else {
        // The least of what bounds it from above: from there Newton's method only ever comes down.
        (m.abs() / (1.0 - e)).min(m.abs() + e).min(PI).copysign(m)
    };
    let (mut s, mut c) = x.sin_cos();
    for _ in 0..60 {
        let d = (x - e * s - m) / (1.0 - e * c);
        x -= d;
        if d.abs() < 1e-9 {
            // The next step would be too small to see, and so short a way needs no new sine.
            return (s - c * d, c + s * d, x);
        }
        (s, c) = x.sin_cos();
    }
    (s, c, x)
}

/// Hyperbolic sine and cosine of the hyperbolic anomaly, and the anomaly itself.
pub(crate) fn hyperbolic(mean: f64, e: f64) -> (f64, f64, f64) {
    let m = mean.abs();
    if m == 0.0 {
        return (mean, 1.0, mean);
    }
    // The least of what bounds it from above: from there Newton's method only ever comes down, and can never overshoot
    // to where sinh has no more numbers.
    let above = (m / (e - 1.0)).min((6.0 * m / e).cbrt());
    let mut h = above.min(((m + above) / e).asinh());
    let (mut s, mut c) = (h.sinh(), h.cosh());
    for _ in 0..60 {
        let d = (e * s - h - m) / (e * c - 1.0);
        h -= d;
        if d.abs() < 1e-9 * h.min(1.0) {
            (s, c) = (s - c * d, c - s * d);
            break;
        }
        (s, c) = (h.sinh(), h.cosh());
    }
    (s.copysign(mean), c, h.copysign(mean))
}

/// Eccentric anomaly E with E - e sin E = M, for 0 <= e < 1. It comes back within half a turn of the periapsis.
pub fn eccentric_anomaly(mean: f64, e: f64) -> f64 {
    let m = within_half_a_turn(mean);
    if 1.0 - e < NEAR { universal(1.0 - e, e, 1.0, m) } else { elliptic(m, e).2 }
}

/// Hyperbolic anomaly H with e sinh H - H = M, for e > 1.
pub fn hyperbolic_anomaly(mean: f64, e: f64) -> f64 {
    if e - 1.0 < NEAR { universal(e - 1.0, e, -1.0, mean) } else { hyperbolic(mean, e).2 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stumpff_functions_are_the_same_on_both_sides_of_every_switch() {
        for edge in [-1.0f64, 1.0] {
            let (a, b) = (Stumpff::of(edge * (1.0 - 1e-15)), Stumpff::of(edge * (1.0 + 1e-15)));
            for (x, y) in [(a.c0, b.c0), (a.c1, b.c1), (a.c2, b.c2), (a.c3, b.c3)] {
                assert!((x - y).abs() < 1e-14 * x.abs(), "{edge}: {x} {y}");
            }
        }
        let zero = Stumpff::of(0.0);
        assert_eq!((zero.c0, zero.c1, zero.c2, zero.c3), (1.0, 1.0, 0.5, 1.0 / 6.0));
    }

    /// What is left over when an anomaly is put back into Kepler's equation, worked out without cancellation, as a
    /// share of the mean anomaly.
    fn left_over(x: f64, e: f64, sign: f64, m: f64) -> f64 {
        let c = Stumpff::of(sign * x * x);
        ((x * ((1.0 - e).abs() + e * x * x * c.c3)) - m).abs() / m.abs()
    }

    #[test]
    fn keplers_equation_is_solved_for_every_eccentricity() {
        let gaps = (0..16).map(|k| 10f64.powi(-k)).chain([0.3, 0.7, 0.021, 0.019]);
        for gap in gaps {
            for k in -40..=16 {
                let m = 10f64.powi(k);
                if gap <= 1.0 && m < PI {
                    let e = 1.0 - gap;
                    let x = eccentric_anomaly(m, e);
                    assert!(left_over(x, e, 1.0, m) < 1e-13, "e = 1 - {gap}, M = {m}: E = {x}");
                    assert_eq!(eccentric_anomaly(-m, e), -x);
                }
                let e = 1.0 + gap;
                let x = hyperbolic_anomaly(m, e);
                assert!(left_over(x, e, -1.0, m) < 1e-13, "e = 1 + {gap}, M = {m}: H = {x}");
                assert_eq!(hyperbolic_anomaly(-m, e), -x);
            }
        }
        // Speeds far beyond any engine.
        for e in [10.0, 1e3, 1e8, 1e15] {
            let x = hyperbolic_anomaly(1e6, e);
            assert!(left_over(x, e, -1.0, 1e6) < 1e-13, "e = {e}");
        }
    }

    #[test]
    fn whole_turns_make_no_difference() {
        let a = eccentric_anomaly(0.3, 0.4);
        assert!((eccentric_anomaly(0.3 + 50.0 * TAU, 0.4) - a).abs() < 1e-13);
        assert!((eccentric_anomaly(0.3 - 7.0 * TAU, 0.99) - eccentric_anomaly(0.3, 0.99)).abs() < 1e-13);
    }
}
