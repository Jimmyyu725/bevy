//! An orbit about one centre: from a place and a speed, and to where it leads at any time.
//!
//! Most orbits go by the classical elements, which is quick. Those near a parabola, and falls straight through the
//! centre, would lose their digits that way: the semi-major axis runs away and 1 - e is all rounding. For them the
//! orbit also carries one over the semi-major axis, the semi-latus rectum and the time since the periapsis, which stay
//! well behaved throughout, and steps with the universal form of Kepler's equation (see [`crate::anomaly`]).

use crate::anomaly::{self, NEAR, Stumpff};
use crate::plane_through;
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

/// Classical elements, angles in degrees.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Elements {
    pub sma: f64,
    pub ecc: f64,
    pub inc_deg: f64,
    pub lan_deg: f64,
    pub argpe_deg: f64,
    /// Mean anomaly at `epoch`, radians.
    pub mean: f64,
    pub epoch: f64,
}

/// A Kepler orbit about a body of gravitational parameter `mu`: an ellipse (`a` > 0) or a hyperbola (`a` < 0).
///
/// The public fields always describe one of the two: `a` is finite, and `e` is below 1 exactly when `a` is above 0. A
/// parabola shows as a hyperbola so long that nobody can tell, a fall through the centre as an ellipse or hyperbola so
/// thin that nobody can see. What the methods work out does not suffer from that.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "Written")]
pub struct Conic {
    pub mu: f64,
    /// Semi-major axis, negative on a hyperbola.
    pub a: f64,
    pub e: f64,
    /// Unit vector to the periapsis.
    pub p: DVec3,
    /// Unit vector a quarter turn ahead of `p` in the orbit's plane.
    pub q: DVec3,
    /// Unit vector along the angular momentum.
    pub w: DVec3,
    /// Mean anomaly at `t0`.
    pub m0: f64,
    pub t0: f64,
    /// One over the semi-major axis as it really is: 0 on a parabola.
    alpha: f64,
    /// Semi-latus rectum: the square of the angular momentum over `mu`, 0 for a fall through the centre.
    latus: f64,
    /// Seconds from a periapsis to `t0`.
    since: f64,
}

/// Serialized orbit. Older element-only records omit the final three derived quantities.
#[derive(Deserialize)]
struct Written {
    mu: f64,
    a: f64,
    e: f64,
    p: DVec3,
    q: DVec3,
    w: DVec3,
    m0: f64,
    t0: f64,
    alpha: Option<f64>,
    latus: Option<f64>,
    since: Option<f64>,
}

impl From<Written> for Conic {
    fn from(k: Written) -> Self {
        let plain = Self::from_axes(k.mu, k.a, k.e, [k.p, k.q, k.w], k.m0, k.t0);
        match (k.alpha, k.latus, k.since) {
            (Some(alpha), Some(latus), Some(since)) => Self { alpha, latus, since, ..plain },
            _ => plain,
        }
    }
}

impl Conic {
    pub fn from_elements(mu: f64, el: &Elements) -> Self {
        let (so, co) = el.lan_deg.to_radians().sin_cos();
        let (si, ci) = el.inc_deg.to_radians().sin_cos();
        let (sw, cw) = el.argpe_deg.to_radians().sin_cos();
        let axes = [
            DVec3::new(co * cw - so * ci * sw, so * cw + co * ci * sw, si * sw),
            DVec3::new(-co * sw - so * ci * cw, -so * sw + co * ci * cw, si * cw),
            DVec3::new(so * si, -co * si, ci),
        ];
        Self::from_axes(mu, el.sma, el.ecc, axes, el.mean, el.epoch)
    }

    /// From semi-major axis, eccentricity, the axes `p`, `q` and `w`, and the mean anomaly at a time.
    pub fn from_axes(mu: f64, a: f64, e: f64, [p, q, w]: [DVec3; 3], m0: f64, t0: f64) -> Self {
        let alpha = 1.0 / a;
        let since = m0 / (mu * alpha.abs().powi(3)).sqrt();
        Self { mu, a, e, p, q, w, m0, t0, alpha, latus: (a * (1.0 - e) * (1.0 + e)).max(0.0), since }
    }

    /// The orbit through position `r` with velocity `v` at time `t`, whatever its shape. None for numbers that are not
    /// finite or too large to reckon with, and at the very centre.
    pub fn from_state(mu: f64, r: DVec3, v: DVec3, t: f64) -> Option<Self> {
        let (rr, vv) = (r.length(), v.length_squared());
        if !(mu > 0.0 && mu.is_finite() && rr > 0.0 && rr.is_finite() && vv.is_finite() && t.is_finite()) {
            return None;
        }
        let up = r / rr;
        let climb = up.dot(v);
        // Twice the kinetic energy over the potential: 1 on a circle, 2 on a parabola. Taken from this and not from
        // `e`, the semi-major axis has the right sign to the last digit.
        let k = rr * vv / mu;
        let alpha = (2.0 - k) / rr;
        let h = r.cross(v).reject_from_normalized(up);
        // Sideways speed that is only rounding is none.
        let (h, w) = match h.length() {
            hh if hh > 1e-15 * rr * vv.sqrt() => (hh, h / hh),
            _ => (0.0, plane_through(up)),
        };
        let latus = h * h / mu;
        let side = w.cross(up);
        // The eccentricity along the radius and against the way round. Nothing cancels here, however far out or fast.
        let (along, back) = (latus / rr - 1.0, h * climb / mu);
        let e = along.hypot(back);
        let round = e <= 1e-12;
        let (cos, sin) = if round { (1.0, 0.0) } else { (along / e, back / e) };
        let (p, q) = (up * cos - side * sin, up * sin + side * cos);
        let plain = Self { mu, a: 1.0 / alpha, e, p, q, w, m0: 0.0, t0: t, alpha, latus, since: 0.0 };
        let sigma = rr * climb / mu.sqrt();
        let c = if round {
            Self { e: 0.0, ..plain }
        } else if (e - 1.0).abs() < NEAR {
            plain.near_parabola(rr, k, sigma)
        } else {
            let m0 = if e < 1.0 {
                let x = ((1.0 - e * e).sqrt() * sin).atan2(e + cos);
                x - e * x.sin()
            } else {
                let sh = sigma * (-alpha).sqrt() / e;
                e * sh - sh.asinh()
            };
            Self { m0, since: m0 / plain.mean_motion(), ..plain }
        };
        let sound = c.a.is_finite() && c.e.is_finite() && c.m0.is_finite() && c.since.is_finite();
        (sound && c.p.is_finite() && c.q.is_finite() && c.w.is_finite()).then_some(c)
    }

    /// Fills in the time since the periapsis and the elements that come nearest, for an orbit that is almost a parabola
    /// or almost a straight line. `k` is twice the kinetic over the potential energy at the distance `r`, `sigma` the
    /// distance times the speed away from the centre over the root of `mu`.
    fn near_parabola(self, r: f64, k: f64, sigma: f64) -> Self {
        let Self { mu, alpha, latus, .. } = self;
        let e = self.eccentricity();
        let root = alpha.abs().sqrt();
        let x = if alpha > 0.0 {
            (sigma * root).atan2(k - 1.0) / root
        } else if alpha < 0.0 {
            (sigma * root / e).asinh() / root
        } else {
            sigma
        };
        let since = self.seconds(x);
        // Longer than this, an orbit has no digits left in its elements. A picture drawn from them cannot tell.
        let least = 1e-9 / r.max(latus);
        let short = if alpha > 0.0 { alpha.max(least) } else { alpha.min(-least) };
        let e = (1.0 - latus * short).sqrt();
        let e = if alpha > 0.0 { e.min(1.0 - 0.5 * f64::EPSILON) } else { e.max(1.0 + f64::EPSILON) };
        Self { a: 1.0 / short, e, m0: since * (mu * short.abs().powi(3)).sqrt(), since, ..self }
    }

    /// Whether to go by the universal form.
    fn is_near_parabola(&self) -> bool {
        (self.e - 1.0).abs() < NEAR
    }

    /// The eccentricity near a parabola, as exactly as the other numbers give it.
    fn eccentricity(&self) -> f64 {
        (1.0 - self.latus * self.alpha).sqrt()
    }

    /// Seconds from the periapsis to the universal anomaly `x`.
    fn seconds(&self, x: f64) -> f64 {
        let e = self.eccentricity();
        let low = self.latus / (1.0 + e);
        x * (low + e * x * x * Stumpff::of(self.alpha * x * x).c3) / self.mu.sqrt()
    }

    /// Mean motion, rad/s.
    pub fn mean_motion(&self) -> f64 {
        (self.mu / self.a.abs().powi(3)).sqrt()
    }

    pub fn is_closed(&self) -> bool {
        self.e < 1.0
    }

    /// Position and velocity at time `t`.
    pub fn state(&self, t: f64) -> (DVec3, DVec3) {
        if self.is_near_parabola() {
            return self.state_near_parabola(t);
        }
        let e = self.e;
        let n = self.mean_motion();
        let m = self.m0 + n * (t - self.t0);
        let b = (1.0 - e * e).abs().sqrt();
        let (x, y, k, s, c);
        if e < 1.0 {
            (s, c, _) = anomaly::elliptic(anomaly::within_half_a_turn(m), e);
            x = self.a * (c - e);
            y = self.a * b * s;
            k = n * self.a / (1.0 - e * c);
        } else {
            (s, c, _) = anomaly::hyperbolic(m, e);
            let a = -self.a;
            x = a * (e - c);
            y = a * b * s;
            k = n * a / (e * c - 1.0);
        }
        (self.p * x + self.q * y, self.p * (-k * s) + self.q * (k * b * c))
    }

    fn state_near_parabola(&self, t: f64) -> (DVec3, DVec3) {
        let Self { mu, alpha, latus, .. } = *self;
        let mut since = self.since + (t - self.t0);
        if alpha > 0.0 {
            let n = (mu * alpha.powi(3)).sqrt();
            let turns = (since * n / TAU).round();
            if turns != 0.0 {
                since -= turns * TAU / n;
            }
        }
        let e = self.eccentricity();
        let (low, root) = (latus / (1.0 + e), mu.sqrt());
        let x = anomaly::universal(low, e, alpha, root * since);
        let c = Stumpff::of(alpha * x * x);
        let (rise, sway) = (x * x * c.c2, x * c.c1);
        // In the very centre there is no speed: a ship that falls through it turns round there on the same line.
        let r = (low + e * rise).max(f64::MIN_POSITIVE);
        let place = self.p * (low - rise) + self.q * (latus.sqrt() * sway);
        (place, self.p * (-root * sway / r) + self.q * ((mu * latus).sqrt() * c.c0 / r))
    }

    pub fn position(&self, t: f64) -> DVec3 {
        self.state(t).0
    }

    /// Position at true anomaly `nu`, wherever on the orbit that is.
    pub fn at_true_anomaly(&self, nu: f64) -> DVec3 {
        let (s, c) = nu.sin_cos();
        (self.p * c + self.q * s) * (self.latus / (1.0 + self.e * c))
    }

    /// True anomaly at time `t`, in (-pi, pi].
    pub fn true_anomaly(&self, t: f64) -> f64 {
        let r = self.position(t);
        r.dot(self.q).atan2(r.dot(self.p))
    }

    /// The first time at or after `after` at which the true anomaly is `nu`; on a hyperbola the only one.
    pub fn time_at_true_anomaly(&self, nu: f64, after: f64) -> Option<f64> {
        let e = self.e;
        if !self.is_closed() && 1.0 + e * nu.cos() <= 1e-12 {
            return None;
        }
        let half = (0.5 * nu).tan();
        // The tangent of half the eccentric anomaly.
        let u = ((1.0 - e).abs() / (1.0 + e)).sqrt() * half;
        let since = if self.is_near_parabola() {
            // The universal anomaly is that angle over the root of 1/a, which is written out so that both may be 0.
            let k = 2.0 * self.latus.sqrt() / (1.0 + e) * half;
            let w = self.alpha * self.latus * half * half / ((1.0 + e) * (1.0 + e));
            self.seconds(k * arc_tangent(w)?)
        } else if e < 1.0 {
            let x = 2.0 * u.atan();
            (x - e * x.sin()) / self.mean_motion()
        } else {
            let h = 2.0 * u.atanh();
            (e * h.sinh() - h) / self.mean_motion()
        };
        Some(if self.is_closed() { self.next(since, after)? } else { self.t0 + (since - self.since) })
    }

    pub fn periapsis(&self) -> f64 {
        self.latus / (1.0 + self.e)
    }

    /// Infinite on a hyperbola.
    pub fn apoapsis(&self) -> f64 {
        if self.is_closed() { (1.0 + self.e) / self.alpha } else { f64::INFINITY }
    }

    /// Infinite on a hyperbola.
    pub fn period(&self) -> f64 {
        if self.is_closed() { TAU / (self.mu * self.alpha.powi(3)).sqrt() } else { f64::INFINITY }
    }

    pub fn inclination_deg(&self) -> f64 {
        self.w.z.clamp(-1.0, 1.0).acos().to_degrees()
    }

    /// The first periapsis passage at or after `after`; on a hyperbola the only one, which may be past.
    pub fn time_of_periapsis(&self, after: f64) -> f64 {
        let only = self.t0 - self.since;
        if self.is_closed() { self.next(0.0, after).unwrap_or(only) } else { only }
    }

    pub fn time_of_apoapsis(&self, after: f64) -> Option<f64> {
        if self.is_closed() { self.next(0.5 * self.period(), after) } else { None }
    }

    /// The first time at or after `after` at which the distance from the centre grows through `r`.
    pub fn time_rising_through(&self, r: f64, after: f64) -> Option<f64> {
        self.next(self.seconds_to_radius(r)?, after)
    }

    /// The first time at or after `after` at which the distance from the centre shrinks through `r`.
    pub fn time_falling_through(&self, r: f64, after: f64) -> Option<f64> {
        self.next(-self.seconds_to_radius(r)?, after)
    }

    /// Seconds from the periapsis up to the distance `r`; None if it never gets there or never leaves it.
    fn seconds_to_radius(&self, r: f64) -> Option<f64> {
        let (e, low) = (self.e, self.periapsis());
        if !(r > low && r < self.apoapsis()) {
            return None;
        }
        // The square of the sine (or hyperbolic sine) of half the anomaly, over 1/a. It keeps its digits near both
        // ends of the orbit.
        let half = (r - low) / (2.0 * e);
        let w = self.alpha * half;
        let x = 2.0 * half.sqrt() * arc_sine(w);
        if self.is_near_parabola() {
            return Some(self.seconds(x));
        }
        let x = x * self.alpha.abs().sqrt();
        Some(if e < 1.0 { x - e * x.sin() } else { e * x.sinh() - x } / self.mean_motion())
    }

    /// The first time at or after `after` that lies `since` seconds after a periapsis. What rounding puts just before
    /// `after` counts as being there, or a whole turn would be lost.
    fn next(&self, since: f64, after: f64) -> Option<f64> {
        let t = self.t0 + (since - self.since);
        let mut slack = 1e-6 + 4.0 * f64::EPSILON * (after.abs() + self.t0.abs());
        let period = self.period();
        if !period.is_finite() {
            return (t >= after - slack).then_some(t.max(after));
        }
        slack += 1e-12 * period;
        Some((t + ((after - slack - t) / period).ceil() * period).max(after))
    }

    pub fn elements(&self) -> Elements {
        let node = DVec3::new(-self.w.y, self.w.x, 0.0);
        let len = node.length();
        let node = if len > 1e-12 { node * (1.0 / len) } else { DVec3::X };
        let argpe = node.cross(self.p).dot(self.w).atan2(node.dot(self.p));
        Elements {
            sma: self.a,
            ecc: self.e,
            inc_deg: self.inclination_deg(),
            lan_deg: node.y.atan2(node.x).to_degrees().rem_euclid(360.0),
            argpe_deg: argpe.to_degrees().rem_euclid(360.0),
            mean: self.m0,
            epoch: self.t0,
        }
    }
}

/// asin(√w)/√w, and asinh(√-w)/√-w where `w` is negative: the same smooth function.
fn arc_sine(w: f64) -> f64 {
    if w.abs() < 1e-3 {
        return 1.0
            + w * (1.0 / 6.0 + w * (3.0 / 40.0 + w * (15.0 / 336.0 + w * (105.0 / 3456.0 + w * 945.0 / 42240.0))));
    }
    let u = w.abs().sqrt();
    if w > 0.0 { u.min(1.0).asin() / u } else { u.asinh() / u }
}

/// atan(√w)/√w, and atanh(√-w)/√-w where `w` is negative, which must stay above -1.
fn arc_tangent(w: f64) -> Option<f64> {
    if w.abs() < 1e-3 {
        return Some(1.0 - w * (1.0 / 3.0 - w * (1.0 / 5.0 - w * (1.0 / 7.0 - w * (1.0 / 9.0 - w / 11.0)))));
    }
    let u = w.abs().sqrt();
    if w > 0.0 { Some(u.atan() / u) } else { (u < 1.0).then(|| u.atanh() / u) }
}
