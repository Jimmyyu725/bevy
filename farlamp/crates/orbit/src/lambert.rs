//! Getting from one point to another in a given time, and leaving a body along a given direction.

use crate::unit;
use glam::DVec3;

/// The hypergeometric series 2F1(3, 1; 5/2; z), for flight times close to a parabola.
fn near_parabola_series(z: f64) -> f64 {
    if z >= 1.0 {
        return f64::INFINITY;
    }
    let (mut sum, mut term, mut j) = (1.0, 1.0, 0.0);
    loop {
        term = term * (3.0 + j) * (1.0 + j) / (2.5 + j) * z / (j + 1.0);
        sum += term;
        j += 1.0;
        if term.abs() <= 1e-12 || j > 4000.0 {
            return sum;
        }
    }
}

/// Dimensionless flight time of the direct transfer with shape `x` and geometry `lam`.
fn flight_time(x: f64, lam: f64) -> f64 {
    let dist = (x - 1.0).abs();
    if dist > 0.01 && dist < 0.2 {
        let a = 1.0 / (1.0 - x * x);
        if a > 0.0 {
            let alfa = 2.0 * x.clamp(-1.0, 1.0).acos();
            let mut beta = 2.0 * (lam * lam / a).clamp(0.0, 1.0).sqrt().asin();
            if lam < 0.0 {
                beta = -beta;
            }
            return a * a.sqrt() * ((alfa - alfa.sin()) - (beta - beta.sin())) / 2.0;
        }
        let alfa = 2.0 * x.acosh();
        let mut beta = 2.0 * (-lam * lam / a).sqrt().asinh();
        if lam < 0.0 {
            beta = -beta;
        }
        return -a * (-a).sqrt() * ((beta - beta.sinh()) - (alfa - alfa.sinh())) / 2.0;
    }
    let k = lam * lam;
    // Written as a product it keeps its digits near x = -1, where the longest flights are.
    let e = (x - 1.0) * (x + 1.0);
    let z = (1.0 + k * e).max(0.0).sqrt();
    if dist < 0.01 {
        let eta = z - lam * x;
        let s1 = 0.5 * (1.0 - lam - x * eta);
        let q = 4.0 / 3.0 * near_parabola_series(s1);
        return (eta.powi(3) * q + 4.0 * lam * eta) / 2.0;
    }
    let y = e.abs().sqrt();
    let g = x * z - lam * e;
    let d = if e < 0.0 { g.clamp(-1.0, 1.0).acos() } else { (y * (z - lam * x) + g).ln() };
    (x - lam * z - d / y) / e
}

/// The shape `x` whose flight time is `time`: -1 for one that takes for ever, 1 for a parabola, above 1 for a
/// hyperbola. There is one for every time above 0.
fn shape_for_time(lam: f64, time: f64) -> Option<f64> {
    let lam2 = lam * lam;
    let lam3 = lam2 * lam;
    let t00 = lam.clamp(-1.0, 1.0).acos() + lam * (1.0 - lam2).max(0.0).sqrt();
    let t1 = 2.0 / 3.0 * (1.0 - lam3);
    let mut x = if time > 40.0 {
        // Nearly a whole turn of a very long ellipse: its time is pi / (1 - x^2)^(3/2) and little more.
        -(1.0 - (std::f64::consts::PI / time).powf(2.0 / 3.0)).sqrt()
    } else if time >= t00 {
        -(time - t00) / (time - t00 + 4.0)
    } else if time <= t1 {
        t1 * (t1 - time) / (0.4 * (1.0 - lam2 * lam3) * time) + 1.0
    } else {
        (time / t00).powf(std::f64::consts::LN_2 / (t1 / t00).ln()) - 1.0
    };
    // The longer the flight the smaller x, so every look narrows the span in which the answer lies.
    let (mut least, mut most) = (-1.0, f64::INFINITY);
    for _ in 0..200 {
        let tof = flight_time(x, lam);
        if tof > time {
            least = x;
        } else {
            most = x;
        }
        let next = better_shape(x, lam, tof, time).filter(|n| *n > least && *n < most);
        let next = next.unwrap_or(if most.is_finite() { 0.5 * (least + most) } else { 2.0 * x + 1.0 });
        if (next - x).abs() < 1e-13 * x.abs().max(1.0) {
            return Some(next);
        }
        x = next;
    }
    ((flight_time(x, lam) - time).abs() < 1e-9 * time.max(1.0)).then_some(x)
}

/// One step of Householder's method from the shape `x` with flight time `tof` towards the one with `time`.
fn better_shape(x: f64, lam: f64, tof: f64, time: f64) -> Option<f64> {
    let lam2 = lam * lam;
    let lam3 = lam2 * lam;
    let mut umx2 = (1.0 - x) * (1.0 + x);
    if umx2.abs() < 1e-13 {
        umx2 = if umx2 >= 0.0 { 1e-13 } else { -1e-13 };
    }
    let y = (1.0 - lam2 * umx2).max(1e-300).sqrt();
    let y2 = y * y;
    let y3 = y2 * y;
    let dt = (3.0 * tof * x - 2.0 + 2.0 * lam3 * x / y) / umx2;
    let ddt = (3.0 * tof + 5.0 * x * dt + 2.0 * (1.0 - lam2) * lam3 / y3) / umx2;
    let dddt = (7.0 * x * ddt + 8.0 * dt - 6.0 * (1.0 - lam2) * lam2 * lam3 * x / y3 / y2) / umx2;
    let delta = tof - time;
    let den = dt * (dt * dt - delta * ddt) + dddt * delta * delta / 6.0;
    let next = x - delta * (dt * dt - delta * ddt / 2.0) / den;
    (den != 0.0 && next.is_finite()).then_some(next)
}

/// The direct transfer (less than one turn) from `r1` to `r2` in `tof` seconds: velocities at both ends.
/// It goes round the same way as `north`. None when there is no such transfer: from or to the centre, straight out or
/// in, or in no time at all.
pub fn lambert(mu: f64, r1: DVec3, r2: DVec3, tof: f64, north: DVec3) -> Option<(DVec3, DVec3)> {
    let (d1, d2) = (r1.length(), r2.length());
    let c = (r2 - r1).length();
    let sound = mu > 0.0 && tof > 0.0 && d1 > 0.0 && d2 > 0.0 && c > 1e-12 * (d1 + d2);
    if !(sound && (mu * tof * (d1 + d2)).is_finite()) {
        return None;
    }
    let s = 0.5 * (d1 + d2 + c);
    let (i1, i2) = (r1 * (1.0 / d1), r2 * (1.0 / d2));
    let hv = i1.cross(i2);
    let hn = hv.length();
    let ih = if hn < 1e-10 {
        // Half a turn: any plane will do, so take the one nearest the reference.
        if i1.dot(i2) > 0.0 {
            return None;
        }
        let ih = unit(north - i1 * north.dot(i1));
        if ih == DVec3::ZERO {
            return None;
        }
        ih
    } else {
        hv * (1.0 / hn)
    };
    let lam2 = (1.0 - c / s).max(0.0);
    let mut lam = lam2.sqrt();
    let (t1, t2) = if ih.dot(north) < 0.0 {
        lam = -lam;
        (i1.cross(ih), i2.cross(ih))
    } else {
        (ih.cross(i1), ih.cross(i2))
    };
    let (t1, t2) = (unit(t1), unit(t2));
    let x = shape_for_time(lam, (2.0 * mu / (s * s * s)).sqrt() * tof)?;
    let gamma = (mu * s / 2.0).sqrt();
    let rho = (d1 - d2) / c;
    let sigma = (1.0 - rho * rho).max(0.0).sqrt();
    let y = (1.0 - lam2 + lam2 * x * x).max(0.0).sqrt();
    let vr1 = gamma * ((lam * y - x) - rho * (lam * y + x)) / d1;
    let vr2 = -gamma * ((lam * y - x) + rho * (lam * y + x)) / d2;
    let vt = gamma * sigma * (y + lam * x);
    Some((i1 * vr1 + t1 * (vt / d1), i2 * vr2 + t2 * (vt / d2)))
}

/// The velocity at `r` on the hyperbola that leaves with excess velocity `excess`, and its eccentricity.
/// None when `r` lies on the line of `excess`.
pub fn escape_velocity(mu: f64, r: DVec3, excess: DVec3) -> Option<(DVec3, f64)> {
    let (rr, w) = (r.length(), excess.length());
    if !(rr > 0.0 && w > 0.0 && (mu * rr * w).is_finite()) {
        return None;
    }
    let (rh, sh) = (r * (1.0 / rr), excess * (1.0 / w));
    let cos_d = rh.dot(sh);
    let hv = rh.cross(sh);
    let sin_d = hv.length();
    if sin_d < 1e-9 {
        return None;
    }
    let hh = hv * (1.0 / sin_d);
    let k = rr * w * w / mu;
    let q = 0.5 * (k * sin_d + (k * k * sin_d * sin_d + 4.0 * k * (1.0 - cos_d)).sqrt());
    let f = (mu / (mu / (w * w) * q * q)).sqrt();
    let vr = f * (q * cos_d + sin_d);
    let vt = f * (1.0 - cos_d + q * sin_d);
    Some((rh * vr + hh.cross(rh) * vt, (1.0 + q * q).sqrt()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Conic;

    #[test]
    fn a_transfer_arrives_where_and_when_it_should() {
        let mu = 6.084e12;
        let a = DVec3::new(9e5, 0.0, 0.0);
        for (b, tof) in [
            (DVec3::new(-1.44e7, 1e6, 0.0), 40_000.0),
            (DVec3::new(2e6, 3e6, 5e5), 4_000.0),
            (DVec3::new(0.0, -5e6, 1e5), 30_000.0),
        ] {
            let (v1, v2) = lambert(mu, a, b, tof, DVec3::Z).unwrap();
            let (r, v) = Conic::from_state(mu, a, v1, 0.0).unwrap().state(tof);
            assert!((r - b).length() < 1.0, "{r:?} is not {b:?}");
            assert!((v - v2).length() < 1e-3);
        }
    }

    #[test]
    fn an_escape_leaves_along_the_asked_direction() {
        let mu = 6.084e12;
        let r = DVec3::new(9e5, 0.0, 0.0);
        let want = DVec3::new(300.0, 700.0, 50.0);
        let (v, e) = escape_velocity(mu, r, want).unwrap();
        assert!(e > 1.0);
        let c = Conic::from_state(mu, r, v, 0.0).unwrap();
        let far = c.state(1e9).1;
        assert!((far - want).length() / want.length() < 1e-2, "{far:?}");
    }
}
