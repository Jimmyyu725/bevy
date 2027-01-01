//! Regression tests for two-body dynamics, transfer geometry, close approaches and numerical solvers.
//! The reference potential is synthetic: a 900 km circular orbit has speed 2,600 m/s.

use farlamp_orbit::{
    BurnAxes, Conic, circular_speed, eccentric_anomaly, encounter_from_relative, escape_velocity, find_encounter,
    golden_min, hyperbolic_anomaly, lambert, nelder_mead, newton,
};
use glam::DVec3;
use std::f64::consts::{PI, TAU};

const MU: f64 = 6.084e12;

fn wrap_pi(a: f64) -> f64 {
    a - TAU * ((a + PI) / TAU).floor()
}

/// Exact parabolic radius from periapsis `(rp, 0, 0)` moving along `+Y` via Barker's equation.
fn barker_radius(mu: f64, rp: f64, t: f64) -> f64 {
    let w = (mu / (2.0 * rp.powi(3))).sqrt() * t;
    let b = 1.5 * w;
    let s = (b + (b * b + 1.0).sqrt()).cbrt();
    let d = s - 1.0 / s;
    rp * (1.0 + d * d)
}

// ============================================================================
// What always held
// ============================================================================

#[test]
fn conic_conservation_of_energy_and_angular_momentum_all_kinds() {
    let cases = [
        // Circular equatorial
        (DVec3::new(9.0e5, 0.0, 0.0), DVec3::new(0.0, circular_speed(MU, 9.0e5), 0.0)),
        // Eccentric inclined
        (DVec3::new(9.0e5, 1.0e5, -2.0e5), DVec3::new(300.0, 2900.0, 900.0)),
        // Retrograde equatorial (inc = 180 deg)
        (DVec3::new(1.15e6, 0.0, 0.0), DVec3::new(0.0, -2400.0, 0.0)),
        // High-eccentricity ellipse (e ~ 0.999)
        (DVec3::new(9.0e5, 0.0, 0.0), DVec3::new(0.0, (MU * 1.999 / 9.0e5).sqrt(), 0.0)),
        // Hyperbola (e ~ 1.05)
        (DVec3::new(9.0e5, 0.0, 0.0), DVec3::new(0.0, (MU * 2.05 / 9.0e5).sqrt(), 0.0)),
        // Fast hyperbola (e ~ 2.5)
        (DVec3::new(9.0e5, 0.0, 0.0), DVec3::new(0.0, (MU * 3.5 / 9.0e5).sqrt(), 0.0)),
    ];
    for (r0, v0) in cases {
        let c = Conic::from_state(MU, r0, v0, 100.0).unwrap();
        let e0 = 0.5 * v0.length_squared() - MU / r0.length();
        let h0 = r0.cross(v0);
        let times = if c.is_closed() {
            [100.0, 100.0 + 1e-6, 100.0 + 0.5 * c.period(), 100.0 + c.period() * 1e5, 100.0 - 1e4]
        } else {
            [100.0, 100.0 + 1e-6, 100.0 + 1e3, 100.0 + 1e6, 100.0 - 1e3]
        };
        for t in times {
            let (r, v) = c.state(t);
            assert!(r.is_finite() && v.is_finite());
            let e = 0.5 * v.length_squared() - MU / r.length();
            let h = r.cross(v);
            assert!((e - e0).abs() <= 1e-7 * e0.abs().max(1.0), "energy drift at t={t}: {e} vs {e0}");
            assert!((h - h0).length() <= 1e-7 * h0.length(), "h drift at t={t}: {h:?} vs {h0:?}");
        }
    }
}

#[test]
fn conic_inverses_round_trip() {
    for (r0, v0) in [
        (DVec3::new(9.0e5, 1.0e5, -2.0e5), DVec3::new(300.0, 2900.0, 900.0)),
        (DVec3::new(1.15e6, 0.0, 0.0), DVec3::new(0.0, -2400.0, 0.0)),
        (DVec3::new(9.0e5, 0.0, 0.0), DVec3::new(0.0, 4200.0, 300.0)),
    ] {
        let c = Conic::from_state(MU, r0, v0, 50.0).unwrap();
        // elements <-> from_elements
        let back = Conic::from_elements(MU, &c.elements());
        let (r1, v1) = c.state(500.0);
        let (r2, v2) = back.state(500.0);
        assert!((r1 - r2).length() < 1e-4 && (v1 - v2).length() < 1e-7);

        // true_anomaly <-> time_at_true_anomaly <-> at_true_anomaly
        for nu in [-2.0, -0.5, 0.0, 0.7, 1.8] {
            if let Some(t) = c.time_at_true_anomaly(nu, 50.0) {
                assert!((c.position(t) - c.at_true_anomaly(nu)).length() < 1e-3);
                assert!(wrap_pi(c.true_anomaly(t) - nu).abs() < 1e-9);
            }
        }

        // time_rising_through / time_falling_through
        let r_mid = if c.is_closed() { 0.5 * (c.periapsis() + c.apoapsis()) } else { 2.0 * c.periapsis() };
        if let Some(t_up) = c.time_rising_through(r_mid, 50.0) {
            let (r, v) = c.state(t_up);
            assert!((r.length() - r_mid).abs() < 1e-3 && r.dot(v) > 0.0);
        }
        if let Some(t_dn) = c.time_falling_through(r_mid, -1e6) {
            let (r, v) = c.state(t_dn);
            assert!((r.length() - r_mid).abs() < 1e-3 && r.dot(v) < 0.0);
        }

        // BurnAxes vector <-> components
        let ax = BurnAxes::at(r1, v1);
        let dv = DVec3::new(15.0, -9.0, 42.0);
        assert!((ax.vector(ax.components(dv)) - dv).length() < 1e-10);
    }
}

#[test]
fn anomalies_near_zero_and_pi() {
    for e in [0.0, 0.5, 0.99, 0.99999] {
        for m in [-PI, -PI + 1e-7, -1e-7, 0.0, 1e-7, PI - 1e-7, PI, 1000.0 * TAU + 1e-5] {
            let ea = eccentric_anomaly(m, e);
            let m_wrap = wrap_pi(m);
            let res = (ea - e * ea.sin() - m_wrap).abs();
            assert!(ea.is_finite() && res < 1e-11, "eccentric_anomaly(m={m}, e={e}): ea={ea}, res={res:e}");
        }
    }
    for e in [1.001, 1.1, 2.5, 20.0] {
        for m in [-100.0, -1.0, -1e-6, 0.0, 1e-6, 1.0, 100.0] {
            let h = hyperbolic_anomaly(m, e);
            let res = (e * h.sinh() - h - m).abs();
            assert!(h.is_finite() && res < 1e-11 * m.abs().max(1.0), "hyperbolic_anomaly(m={m}, e={e}): res={res:e}");
        }
    }
}

#[test]
fn lambert_angles_retrograde_parabolic_and_no_solution() {
    let r1 = DVec3::new(1.0e6, 0.0, 0.0);
    let period = TAU * (1.0e6_f64.powi(3) / MU).sqrt();

    // Equal-radius transfers near 0°, 180° and 360°
    for deg in [1e-4_f64, 0.1, 90.0, 179.99, 180.0, 180.01, 270.0, 359.9, 359.999] {
        let a = deg.to_radians();
        let r2 = DVec3::new(1.0e6 * a.cos(), 1.0e6 * a.sin(), 0.0);
        let tof = period * (deg / 360.0);
        let (v1, v2) = lambert(MU, r1, r2, tof, DVec3::Z).expect("valid transfer");
        let (r_end, v_end) = Conic::from_state(MU, r1, v1, 0.0).unwrap().state(tof);
        assert!((r_end - r2).length() < 1.0 && (v_end - v2).length() < 1e-2, "deg={deg}");
    }

    // Retrograde transfer (north = -Z): goes clockwise from +X to +Y (270 deg)
    let r2_ret = DVec3::new(0.0, 1.4e6, 0.0);
    let (v1, v2) = lambert(MU, r1, r2_ret, 3000.0, -DVec3::Z).expect("retrograde transfer");
    assert!(r1.cross(v1).z < 0.0, "expected retrograde angular momentum");
    let (r_end, v_end) = Conic::from_state(MU, r1, v1, 0.0).unwrap().state(3000.0);
    assert!((r_end - r2_ret).length() < 1.0 && (v_end - v2).length() < 1e-2);

    // Exact parabolic transfer energy == 0
    let r2_p = DVec3::new(0.0, 2.0e6, 0.0);
    let (d1, d2, c) = (r1.length(), r2_p.length(), (r2_p - r1).length());
    let s = 0.5 * (d1 + d2 + c);
    let lam = (1.0 - c / s).sqrt();
    let tof_p = (2.0 / 3.0 * (1.0 - lam.powi(3))) / (2.0 * MU / s.powi(3)).sqrt();
    let (vp1, vp2) = lambert(MU, r1, r2_p, tof_p, DVec3::Z).expect("parabolic transfer");
    let ep1 = 0.5 * vp1.length_squared() - MU / d1;
    let ep2 = 0.5 * vp2.length_squared() - MU / d2;
    assert!(ep1.abs() < 1.0 && (ep1 - ep2).abs() < 1e-3);

    // No-solution inputs return None
    assert!(lambert(MU, r1, r2_p, 0.0, DVec3::Z).is_none());
    assert!(lambert(MU, r1, r2_p, -10.0, DVec3::Z).is_none());
    assert!(lambert(MU, r1, r1, 100.0, DVec3::Z).is_none());
    assert!(lambert(MU, r1, DVec3::new(2.0e6, 0.0, 0.0), 100.0, DVec3::Z).is_none());
    assert!(lambert(MU, r1, -r1, 1000.0, DVec3::X).is_none());
}

#[test]
fn escape_velocity_matches_asymptote_and_energy() {
    let r = DVec3::new(9.0e5, 0.0, 0.0);
    for want in [DVec3::new(0.0, 500.0, 0.0), DVec3::new(-400.0, 200.0, 150.0), DVec3::new(600.0, -300.0, 0.0)] {
        let (v, e) = escape_velocity(MU, r, want).unwrap();
        let c = Conic::from_state(MU, r, v, 0.0).unwrap();
        assert!((c.e - e).abs() < 1e-6);
        let energy = 0.5 * v.length_squared() - MU / r.length();
        assert!((energy - 0.5 * want.length_squared()).abs() < 1e-4);
        let nu_inf = (-1.0 / c.e).acos();
        let asym = c.p * nu_inf.cos() + c.q * nu_inf.sin();
        assert!((asym - want.normalize()).length() < 1e-9);
    }
    assert!(escape_velocity(MU, r, DVec3::X * 500.0).is_none());
    assert!(escape_velocity(MU, DVec3::ZERO, DVec3::Y * 500.0).is_none());
}

#[test]
fn encounters_grazing_starting_inside_and_two_in_one_revolution() {
    let v_moon = circular_speed(MU, 1.44e7);
    let moon = Conic::from_state(MU, DVec3::new(1.44e7, 0.0, 0.0), DVec3::new(0.0, v_moon, 0.0), 0.0).unwrap();
    let moon_mu = 9.0e10;
    let soi = 2.64e6;

    // 1. Direct transfer aimed at moon at t = 32_000
    let start = DVec3::new(9.0e5, 0.0, 0.0);
    let tof = 32_000.0;
    let (v, _) = lambert(MU, start, moon.position(tof), tof, DVec3::Z).unwrap();
    let ship = Conic::from_state(MU, start, v, 0.0).unwrap();

    // Start inside the SOI on each side of closest approach. Only the incoming pass enters immediately.
    let inside_app = find_encounter(&ship, &moon, moon_mu, soi, tof - 500.0, 35_000.0, 60);
    assert_eq!(inside_app.t_enter, Some(tof - 500.0));
    assert!(inside_app.closest < 10.0);
    let inside_rec = find_encounter(&ship, &moon, moon_mu, soi, 32_500.0, 38_000.0, 60);
    assert_eq!((inside_rec.t_enter, inside_rec.t_closest), (None, 32_500.0));

    // 2. Grazing encounter: miss moon centre by soi - 2000 m at t = 32_000
    let target_graze = moon.position(tof) + moon.position(tof).normalize() * (soi - 2_000.0);
    let (vg, _) = lambert(MU, start, target_graze, tof, DVec3::Z).unwrap();
    let ship_g = Conic::from_state(MU, start, vg, 0.0).unwrap();
    let graze = find_encounter(&ship_g, &moon, moon_mu, soi, 0.0, 60_000.0, 120);
    assert!(graze.hits(), "grazing encounter missed: {graze:?}");
    let t_in = graze.t_enter.unwrap();
    assert!(((ship_g.position(t_in) - moon.position(t_in)).length() - soi).abs() < 10.0);

    // 3. Repeated encounters: verify the search returns the first entry.
    // The inner orbit laps the outer one. Their radial separation must stay below the encounter radius.
    // Start on opposite sides so that the first approach lies strictly after the search begins.
    let fast_ship =
        Conic::from_state(MU, DVec3::new(-1.2e7, 0.0, 0.0), DVec3::new(0.0, -circular_speed(MU, 1.2e7), 0.0), 0.0)
            .unwrap();
    let span = 2.0 * fast_ship.period() * 5.0;
    let first = find_encounter(&fast_ship, &moon, moon_mu, soi, 0.0, span, 400);
    assert!(first.hits(), "expected encounter");
    let t1 = first.t_enter.unwrap();
    // Search after leaving first SOI should find a second encounter within span
    let second = find_encounter(&fast_ship, &moon, moon_mu, soi, first.t_closest + 20_000.0, span, 400);
    assert!(second.hits() && second.t_enter.unwrap() > t1, "expected second encounter after first");
}

#[test]
fn solvers_without_sign_change_and_refusal() {
    // No root (strictly positive f(x) = x^2 + 1): newton terminates cleanly without panic or NaN.
    let (u, f) = newton(|u| Some(vec![u[0] * u[0] + 1.0]), &[3.0], &[1e-6], 1e-10, 30).unwrap();
    assert!(u[0].is_finite() && f[0] >= 1.0);
    // Double root f(x) = x^2 converges toward 0.
    let (u2, f2) = newton(|u| Some(vec![u[0] * u[0]]), &[1.0], &[1e-6], 1e-8, 40).unwrap();
    assert!(u2[0].abs() < 1e-3 && f2[0].abs() < 1e-6);
    // Refused start returns None.
    assert!(newton(|_| None, &[1.0], &[1e-6], 1e-8, 10).is_none());
    // Nelder-Mead minimizes Rosenbrock-like valley.
    let (p, v) = nelder_mead(|x| (x[0] - 2.0).powi(2) + (x[1] + 1.0).powi(2), &[0.0, 0.0], &[0.5, 0.5], 300);
    assert!(v < 1e-8 && (p[0] - 2.0).abs() < 1e-3 && (p[1] + 1.0).abs() < 1e-3);
}

// ============================================================================
// What was wrong once
// ============================================================================

#[test]
fn golden_min_stops_where_numbers_lie_no_closer() {
    let mut evals = 0usize;
    let x = golden_min(
        |t| {
            evals += 1;
            assert!(evals <= 5_000, "golden_min did not terminate after {evals} evaluations (t={t})");
            (t - (1.0e12 + 3.0)).powi(2)
        },
        1.0e12,
        1.0e12 + 10.0,
        1e-6,
    );
    assert!((x - (1.0e12 + 3.0)).abs() < 1e-2);
}

#[test]
fn an_escape_at_just_the_escape_speed_follows_barkers_equation() {
    let h = hyperbolic_anomaly(1e-3, 1.0 + 1e-9);
    assert!(h.is_finite(), "hyperbolic_anomaly(1e-3, 1+1e-9) = {h}");
    assert!(((1.0 + 1e-9) * h.sinh() - h - 1e-3).abs() < 1e-10);

    // Exact parabolic escape trajectory via Conic::from_state produces NaN at large dt.
    let rp = 9.0e5;
    let v_esc = (2.0 * MU / rp).sqrt();
    let c = Conic::from_state(MU, DVec3::new(rp, 0.0, 0.0), DVec3::new(0.0, v_esc, 0.0), 0.0).unwrap();
    let (r, v) = c.state(1.0e10);
    let want_r = barker_radius(MU, rp, 1.0e10);
    assert!(r.is_finite() && v.is_finite(), "parabolic state(1e10) returned non-finite r={r:?}, v={v:?}");
    assert!((r.length() - want_r).abs() / want_r < 1e-3);
}

#[test]
fn a_bound_orbit_stays_bound_however_long_it_is() {
    // 1. Bound ellipse e = 1 - 5e-10 observed at apoapsis.
    let e_true = 1.0 - 5e-10;
    let rp = 1.0e6;
    let a_true = rp / (1.0 - e_true);
    let ra = a_true * (1.0 + e_true);
    let va = (MU * (2.0 / ra - 1.0 / a_true)).sqrt();
    let r0 = DVec3::new(-ra, 0.0, 0.0);
    let v0 = DVec3::new(0.0, -va, 0.0);
    let c = Conic::from_state(MU, r0, v0, 0.0).unwrap();
    let (r_back, _) = c.state(0.0);
    assert!(c.is_closed(), "bound ellipse (energy < 0) was turned into hyperbola e={}, a={:e}", c.e, c.a);
    assert!(
        (r_back - r0).length() / ra < 1e-6,
        "state(0) jumped from apoapsis {ra:e} to {:e} (r_back={r_back:?})",
        r_back.length()
    );

    // 2. Near-radial bound transfer returned by lambert at 0.001 deg.
    let r1 = DVec3::new(1.0e6, 0.0, 0.0);
    let ang = 0.001_f64.to_radians();
    let r2 = DVec3::new(1.4e6 * ang.cos(), 1.4e6 * ang.sin(), 0.0);
    let (v1, _) = lambert(MU, r1, r2, 2000.0, DVec3::Z).unwrap();
    let energy = 0.5 * v1.length_squared() - MU / r1.length();
    assert!(energy < 0.0, "setup requires bound transfer");
    let c2 = Conic::from_state(MU, r1, v1, 0.0).unwrap();
    let (r_end, _) = c2.state(2000.0);
    assert!(
        (r_end - r2).length() < 10.0,
        "near-radial bound transfer missed target by {:.1} m (c2.e={:.12}, c2.a={:e})",
        (r_end - r2).length(),
        c2.e,
        c2.a
    );
}

#[test]
fn a_transfer_is_found_for_every_time_of_flight_but_not_from_the_centre() {
    let r1 = DVec3::new(1.0e6, 0.0, 0.0);
    let r2 = DVec3::new(0.0, 2.0e6, 0.0);

    // Valid long-TOF direct elliptic transfer (tof = 1e8 s) returns None.
    let res = lambert(MU, r1, r2, 1.0e8, DVec3::Z);
    assert!(res.is_some(), "lambert returned None for valid direct elliptic transfer at tof=1e8 s");

    // Zero-length r1 must return None, not Some(NaN).
    let zero_res = lambert(MU, DVec3::ZERO, r2, 100.0, DVec3::Z);
    assert!(zero_res.is_none(), "lambert(r1=0) returned {zero_res:?} instead of None");
}

#[test]
fn a_hit_between_the_first_or_last_two_looks_is_seen() {
    let v_moon = circular_speed(MU, 1.44e7);
    let moon = Conic::from_state(MU, DVec3::new(1.44e7, 0.0, 0.0), DVec3::new(0.0, v_moon, 0.0), 0.0).unwrap();
    let start = DVec3::new(9.0e5, 0.0, 0.0);
    let tof = 32_000.0;
    let (v, _) = lambert(MU, start, moon.position(tof), tof, DVec3::Z).unwrap();
    let ship = Conic::from_state(MU, start, v, 0.0).unwrap();
    let soi = 2.64e6;

    // Collision at t = 32_000 lies inside the first interval [26_000, 44_000] (k = 0 is minimum).
    let first_win = find_encounter(&ship, &moon, 9.0e10, soi, 26_000.0, 62_000.0, 2);
    assert!(first_win.hits(), "missed direct collision inside first interval [ts[0], ts[1]]: {first_win:?}");

    // Collision at t = 32_000 lies inside the last interval [19_000, 38_000] (k = n is minimum).
    let last_win = find_encounter(&ship, &moon, 9.0e10, soi, 0.0, 38_000.0, 2);
    assert!(last_win.hits(), "missed direct collision inside last interval [ts[n-1], ts[n]]: {last_win:?}");
}

#[test]
fn a_miss_has_the_energy_it_has_where_it_is() {
    let mu = 1.0e11;
    let r = DVec3::new(1.0e7, 0.0, 0.0); // well outside the encounter sphere
    let v = DVec3::new(0.0, 200.0, 0.0);
    let (rp, _inc, energy) = encounter_from_relative(mu, r, v);
    let true_energy = 0.5 * v.length_squared() - mu / r.length(); // +10,000 J/kg > 0
    assert!(
        energy > 0.0 && (energy - true_energy).abs() < 1.0,
        "miss energy={energy:.2} J/kg (unphysical negative), true={true_energy:.2} J/kg"
    );
    assert!(
        rp <= r.length(),
        "gravity cannot push periapsis outward: periapsis={rp:.1} m > closest={:.1} m",
        r.length()
    );
}

#[test]
fn newton_solves_square_and_overdetermined_systems() {
    // 1. Consistent overdetermined linear system f(x) = [x - 1, 2x - 2], exact root x = 1.
    let (u1, f1) = newton(|u| Some(vec![u[0] - 1.0, 2.0 * u[0] - 2.0]), &[5.0], &[1e-6], 1e-10, 20).unwrap();
    assert!((u1[0] - 1.0).abs() < 1e-6, "overdetermined system stalled: u={u1:?}, f={f1:?}");

    // 2. Square linear system with kappa(J) ~ 2e9, exact root (1, 1); J*J^T squares kappa to ~4e18.
    let (u2, f2) = newton(
        |u| Some(vec![u[0] + u[1] - 2.0, u[0] + (1.0 + 1e-9) * u[1] - (2.0 + 1e-9)]),
        &[0.0, 0.0],
        &[1e-6, 1e-6],
        1e-12,
        30,
    )
    .unwrap();
    assert!(
        (u2[0] - 1.0).abs() < 1e-3 && (u2[1] - 1.0).abs() < 1e-3,
        "ill-conditioned 2x2 stalled: u={u2:?}, f={f2:?}"
    );
}
