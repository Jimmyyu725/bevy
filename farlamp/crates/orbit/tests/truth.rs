//! Orbits of every shape against a table worked out with seventy digits (see `truth.py`).

use farlamp_orbit::Conic;
use glam::DVec3;

struct Case {
    mu: f64,
    r: DVec3,
    v: DVec3,
    dt: f64,
    to: (DVec3, DVec3),
    /// What rounding the numbers that go in changes in the place and the velocity that come out.
    blur: (f64, f64),
}

fn cases() -> Vec<Case> {
    include_str!("truth.txt")
        .lines()
        .map(|l| {
            let x: Vec<f64> = l.split(' ').map(|w| w.parse().unwrap()).collect();
            let v = |i: usize| DVec3::new(x[i], x[i + 1], x[i + 2]);
            Case { mu: x[0], r: v(1), v: v(4), dt: x[7], to: (v(8), v(11)), blur: (x[14], x[15]) }
        })
        .collect()
}

#[test]
fn every_shape_of_orbit_leads_where_seventy_digits_say() {
    let mut worst = (0.0f64, 0.0f64);
    let mut wrong = Vec::new();
    for (i, c) in cases().iter().enumerate() {
        let o = Conic::from_state(c.mu, c.r, c.v, 0.0).unwrap_or_else(|| panic!("line {}: no orbit", i + 1));
        let (r, v) = o.state(c.dt);
        let (dr, dv) = ((r - c.to.0).length(), (v - c.to.1).length());
        // The digits of the answer itself, and as many roundings of the question as the way has steps.
        let whole = c.to.0.length();
        let speed = c.to.1.length().max((c.mu / whole).sqrt());
        let share = (dr / (1e-15 * whole + c.blur.0), dv / (1e-15 * speed + c.blur.1));
        worst = (worst.0.max(share.0), worst.1.max(share.1));
        if share.0 > 50.0 || share.1 > 50.0 {
            wrong.push(format!(
                "line {}: e {}, {share:.0?} times what rounding does, {dr:.1e} m, {dv:.1e} m/s",
                i + 1,
                o.e
            ));
        }
    }
    assert!(wrong.is_empty(), "{} of {}\n{}", wrong.len(), cases().len(), wrong.join("\n"));
    println!("worst: {worst:?} times what rounding does");
}

#[test]
fn a_state_comes_back_from_its_orbit() {
    let mut worst = 0.0f64;
    for c in cases().iter().filter(|c| c.dt == 0.0) {
        // At any time on the clock, not only at zero.
        for t in [0.0, 1234.5, -7.7e6, 3e9] {
            let (r, v) = Conic::from_state(c.mu, c.r, c.v, t).unwrap().state(t);
            let speed = c.v.length().max((c.mu / c.r.length()).sqrt());
            worst = worst.max((r - c.r).length() / c.r.length()).max((v - c.v).length() / speed);
        }
    }
    assert!(worst < 1e-13, "{worst:e}");
}
