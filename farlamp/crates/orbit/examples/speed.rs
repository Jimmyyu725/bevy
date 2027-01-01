//! How long one look along an orbit takes: `cargo run --release -p farlamp-orbit --example speed`.
//!
//! Prints the best of many rounds, so that a busy machine does not blur it.

use farlamp_orbit::Conic;
use glam::DVec3;
use std::hint::black_box;
use std::time::Instant;

// Synthetic reference: a circular orbit at 900 km moves at 2,600 m/s.
const MU: f64 = 6.084e12;

/// Nanoseconds for one call of `state` on orbits that start at 9e5 m with these speeds across the radius.
fn state(speeds: [f64; 2], climb: f64) -> f64 {
    let orbits: Vec<Conic> = (0..64)
        .map(|i| speeds[0] + (speeds[1] - speeds[0]) * f64::from(i) / 63.0)
        .filter_map(|v| Conic::from_state(MU, DVec3::new(9e5, 0.0, 0.0), DVec3::new(climb, v, 30.0), 0.0))
        .collect();
    let times: Vec<f64> = (0..256).map(|i| 40.0 * f64::from(i) + 0.37).collect();
    let mut best = f64::INFINITY;
    for _ in 0..400 {
        let start = Instant::now();
        for o in &orbits {
            for &t in &times {
                black_box(black_box(o).state(black_box(t)));
            }
        }
        best = best.min(start.elapsed().as_nanos() as f64);
    }
    best / (orbits.len() * times.len()) as f64
}

fn main() {
    let escape = (2.0 * MU / 9e5f64).sqrt();
    for (what, speeds, climb) in [
        ("nearly round", [2550.0, 2650.0], 0.0),
        ("ordinary ellipse, e 0.05 to 0.6", [2650.0, 3285.0], 100.0),
        ("long ellipse, e 0.8 to 0.95", [3488.0, 3631.0], 0.0),
        ("almost a parabola", [escape * 0.999, escape * 1.001], 0.0),
        ("hyperbola, e 1.1 to 3", [3768.0, 5200.0], 0.0),
    ] {
        println!("{what}: {:.1} ns", state(speeds, climb));
    }
}
