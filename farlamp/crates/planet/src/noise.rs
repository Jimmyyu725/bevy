//! Numbers that belong to places, and the smooth noise made from them.
//!
//! All noise is three-dimensional and read on the surface of the sphere, so there is no date line, pole or cube edge to
//! see. Every octave has a turned lattice of its own: no two line up, and no pattern of squares shows through.

use glam::{DMat3, DQuat, DVec3};

/// Scrambles a number so that neighbours have nothing in common.
#[inline(always)]
pub const fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// The number of a lattice cell under a seed.
#[inline(always)]
pub fn cell_number(seed: u64, i: i64, j: i64, k: i64) -> u64 {
    let x = (i as u64).wrapping_mul(ALONG[0]);
    let y = (j as u64).wrapping_mul(ALONG[1]);
    let z = (k as u64).wrapping_mul(ALONG[2]);
    mix(seed.wrapping_add(x).wrapping_add(y).wrapping_add(z))
}

const ALONG: [u64; 3] = [0x9e37_79b9_7f4a_7c15, 0xc2b2_ae3d_27d4_eb4f, 0x1656_67b1_9e37_79f9];

/// A stream of numbers for setting things up: the same seed always gives the same stream.
#[derive(Clone, Debug)]
pub struct Dice(u64);

impl Dice {
    pub fn new(seed: u64) -> Self {
        Self(mix(seed ^ 0x6a09_e667_f3bc_c908))
    }

    pub fn number(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(ALONG[0]);
        mix(self.0)
    }

    /// From 0 up to 1.
    pub fn share(&mut self) -> f64 {
        share(self.number())
    }

    /// Any way round, all equally likely. Uses no sines, so that every machine finds the same one.
    pub fn turn(&mut self) -> DMat3 {
        loop {
            let q = [0; 4].map(|_| self.share() * 2.0 - 1.0);
            let n: f64 = q.iter().map(|x| x * x).sum();
            if (0.01..1.0).contains(&n) {
                let k = n.sqrt().recip();
                return DMat3::from_quat(DQuat::from_xyzw(q[0] * k, q[1] * k, q[2] * k, q[3] * k));
            }
        }
    }
}

/// A hash as a number from 0 up to 1.
#[inline(always)]
pub fn share(h: u64) -> f64 {
    (h >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// Rises smoothly from 0 at `a` to 1 at `b`; falls when `b` is less than `a`.
#[inline(always)]
pub fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
pub fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// The ways the noise may lean at a lattice point: spread evenly over the sphere, with a sum of exactly zero.
static LEANS: [[f64; 3]; 256] = leans();

const fn leans() -> [[f64; 3]; 256] {
    // A spiral turning by the golden angle covers a half sphere evenly; the other half is its mirror image.
    const TURN: [f64; 2] = [-0.737_368_878_078_319_7, 0.675_490_294_261_523_8];
    let mut out = [[0.0; 3]; 256];
    let (mut c, mut s) = (1.0, 0.0);
    let mut i = 0;
    while i < 128 {
        let z = (i as f64 + 0.5) / 128.0;
        let r = root(1.0 - z * z);
        out[2 * i] = [r * c, r * s, z];
        out[2 * i + 1] = [-r * c, -r * s, -z];
        (c, s) = (c * TURN[0] - s * TURN[1], s * TURN[0] + c * TURN[1]);
        i += 1;
    }
    out
}

/// A square root that can be taken while compiling.
const fn root(x: f64) -> f64 {
    let mut r = 1.0;
    let mut i = 0;
    while i < 60 {
        r = 0.5 * (r + x / r);
        i += 1;
    }
    r
}

/// One size of noise. Its hills and hollows are about one lattice step wide.
#[derive(Clone, Debug)]
pub struct Octave {
    /// From a unit direction to the lattice.
    turn: DMat3,
    shift: DVec3,
    seed: u64,
}

/// Lattice steps in the width of a hill, measured between crossings of zero.
const STEPS_PER_HILL: f64 = 0.77;
/// One over the largest sum the four corners can make, so that the noise never leaves -1 to 1.
const GAIN: f64 = 107.65;

/// The four lattice points round a place: the way to the place from each, and a number for each.
struct Corners {
    way: [DVec3; 4],
    number: [u64; 4],
}

impl Octave {
    /// `hills` is how many hills would lie side by side along the radius.
    pub fn new(dice: &mut Dice, hills: f64) -> Self {
        let turn = dice.turn() * (hills * STEPS_PER_HILL);
        let shift = DVec3::new(dice.share(), dice.share(), dice.share()) * 512.0;
        Self { turn, shift, seed: dice.number() }
    }

    #[inline(always)]
    fn corners(&self, dir: DVec3) -> Corners {
        // The lattice is made of cubes squeezed along their long diagonal, each cut into six equal tetrahedra.
        let q = self.turn * dir + self.shift;
        let s = (q.x + q.y + q.z) * (1.0 / 3.0);
        let (i, j, k) = ((q.x + s).floor(), (q.y + s).floor(), (q.z + s).floor());
        let t = (i + j + k) * (1.0 / 6.0);
        let d = DVec3::new(q.x - i + t, q.y - j + t, q.z - k + t);
        let (xy, yz, xz) = (d.x >= d.y, d.y >= d.z, d.x >= d.z);
        let one = [xy & xz, !xy & yz, !xz & !yz];
        let two = [xy | xz, !xy | yz, !xz | !yz];
        let n = [i as i64 as u64, j as i64 as u64, k as i64 as u64];
        let base = self
            .seed
            .wrapping_add(n[0].wrapping_mul(ALONG[0]))
            .wrapping_add(n[1].wrapping_mul(ALONG[1]))
            .wrapping_add(n[2].wrapping_mul(ALONG[2]));
        let step = |s: [bool; 3]| {
            let part = |a: usize| ALONG[a] & u64::from(s[a]).wrapping_neg();
            base.wrapping_add(part(0)).wrapping_add(part(1)).wrapping_add(part(2))
        };
        let away = |s: [bool; 3], g: f64| {
            let one = |b: bool| f64::from(u8::from(b));
            DVec3::new(d.x - one(s[0]) + g, d.y - one(s[1]) + g, d.z - one(s[2]) + g)
        };
        Corners {
            way: [d, away(one, 1.0 / 6.0), away(two, 1.0 / 3.0), DVec3::new(d.x - 0.5, d.y - 0.5, d.z - 0.5)],
            number: [base, step(one), step(two), step([true; 3])].map(stir),
        }
    }

    /// Noise from -1 to 1.
    #[inline]
    pub fn at(&self, dir: DVec3) -> f64 {
        let c = self.corners(dir);
        let mut sum = 0.0;
        for (d, h) in c.way.iter().zip(c.number) {
            let g = lean(h);
            let t = (0.5 - d.length_squared()).max(0.0);
            let t2 = t * t;
            sum += t2 * t2 * (g[0] * d.x + g[1] * d.y + g[2] * d.z);
        }
        sum * GAIN
    }

    /// The noise, and how it changes per unit of `dir` along the body's axes.
    #[inline]
    pub fn slope(&self, dir: DVec3) -> (f64, DVec3) {
        let c = self.corners(dir);
        let (mut sum, mut rise) = (0.0, DVec3::ZERO);
        for (d, h) in c.way.iter().zip(c.number) {
            let g = DVec3::from_array(*lean(h));
            let t = (0.5 - d.length_squared()).max(0.0);
            let (t2, along) = (t * t, g.dot(*d));
            sum += t2 * t2 * along;
            rise += g * (t2 * t2) - *d * (8.0 * t2 * t * along);
        }
        // A turn is undone by its transpose; the stretch stays in, because a tight lattice is a steep one.
        let r = DVec3::new(self.turn.x_axis.dot(rise), self.turn.y_axis.dot(rise), self.turn.z_axis.dot(rise));
        (sum * GAIN, r * GAIN)
    }

    /// Stripes that run square to `across` (a vector as long as there are stripes along the radius), but lose step with
    /// each other from one lattice point to the next, so that they fork and end like gullies. Returns the cosine and
    /// sine of the place between two stripes, and how clear the stripes are there, 0 to 1.
    #[inline]
    pub fn stripes(&self, dir: DVec3, across: DVec3) -> (f64, f64, f64) {
        let c = self.corners(dir);
        // From stripes per radius to stripes per lattice step: the turn is a stretch by its columns' length.
        let across = self.turn * across * (1.0 / self.turn.x_axis.length_squared());
        let (mut cos, mut sin, mut all) = (0.0, 0.0, 1e-12);
        for (d, h) in c.way.iter().zip(c.number) {
            let t = (0.5 - d.length_squared()).max(0.0);
            let w = t * t * t;
            let (x, y) = circle(across.dot(*d) + share(h));
            cos += w * x;
            sin += w * y;
            all += w;
        }
        let long = (cos * cos + sin * sin).sqrt().max(1e-12);
        (cos / long, sin / long, long / all)
    }
}

/// Cosine and sine of a share of a whole turn, to a thousandth: two parabolas and a correction.
#[inline(always)]
pub fn circle(turn: f64) -> (f64, f64) {
    let wave = |x: f64| {
        let t = x - (x + 0.5).floor();
        let s = 8.0 * t - 16.0 * t * t.abs();
        0.225 * (s * s.abs() - s) + s
    };
    (wave(turn + 0.25), wave(turn))
}

#[inline(always)]
fn stir(h: u64) -> u64 {
    let h = (h ^ (h >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^ (h >> 32)
}

#[inline(always)]
fn lean(h: u64) -> &'static [f64; 3] {
    &LEANS[(h >> 56) as usize]
}

/// How steep one octave usually is along the ground: change of its value over the width of one hill.
pub const STEEP: f64 = 1.9;

/// Several sizes of noise added up, each half as wide as the one before and `rough` times as high.
#[derive(Clone, Debug)]
pub struct Noise {
    parts: Vec<(Octave, f64)>,
}

impl Noise {
    /// The largest hills are `hills` to the radius. The sum stays within about -1 and 1, but see `reach`.
    pub fn new(dice: &mut Dice, hills: f64, octaves: u8, rough: f64) -> Self {
        let mut all = 0.0;
        let mut parts = Vec::new();
        for k in 0..i32::from(octaves.max(1)) {
            let high = rough.powi(k);
            all += high * high;
            parts.push((Octave::new(dice, hills * f64::from(1 << k)), high));
        }
        // Octaves rarely peak together: scale by the root of the summed squares, not by the plain sum.
        let k = f64::sqrt(all).recip();
        parts.iter_mut().for_each(|p| p.1 *= k);
        Self { parts }
    }

    /// How far the noise can stray from 0 if all its octaves peak together. That is rare, but it happens: whoever stops
    /// looking at some distance must allow for it, or the ground breaks off there.
    pub fn reach(&self) -> f64 {
        self.parts.iter().map(|(_, high)| high).sum()
    }

    #[inline]
    pub fn at(&self, dir: DVec3) -> f64 {
        self.parts.iter().map(|(o, high)| o.at(dir) * high).sum()
    }

    #[inline]
    pub fn slope(&self, dir: DVec3) -> (f64, DVec3) {
        self.parts.iter().fold((0.0, DVec3::ZERO), |(n, g), (o, high)| {
            let (a, b) = o.slope(dir);
            (n + a * high, g + b * *high)
        })
    }
}

/// `n` directions spread evenly over the sphere.
pub fn spread(n: usize) -> impl Iterator<Item = DVec3> {
    const TURN: [f64; 2] = [-0.737_368_878_078_319_7, 0.675_490_294_261_523_8];
    let mut at = [1.0, 0.0];
    (0..n).map(move |i| {
        let z = 1.0 - (2.0 * i as f64 + 1.0) / n as f64;
        let r = (1.0 - z * z).sqrt();
        let [c, s] = at;
        at = [c * TURN[0] - s * TURN[1], s * TURN[0] + c * TURN[1]];
        DVec3::new(r * c, r * s, z).normalize()
    })
}

/// Turns the raw values of a field on the sphere into shares: 0.3 is a value that 30 percent of the surface lies below.
#[derive(Clone, Debug)]
pub struct Shares {
    low: f64,
    per: f64,
    below: Vec<f64>,
}

impl Shares {
    const STEPS: usize = 64;

    pub fn of(values: &mut [f64]) -> Self {
        values.sort_unstable_by(f64::total_cmp);
        let (low, high) = (values[0], values[values.len() - 1]);
        let width = (high - low).max(1e-12) / Self::STEPS as f64;
        let below = (0..=Self::STEPS)
            .map(|i| {
                let v = low + width * i as f64;
                values.partition_point(|x| *x < v) as f64 / values.len() as f64
            })
            .collect();
        Self { low, per: width.recip(), below }
    }

    #[inline]
    pub fn at(&self, v: f64) -> f64 {
        let x = ((v - self.low) * self.per).clamp(0.0, Self::STEPS as f64 - 1e-9);
        let i = x as usize;
        lerp(self.below[i], self.below[i + 1], x - i as f64)
    }

    /// The value that a share of the surface lies below.
    pub fn value(&self, share: f64) -> f64 {
        let i = self.below.partition_point(|b| *b < share).clamp(1, Self::STEPS);
        let (a, b) = (self.below[i - 1], self.below[i]);
        let t = if b > a { ((share - a) / (b - a)).clamp(0.0, 1.0) } else { 0.0 };
        self.low + (i as f64 - 1.0 + t) / self.per
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn steps(n: usize) -> impl Iterator<Item = DVec3> {
        let mut dice = Dice::new(5);
        let start = DVec3::new(0.4, -0.7, 0.6);
        let way = DVec3::new(dice.share(), dice.share(), dice.share()).normalize();
        (0..n).map(move |i| start + way * (i as f64 * 0.01))
    }

    #[test]
    fn leans_are_unit_and_cancel_out() {
        let mut sum = DVec3::ZERO;
        for g in &LEANS {
            let g = DVec3::from_array(*g);
            assert!((g.length() - 1.0).abs() < 1e-12);
            sum += g;
        }
        assert!(sum.length() < 1e-12);
    }

    #[test]
    fn noise_fills_minus_one_to_one_and_has_no_bias() {
        let mut dice = Dice::new(1);
        let o = Octave::new(&mut dice, 400.0);
        let v: Vec<f64> = spread(400_000).map(|d| o.at(d)).collect();
        let (low, high) = v.iter().fold((0.0f64, 0.0f64), |(a, b), x| (a.min(*x), b.max(*x)));
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        assert!((0.85..=1.0).contains(&high) && (-1.0..=-0.85).contains(&low), "{low} {high}");
        assert!(mean.abs() < 0.005, "{mean}");
    }

    #[test]
    fn a_hill_is_as_wide_as_asked() {
        let mut dice = Dice::new(2);
        // One hill to the unit of length: count how often a long straight walk crosses zero.
        let o = Octave::new(&mut dice, 1.0);
        let n = 400_000;
        let mut last = 0.0;
        let mut crossings = 0;
        for p in steps(n) {
            let v = o.at(p);
            crossings += usize::from(v * last < 0.0);
            last = v;
        }
        let width = n as f64 * 0.01 / f64::from(crossings as u32);
        assert!((0.93..1.07).contains(&width), "{width}");
    }

    #[test]
    fn the_slope_is_the_change_of_the_value() {
        let mut dice = Dice::new(3);
        let o = Octave::new(&mut dice, 7.0);
        for p in steps(500) {
            let (v, g) = o.slope(p);
            assert_eq!(v, o.at(p));
            for axis in DVec3::AXES {
                let h = 1e-6;
                let want = (o.at(p + axis * h) - o.at(p - axis * h)) / (2.0 * h);
                assert!((g.dot(axis) - want).abs() < 1e-4 * g.length().max(1.0), "{} {want}", g.dot(axis));
            }
        }
    }

    #[test]
    fn a_noise_never_strays_past_its_reach_but_does_stray_past_one() {
        let mut most = 0.0f64;
        for seed in 0..12 {
            let noise = Noise::new(&mut Dice::new(seed), 40.0, 5, 0.5);
            let top = spread(60_000).map(|d| noise.at(d).abs()).fold(0.0, f64::max);
            assert!(top <= noise.reach(), "{top}");
            most = most.max(top);
        }
        assert!(most > 1.0, "{most}");
    }

    #[test]
    fn shares_split_the_sphere_as_asked() {
        let mut dice = Dice::new(4);
        let noise = Noise::new(&mut dice, 1.5, 4, 0.5);
        let mut v: Vec<f64> = spread(4000).map(|d| noise.at(d)).collect();
        let shares = Shares::of(&mut v);
        let line = shares.value(0.3);
        let below = spread(9973).filter(|d| noise.at(*d) < line).count() as f64 / 9973.0;
        assert!((below - 0.3).abs() < 0.02, "{below}");
        assert!((shares.at(line) - 0.3).abs() < 0.01);
    }

    #[test]
    fn slopes_are_as_steep_as_said() {
        let mut dice = Dice::new(12);
        let o = Octave::new(&mut dice, 200.0);
        let n = 50_000;
        let (mut v2, mut g2) = (0.0, 0.0);
        for d in spread(n) {
            let (v, g) = o.slope(d);
            v2 += v * v / n as f64;
            g2 += (g - d * g.dot(d)).length_squared() / n as f64;
        }
        assert!((v2.sqrt() - 0.39).abs() < 0.02, "{}", v2.sqrt());
        assert!((g2.sqrt() / 200.0 - STEEP).abs() < 0.05 * STEEP, "{}", g2.sqrt() / 200.0);
    }

    /// Run with `cargo test -p farlamp-planet --release speed_of_one_octave -- --ignored --nocapture`.
    #[test]
    #[ignore = "measures time"]
    fn speed_of_one_octave() {
        let mut dice = Dice::new(6);
        let o = Octave::new(&mut dice, 400.0);
        let dirs: Vec<DVec3> = spread(4096).collect();
        for what in ["value", "slope"] {
            let mut best = f64::INFINITY;
            let mut sum = 0.0;
            for _ in 0..40 {
                let t = std::time::Instant::now();
                for d in &dirs {
                    sum += if what == "value" { o.at(*d) } else { o.slope(*d).1.x };
                }
                best = best.min(t.elapsed().as_secs_f64() / dirs.len() as f64);
            }
            println!("{what}: {:.1} ns ({sum:.1})", best * 1e9);
        }
    }
}
