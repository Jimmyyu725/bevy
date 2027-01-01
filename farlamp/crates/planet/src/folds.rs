//! Shadows that hills throw: four maps of the ground as the sun sees it, each seven times as wide as the one before.
//! They keep their place on the ground while the camera moves within them, and one of them is drawn afresh in a
//! picture, whichever needs it most.

use bytemuck::{Pod, Zeroable};
use glam::{DQuat, DVec3, Mat4, Vec4};

/// Shadow maps of the ground.
pub const FOLDS: usize = 4;

#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
pub struct Fold {
    pub to_map: Mat4,
    pub texel: f32,
    pub depth: f32,
    pub spare: [f32; 2],
}

/// Texels along a map.
pub const SIDE: u32 = 2048;
/// Each map is this much wider than the one before.
const WIDER: f64 = 7.0;

/// One map as it was drawn: everything in the axes of the world, so that it turns with it.
#[derive(Clone, Copy, Debug)]
struct Laid {
    world: usize,
    /// Its middle from the middle of the world, and the axes of the map: across, up, and away from the sun.
    middle: DVec3,
    axes: [DVec3; 3],
    /// Half its width, metres, and half the depth it covers.
    half: f64,
    deep: f64,
    picture: u64,
    /// How much ground there was on the card.
    known: u64,
    /// It shows shadows of things that are not there any more.
    wrong: bool,
}

#[derive(Default)]
pub struct Folds {
    laid: [Option<Laid>; FOLDS],
}

/// What the maps are laid for.
#[derive(Clone, Copy, Debug)]
pub struct Need {
    pub world: usize,
    /// The camera from the middle of the world, and the direction to the sun, both in the world's own axes.
    pub eye: DVec3,
    pub sun: DVec3,
    /// The camera's height above the ground under it, and the radius there.
    pub height: f64,
    pub ground: f64,
    /// Heights between which all ground lies, relative to `ground`.
    pub relief: (f64, f64),
    pub picture: u64,
    /// Grows with every piece of ground that comes.
    pub known: u64,
}

impl Folds {
    /// Has every map drawn afresh, as soon as may be: what stands on the ground is not what it was.
    pub fn outdate(&mut self) {
        self.laid.iter_mut().flatten().for_each(|l| l.wrong = true);
    }

    /// Chooses the map to draw in this picture, if any, and returns its number and the matrix from the world's own axes
    /// (relative to the middle of the world) to its clip space.
    pub fn next(&mut self, need: &Need) -> Option<usize> {
        let first = (1.3 * need.height).clamp(130.0, 25e3);
        let mut worst = (0.15, None);
        for (i, laid) in self.laid.iter().enumerate() {
            let half = first * WIDER.powi(i as i32);
            let bad = laid.filter(|l| l.world == need.world).map_or(f64::MAX, |l| {
                let gone = need.eye.normalize() * need.ground - l.middle;
                let off = gone.dot(l.axes[0]).hypot(gone.dot(l.axes[1]));
                let turned = l.axes[2].dot(-need.sun).clamp(-1.0, 1.0).acos();
                // How far the camera has gone, how far the shadows have moved, how badly the size fits.
                let age = (need.picture - l.picture) as f64;
                let more = if need.known > l.known { 0.16 + 0.002 * age } else { 0.0 };
                off / l.half * 1.2 + turned * 90.0 + ((l.half / half).ln().abs() - 0.25).max(0.0) * 2.0 + more
            });
            // The nearest map matters most, and none before those that are missing or wrong.
            let bad = match laid {
                _ if bad == f64::MAX => 1e9 - i as f64,
                Some(l) if l.wrong => 1e8 - i as f64,
                _ => bad / (1.0 + 0.5 * i as f64),
            };
            if bad > worst.0 {
                worst = (bad, Some((i, half)));
            }
        }
        let (i, half) = worst.1?;
        let away = -need.sun;
        let helper = if away.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
        let x = helper.cross(away).normalize();
        let y = away.cross(x);
        // On whole texels, so that a map drawn again falls on the old one.
        let texel = 2.0 * half / f64::from(SIDE);
        let snap = |a: DVec3, v: f64| a * ((v / texel).round() * texel);
        let middle = need.eye.normalize() * need.ground;
        let middle = snap(x, middle.dot(x)) + snap(y, middle.dot(y)) + away * middle.dot(away);
        // Along the light the ground reaches as far as the map is wide, and it falls away with the bulge of the world.
        let span = half * 1.5 + (need.relief.1 - need.relief.0).abs() + half * half / need.ground;
        let deep = span.min(need.ground * 1.2);
        self.laid[i] = Some(Laid {
            world: need.world,
            middle,
            axes: [x, y, away],
            half,
            deep,
            picture: need.picture,
            known: need.known,
            wrong: false,
        });
        Some(i)
    }

    /// The maps in this picture, for a world whose middle lies at `middle` from the camera, turned by `rot`; as many
    /// as there are without a gap.
    pub fn list(&self, world: usize, middle: DVec3, rot: DQuat) -> Vec<Fold> {
        let mut out = Vec::new();
        for laid in &self.laid {
            let Some(l) = laid.filter(|l| l.world == world) else { break };
            let c = middle + rot * l.middle;
            let [x, y, away] = l.axes.map(|a| rot * a);
            let row = |a: DVec3, scale: f64, shift: f64| -> Vec4 {
                (a * scale).as_vec3().extend((shift - c.dot(a) * scale) as f32)
            };
            let to_map = Mat4::from_cols(
                row(x, 0.5 / l.half, 0.5),
                row(y, -0.5 / l.half, 0.5),
                row(away, 0.5 / l.deep, 0.5),
                Vec4::W,
            )
            .transpose();
            let texel = (2.0 * l.half / f64::from(SIDE)) as f32;
            out.push(Fold { to_map, texel, depth: (2.0 * l.deep) as f32, spare: [0.0; 2] });
        }
        out
    }

    /// Whether a ball (its middle from the middle of the world, in the world's own axes) can throw a shadow into a map.
    pub fn holds(&self, i: usize, middle: DVec3, radius: f64) -> bool {
        self.laid[i].is_some_and(|l| {
            let d = middle - l.middle;
            d.dot(l.axes[0]).abs() < l.half + radius && d.dot(l.axes[1]).abs() < l.half + radius
        })
    }
}

/// From a place to the clip space of the pass that draws the map.
pub fn clip(fold: &Fold) -> Mat4 {
    let flip = Mat4::from_cols(
        Vec4::new(2.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, -2.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 0.0),
        Vec4::new(-1.0, 1.0, 0.0, 1.0),
    );
    flip * fold.to_map
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: f64 = 786_432.0;

    fn need(eye: DVec3, sun: DVec3, picture: u64) -> Need {
        let height = eye.length() - R;
        Need { world: 1, eye, sun, height, ground: R, relief: (-500.0, 3000.0), picture, known: 0 }
    }

    #[test]
    fn the_ground_under_the_camera_is_in_the_middle_and_what_is_nearer_the_sun_is_nearer() {
        let mut folds = Folds::default();
        let sun = DVec3::new(0.5, 0.8, 0.1).normalize();
        let eye = DVec3::X * (R + 400.0);
        for k in 0..FOLDS as u64 {
            assert_eq!(folds.next(&need(eye, sun, k)), Some(k as usize));
        }
        let rot = DQuat::from_rotation_z(0.7);
        let list = folds.list(1, rot * -eye, rot);
        assert_eq!(list.len(), FOLDS);
        let under = (rot * (DVec3::X * R) - rot * eye).as_vec3();
        for f in &list {
            let at = f.to_map.transform_point3(under);
            assert!((at.x - 0.5).abs() < 0.01 && (at.y - 0.5).abs() < 0.01 && (at.z - 0.5).abs() < 0.01, "{at}");
            let nearer = f.to_map.transform_point3(under + (rot * sun).as_vec3() * 100.0);
            assert!(nearer.z < at.z && (nearer.x - at.x).abs() < 1e-4);
        }
        assert!(folds.list(2, DVec3::ZERO, rot).is_empty());
    }

    #[test]
    fn all_maps_are_drawn_again_when_trees_have_come_or_gone() {
        let mut folds = Folds::default();
        let (sun, eye) = (DVec3::new(0.5, 0.8, 0.1).normalize(), DVec3::X * (R + 400.0));
        for k in 0..4 {
            folds.next(&need(eye, sun, k));
        }
        assert_eq!(folds.next(&need(eye, sun, 4)), None);
        folds.outdate();
        // One in each picture, and the old ones do until then.
        let drawn: Vec<_> = (5..9).filter_map(|k| folds.next(&need(eye, sun, k))).collect();
        assert_eq!(drawn, [0, 1, 2, 3]);
        assert_eq!(folds.list(1, -eye, DQuat::IDENTITY).len(), FOLDS);
        assert_eq!(folds.next(&need(eye, sun, 9)), None);
    }

    #[test]
    fn maps_are_drawn_again_only_when_something_has_changed() {
        let mut folds = Folds::default();
        let sun = DVec3::new(0.5, 0.8, 0.1).normalize();
        let eye = DVec3::X * (R + 400.0);
        for k in 0..4 {
            folds.next(&need(eye, sun, k));
        }
        for k in 4..50 {
            assert_eq!(folds.next(&need(eye, sun, k)), None);
        }
        // A walk of a hundred metres asks for the smallest one only.
        let gone = (eye + DVec3::Y * 130.0).normalize() * (R + 400.0);
        assert_eq!(folds.next(&need(gone, sun, 50)), Some(0));
        assert_eq!(folds.next(&need(gone, sun, 51)), None);
        // When the sun has moved all are drawn again, one after another.
        let later = DVec3::new(0.52, 0.79, 0.1).normalize();
        let mut drawn: Vec<_> = (52..56).filter_map(|k| folds.next(&need(gone, later, k))).collect();
        drawn.sort_unstable();
        assert_eq!(drawn, [0, 1, 2, 3]);
    }
}
