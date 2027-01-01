//! Pieces of ground, built on worker threads.
//!
//! The four quarters of a square are always made together, as one [`Family`]. While a quarter is drawn, the piece it was
//! cut from is on the card too, so the vertex shader can find the place of every point on that coarser surface. It
//! slides the points from one to the other as the camera comes and goes: nothing jumps when a square is replaced by its
//! quarters, and the edge of a fine piece lies exactly on the edge of the coarse one beside it.

use super::cube::{self, Node};
use crate::{Rgb, Skin, Stone};
use bytemuck::{Pod, Zeroable};
use glam::{DVec2, DVec3, Vec2, Vec3};
use std::f64::consts::FRAC_PI_4;

/// Squares along one side of a piece; a multiple of eight.
pub const QUADS: usize = 24;
pub const SIDE: usize = QUADS + 1;
pub const VERTS: usize = SIDE * SIDE;
/// Squares along one side of a family.
const WIDE: usize = 2 * QUADS;

/// Where the shape and colour of the ground come from.
pub trait Relief: Send + Sync + 'static {
    /// Metres above the world's radius, for a net with points `step` metres apart: what is too narrow for it is left
    /// out. At 0 nothing is.
    fn height(&self, world: usize, dir: DVec3, step: f64) -> f64;
    fn skin(&self, world: usize, dir: DVec3, height: f64, slope: f32, step: f64) -> Skin;
    /// No ground is higher than this.
    fn highest(&self, world: usize) -> f64;
    /// Loose things within `reach` metres that are not smaller than `least`.
    fn litter(&self, world: usize, dir: DVec3, reach: f64, least: f64) -> Vec<Stone>;
}

/// As the card keeps it: two `vec4<u32>`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Vertex {
    /// Metres from the piece's centre, in the world's own axes.
    pub at: [f32; 3],
    /// Height of the ground above the zero, also where a solid sea lies over it.
    pub height: f32,
    /// Octahedral, 16 bits each way.
    pub normal: u32,
    /// Square roots of the colour, and the shine.
    pub colour: u32,
    /// Light it gives by itself, with a shared exponent.
    pub glow: u32,
    /// Bytes: how much of the sky it sees, and the slope in units of 90 degrees.
    pub open: u32,
}

#[derive(Clone, Debug)]
pub struct Quarter {
    /// In the world's own axes, from its middle.
    pub centre: DVec3,
    /// Of a ball about `centre` that holds it, wherever it has slid to.
    pub radius: f64,
    pub low: f32,
    pub high: f32,
    pub verts: Vec<Vertex>,
}

#[derive(Clone, Debug)]
pub struct Family {
    /// The square that was cut into quarters.
    pub of: Node,
    pub quarters: [Quarter; 4],
}

/// A net of points on a face, wider than the family by `border` points all round.
struct Net {
    border: usize,
    side: usize,
    dirs: Vec<DVec3>,
    heights: Vec<f64>,
}

impl Net {
    /// `cells` across the square, plus the border.
    fn new(relief: &dyn Relief, radius: f64, of: Node, cells: usize, border: usize) -> Self {
        let side = cells + 1 + 2 * border;
        let step = of.width() / cells as f64;
        let metres = step * FRAC_PI_4 * radius;
        let first = of.corner() - DVec2::splat(border as f64 * step);
        let mut dirs = Vec::with_capacity(side * side);
        let mut heights = Vec::with_capacity(side * side);
        for j in 0..side {
            for i in 0..side {
                let dir = cube::direction(of.face, first + DVec2::new(i as f64, j as f64) * step);
                dirs.push(dir);
                heights.push(relief.height(usize::from(of.world), dir, metres));
            }
        }
        Self { border, side, dirs, heights }
    }

    /// Index of a point counted from the corner of the square; may reach into the border.
    fn at(&self, i: isize, j: isize) -> usize {
        let b = self.border as isize;
        ((j + b) * self.side as isize + i + b) as usize
    }

    /// Height between the points, for places counted from the corner of the square in cells.
    fn between(&self, x: f64, y: f64) -> f64 {
        let least = -(self.border as f64);
        let most = least + (self.side - 1) as f64;
        let (x, y) = (x.clamp(least, most), y.clamp(least, most));
        // The last cell, not the one after it, holds the far edge.
        let (i, j) = (x.floor().min(most - 1.0), y.floor().min(most - 1.0));
        let (fx, fy) = (x - i, y - j);
        let h = |a: isize, b: isize| self.heights[self.at(i as isize + a, j as isize + b)];
        (h(0, 0) * (1.0 - fx) + h(1, 0) * fx) * (1.0 - fy) + (h(0, 1) * (1.0 - fx) + h(1, 1) * fx) * fy
    }
}

/// Compass points for the search of the horizon.
const COMPASS: [(f64, f64); 8] = {
    const D: f64 = std::f64::consts::FRAC_1_SQRT_2;
    [(1.0, 0.0), (D, D), (0.0, 1.0), (-D, D), (-1.0, 0.0), (-D, -D), (0.0, -1.0), (D, -D)]
};

/// Builds the quarters of a square. `solid_sea` lays the surface over everything below zero, for ice and lava.
pub fn build(relief: &dyn Relief, radius: f64, of: Node, solid_sea: bool) -> Family {
    let world = usize::from(of.world);
    let spacing = of.metres(radius) / WIDE as f64;
    let net = Net::new(relief, radius, of, WIDE, 1);
    // Nets with wider meshes, for hills farther off.
    let far = [WIDE / 8, 2].map(|cells| (WIDE / cells, Net::new(relief, radius, of, cells, 2)));

    let surface: Vec<DVec3> = net
        .dirs
        .iter()
        .zip(&net.heights)
        .map(|(d, &h)| *d * (radius + if solid_sea { h.max(0.0) } else { h }))
        .collect();
    let normals: Vec<DVec3> = (0..=WIDE as isize)
        .flat_map(|j| (0..=WIDE as isize).map(move |i| (i, j)))
        .map(|(i, j)| {
            let along = surface[net.at(i + 1, j)] - surface[net.at(i - 1, j)];
            let across = surface[net.at(i, j + 1)] - surface[net.at(i, j - 1)];
            along.cross(across).normalize_or(net.dirs[net.at(i, j)])
        })
        .collect();
    let slope = |k: usize| {
        let (i, j) = ((k % ROW) as isize, (k / ROW) as isize);
        normals[k].dot(net.dirs[net.at(i, j)]).clamp(-1.0, 1.0).acos().to_degrees() as f32
    };
    let skins = skins(|k| {
        let at = net.at((k % ROW) as isize, (k / ROW) as isize);
        relief.skin(world, net.dirs[at], net.heights[at], slope(k), spacing)
    });
    let points: Vec<Vertex> = (0..ROW * ROW)
        .map(|k| {
            let (i, j) = ((k % ROW) as isize, (k / ROW) as isize);
            let skin = &skins[k];
            Vertex {
                at: [0.0; 3],
                height: net.heights[net.at(i, j)] as f32,
                normal: octahedral(normals[k].as_vec3()),
                colour: paint(skin.colour, skin.shine),
                glow: shared_exponent(skin.glow),
                open: byte(sky_seen(&net, &far, spacing, i, j)) | byte(slope(k) / 90.0) << 8,
            }
        })
        .collect();

    let quarters = [0u8, 1, 2, 3].map(|q| {
        let (x0, y0) = (usize::from(q & 1) * QUADS, usize::from(q >> 1) * QUADS);
        let place = |i: usize, j: usize| surface[net.at((x0 + i) as isize, (y0 + j) as isize)];
        let centre = place(QUADS / 2, QUADS / 2);
        let (mut reach, mut low, mut high) = (0.0f64, f64::MAX, f64::MIN);
        let mut verts = Vec::with_capacity(VERTS);
        for j in 0..SIDE {
            for i in 0..SIDE {
                let mut v = points[(y0 + j) * (WIDE + 1) + x0 + i];
                let at = place(i, j) - centre;
                v.at = at.as_vec3().to_array();
                reach = reach.max(at.length_squared());
                low = low.min(f64::from(v.height));
                high = high.max(f64::from(v.height));
                verts.push(v);
            }
        }
        // On the coarser surface a point can lie a little outside: by the height it may have there, and by the bulge of
        // the world under a triangle twice as wide.
        let slack = 0.25 * (high - low) + spacing * spacing / radius + 0.5;
        Quarter { centre, radius: reach.sqrt() + slack, low: low as f32, high: high as f32, verts }
    });
    Family { of, quarters }
}

/// Points along a side of a family.
const ROW: usize = WIDE + 1;

/// The looks of every point of a family. `look` is dear on some worlds, so it is asked for every second point each way
/// first; between points that look alike the mean will do, and only where they differ is it asked again.
fn skins(look: impl Fn(usize) -> Skin) -> Vec<Skin> {
    let mut out = vec![Skin::default(); ROW * ROW];
    let mean = |list: &[Skin]| {
        let share = 1.0 / list.len() as f32;
        let mix = |f: fn(&Skin) -> Rgb| [0, 1, 2].map(|c| list.iter().map(|s| f(s)[c]).sum::<f32>() * share);
        Skin {
            colour: mix(|s| s.colour),
            glow: mix(|s| s.glow),
            shine: list.iter().map(|s| s.shine).sum::<f32>() * share,
        }
    };
    let alike = |a: &Skin, b: &Skin| {
        // In steps that the eye tells apart: relative in the light, absolute in the dark.
        let near = |x: f32, y: f32, dark: f32| (x - y).abs() < 0.10 * x.max(y) + dark;
        (0..3).all(|c| near(a.colour[c], b.colour[c], 0.004) && near(a.glow[c], b.glow[c], 0.002))
            && near(a.shine, b.shine, 0.04)
    };
    let fill = |i: usize, j: usize, from: &[(usize, usize)], out: &mut Vec<Skin>| {
        let list: Vec<Skin> = from.iter().map(|(i, j)| out[j * ROW + i]).collect();
        let k = j * ROW + i;
        out[k] = if list.iter().all(|s| alike(s, &list[0])) { mean(&list) } else { look(k) };
    };
    for j in (0..ROW).step_by(2) {
        for i in (0..ROW).step_by(2) {
            out[j * ROW + i] = look(j * ROW + i);
        }
    }
    // The points of an edge are filled in from that edge alone, so that both families beside it find the same.
    for j in 0..ROW {
        for i in 0..ROW {
            match (i % 2, j % 2) {
                (1, 0) => fill(i, j, &[(i - 1, j), (i + 1, j)], &mut out),
                (0, 1) => fill(i, j, &[(i, j - 1), (i, j + 1)], &mut out),
                (1, 1) => fill(i, j, &[(i - 1, j - 1), (i + 1, j - 1), (i - 1, j + 1), (i + 1, j + 1)], &mut out),
                _ => {}
            }
        }
    }
    out
}

/// How much of the sky a point sees: the mean over the compass of the squared cosine of the horizon's height.
fn sky_seen(net: &Net, far: &[(usize, Net)], spacing: f64, i: isize, j: isize) -> f32 {
    let height = net.heights[net.at(i, j)];
    let mut seen = 0.0;
    for (dx, dy) in COMPASS {
        let near = net.heights[net.at(i + dx.round() as isize, j + dy.round() as isize)];
        let away = spacing * if dx * dy == 0.0 { 1.0 } else { std::f64::consts::SQRT_2 };
        let mut rise = ((near - height) / away).max(0.0);
        for (mesh, net) in far {
            let mesh = *mesh as f64;
            let there = net.between(i as f64 / mesh + dx, j as f64 / mesh + dy);
            rise = rise.max((there - height) / (spacing * mesh));
        }
        seen += 1.0 / (1.0 + rise * rise);
    }
    (seen / 8.0) as f32
}

fn byte(x: f32) -> u32 {
    (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u32
}

/// Square roots in bytes, which spends the steps where the eye sees them.
pub fn paint(colour: Rgb, shine: f32) -> u32 {
    let [r, g, b] = colour.map(|c| byte(c.max(0.0).sqrt()));
    r | g << 8 | b << 16 | byte(shine) << 24
}

/// A unit vector folded onto a square, 16 bits each way (`unpack2x16snorm` in the shader).
pub fn octahedral(n: Vec3) -> u32 {
    let n = n / (n.x.abs() + n.y.abs() + n.z.abs());
    let sign = |x: f32| if x < 0.0 { -1.0 } else { 1.0 };
    let p = if n.z >= 0.0 {
        Vec2::new(n.x, n.y)
    } else {
        Vec2::new((1.0 - n.y.abs()) * sign(n.x), (1.0 - n.x.abs()) * sign(n.y))
    };
    let q = |x: f32| u32::from((x.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16);
    q(p.x) | q(p.y) << 16
}

/// Nine bits for each colour and five for the exponent they share, as in the texture format `Rgb9e5Ufloat`.
pub fn shared_exponent(c: Rgb) -> u32 {
    let c = c.map(|x| x.clamp(0.0, 65408.0));
    let most = c[0].max(c[1]).max(c[2]);
    if most < 1e-6 {
        return 0;
    }
    let mut e = (most.log2().floor() as i32 + 16).clamp(0, 31);
    if (most / 2f32.powi(e - 24)).round() >= 512.0 {
        e += 1;
    }
    let unit = 2f32.powi(e - 24);
    let [r, g, b] = c.map(|x| ((x / unit).round() as u32).min(511));
    r | g << 9 | b << 18 | (e as u32) << 27
}

/// Corners of the triangles of a piece. The first [`VERTS`] numbers are the net, row by row; the `4 * SIDE` after them
/// hang below its edges, to hide hair cracks and pieces that are still sliding into place. `step` leaves out points:
/// 1 takes them all, 4 every fourth.
pub fn triangles(step: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(6 * (QUADS / step) * (QUADS / step + 4));
    let at = |i: usize, j: usize| (j * SIDE + i) as u16;
    for j in (0..QUADS).step_by(step) {
        for i in (0..QUADS).step_by(step) {
            let (a, b, c, d) = (at(i, j), at(i + step, j), at(i + step, j + step), at(i, j + step));
            out.extend([a, b, c, a, c, d]);
        }
    }
    for edge in 0..4 {
        for i in (0..QUADS).step_by(step) {
            // Walk the edges so that the skirt faces outwards.
            let (from, to) = if edge == 0 || edge == 1 { (i, i + step) } else { (i + step, i) };
            let (a, b) = (edge_vertex(edge, from), edge_vertex(edge, to));
            let (c, d) = ((VERTS + edge * SIDE + from) as u16, (VERTS + edge * SIDE + to) as u16);
            out.extend([a, c, d, a, d, b]);
        }
    }
    out
}

/// The point of the net above a point of the skirt. Edges: v low, u high, v high, u low.
fn edge_vertex(edge: usize, i: usize) -> u16 {
    (match edge {
        0 => i,
        1 => i * SIDE + QUADS,
        2 => QUADS * SIDE + i,
        _ => i * SIDE,
    }) as u16
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Bumps of several sizes; the finer ones go when the step is wide, as the real ground does.
    pub struct Bumps;

    impl Relief for Bumps {
        fn height(&self, _: usize, dir: DVec3, step: f64) -> f64 {
            let mut h = 0.0;
            let mut size = R / 4.0;
            while size > 4.0 {
                let k = R / size;
                let a = size * 0.02 * (1.0 - (step / size * 2.0)).clamp(0.0, 1.0);
                h += a * (dir.x * k * 7.1).sin() * (dir.y * k * 6.3).cos() * (dir.z * k * 5.7 + 0.4).sin();
                size *= 0.4;
            }
            h
        }

        fn skin(&self, _: usize, _: DVec3, height: f64, slope: f32, _: f64) -> Skin {
            Skin { colour: [0.5, slope / 90.0, (height / 1e4) as f32 + 0.5], shine: 0.2, glow: [0.0; 3] }
        }

        fn highest(&self, _: usize) -> f64 {
            7000.0
        }

        fn litter(&self, _: usize, _: DVec3, _: f64, _: f64) -> Vec<Stone> {
            Vec::new()
        }
    }

    const R: f64 = 786_432.0;

    fn own(q: &Quarter, i: usize, j: usize) -> DVec3 {
        q.centre + Vec3::from(q.verts[j * SIDE + i].at).as_dvec3()
    }

    /// The place of a point of quarter `c` on the piece it was cut from, interpolated over the parent triangles.
    fn slid(parent: &Quarter, c: usize, i: usize, j: usize) -> DVec3 {
        let (x, y) = ((c & 1) * QUADS / 2, (c >> 1) * QUADS / 2);
        0.5 * (own(parent, x + i / 2, y + j / 2) + own(parent, x + i.div_ceil(2), y + j.div_ceil(2)))
    }

    #[test]
    fn a_quarter_that_has_slid_home_covers_its_parent_and_stays_in_its_ball() {
        let grand = Node { world: 0, face: 2, level: 7, x: 77, y: 40 };
        let parents = build(&Bumps, R, grand, false);
        let quad = Node::root(0, 0).metres(R) / f64::from(1u32 << 9) / QUADS as f64;
        for q in 0..4u8 {
            let parent = &parents.quarters[usize::from(q)];
            let children = build(&Bumps, R, grand.child(q), false);
            for (c, child) in children.quarters.iter().enumerate() {
                for j in 0..SIDE {
                    for i in 0..SIDE {
                        let home = slid(parent, c, i, j);
                        // The same spot of ground, only at another height.
                        let aside = home - own(child, i, j);
                        let up = home.normalize();
                        assert!((aside - up * aside.dot(up)).length() < 0.02 * quad);
                        assert!((home - child.centre).length() <= child.radius);
                        if i % 2 == 0 && j % 2 == 0 {
                            let k = ((c >> 1) * (QUADS / 2) + j / 2) * SIDE + (c & 1) * (QUADS / 2) + i / 2;
                            assert_eq!(home, own(parent, k % SIDE, k / SIDE));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn neighbours_share_the_points_of_their_common_edge() {
        let a = build(&Bumps, R, Node { world: 0, face: 0, level: 10, x: 511, y: 300 }, false);
        let b = build(&Bumps, R, Node { world: 0, face: 0, level: 10, x: 512, y: 300 }, false);
        for j in 0..SIDE {
            let off = (own(&a.quarters[1], QUADS, j) - own(&b.quarters[0], 0, j)).length();
            assert!(off < 1e-4, "{off}");
            assert_eq!(a.quarters[1].verts[j * SIDE + QUADS].normal, b.quarters[0].verts[j * SIDE].normal);
            assert_eq!(a.quarters[1].verts[j * SIDE + QUADS].colour, b.quarters[0].verts[j * SIDE].colour);
        }
    }

    #[test]
    fn the_ball_holds_the_piece_and_the_heights_are_those_of_the_ground() {
        let family = build(&Bumps, R, Node { world: 0, face: 4, level: 5, x: 3, y: 30 }, false);
        for q in &family.quarters {
            for j in 0..SIDE {
                for i in 0..SIDE {
                    assert!((own(q, i, j) - q.centre).length() <= q.radius);
                    let h = q.verts[j * SIDE + i].height;
                    assert!((own(q, i, j).length() - R - f64::from(h)).abs() < 0.02);
                    assert!((q.low..=q.high).contains(&h));
                }
            }
        }
    }

    #[test]
    fn a_solid_sea_covers_what_lies_below_zero() {
        let node = Node { world: 0, face: 1, level: 3, x: 2, y: 2 };
        let family = build(&Bumps, R, node, true);
        let mut covered = 0;
        for q in &family.quarters {
            for (k, v) in q.verts.iter().enumerate() {
                let up = own(q, k % SIDE, k / SIDE).length() - R;
                assert!((up - f64::from(v.height.max(0.0))).abs() < 0.1);
                covered += usize::from(v.height < 0.0);
            }
        }
        assert!(covered > 100, "the test needs some ground below zero");
    }

    #[test]
    fn looks_are_asked_for_only_where_they_change() {
        use std::cell::Cell;
        let asked = Cell::new(0);
        // A dark ground with one bright seam across it.
        let seam = |k: usize| {
            asked.set(asked.get() + 1);
            let (i, j) = (k % ROW, k / ROW);
            let on = (i as i32 - 20 - j as i32 / 3).abs() <= 1;
            Skin { colour: if on { [0.8, 0.5, 0.1] } else { [0.3; 3] }, shine: 0.1, glow: [0.0; 3] }
        };
        let all = skins(seam);
        let count = asked.get();
        assert!(count < ROW * ROW * 45 / 100, "asked {count} times for {}", ROW * ROW);
        let wrong = (0..ROW * ROW).filter(|&k| (all[k].colour[0] - seam(k).colour[0]).abs() > 0.02).count();
        assert!(wrong < 20, "{wrong} points look wrong");
    }

    #[test]
    fn glowing_colours_survive_their_packing() {
        for c in [[0.0; 3], [1.0, 0.5, 0.25], [30.0, 2.0, 0.01], [0.001, 0.002, 0.0005], [511.9, 0.0, 3.0]] {
            let e = shared_exponent(c);
            let unit = 2f32.powi((e >> 27) as i32 - 24);
            let back = [e & 511, (e >> 9) & 511, (e >> 18) & 511].map(|m| m as f32 * unit);
            let most = c[0].max(c[1]).max(c[2]);
            for i in 0..3 {
                assert!((back[i] - c[i]).abs() <= most * 0.003, "{c:?} became {back:?}");
            }
        }
    }

    #[test]
    fn triangles_face_outwards() {
        let family = build(&Bumps, R, Node { world: 0, face: 5, level: 9, x: 100, y: 200 }, false);
        let q = &family.quarters[2];
        for step in [1, 4] {
            let t = triangles(step);
            let net = 6 * (QUADS / step) * (QUADS / step);
            for tri in t[..net].chunks(3) {
                let [a, b, c] = [0, 1, 2].map(|k| own(q, usize::from(tri[k]) % SIDE, usize::from(tri[k]) / SIDE));
                assert!((b - a).cross(c - a).dot(q.centre) > 0.0);
            }
            // Skirts: hang each lower point under its edge and check that the wall looks away from the piece.
            let point = |k: u16| {
                let k = usize::from(k);
                if k < VERTS {
                    own(q, k % SIDE, k / SIDE)
                } else {
                    let top = usize::from(edge_vertex((k - VERTS) / SIDE, (k - VERTS) % SIDE));
                    own(q, top % SIDE, top / SIDE) - q.centre.normalize() * 500.0
                }
            };
            for tri in t[net..].chunks(3) {
                let [a, b, c] = [0, 1, 2].map(|k| point(tri[k]));
                let out = (a + b + c) / 3.0 - q.centre;
                assert!((b - a).cross(c - a).dot(out - out.project_onto(q.centre)) > 0.0);
            }
        }
    }
}
