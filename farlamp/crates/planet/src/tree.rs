//! Spatial selection and lifetime of terrain tiles.
//!
//! A split depends on viewing distance and the projected width of a tile. The parent covers its descendants
//! until they are ready. A renderer can use [`Piece::slide`] and [`Piece::fade`] to blend levels.

use super::chunk::{self, Family, Relief};
use super::cube::{FACES, Node};
use glam::{DQuat, DVec3, Vec3};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

/// Families that fit on the card: 1600 of 4 pieces of 25² points of 32 bytes are just under 128 MiB, the largest buffer
/// a shader may see by default.
pub const FAMILIES: usize = 1600;
/// Share of the distance at which a quarter begins to slide towards its parent's surface.
pub const SLIDE_FROM: f64 = 0.70;
/// Families are asked for this much earlier than they are needed.
const EARLY: f64 = 1.08;
/// What is out of sight is kept this much coarser: enough to throw shadows, and to turn round without a hole.
const ASIDE: f64 = 0.45;
/// Wishes that rank below this cannot wait after a jump: whole faces, and squares less than half as far away as they
/// are needed. Until these have come one looks at a net so coarse that it runs above one's head.
const URGENT: f64 = 0.45;
/// Seconds in which a late piece fades in.
const FADE: f64 = 0.35;
/// Water hides ground this deep, metres.
const MURKY: f64 = 160.0;

/// What the tree must know of a world.
#[derive(Clone, Debug, Default)]
pub struct Globe {
    pub radius: f64,
    /// About the lowest ground, and what no ground is higher than.
    pub lowest: f64,
    pub highest: f64,
    /// Ice or lava: the ground below zero is covered by a surface one can stand on.
    pub solid_sea: bool,
    /// Water: the ground below zero is seen through it, if it is shallow.
    pub water: bool,
    /// Finest level worth building.
    pub finest: u8,
    /// Small landmarks that a coarse net would miss: a direction and an angle.
    pub places: Vec<(DVec3, f64)>,
    pub has_ground: bool,
}

impl Globe {
    /// The first level whose triangles are no wider than about a metre.
    pub fn finest_for(radius: f64) -> u8 {
        let quad = |level| Node { world: 0, face: 0, level, x: 0, y: 0 }.metres(radius) / chunk::QUADS as f64;
        (1..24).find(|&level| quad(level) <= 1.0).unwrap_or(24)
    }
}

/// The camera as one world sees it: everything in that world's own turning axes.
#[derive(Clone, Copy, Debug)]
pub struct Eye {
    pub world: u8,
    /// From the middle of the world.
    pub at: DVec3,
    /// Where it will be in a moment, to fetch ahead.
    pub soon: DVec3,
    pub right: Vec3,
    pub up: Vec3,
    pub forward: Vec3,
    /// Tangents of half the view.
    pub tan: [f32; 2],
    /// Pixels in a radian at the middle of the picture.
    pub sharp: f64,
}

impl Eye {
    /// `offset` is from the middle of the world to the camera, in inertial axes; `ahead` the way it will go.
    pub fn new(world: u8, offset: DVec3, ahead: DVec3, rot: DQuat, view: &crate::View) -> Self {
        let back = rot.inverse();
        let turn = |v: Vec3| (back * v.as_dvec3()).as_vec3();
        let at = back * offset;
        Self {
            world,
            at,
            soon: at + back * ahead,
            right: turn(view.right),
            up: turn(view.up),
            forward: turn(view.forward),
            tan: view.tan.to_array(),
            sharp: f64::from(view.size.y) / (2.0 * f64::from(view.tan.y)),
        }
    }

    /// Whether a ball can be in the picture, or in one that is `wider` in both tangents.
    fn sees(&self, e: &Extent, wider: f32) -> bool {
        let c = (e.centre - self.at).as_vec3();
        let r = e.radius as f32;
        let z = c.dot(self.forward);
        let inside = |axis: Vec3, tan: f32| (c.dot(axis).abs() - z * tan) < r * (1.0 + tan * tan).sqrt();
        z > -r && inside(self.right, self.tan[0] + wider) && inside(self.up, self.tan[1] + wider)
    }
}

/// Where a piece is and how high it reaches.
#[derive(Clone, Copy, Debug, Default)]
pub struct Extent {
    pub centre: DVec3,
    pub radius: f64,
    pub low: f64,
    pub high: f64,
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    of: Node,
    /// Number of the last picture that needed it.
    used: u64,
    /// The last picture in which it was shown, and the last in which its uncut square stood in the camera's sight.
    shown: u64,
    whole: u64,
    /// When it began to fade in.
    since: f64,
    quarters: [Extent; 4],
}

/// One piece to draw.
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    pub node: Node,
    /// Number of the piece on the card: four for each family.
    pub place: u32,
    /// The same of the piece it was cut from; none for the quarters of a whole face.
    pub parent: Option<(u32, DVec3)>,
    pub extent: Extent,
    /// Distances between which it slides onto its parent's surface.
    pub slide: [f32; 2],
    /// 0 when it has just come, 1 when it has settled.
    pub fade: f32,
    pub on_screen: bool,
}

struct Wish {
    of: Node,
    /// The smaller, the sooner.
    rank: f64,
}

pub struct Tree {
    relief: Arc<dyn Relief>,
    globes: Vec<Globe>,
    slots: Vec<Option<Slot>>,
    index: HashMap<Node, u32>,
    pending: HashMap<Node, ()>,
    wishes: Vec<Wish>,
    out: Sender<Family>,
    back: Receiver<Family>,
    pool: Arc<rayon::ThreadPool>,
    picture: u64,
    /// Widest triangle in pixels before a square is cut. Its quarters are shown until theirs are half as wide.
    pub pixels: f64,
    /// Above 1 while there is more to show than there is room for.
    strain: f64,
    /// Whether anything was missing in the last picture, and whether it was something one cannot do without.
    lacking: bool,
    urgent: bool,
}

impl Tree {
    pub fn new(relief: Arc<dyn Relief>, globes: Vec<Globe>, pool: Arc<rayon::ThreadPool>) -> Self {
        let (out, back) = channel();
        Self {
            relief,
            globes,
            slots: vec![None; FAMILIES],
            index: HashMap::new(),
            pending: HashMap::new(),
            wishes: Vec::new(),
            out,
            back,
            pool,
            picture: 1,
            pixels: 13.0,
            strain: 1.0,
            lacking: true,
            urgent: true,
        }
    }

    pub fn globe(&self, world: u8) -> &Globe {
        &self.globes[usize::from(world)]
    }

    pub fn height(&self, world: usize, dir: DVec3) -> f64 {
        self.relief.height(world, dir, 0.0)
    }

    /// How many widths away a square is cut into quarters.
    fn reach(&self, eye: &Eye) -> f64 {
        // Below 4.2 widths the pieces have no room to slide in.
        (eye.sharp / (chunk::QUADS as f64 * self.pixels * self.strain)).clamp(4.2, 24.0)
    }

    /// Whether everything that the last picture asked for was there.
    pub fn settled(&self) -> bool {
        !self.lacking && self.pending.is_empty()
    }

    /// Whether whole faces of a world, or ground close to the camera, were missing in the last picture.
    pub fn urgent(&self) -> bool {
        self.urgent
    }

    #[cfg(test)]
    fn resident(&self) -> usize {
        self.index.len()
    }

    /// Takes in what the workers have finished, at most `most` families, and says where each goes on the card.
    pub fn arrivals(&mut self, most: usize) -> Vec<(u32, Family)> {
        let mut new = Vec::new();
        while new.len() < most {
            let Ok(family) = self.back.try_recv() else { break };
            self.pending.remove(&family.of);
            let Some(place) = self.room() else {
                // Everything on the card is in use: be content with less.
                self.strain = (self.strain * 1.04).min(4.0);
                continue;
            };
            let quarters = [0, 1, 2, 3].map(|i| {
                let q = &family.quarters[i];
                Extent { centre: q.centre, radius: q.radius, low: f64::from(q.low), high: f64::from(q.high) }
            });
            let slot = Slot { of: family.of, used: self.picture, shown: 0, whole: self.picture, since: 0.0, quarters };
            self.slots[place as usize] = Some(slot);
            self.index.insert(family.of, place);
            new.push((place, family));
        }
        new
    }

    /// A free place, or the one that has gone unused the longest. Whole faces stay for ever: they are few, and without
    /// them nothing at all of a world can be shown.
    fn room(&mut self) -> Option<u32> {
        if let Some(i) = self.slots.iter().position(Option::is_none) {
            return Some(i as u32);
        }
        let used = |i: &usize| self.slots[*i].filter(|s| s.of.level > 0).map_or(u64::MAX, |s| s.used);
        let oldest = (0..self.slots.len()).min_by_key(used)?;
        let slot = self.slots[oldest]?;
        if slot.used + 2 > self.picture || slot.of.level == 0 {
            return None;
        }
        self.index.remove(&slot.of);
        self.slots[oldest] = None;
        Some(oldest as u32)
    }

    /// Chooses the pieces of one world for this picture. `hurry` shows new pieces at once instead of fading them in.
    pub fn choose(&mut self, eye: &Eye, clock: f64, hurry: bool, out: &mut Vec<Piece>) {
        let globe = self.globes[usize::from(eye.world)].clone();
        if !globe.has_ground {
            return;
        }
        let reach = self.reach(eye);
        let span = eye.at.length();
        // Land beyond the horizon is hidden by this ball.
        let ball = globe.radius + if globe.water || globe.solid_sea { -20.0 } else { globe.lowest };
        let dip = (ball / span).min(1.0).acos();
        let mut walk = Walk {
            tree: self,
            eye: *eye,
            globe: &globe,
            reach,
            clock,
            hurry,
            ball,
            dip,
            up: eye.at / span.max(1.0),
            under_water: globe.water && span < globe.radius + 5.0,
            out,
        };
        for face in 0..FACES {
            let node = Node::root(eye.world, face);
            let extent = walk.guess(node, globe.lowest, globe.highest);
            walk.visit(node, extent, None);
        }
    }

    /// To be called once for each picture, after all its worlds have been chosen: sends the most wanted squares to the
    /// workers.
    pub fn send(&mut self) {
        self.lacking = !self.wishes.is_empty();
        self.urgent = self.wishes.iter().any(|w| w.rank < URGENT);
        let busy = 3 * self.pool.current_num_threads();
        self.wishes.sort_by(|a, b| a.rank.total_cmp(&b.rank).then_with(|| a.of.cmp(&b.of)));
        for wish in std::mem::take(&mut self.wishes) {
            if self.pending.len() >= busy {
                break;
            }
            self.order(wish.of);
        }
        if self.index.len() < FAMILIES * 9 / 10 {
            self.strain = (self.strain * 0.998).max(1.0);
        }
        self.picture += 1;
    }

    /// Has a square built, unless it is on its way already.
    fn order(&mut self, of: Node) {
        if self.pending.insert(of, ()).is_some() {
            return;
        }
        let (relief, out) = (self.relief.clone(), self.out.clone());
        let globe = self.globe(of.world);
        let (radius, solid) = (globe.radius, globe.solid_sea);
        self.pool.spawn(move || {
            // The receiver may have been dropped while the worker was running.
            let _ = out.send(chunk::build(&*relief, radius, of, solid));
        });
    }

    /// For moments when nothing else is to be done: gets the next whole face of any world, so that whichever one goes
    /// to is there at once. Returns false when all are there.
    pub fn stock(&mut self) -> bool {
        let worlds = 0..self.globes.len() as u8;
        let mut faces = worlds.flat_map(|w| (0..FACES).map(move |f| Node::root(w, f)));
        let missing = faces
            .find(|n| self.globe(n.world).has_ground && !self.index.contains_key(n) && !self.pending.contains_key(n));
        missing.inspect(|&n| self.order(n)).is_some()
    }

    /// Waits for at least one family if any is being built.
    pub fn wait(&mut self, most: usize) -> Vec<(u32, Family)> {
        let first = if self.pending.is_empty() { None } else { self.back.recv().ok() };
        if let Some(f) = first {
            // Back into the queue, so that there is only one way in.
            let _ = self.out.send(f);
        }
        self.arrivals(most)
    }
}

struct Walk<'a> {
    tree: &'a mut Tree,
    eye: Eye,
    globe: &'a Globe,
    reach: f64,
    clock: f64,
    hurry: bool,
    ball: f64,
    /// Angle from the camera's upright to the horizon, as seen from the middle of the world.
    dip: f64,
    up: DVec3,
    under_water: bool,
    out: &'a mut Vec<Piece>,
}

impl Walk<'_> {
    /// Where a square that has not been built must lie, if its ground is between two heights.
    fn guess(&self, node: Node, low: f64, high: f64) -> Extent {
        let wide = node.metres(self.globe.radius);
        // The largest squares bulge: a chord is shorter than its arc, but the middle stands out.
        let half = node.half_angle();
        let sag = self.globe.radius * (1.0 - half.min(1.5).cos());
        let radius = (0.72 * wide).hypot(0.5 * (high - low) + sag);
        Extent { centre: node.middle() * (self.globe.radius + 0.5 * (low + high)), radius, low, high }
    }

    fn below_horizon(&self, e: &Extent) -> bool {
        let top = self.globe.radius + e.high.max(0.0) + 50.0;
        let far = self.dip + (self.ball / top).min(1.0).acos();
        let c = e.centre / e.centre.length().max(1.0);
        c.dot(self.up).clamp(-1.0, 1.0).acos() - e.radius / self.globe.radius > far
    }

    /// Water hides the whole square, and nothing in it can be an islet that this net is too coarse to know of.
    fn drowned(&self, node: Node, e: &Extent) -> bool {
        if !self.globe.water || (self.under_water && (e.centre - self.eye.at).length() - e.radius < 500.0) {
            return false;
        }
        let quad = node.metres(self.globe.radius) / chunk::QUADS as f64;
        if e.high + 0.6 * quad > -MURKY {
            return false;
        }
        let (mid, half) = (node.middle(), node.half_angle());
        !self.globe.places.iter().any(|(at, r)| quad > 0.2 * r * self.globe.radius && at.angle_between(mid) < half + r)
    }

    /// `piece` is the square itself as something that can be drawn; None if it is not on the card (or is a whole
    /// face, which never is).
    fn visit(&mut self, node: Node, extent: Extent, piece: Option<Piece>) {
        if self.below_horizon(&extent) || self.drowned(node, &extent) {
            return;
        }
        let first = node.level == 0;
        let range = node.metres(self.globe.radius) * self.reach;
        let needed = if self.eye.sees(&extent, 0.35) { range } else { range * ASIDE };
        let away = |p: DVec3| ((extent.centre - p).length() - extent.radius).max(0.0);
        let near = away(self.eye.at);
        let soon = near.min(away(self.eye.soon));
        if !first && (node.level >= self.globe.finest || soon > needed * EARLY) {
            self.out.extend(piece);
            return;
        }

        let place = self.tree.index.get(&node).copied();
        if place.is_none() {
            // Before the six faces of a world are there, all of it or a wedge of it is missing: they go first, however
            // far away it is.
            let rank = if first {
                -1.0
            } else {
                soon / needed + 0.02 * f64::from(node.level) + if needed < range { 0.6 } else { 0.0 }
            };
            self.tree.wishes.push(Wish { of: node, rank });
            // Defer descendants until the parent supplies tighter height bounds.
            self.out.extend(piece);
            return;
        }
        // Quarters are shown when it is time, when they are there, and when this square has itself settled.
        let mut cut = false;
        let mut family = None;
        if let Some(slot) = place.and_then(|p| self.tree.slots[p as usize].as_mut()) {
            slot.used = self.tree.picture;
            cut = first || (near < needed && piece.is_some_and(|p| p.fade >= 1.0));
            if cut {
                if slot.shown + 1 < self.tree.picture {
                    // They take over from their square: gently if somebody is looking at it.
                    let seen = slot.whole + 1 >= self.tree.picture && !first && !self.hurry;
                    slot.since = if seen { self.clock } else { f64::MIN };
                }
                slot.shown = self.tree.picture;
            } else if piece.is_some_and(|p| p.on_screen) {
                slot.whole = self.tree.picture;
            }
            family = Some(*slot);
        }
        if !cut {
            self.out.extend(piece);
        }
        if !first && near >= needed {
            // Only fetched ahead: what lies deeper is not needed yet.
            return;
        }
        for q in 0..4u8 {
            let child = node.child(q);
            let known = family.map(|s| s.quarters[usize::from(q)]);
            let extent = known.unwrap_or_else(|| self.guess(child, extent.low, extent.high));
            let piece = place.zip(family).filter(|_| cut).map(|(p, family)| {
                // A clock that has been set back must not leave the ground half faded.
                let age = self.clock - family.since;
                Piece {
                    node: child,
                    place: p * 4 + u32::from(q),
                    parent: piece.map(|p| (p.place, p.extent.centre)),
                    extent,
                    slide: [(range * SLIDE_FROM) as f32, range as f32],
                    fade: if self.hurry || age < 0.0 { 1.0 } else { (age / FADE).min(1.0) as f32 },
                    on_screen: self.eye.sees(&extent, 0.0),
                }
            });
            self.visit(child, extent, piece);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::chunk::tests::Bumps;
    use super::*;
    use crate::View;
    use farlamp_camera::Camera;

    const R: f64 = 786_432.0;

    fn tree() -> Tree {
        let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap());
        let globe = Globe {
            radius: R,
            lowest: -7000.0,
            highest: 7000.0,
            finest: Globe::finest_for(R),
            has_ground: true,
            ..Default::default()
        };
        Tree::new(Arc::new(Bumps), vec![globe], pool)
    }

    fn eye(at: DVec3, forward: Vec3) -> Eye {
        let camera = Camera { pos: at, forward, up: at.normalize().as_vec3(), fov: 1.0, near: 0.1 };
        Eye::new(0, at, DVec3::ZERO, DQuat::IDENTITY, &View::new(&camera, [2268, 1425], 0.0))
    }

    /// Asks again and again until nothing is missing.
    fn settle(tree: &mut Tree, eye: &Eye) -> Vec<Piece> {
        for _ in 0..4000 {
            let mut out = Vec::new();
            tree.choose(eye, 0.0, true, &mut out);
            tree.send();
            if tree.settled() {
                return out;
            }
            tree.wait(usize::MAX);
        }
        panic!("never settles: {} on the card, {} on the way", tree.resident(), tree.pending.len());
    }

    /// Every direction in sight must be covered by exactly one piece.
    fn covered_once(pieces: &[Piece], eye: &Eye, spread: f64) {
        let mut x = 0.123;
        for i in 0..400 {
            x = (x * 997.0 + 0.377f64).fract();
            let turn = f64::from(i) * 2.399;
            let side = eye.at.normalize().any_orthonormal_vector();
            let dir = (eye.at.normalize() + (DQuat::from_axis_angle(eye.at.normalize(), turn) * side) * (x * spread))
                .normalize();
            let holding = pieces.iter().filter(|p| p.node.holds(dir)).count();
            assert_eq!(holding, 1, "direction {dir}");
        }
    }

    #[test]
    fn the_ground_has_no_holes_and_nothing_lies_double() {
        let mut tree = tree();
        for height in [2.0, 300.0, 2e4, 4e5] {
            let up = DVec3::new(0.9, 0.3, 0.2).normalize();
            let eye = eye(up * (R + 7000.0 + height), Vec3::new(-0.2, 1.0, 0.0));
            let pieces = settle(&mut tree, &eye);
            // Within a good part of the way to the horizon.
            let horizon = ((R + 7000.0 + height).powi(2) - R * R).sqrt() / R;
            covered_once(&pieces, &eye, 0.6 * horizon.min(0.8));
        }
    }

    #[test]
    fn neighbours_differ_by_no_more_than_one_level_and_slide_together() {
        let mut tree = tree();
        let up = DVec3::new(1.0, 0.02, 0.011).normalize();
        let eye = eye(up * (R + 2500.0), Vec3::Y);
        let pieces = settle(&mut tree, &eye);
        let mut pairs = 0;
        // What is out of sight is coarser on purpose, and nobody sees its edges.
        for p in pieces.iter().filter(|p| p.on_screen) {
            // Look just past the middle of each side.
            for (dx, dy) in [(1.02, 0.5), (-0.02, 0.5), (0.5, 1.02), (0.5, -0.02)] {
                let at = p.node.corner() + glam::DVec2::new(dx, dy) * p.node.width();
                let dir = super::super::cube::direction(p.node.face, at);
                let Some(other) = pieces.iter().find(|o| o.on_screen && o.node.holds(dir)) else { continue };
                pairs += 1;
                let step = i32::from(other.node.level) - i32::from(p.node.level);
                assert!(step.abs() <= 1, "{:?} beside {:?}", p.node, other.node);
                if step == -1 {
                    // This one is the finer. Along the common edge it must have slid home, and the coarse one not yet
                    // have begun to.
                    let edge =
                        p.node.corner() + glam::DVec2::new(dx.clamp(0.0, 1.0), dy.clamp(0.0, 1.0)) * p.node.width();
                    let ground = super::super::cube::direction(p.node.face, edge) * (R + p.extent.low);
                    let far = (ground - eye.at).length();
                    let slack = p.extent.high - p.extent.low;
                    assert!(far + slack >= f64::from(p.slide[1]), "{far} against {:?}", p.slide);
                    assert!(far - slack <= f64::from(other.slide[0]), "{far} against {:?}", other.slide);
                }
            }
        }
        assert!(pairs > 500, "only {pairs} pairs were compared");
    }

    #[test]
    fn the_card_never_holds_more_than_it_can_and_forgets_what_is_left_behind() {
        let mut tree = tree();
        let mut clock = 0.0;
        let mut most = 0;
        // Far along the ground, 20 km up. Every picture waits for some of the workers, or it would depend on how busy the
        // machine is how much there is to forget.
        let mut after = 0;
        for i in 0..6000 {
            let at = DQuat::from_rotation_z(f64::from(i) * 2000.0 / R) * DVec3::X * (R + 2e4);
            let eye = eye(at, Vec3::Y);
            let mut out = Vec::new();
            tree.choose(&eye, clock, i == 0, &mut out);
            tree.send();
            tree.wait(usize::MAX);
            most = most.max(tree.resident());
            assert!(tree.index.len() <= FAMILIES);
            clock += 1.0 / 60.0;
            // A good while longer once it is full.
            after += usize::from(most == FAMILIES);
            if after > 200 {
                break;
            }
        }
        assert_eq!(most, FAMILIES, "the card was never full, so nothing had to be forgotten");
        for (node, place) in &tree.index {
            assert_eq!(tree.slots[*place as usize].unwrap().of, *node);
        }
    }

    #[test]
    fn cold_start_requests_only_the_first_missing_level() {
        let mut tree = tree();
        tree.globes[0].finest = 10;
        let near = eye(DVec3::X * (R + 1.0), Vec3::Y);
        let mut out = Vec::new();
        tree.choose(&near, 0.0, true, &mut out);
        assert!(!tree.wishes.is_empty());
        assert!(tree.wishes.len() <= usize::from(FACES));
        assert!(tree.wishes.iter().all(|w| w.of.level == 0));
    }

    #[test]
    fn whole_faces_come_before_everything_else_and_stay() {
        let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap());
        let globe = Globe {
            radius: R,
            lowest: -7000.0,
            highest: 7000.0,
            finest: Globe::finest_for(R),
            has_ground: true,
            ..Default::default()
        };
        let mut tree = Tree::new(Arc::new(Bumps), vec![globe.clone(), globe], pool);
        // Close above the ground of one world, with another as a small disc in its sky.
        let close = eye(DVec3::X * (R + 7500.0), Vec3::Y);
        let far = Eye { world: 1, ..eye(DVec3::X * (40.0 * R), Vec3::NEG_X) };
        let mut out = Vec::new();
        tree.choose(&close, 0.0, true, &mut out);
        tree.choose(&far, 0.0, true, &mut out);
        tree.send();
        assert!(tree.urgent());
        let asked = tree.pending.keys().filter(|n| n.world == 1).count();
        assert!(asked >= 5 && tree.pending.keys().filter(|n| n.world == 1).all(|n| n.level == 0), "{asked} faces");
        // Then the ground close by, and only after that is there nothing urgent left.
        while tree.urgent() {
            tree.wait(usize::MAX);
            out.clear();
            tree.choose(&close, 0.0, true, &mut out);
            tree.choose(&far, 0.0, true, &mut out);
            tree.send();
        }
        let under = out.iter().find(|p| p.node.world == 0 && p.node.holds(DVec3::X)).expect("ground under the camera");
        assert!(under.node.level > 8, "only level {}", under.node.level);
        while tree.stock() || !tree.pending.is_empty() {
            tree.wait(usize::MAX);
        }
        let roots = |t: &Tree| t.index.keys().filter(|n| n.level == 0).count();
        assert_eq!(roots(&tree), 12);
        // However much comes after them.
        tree.picture += 100;
        for _ in 0..FAMILIES {
            tree.room();
        }
        assert_eq!(roots(&tree), 12);
    }

    #[test]
    fn what_has_not_come_yet_is_stood_in_for_by_its_parent() {
        let mut tree = tree();
        let far = eye(DVec3::X * (R + 3e5), Vec3::NEG_X);
        settle(&mut tree, &far);
        // Suddenly close: nothing fine is there, but the ground must be whole.
        let close = eye(DVec3::new(1.0, 0.001, 0.0005).normalize() * (R + 7500.0), Vec3::Y);
        let mut out = Vec::new();
        tree.choose(&close, 5.0, false, &mut out);
        covered_once(&out, &close, 0.08);
        assert!(!tree.wishes.is_empty());
    }

    #[test]
    fn a_new_piece_fades_in_and_its_quarters_wait_for_it() {
        let mut tree = tree();
        let eye = eye(DVec3::X * (R + 9000.0), Vec3::NEG_X);
        let mut clock = 0.0;
        let (mut some_new, mut steps) = (false, 0);
        while !(tree.settled() && steps > 400) {
            tree.arrivals(usize::MAX);
            let mut out = Vec::new();
            tree.choose(&eye, clock, false, &mut out);
            tree.send();
            some_new |= out.iter().any(|p| p.fade < 1.0 && p.fade > 0.0);
            for p in &out {
                // A piece that is still fading must not have been cut already.
                assert!(
                    p.fade >= 1.0 || !out.iter().any(|o| o.node.level > p.node.level && p.node.holds(o.node.middle()))
                );
            }
            clock += 1.0 / 60.0;
            steps += 1;
            std::thread::sleep(std::time::Duration::from_millis(1));
            assert!(steps < 20_000);
        }
        assert!(some_new);
    }

    #[test]
    fn the_deep_sea_is_not_built_but_landmarks_are_found() {
        /// A flat sea floor with one steep islet.
        struct Islet;
        const AT: DVec3 = DVec3::X;
        impl Relief for Islet {
            fn height(&self, _: usize, dir: DVec3, _: f64) -> f64 {
                let far = dir.angle_between(AT) * R;
                (50.0 - far * 1.1).max(-3200.0)
            }
            fn skin(&self, _: usize, _: DVec3, _: f64, _: f32, _: f64) -> crate::Skin {
                Default::default()
            }
            fn highest(&self, _: usize) -> f64 {
                50.0
            }
            fn litter(&self, _: usize, _: DVec3, _: f64, _: f64) -> Vec<crate::Stone> {
                Vec::new()
            }
        }
        let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap());
        let globe = Globe {
            radius: R,
            lowest: -3200.0,
            highest: 50.0,
            water: true,
            finest: Globe::finest_for(R),
            places: vec![(AT, 3000.0 / R)],
            has_ground: true,
            ..Default::default()
        };
        let mut tree = Tree::new(Arc::new(Islet), vec![globe], pool);
        let eye = eye(DVec3::new(1.0, 0.03, 0.0).normalize() * (R + 9000.0), Vec3::NEG_Y);
        let pieces = settle(&mut tree, &eye);
        assert!(pieces.iter().any(|p| p.node.level >= 8 && p.extent.high > 0.0), "the islet is there");
        assert!(pieces.len() < 200, "and little else: {}", pieces.len());
    }
}
