//! How long each pass takes on the card, where the card can tell.
//!
//! The end of a frame's last pass is not written yet when that frame copies its own time stamps, so they are copied by a
//! later frame, once the first is known to be done.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

/// Passes in a frame that can be timed.
const MOST: u32 = 64;
/// Frames on their way; an answer comes a few frames late.
const RING: usize = 5;
/// Metal gives a program thirty-two sets of time stamps, large or small. Whoever asks for one more does not get an error
/// but loses the graphics card. So a clock uses one set for all its frames, and there are never many clocks.
const MOST_CLOCKS: usize = 24;
static CLOCKS: AtomicUsize = AtomicUsize::new(0);

/// What a slip is doing.
const FREE: u8 = 0;
/// Its frame is being recorded or drawn.
const BUSY: u8 = 1;
/// Its frame has been drawn; the stamps can be copied.
const DRAWN: u8 = 2;
/// The copy is on its way.
const COPIED: u8 = 3;
/// The copy can be read.
const READY: u8 = 4;

/// The time stamps of one frame.
struct Slip {
    /// Its first stamp in the set.
    base: u32,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    state: Arc<AtomicU8>,
    labels: Vec<&'static str>,
}

/// Hands out the time stamps of the passes. For each frame: `collect`, then the passes, then `close`, and `ask` once the
/// commands were handed in.
pub struct Clock {
    queue: wgpu::Queue,
    set: Option<wgpu::QuerySet>,
    ring: Vec<Slip>,
    /// The slip of the frame that is being recorded.
    current: Option<usize>,
    /// Slips whose copies were recorded into this frame.
    copied: Vec<usize>,
    /// Milliseconds that each pass adds, summed by name, of the last frame that has come back.
    pub last: Vec<(&'static str, f32)>,
    /// From the first pass's start to the last one's end.
    pub whole: Option<f32>,
}

impl Clock {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let able = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let more = |n| (n < MOST_CLOCKS).then_some(n + 1);
        let on = able && CLOCKS.try_update(Ordering::AcqRel, Ordering::Acquire, more).is_ok();
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("time stamps"),
                size: u64::from(MOST) * 2 * 8,
                usage,
                mapped_at_creation: false,
            })
        };
        let slip = |i| Slip {
            base: i as u32 * MOST * 2,
            resolve: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            read: buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            state: Arc::new(AtomicU8::new(FREE)),
            labels: Vec::new(),
        };
        Self {
            queue: queue.clone(),
            set: on.then(|| {
                device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("time stamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: RING as u32 * MOST * 2,
                })
            }),
            ring: (0..if on { RING } else { 0 }).map(slip).collect(),
            current: None,
            copied: Vec::new(),
            last: Vec::new(),
            whole: None,
        }
    }

    /// The set and the first of the two stamps for a pass.
    fn next(&mut self, label: &'static str) -> Option<(&wgpu::QuerySet, u32)> {
        if self.current.is_none() {
            let free = self.ring.iter().position(|s| s.state.load(Ordering::Acquire) == FREE)?;
            self.ring[free].labels.clear();
            self.current = Some(free);
        }
        let slip = &mut self.ring[self.current?];
        let i = slip.labels.len() as u32;
        if i >= MOST {
            return None;
        }
        slip.labels.push(label);
        Some((self.set.as_ref()?, slip.base + 2 * i))
    }

    pub fn render(&mut self, label: &'static str) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let (query_set, i) = self.next(label)?;
        Some(wgpu::RenderPassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(i),
            end_of_pass_write_index: Some(i + 1),
        })
    }

    pub fn compute(&mut self, label: &'static str) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let (query_set, i) = self.next(label)?;
        Some(wgpu::ComputePassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(i),
            end_of_pass_write_index: Some(i + 1),
        })
    }

    /// To be called when all passes are recorded: copies the stamps of frames that are done, and returns the slip of this
    /// one.
    pub fn close(&mut self, encoder: &mut wgpu::CommandEncoder) -> Option<usize> {
        for (i, slip) in self.ring.iter().enumerate() {
            if slip.state.load(Ordering::Acquire) == DRAWN {
                let Some(set) = &self.set else { continue };
                let count = slip.labels.len() as u32 * 2;
                encoder.resolve_query_set(set, slip.base..slip.base + count, &slip.resolve, 0);
                encoder.copy_buffer_to_buffer(&slip.resolve, 0, &slip.read, 0, u64::from(count) * 8);
                slip.state.store(COPIED, Ordering::Release);
                self.copied.push(i);
            }
        }
        let current = self.current.take()?;
        self.ring[current].state.store(BUSY, Ordering::Release);
        Some(current)
    }

    /// To be called after the commands of the frame were handed in, with what `close` gave.
    pub fn ask(&mut self, slip: Option<usize>) {
        for i in self.copied.drain(..) {
            let state = Arc::clone(&self.ring[i].state);
            self.ring[i].read.slice(..).map_async(wgpu::MapMode::Read, move |result| {
                state.store(if result.is_ok() { READY } else { FREE }, Ordering::Release);
            });
        }
        if let Some(i) = slip {
            let state = Arc::clone(&self.ring[i].state);
            self.queue.on_submitted_work_done(move || state.store(DRAWN, Ordering::Release));
        }
    }

    /// Forgets the passes recorded so far.
    pub fn skip(&mut self) {
        self.current = None;
    }

    /// Takes in what has come back.
    pub fn collect(&mut self) {
        let period = self.queue.get_timestamp_period();
        for slip in &mut self.ring {
            if slip.state.load(Ordering::Acquire) != READY {
                continue;
            }
            if let Ok(bytes) = slip.read.slice(..).get_mapped_range() {
                let bytes: &[u8] = &bytes;
                let stamps: &[u64] = bytemuck::cast_slice(bytes);
                let ms = |ticks: u64| ticks as f32 * period * 1e-6;
                self.last.clear();
                let begin = stamps.iter().step_by(2).take(slip.labels.len()).copied().min().unwrap_or(0);
                // Passes overlap: a tiled card works on the corners of the next while it still fills the pixels of the
                // last. So each is charged only from the moment when the one before it was done.
                let mut done = begin;
                for (label, t) in slip.labels.iter().zip(stamps.as_chunks::<2>().0) {
                    let took = ms(t[1].saturating_sub(done.max(t[0])));
                    done = done.max(t[1]);
                    match self.last.iter_mut().find(|(l, _)| l == label) {
                        Some((_, sum)) => *sum += took,
                        None => self.last.push((label, took)),
                    }
                }
                self.whole = (done > begin).then(|| ms(done - begin));
            }
            slip.read.unmap();
            slip.state.store(FREE, Ordering::Release);
        }
    }
}

impl Drop for Clock {
    fn drop(&mut self) {
        if self.set.is_some() {
            CLOCKS.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn too_many_clocks_do_not_cost_us_the_card() {
        let Some(headless) = crate::Headless::shared() else { return };
        let lost = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&lost);
        headless.device.set_device_lost_callback(move |_, _| {
            count.fetch_add(1, Ordering::AcqRel);
        });
        let clocks: Vec<Clock> = (0..60).map(|_| Clock::new(&headless.device, &headless.queue)).collect();
        let ticking = clocks.iter().filter(|c| c.set.is_some()).count();
        assert!(ticking <= MOST_CLOCKS, "{ticking}");
        assert_eq!(lost.load(Ordering::Acquire), 0, "the card is still ours");
        drop(clocks);
        if headless.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            assert!(Clock::new(&headless.device, &headless.queue).set.is_some(), "clocks that are gone make room");
        }
    }
}
