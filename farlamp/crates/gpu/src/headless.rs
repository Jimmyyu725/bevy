//! A device without a window, for pictures in tests and tools.

use crate::OUT;
use std::sync::OnceLock;

pub struct Headless {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// Name of the graphics card.
    pub card: String,
}

/// The way to the cards: one for the whole program, which stays open to its end.
///
/// With several, tests with a card each fell with signal 11 on Linux, one run in ten. wgpu gives every list of
/// commands a name, and to name a thing the Vulkan loader (1.4.309, `loader_get_icd_and_device`) goes through all
/// instances of the program, but not under the lock under which another thread makes one and frees the drivers that have
/// no card.
pub fn instance() -> &'static wgpu::Instance {
    static INSTANCE: OnceLock<wgpu::Instance> = OnceLock::new();
    INSTANCE.get_or_init(|| {
        wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        })
    })
}

impl Headless {
    /// Request only the optional features used for timing and compressed textures.
    pub fn new() -> Result<Self, String> {
        let adapter = pollster::block_on(instance().request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| format!("no graphics card: {e}"))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("headless"),
            required_features: adapter.features()
                & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TEXTURE_COMPRESSION_BC),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .map_err(|e| format!("the graphics card gave no device: {e}"))?;
        Ok(Self { device, queue, card: adapter.get_info().name })
    }

    /// One card for all unit tests, since opening one takes a while. None where there is no card.
    pub fn shared() -> Option<&'static Self> {
        static CARD: OnceLock<Option<Headless>> = OnceLock::new();
        CARD.get_or_init(|| Self::new().ok()).as_ref()
    }

    /// Reads back an RGBA8 render target. Transparency is straight, not premultiplied, as
    /// image files want it.
    pub fn picture(&self, view: &wgpu::TextureView, size: [u32; 2]) -> image::RgbaImage {
        // Whoever makes pictures must hear of it: a black one would look like a fault in what it shows.
        let pixels = read(&self.device, &self.queue, view, size).unwrap_or_else(|e| panic!("no picture: {e}"));
        let mut image = image::RgbaImage::from_raw(size[0], size[1], pixels).unwrap_or_default();
        straighten(&mut image);
        image
    }
}

/// From premultiplied to straight transparency.
pub fn straighten(image: &mut image::RgbaImage) {
    for p in image.pixels_mut() {
        let a = u32::from(p.0[3]);
        if a > 0 && a < 255 {
            for c in &mut p.0[..3] {
                *c = ((u32::from(*c) * 255 + a / 2) / a).min(255) as u8;
            }
        }
    }
}

/// Waits until the card is done with everything and opens a buffer that it has filled.
pub fn open(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Result<wgpu::BufferView, String> {
    let (tell, told) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
        let _ = tell.send(result);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("the card did not finish its work: {e}"))?;
    told.try_recv()
        .map_err(|_| "the card said nothing about it".to_owned())?
        .map_err(|e| format!("the card did not hand it over: {e}"))?;
    buffer.slice(..).get_mapped_range().map_err(|e| format!("what the card handed over cannot be read: {e}"))
}

/// The bytes of a finished picture, row after row.
pub fn read(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    view: &wgpu::TextureView,
    [width, height]: [u32; 2],
) -> Result<Vec<u8>, String> {
    let texture = view.texture();
    assert_eq!(texture.format(), OUT, "only finished pictures can be read back");
    let row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("read back"),
        size: u64::from(row) * u64::from(height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    queue.submit([encoder.finish()]);
    let bytes = open(device, &buffer)?;
    let lines = bytes.chunks(row as usize);
    Ok(lines.flat_map(|line| &line[..(width * 4) as usize]).copied().collect())
}
