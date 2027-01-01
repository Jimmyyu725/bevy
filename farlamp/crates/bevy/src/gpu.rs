//! Offline capture and diagnostics on the same device that Bevy renders with.
//! These helpers never create a second adapter, device or queue.

use bevy_render::{
    render_resource::Texture,
    renderer::{RenderDevice, RenderQueue},
};
pub use farlamp_gpu::Clock;
use wgpu::{TextureDimension, TextureUsages};

/// Create a timestamp recorder on Bevy's queue. Unsupported timestamp queries
/// leave the clock inactive; they do not prevent rendering.
pub fn clock(device: &RenderDevice) -> Clock {
    let device = device.wgpu_device();
    Clock::new(device, &device.queue())
}

/// Read raw RGBA8 bytes from mip zero of a single-layer offscreen target.
/// Pass a texture created by this device. Submit the producing pass first.
/// This blocks until the transfer completes; do not call it on every frame.
pub fn read_rgba8(device: &RenderDevice, queue: &RenderQueue, texture: &Texture) -> Result<Vec<u8>, String> {
    if texture.format() != farlamp_gpu::OUT
        || texture.dimension() != TextureDimension::D2
        || texture.sample_count() != 1
        || texture.size().depth_or_array_layers != 1
        || !texture.usage().contains(TextureUsages::COPY_SRC)
    {
        return Err("expected a single-layer, single-sample Rgba8Unorm COPY_SRC texture".into());
    }
    let device = device.wgpu_device();
    if device.queue() != **queue {
        return Err("the queue does not belong to the render device".into());
    }
    let view = texture.create_view(&Default::default());
    farlamp_gpu::headless::read(device, queue, &view, [texture.width(), texture.height()])
}
