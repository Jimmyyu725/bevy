#![cfg(feature = "render")]

use bevy_render::renderer::{RenderDevice, RenderQueue};
use farlamp_bevy::gpu;
use farlamp_gpu::Headless;
use wgpu::{Extent3d, TexelCopyBufferLayout, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages};

#[test]
#[ignore = "requires a graphics adapter"]
fn bevy_targets_use_the_same_device_and_keep_rgba_bytes() {
    let headless = Headless::new().expect("a render worker needs an adapter");
    eprintln!("adapter: {}", headless.card);
    let device = RenderDevice::from(headless.device);
    let queue = RenderQueue::new(headless.queue);
    let _clock = gpu::clock(&device);
    let create = |width, format, usage| {
        device.create_texture(&TextureDescriptor {
            label: Some("shared device"),
            size: Extent3d { width, height: 5, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let usage = TextureUsages::COPY_SRC | TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING;
    for width in [63, 64, 65] {
        let texture = create(width, TextureFormat::Rgba8Unorm, usage);
        let pixels: Vec<u8> = (0..=250).cycle().take((width * 4 * 5) as usize).collect();
        queue.write_texture(
            texture.as_image_copy(),
            &pixels,
            TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: None },
            texture.size(),
        );
        assert_eq!(gpu::read_rgba8(&device, &queue, &texture).unwrap(), pixels);
    }
    let srgb = create(3, TextureFormat::Rgba8UnormSrgb, usage);
    assert!(gpu::read_rgba8(&device, &queue, &srgb).is_err());
    let no_copy = create(3, TextureFormat::Rgba8Unorm, usage - TextureUsages::COPY_SRC);
    assert!(gpu::read_rgba8(&device, &queue, &no_copy).is_err());
}
