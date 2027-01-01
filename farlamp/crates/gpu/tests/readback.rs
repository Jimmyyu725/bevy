//! A real adapter is mandatory when this test is requested. No game assets or window.
use farlamp_gpu::{Headless, OUT};
use wgpu::{Extent3d, TexelCopyBufferLayout, TextureDescriptor, TextureDimension, TextureUsages};

#[test]
#[ignore = "requires a graphics adapter; run explicitly on render workers"]
fn corners_and_alpha_survive_padded_rows() {
    let gpu = Headless::new().expect("a render worker needs an adapter");
    eprintln!("adapter: {}", gpu.card);
    for width in [63, 64, 65] {
        let height = 5;
        let size = Extent3d { width, height, depth_or_array_layers: 1 };
        let tex = gpu.device.create_texture(&TextureDescriptor {
            label: Some("orientation"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: OUT,
            usage: TextureUsages::COPY_DST | TextureUsages::COPY_SRC | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let pixel = |x, y| match (x < width / 2, y < height / 2) {
            (true, true) => [255, 0, 0, 255],
            (false, true) => [0, 255, 0, 255],
            (true, false) => [0, 0, 255, 255],
            (false, false) => [128, 128, 128, 128],
        };
        let bytes: Vec<u8> = (0..height).flat_map(|y| (0..width).flat_map(move |x| pixel(x, y))).collect();
        gpu.queue.write_texture(
            tex.as_image_copy(),
            &bytes,
            TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * width), rows_per_image: None },
            size,
        );
        let image = gpu.picture(&tex.create_view(&Default::default()), [width, height]);
        assert_eq!(image.dimensions(), (width, height));
        for (x, y, actual) in image.enumerate_pixels() {
            let expected = match pixel(x, y) {
                [128, 128, 128, 128] => [255, 255, 255, 128],
                opaque => opaque,
            };
            assert_eq!(actual.0, expected, "width {width}, pixel ({x}, {y})");
        }
    }
}
