//! Headless wgpu rendering, readback and asynchronous pass timings.
pub mod headless;
pub mod timing;
pub use headless::Headless;
pub use timing::Clock;

/// Readback operates on encoded RGBA8 bytes without colour conversion.
pub const OUT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
