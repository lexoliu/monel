//! `GPUProcess`-owned `WaterKit` media services and Cherenkov GPU renderer.

#[cfg(not(any(
    target_os = "android",
    target_os = "linux",
    target_os = "macos",
    target_os = "windows"
)))]
compile_error!("Monel GPUProcess supports only Android, Linux, macOS, and Windows");

#[cfg(feature = "rendering")]
pub mod compositor;
#[cfg(feature = "rendering")]
pub mod graphics3d;
#[cfg(feature = "media")]
mod media;
#[cfg(feature = "media")]
pub use media::*;
#[cfg(feature = "rendering")]
pub mod renderer;
#[cfg(feature = "rendering")]
pub mod runtime;
#[cfg(feature = "rendering")]
pub mod scene;
#[cfg(feature = "rendering")]
pub mod scrolling;
#[cfg(all(feature = "media", feature = "rendering"))]
pub mod streaming;
#[cfg(feature = "rendering")]
pub mod tiled;
#[cfg(feature = "rendering")]
#[forbid(unsafe_code)]
pub mod webgpu_bridge;
