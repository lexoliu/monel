//! `GPUProcess`-owned `WaterKit` media services.

#[cfg(not(any(
    target_os = "android",
    target_os = "linux",
    target_os = "macos",
    target_os = "windows"
)))]
compile_error!("Monel GPUProcess supports only Android, Linux, macOS, and Windows");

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
