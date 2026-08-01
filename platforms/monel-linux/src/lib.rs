//! Linux-specific Monel platform implementation.

#![cfg(target_os = "linux")]

use std::{
    os::fd::{AsFd, BorrowedFd, OwnedFd},
    sync::Arc,
    thread::{self, ThreadId},
};

use monel_frame::FrameTransport;
use monel_platform::{
    GraphicsInterop, InputHost, PlatformBinding, PlatformName, RunLoopBridge, WindowHost,
};
use rustix::{
    event::{EventfdFlags, eventfd},
    io::{read, write},
};
use wayland_client::protocol::{wl_keyboard, wl_pointer, wl_surface::WlSurface, wl_touch};

/// Selects the Linux Monel implementation at compile time.
#[derive(Debug)]
pub struct Linux;

impl PlatformName for Linux {
    const NAME: &'static str = "linux";
}

/// Statically assembled Linux platform with application-selected policy
/// services and Monel's fixed `Wayland`, `Vulkan`, and run-loop adapters.
pub type LinuxPlatform<Launcher, Accessibility, Network, Permissions, Media, Sandbox> =
    PlatformBinding<
        Linux,
        Launcher,
        LinuxRunLoop,
        LinuxGraphicsInterop,
        LinuxWindowHost,
        LinuxInputHost,
        Accessibility,
        Network,
        Permissions,
        Media,
        Sandbox,
    >;

/// Cloneable write authority for the eventfd registered with the Linux loop.
#[derive(Debug, Clone)]
pub struct LinuxWakeHandle {
    event: Arc<OwnedFd>,
}

/// An eventfd-backed bridge suitable for Wayland and headless poll loops.
#[derive(Debug)]
pub struct LinuxRunLoop {
    owner: ThreadId,
    event: Arc<OwnedFd>,
}

impl LinuxRunLoop {
    /// Creates a nonblocking, close-on-exec run-loop source.
    ///
    /// # Errors
    ///
    /// Returns the eventfd creation error.
    pub fn new() -> Result<Self, std::io::Error> {
        Ok(Self {
            owner: thread::current().id(),
            event: Arc::new(eventfd(0, EventfdFlags::CLOEXEC | EventfdFlags::NONBLOCK)?),
        })
    }

    /// Returns the descriptor that the owning Wayland or headless loop polls.
    pub fn source(&self) -> BorrowedFd<'_> {
        self.event.as_fd()
    }

    /// Consumes the accumulated wake counter after the descriptor becomes
    /// readable.
    ///
    /// # Errors
    ///
    /// Returns the native eventfd read error.
    pub fn drain(&self) -> Result<u64, std::io::Error> {
        let mut value = [0_u8; size_of::<u64>()];
        let length = read(&self.event, &mut value)?;
        if length != value.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "eventfd returned a partial wake counter",
            ));
        }
        Ok(u64::from_ne_bytes(value))
    }
}

impl RunLoopBridge for LinuxRunLoop {
    type WakeHandle = LinuxWakeHandle;
    type Error = std::io::Error;

    fn wake_handle(&self) -> Self::WakeHandle {
        LinuxWakeHandle {
            event: Arc::clone(&self.event),
        }
    }

    fn wake(&self, handle: &Self::WakeHandle) -> Result<(), Self::Error> {
        let value = 1_u64.to_ne_bytes();
        let length = write(&handle.event, &value)?;
        if length != value.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "eventfd accepted a partial wake counter",
            ));
        }
        Ok(())
    }

    fn is_owner_thread(&self) -> bool {
        thread::current().id() == self.owner
    }
}

/// An externally hosted Wayland surface owned by Monel for the view lifetime.
#[derive(Debug)]
pub struct LinuxWindow {
    surface: WlSurface,
}

impl LinuxWindow {
    /// Returns the typed Wayland surface used for native embedding.
    pub const fn surface(&self) -> &WlSurface {
        &self.surface
    }
}

/// Imports an application-created Wayland surface into the Monel window host.
#[derive(Debug)]
pub struct LinuxWindowConfiguration {
    /// Live Wayland surface proxy.
    pub surface: WlSurface,
}

/// Native Wayland embedding host.
#[derive(Debug, Default)]
pub struct LinuxWindowHost;

impl WindowHost for LinuxWindowHost {
    type Window = LinuxWindow;
    type Configuration = LinuxWindowConfiguration;
    type Error = std::convert::Infallible;

    fn create_window(
        &self,
        configuration: Self::Configuration,
    ) -> Result<Self::Window, Self::Error> {
        Ok(LinuxWindow {
            surface: configuration.surface,
        })
    }
}

/// One event received from the Wayland seat objects owned by a Monel view.
#[derive(Debug)]
pub enum LinuxInputEvent {
    /// Pointer motion, button, axis, or frame event.
    Pointer(wl_pointer::Event),
    /// Keyboard focus, key, modifier, or repeat event.
    Keyboard(wl_keyboard::Event),
    /// Touch contact or touch-frame event.
    Touch(wl_touch::Event),
}

/// Wayland seat input consumed by the UI process.
#[derive(Debug, Default)]
pub struct LinuxInputHost;

impl InputHost for LinuxInputHost {
    type Event = LinuxInputEvent;
}

/// One owned DMA-BUF plane.
#[derive(Debug)]
pub struct DmaBufPlane {
    /// Plane file descriptor.
    pub descriptor: OwnedFd,
    /// Byte offset from the start of the descriptor.
    pub offset: u32,
    /// Bytes between adjacent rows.
    pub stride: u32,
}

/// Cross-process DMA-BUF resource with an explicit DRM modifier.
#[derive(Debug)]
pub struct DmaBufResource {
    /// Buffer width in physical pixels.
    pub width: u32,
    /// Buffer height in physical pixels.
    pub height: u32,
    /// DRM fourcc pixel format.
    pub format: u32,
    /// DRM format modifier.
    pub modifier: u64,
    /// Ordered image planes.
    pub planes: Vec<DmaBufPlane>,
}

/// An owned Linux sync-file fence.
#[derive(Debug)]
pub struct SyncFence {
    /// Fence descriptor transferred through IPC.
    pub descriptor: OwnedFd,
}

/// DMA-BUF transport with sync-file acquisition, submission, and release.
#[derive(Debug)]
pub struct LinuxFrameTransport;

impl FrameTransport for LinuxFrameTransport {
    type Resource = DmaBufResource;
    type AcquireSync = SyncFence;
    type SubmissionSync = SyncFence;
    type ReleaseSync = SyncFence;
}

/// A typed Wayland target accepted by the Linux wgpu adapter.
#[derive(Debug)]
pub struct LinuxSurfaceTarget {
    surface: WlSurface,
}

impl LinuxSurfaceTarget {
    /// Returns the live Wayland surface proxy.
    pub const fn surface(&self) -> &WlSurface {
        &self.surface
    }
}

/// Linux Vulkan and DMA-BUF interoperability.
#[derive(Debug, Default)]
pub struct LinuxGraphicsInterop;

impl GraphicsInterop for LinuxGraphicsInterop {
    type Window = LinuxWindow;
    type SurfaceTarget = LinuxSurfaceTarget;
    type FrameTransport = LinuxFrameTransport;
    type Error = std::convert::Infallible;

    fn surface_target(&self, window: &Self::Window) -> Result<Self::SurfaceTarget, Self::Error> {
        Ok(LinuxSurfaceTarget {
            surface: window.surface.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::LinuxRunLoop;
    use monel_platform::RunLoopBridge;

    #[test]
    fn eventfd_wake_is_observed_by_the_owner() {
        let run_loop = LinuxRunLoop::new().expect("eventfd");
        run_loop
            .wake(&run_loop.wake_handle())
            .expect("eventfd wake");
        assert_eq!(run_loop.drain().expect("eventfd drain"), 1);
        assert!(run_loop.is_owner_thread());
    }
}
