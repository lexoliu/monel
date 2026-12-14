//! macOS-specific Monel platform implementation.

#![cfg(target_os = "macos")]

use std::{
    num::NonZeroU32,
    thread::{self, ThreadId},
};

use core_foundation::{
    base::TCFType,
    runloop::{CFRunLoop, CFRunLoopWakeUp},
};
use monel_frame::FrameTransport;
use monel_platform::{
    GraphicsInterop, InputHost, PlatformBinding, PlatformName, RunLoopBridge, WindowHost,
};
use objc2::{MainThreadMarker, MainThreadOnly, rc::Retained};
use objc2_app_kit::{NSBackingStoreType, NSEvent, NSView, NSWindow, NSWindowStyleMask};
use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};
use thiserror::Error;

/// Selects the macOS Monel implementation at compile time.
#[derive(Debug)]
pub struct MacOs;

impl PlatformName for MacOs {
    const NAME: &'static str = "macos";
}

/// Statically assembled macOS platform with application-selected policy
/// services and Monel's fixed `AppKit`, `Metal`, and Core Foundation adapters.
pub type MacOsPlatform<Launcher, Accessibility, Network, Permissions, Media, Sandbox> =
    PlatformBinding<
        MacOs,
        Launcher,
        MacOsRunLoop,
        MacOsGraphicsInterop,
        MacOsWindowHost,
        MacOsInputHost,
        Accessibility,
        Network,
        Permissions,
        Media,
        Sandbox,
    >;

/// Cloneable wake authority for one retained Core Foundation run loop.
#[derive(Clone)]
pub struct MacOsWakeHandle {
    run_loop: CFRunLoop,
}

impl std::fmt::Debug for MacOsWakeHandle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MacOsWakeHandle")
            .finish_non_exhaustive()
    }
}

/// Connects Monel scheduling to the Core Foundation run loop of its creator.
#[derive(Debug)]
pub struct MacOsRunLoop {
    owner: ThreadId,
    run_loop: CFRunLoop,
}

impl MacOsRunLoop {
    /// Captures the current thread and its retained Core Foundation run loop.
    pub fn current() -> Self {
        Self {
            owner: thread::current().id(),
            run_loop: CFRunLoop::get_current(),
        }
    }
}

impl RunLoopBridge for MacOsRunLoop {
    type WakeHandle = MacOsWakeHandle;
    type Error = std::convert::Infallible;

    fn wake_handle(&self) -> Self::WakeHandle {
        MacOsWakeHandle {
            run_loop: self.run_loop.clone(),
        }
    }

    fn wake(&self, handle: &Self::WakeHandle) -> Result<(), Self::Error> {
        // SAFETY: CFRunLoopWakeUp accepts a retained CFRunLoop from any thread.
        unsafe {
            CFRunLoopWakeUp(handle.run_loop.as_concrete_TypeRef());
        }
        Ok(())
    }

    fn is_owner_thread(&self) -> bool {
        thread::current().id() == self.owner
    }
}

/// Native macOS product-window creation parameters.
#[derive(Debug, Clone)]
pub struct MacOsWindowConfiguration {
    /// Initial content width in logical points.
    pub width: NonZeroU32,
    /// Initial content height in logical points.
    pub height: NonZeroU32,
    /// Initial native title.
    pub title: String,
}

/// An `AppKit` window retained on the UI thread.
#[derive(Debug)]
pub struct MacOsWindow {
    window: Retained<NSWindow>,
}

impl MacOsWindow {
    /// Returns the retained `AppKit` window for native embedding.
    pub fn native_window(&self) -> &NSWindow {
        &self.window
    }

    fn content_view(&self) -> Option<Retained<NSView>> {
        self.window.contentView()
    }
}

/// `AppKit` window creation failure.
#[derive(Debug, Error)]
pub enum MacOsWindowError {
    /// `AppKit` UI objects must be created by the process main thread.
    #[error("a Monel AppKit window must be created on the macOS main thread")]
    NotMainThread,
}

/// Creates native `AppKit` windows for Monel.
#[derive(Debug, Default)]
pub struct MacOsWindowHost;

impl WindowHost for MacOsWindowHost {
    type Window = MacOsWindow;
    type Configuration = MacOsWindowConfiguration;
    type Error = MacOsWindowError;

    fn create_window(
        &self,
        configuration: Self::Configuration,
    ) -> Result<Self::Window, Self::Error> {
        let main_thread = MainThreadMarker::new().ok_or(MacOsWindowError::NotMainThread)?;
        let content_rect = NSRect::new(
            NSPoint::ZERO,
            NSSize::new(
                f64::from(configuration.width.get()),
                f64::from(configuration.height.get()),
            ),
        );
        let style = NSWindowStyleMask::Titled
            | NSWindowStyleMask::Closable
            | NSWindowStyleMask::Miniaturizable
            | NSWindowStyleMask::Resizable;
        // SAFETY: creation occurs on the AppKit main thread and
        // setReleasedWhenClosed(false) establishes explicit Retained ownership.
        let window = unsafe {
            let window = NSWindow::initWithContentRect_styleMask_backing_defer(
                NSWindow::alloc(main_thread),
                content_rect,
                style,
                NSBackingStoreType::Buffered,
                false,
            );
            window.setReleasedWhenClosed(false);
            window
        };
        window.setTitle(&NSString::from_str(&configuration.title));
        Ok(MacOsWindow { window })
    }
}

/// A Mach send right naming an `IOSurface` shared with another Monel process.
#[derive(Debug)]
pub struct IoSurfaceMachPort(NonZeroU32);

impl IoSurfaceMachPort {
    /// Takes ownership of a valid `IOSurface` Mach send right.
    pub const fn from_raw_owned(port: NonZeroU32) -> Self {
        Self(port)
    }

    /// Returns the owned Mach port name for IPC serialization.
    pub const fn as_raw(&self) -> NonZeroU32 {
        self.0
    }
}

/// A cross-process `IOSurface` resource description.
#[derive(Debug)]
pub struct IoSurfaceResource {
    /// Owned `IOSurface` Mach send right.
    pub port: IoSurfaceMachPort,
    /// Width in physical pixels.
    pub width: NonZeroU32,
    /// Height in physical pixels.
    pub height: NonZeroU32,
    /// `IOSurface` pixel format code.
    pub pixel_format: u32,
}

/// A Metal shared-event signal imported from a Mach send right.
#[derive(Debug)]
pub struct MetalSharedEventSignal {
    /// Owned shared-event Mach send right.
    pub port: NonZeroU32,
    /// Monotonic event value that must be reached.
    pub value: u64,
}

/// `IOSurface` and Metal shared-event transport selected by macOS Monel.
#[derive(Debug)]
pub struct MacOsFrameTransport;

impl FrameTransport for MacOsFrameTransport {
    type Resource = IoSurfaceResource;
    type AcquireSync = MetalSharedEventSignal;
    type SubmissionSync = MetalSharedEventSignal;
    type ReleaseSync = MetalSharedEventSignal;
}

/// A typed `AppKit` surface target accepted only by the macOS adapter.
#[derive(Debug)]
pub struct MacOsSurfaceTarget {
    view: Retained<NSView>,
}

impl MacOsSurfaceTarget {
    /// Returns the `AppKit` view retained for wgpu surface creation.
    pub fn native_view(&self) -> &NSView {
        &self.view
    }
}

/// A native window without an `AppKit` content view cannot be presented.
#[derive(Debug, Error)]
#[error("the AppKit window has no content view")]
pub struct MissingContentView;

/// Creates typed Metal surface targets and `IOSurface` transports.
#[derive(Debug, Default)]
pub struct MacOsGraphicsInterop;

impl GraphicsInterop for MacOsGraphicsInterop {
    type Window = MacOsWindow;
    type SurfaceTarget = MacOsSurfaceTarget;
    type FrameTransport = MacOsFrameTransport;
    type Error = MissingContentView;

    fn surface_target(&self, window: &Self::Window) -> Result<Self::SurfaceTarget, Self::Error> {
        Ok(MacOsSurfaceTarget {
            view: window.content_view().ok_or(MissingContentView)?,
        })
    }
}

/// `AppKit` event source consumed directly on the owning UI thread.
#[derive(Debug, Default)]
pub struct MacOsInputHost;

impl InputHost for MacOsInputHost {
    type Event = Retained<NSEvent>;
}

#[cfg(test)]
mod tests {
    use super::MacOsRunLoop;
    use monel_platform::RunLoopBridge;

    #[test]
    fn run_loop_tracks_its_owner_and_wakes_through_a_retained_handle() {
        let run_loop = MacOsRunLoop::current();
        assert!(run_loop.is_owner_thread());
        run_loop
            .wake(&run_loop.wake_handle())
            .expect("Core Foundation wake");
    }
}
