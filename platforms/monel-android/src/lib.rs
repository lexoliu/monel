//! Android-specific Monel platform implementation.

#![cfg(target_os = "android")]

use std::{
    os::fd::OwnedFd,
    thread::{self, ThreadId},
};

use monel_frame::FrameTransport;
use monel_platform::{
    GraphicsInterop, InputHost, PlatformBinding, PlatformName, RunLoopBridge, WindowHost,
};
use ndk::{
    event::InputEvent,
    hardware_buffer::HardwareBufferRef,
    looper::{ForeignLooper, ThreadLooper},
    native_window::NativeWindow,
};

/// Selects the Android Monel implementation at compile time.
#[derive(Debug)]
pub struct Android;

impl PlatformName for Android {
    const NAME: &'static str = "android";
}

/// Statically assembled Android platform with host-selected policy services
/// and Monel's fixed `ALooper`, `Vulkan`, and native-window adapters.
pub type AndroidPlatform<Launcher, Accessibility, Network, Permissions, Media, Sandbox> =
    PlatformBinding<
        Android,
        Launcher,
        AndroidRunLoop,
        AndroidGraphicsInterop,
        AndroidWindowHost,
        AndroidInputHost,
        Accessibility,
        Network,
        Permissions,
        Media,
        Sandbox,
    >;

/// Cloneable authority to wake one retained Android ALooper.
#[derive(Debug, Clone)]
pub struct AndroidWakeHandle {
    looper: ForeignLooper,
}

/// Android ALooper bridge bound to the thread that created it.
#[derive(Debug)]
pub struct AndroidRunLoop {
    owner: ThreadId,
    looper: ForeignLooper,
}

impl AndroidRunLoop {
    /// Captures the current ALooper, preparing one when the native host has not
    /// associated a looper with this thread yet.
    pub fn current() -> Self {
        let thread_looper = ThreadLooper::for_thread().unwrap_or_else(ThreadLooper::prepare);
        Self {
            owner: thread::current().id(),
            looper: thread_looper.into_foreign(),
        }
    }
}

impl RunLoopBridge for AndroidRunLoop {
    type WakeHandle = AndroidWakeHandle;
    type Error = std::convert::Infallible;

    fn wake_handle(&self) -> Self::WakeHandle {
        AndroidWakeHandle {
            looper: self.looper.clone(),
        }
    }

    fn wake(&self, handle: &Self::WakeHandle) -> Result<(), Self::Error> {
        handle.looper.wake();
        Ok(())
    }

    fn is_owner_thread(&self) -> bool {
        thread::current().id() == self.owner
    }
}

/// An Android native window retained for the Monel view lifetime.
#[derive(Debug)]
pub struct AndroidWindow {
    window: NativeWindow,
}

impl AndroidWindow {
    /// Returns the retained ANativeWindow.
    pub const fn native_window(&self) -> &NativeWindow {
        &self.window
    }
}

/// Imports an Android Surface converted to an owned ANativeWindow.
#[derive(Debug)]
pub struct AndroidWindowConfiguration {
    /// Retained Android native window.
    pub window: NativeWindow,
}

/// Native Android Surface embedding host.
#[derive(Debug, Default)]
pub struct AndroidWindowHost;

impl WindowHost for AndroidWindowHost {
    type Window = AndroidWindow;
    type Configuration = AndroidWindowConfiguration;
    type Error = std::convert::Infallible;

    fn create_window(
        &self,
        configuration: Self::Configuration,
    ) -> Result<Self::Window, Self::Error> {
        Ok(AndroidWindow {
            window: configuration.window,
        })
    }
}

/// A strong cross-process AHardwareBuffer reference.
#[derive(Debug)]
pub struct AndroidHardwareBuffer {
    buffer: HardwareBufferRef,
}

impl AndroidHardwareBuffer {
    /// Takes ownership of a strong AHardwareBuffer reference.
    pub const fn new(buffer: HardwareBufferRef) -> Self {
        Self { buffer }
    }

    /// Returns the owned AHardwareBuffer reference.
    pub const fn buffer(&self) -> &HardwareBufferRef {
        &self.buffer
    }
}

// SAFETY: AHardwareBuffer_acquire/release and buffer handle transport are
// explicitly thread-safe in the Android NDK contract. Access synchronization
// remains encoded by ExternalFrame's fence states.
unsafe impl Send for AndroidHardwareBuffer {}

/// An owned Android sync-file fence.
#[derive(Debug)]
pub struct AndroidSyncFence {
    /// Fence descriptor transferred through Binder or WebKit IPC.
    pub descriptor: OwnedFd,
}

/// AHardwareBuffer transport with explicit sync-file fences.
#[derive(Debug)]
pub struct AndroidFrameTransport;

impl FrameTransport for AndroidFrameTransport {
    type Resource = AndroidHardwareBuffer;
    type AcquireSync = AndroidSyncFence;
    type SubmissionSync = AndroidSyncFence;
    type ReleaseSync = AndroidSyncFence;
}

/// A typed ANativeWindow target accepted by the Android Vulkan adapter.
#[derive(Debug)]
pub struct AndroidSurfaceTarget {
    window: NativeWindow,
}

impl AndroidSurfaceTarget {
    /// Returns the retained ANativeWindow.
    pub const fn native_window(&self) -> &NativeWindow {
        &self.window
    }
}

/// Android Vulkan, AHardwareBuffer, and sync-fence interoperability.
#[derive(Debug, Default)]
pub struct AndroidGraphicsInterop;

impl GraphicsInterop for AndroidGraphicsInterop {
    type Window = AndroidWindow;
    type SurfaceTarget = AndroidSurfaceTarget;
    type FrameTransport = AndroidFrameTransport;
    type Error = std::convert::Infallible;

    fn surface_target(&self, window: &Self::Window) -> Result<Self::SurfaceTarget, Self::Error> {
        Ok(AndroidSurfaceTarget {
            window: window.window.clone(),
        })
    }
}

/// Android NDK input stream consumed by the UI process.
#[derive(Debug, Default)]
pub struct AndroidInputHost;

impl InputHost for AndroidInputHost {
    type Event = InputEvent;
}
