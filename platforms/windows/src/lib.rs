//! Windows-specific Monel platform implementation.

#![cfg(target_os = "windows")]

use std::{num::NonZeroU32, os::windows::io::OwnedHandle};

use monel_frame::FrameTransport;
use monel_platform::{
    GraphicsInterop, InputHost, PlatformBinding, PlatformName, RunLoopBridge, WindowHost,
};
use windows::Win32::{
    Foundation::{HWND, LPARAM, WPARAM},
    Graphics::Dxgi::Common::DXGI_FORMAT,
    System::Threading::GetCurrentThreadId,
    UI::WindowsAndMessaging::{MSG, PM_NOREMOVE, PeekMessageW, PostThreadMessageW, WM_NULL},
};

/// Selects the Windows Monel implementation at compile time.
#[derive(Debug)]
pub struct Windows;

impl PlatformName for Windows {
    const NAME: &'static str = "windows";
}

/// Statically assembled Windows platform with application-selected policy
/// services and Monel's fixed `Win32`, `D3D12`, and message-loop adapters.
pub type WindowsPlatform<Launcher, Accessibility, Network, Permissions, Media, Sandbox> =
    PlatformBinding<
        Windows,
        Launcher,
        WindowsRunLoop,
        WindowsGraphicsInterop,
        WindowsWindowHost,
        WindowsInputHost,
        Accessibility,
        Network,
        Permissions,
        Media,
        Sandbox,
    >;

/// Cloneable authority to post a wake message to one Win32 UI thread.
#[derive(Debug, Clone)]
pub struct WindowsWakeHandle {
    thread_identifier: u32,
}

/// Win32 message-queue bridge bound to the thread that created it.
#[derive(Debug)]
pub struct WindowsRunLoop {
    owner: u32,
}

impl WindowsRunLoop {
    /// Initializes the current thread's Win32 message queue and captures it.
    pub fn current() -> Self {
        // SAFETY: PM_NOREMOVE initializes the calling thread's queue without
        // consuming or dispatching application messages.
        unsafe {
            let mut message = MSG::default();
            let _ = PeekMessageW(&mut message, None, 0, 0, PM_NOREMOVE);
        }
        Self {
            // SAFETY: GetCurrentThreadId has no preconditions.
            owner: unsafe { GetCurrentThreadId() },
        }
    }
}

impl RunLoopBridge for WindowsRunLoop {
    type WakeHandle = WindowsWakeHandle;
    type Error = windows::core::Error;

    fn wake_handle(&self) -> Self::WakeHandle {
        WindowsWakeHandle {
            thread_identifier: self.owner,
        }
    }

    fn wake(&self, handle: &Self::WakeHandle) -> Result<(), Self::Error> {
        // SAFETY: the thread identifier names the initialized queue captured
        // by WindowsRunLoop::current, and WM_NULL carries no borrowed data.
        unsafe { PostThreadMessageW(handle.thread_identifier, WM_NULL, WPARAM(0), LPARAM(0)) }
    }

    fn is_owner_thread(&self) -> bool {
        // SAFETY: GetCurrentThreadId has no preconditions.
        unsafe { GetCurrentThreadId() == self.owner }
    }
}

/// A Win32 window owned by the application embedding Monel.
#[derive(Debug)]
pub struct WindowsWindow {
    handle: HWND,
}

impl WindowsWindow {
    /// Returns the typed Win32 window handle.
    pub const fn handle(&self) -> HWND {
        self.handle
    }
}

/// Imports a live application-owned Win32 window.
#[derive(Debug)]
pub struct WindowsWindowConfiguration {
    /// Live Win32 window handle.
    pub handle: HWND,
}

/// Native Win32 embedding host.
#[derive(Debug, Default)]
pub struct WindowsWindowHost;

impl WindowHost for WindowsWindowHost {
    type Window = WindowsWindow;
    type Configuration = WindowsWindowConfiguration;
    type Error = std::convert::Infallible;

    fn create_window(
        &self,
        configuration: Self::Configuration,
    ) -> Result<Self::Window, Self::Error> {
        Ok(WindowsWindow {
            handle: configuration.handle,
        })
    }
}

/// D3D12 resource shared from the GPU process through an owned kernel handle.
#[derive(Debug)]
pub struct D3d12SharedResource {
    /// Shared resource handle.
    pub handle: OwnedHandle,
    /// Width in physical pixels.
    pub width: NonZeroU32,
    /// Height in physical pixels.
    pub height: NonZeroU32,
    /// DXGI resource format.
    pub format: DXGI_FORMAT,
}

/// D3D12 shared fence and the value that must be reached.
#[derive(Debug)]
pub struct D3d12SharedFence {
    /// Shared fence handle.
    pub handle: OwnedHandle,
    /// Monotonic fence value.
    pub value: u64,
}

/// D3D12 shared-resource and shared-fence frame transport.
#[derive(Debug)]
pub struct WindowsFrameTransport;

impl FrameTransport for WindowsFrameTransport {
    type Resource = D3d12SharedResource;
    type AcquireSync = D3d12SharedFence;
    type SubmissionSync = D3d12SharedFence;
    type ReleaseSync = D3d12SharedFence;
}

/// A typed HWND target accepted only by the Windows wgpu adapter.
#[derive(Debug)]
pub struct WindowsSurfaceTarget {
    handle: HWND,
}

impl WindowsSurfaceTarget {
    /// Returns the target HWND.
    pub const fn handle(&self) -> HWND {
        self.handle
    }
}

/// D3D12 surface and external-resource interoperability.
#[derive(Debug, Default)]
pub struct WindowsGraphicsInterop;

impl GraphicsInterop for WindowsGraphicsInterop {
    type Window = WindowsWindow;
    type SurfaceTarget = WindowsSurfaceTarget;
    type FrameTransport = WindowsFrameTransport;
    type Error = std::convert::Infallible;

    fn surface_target(&self, window: &Self::Window) -> Result<Self::SurfaceTarget, Self::Error> {
        Ok(WindowsSurfaceTarget {
            handle: window.handle,
        })
    }
}

/// Win32 message input consumed by the UI process.
#[derive(Debug, Default)]
pub struct WindowsInputHost;

impl InputHost for WindowsInputHost {
    type Event = MSG;
}
