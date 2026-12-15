//! Linux-specific Monel platform implementation.

#![cfg(target_os = "linux")]

use std::{
    error::Error,
    fmt,
    num::NonZeroU32,
    os::fd::{AsFd, BorrowedFd, OwnedFd},
    sync::Arc,
    thread::{self, ThreadId},
    time::Duration,
};

use monel_frame::FrameTransport;
use monel_platform::{
    GraphicsInterop, InputHost, PlatformBinding, PlatformName, RunLoopBridge, WindowHost,
};
use rustix::{
    event::{EventfdFlags, PollFd, PollFlags, Timespec, eventfd, poll},
    io::{Errno, read, write},
};
use wayland_client::protocol::{wl_keyboard, wl_pointer, wl_surface::WlSurface, wl_touch};

/// Maximum number of planes permitted for one cross-process DMA-BUF frame.
pub const MAX_DMA_BUF_PLANES: usize = 4;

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

    /// Consumes the accumulated wake counter when readable, or returns
    /// `Ok(None)` when no wake is pending.
    ///
    /// # Errors
    ///
    /// Returns any non-`WouldBlock` native eventfd read error.
    pub fn try_drain(&self) -> Result<Option<u64>, std::io::Error> {
        match self.drain() {
            Ok(count) => Ok(Some(count)),
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => Ok(None),
            Err(error) => Err(error),
        }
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

/// Non-zero pixel extent for a headless Linux offscreen render surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HeadlessSurfaceExtent {
    /// Surface width in physical pixels.
    pub width: NonZeroU32,
    /// Surface height in physical pixels.
    pub height: NonZeroU32,
}

impl HeadlessSurfaceExtent {
    /// Creates a non-zero headless surface extent.
    pub const fn new(width: u32, height: u32) -> Option<Self> {
        let Some(width) = NonZeroU32::new(width) else {
            return None;
        };
        let Some(height) = NonZeroU32::new(height) else {
            return None;
        };
        Some(Self { width, height })
    }
}

/// A typed Linux view surface owned by Monel for the view lifetime.
#[derive(Debug)]
pub enum LinuxWindow {
    /// Externally hosted Wayland surface.
    Wayland(WlSurface),
    /// Headless offscreen surface for server, CLI, and automated rendering.
    Headless(HeadlessSurfaceExtent),
}

impl LinuxWindow {
    /// Wraps a live Wayland surface.
    pub const fn wayland(surface: WlSurface) -> Self {
        Self::Wayland(surface)
    }

    /// Creates a headless Linux window backing with explicit bounds.
    pub const fn headless(extent: HeadlessSurfaceExtent) -> Self {
        Self::Headless(extent)
    }

    /// Returns the typed Wayland surface when this window is Wayland-backed.
    pub const fn surface(&self) -> Option<&WlSurface> {
        match self {
            Self::Wayland(surface) => Some(surface),
            Self::Headless(_) => None,
        }
    }

    /// Returns the headless extent when this window is headless.
    pub const fn headless_extent(&self) -> Option<HeadlessSurfaceExtent> {
        match self {
            Self::Wayland(_) => None,
            Self::Headless(extent) => Some(*extent),
        }
    }
}

/// Imports a Wayland surface or configures a headless Linux surface in the
/// Monel window host.
#[derive(Debug)]
pub enum LinuxWindowConfiguration {
    /// Live Wayland surface proxy.
    Wayland {
        /// Wayland surface hosted by the embedder.
        surface: WlSurface,
    },
    /// Headless render surface with explicit dimensions.
    Headless {
        /// Non-zero physical pixel dimensions.
        extent: HeadlessSurfaceExtent,
    },
}

impl LinuxWindowConfiguration {
    /// Builds a Wayland window configuration from a live surface proxy.
    pub const fn wayland(surface: WlSurface) -> Self {
        Self::Wayland { surface }
    }

    /// Builds a headless window configuration when `width` and `height` are
    /// non-zero.
    pub const fn headless(width: u32, height: u32) -> Option<Self> {
        let Some(extent) = HeadlessSurfaceExtent::new(width, height) else {
            return None;
        };
        Some(Self::Headless { extent })
    }
}

/// Native Linux Wayland and headless window host.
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
        Ok(match configuration {
            LinuxWindowConfiguration::Wayland { surface } => LinuxWindow::Wayland(surface),
            LinuxWindowConfiguration::Headless { extent } => LinuxWindow::Headless(extent),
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

/// Validation failure for cross-process Linux DMA-BUF descriptors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmaBufError {
    /// Image dimensions must be strictly positive.
    ZeroExtent,
    /// DRM fourcc format code must be non-zero.
    ZeroFormat,
    /// Plane count must be between `1` and [`MAX_DMA_BUF_PLANES`].
    InvalidPlaneCount(usize),
    /// A plane stride must be strictly positive.
    ZeroStride {
        /// Zero-based plane index.
        plane_index: usize,
    },
    /// Plane offset plus stride * height overflows a 64-bit `off_t`.
    LayoutOverflow {
        /// Zero-based plane index.
        plane_index: usize,
    },
}

impl fmt::Display for DmaBufError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroExtent => formatter.write_str("DMA-BUF dimensions must be non-zero"),
            Self::ZeroFormat => formatter.write_str("DMA-BUF DRM fourcc format must be non-zero"),
            Self::InvalidPlaneCount(count) => write!(
                formatter,
                "DMA-BUF plane count {count} must be between 1 and {MAX_DMA_BUF_PLANES}"
            ),
            Self::ZeroStride { plane_index } => {
                write!(
                    formatter,
                    "DMA-BUF plane {plane_index} stride must be non-zero"
                )
            }
            Self::LayoutOverflow { plane_index } => {
                write!(
                    formatter,
                    "DMA-BUF plane {plane_index} byte layout overflows 64-bit off_t"
                )
            }
        }
    }
}

impl Error for DmaBufError {}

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

impl DmaBufPlane {
    /// Creates a validated DMA-BUF plane descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`DmaBufError::ZeroStride`] if `stride == 0`.
    pub fn new(descriptor: OwnedFd, offset: u32, stride: u32) -> Result<Self, DmaBufError> {
        if stride == 0 {
            return Err(DmaBufError::ZeroStride { plane_index: 0 });
        }
        Ok(Self {
            descriptor,
            offset,
            stride,
        })
    }

    /// Duplicates the underlying file descriptor into an independent plane
    /// lease.
    ///
    /// # Errors
    ///
    /// Returns the operating-system `dup` failure if the descriptor cannot be
    /// duplicated.
    pub fn try_clone(&self) -> Result<Self, std::io::Error> {
        Ok(Self {
            descriptor: self.descriptor.try_clone()?,
            offset: self.offset,
            stride: self.stride,
        })
    }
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

impl DmaBufResource {
    /// Constructs and validates a cross-process DMA-BUF resource.
    ///
    /// # Errors
    ///
    /// Returns [`DmaBufError`] if extent, format, plane count, strides, or
    /// plane byte spans are invalid.
    pub fn new(
        width: u32,
        height: u32,
        format: u32,
        modifier: u64,
        planes: Vec<DmaBufPlane>,
    ) -> Result<Self, DmaBufError> {
        let resource = Self {
            width,
            height,
            format,
            modifier,
            planes,
        };
        resource.validate()?;
        Ok(resource)
    }

    /// Verifies dimensions, DRM format, plane bounds, strides, and byte-span
    /// arithmetic before GPU import or IPC transfer.
    ///
    /// # Errors
    ///
    /// Returns [`DmaBufError`] describing the violated invariant.
    pub fn validate(&self) -> Result<(), DmaBufError> {
        if self.width == 0 || self.height == 0 {
            return Err(DmaBufError::ZeroExtent);
        }
        if self.format == 0 {
            return Err(DmaBufError::ZeroFormat);
        }
        if self.planes.is_empty() || self.planes.len() > MAX_DMA_BUF_PLANES {
            return Err(DmaBufError::InvalidPlaneCount(self.planes.len()));
        }
        for (plane_index, plane) in self.planes.iter().enumerate() {
            if plane.stride == 0 {
                return Err(DmaBufError::ZeroStride { plane_index });
            }
            let plane_bytes = u64::from(plane.stride).checked_mul(u64::from(self.height));
            let end_offset =
                plane_bytes.and_then(|bytes| u64::from(plane.offset).checked_add(bytes));
            if end_offset.is_none_or(|end| end > i64::MAX.cast_unsigned()) {
                return Err(DmaBufError::LayoutOverflow { plane_index });
            }
        }
        Ok(())
    }

    /// Duplicates all plane descriptors into an independent resource lease.
    ///
    /// # Errors
    ///
    /// Returns the operating-system `dup` error if any plane descriptor fails
    /// to duplicate.
    pub fn try_clone(&self) -> Result<Self, std::io::Error> {
        let mut planes = Vec::with_capacity(self.planes.len());
        for plane in &self.planes {
            planes.push(plane.try_clone()?);
        }
        Ok(Self {
            width: self.width,
            height: self.height,
            format: self.format,
            modifier: self.modifier,
            planes,
        })
    }
}

/// An owned Linux sync-file fence.
#[derive(Debug)]
pub struct SyncFence {
    /// Fence descriptor transferred through IPC.
    pub descriptor: OwnedFd,
}

impl SyncFence {
    /// Wraps an owned Linux `sync_file` descriptor.
    pub const fn new(descriptor: OwnedFd) -> Self {
        Self { descriptor }
    }

    /// Borrows the underlying fence descriptor without transferring ownership.
    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.descriptor.as_fd()
    }

    /// Consumes the fence and returns its owned file descriptor.
    pub fn into_fd(self) -> OwnedFd {
        self.descriptor
    }

    /// Duplicates the fence descriptor.
    ///
    /// # Errors
    ///
    /// Returns the operating-system `dup` error on failure.
    pub fn try_clone(&self) -> Result<Self, std::io::Error> {
        Ok(Self {
            descriptor: self.descriptor.try_clone()?,
        })
    }

    /// Polls whether the fence descriptor has signaled within `timeout`.
    ///
    /// Passing `Some(Duration::ZERO)` performs a non-blocking readiness check.
    /// Passing `None` waits until the fence signals or errors.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if `poll` fails or reports `ERR`/`NVAL`.
    pub fn poll_signaled(&self, timeout: Option<Duration>) -> Result<bool, std::io::Error> {
        let timespec = timeout.map(Timespec::try_from).transpose().map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "poll timeout overflow")
        })?;
        loop {
            let mut fds = [PollFd::new(&self.descriptor, PollFlags::IN)];
            match poll(&mut fds, timespec.as_ref()) {
                Ok(0) => return Ok(false),
                Ok(_) => {
                    let revents = fds[0].revents();
                    if revents.intersects(PollFlags::ERR | PollFlags::NVAL) {
                        return Err(std::io::Error::other(
                            "sync fence descriptor reported poll error",
                        ));
                    }
                    return Ok(revents.contains(PollFlags::IN));
                }
                Err(Errno::INTR) => {}
                Err(error) => return Err(error.into()),
            }
        }
    }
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

/// A typed surface target accepted by the Linux wgpu or offscreen adapter.
#[derive(Debug)]
pub enum LinuxSurfaceTarget {
    /// Live Wayland surface proxy for window presentation.
    Wayland(WlSurface),
    /// Headless offscreen target dimensions for server/CLI rendering.
    Headless(HeadlessSurfaceExtent),
}

impl LinuxSurfaceTarget {
    /// Returns the live Wayland surface proxy when Wayland-backed.
    pub const fn surface(&self) -> Option<&WlSurface> {
        match self {
            Self::Wayland(surface) => Some(surface),
            Self::Headless(_) => None,
        }
    }

    /// Returns the headless surface dimensions when headless.
    pub const fn headless_extent(&self) -> Option<HeadlessSurfaceExtent> {
        match self {
            Self::Wayland(_) => None,
            Self::Headless(extent) => Some(*extent),
        }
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
        Ok(match window {
            LinuxWindow::Wayland(surface) => LinuxSurfaceTarget::Wayland(surface.clone()),
            LinuxWindow::Headless(extent) => LinuxSurfaceTarget::Headless(*extent),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use monel_frame::ExternalFrame;
    use monel_platform::{GraphicsInterop, RunLoopBridge, WindowHost};
    use rustix::event::{EventfdFlags, eventfd};

    use super::{
        DmaBufError, DmaBufPlane, DmaBufResource, HeadlessSurfaceExtent, LinuxFrameTransport,
        LinuxGraphicsInterop, LinuxRunLoop, LinuxSurfaceTarget, LinuxWindowConfiguration,
        LinuxWindowHost, SyncFence,
    };

    const DRM_FORMAT_ARGB8888: u32 = 0x3432_5241;

    #[test]
    fn eventfd_wake_is_observed_by_the_owner() {
        let run_loop = LinuxRunLoop::new().expect("eventfd");
        assert_eq!(run_loop.try_drain().expect("empty eventfd"), None);

        let handle = run_loop.wake_handle();
        run_loop.wake(&handle).expect("first wake");
        run_loop.wake(&handle).expect("second wake");
        assert_eq!(run_loop.drain().expect("eventfd drain"), 2);
        assert_eq!(run_loop.try_drain().expect("drained eventfd"), None);
        assert!(run_loop.is_owner_thread());
    }

    #[test]
    fn headless_window_and_surface_target_construct_without_wayland_display() {
        assert!(HeadlessSurfaceExtent::new(0, 600).is_none());
        assert!(LinuxWindowConfiguration::headless(800, 0).is_none());

        let config = LinuxWindowConfiguration::headless(1280, 800).expect("valid headless extent");
        let window = LinuxWindowHost
            .create_window(config)
            .expect("headless window");
        assert!(window.surface().is_none());
        assert_eq!(
            window.headless_extent(),
            HeadlessSurfaceExtent::new(1280, 800)
        );

        let target = LinuxGraphicsInterop
            .surface_target(&window)
            .expect("headless surface target");
        assert!(matches!(target, LinuxSurfaceTarget::Headless(_)));
        assert_eq!(
            target.headless_extent(),
            HeadlessSurfaceExtent::new(1280, 800)
        );
    }

    #[test]
    fn dmabuf_resource_validates_bounds_and_clones_descriptors() {
        let fd = eventfd(0, EventfdFlags::CLOEXEC).expect("fd");
        assert_eq!(
            DmaBufPlane::new(fd.try_clone().expect("clone"), 0, 0).unwrap_err(),
            DmaBufError::ZeroStride { plane_index: 0 }
        );

        let plane = DmaBufPlane::new(fd, 0, 5120).expect("plane");
        assert_eq!(
            DmaBufResource::new(
                0,
                800,
                DRM_FORMAT_ARGB8888,
                0,
                vec![plane.try_clone().expect("clone")]
            )
            .unwrap_err(),
            DmaBufError::ZeroExtent
        );
        assert_eq!(
            DmaBufResource::new(1280, 800, 0, 0, vec![plane.try_clone().expect("clone")])
                .unwrap_err(),
            DmaBufError::ZeroFormat
        );
        assert_eq!(
            DmaBufResource::new(1280, 800, DRM_FORMAT_ARGB8888, 0, Vec::new()).unwrap_err(),
            DmaBufError::InvalidPlaneCount(0)
        );

        let overflowing_plane =
            DmaBufPlane::new(plane.descriptor.try_clone().expect("clone"), 1, u32::MAX)
                .expect("stride");
        assert_eq!(
            DmaBufResource::new(
                1280,
                u32::MAX,
                DRM_FORMAT_ARGB8888,
                0,
                vec![overflowing_plane],
            )
            .unwrap_err(),
            DmaBufError::LayoutOverflow { plane_index: 0 }
        );

        let resource = DmaBufResource::new(1280, 800, DRM_FORMAT_ARGB8888, 0, vec![plane])
            .expect("valid dmabuf");
        let cloned = resource.try_clone().expect("clone dmabuf");
        assert_eq!(cloned.width, 1280);
        assert_eq!(cloned.height, 800);
        assert_eq!(cloned.planes.len(), 1);
    }

    #[test]
    fn sync_fence_poll_and_external_frame_lifecycle_transfer_ownership() {
        let dmabuf_fd = eventfd(0, EventfdFlags::CLOEXEC).expect("dmabuf fd");
        let plane = DmaBufPlane::new(dmabuf_fd, 0, 5120).expect("plane");
        let resource = DmaBufResource::new(1280, 800, DRM_FORMAT_ARGB8888, 0, vec![plane])
            .expect("dmabuf resource");

        let acquire_loop = LinuxRunLoop::new().expect("acquire fd");
        let acquire_fence = SyncFence::new(
            acquire_loop
                .source()
                .try_clone_to_owned()
                .expect("clone acquire fd"),
        );
        assert!(
            !acquire_fence
                .poll_signaled(Some(Duration::ZERO))
                .expect("unsignaled poll")
        );
        acquire_loop
            .wake(&acquire_loop.wake_handle())
            .expect("signal acquire fence");
        assert!(
            acquire_fence
                .poll_signaled(Some(Duration::from_millis(50)))
                .expect("signaled poll")
        );

        let submit_fence = SyncFence::new(eventfd(1, EventfdFlags::CLOEXEC).expect("submit fd"));
        let release_fence = SyncFence::new(eventfd(1, EventfdFlags::CLOEXEC).expect("release fd"));

        let released = ExternalFrame::<LinuxFrameTransport, _>::rendered(resource)
            .acquire(acquire_fence)
            .submit(submit_fence)
            .release(release_fence);
        let (returned_resource, returned_release) = released.into_released_parts();
        assert_eq!(returned_resource.width, 1280);
        assert!(
            returned_release
                .poll_signaled(Some(Duration::ZERO))
                .expect("release fence signaled")
        );
    }
}
