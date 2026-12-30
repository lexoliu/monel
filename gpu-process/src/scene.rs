//! Cherenkov scene recording for `WebCore` display-list operations.

use std::{num::NonZeroU32, rc::Rc, sync::Arc};

#[cfg(target_os = "linux")]
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
#[cfg(target_os = "windows")]
use std::os::windows::io::{AsHandle, BorrowedHandle, OwnedHandle};
#[cfg(any(target_os = "android", target_os = "macos"))]
use std::ptr::NonNull;

use cherenkov::{
    BlendMode, Color, ColorStop, DisplayP3, Extend, FillRule, Interpolation, LinearGradient, Paint,
    RadialGradient, Rec2020, Sampling, Shadow, Srgb, SweepGradient, WorkingColor,
};
use filtrate_core::space::{SRGB_TO_P3, srgb_decode, transform as color_transform};
use kurbo::{
    Affine, BezPath, Cap, Ellipse, Join, Line, PathEl, RoundedRect, Shape as _, Stroke, Vec2,
};
#[cfg(target_os = "android")]
use ndk::hardware_buffer::{HardwareBuffer, HardwareBufferRef};
use num_traits::ToPrimitive;
#[cfg(target_os = "macos")]
use objc2_core_foundation::CFRetained;
#[cfg(target_os = "macos")]
use objc2_io_surface::IOSurfaceRef;
use thiserror::Error;

pub use kurbo::{Point, Rect, RoundedRectRadii};

const GLYPH_SUBPIXEL_STEPS_PER_DEVICE_PIXEL: f64 = 256.0;
const PATH_FLATTEN_TOLERANCE: f64 = 0.1;

/// Physical page extent used for unclipped transparency layers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageExtent {
    width: f64,
    height: f64,
}

impl PageExtent {
    /// Creates a finite, nonempty page extent.
    ///
    /// # Errors
    ///
    /// Returns [`SceneConfigurationError`] when either dimension is not finite
    /// and positive.
    pub fn new(width: f64, height: f64) -> Result<Self, SceneConfigurationError> {
        if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
            return Err(SceneConfigurationError { width, height });
        }
        Ok(Self { width, height })
    }

    /// Returns the logical/physical page width.
    #[must_use]
    pub const fn width(self) -> f64 {
        self.width
    }

    /// Returns the logical/physical page height.
    #[must_use]
    pub const fn height(self) -> f64 {
        self.height
    }

    pub(crate) const fn rect(self) -> Rect {
        Rect::new(0.0, 0.0, self.width, self.height)
    }

    pub(crate) fn pixel_size(self) -> (NonZeroU32, NonZeroU32) {
        let width = self.width.ceil();
        let height = self.height.ceil();
        assert!(
            width <= f64::from(u32::MAX) && height <= f64::from(u32::MAX),
            "Cherenkov filtered image exceeds native texture dimensions"
        );
        (
            NonZeroU32::new(
                width
                    .to_u32()
                    .expect("validated Cherenkov filtered-image width"),
            )
            .expect("validated Cherenkov filtered-image width"),
            NonZeroU32::new(
                height
                    .to_u32()
                    .expect("validated Cherenkov filtered-image height"),
            )
            .expect("validated Cherenkov filtered-image height"),
        )
    }
}

/// Invalid Cherenkov page configuration.
#[derive(Debug, Error)]
#[error("Cherenkov page extent must be finite and positive, received {width} by {height}")]
pub struct SceneConfigurationError {
    width: f64,
    height: f64,
}

/// Explicit, ABI-safe pixel format discriminant shared with the CXX bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PixelFormat {
    /// Premultiplied 8-bit RGBA.
    Rgba8 = 0,
    /// Unpremultiplied (straight-alpha) 8-bit RGBA.
    Rgba8Unpremultiplied = 1,
    /// Premultiplied 8-bit BGRA.
    Bgra8 = 2,
    /// Opaque 8-bit BGRX (alpha channel ignored and treated as opaque).
    Bgrx8 = 3,
    /// 10-bit RGB with 2-bit alpha (`Rgb10a2Unorm`).
    Rgb10 = 4,
    /// 10-bit RGB with separate or 2-bit alpha (`Rgb10a2Unorm`).
    Rgb10A8 = 5,
    /// Half-precision floating-point RGBA (`Rgba16Float`).
    Rgba16F = 6,
}

impl PixelFormat {
    /// Converts a fixed ABI discriminant to a [`PixelFormat`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Rgba8),
            1 => Some(Self::Rgba8Unpremultiplied),
            2 => Some(Self::Bgra8),
            3 => Some(Self::Bgrx8),
            4 => Some(Self::Rgb10),
            5 => Some(Self::Rgb10A8),
            6 => Some(Self::Rgba16F),
            _ => None,
        }
    }

    /// Returns the corresponding `wgpu::TextureFormat`.
    #[must_use]
    pub const fn wgpu_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Rgba8 | Self::Rgba8Unpremultiplied => wgpu::TextureFormat::Rgba8Unorm,
            Self::Bgra8 | Self::Bgrx8 => wgpu::TextureFormat::Bgra8Unorm,
            Self::Rgb10 | Self::Rgb10A8 => wgpu::TextureFormat::Rgb10a2Unorm,
            Self::Rgba16F => wgpu::TextureFormat::Rgba16Float,
        }
    }

    /// Returns the number of bytes per pixel in a single-plane native buffer.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> u64 {
        match self {
            Self::Rgba8
            | Self::Rgba8Unpremultiplied
            | Self::Bgra8
            | Self::Bgrx8
            | Self::Rgb10
            | Self::Rgb10A8 => 4,
            Self::Rgba16F => 8,
        }
    }

    /// Returns whether this pixel format carries wide-gamut or HDR precision.
    #[must_use]
    pub const fn is_hdr_or_wide(self) -> bool {
        matches!(self, Self::Rgb10 | Self::Rgb10A8 | Self::Rgba16F)
    }

    /// Returns whether the format ignores source alpha and forces opacity.
    #[must_use]
    pub const fn is_opaque(self) -> bool {
        matches!(self, Self::Bgrx8)
    }
}

/// Wide-gamut and HDR color space selector shared across the CXX bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum ColorSpace {
    /// Gamma-encoded sRGB.
    #[default]
    Srgb = 0,
    /// Linear-light sRGB.
    LinearSrgb = 1,
    /// Gamma-encoded Display P3.
    DisplayP3 = 2,
    /// Linear-light Display P3 (Cherenkov working space).
    LinearDisplayP3 = 3,
    /// Gamma-encoded Rec. 2020.
    Rec2020 = 4,
    /// Signed extended-range gamma-encoded sRGB.
    ExtendedSrgb = 5,
    /// Signed extended-range linear sRGB (scRGB).
    ExtendedLinearSrgb = 6,
}

impl ColorSpace {
    /// Converts a fixed ABI discriminant to a [`ColorSpace`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Srgb),
            1 => Some(Self::LinearSrgb),
            2 => Some(Self::DisplayP3),
            3 => Some(Self::LinearDisplayP3),
            4 => Some(Self::Rec2020),
            5 => Some(Self::ExtendedSrgb),
            6 => Some(Self::ExtendedLinearSrgb),
            _ => None,
        }
    }
}

/// Floating-point straight-alpha color with an explicit [`ColorSpace`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorF32 {
    /// Red component.
    pub r: f32,
    /// Green component.
    pub g: f32,
    /// Blue component.
    pub b: f32,
    /// Straight alpha component (`0.0..=1.0`).
    pub a: f32,
    /// Color space of `(r, g, b)`.
    pub space: ColorSpace,
}

impl ColorF32 {
    /// Creates an sRGB color from floating-point channels.
    #[must_use]
    pub const fn srgb(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self {
            r,
            g,
            b,
            a,
            space: ColorSpace::Srgb,
        }
    }

    /// Converts an 8-bit sRGB color into [`ColorF32`].
    #[must_use]
    pub fn from_rgba8(color: Rgba8) -> Self {
        Self::srgb(
            f32::from(color.red) / 255.0,
            f32::from(color.green) / 255.0,
            f32::from(color.blue) / 255.0,
            f32::from(color.alpha) / 255.0,
        )
    }

    /// Converts this color into Cherenkov's linear Display P3 working space
    /// without clamping extended-range values.
    #[must_use]
    pub fn to_working(self) -> WorkingColor {
        match self.space {
            ColorSpace::Srgb => Color::<Srgb>::new([self.r, self.g, self.b, self.a]).to_working(),
            ColorSpace::LinearSrgb => {
                Color::<cherenkov::LinearSrgb>::new([self.r, self.g, self.b, self.a]).to_working()
            }
            ColorSpace::DisplayP3 => {
                Color::<DisplayP3>::new([self.r, self.g, self.b, self.a]).to_working()
            }
            ColorSpace::LinearDisplayP3 => WorkingColor::new([self.r, self.g, self.b, self.a]),
            ColorSpace::Rec2020 => {
                Color::<Rec2020>::new([self.r, self.g, self.b, self.a]).to_working()
            }
            ColorSpace::ExtendedSrgb => {
                let linear = [
                    srgb_decode(self.r),
                    srgb_decode(self.g),
                    srgb_decode(self.b),
                ];
                let p3 = color_transform(&SRGB_TO_P3, linear);
                WorkingColor::new([p3[0], p3[1], p3[2], self.a])
            }
            ColorSpace::ExtendedLinearSrgb => {
                let p3 = color_transform(&SRGB_TO_P3, [self.r, self.g, self.b]);
                WorkingColor::new([p3[0], p3[1], p3[2], self.a])
            }
        }
    }

    #[must_use]
    fn multiply_alpha(self, factor: f32) -> Self {
        Self {
            a: (self.a * factor).clamp(0.0, 1.0),
            ..self
        }
    }
}

/// An sRGB color with unpremultiplied 8-bit components.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rgba8 {
    /// Red component.
    pub red: u8,
    /// Green component.
    pub green: u8,
    /// Blue component.
    pub blue: u8,
    /// Alpha component.
    pub alpha: u8,
}

impl Rgba8 {
    fn color_f32(self) -> ColorF32 {
        ColorF32::from_rgba8(self)
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "values are explicitly clamped to 0..=255 before rounding"
    )]
    fn from_srgb_f32(r: f32, g: f32, b: f32, a: f32) -> Self {
        let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        Self {
            red: to_u8(r),
            green: to_u8(g),
            blue: to_u8(b),
            alpha: to_u8(a),
        }
    }
}

/// WebCore-compatible affine transform components.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform2d {
    /// Horizontal scale.
    pub a: f64,
    /// Vertical shear.
    pub b: f64,
    /// Horizontal shear.
    pub c: f64,
    /// Vertical scale.
    pub d: f64,
    /// Horizontal translation.
    pub e: f64,
    /// Vertical translation.
    pub f: f64,
}

impl Transform2d {
    /// Identity transform.
    pub const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };

    const fn affine(self) -> Affine {
        Affine::new([self.a, self.b, self.c, self.d, self.e, self.f])
    }
}

/// Geometry for one `WebCore` gradient.
#[derive(Debug, Clone)]
pub enum GradientGeometry {
    /// Linear gradient between two points.
    Linear { start: Point, end: Point },
    /// Two-circle radial gradient.
    Radial {
        start_center: Point,
        end_center: Point,
        start_radius: f32,
        end_radius: f32,
        aspect_ratio: f32,
    },
    /// Full-turn conic gradient.
    Conic { center: Point, angle_radians: f32 },
}

/// One adaptively sampled gradient stop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradientStop {
    /// Normalized location in the gradient ramp.
    pub offset: f32,
    /// Extended sRGB components followed by alpha.
    pub components: [f32; 4],
}

/// Complete gradient data translated from `WebCore`.
#[derive(Debug, Clone)]
pub struct GradientDefinition {
    /// Gradient shape and coordinates.
    pub geometry: GradientGeometry,
    /// `WebCore` spread-method discriminant.
    pub spread_method: u8,
    /// Whether interpolation occurs in premultiplied alpha.
    pub alpha_premultiplied: bool,
    /// Adaptively sampled extended-sRGB color ramp.
    pub stops: Vec<GradientStop>,
}

/// One positioned glyph in a direct Phase B glyph run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PositionedGlyph {
    /// Glyph index in the registered font.
    pub glyph_id: u32,
    /// Horizontal glyph origin in user coordinates.
    pub x: f32,
    /// Vertical glyph origin in user coordinates.
    pub y: f32,
}

/// One font variation axis setting in a direct Phase B glyph run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VariationSetting {
    /// Four-byte OpenType axis tag packed as big-endian `u32`.
    pub tag: u32,
    /// Normalized variation coordinate in `-1.0..=1.0`.
    pub value: f32,
}

/// Complete native image metadata crossing the private WebCore bridge.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct NativeImageDescriptor {
    raw_handle: usize,
    width: NonZeroU32,
    height: NonZeroU32,
    format: PixelFormat,
    #[cfg(target_os = "linux")]
    dma_buf_layout: DmaBufLayout,
}

/// Single-plane DMA-BUF memory layout required by Vulkan explicit modifiers.
#[cfg(target_os = "linux")]
#[derive(Debug, Clone, Copy)]
pub struct DmaBufLayout {
    modifier: u64,
    stride: u64,
    offset: u64,
}

impl NativeImageDescriptor {
    /// Validates metadata received from the generated CXX bridge.
    ///
    /// # Panics
    ///
    /// Panics for a zero dimension or invalid DMA-BUF plane metadata.
    #[doc(hidden)]
    #[must_use]
    pub fn from_bridge(
        raw_handle: usize,
        width: u32,
        height: u32,
        pixel_format: PixelFormat,
        modifier: u64,
        stride: u64,
        offset: u64,
    ) -> Self {
        let width =
            NonZeroU32::new(width).expect("WebCore supplied a zero-width Cherenkov external image");
        let height = NonZeroU32::new(height)
            .expect("WebCore supplied a zero-height Cherenkov external image");
        #[cfg(target_os = "linux")]
        let dma_buf_layout = DmaBufLayout::new(modifier, stride, offset, width, pixel_format);
        #[cfg(not(target_os = "linux"))]
        let _ = (modifier, stride, offset);
        Self {
            raw_handle,
            width,
            height,
            format: pixel_format,
            #[cfg(target_os = "linux")]
            dma_buf_layout,
        }
    }

    pub(crate) const fn raw_handle(self) -> usize {
        self.raw_handle
    }

    pub(crate) const fn width(self) -> NonZeroU32 {
        self.width
    }

    pub(crate) const fn height(self) -> NonZeroU32 {
        self.height
    }

    pub(crate) const fn format(self) -> PixelFormat {
        self.format
    }

    #[cfg(target_os = "linux")]
    pub(crate) const fn dma_buf_layout(self) -> DmaBufLayout {
        self.dma_buf_layout
    }
}

#[cfg(target_os = "linux")]
impl DmaBufLayout {
    fn new(
        modifier: u64,
        stride: u64,
        offset: u64,
        width: NonZeroU32,
        format: PixelFormat,
    ) -> Self {
        let minimum_stride = u64::from(width.get())
            .checked_mul(format.bytes_per_pixel())
            .expect("Monel DMA-BUF minimum stride overflowed");
        assert!(
            stride >= minimum_stride,
            "WebCore supplied a DMA-BUF stride smaller than one image row"
        );
        Self {
            modifier,
            stride,
            offset,
        }
    }

    pub(crate) const fn modifier(self) -> u64 {
        self.modifier
    }

    pub(crate) const fn stride(self) -> u64 {
        self.stride
    }

    pub(crate) const fn offset(self) -> u64 {
        self.offset
    }
}

/// Retained platform-native image storage for one Cherenkov submission.
#[derive(Clone)]
pub struct ExternalImageHandle {
    #[cfg(target_os = "android")]
    buffer: HardwareBufferRef,
    #[cfg(target_os = "linux")]
    descriptor: Arc<OwnedFd>,
    #[cfg(target_os = "linux")]
    layout: DmaBufLayout,
    #[cfg(target_os = "macos")]
    surface: CFRetained<IOSurfaceRef>,
    #[cfg(target_os = "windows")]
    handle: Arc<OwnedHandle>,
}

// SAFETY: On macOS, `IOSurfaceRef` is a thread-safe CoreFoundation reference-counted
// kernel surface handle; all other targets use `Arc<OwnedFd>` / `Arc<OwnedHandle>` /
// `HardwareBufferRef` which are already thread-safe handles.
unsafe impl Send for ExternalImageHandle {}
unsafe impl Sync for ExternalImageHandle {}

impl ExternalImageHandle {
    fn retain(image: NativeImageDescriptor) -> Self {
        let raw = image.raw_handle;
        #[cfg(target_os = "android")]
        {
            let pointer = NonNull::new(raw as *mut _)
                .expect("WebCore supplied a null Cherenkov AHardwareBuffer");
            let borrowed = unsafe { HardwareBuffer::from_ptr(pointer) };
            Self {
                buffer: borrowed.acquire(),
            }
        }
        #[cfg(target_os = "linux")]
        {
            let descriptor = i32::try_from(raw)
                .expect("WebCore supplied a Cherenkov DMA-BUF descriptor outside the fd range");
            assert!(
                descriptor >= 0,
                "WebCore supplied a negative Cherenkov DMA-BUF descriptor"
            );
            let borrowed = unsafe { BorrowedFd::borrow_raw(descriptor) };
            Self {
                descriptor: Arc::new(
                    borrowed
                        .try_clone_to_owned()
                        .expect("Monel failed to retain the Cherenkov DMA-BUF descriptor"),
                ),
                layout: image.dma_buf_layout,
            }
        }
        #[cfg(target_os = "macos")]
        {
            let surface = NonNull::new(raw as *mut IOSurfaceRef)
                .expect("WebCore supplied a null Cherenkov IOSurface");
            Self {
                surface: unsafe { CFRetained::retain(surface) },
            }
        }
        #[cfg(target_os = "windows")]
        {
            let handle = raw as *mut std::ffi::c_void;
            assert!(
                !handle.is_null(),
                "WebCore supplied a null Cherenkov D3D12 handle"
            );
            let borrowed = unsafe { BorrowedHandle::borrow_raw(handle) };
            Self {
                handle: Arc::new(
                    borrowed
                        .try_clone_to_owned()
                        .expect("Monel failed to retain the Cherenkov D3D12 shared handle"),
                ),
            }
        }
    }

    /// Returns the retained `AHardwareBuffer`.
    #[cfg(target_os = "android")]
    #[must_use]
    pub fn hardware_buffer(&self) -> &HardwareBuffer {
        &self.buffer
    }

    /// Returns the retained DMA-BUF descriptor.
    #[cfg(target_os = "linux")]
    #[must_use]
    pub fn descriptor(&self) -> BorrowedFd<'_> {
        self.descriptor.as_fd()
    }

    /// Returns the validated single-plane DMA-BUF layout.
    #[cfg(target_os = "linux")]
    pub(crate) const fn dma_buf_layout(&self) -> DmaBufLayout {
        self.layout
    }

    /// Returns the retained `IOSurface` pointer.
    #[cfg(target_os = "macos")]
    pub(crate) fn surface(&self) -> NonNull<IOSurfaceRef> {
        CFRetained::as_ptr(&self.surface)
    }

    /// Returns the kernel `IOSurfaceID` for exact dependency checks.
    #[cfg(target_os = "macos")]
    pub(crate) fn iosurface_id(&self) -> u32 {
        self.surface.id()
    }

    /// Returns a stable `(raw_pointer, surface_id)` cache key for platforms
    /// with kernel-unique surface identifiers.
    #[must_use]
    #[cfg_attr(not(target_os = "macos"), allow(clippy::unused_self))]
    #[cfg_attr(target_os = "macos", allow(clippy::unnecessary_wraps))]
    pub(crate) fn cache_key(&self) -> Option<(usize, u32)> {
        #[cfg(target_os = "macos")]
        {
            Some((
                CFRetained::as_ptr(&self.surface).as_ptr() as usize,
                self.surface.id(),
            ))
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    }

    /// Returns the retained `D3D12` shared handle.
    #[cfg(target_os = "windows")]
    #[must_use]
    pub fn shared_handle(&self) -> BorrowedHandle<'_> {
        self.handle.as_handle()
    }
}

/// One GPU-resident external image referenced by a Cherenkov submission.
#[derive(Clone)]
pub(crate) struct ExternalImage {
    pub(crate) native_handle: ExternalImageHandle,
    pub(crate) width: NonZeroU32,
    pub(crate) height: NonZeroU32,
    pub(crate) format: PixelFormat,
}

/// One retained native image used as an SVG `FEImage` graph source.
#[derive(Clone)]
pub struct FilterImageSource {
    native_handle: ExternalImageHandle,
    width: NonZeroU32,
    height: NonZeroU32,
    format: PixelFormat,
}

impl FilterImageSource {
    /// Retains a platform image handle for the graph submission lifetime.
    #[must_use]
    pub fn from_native_image(image: NativeImageDescriptor) -> Self {
        Self {
            native_handle: ExternalImageHandle::retain(image),
            width: image.width,
            height: image.height,
            format: image.format,
        }
    }

    pub(crate) const fn native_handle(&self) -> &ExternalImageHandle {
        &self.native_handle
    }

    pub(crate) const fn size(&self) -> (NonZeroU32, NonZeroU32) {
        (self.width, self.height)
    }

    pub(crate) const fn format(&self) -> PixelFormat {
        self.format
    }
}

/// Geometry and compositing state for one external image draw.
#[derive(Debug, Clone, Copy)]
pub struct ExternalImageDraw {
    /// Logical destination rectangle.
    pub destination: Rect,
    /// Physical image coordinates mapped into logical destination space.
    pub image_transform: Transform2d,
    /// `WebCore` interpolation-quality discriminant.
    pub interpolation_quality: u8,
    /// `WebCore` composite-operator discriminant.
    pub composite_operator: u8,
    /// `WebCore` blend-mode discriminant.
    pub blend_mode: u8,
}

/// Geometry and compositing state for one persistent Cherenkov cached-image draw.
#[derive(Debug, Clone, Copy)]
pub struct CachedImageDraw {
    /// Stable monotonic image key registered with [`crate::runtime::RenderRuntime`].
    pub image_id: u64,
    /// Logical destination rectangle.
    pub destination: Rect,
    /// Physical image coordinates mapped into logical destination space.
    pub image_transform: Transform2d,
    /// `WebCore` interpolation-quality discriminant.
    pub interpolation_quality: u8,
    /// `WebCore` composite-operator discriminant.
    pub composite_operator: u8,
    /// `WebCore` blend-mode discriminant.
    pub blend_mode: u8,
    /// Whether the underlying cached image is fully opaque.
    pub is_opaque: bool,
}

/// Geometry and compositing state for one repeated external image pattern draw.
#[derive(Debug, Clone, Copy)]
pub struct ExternalImagePattern {
    /// Logical destination rectangle.
    pub destination: Rect,
    /// Source tile rectangle in physical source pixels.
    pub tile: Rect,
    /// Pattern-space transform.
    pub pattern_transform: Transform2d,
    /// Pattern phase origin.
    pub phase: Point,
    /// Horizontal and vertical tile spacing.
    pub spacing: (f64, f64),
    /// `WebCore` interpolation-quality discriminant.
    pub interpolation_quality: u8,
    /// `WebCore` composite-operator discriminant.
    pub composite_operator: u8,
    /// `WebCore` blend-mode discriminant.
    pub blend_mode: u8,
}

/// Configuration for a graphics-state external-image pattern brush.
#[derive(Debug, Clone, Copy)]
pub struct ExternalPatternBrush {
    /// Image-to-user transform.
    pub pattern_transform: Transform2d,
    /// Whether the pattern repeats horizontally.
    pub repeat_x: bool,
    /// Whether the pattern repeats vertically.
    pub repeat_y: bool,
    /// `WebCore` interpolation-quality discriminant.
    pub interpolation_quality: u8,
}

/// Image sampling quality for retained external layer slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InterpolationQuality {
    /// Nearest-neighbor texel sampling (`WebCore` quality `1`).
    Nearest,
    /// Bilinear filtering (`WebCore` quality `2`).
    #[default]
    Linear,
    /// High-quality bicubic filtering (`WebCore` quality `4`).
    Cubic,
}

impl InterpolationQuality {
    /// Converts into `WebCore` interpolation quality discriminant (`1`, `2`, or `4`).
    #[must_use]
    pub const fn to_webcore(self) -> u8 {
        match self {
            Self::Nearest => 1,
            Self::Linear => 2,
            Self::Cubic => 4,
        }
    }
}

/// Easing curve between consecutive keyframes of a compositor-accelerated animation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RetainedTimingFunction {
    /// Linear interpolation (`t -> t`).
    Linear,
    /// CSS `cubic-bezier(x1, y1, x2, y2)` with `x1, x2 in 0.0..=1.0`.
    CubicBezier {
        /// First control point X (`0.0..=1.0`).
        x1: f64,
        /// First control point Y.
        y1: f64,
        /// Second control point X (`0.0..=1.0`).
        x2: f64,
        /// Second control point Y.
        y2: f64,
    },
}

impl RetainedTimingFunction {
    /// Evaluates the easing curve for normalized input progress `t in 0.0..=1.0`.
    #[must_use]
    pub fn sample(self, t: f64) -> f64 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Self::Linear => t,
            Self::CubicBezier { x1, y1, x2, y2 } => {
                if t <= 0.0 {
                    return 0.0;
                }
                if t >= 1.0 {
                    return 1.0;
                }
                // Solve B_x(u) = t via Newton-Raphson with bisection fallback.
                let cx = 3.0 * x1;
                let bx = 3.0 * (x2 - x1) - cx;
                let ax = 1.0 - cx - bx;
                let cy = 3.0 * y1;
                let by = 3.0 * (y2 - y1) - cy;
                let ay = 1.0 - cy - by;

                let eval_x = |u: f64| ((ax * u + bx) * u + cx) * u;
                let eval_y = |u: f64| ((ay * u + by) * u + cy) * u;
                let deriv_x = |u: f64| (3.0 * ax * u + 2.0 * bx) * u + cx;

                let mut u = t;
                let mut converged = false;
                for _ in 0..8 {
                    let err = eval_x(u) - t;
                    if err.abs() < 1e-6 {
                        converged = true;
                        break;
                    }
                    let d = deriv_x(u);
                    if d.abs() < 1e-6 {
                        break;
                    }
                    u = (u - err / d).clamp(0.0, 1.0);
                }
                if !converged {
                    let mut lo = 0.0_f64;
                    let mut hi = 1.0_f64;
                    u = t;
                    for _ in 0..20 {
                        let x = eval_x(u);
                        if (x - t).abs() < 1e-6 {
                            break;
                        }
                        if x < t {
                            lo = u;
                        } else {
                            hi = u;
                        }
                        u = f64::midpoint(lo, hi);
                    }
                }
                eval_y(u)
            }
        }
    }
}

/// Animated property value stored at one keyframe.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RetainedAnimationValue {
    /// Layer opacity in `0.0..=1.0`.
    Opacity(f32),
    /// Decomposed 2D transform (`translate(tx, ty) rotate(rotate_rad) scale(sx, sy)`).
    Transform {
        /// Horizontal translation in logical CSS pixels.
        tx: f64,
        /// Vertical translation in logical CSS pixels.
        ty: f64,
        /// Rotation angle in radians.
        rotate_rad: f64,
        /// Horizontal scale factor.
        sx: f64,
        /// Vertical scale factor.
        sy: f64,
    },
}

/// Single keyframe in a [`RetainedLayerAnimation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RetainedAnimationKeyframe {
    /// Normalized offset in `0.0..=1.0`.
    pub offset: f64,
    /// Value at `offset`.
    pub value: RetainedAnimationValue,
    /// Easing curve to the next keyframe.
    pub timing: RetainedTimingFunction,
}

/// Playback direction for a [`RetainedLayerAnimation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetainedAnimationDirection {
    /// Forwards (`0 -> 1`).
    Normal,
    /// Backwards (`1 -> 0`).
    Reverse,
    /// Alternates forwards/backwards starting forwards.
    Alternate,
    /// Alternates backwards/forwards starting backwards.
    AlternateReverse,
}

/// Fill mode outside the active interval for a [`RetainedLayerAnimation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetainedAnimationFillMode {
    /// No effect outside active interval.
    None,
    /// Retains final keyframe after completion.
    Forwards,
    /// Applies initial keyframe during pre-start delay.
    Backwards,
    /// Applies both `Backwards` and `Forwards`.
    Both,
}

/// Compositor-accelerated CSS `transform` or `opacity` animation executed on
/// Process 1's native display-link cadence.
#[derive(Debug, Clone, PartialEq)]
pub struct RetainedLayerAnimation {
    /// Duration of one iteration in seconds (`> 0.0`).
    pub duration_s: f64,
    /// Elapsed active time at commit in seconds (negative during delay).
    pub elapsed_s: f64,
    /// Iteration count (`> 0.0`, or `-1.0` for infinite).
    pub iteration_count: f64,
    /// Playback direction.
    pub direction: RetainedAnimationDirection,
    /// Fill mode outside the active interval.
    pub fill_mode: RetainedAnimationFillMode,
    /// Whether the animation is paused at `elapsed_s`.
    pub paused: bool,
    /// Sorted keyframes (`len >= 2`).
    pub keyframes: Vec<RetainedAnimationKeyframe>,
}

impl RetainedLayerAnimation {
    /// Evaluates this animation at `delta_s` seconds after commit.
    ///
    /// Returns `(sampled_value, still_running)` where `still_running` is `true`
    /// while the compositor must continue requesting vsync redraws.
    #[must_use]
    pub fn evaluate(&self, delta_s: f64) -> (Option<RetainedAnimationValue>, bool) {
        if self.keyframes.len() < 2 || !self.duration_s.is_finite() || self.duration_s <= 0.0 {
            return (None, false);
        }
        let elapsed = if self.paused {
            self.elapsed_s
        } else {
            self.elapsed_s + delta_s.max(0.0)
        };
        let infinite = self.iteration_count < 0.0;
        let total_duration = if infinite {
            f64::INFINITY
        } else {
            self.duration_s * self.iteration_count
        };

        let (raw_progress, iteration_idx, still_running) = if elapsed < 0.0 {
            let fills_back = matches!(
                self.fill_mode,
                RetainedAnimationFillMode::Backwards | RetainedAnimationFillMode::Both
            );
            if !fills_back {
                return (None, !self.paused);
            }
            (0.0, 0_u64, !self.paused)
        } else if !infinite && elapsed >= total_duration {
            let fills_fwd = matches!(
                self.fill_mode,
                RetainedAnimationFillMode::Forwards | RetainedAnimationFillMode::Both
            );
            if !fills_fwd {
                return (None, false);
            }
            let whole = self.iteration_count.floor();
            let frac = self.iteration_count - whole;
            if frac <= 1e-9 && whole >= 1.0 {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let last_iter = (whole as u64).saturating_sub(1);
                (1.0, last_iter, false)
            } else {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let last_iter = whole.max(0.0) as u64;
                (frac.clamp(0.0, 1.0), last_iter, false)
            }
        } else {
            let scaled = elapsed / self.duration_s;
            let iter_floor = scaled.floor().max(0.0);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let iter_idx = iter_floor as u64;
            (
                (scaled - iter_floor).clamp(0.0, 1.0),
                iter_idx,
                !self.paused,
            )
        };

        let reversed = match self.direction {
            RetainedAnimationDirection::Normal => false,
            RetainedAnimationDirection::Reverse => true,
            RetainedAnimationDirection::Alternate => (iteration_idx % 2) == 1,
            RetainedAnimationDirection::AlternateReverse => (iteration_idx % 2) == 0,
        };
        let directed_progress = if reversed {
            1.0 - raw_progress
        } else {
            raw_progress
        };

        let value = sample_keyframes(&self.keyframes, directed_progress);
        (Some(value), still_running)
    }
}

fn sample_keyframes(
    keyframes: &[RetainedAnimationKeyframe],
    progress: f64,
) -> RetainedAnimationValue {
    let p = progress.clamp(0.0, 1.0);
    if p <= keyframes[0].offset {
        return keyframes[0].value;
    }
    let last = keyframes.len() - 1;
    if p >= keyframes[last].offset {
        return keyframes[last].value;
    }
    let mut idx = 0usize;
    while idx + 1 < last && keyframes[idx + 1].offset <= p {
        idx += 1;
    }
    let k0 = &keyframes[idx];
    let k1 = &keyframes[idx + 1];
    let span = k1.offset - k0.offset;
    let local_t = if span <= 1e-12 {
        1.0
    } else {
        k0.timing.sample((p - k0.offset) / span)
    };
    match (k0.value, k1.value) {
        (RetainedAnimationValue::Opacity(a), RetainedAnimationValue::Opacity(b)) => {
            #[allow(clippy::cast_possible_truncation)]
            let v = (f64::from(a) + (f64::from(b) - f64::from(a)) * local_t).clamp(0.0, 1.0) as f32;
            RetainedAnimationValue::Opacity(v)
        }
        (
            RetainedAnimationValue::Transform {
                tx: tx0,
                ty: ty0,
                rotate_rad: r0,
                sx: sx0,
                sy: sy0,
            },
            RetainedAnimationValue::Transform {
                tx: tx1,
                ty: ty1,
                rotate_rad: r1,
                sx: sx1,
                sy: sy1,
            },
        ) => {
            let mut dr = r1 - r0;
            if dr > std::f64::consts::PI {
                dr -= std::f64::consts::TAU;
            } else if dr < -std::f64::consts::PI {
                dr += std::f64::consts::TAU;
            }
            RetainedAnimationValue::Transform {
                tx: tx0 + (tx1 - tx0) * local_t,
                ty: ty0 + (ty1 - ty0) * local_t,
                rotate_rad: r0 + dr * local_t,
                sx: sx0 + (sx1 - sx0) * local_t,
                sy: sy0 + (sy1 - sy0) * local_t,
            }
        }
        _ => k0.value,
    }
}

/// Geometry, clipping, transform, opacity, and filter properties for one
/// retained compositor layer inside Process 1 Cherenkov.
#[derive(Debug, Clone)]
pub struct RetainedLayerProps {
    /// Layer bounds in parent local logical coordinates.
    pub bounds: Rect,
    /// Normalized anchor point `[x, y]` in `0.0..=1.0` relative to `bounds`.
    pub anchor_point: [f64; 2],
    /// Local 2D affine transform applied around `anchor_point`.
    pub transform: Transform2d,
    /// Scroll offset `[x, y]` subtracted from children coordinates.
    pub scroll_offset: [f64; 2],
    /// Layer opacity in `0.0..=1.0`.
    pub opacity: f32,
    /// `WebCore` CSS blend-mode discriminant (`1` = Normal, `2` = Multiply, ...).
    pub blend_mode: u8,
    /// Whether descendants and content clip to `bounds`.
    pub masks_to_bounds: bool,
    /// Optional rounded-rectangle clip in layer local coordinates.
    pub rounded_clip: Option<(Rect, RoundedRectRadii)>,
    /// Optional foreground Gaussian blur sigma in logical pixels.
    pub blur_sigma: Option<f32>,
    /// Optional backdrop Gaussian blur sigma in logical pixels.
    pub backdrop_blur_sigma: Option<f32>,
    /// Stacking order relative to sibling layers.
    pub z_order: i32,
    /// Active compositor-accelerated CSS `transform` and `opacity` animations.
    pub animations: Vec<RetainedLayerAnimation>,
}

impl RetainedLayerProps {
    /// Evaluates active animations at `delta_s` seconds since commit, returning
    /// `(effective_transform, effective_opacity, any_running)`.
    #[must_use]
    pub fn evaluate_animations(&self, delta_s: f64) -> (Transform2d, f32, bool) {
        let mut transform = self.transform;
        let mut opacity = if self.opacity.is_finite() {
            self.opacity.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let mut any_running = false;
        for anim in &self.animations {
            let (sampled, running) = anim.evaluate(delta_s);
            if running {
                any_running = true;
            }
            if let Some(value) = sampled {
                match value {
                    RetainedAnimationValue::Opacity(v) => {
                        opacity = v.clamp(0.0, 1.0);
                    }
                    RetainedAnimationValue::Transform {
                        tx,
                        ty,
                        rotate_rad,
                        sx,
                        sy,
                    } => {
                        let (sin_r, cos_r) = rotate_rad.sin_cos();
                        transform = Transform2d {
                            a: cos_r * sx,
                            b: sin_r * sx,
                            c: -sin_r * sy,
                            d: cos_r * sy,
                            e: tx,
                            f: ty,
                        };
                    }
                }
            }
        }
        (transform, opacity, any_running)
    }
}

impl Default for RetainedLayerProps {
    fn default() -> Self {
        Self {
            bounds: Rect::ZERO,
            anchor_point: [0.5, 0.5],
            transform: Transform2d::IDENTITY,
            scroll_offset: [0.0, 0.0],
            opacity: 1.0,
            blend_mode: 1,
            masks_to_bounds: false,
            rounded_clip: None,
            blur_sigma: None,
            backdrop_blur_sigma: None,
            z_order: 0,
            animations: Vec::new(),
        }
    }
}

/// Content backing one retained compositor layer.
#[derive(Debug, Clone)]
pub enum RetainedLayerContent {
    /// Container layer without its own raster content.
    None,
    /// Pre-translated vector/picture submission rasterized lazily into a cached
    /// GPU `PageTexture` only when `content_dirty` is true.
    Picture {
        /// Compiled Cherenkov scene submission in layer-local coordinates.
        submission: Arc<SceneSubmission>,
        /// Logical content extent `[width, height]` in CSS pixels.
        content_size: [u32; 2],
    },
    /// Zero-copy reference to an existing GPU slot (video, 2D canvas, 3D, or cached image).
    ExternalSlot {
        /// Resident image slot identifier in `RenderRuntime`'s cache.
        image_id: u64,
        /// Source texture extent `[width, height]` in physical pixels.
        src_size: [u32; 2],
        /// Sampling quality used when scaling into the layer bounds.
        sampling: InterpolationQuality,
    },
}

/// Atomic retained layer-tree mutation delivered inside [`RetainedLayerCommit`].
#[derive(Debug, Clone)]
pub enum RetainedLayerOp {
    /// Creates a retained layer node with initial properties.
    Create {
        /// Unique layer identifier.
        layer_id: u64,
        /// Optional parent layer identifier.
        parent_id: Option<u64>,
        /// Initial layer properties.
        properties: RetainedLayerProps,
    },
    /// Replaces the ordered child list of `parent_id`.
    SetChildren {
        /// Parent layer identifier.
        parent_id: u64,
        /// Ordered child layer identifiers.
        children: Vec<u64>,
    },
    /// Updates layer properties without invalidating cached rasterized content.
    UpdateProperties {
        /// Target layer identifier.
        layer_id: u64,
        /// Replacement layer properties.
        properties: RetainedLayerProps,
    },
    /// Updates layer content and marks `Picture` content dirty for lazy rasterization.
    UpdateContent {
        /// Target layer identifier.
        layer_id: u64,
        /// Replacement content backing.
        content: RetainedLayerContent,
    },
    /// Destroys a retained layer node and releases its cached GPU texture.
    Destroy {
        /// Layer identifier to remove.
        layer_id: u64,
    },
}

/// One atomic retained layer-tree commit delivered to [`crate::runtime::RenderRuntime`].
#[derive(Debug, Clone)]
pub struct RetainedLayerCommit {
    /// Logical viewport width in CSS pixels.
    pub viewport_width: u32,
    /// Logical viewport height in CSS pixels.
    pub viewport_height: u32,
    /// Device scale factor.
    pub scale: f32,
    /// Ordered root layer identifiers.
    pub root_layers: Vec<u64>,
    /// Ordered mutations applied atomically before presentation.
    pub mutations: Vec<RetainedLayerOp>,
}

/// Stroke cap semantics shared with `WebCore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrokeCap {
    /// Flat end at the final path coordinate.
    Butt,
    /// Square end extending by half the stroke width.
    Square,
    /// Circular end.
    Round,
}

impl StrokeCap {
    const fn kurbo(self) -> Cap {
        match self {
            Self::Butt => Cap::Butt,
            Self::Square => Cap::Square,
            Self::Round => Cap::Round,
        }
    }
}

/// Stroke join semantics shared with `WebCore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrokeJoin {
    /// Beveled corner.
    Bevel,
    /// Mitered corner.
    Miter,
    /// Rounded corner.
    Round,
}

impl StrokeJoin {
    const fn kurbo(self) -> Join {
        match self {
            Self::Bevel => Join::Bevel,
            Self::Miter => Join::Miter,
            Self::Round => Join::Round,
        }
    }
}

/// A topologically ordered GPU filter graph.
///
/// Texture index zero is always the rendered source. Node `n` produces texture
/// index `n + 1`, so every input index necessarily names an earlier value.
#[derive(Clone)]
pub struct ImageFilterGraph {
    /// Topologically ordered operation nodes.
    pub nodes: Vec<ImageFilterNode>,
    /// Texture index drawn as the graph result.
    pub output: usize,
}

impl ImageFilterGraph {
    fn linear(operations: Vec<ImageFilterOperation>, bounds: Rect) -> Self {
        assert!(
            !operations.is_empty(),
            "WebCore supplied an empty Cherenkov image-filter graph"
        );
        let nodes = operations
            .into_iter()
            .enumerate()
            .map(|(index, operation)| ImageFilterNode {
                inputs: vec![index],
                operation,
                bounds,
            })
            .collect::<Vec<_>>();
        Self {
            output: nodes.len(),
            nodes,
        }
    }

    pub(crate) fn validate(&self) {
        assert!(
            !self.nodes.is_empty(),
            "WebCore supplied an empty Cherenkov image-filter graph"
        );
        for (node_index, node) in self.nodes.iter().enumerate() {
            node.validate(node_index + 1);
        }
        assert!(
            self.output > 0 && self.output <= self.nodes.len(),
            "WebCore supplied an invalid Cherenkov image-filter graph output"
        );
    }

    fn translate_spatial_origin(&mut self, origin: (f64, f64)) {
        for node in &mut self.nodes {
            node.bounds = Rect::new(
                node.bounds.x0 - origin.0,
                node.bounds.y0 - origin.1,
                node.bounds.x1 - origin.0,
                node.bounds.y1 - origin.1,
            );
            node.operation.translate_spatial_origin(origin);
        }
    }
}

/// One operation and its typed graph edges.
#[derive(Clone)]
pub struct ImageFilterNode {
    /// Indices of source or previously produced textures.
    pub inputs: Vec<usize>,
    /// Operation producing this node's texture.
    pub operation: ImageFilterOperation,
    /// Absolute physical pixel bounds of this node's result.
    pub bounds: Rect,
}

impl ImageFilterNode {
    fn validate(&self, output: usize) {
        assert_eq!(
            self.inputs.len(),
            self.operation.input_count(),
            "WebCore supplied the wrong Cherenkov filter input count"
        );
        assert!(
            self.inputs.iter().all(|input| *input < output),
            "WebCore supplied a cyclic or forward Cherenkov filter edge"
        );
        assert!(
            self.bounds.x0.is_finite()
                && self.bounds.y0.is_finite()
                && self.bounds.x1.is_finite()
                && self.bounds.y1.is_finite()
                && self.bounds.width() >= 0.0
                && self.bounds.height() >= 0.0,
            "WebCore supplied invalid Cherenkov filter bounds"
        );
        self.operation.validate();
    }
}

/// One typed operation in a GPU image-filter pipeline.
#[derive(Clone)]
pub enum ImageFilterOperation {
    /// Converts the input to a black image carrying only its alpha channel.
    SourceAlpha,
    /// Produces a constant premultiplied color over the filter region.
    Flood {
        /// Unpremultiplied flood color.
        color: Rgba8,
        /// Additional flood opacity.
        opacity: f32,
    },
    /// Translates the input with transparent pixels outside its extent.
    Offset {
        /// Horizontal offset in logical pixels.
        x: f32,
        /// Vertical offset in logical pixels.
        y: f32,
    },
    /// Blends the first input over the second with a `WebCore` blend mode.
    Blend {
        /// `WebCore::BlendMode` discriminant.
        mode: u8,
    },
    /// Composites the first input with the second using SVG semantics.
    Composite {
        /// `WebCore::CompositeOperationType` discriminant.
        operator: u8,
        /// Arithmetic coefficients, used only by operator six.
        coefficients: [f32; 4],
    },
    /// Erodes or dilates every premultiplied channel in a rectangular radius.
    Morphology {
        /// `WebCore::MorphologyOperatorType` discriminant.
        operator: u8,
        /// Horizontal radius in logical pixels.
        radius_x: f32,
        /// Vertical radius in logical pixels.
        radius_y: f32,
    },
    /// Samples the first input at offsets read from the second input.
    DisplacementMap {
        /// SVG channel selector for horizontal displacement.
        x_channel: u8,
        /// SVG channel selector for vertical displacement.
        y_channel: u8,
        /// Resolved horizontal displacement scale in logical pixels.
        scale_x: f32,
        /// Resolved vertical displacement scale in logical pixels.
        scale_y: f32,
    },
    /// Applies an SVG convolution kernel in resolved filter coordinates.
    ConvolveMatrix {
        /// Kernel width and height.
        kernel_size: [u32; 2],
        /// Row-major kernel coefficients.
        kernel: Vec<f32>,
        /// Normalizing divisor.
        divisor: f32,
        /// Bias added to every computed channel.
        bias: f32,
        /// Kernel target coordinate.
        target: [u32; 2],
        /// `WebCore::EdgeModeType` discriminant.
        edge_mode: u8,
        /// Resolved spacing between kernel samples.
        unit_length: [f32; 2],
        /// Whether alpha passes through unchanged.
        preserve_alpha: bool,
    },
    /// Repeats an input primitive over the output filter region.
    Tile {
        /// Absolute logical tile rectangle.
        tile_rect: Rect,
    },
    /// Generates SVG turbulence or fractal noise directly on the GPU.
    Turbulence {
        /// `WebCore::TurbulenceType` discriminant.
        turbulence_type: u8,
        /// Base frequencies in filter coordinates.
        base_frequency: [f32; 2],
        /// Number of summed noise octaves.
        num_octaves: u32,
        /// SVG seed before WebCore-compatible integer conversion.
        seed: f32,
        /// Whether opposite primitive-subregion edges stitch seamlessly.
        stitch_tiles: bool,
        /// Rounded primitive-subregion extent used for stitching.
        tile_size: [f32; 2],
        /// Physical-to-filter coordinate scale.
        filter_scale: [f32; 2],
    },
    /// Lights the input alpha height field with an SVG light source.
    Lighting {
        /// Whether this is specular rather than diffuse lighting.
        specular: bool,
        /// `WebCore::LightType` discriminant.
        light_type: u8,
        /// Resolved sRGB lighting color.
        lighting_color: Rgba8,
        /// Height represented by fully opaque input alpha.
        surface_scale: f32,
        /// Diffuse or specular reflection constant.
        constant: f32,
        /// Specular reflection exponent.
        specular_exponent: f32,
        /// Distant angles or absolute point/spot position.
        light_position: [f32; 3],
        /// Normalized spot direction.
        light_direction: [f32; 3],
        /// Spot-light intensity exponent.
        light_specular_exponent: f32,
        /// Spot-light limiting cone angle.
        limiting_cone_angle: f32,
    },
    /// Draws an external SVG `FEImage` resource into the filter graph.
    Image {
        /// Retained GPU-importable source image.
        source: FilterImageSource,
        /// Physical source crop.
        source_rect: Rect,
        /// Logical destination rectangle.
        destination_rect: Rect,
    },
    /// An anisotropic Gaussian blur with `WebCore` edge semantics.
    GaussianBlur {
        /// Horizontal standard deviation in logical pixels.
        sigma_x: f32,
        /// Vertical standard deviation in logical pixels.
        sigma_y: f32,
        /// `WebCore` `EdgeModeType` discriminant.
        edge_mode: u8,
    },
    /// A blurred, colored alpha silhouette composited below its input.
    DropShadow {
        /// Horizontal standard deviation in logical pixels.
        sigma_x: f32,
        /// Vertical standard deviation in logical pixels.
        sigma_y: f32,
        /// Horizontal shadow offset in logical pixels.
        offset_x: f32,
        /// Vertical shadow offset in logical pixels.
        offset_y: f32,
        /// Unpremultiplied shadow color.
        color: Rgba8,
        /// Additional shadow opacity.
        opacity: f32,
    },
    /// A 4 by 5 unpremultiplied RGBA color matrix.
    ColorMatrix {
        /// Row-major matrix values, including one bias value per output row.
        values: [f32; 20],
    },
    /// Four exact 8-bit channel lookup tables in RGBA order.
    ComponentTransfer {
        /// Concatenated red, green, blue, and alpha lookup tables.
        values: Box<[u8; 1024]>,
    },
}

impl ImageFilterOperation {
    const fn requires_extended_source_capture(&self) -> bool {
        matches!(
            self,
            Self::GaussianBlur { .. }
                | Self::DropShadow { .. }
                | Self::Offset { .. }
                | Self::Morphology { .. }
                | Self::DisplacementMap { .. }
                | Self::ConvolveMatrix { .. }
                | Self::Tile { .. }
                | Self::Lighting { .. }
        )
    }

    fn translate_spatial_origin(&mut self, origin: (f64, f64)) {
        match self {
            Self::Tile { tile_rect } => {
                *tile_rect = Rect::new(
                    tile_rect.x0 - origin.0,
                    tile_rect.y0 - origin.1,
                    tile_rect.x1 - origin.0,
                    tile_rect.y1 - origin.1,
                );
            }
            Self::Lighting { light_position, .. } => {
                light_position[0] -= origin
                    .0
                    .to_f32()
                    .expect("Cherenkov filter origin exceeds f32 precision");
                light_position[1] -= origin
                    .1
                    .to_f32()
                    .expect("Cherenkov filter origin exceeds f32 precision");
            }
            Self::Image {
                destination_rect, ..
            } => {
                *destination_rect = Rect::new(
                    destination_rect.x0 - origin.0,
                    destination_rect.y0 - origin.1,
                    destination_rect.x1 - origin.0,
                    destination_rect.y1 - origin.1,
                );
            }
            _ => {}
        }
    }

    fn required_input_bounds(&self, output: Rect) -> Rect {
        match self {
            Self::GaussianBlur {
                sigma_x, sigma_y, ..
            } => output.inflate(
                f64::from((sigma_x * 2.5).ceil()),
                f64::from((sigma_y * 2.5).ceil()),
            ),
            Self::DropShadow {
                sigma_x,
                sigma_y,
                offset_x,
                offset_y,
                ..
            } => {
                let radius_x = f64::from((sigma_x * 2.5).ceil());
                let radius_y = f64::from((sigma_y * 2.5).ceil());
                let shadow_input = Rect::new(
                    output.x0 - f64::from(*offset_x) - radius_x,
                    output.y0 - f64::from(*offset_y) - radius_y,
                    output.x1 - f64::from(*offset_x) + radius_x,
                    output.y1 - f64::from(*offset_y) + radius_y,
                );
                output.union(shadow_input)
            }
            Self::ColorMatrix { .. } | Self::ComponentTransfer { .. } => output,
            _ => panic!("WebCore supplied a non-style filter for a Cherenkov transparency group"),
        }
    }

    const fn input_count(&self) -> usize {
        match self {
            Self::Flood { .. } | Self::Turbulence { .. } | Self::Image { .. } => 0,
            Self::Blend { .. } | Self::Composite { .. } | Self::DisplacementMap { .. } => 2,
            Self::SourceAlpha
            | Self::Offset { .. }
            | Self::Morphology { .. }
            | Self::ConvolveMatrix { .. }
            | Self::Tile { .. }
            | Self::Lighting { .. }
            | Self::GaussianBlur { .. }
            | Self::DropShadow { .. }
            | Self::ColorMatrix { .. }
            | Self::ComponentTransfer { .. } => 1,
        }
    }

    fn validate(&self) {
        match self {
            Self::SourceAlpha | Self::ComponentTransfer { .. } => {}
            operation @ (Self::Flood { .. }
            | Self::Offset { .. }
            | Self::Blend { .. }
            | Self::Composite { .. }) => operation.validate_composition(),
            operation @ (Self::Morphology { .. }
            | Self::DisplacementMap { .. }
            | Self::ConvolveMatrix { .. }
            | Self::Tile { .. }) => operation.validate_spatial(),
            operation @ (Self::Turbulence { .. }
            | Self::Lighting { .. }
            | Self::Image { .. }
            | Self::GaussianBlur { .. }
            | Self::DropShadow { .. }
            | Self::ColorMatrix { .. }) => operation.validate_advanced(),
        }
    }

    fn validate_composition(&self) {
        match self {
            Self::Flood { opacity, .. } => {
                assert!(
                    opacity.is_finite() && (0.0..=1.0).contains(opacity),
                    "WebCore supplied an invalid Cherenkov flood opacity"
                );
            }
            Self::Offset { x, y } => {
                assert!(
                    x.is_finite() && y.is_finite(),
                    "WebCore supplied a non-finite Cherenkov filter offset"
                );
            }
            Self::Blend { mode } => {
                assert!(
                    (1..=18).contains(mode),
                    "WebCore supplied an unknown Cherenkov blend mode"
                );
            }
            Self::Composite {
                operator,
                coefficients,
            } => {
                assert!(
                    (1..=7).contains(operator),
                    "WebCore supplied an unknown Cherenkov composite operator"
                );
                assert!(
                    coefficients.iter().all(|value| value.is_finite()),
                    "WebCore supplied non-finite Cherenkov arithmetic coefficients"
                );
            }
            _ => unreachable!("typed Cherenkov composition validation invariant was violated"),
        }
    }

    fn validate_spatial(&self) {
        match self {
            Self::Morphology {
                operator,
                radius_x,
                radius_y,
            } => {
                assert!(
                    (1..=2).contains(operator),
                    "WebCore supplied an unknown Cherenkov morphology operator"
                );
                assert!(
                    radius_x.is_finite()
                        && radius_y.is_finite()
                        && *radius_x >= 0.0
                        && *radius_y >= 0.0,
                    "WebCore supplied an invalid Cherenkov morphology radius"
                );
            }
            Self::DisplacementMap {
                x_channel,
                y_channel,
                scale_x,
                scale_y,
            } => {
                assert!(
                    (1..=4).contains(x_channel) && (1..=4).contains(y_channel),
                    "WebCore supplied an unknown Cherenkov displacement channel"
                );
                assert!(
                    scale_x.is_finite() && scale_y.is_finite(),
                    "WebCore supplied a non-finite Cherenkov displacement scale"
                );
            }
            Self::ConvolveMatrix {
                kernel_size,
                kernel,
                divisor,
                bias,
                target,
                edge_mode,
                unit_length,
                ..
            } => {
                let coefficient_count = usize::try_from(kernel_size[0])
                    .expect("Cherenkov convolution width exceeds usize")
                    .checked_mul(
                        usize::try_from(kernel_size[1])
                            .expect("Cherenkov convolution height exceeds usize"),
                    )
                    .expect("Cherenkov convolution size overflowed");
                assert_eq!(
                    kernel.len(),
                    coefficient_count,
                    "WebCore supplied the wrong Cherenkov convolution coefficient count"
                );
                assert!(
                    kernel_size[0] > 0
                        && kernel_size[1] > 0
                        && target[0] < kernel_size[0]
                        && target[1] < kernel_size[1],
                    "WebCore supplied invalid Cherenkov convolution geometry"
                );
                assert!(
                    kernel.iter().all(|value| value.is_finite())
                        && divisor.is_finite()
                        && *divisor != 0.0
                        && bias.is_finite()
                        && unit_length
                            .iter()
                            .all(|value| value.is_finite() && *value > 0.0),
                    "WebCore supplied invalid Cherenkov convolution parameters"
                );
                assert!(
                    (1..=3).contains(edge_mode),
                    "WebCore supplied an unknown Cherenkov convolution edge mode"
                );
            }
            Self::Tile { tile_rect } => {
                assert!(
                    tile_rect.x0.is_finite()
                        && tile_rect.y0.is_finite()
                        && tile_rect.width().is_finite()
                        && tile_rect.height().is_finite()
                        && tile_rect.width() > 0.0
                        && tile_rect.height() > 0.0,
                    "WebCore supplied invalid Cherenkov tile geometry"
                );
            }
            _ => unreachable!("typed Cherenkov spatial validation invariant was violated"),
        }
    }

    fn validate_advanced(&self) {
        match self {
            Self::Turbulence {
                turbulence_type,
                base_frequency,
                num_octaves: _,
                seed,
                tile_size,
                filter_scale,
                ..
            } => {
                assert!(
                    (1..=2).contains(turbulence_type),
                    "WebCore supplied an unknown Cherenkov turbulence type"
                );
                assert!(
                    base_frequency
                        .iter()
                        .all(|value| value.is_finite() && *value >= 0.0)
                        && seed.is_finite()
                        && tile_size
                            .iter()
                            .all(|value| value.is_finite() && *value > 0.0)
                        && filter_scale
                            .iter()
                            .all(|value| value.is_finite() && *value > 0.0),
                    "WebCore supplied invalid Cherenkov turbulence parameters"
                );
            }
            Self::Lighting { .. } => self.validate_lighting(),
            Self::Image { .. } => self.validate_image(),
            Self::GaussianBlur {
                sigma_x,
                sigma_y,
                edge_mode,
            } => {
                assert!(
                    sigma_x.is_finite()
                        && sigma_y.is_finite()
                        && *sigma_x >= 0.0
                        && *sigma_y >= 0.0
                        && (*sigma_x > 0.0 || *sigma_y > 0.0),
                    "WebCore supplied invalid Cherenkov Gaussian standard deviations"
                );
                assert!(
                    *edge_mode <= 2,
                    "WebCore supplied an unknown Cherenkov Gaussian edge mode"
                );
            }
            Self::DropShadow {
                sigma_x,
                sigma_y,
                offset_x,
                offset_y,
                opacity,
                ..
            } => {
                assert!(
                    sigma_x.is_finite()
                        && sigma_y.is_finite()
                        && *sigma_x >= 0.0
                        && *sigma_y >= 0.0,
                    "WebCore supplied invalid Cherenkov drop-shadow standard deviations"
                );
                assert!(
                    offset_x.is_finite() && offset_y.is_finite(),
                    "WebCore supplied a non-finite Cherenkov drop-shadow offset"
                );
                assert!(
                    opacity.is_finite() && (0.0..=1.0).contains(opacity),
                    "WebCore supplied an invalid Cherenkov drop-shadow opacity"
                );
            }
            Self::ColorMatrix { values } => {
                assert!(
                    values.iter().all(|value| value.is_finite()),
                    "WebCore supplied a non-finite Cherenkov color matrix"
                );
            }
            _ => unreachable!("typed Cherenkov advanced validation invariant was violated"),
        }
    }

    fn validate_image(&self) {
        let Self::Image {
            source_rect,
            destination_rect,
            ..
        } = self
        else {
            unreachable!("typed Cherenkov FEImage validation invariant was violated");
        };
        assert!(
            source_rect.x0.is_finite()
                && source_rect.y0.is_finite()
                && source_rect.width().is_finite()
                && source_rect.height().is_finite()
                && source_rect.width() > 0.0
                && source_rect.height() > 0.0
                && destination_rect.x0.is_finite()
                && destination_rect.y0.is_finite()
                && destination_rect.width().is_finite()
                && destination_rect.height().is_finite()
                && destination_rect.width() > 0.0
                && destination_rect.height() > 0.0,
            "WebCore supplied invalid Cherenkov FEImage geometry"
        );
    }

    fn validate_lighting(&self) {
        let Self::Lighting {
            light_type,
            surface_scale,
            constant,
            specular_exponent,
            light_position,
            light_direction,
            light_specular_exponent,
            limiting_cone_angle,
            ..
        } = self
        else {
            unreachable!("typed Cherenkov lighting validation invariant was violated");
        };
        assert!(
            *light_type <= 2,
            "WebCore supplied an unknown Cherenkov light type"
        );
        assert!(
            surface_scale.is_finite()
                && constant.is_finite()
                && specular_exponent.is_finite()
                && light_position.iter().all(|value| value.is_finite())
                && light_direction.iter().all(|value| value.is_finite())
                && light_specular_exponent.is_finite()
                && limiting_cone_angle.is_finite(),
            "WebCore supplied invalid Cherenkov lighting parameters"
        );
    }
}

/// Internal blend representation covering all 29 Cherenkov native modes plus
/// CoreGraphics `PlusDarker`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SceneBlend {
    Native(BlendMode),
    PlusDarker,
}

impl Default for SceneBlend {
    fn default() -> Self {
        Self::Native(BlendMode::Normal)
    }
}

impl SceneBlend {
    pub(crate) fn from_webcore(composite_operator: u8, blend_mode: u8) -> Self {
        if blend_mode == 17 || composite_operator == 11 {
            return Self::PlusDarker;
        }
        if blend_mode == 18 || composite_operator == 12 {
            return Self::Native(BlendMode::PlusLighter);
        }
        if composite_operator == 13 {
            return Self::Native(BlendMode::Difference);
        }
        let blend = match blend_mode {
            1 => None,
            2 => Some(BlendMode::Multiply),
            3 => Some(BlendMode::Screen),
            4 => Some(BlendMode::Darken),
            5 => Some(BlendMode::Lighten),
            6 => Some(BlendMode::Overlay),
            7 => Some(BlendMode::ColorDodge),
            8 => Some(BlendMode::ColorBurn),
            9 => Some(BlendMode::HardLight),
            10 => Some(BlendMode::SoftLight),
            11 => Some(BlendMode::Difference),
            12 => Some(BlendMode::Exclusion),
            13 => Some(BlendMode::Hue),
            14 => Some(BlendMode::Saturation),
            15 => Some(BlendMode::Color),
            16 => Some(BlendMode::Luminosity),
            _ => panic!("WebCore supplied an unknown Cherenkov blend mode {blend_mode}"),
        };
        if let Some(css_blend) = blend {
            // Non-normal CSS blend modes compose with SourceOver in WebCore.
            assert!(
                (0..=10).contains(&composite_operator),
                "WebCore supplied an unknown Cherenkov composite operator {composite_operator}"
            );
            return Self::Native(css_blend);
        }
        let op = match composite_operator {
            0 => BlendMode::Clear,
            1 => BlendMode::Src,
            2 => BlendMode::Normal,
            3 => BlendMode::SrcIn,
            4 => BlendMode::SrcOut,
            5 => BlendMode::SrcAtop,
            6 => BlendMode::DestOver,
            7 => BlendMode::DestIn,
            8 => BlendMode::DestOut,
            9 => BlendMode::DestAtop,
            10 => BlendMode::Xor,
            _ => panic!(
                "WebCore supplied an unknown Cherenkov composite operator {composite_operator}"
            ),
        };
        Self::Native(op)
    }

    pub(crate) const fn is_default(self) -> bool {
        matches!(self, Self::Native(BlendMode::Normal))
    }
}

/// Geometry primitive carried in the lowered `SceneProgram`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum SceneShape {
    Rect(Rect),
    RoundedRect(RoundedRect),
    Ellipse(Ellipse),
    Line(Line),
    Path { path: BezPath, fill_rule: FillRule },
}

impl SceneShape {
    fn from_kurbo_rect(rect: Rect) -> Self {
        Self::Rect(rect)
    }

    fn from_path(path: BezPath, even_odd: bool) -> Self {
        Self::Path {
            path,
            fill_rule: if even_odd {
                FillRule::EvenOdd
            } else {
                FillRule::NonZero
            },
        }
    }

    pub(crate) fn transformed(&self, affine: Affine) -> Self {
        if affine == Affine::IDENTITY {
            return self.clone();
        }
        let coeffs = affine.as_coeffs();
        let axis_aligned_positive =
            coeffs[1] == 0.0 && coeffs[2] == 0.0 && coeffs[0] > 0.0 && coeffs[3] > 0.0;
        match self {
            Self::Rect(rect) if axis_aligned_positive => {
                let p0 = affine * Point::new(rect.x0, rect.y0);
                let p1 = affine * Point::new(rect.x1, rect.y1);
                Self::Rect(Rect::from_points(p0, p1))
            }
            Self::RoundedRect(rr)
                if axis_aligned_positive && (coeffs[0] - coeffs[3]).abs() < 1e-9 =>
            {
                let rect = rr.rect();
                let p0 = affine * Point::new(rect.x0, rect.y0);
                let p1 = affine * Point::new(rect.x1, rect.y1);
                let s = coeffs[0];
                let r = rr.radii();
                Self::RoundedRect(RoundedRect::from_rect(
                    Rect::from_points(p0, p1),
                    RoundedRectRadii::new(
                        r.top_left * s,
                        r.top_right * s,
                        r.bottom_right * s,
                        r.bottom_left * s,
                    ),
                ))
            }
            _ => {
                let mut path = self.to_bez_path();
                path.apply_affine(affine);
                let fill_rule = match self {
                    Self::Path { fill_rule, .. } => *fill_rule,
                    _ => FillRule::NonZero,
                };
                Self::Path { path, fill_rule }
            }
        }
    }

    pub(crate) fn to_bez_path(&self) -> BezPath {
        match self {
            Self::Rect(rect) => rect.path_elements(PATH_FLATTEN_TOLERANCE).collect(),
            Self::RoundedRect(rr) => rr.path_elements(PATH_FLATTEN_TOLERANCE).collect(),
            Self::Ellipse(ellipse) => ellipse.path_elements(PATH_FLATTEN_TOLERANCE).collect(),
            Self::Line(line) => line.path_elements(PATH_FLATTEN_TOLERANCE).collect(),
            Self::Path { path, .. } => path.clone(),
        }
    }
}

/// One GPU-generated image produced by rendering and filtering a sub-program.
#[derive(Clone)]
pub(crate) struct FilteredImage {
    pub(crate) width: NonZeroU32,
    pub(crate) height: NonZeroU32,
    pub(crate) program: SceneProgram,
    pub(crate) graph: ImageFilterGraph,
}

/// Structured command stream lowered into a Cherenkov `Surface<Gpu>` at render
/// time.
#[derive(Clone, Default)]
pub(crate) struct SceneProgram {
    pub(crate) ops: Vec<SceneOp>,
}

impl SceneProgram {
    fn translated(self, offset: (f64, f64)) -> Self {
        if offset == (0.0, 0.0) {
            return self;
        }
        let tf = Affine::translate(offset);
        Self {
            ops: vec![SceneOp::Transform {
                transform: tf,
                children: self.ops,
            }],
        }
    }
}

/// A live image slot or the final pixels of a canvas released by its owner.
#[derive(Clone)]
pub(crate) enum CachedImageSource {
    Live(u64),
    CanvasSnapshot {
        texture: wgpu::Texture,
        source_kind: u32,
    },
}

/// One node in the lowered `SceneProgram`.
#[derive(Clone)]
pub(crate) enum SceneOp {
    /// Pure vector fill.
    Fill {
        shape: SceneShape,
        transform: Affine,
        paint: Paint,
        blend: BlendMode,
    },
    /// Pure vector stroke.
    Stroke {
        shape: SceneShape,
        transform: Affine,
        stroke: Stroke,
        paint: Paint,
        blend: BlendMode,
    },
    /// Analytic solid-sRGB circular arc (butt-cap stroke or filled pie wedge)
    /// already lowered into device pixel coordinates.
    CircularArc {
        center: (f32, f32),
        radius: f32,
        half_width: f32,
        start_angle: f32,
        sweep_angle: f32,
        srgb: [f32; 4],
        filled: bool,
    },
    /// Native Cherenkov analytic/silhouette shadow (`Draw::shadow`).
    Shadow {
        shape: SceneShape,
        transform: Affine,
        shadow: Shadow,
    },
    /// Direct Phase B glyph run (`Draw::glyphs`).
    GlyphRun {
        font_id: u64,
        size: f32,
        glyphs: Vec<PositionedGlyph>,
        variations: Vec<VariationSetting>,
        oblique_skew: f32,
        bold_px: f32,
        transform: Affine,
        paint: Paint,
        blend: BlendMode,
    },
    /// Clears pixels strictly inside `shape` (`DestOut` with white).
    Clear {
        shape: SceneShape,
        transform: Affine,
    },
    /// Clears pixels strictly inside a stroked outline (`DestOut` with white).
    ClearStroke {
        shape: SceneShape,
        stroke: Stroke,
        transform: Affine,
    },
    /// Scoped affine transform (used when offsetting filter capture scenes).
    Transform {
        transform: Affine,
        children: Vec<Self>,
    },
    /// Scoped clip in device coordinates.
    Clip {
        shape: SceneShape,
        children: Vec<Self>,
    },
    /// Scoped transparency group (opacity, blend mode, optional native blur).
    Group {
        opacity: f32,
        blend: SceneBlend,
        blur_sigma: Option<f32>,
        children: Vec<Self>,
    },
    /// Scoped external image mask clip (`clip_to_external_image`).
    ImageMask {
        image: ExternalImage,
        image_transform: Affine,
        clip: SceneShape,
        children: Vec<Self>,
    },
    /// Zero-copy GPU external image or tiled pattern draw.
    ExternalImage {
        image: ExternalImage,
        clip: SceneShape,
        /// Maps physical source/tile coordinates into device pixel coordinates.
        image_to_device: Affine,
        src_rect: Rect,
        cell_size: (f64, f64),
        repeat_x: bool,
        repeat_y: bool,
        interpolation_quality: u8,
        alpha: f32,
        blend: SceneBlend,
    },
    /// Persistent Cherenkov cached image rendered via `Paint::Image` inside batched `Picture`s.
    CachedImage {
        source: CachedImageSource,
        clip: SceneShape,
        /// Maps physical image coordinates into device pixel coordinates.
        image_to_device: Affine,
        extend_x: Extend,
        extend_y: Extend,
        sampling: Sampling,
        alpha: f32,
        blend: SceneBlend,
    },
    /// External image pattern used as a stroke paint.
    ExternalPatternStroke {
        image: ExternalImage,
        image_to_device: Affine,
        repeat_x: bool,
        repeat_y: bool,
        interpolation_quality: u8,
        shape: SceneShape,
        stroke: Stroke,
        transform: Affine,
        alpha: f32,
        blend: SceneBlend,
    },
    /// Filtered sub-scene produced by an SVG filter graph or graphics style.
    FilteredImage {
        index: usize,
        clip: Option<SceneShape>,
        output_transform: Affine,
        alpha: f32,
        blend: SceneBlend,
    },
}

/// A closed Cherenkov scene submission ready for GPU execution by
/// [`crate::runtime::RenderRuntime`].
#[derive(Clone)]
pub struct SceneSubmission {
    pub(crate) extent: PageExtent,
    pub(crate) program: SceneProgram,
    pub(crate) filtered_images: Vec<FilteredImage>,
}

impl std::fmt::Debug for SceneSubmission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SceneSubmission")
            .field("extent", &self.extent)
            .field("op_count", &self.program.ops.len())
            .field("filtered_image_count", &self.filtered_images.len())
            .finish()
    }
}

impl SceneSubmission {
    /// Returns the page extent recorded for this submission.
    #[must_use]
    pub const fn extent(&self) -> PageExtent {
        self.extent
    }

    /// Returns the number of deferred SVG filter graph sub-scenes attached to
    /// this submission.
    #[must_use]
    pub const fn filtered_image_count(&self) -> usize {
        self.filtered_images.len()
    }
}

#[derive(Clone)]
struct GraphicsState {
    transform: Affine,
    fill: PaintBrush,
    stroke: PaintBrush,
    stroke_style: Stroke,
    composite: SceneBlend,
    alpha: f32,
    drop_shadow: Option<DropShadow>,
    style: Option<ImageFilterOperation>,
    shadows_ignore_transforms: bool,
}

impl Default for GraphicsState {
    fn default() -> Self {
        Self {
            transform: Affine::IDENTITY,
            fill: PaintBrush::solid(ColorF32::srgb(0.0, 0.0, 0.0, 1.0)),
            stroke: PaintBrush::solid(ColorF32::srgb(0.0, 0.0, 0.0, 1.0)),
            stroke_style: Stroke::new(1.0).with_caps(Cap::Butt).with_join(Join::Miter),
            composite: SceneBlend::default(),
            alpha: 1.0,
            drop_shadow: None,
            style: None,
            shadows_ignore_transforms: false,
        }
    }
}

#[derive(Clone)]
enum PaintBrush {
    Solid(ColorF32),
    Gradient {
        paint: Paint,
        transform: Affine,
    },
    Pattern {
        image: ExternalImage,
        image_to_user: Affine,
        repeat_x: bool,
        repeat_y: bool,
        interpolation_quality: u8,
    },
}

impl PaintBrush {
    const fn solid(color: ColorF32) -> Self {
        Self::Solid(color)
    }

    fn gradient(definition: &GradientDefinition, transform: Transform2d) -> Self {
        let (paint, brush_transform) = webcore_gradient(definition, transform.affine());
        Self::Gradient {
            paint,
            transform: brush_transform,
        }
    }

    fn pattern(image: ExternalImage, brush: ExternalPatternBrush) -> Self {
        let image_to_user = brush.pattern_transform.affine();
        assert!(
            image_to_user.determinant().is_finite() && image_to_user.determinant() != 0.0,
            "WebCore supplied a singular Cherenkov brush-pattern transform"
        );
        validate_interpolation_quality(brush.interpolation_quality);
        Self::Pattern {
            image,
            image_to_user,
            repeat_x: brush.repeat_x,
            repeat_y: brush.repeat_y,
            interpolation_quality: brush.interpolation_quality,
        }
    }
}

#[derive(Clone)]
struct DropShadow {
    offset: (f64, f64),
    radius: f64,
    color: ColorF32,
    opacity: f32,
}

struct ShadowPaint {
    transform: Affine,
    sigma: f64,
    color: ColorF32,
    requires_blur: bool,
}

#[derive(Clone, Copy)]
struct PaintGeometry {
    shape_transform: Affine,
    brush_correction: Affine,
}

impl PaintGeometry {
    const fn current(shape_transform: Affine) -> Self {
        Self {
            shape_transform,
            brush_correction: Affine::IDENTITY,
        }
    }

    fn corrected_brush_transform(self, brush_transform: Option<Affine>) -> Option<Affine> {
        brush_transform.map(|transform| self.brush_correction * transform)
    }
}

struct SavedState {
    purpose: SavedStatePurpose,
    state: GraphicsState,
    layers: Vec<LayerKind>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SavedStatePurpose {
    Explicit,
    Transparency,
}

#[derive(Clone)]
enum LayerKind {
    Clip {
        shape: SceneShape,
        transform: Affine,
        encoded: bool,
    },
    ImageMask(Rc<ImageMaskLayer>),
    Transparency {
        restore_composite: SceneBlend,
    },
    FilteredTransparency {
        restore_composite: SceneBlend,
    },
}

impl PartialEq for LayerKind {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Clip {
                    shape: left,
                    transform: left_tf,
                    ..
                },
                Self::Clip {
                    shape: right,
                    transform: right_tf,
                    ..
                },
            ) => left == right && left_tf == right_tf,
            (Self::ImageMask(left), Self::ImageMask(right)) => Rc::ptr_eq(left, right),
            (
                Self::Transparency {
                    restore_composite: left,
                },
                Self::Transparency {
                    restore_composite: right,
                },
            )
            | (
                Self::FilteredTransparency {
                    restore_composite: left,
                },
                Self::FilteredTransparency {
                    restore_composite: right,
                },
            ) => left == right,
            _ => false,
        }
    }
}

struct ImageMaskLayer {
    image: ExternalImage,
    image_transform: Affine,
    clip: SceneShape,
}

enum OpenScope {
    Root {
        ops: Vec<SceneOp>,
    },
    Clip {
        shape: SceneShape,
        transform: Affine,
        ops: Vec<SceneOp>,
    },
    Group {
        opacity: f32,
        blend: SceneBlend,
        blur_sigma: Option<f32>,
        ops: Vec<SceneOp>,
    },
    ImageMask {
        image: ExternalImage,
        image_transform: Affine,
        clip: SceneShape,
        ops: Vec<SceneOp>,
    },
}

impl OpenScope {
    fn ops_mut(&mut self) -> &mut Vec<SceneOp> {
        match self {
            Self::Root { ops }
            | Self::Clip { ops, .. }
            | Self::Group { ops, .. }
            | Self::ImageMask { ops, .. } => ops,
        }
    }
}

struct FilteredTransparencyLayer {
    parent_scopes: Vec<OpenScope>,
    reopened_layers: Vec<LayerKind>,
    operations: Vec<ImageFilterOperation>,
    opacity: f32,
    composite: SceneBlend,
}

/// Production Cherenkov representation of one `WebCore` display list.
pub struct CherenkovScene {
    scopes: Vec<OpenScope>,
    extent: PageExtent,
    state: GraphicsState,
    saved_states: Vec<SavedState>,
    layers: Vec<LayerKind>,
    filtered_transparency_layers: Vec<FilteredTransparencyLayer>,
    current_path: Option<BezPath>,
    filtered_images: Vec<FilteredImage>,
    operation_count: usize,
}

impl CherenkovScene {
    /// Creates an empty scene for the exact physical page extent.
    #[must_use]
    pub fn new(extent: PageExtent) -> Self {
        Self {
            scopes: vec![OpenScope::Root { ops: Vec::new() }],
            extent,
            state: GraphicsState::default(),
            saved_states: Vec::new(),
            layers: Vec::new(),
            filtered_transparency_layers: Vec::new(),
            current_path: None,
            filtered_images: Vec::new(),
            operation_count: 0,
        }
    }

    /// Returns the number of recorded `WebCore` display-list operations.
    #[must_use]
    pub const fn operation_count(&self) -> usize {
        self.operation_count
    }

    /// Saves graphics state and the current clip-layer depth.
    pub fn save(&mut self) {
        self.saved_states.push(SavedState {
            purpose: SavedStatePurpose::Explicit,
            state: self.state.clone(),
            layers: self.layers.clone(),
        });
        self.operation_count += 1;
    }

    /// Restores graphics state and removes clips established after the save.
    ///
    /// # Panics
    ///
    /// Panics when the display list restores without a matching save.
    pub fn restore(&mut self) {
        let saved = self
            .saved_states
            .pop()
            .expect("WebCore display list restored Cherenkov state without a matching save");
        assert!(
            saved.purpose == SavedStatePurpose::Explicit,
            "WebCore display list restored Cherenkov state across a transparency layer"
        );
        let saved_is_prefix = self.layers.len() >= saved.layers.len()
            && self.layers[..saved.layers.len()] == saved.layers;
        if saved_is_prefix {
            while self.layers.len() > saved.layers.len() {
                let layer = self
                    .layers
                    .pop()
                    .expect("Cherenkov layer depth was checked before restore");
                self.close_layer(&layer);
            }
        } else {
            assert!(
                !self.layers.iter().chain(saved.layers.iter()).any(|layer| {
                    matches!(
                        layer,
                        LayerKind::Transparency { .. } | LayerKind::FilteredTransparency { .. }
                    )
                }),
                "WebCore restored Cherenkov clips across a transparency-layer reset"
            );
            self.close_layers();
            self.layers = saved.layers;
            self.reopen_layers();
        }
        self.state = saved.state;
        self.operation_count += 1;
    }

    /// Applies a translation to the current transform.
    pub fn translate(&mut self, x: f64, y: f64) {
        self.state.transform *= Affine::translate((x, y));
        self.operation_count += 1;
    }

    /// Applies a clockwise-positive `WebCore` rotation in radians.
    pub fn rotate(&mut self, radians: f64) {
        self.state.transform *= Affine::rotate(radians);
        self.operation_count += 1;
    }

    /// Applies a scale to the current transform.
    pub fn scale(&mut self, x: f64, y: f64) {
        self.state.transform *= Affine::scale_non_uniform(x, y);
        self.operation_count += 1;
    }

    /// Replaces the current transform.
    pub fn set_transform(&mut self, transform: Transform2d) {
        self.state.transform = transform.affine();
        self.operation_count += 1;
    }

    /// Concatenates a transform onto the current transform.
    pub fn concatenate_transform(&mut self, transform: Transform2d) {
        self.state.transform *= transform.affine();
        self.operation_count += 1;
    }

    /// Sets the solid sRGB fill brush.
    pub fn set_fill_color(&mut self, color: Rgba8) {
        self.state.fill = PaintBrush::solid(color.color_f32());
        self.operation_count += 1;
    }

    /// Sets the solid wide-gamut / HDR fill brush.
    pub fn set_fill_color_f32(&mut self, color: ColorF32) {
        self.state.fill = PaintBrush::solid(color);
        self.operation_count += 1;
    }

    /// Sets the solid sRGB stroke brush.
    pub fn set_stroke_color(&mut self, color: Rgba8) {
        self.state.stroke = PaintBrush::solid(color.color_f32());
        self.operation_count += 1;
    }

    /// Sets the solid wide-gamut / HDR stroke brush.
    pub fn set_stroke_color_f32(&mut self, color: ColorF32) {
        self.state.stroke = PaintBrush::solid(color);
        self.operation_count += 1;
    }

    /// Sets the current fill brush to a `WebCore` gradient.
    #[allow(clippy::needless_pass_by_value)]
    pub fn set_fill_gradient(
        &mut self,
        definition: GradientDefinition,
        gradient_space_transform: Transform2d,
    ) {
        self.state.fill = PaintBrush::gradient(&definition, gradient_space_transform);
        self.operation_count += 1;
    }

    /// Sets the current stroke brush to a `WebCore` gradient.
    #[allow(clippy::needless_pass_by_value)]
    pub fn set_stroke_gradient(
        &mut self,
        definition: GradientDefinition,
        gradient_space_transform: Transform2d,
    ) {
        self.state.stroke = PaintBrush::gradient(&definition, gradient_space_transform);
        self.operation_count += 1;
    }

    /// Sets the current fill brush to a GPU-resident external-image pattern.
    pub fn set_fill_external_pattern(
        &mut self,
        image: NativeImageDescriptor,
        pattern: ExternalPatternBrush,
    ) {
        let image = Self::external_image(image);
        self.state.fill = PaintBrush::pattern(image, pattern);
        self.operation_count += 1;
    }

    /// Sets the current stroke brush to a GPU-resident external-image pattern.
    pub fn set_stroke_external_pattern(
        &mut self,
        image: NativeImageDescriptor,
        pattern: ExternalPatternBrush,
    ) {
        let image = Self::external_image(image);
        self.state.stroke = PaintBrush::pattern(image, pattern);
        self.operation_count += 1;
    }

    /// Sets the current `WebCore` Porter-Duff operator and CSS blend mode.
    ///
    /// # Panics
    ///
    /// Panics when either discriminant is unknown.
    pub fn set_composite_mode(&mut self, composite_operator: u8, blend_mode: u8) {
        self.state.composite = SceneBlend::from_webcore(composite_operator, blend_mode);
        self.operation_count += 1;
    }

    /// Sets the global graphics-state alpha.
    ///
    /// # Panics
    ///
    /// Panics when alpha is not finite or is outside the inclusive unit range.
    pub fn set_alpha(&mut self, alpha: f32) {
        assert!(
            alpha.is_finite() && (0.0..=1.0).contains(&alpha),
            "WebCore supplied an invalid Cherenkov global alpha"
        );
        self.state.alpha = alpha;
        self.operation_count += 1;
    }

    /// Sets the `WebCore` drop shadow applied before subsequent drawing.
    ///
    /// # Panics
    ///
    /// Panics for non-finite geometry or opacity outside the unit range.
    pub fn set_drop_shadow(
        &mut self,
        offset_x: f64,
        offset_y: f64,
        radius: f64,
        color: Rgba8,
        opacity: f32,
    ) {
        assert!(
            offset_x.is_finite()
                && offset_y.is_finite()
                && radius.is_finite()
                && radius >= 0.0
                && opacity.is_finite()
                && (0.0..=1.0).contains(&opacity),
            "WebCore supplied invalid Cherenkov drop-shadow state"
        );
        self.state.drop_shadow = Some(DropShadow {
            offset: (offset_x, offset_y),
            radius,
            color: color.color_f32(),
            opacity,
        });
        self.operation_count += 1;
    }

    /// Clears the current drop shadow.
    pub fn clear_drop_shadow(&mut self) {
        self.state.drop_shadow = None;
        self.operation_count += 1;
    }

    /// Applies a drop-shadow style to the next transparency group.
    pub fn set_graphics_drop_shadow(
        &mut self,
        offset_x: f32,
        offset_y: f32,
        radius: f32,
        color: Rgba8,
        opacity: f32,
    ) {
        let operation = ImageFilterOperation::DropShadow {
            sigma_x: radius,
            sigma_y: radius,
            offset_x,
            offset_y,
            color,
            opacity,
        };
        operation.validate();
        self.state.style = Some(operation);
        self.operation_count += 1;
    }

    /// Applies a Gaussian blur style to the next transparency group.
    pub fn set_graphics_gaussian_blur(&mut self, radius_x: f32, radius_y: f32) {
        let operation = ImageFilterOperation::GaussianBlur {
            sigma_x: radius_x,
            sigma_y: radius_y,
            edge_mode: 0,
        };
        operation.validate();
        self.state.style = Some(operation);
        self.operation_count += 1;
    }

    /// Applies a row-major 4 by 5 color matrix to the next transparency group.
    pub fn set_graphics_color_matrix(&mut self, values: [f32; 20]) {
        let operation = ImageFilterOperation::ColorMatrix { values };
        operation.validate();
        self.state.style = Some(operation);
        self.operation_count += 1;
    }

    /// Applies exact RGBA lookup tables to the next transparency group.
    pub fn set_graphics_component_transfer(&mut self, values: Box<[u8; 1024]>) {
        let operation = ImageFilterOperation::ComponentTransfer { values };
        operation.validate();
        self.state.style = Some(operation);
        self.operation_count += 1;
    }

    /// Clears the current transparency-group graphics style.
    pub fn clear_graphics_style(&mut self) {
        self.state.style = None;
        self.operation_count += 1;
    }

    /// Selects whether shadow geometry ignores the current transform.
    pub fn set_shadows_ignore_transforms(&mut self, ignore: bool) {
        self.state.shadows_ignore_transforms = ignore;
        self.operation_count += 1;
    }

    /// Sets stroke width.
    pub fn set_stroke_width(&mut self, width: f64) {
        self.state.stroke_style.width = width;
        self.operation_count += 1;
    }

    /// Sets both stroke caps.
    pub fn set_line_cap(&mut self, cap: StrokeCap) {
        self.state.stroke_style.start_cap = cap.kurbo();
        self.state.stroke_style.end_cap = cap.kurbo();
        self.operation_count += 1;
    }

    /// Sets stroke line joins.
    pub fn set_line_join(&mut self, join: StrokeJoin) {
        self.state.stroke_style.join = join.kurbo();
        self.operation_count += 1;
    }

    /// Sets the miter limit.
    pub fn set_miter_limit(&mut self, limit: f64) {
        self.state.stroke_style.miter_limit = limit;
        self.operation_count += 1;
    }

    /// Sets the ordered dash pattern and phase.
    pub fn set_line_dash(&mut self, pattern: Vec<f64>, offset: f64) {
        self.state.stroke_style.dash_pattern = pattern.into();
        self.state.stroke_style.dash_offset = offset;
        self.operation_count += 1;
    }

    /// Intersects subsequent drawing with a rectangle.
    pub fn clip_rect(&mut self, rect: Rect) {
        let transform = self.state.transform;
        let [_, b, c, _, _, _] = transform.as_coeffs();
        if b == 0.0 && c == 0.0 {
            self.push_clip(SceneShape::Rect(rect).transformed(transform));
        } else {
            // Keep the rectangle analytic when the enclosed draws can share
            // the clip transform. emit_closed_clip decides once they are known.
            self.push_clip_with_transform(SceneShape::Rect(rect), transform);
        }
        self.operation_count += 1;
    }

    /// Intersects subsequent drawing with an analytic rounded rectangle.
    pub fn clip_rounded_rect(&mut self, rect: Rect, radii: RoundedRectRadii) {
        let shape = SceneShape::RoundedRect(RoundedRect::from_rect(rect, radii))
            .transformed(self.state.transform);
        self.push_clip(shape);
        self.operation_count += 1;
    }

    /// Excludes the active path from the current clip.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn clip_out_path(&mut self) {
        let mut hole = self.take_path();
        hole.apply_affine(self.state.transform);
        let mut clip: BezPath = self
            .extent
            .rect()
            .path_elements(PATH_FLATTEN_TOLERANCE)
            .collect();
        clip.extend(hole);
        self.push_clip(SceneShape::from_path(clip, true));
        self.operation_count += 1;
    }

    /// Intersects subsequent drawing with a GPU-resident alpha mask.
    ///
    /// # Panics
    ///
    /// Panics when the destination is empty or has non-finite dimensions.
    pub fn clip_to_external_image(&mut self, image: NativeImageDescriptor, destination: Rect) {
        assert!(
            destination.width().is_finite()
                && destination.height().is_finite()
                && destination.width() > 0.0
                && destination.height() > 0.0,
            "WebCore supplied an invalid Cherenkov image-mask destination"
        );
        let width = image.width;
        let height = image.height;
        let image = Self::external_image(image);
        let image_transform = self.state.transform
            * Affine::translate((destination.x0, destination.y0))
            * Affine::scale_non_uniform(
                destination.width() / f64::from(width.get()),
                destination.height() / f64::from(height.get()),
            );
        let clip = SceneShape::Rect(destination).transformed(self.state.transform);
        self.ensure_layers_encoded();
        self.scopes.push(OpenScope::ImageMask {
            image: image.clone(),
            image_transform,
            clip: clip.clone(),
            ops: Vec::new(),
        });
        self.layers
            .push(LayerKind::ImageMask(Rc::new(ImageMaskLayer {
                image,
                image_transform,
                clip,
            })));
        self.operation_count += 1;
    }

    /// Removes every active clip and restores the full render target.
    ///
    /// # Panics
    ///
    /// Panics when reset occurs inside a transparency layer.
    pub fn reset_clip(&mut self) {
        assert!(
            !self.layers.iter().any(|layer| {
                matches!(
                    layer,
                    LayerKind::Transparency { .. } | LayerKind::FilteredTransparency { .. }
                )
            }),
            "WebCore reset the Cherenkov clip inside a transparency layer"
        );
        self.close_layers();
        self.operation_count += 1;
    }

    /// Begins a transparency layer using the active composite mode.
    ///
    /// # Panics
    ///
    /// Panics when opacity is not finite or is outside the inclusive unit
    /// range.
    pub fn begin_transparency_layer(&mut self, opacity: f32) {
        self.begin_transparency_layer_with_composite(self.state.composite, opacity);
    }

    /// Begins a transparency layer with an explicit composite mode and the
    /// active global alpha.
    ///
    /// # Panics
    ///
    /// Panics when `WebCore` supplies an unknown composite operator or blend
    /// mode, or when the active global alpha is not finite or is outside the
    /// inclusive unit range.
    pub fn begin_transparency_layer_with_mode(&mut self, composite_operator: u8, blend_mode: u8) {
        self.begin_transparency_layer_with_composite(
            SceneBlend::from_webcore(composite_operator, blend_mode),
            self.state.alpha,
        );
    }

    fn begin_transparency_layer_with_composite(&mut self, composite: SceneBlend, opacity: f32) {
        assert!(
            opacity.is_finite() && (0.0..=1.0).contains(&opacity),
            "WebCore supplied an invalid Cherenkov transparency opacity"
        );
        self.saved_states.push(SavedState {
            purpose: SavedStatePurpose::Transparency,
            state: self.state.clone(),
            layers: self.layers.clone(),
        });
        let restore_composite = self.state.composite;
        self.ensure_layers_encoded();
        if let Some(style) = self.state.style.clone() {
            // Fast path: isotropic Gaussian blur with no edge mode executes
            // natively in Cherenkov via `filtrate::filters::GaussianBlur`.
            if let ImageFilterOperation::GaussianBlur {
                sigma_x,
                sigma_y,
                edge_mode: 0,
            } = style
                && (sigma_x - sigma_y).abs() < 1e-4
                && sigma_x > 0.0
            {
                self.scopes.push(OpenScope::Group {
                    opacity,
                    blend: composite,
                    blur_sigma: Some(sigma_x),
                    ops: Vec::new(),
                });
                self.layers
                    .push(LayerKind::Transparency { restore_composite });
                self.state.composite = SceneBlend::default();
                self.state.alpha = 1.0;
                self.state.drop_shadow = None;
                self.state.style = None;
                self.operation_count += 1;
                return;
            }
            let parent_scopes =
                std::mem::replace(&mut self.scopes, vec![OpenScope::Root { ops: Vec::new() }]);
            let mut reopened_layers = self
                .layers
                .iter()
                .filter(|layer| matches!(layer, LayerKind::Clip { .. } | LayerKind::ImageMask(_)))
                .cloned()
                .collect::<Vec<_>>();
            for layer in &mut reopened_layers {
                Self::reopen_layer_into(&mut self.scopes, layer);
            }
            self.filtered_transparency_layers
                .push(FilteredTransparencyLayer {
                    parent_scopes,
                    reopened_layers,
                    operations: vec![style],
                    opacity,
                    composite,
                });
            self.layers
                .push(LayerKind::FilteredTransparency { restore_composite });
            self.state.composite = SceneBlend::default();
            self.state.alpha = 1.0;
            self.state.drop_shadow = None;
            self.state.style = None;
            self.operation_count += 1;
            return;
        }
        self.scopes.push(OpenScope::Group {
            opacity,
            blend: composite,
            blur_sigma: None,
            ops: Vec::new(),
        });
        self.layers
            .push(LayerKind::Transparency { restore_composite });
        self.state.composite = SceneBlend::default();
        self.state.alpha = 1.0;
        self.state.drop_shadow = None;
        self.state.style = None;
        self.operation_count += 1;
    }

    /// Ends the most recent transparency layer.
    ///
    /// # Panics
    ///
    /// Panics when no Cherenkov transparency layer is active.
    pub fn end_transparency_layer(&mut self) {
        assert!(
            !self.saved_states.is_empty()
                || matches!(
                    self.layers.last(),
                    Some(LayerKind::Transparency { .. } | LayerKind::FilteredTransparency { .. })
                ),
            "WebCore ended Cherenkov transparency while the active layer was not transparency"
        );
        let saved = self
            .saved_states
            .pop()
            .expect("WebCore ended a Cherenkov transparency layer without saved graphics state");
        assert!(
            saved.purpose == SavedStatePurpose::Transparency,
            "WebCore ended a Cherenkov transparency layer across an explicit save"
        );
        assert!(
            self.layers.len() > saved.layers.len(),
            "WebCore ended a Cherenkov transparency layer after its layer state was removed"
        );
        while self.layers.len() > saved.layers.len() + 1 {
            let layer = self
                .layers
                .pop()
                .expect("Cherenkov transparency layer depth was checked before restore");
            self.close_layer(&layer);
        }
        let restore_composite = match self.layers.last().cloned() {
            Some(LayerKind::Transparency { restore_composite }) => {
                self.pop_scope();
                restore_composite
            }
            Some(LayerKind::FilteredTransparency { restore_composite }) => {
                let filtered_layer = self
                    .filtered_transparency_layers
                    .pop()
                    .expect("Cherenkov filtered transparency lost its parent scene");
                self.finish_filtered_transparency_layer(filtered_layer);
                restore_composite
            }
            _ => {
                panic!(
                    "WebCore ended Cherenkov transparency while the active layer was not transparency"
                );
            }
        };
        self.layers.pop();
        self.state = saved.state;
        assert_eq!(self.state.composite, restore_composite);
        self.operation_count += 1;
    }

    fn finish_filtered_transparency_layer(&mut self, filtered_layer: FilteredTransparencyLayer) {
        for layer in filtered_layer.reopened_layers.iter().rev() {
            self.close_layer(layer);
        }
        let source_scopes = std::mem::replace(&mut self.scopes, filtered_layer.parent_scopes);
        let source_program = Self::finalize_scopes(source_scopes);
        let page = self.extent.rect();
        let capture = filtered_layer
            .operations
            .iter()
            .rev()
            .fold(page, |bounds, operation| {
                operation.required_input_bounds(bounds)
            });
        let capture = page.union(capture);
        let capture = Rect::new(
            capture.x0.floor(),
            capture.y0.floor(),
            capture.x1.ceil(),
            capture.y1.ceil(),
        );
        let capture_extent = PageExtent::new(capture.width(), capture.height())
            .expect("validated Cherenkov filter capture extent");
        let (capture_width, capture_height) = capture_extent.pixel_size();
        let capture_program = source_program.translated((-capture.x0, -capture.y0));
        let index = self.filtered_images.len();
        self.filtered_images.push(FilteredImage {
            width: capture_width,
            height: capture_height,
            program: capture_program,
            graph: ImageFilterGraph::linear(filtered_layer.operations, capture_extent.rect()),
        });
        let output_transform = if capture.x0 == 0.0 && capture.y0 == 0.0 {
            Affine::IDENTITY
        } else {
            Affine::translate((capture.x0, capture.y0))
        };
        self.emit(SceneOp::FilteredImage {
            index,
            clip: Some(SceneShape::Rect(page)),
            output_transform,
            alpha: filtered_layer.opacity,
            blend: filtered_layer.composite,
        });
    }

    /// Fills a rectangle using the current state.
    pub fn fill_rect(&mut self, rect: Rect) {
        let shape = SceneShape::from_kurbo_rect(rect);
        self.draw_shape_shadow(&shape);
        let paint = self.state.fill.clone();
        self.fill_paint(&paint, &shape, self.state.composite);
        self.operation_count += 1;
    }

    /// Fills a rectangle with an explicit solid sRGB color.
    pub fn fill_rect_with_color(&mut self, rect: Rect, color: Rgba8) {
        self.fill_rect_with_color_f32(rect, color.color_f32());
    }

    /// Fills a rectangle with an explicit wide-gamut / HDR color.
    pub fn fill_rect_with_color_f32(&mut self, rect: Rect, color: ColorF32) {
        let shape = SceneShape::from_kurbo_rect(rect);
        self.draw_shape_shadow(&shape);
        let paint = PaintBrush::solid(color);
        self.fill_paint(&paint, &shape, self.state.composite);
        self.operation_count += 1;
    }

    /// Fills a rectangle with `WebCore` Porter-Duff and blend semantics.
    ///
    /// # Panics
    ///
    /// Panics for unknown composite or blend discriminants.
    pub fn fill_composited_rect(
        &mut self,
        rect: Rect,
        color: Rgba8,
        composite_operator: u8,
        blend_mode: u8,
    ) {
        let shape = SceneShape::from_kurbo_rect(rect);
        self.draw_shape_shadow(&shape);
        let paint = PaintBrush::solid(color.color_f32());
        self.fill_paint(
            &paint,
            &shape,
            SceneBlend::from_webcore(composite_operator, blend_mode),
        );
        self.operation_count += 1;
    }

    /// Fills a rectangle with an adaptively sampled `WebCore` gradient.
    ///
    /// # Panics
    ///
    /// Panics for unknown spread modes or invalid radial aspect ratios.
    #[allow(clippy::needless_pass_by_value)]
    pub fn fill_gradient(
        &mut self,
        rect: Rect,
        definition: GradientDefinition,
        gradient_space_transform: Transform2d,
    ) {
        let shape = SceneShape::from_kurbo_rect(rect);
        self.draw_shape_shadow(&shape);
        let paint = PaintBrush::gradient(&definition, gradient_space_transform);
        // A transparent source leaves the destination untouched under source-over.
        // Copy and clear still replace pixels even when every stop is transparent.
        if !self.state.composite.is_default()
            || definition
                .stops
                .iter()
                .any(|stop| stop.components[3] != 0.0)
        {
            self.fill_paint(&paint, &shape, self.state.composite);
        }
        self.operation_count += 1;
    }

    /// Strokes a rectangle using the current state.
    pub fn stroke_rect(&mut self, rect: Rect, width: f64) {
        let mut stroke = self.state.stroke_style.clone();
        stroke.width = width;
        let shape = SceneShape::Rect(rect);
        self.draw_stroke_shadow(&stroke, &shape);
        let paint = self.state.stroke.clone();
        self.stroke_paint(&stroke, &paint, &shape, self.state.composite);
        self.operation_count += 1;
    }

    /// Draws a line using the current stroke state.
    pub fn draw_line(&mut self, start: Point, end: Point) {
        let stroke = self.state.stroke_style.clone();
        let shape = SceneShape::Line(Line::new(start, end));
        self.draw_stroke_shadow(&stroke, &shape);
        let paint = self.state.stroke.clone();
        self.stroke_paint(&stroke, &paint, &shape, self.state.composite);
        self.operation_count += 1;
    }

    /// Fills an ellipse bounded by a rectangle.
    pub fn fill_ellipse(&mut self, rect: Rect) {
        let shape = SceneShape::Ellipse(Ellipse::from_rect(rect));
        self.draw_shape_shadow(&shape);
        let paint = self.state.fill.clone();
        self.fill_paint(&paint, &shape, self.state.composite);
        self.operation_count += 1;
    }

    /// Strokes an ellipse bounded by a rectangle.
    pub fn stroke_ellipse(&mut self, rect: Rect) {
        let stroke = self.state.stroke_style.clone();
        let shape = SceneShape::Ellipse(Ellipse::from_rect(rect));
        self.draw_stroke_shadow(&stroke, &shape);
        let paint = self.state.stroke.clone();
        self.stroke_paint(&stroke, &paint, &shape, self.state.composite);
        self.operation_count += 1;
    }

    /// Emits a fast-path solid sRGB butt-cap stroked circular arc if the
    /// current state and transform allow exact analytic GPU rendering.
    #[allow(clippy::cast_possible_truncation)]
    pub fn try_stroke_circular_arc(
        &mut self,
        center: Point,
        radius: f64,
        start_angle: f64,
        sweep_angle: f64,
    ) -> bool {
        if !self.state.composite.is_default()
            || self.state.drop_shadow.is_some()
            || self.state.style.is_some()
            || !self.state.stroke_style.dash_pattern.is_empty()
            || self.state.stroke_style.start_cap != Cap::Butt
            || self.state.stroke_style.end_cap != Cap::Butt
        {
            return false;
        }
        let line_width = self.state.stroke_style.width;
        if !radius.is_finite()
            || radius <= 0.0
            || !line_width.is_finite()
            || line_width <= 0.0
            || !start_angle.is_finite()
            || !sweep_angle.is_finite()
            || sweep_angle == 0.0
            || !center.x.is_finite()
            || !center.y.is_finite()
        {
            return false;
        }
        let PaintBrush::Solid(color) = self.state.stroke else {
            return false;
        };
        if !matches!(color.space, ColorSpace::Srgb) {
            return false;
        }
        let Some((scale, rotation)) = similarity_transform_scale_rotation(self.state.transform)
        else {
            return false;
        };
        let device_radius = radius * scale;
        let device_half_width = 0.5 * line_width * scale;
        if device_half_width >= device_radius {
            return false;
        }
        let device_center = self.state.transform * center;
        let alpha = (color.a * self.state.alpha).clamp(0.0, 1.0);
        self.ensure_layers_encoded();
        self.emit(SceneOp::CircularArc {
            center: (device_center.x as f32, device_center.y as f32),
            radius: device_radius as f32,
            half_width: device_half_width as f32,
            start_angle: (start_angle + rotation) as f32,
            sweep_angle: sweep_angle as f32,
            srgb: [color.r, color.g, color.b, alpha],
            filled: false,
        });
        self.operation_count += 1;
        true
    }

    /// Emits a fast-path solid sRGB filled circular pie wedge if the current
    /// state and transform allow exact analytic GPU rendering.
    #[allow(clippy::cast_possible_truncation)]
    pub fn try_fill_circular_pie(
        &mut self,
        center: Point,
        radius: f64,
        start_angle: f64,
        sweep_angle: f64,
    ) -> bool {
        if !self.state.composite.is_default()
            || self.state.drop_shadow.is_some()
            || self.state.style.is_some()
        {
            return false;
        }
        if !radius.is_finite()
            || radius <= 0.0
            || !start_angle.is_finite()
            || !sweep_angle.is_finite()
            || sweep_angle == 0.0
            || !center.x.is_finite()
            || !center.y.is_finite()
        {
            return false;
        }
        let PaintBrush::Solid(color) = self.state.fill else {
            return false;
        };
        if !matches!(color.space, ColorSpace::Srgb) {
            return false;
        }
        let Some((scale, rotation)) = similarity_transform_scale_rotation(self.state.transform)
        else {
            return false;
        };
        let device_center = self.state.transform * center;
        let alpha = (color.a * self.state.alpha).clamp(0.0, 1.0);
        self.ensure_layers_encoded();
        self.emit(SceneOp::CircularArc {
            center: (device_center.x as f32, device_center.y as f32),
            radius: (radius * scale) as f32,
            half_width: 0.0,
            start_angle: (start_angle + rotation) as f32,
            sweep_angle: sweep_angle as f32,
            srgb: [color.r, color.g, color.b, alpha],
            filled: true,
        });
        self.operation_count += 1;
        true
    }

    /// Fills a rounded rectangle analytically with independent corner radii.
    pub fn fill_rounded_rect(&mut self, rect: Rect, radii: RoundedRectRadii) {
        let shape = SceneShape::RoundedRect(RoundedRect::from_rect(rect, radii));
        self.draw_shape_shadow(&shape);
        let paint = self.state.fill.clone();
        self.fill_paint(&paint, &shape, self.state.composite);
        self.operation_count += 1;
    }

    /// Strokes a rounded rectangle analytically with independent corner radii.
    pub fn stroke_rounded_rect(&mut self, rect: Rect, radii: RoundedRectRadii, line_width: f64) {
        let mut stroke = self.state.stroke_style.clone();
        stroke.width = line_width;
        let shape = SceneShape::RoundedRect(RoundedRect::from_rect(rect, radii));
        self.draw_stroke_shadow(&stroke, &shape);
        let paint = self.state.stroke.clone();
        self.stroke_paint(&stroke, &paint, &shape, self.state.composite);
        self.operation_count += 1;
    }

    /// Draws a direct Phase B CSS box shadow (outer via native Cherenkov
    /// analytic `Draw::shadow`, inset via clipped inverted silhouette blur).
    ///
    /// # Panics
    ///
    /// Panics for non-finite geometry or negative blur radius.
    #[allow(
        clippy::too_many_arguments,
        reason = "matches the frozen Phase B CXX bridge box-shadow signature"
    )]
    pub fn draw_box_shadow(
        &mut self,
        rect: Rect,
        radii: RoundedRectRadii,
        offset_x: f64,
        offset_y: f64,
        blur_radius: f64,
        spread: f64,
        color: ColorF32,
        inset: bool,
    ) {
        assert!(
            offset_x.is_finite()
                && offset_y.is_finite()
                && blur_radius.is_finite()
                && blur_radius >= 0.0
                && spread.is_finite(),
            "WebCore supplied invalid Cherenkov box-shadow parameters"
        );
        let effective_color = color.multiply_alpha(self.state.alpha);
        if effective_color.a <= 0.0 {
            self.operation_count += 1;
            return;
        }
        self.ensure_layers_encoded();
        let rounded = RoundedRect::from_rect(rect, radii);
        if !inset {
            let shadow = Shadow::new(blur_radius / 2.0, effective_color.to_working())
                .offset(Vec2::new(offset_x, offset_y))
                .spread(spread);
            self.emit(SceneOp::Shadow {
                shape: SceneShape::RoundedRect(rounded),
                transform: self.state.transform,
                shadow,
            });
            self.operation_count += 1;
            return;
        }

        // Inset box shadow: render the inverted silhouette around the shrunk
        // inner hole, blur it, and clip strictly to the original rounded rect.
        let inner_rect = Rect::new(
            (rect.x0 + spread).min(rect.x1),
            (rect.y0 + spread).min(rect.y1),
            (rect.x1 - spread).max(rect.x0),
            (rect.y1 - spread).max(rect.y0),
        );
        let adjust_radius = |r: f64| (r - spread).max(0.0);
        let inner_radii = RoundedRectRadii::new(
            adjust_radius(radii.top_left),
            adjust_radius(radii.top_right),
            adjust_radius(radii.bottom_right),
            adjust_radius(radii.bottom_left),
        );
        let inner = RoundedRect::from_rect(inner_rect, inner_radii);
        let pad = blur_radius * 2.5 + offset_x.abs().max(offset_y.abs()) + spread.abs() + 4.0;
        let outer = rect.inflate(pad, pad);
        let mut source_shape: BezPath = outer.path_elements(PATH_FLATTEN_TOLERANCE).collect();
        source_shape.extend(inner.path_elements(PATH_FLATTEN_TOLERANCE));
        let source_transform = self.state.transform * Affine::translate((offset_x, offset_y));
        let clip_shape = SceneShape::RoundedRect(rounded).transformed(self.state.transform);
        let working = effective_color.to_working();

        if blur_radius == 0.0
            || filter_parameter((blur_radius / 2.0) * min_transform_scale(self.state.transform))
                == 0.0
        {
            self.emit(SceneOp::Clip {
                shape: clip_shape,
                children: vec![SceneOp::Fill {
                    shape: SceneShape::from_path(source_shape, true),
                    transform: source_transform,
                    paint: Paint::Solid(working),
                    blend: BlendMode::Normal,
                }],
            });
        } else {
            let sigma =
                filter_parameter((blur_radius / 2.0) * min_transform_scale(self.state.transform));
            self.emit(SceneOp::Clip {
                shape: clip_shape,
                children: vec![SceneOp::Group {
                    opacity: 1.0,
                    blend: SceneBlend::default(),
                    blur_sigma: Some(sigma),
                    children: vec![SceneOp::Fill {
                        shape: SceneShape::from_path(source_shape, true),
                        transform: source_transform,
                        paint: Paint::Solid(working),
                        blend: BlendMode::Normal,
                    }],
                }],
            });
        }
        self.operation_count += 1;
    }

    /// Records a direct Phase B glyph run rendered through Cherenkov's GPU
    /// glyph cache without path tessellation.
    ///
    /// # Panics
    ///
    /// Panics if `font_size`, `synthetic_oblique_skew`, or `synthetic_bold_px`
    /// is non-finite or `font_size <= 0.0`.
    pub fn draw_glyph_run(
        &mut self,
        font_id: u64,
        font_size: f32,
        glyphs: &[PositionedGlyph],
        variations: &[VariationSetting],
        synthetic_oblique_skew: f32,
        synthetic_bold_px: f32,
    ) {
        assert!(
            font_size.is_finite()
                && font_size > 0.0
                && synthetic_oblique_skew.is_finite()
                && synthetic_bold_px.is_finite()
                && synthetic_bold_px >= 0.0,
            "WebCore supplied invalid Cherenkov glyph-run parameters"
        );
        if glyphs.is_empty() {
            self.operation_count += 1;
            return;
        }
        self.ensure_layers_encoded();
        let paint = match &self.state.fill {
            PaintBrush::Solid(color) => {
                Paint::Solid(color.multiply_alpha(self.state.alpha).to_working())
            }
            PaintBrush::Gradient { paint, transform } => {
                apply_paint_alpha(paint.clone(), self.state.alpha).transformed(*transform)
            }
            PaintBrush::Pattern { .. } => {
                // Pattern fill on direct glyphs falls back to opaque black only
                // if explicitly unsupported; fail fast per AGENTS.md.
                panic!("Cherenkov direct glyph runs do not support external-pattern brushes");
            }
        };
        let blend = match self.state.composite {
            SceneBlend::Native(mode) => mode,
            SceneBlend::PlusDarker => {
                let op = SceneOp::GlyphRun {
                    font_id,
                    size: font_size,
                    glyphs: glyphs.to_vec(),
                    variations: variations.to_vec(),
                    oblique_skew: synthetic_oblique_skew,
                    bold_px: synthetic_bold_px,
                    transform: self.state.transform,
                    paint,
                    blend: BlendMode::Normal,
                };
                self.emit(SceneOp::Group {
                    opacity: 1.0,
                    blend: SceneBlend::PlusDarker,
                    blur_sigma: None,
                    children: vec![op],
                });
                self.operation_count += 1;
                return;
            }
        };
        self.emit(SceneOp::GlyphRun {
            font_id,
            size: font_size,
            glyphs: glyphs.to_vec(),
            variations: variations.to_vec(),
            oblique_skew: synthetic_oblique_skew,
            bold_px: synthetic_bold_px,
            transform: self.state.transform,
            paint,
            blend,
        });
        self.operation_count += 1;
    }

    /// Draws a GPU-resident external image with zero CPU readback.
    ///
    /// # Panics
    ///
    /// Panics for zero-sized destination rectangles, singular transforms, or
    /// unknown interpolation qualities.
    pub fn draw_external_image(&mut self, image: NativeImageDescriptor, draw: ExternalImageDraw) {
        let ExternalImageDraw {
            destination,
            image_transform,
            interpolation_quality,
            composite_operator,
            blend_mode,
        } = draw;
        assert!(
            destination.width().is_finite()
                && destination.height().is_finite()
                && destination.width() > 0.0
                && destination.height() > 0.0,
            "WebCore supplied an invalid Cherenkov external-image rectangle"
        );
        validate_interpolation_quality(interpolation_quality);
        if self.painting_drop_shadow().is_some() {
            self.draw_external_image_shadowed(
                image,
                destination,
                image_transform,
                interpolation_quality,
                composite_operator,
                blend_mode,
            );
            return;
        }
        let (clear_destination, composite_operator) =
            external_image_composition(image.format(), self.state.alpha, composite_operator);
        if clear_destination {
            self.clear_shape(&SceneShape::Rect(destination));
        }
        let external = Self::external_image(image);
        let image_transform = image_transform.affine();
        assert!(
            image_transform.determinant().is_finite() && image_transform.determinant() != 0.0,
            "WebCore supplied a singular Cherenkov external-image transform"
        );
        let image_to_device = self.state.transform * image_transform;
        let clip = SceneShape::Rect(destination).transformed(self.state.transform);
        let src_rect = Rect::new(
            0.0,
            0.0,
            f64::from(external.width.get()),
            f64::from(external.height.get()),
        );
        self.ensure_layers_encoded();
        self.emit(SceneOp::ExternalImage {
            image: external,
            clip,
            image_to_device,
            src_rect,
            cell_size: (src_rect.width(), src_rect.height()),
            repeat_x: false,
            repeat_y: false,
            interpolation_quality,
            alpha: self.state.alpha,
            blend: SceneBlend::from_webcore(composite_operator, blend_mode),
        });
        self.operation_count += 1;
    }

    /// Draws a persistent Cherenkov-cached image inside the batched vector stream.
    ///
    /// # Panics
    ///
    /// Panics for zero-sized destination rectangles, singular transforms, or
    /// unknown interpolation qualities.
    pub fn draw_cached_image(&mut self, draw: CachedImageDraw) {
        let CachedImageDraw {
            image_id,
            destination,
            image_transform,
            interpolation_quality,
            composite_operator,
            blend_mode,
            is_opaque,
        } = draw;
        assert!(
            destination.width().is_finite()
                && destination.height().is_finite()
                && destination.width() > 0.0
                && destination.height() > 0.0,
            "WebCore supplied an invalid Cherenkov cached-image rectangle"
        );
        validate_interpolation_quality(interpolation_quality);
        let format = if is_opaque {
            PixelFormat::Bgrx8
        } else {
            PixelFormat::Rgba8
        };
        let sampling = if interpolation_quality == 1 || interpolation_quality == 3 {
            Sampling::Nearest
        } else {
            Sampling::Linear
        };
        if self.painting_drop_shadow().is_some() {
            self.draw_cached_image_shadowed(draw, format, sampling);
            return;
        }
        let (clear_destination, composite_operator) =
            external_image_composition(format, self.state.alpha, composite_operator);
        if clear_destination {
            self.clear_shape(&SceneShape::Rect(destination));
        }
        let image_transform = image_transform.affine();
        assert!(
            image_transform.determinant().is_finite() && image_transform.determinant() != 0.0,
            "WebCore supplied a singular Cherenkov cached-image transform"
        );
        let image_to_device = self.state.transform * image_transform;
        let clip = SceneShape::Rect(destination).transformed(self.state.transform);
        self.ensure_layers_encoded();
        self.emit(SceneOp::CachedImage {
            source: CachedImageSource::Live(image_id),
            clip,
            image_to_device,
            extend_x: Extend::Pad,
            extend_y: Extend::Pad,
            sampling,
            alpha: self.state.alpha,
            blend: SceneBlend::from_webcore(composite_operator, blend_mode),
        });
        self.operation_count += 1;
    }

    fn draw_cached_image_shadowed(
        &mut self,
        draw: CachedImageDraw,
        format: PixelFormat,
        sampling: Sampling,
    ) {
        let shadow = self
            .painting_drop_shadow()
            .cloned()
            .expect("shadowed cached-image draw requires a painting drop shadow");
        let (clear_destination, composite_operator) =
            external_image_composition(format, self.state.alpha, draw.composite_operator);
        if clear_destination {
            self.clear_shape(&SceneShape::Rect(draw.destination));
        }
        let image_transform = draw.image_transform.affine();
        assert!(
            image_transform.determinant().is_finite() && image_transform.determinant() != 0.0,
            "WebCore supplied a singular Cherenkov cached-image transform"
        );
        let clip = SceneShape::Rect(draw.destination).transformed(self.state.transform);
        let clip_bbox = clip.to_bez_path().bounding_box();
        let source_program = SceneProgram {
            ops: vec![SceneOp::CachedImage {
                source: CachedImageSource::Live(draw.image_id),
                clip,
                image_to_device: self.state.transform * image_transform,
                extend_x: Extend::Pad,
                extend_y: Extend::Pad,
                sampling,
                alpha: self.state.alpha,
                blend: SceneBlend::default(),
            }],
        };

        let (offset, sigma) = self.shadow_device_offset_and_sigma(&shadow);
        let graph = ImageFilterGraph::linear(
            vec![ImageFilterOperation::DropShadow {
                sigma_x: filter_parameter(sigma),
                sigma_y: filter_parameter(sigma),
                offset_x: filter_parameter(offset.0),
                offset_y: filter_parameter(offset.1),
                color: Rgba8::from_srgb_f32(
                    shadow.color.r,
                    shadow.color.g,
                    shadow.color.b,
                    shadow.color.a,
                ),
                opacity: shadow.opacity * self.state.alpha,
            }],
            self.extent.rect(),
        );
        let blend = SceneBlend::from_webcore(composite_operator, draw.blend_mode);
        self.append_filtered_program(
            source_program,
            clip_bbox,
            graph,
            FilteredImagePlacement {
                base_transform: Affine::IDENTITY,
                blend,
                alpha: 1.0,
            },
        );
    }

    fn painting_drop_shadow(&self) -> Option<&DropShadow> {
        let shadow = self.state.drop_shadow.as_ref()?;
        if shadow.color.a <= 0.0 || (shadow.radius == 0.0 && shadow.offset == (0.0, 0.0)) {
            return None;
        }
        Some(shadow)
    }

    fn shadow_device_offset_and_sigma(&self, shadow: &DropShadow) -> ((f64, f64), f64) {
        if self.state.shadows_ignore_transforms {
            return (shadow.offset, shadow.radius / 2.0);
        }
        let coefficients = self.state.transform.as_coeffs();
        let offset = (
            coefficients[0] * shadow.offset.0 + coefficients[2] * shadow.offset.1,
            coefficients[1] * shadow.offset.0 + coefficients[3] * shadow.offset.1,
        );
        (
            offset,
            shadow.radius / 2.0 * min_transform_scale(self.state.transform),
        )
    }

    fn draw_external_image_shadowed(
        &mut self,
        image: NativeImageDescriptor,
        destination: Rect,
        image_transform: Transform2d,
        interpolation_quality: u8,
        composite_operator: u8,
        blend_mode: u8,
    ) {
        let shadow = self
            .painting_drop_shadow()
            .cloned()
            .expect("shadowed external-image draw requires a painting drop shadow");
        let (clear_destination, composite_operator) =
            external_image_composition(image.format(), self.state.alpha, composite_operator);
        if clear_destination {
            self.clear_shape(&SceneShape::Rect(destination));
        }
        let external = Self::external_image(image);
        let image_transform = image_transform.affine();
        assert!(
            image_transform.determinant().is_finite() && image_transform.determinant() != 0.0,
            "WebCore supplied a singular Cherenkov external-image transform"
        );
        let clip = SceneShape::Rect(destination).transformed(self.state.transform);
        let clip_bbox = clip.to_bez_path().bounding_box();
        let src_rect = Rect::new(
            0.0,
            0.0,
            f64::from(external.width.get()),
            f64::from(external.height.get()),
        );
        let source_program = SceneProgram {
            ops: vec![SceneOp::ExternalImage {
                image: external,
                clip,
                image_to_device: self.state.transform * image_transform,
                src_rect,
                cell_size: (src_rect.width(), src_rect.height()),
                repeat_x: false,
                repeat_y: false,
                interpolation_quality,
                alpha: self.state.alpha,
                blend: SceneBlend::default(),
            }],
        };

        let (offset, sigma) = self.shadow_device_offset_and_sigma(&shadow);
        let graph = ImageFilterGraph::linear(
            vec![ImageFilterOperation::DropShadow {
                sigma_x: filter_parameter(sigma),
                sigma_y: filter_parameter(sigma),
                offset_x: filter_parameter(offset.0),
                offset_y: filter_parameter(offset.1),
                color: Rgba8::from_srgb_f32(
                    shadow.color.r,
                    shadow.color.g,
                    shadow.color.b,
                    shadow.color.a,
                ),
                opacity: shadow.opacity * self.state.alpha,
            }],
            self.extent.rect(),
        );
        let blend = SceneBlend::from_webcore(composite_operator, blend_mode);
        self.append_filtered_program(
            source_program,
            clip_bbox,
            graph,
            FilteredImagePlacement {
                base_transform: Affine::IDENTITY,
                blend,
                alpha: 1.0,
            },
        );
    }

    /// Draws a GPU-resident external image through a validated SVG filter graph.
    ///
    /// # Panics
    ///
    /// Panics when geometry, transforms, image metadata, or a filter operation
    /// violates the typed contract.
    pub fn draw_external_filter_graph(
        &mut self,
        image: NativeImageDescriptor,
        source_rect: Rect,
        image_transform: Transform2d,
        interpolation_quality: u8,
        graph: ImageFilterGraph,
    ) {
        assert!(
            source_rect.width().is_finite()
                && source_rect.height().is_finite()
                && source_rect.width() > 0.0
                && source_rect.height() > 0.0,
            "WebCore supplied an invalid Cherenkov filtered-image source rectangle"
        );
        assert!(
            !graph.nodes.is_empty(),
            "WebCore supplied an empty Cherenkov image-filter pipeline"
        );
        assert!(
            self.state.drop_shadow.is_none(),
            "WebCore requested a filtered Cherenkov image with a graphics-state drop shadow"
        );
        graph.validate();
        validate_interpolation_quality(interpolation_quality);

        let external = Self::external_image(image);
        let image_transform = image_transform.affine();
        assert!(
            image_transform.determinant().is_finite() && image_transform.determinant() != 0.0,
            "WebCore supplied a singular Cherenkov filtered-image transform"
        );
        let full_src = Rect::new(
            0.0,
            0.0,
            f64::from(external.width.get()),
            f64::from(external.height.get()),
        );
        let source_program = SceneProgram {
            ops: vec![SceneOp::ExternalImage {
                image: external,
                clip: SceneShape::Rect(source_rect),
                image_to_device: image_transform,
                src_rect: full_src,
                cell_size: (full_src.width(), full_src.height()),
                repeat_x: false,
                repeat_y: false,
                interpolation_quality,
                alpha: 1.0,
                blend: SceneBlend::default(),
            }],
        };

        let placement = FilteredImagePlacement {
            base_transform: self.state.transform,
            blend: self.state.composite,
            alpha: self.state.alpha,
        };
        self.append_filtered_program(source_program, source_rect, graph, placement);
    }

    fn append_filtered_program(
        &mut self,
        mut source_program: SceneProgram,
        source_rect: Rect,
        mut graph: ImageFilterGraph,
        placement: FilteredImagePlacement,
    ) {
        let page = self.extent.rect();
        let capture = if graph
            .nodes
            .iter()
            .any(|node| node.operation.requires_extended_source_capture())
        {
            page.union(source_rect)
        } else {
            page
        };
        let capture = Rect::new(
            capture.x0.floor(),
            capture.y0.floor(),
            capture.x1.ceil(),
            capture.y1.ceil(),
        );
        let capture_extent = PageExtent::new(capture.width(), capture.height())
            .expect("validated Cherenkov external-filter capture extent");
        let (capture_width, capture_height) = capture_extent.pixel_size();
        if capture.x0 != 0.0 || capture.y0 != 0.0 {
            source_program = source_program.translated((-capture.x0, -capture.y0));
            graph.translate_spatial_origin((capture.x0, capture.y0));
        }
        let output_transform = if capture.x0 == 0.0 && capture.y0 == 0.0 {
            placement.base_transform
        } else {
            placement.base_transform * Affine::translate((capture.x0, capture.y0))
        };
        let index = self.filtered_images.len();
        self.filtered_images.push(FilteredImage {
            width: capture_width,
            height: capture_height,
            program: source_program,
            graph,
        });
        let clip = SceneShape::Rect(page).transformed(placement.base_transform);
        self.ensure_layers_encoded();
        self.emit(SceneOp::FilteredImage {
            index,
            clip: Some(clip),
            output_transform,
            alpha: placement.alpha,
            blend: placement.blend,
        });
        self.operation_count += 1;
    }

    /// Draws a repeated, transformed external-image tile with zero CPU readback.
    ///
    /// # Panics
    ///
    /// Panics for malformed geometry, a singular pattern transform, an unknown
    /// interpolation quality, or an active drop shadow.
    pub fn draw_external_image_pattern(
        &mut self,
        image: NativeImageDescriptor,
        pattern: ExternalImagePattern,
    ) {
        let ExternalImagePattern {
            destination,
            tile,
            pattern_transform,
            phase,
            spacing,
            interpolation_quality,
            composite_operator,
            blend_mode,
        } = pattern;
        let width = image.width;
        let height = image.height;
        let image_width = f64::from(width.get());
        let image_height = f64::from(height.get());
        if !pattern_covers_area(destination, tile, phase, spacing, image_width, image_height) {
            self.operation_count += 1;
            return;
        }
        assert!(
            self.state.drop_shadow.is_none(),
            "WebCore requested a Cherenkov image pattern with a drop shadow"
        );
        validate_interpolation_quality(interpolation_quality);
        let pattern_affine = pattern_transform.affine();
        let cell = PatternCell::new(tile, pattern_affine, spacing);
        let transformed_tile_origin = pattern_affine * Point::new(tile.x0, tile.y0);
        let tile_to_user = Affine::translate((
            phase.x + transformed_tile_origin.x,
            phase.y + transformed_tile_origin.y,
        )) * pattern_affine;
        let image_to_device = self.state.transform * tile_to_user;
        let external = Self::external_image(image);
        let blend = SceneBlend::from_webcore(composite_operator, blend_mode);
        let clip = SceneShape::Rect(destination).transformed(self.state.transform);
        self.ensure_layers_encoded();
        let effective_blend = match blend {
            SceneBlend::Native(BlendMode::Clear) => {
                self.clear_shape(&SceneShape::Rect(destination));
                self.operation_count += 1;
                return;
            }
            SceneBlend::Native(BlendMode::Src) => {
                self.clear_shape(&SceneShape::Rect(destination));
                SceneBlend::Native(BlendMode::Normal)
            }
            other => other,
        };
        self.emit(SceneOp::ExternalImage {
            image: external,
            clip,
            image_to_device,
            src_rect: tile,
            cell_size: (cell.width, cell.height),
            repeat_x: true,
            repeat_y: true,
            interpolation_quality,
            alpha: self.state.alpha,
            blend: effective_blend,
        });
        self.operation_count += 1;
    }

    fn external_image(descriptor: NativeImageDescriptor) -> ExternalImage {
        ExternalImage {
            native_handle: ExternalImageHandle::retain(descriptor),
            width: descriptor.width,
            height: descriptor.height,
            format: descriptor.format,
        }
    }

    fn draw_shape_shadow(&mut self, shape: &SceneShape) {
        self.draw_shape_shadow_with_geometry(shape, self.current_paint_geometry());
    }

    fn draw_shape_shadow_with_geometry(&mut self, shape: &SceneShape, geometry: PaintGeometry) {
        let Some(shadow) = self.shadow_paint_with_geometry(geometry) else {
            return;
        };
        self.ensure_layers_encoded();
        let working = shadow.color.to_working();
        if !shadow.requires_blur {
            self.emit(SceneOp::Fill {
                shape: shape.clone(),
                transform: shadow.transform,
                paint: Paint::Solid(working),
                blend: BlendMode::Normal,
            });
            return;
        }

        if matches!(shape, SceneShape::Rect(_) | SceneShape::RoundedRect(_))
            && let Some((scale, _)) = similarity_transform_scale_rotation(shadow.transform)
            && scale > 1e-6
        {
            self.emit(SceneOp::Shadow {
                shape: shape.clone(),
                transform: shadow.transform,
                shadow: Shadow::new(shadow.sigma / scale, working),
            });
            return;
        }

        let source_program = SceneProgram {
            ops: vec![SceneOp::Fill {
                shape: shape.clone(),
                transform: shadow.transform,
                paint: Paint::Solid(working),
                blend: BlendMode::Normal,
            }],
        };
        self.append_blurred_shadow(source_program, shadow.sigma);
    }

    fn draw_stroke_shadow(&mut self, stroke: &Stroke, shape: &SceneShape) {
        self.draw_stroke_shadow_with_geometry(stroke, shape, self.current_paint_geometry());
    }

    fn draw_stroke_shadow_with_geometry(
        &mut self,
        stroke: &Stroke,
        shape: &SceneShape,
        geometry: PaintGeometry,
    ) {
        let Some(shadow) = self.shadow_paint_with_geometry(geometry) else {
            return;
        };
        self.ensure_layers_encoded();
        let working = shadow.color.to_working();
        if !shadow.requires_blur {
            self.emit(SceneOp::Stroke {
                shape: shape.clone(),
                transform: shadow.transform,
                stroke: stroke.clone(),
                paint: Paint::Solid(working),
                blend: BlendMode::Normal,
            });
            return;
        }

        let source_program = SceneProgram {
            ops: vec![SceneOp::Stroke {
                shape: shape.clone(),
                transform: shadow.transform,
                stroke: stroke.clone(),
                paint: Paint::Solid(working),
                blend: BlendMode::Normal,
            }],
        };
        self.append_blurred_shadow(source_program, shadow.sigma);
    }

    fn shadow_paint_with_geometry(&self, geometry: PaintGeometry) -> Option<ShadowPaint> {
        let shadow = self.state.drop_shadow.as_ref()?;
        assert!(
            self.state.composite.is_default(),
            "WebCore requested a Cherenkov shadow with non-default compositing"
        );
        if shadow.color.a <= 0.0 || (shadow.radius == 0.0 && shadow.offset == (0.0, 0.0)) {
            return None;
        }
        let (transform, sigma) = self.shadow_transform_and_sigma(shadow, geometry.shape_transform);
        Some(ShadowPaint {
            transform,
            sigma,
            color: shadow
                .color
                .multiply_alpha(shadow.opacity * self.state.alpha),
            requires_blur: shadow.radius != 0.0,
        })
    }

    fn append_blurred_shadow(&mut self, source: SceneProgram, sigma: f64) {
        let sigma = filter_parameter(sigma);
        if sigma <= 0.0 {
            for op in source.ops {
                self.emit(op);
            }
            return;
        }
        self.emit(SceneOp::Group {
            opacity: 1.0,
            blend: SceneBlend::default(),
            blur_sigma: Some(sigma),
            children: source.ops,
        });
    }

    fn shadow_transform_and_sigma(
        &self,
        shadow: &DropShadow,
        shape_transform: Affine,
    ) -> (Affine, f64) {
        let offset = Affine::translate((shadow.offset.0, shadow.offset.1));
        if self.state.shadows_ignore_transforms {
            return (offset * shape_transform, shadow.radius / 2.0);
        }
        (
            shape_transform * offset,
            shadow.radius / 2.0 * min_transform_scale(shape_transform),
        )
    }

    /// Draws the active drop shadow inside the active hole path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active or compositing is non-default.
    pub fn draw_inset_shadow(&mut self, outer: Rect) {
        let hole = self.take_path();
        let Some(shadow) = self.state.drop_shadow.clone() else {
            self.operation_count += 1;
            return;
        };
        assert!(
            self.state.composite.is_default(),
            "WebCore requested a Cherenkov inset shadow with non-default compositing"
        );
        if shadow.color.a <= 0.0 {
            self.operation_count += 1;
            return;
        }

        let mut source_shape: BezPath = outer.path_elements(PATH_FLATTEN_TOLERANCE).collect();
        source_shape.extend(hole.clone());
        let (source_transform, sigma) =
            self.shadow_transform_and_sigma(&shadow, self.state.transform);
        let working = shadow
            .color
            .multiply_alpha(shadow.opacity * self.state.alpha)
            .to_working();
        let mut clip_path = hole;
        clip_path.apply_affine(self.state.transform);
        let clip_shape = SceneShape::from_path(clip_path, false);
        self.ensure_layers_encoded();
        if shadow.radius == 0.0 || filter_parameter(sigma) == 0.0 {
            self.emit(SceneOp::Clip {
                shape: clip_shape,
                children: vec![SceneOp::Fill {
                    shape: SceneShape::from_path(source_shape, true),
                    transform: source_transform,
                    paint: Paint::Solid(working),
                    blend: BlendMode::Normal,
                }],
            });
        } else {
            self.emit(SceneOp::Clip {
                shape: clip_shape,
                children: vec![SceneOp::Group {
                    opacity: 1.0,
                    blend: SceneBlend::default(),
                    blur_sigma: Some(filter_parameter(sigma)),
                    children: vec![SceneOp::Fill {
                        shape: SceneShape::from_path(source_shape, true),
                        transform: source_transform,
                        paint: Paint::Solid(working),
                        blend: BlendMode::Normal,
                    }],
                }],
            });
        }
        self.operation_count += 1;
    }

    /// Begins a path that must be consumed by a fill, stroke, or clip command.
    ///
    /// # Panics
    ///
    /// Panics when another path is already active.
    pub fn begin_path(&mut self) {
        assert!(
            self.current_path.is_none(),
            "WebCore began a Cherenkov path while another path was active"
        );
        self.current_path = Some(BezPath::new());
    }

    /// Moves the active path cursor.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn path_move_to(&mut self, point: Point) {
        self.path().move_to(point);
    }

    /// Adds a line to the active path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn path_line_to(&mut self, point: Point) {
        self.path().line_to(point);
    }

    /// Adds a quadratic Bezier segment to the active path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn path_quad_to(&mut self, control: Point, end: Point) {
        self.path().quad_to(control, end);
    }

    /// Adds a cubic Bezier segment to the active path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn path_curve_to(&mut self, control1: Point, control2: Point, end: Point) {
        self.path().curve_to(control1, control2, end);
    }

    /// Closes the active path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn path_close(&mut self) {
        self.path().close_path();
    }

    /// Fills and consumes the active path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn fill_path(&mut self, even_odd: bool) {
        let path = self.take_path();
        let shape = SceneShape::from_path(path, even_odd);
        if self.state.drop_shadow.is_none()
            && let SceneBlend::Native(blend) = self.state.composite
            && !matches!(blend, BlendMode::Clear | BlendMode::Src)
        {
            match &self.state.fill {
                PaintBrush::Solid(color) => {
                    let working = color.multiply_alpha(self.state.alpha).to_working();
                    let transform = self.state.transform;
                    self.ensure_layers_encoded();
                    self.emit(SceneOp::Fill {
                        shape,
                        transform,
                        paint: Paint::Solid(working),
                        blend,
                    });
                    self.operation_count += 1;
                    return;
                }
                PaintBrush::Gradient { paint, transform } => {
                    let geometry = self.current_paint_geometry();
                    let brush_transform = geometry
                        .corrected_brush_transform(Some(*transform))
                        .unwrap_or(Affine::IDENTITY);
                    let paint = apply_paint_alpha(paint.clone(), self.state.alpha)
                        .transformed(brush_transform);
                    self.ensure_layers_encoded();
                    self.emit(SceneOp::Fill {
                        shape,
                        transform: geometry.shape_transform,
                        paint,
                        blend,
                    });
                    self.operation_count += 1;
                    return;
                }
                PaintBrush::Pattern { .. } => {}
            }
        }
        self.draw_shape_shadow(&shape);
        let paint = self.state.fill.clone();
        self.fill_paint(&paint, &shape, self.state.composite);
        self.operation_count += 1;
    }

    /// Fills a glyph outline after canonicalizing equivalent text origins.
    pub fn fill_glyph_path(&mut self) {
        let mut path = self.take_path();
        let geometry = self.canonicalize_glyph_path(&mut path);
        let shape = SceneShape::from_path(path, false);
        self.draw_shape_shadow_with_geometry(&shape, geometry);
        let paint = self.state.fill.clone();
        self.fill_paint_with_geometry(&paint, &shape, self.state.composite, geometry);
        self.operation_count += 1;
    }

    /// Strokes and consumes the active path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn stroke_path(&mut self) {
        let path = self.take_path();
        let shape = SceneShape::from_path(path, false);
        if self.state.drop_shadow.is_none()
            && let SceneBlend::Native(blend) = self.state.composite
            && !matches!(blend, BlendMode::Clear | BlendMode::Src)
            && let PaintBrush::Solid(color) = self.state.stroke
        {
            let working = color.multiply_alpha(self.state.alpha).to_working();
            let transform = self.state.transform;
            let stroke = self.state.stroke_style.clone();
            self.ensure_layers_encoded();
            self.emit(SceneOp::Stroke {
                shape,
                transform,
                stroke,
                paint: Paint::Solid(working),
                blend,
            });
            self.operation_count += 1;
            return;
        }
        let stroke = self.state.stroke_style.clone();
        self.draw_stroke_shadow(&stroke, &shape);
        let paint = self.state.stroke.clone();
        self.stroke_paint(&stroke, &paint, &shape, self.state.composite);
        self.operation_count += 1;
    }

    /// Strokes a glyph outline after canonicalizing equivalent text origins.
    pub fn stroke_glyph_path(&mut self) {
        let mut path = self.take_path();
        let geometry = self.canonicalize_glyph_path(&mut path);
        let shape = SceneShape::from_path(path, false);
        let stroke = self.state.stroke_style.clone();
        self.draw_stroke_shadow_with_geometry(&stroke, &shape, geometry);
        let paint = self.state.stroke.clone();
        self.stroke_paint_with_geometry(&stroke, &paint, &shape, self.state.composite, geometry);
        self.operation_count += 1;
    }

    /// Clips and consumes the active path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn clip_path(&mut self, even_odd: bool) {
        let mut path = self.take_path();
        let transform = self.state.transform;
        let det = transform.determinant();
        if transform != Affine::IDENTITY && det.is_finite() && det.abs() > 1e-12 {
            // Preserve the local unrotated path alongside its clip transform so
            // canonical path-mask caching and clip+fill-rect collapsing stay
            // invariant under per-frame rotations (e.g. SVG clip-path particles).
            self.push_clip_with_transform(SceneShape::from_path(path, even_odd), transform);
        } else {
            path.apply_affine(transform);
            self.push_clip(SceneShape::from_path(path, even_odd));
        }
        self.operation_count += 1;
    }

    /// Closes the current Cherenkov encoding for GPU submission while
    /// preserving logical graphics state and clip state for the next batch.
    ///
    /// # Panics
    ///
    /// Panics when a path or transparency layer crosses a submission boundary.
    #[must_use]
    pub fn take_submission_scene(&mut self) -> Self {
        assert!(
            self.current_path.is_none(),
            "WebCore submitted a Cherenkov scene with an unconsumed path"
        );
        assert!(
            !self.layers.iter().any(|layer| {
                matches!(
                    layer,
                    LayerKind::Transparency { .. } | LayerKind::FilteredTransparency { .. }
                )
            }),
            "WebCore submitted a Cherenkov scene inside a transparency layer"
        );
        let layers = self.layers.clone();
        self.close_layers();
        let scopes = std::mem::replace(&mut self.scopes, vec![OpenScope::Root { ops: Vec::new() }]);
        self.layers = layers;
        self.reopen_layers();
        self.operation_count = 0;
        Self {
            scopes,
            extent: self.extent,
            state: GraphicsState::default(),
            saved_states: Vec::new(),
            layers: Vec::new(),
            filtered_transparency_layers: Vec::new(),
            current_path: None,
            filtered_images: std::mem::take(&mut self.filtered_images),
            operation_count: 0,
        }
    }

    /// Clears a rectangle using Porter-Duff clear composition.
    pub fn clear_rect(&mut self, rect: Rect) {
        self.clear_shape(&SceneShape::Rect(rect));
        self.operation_count += 1;
    }

    /// Consumes the scene and returns the compiled submission for GPU execution.
    ///
    /// # Panics
    ///
    /// Panics if a path or filtered transparency layer remains open.
    #[must_use]
    pub fn finish_submission(mut self) -> SceneSubmission {
        assert!(
            self.current_path.is_none(),
            "WebCore finished a Cherenkov scene with an unconsumed path"
        );
        assert!(
            self.filtered_transparency_layers.is_empty(),
            "WebCore finished a Cherenkov scene inside a filtered transparency layer"
        );
        self.close_layers();
        let program = Self::finalize_scopes(self.scopes);
        SceneSubmission {
            extent: self.extent,
            program,
            filtered_images: self.filtered_images,
        }
    }

    fn clear_shape(&mut self, shape: &SceneShape) {
        self.clear_shape_with_geometry(shape, self.current_paint_geometry());
    }

    fn clear_shape_with_geometry(&mut self, shape: &SceneShape, geometry: PaintGeometry) {
        if self.layers.is_empty()
            && self.filtered_transparency_layers.is_empty()
            && self.scopes.len() == 1
            && let SceneShape::Rect(rect) = shape
        {
            let coeffs = geometry.shape_transform.as_coeffs();
            let axis_aligned = (coeffs[1].abs() <= 1e-6 && coeffs[2].abs() <= 1e-6)
                || (coeffs[0].abs() <= 1e-6 && coeffs[3].abs() <= 1e-6);
            if axis_aligned {
                let p0 = geometry.shape_transform * Point::new(rect.x0, rect.y0);
                let p1 = geometry.shape_transform * Point::new(rect.x1, rect.y1);
                let covered = Rect::from_points(p0, p1);
                let page = self.extent.rect();
                if covered.x0 <= page.x0 + 1e-5
                    && covered.y0 <= page.y0 + 1e-5
                    && covered.x1 >= page.x1 - 1e-5
                    && covered.y1 >= page.y1 - 1e-5
                {
                    self.scopes[0].ops_mut().clear();
                    self.filtered_images.clear();
                }
            }
        }
        self.ensure_layers_encoded();
        self.emit(SceneOp::Clear {
            shape: shape.clone(),
            transform: geometry.shape_transform,
        });
    }

    fn clear_stroke_with_geometry(
        &mut self,
        stroke: &Stroke,
        shape: &SceneShape,
        geometry: PaintGeometry,
    ) {
        self.ensure_layers_encoded();
        self.emit(SceneOp::ClearStroke {
            shape: shape.clone(),
            stroke: stroke.clone(),
            transform: geometry.shape_transform,
        });
    }

    fn path(&mut self) -> &mut BezPath {
        self.current_path
            .as_mut()
            .expect("WebCore emitted a Cherenkov path command without an active path")
    }

    fn take_path(&mut self) -> BezPath {
        self.current_path
            .take()
            .expect("WebCore consumed a Cherenkov path without an active path")
    }

    const fn current_paint_geometry(&self) -> PaintGeometry {
        PaintGeometry::current(self.state.transform)
    }

    fn canonicalize_glyph_path(&self, path: &mut BezPath) -> PaintGeometry {
        if self.state.transform.determinant() == 0.0 {
            return self.current_paint_geometry();
        }
        path.apply_affine(self.state.transform);
        let bounds = path.bounding_box();
        if bounds.is_zero_area() {
            return PaintGeometry::current(Affine::IDENTITY);
        }
        let origin = (bounds.x0.floor(), bounds.y0.floor());
        let canonicalize_point = |point: &mut Point| {
            point.x = ((point.x - origin.0) * GLYPH_SUBPIXEL_STEPS_PER_DEVICE_PIXEL).round()
                / GLYPH_SUBPIXEL_STEPS_PER_DEVICE_PIXEL;
            point.y = ((point.y - origin.1) * GLYPH_SUBPIXEL_STEPS_PER_DEVICE_PIXEL).round()
                / GLYPH_SUBPIXEL_STEPS_PER_DEVICE_PIXEL;
        };
        for element in path.elements_mut() {
            match element {
                PathEl::MoveTo(point) | PathEl::LineTo(point) => canonicalize_point(point),
                PathEl::QuadTo(control, end) => {
                    canonicalize_point(control);
                    canonicalize_point(end);
                }
                PathEl::CurveTo(control1, control2, end) => {
                    canonicalize_point(control1);
                    canonicalize_point(control2);
                    canonicalize_point(end);
                }
                PathEl::ClosePath => {}
            }
        }
        let mut coefficients = Affine::translate(origin).as_coeffs();
        for translation in &mut coefficients[4..] {
            *translation = (*translation * GLYPH_SUBPIXEL_STEPS_PER_DEVICE_PIXEL).round()
                / GLYPH_SUBPIXEL_STEPS_PER_DEVICE_PIXEL;
        }
        let shape_transform = Affine::new(coefficients);
        PaintGeometry {
            shape_transform,
            brush_correction: shape_transform.inverse() * self.state.transform,
        }
    }

    fn fill_paint(&mut self, paint: &PaintBrush, shape: &SceneShape, composite: SceneBlend) {
        self.fill_paint_with_geometry(paint, shape, composite, self.current_paint_geometry());
    }

    fn fill_paint_with_geometry(
        &mut self,
        paint: &PaintBrush,
        shape: &SceneShape,
        composite: SceneBlend,
        geometry: PaintGeometry,
    ) {
        self.ensure_layers_encoded();
        match paint {
            PaintBrush::Solid(color) => {
                let effective = color.multiply_alpha(self.state.alpha);
                let is_opaque = effective.a >= 1.0;
                self.fill_vector_with_geometry(
                    Paint::Solid(effective.to_working()),
                    is_opaque,
                    shape,
                    composite,
                    geometry,
                );
            }
            PaintBrush::Gradient { paint, transform } => {
                let brush_transform = geometry
                    .corrected_brush_transform(Some(*transform))
                    .unwrap_or(Affine::IDENTITY);
                let paint =
                    apply_paint_alpha(paint.clone(), self.state.alpha).transformed(brush_transform);
                self.fill_vector_with_geometry(paint, false, shape, composite, geometry);
            }
            PaintBrush::Pattern {
                image,
                image_to_user,
                repeat_x,
                repeat_y,
                interpolation_quality,
            } => {
                let image_to_device =
                    geometry.shape_transform * geometry.brush_correction * *image_to_user;
                assert!(
                    image_to_device.determinant().is_finite(),
                    "WebCore supplied a non-finite Cherenkov brush-pattern transform"
                );
                if image_to_device.determinant() == 0.0 {
                    return;
                }
                let effective_blend = match composite {
                    SceneBlend::Native(BlendMode::Clear) => {
                        self.clear_shape_with_geometry(shape, geometry);
                        return;
                    }
                    SceneBlend::Native(BlendMode::Src) => {
                        self.clear_shape_with_geometry(shape, geometry);
                        SceneBlend::Native(BlendMode::Normal)
                    }
                    other => other,
                };
                let src_rect = Rect::new(
                    0.0,
                    0.0,
                    f64::from(image.width.get()),
                    f64::from(image.height.get()),
                );
                let clip = shape.transformed(geometry.shape_transform);
                self.emit(SceneOp::ExternalImage {
                    image: image.clone(),
                    clip,
                    image_to_device,
                    src_rect,
                    cell_size: (src_rect.width(), src_rect.height()),
                    repeat_x: *repeat_x,
                    repeat_y: *repeat_y,
                    interpolation_quality: *interpolation_quality,
                    alpha: self.state.alpha,
                    blend: effective_blend,
                });
            }
        }
    }

    fn fill_vector_with_geometry(
        &mut self,
        paint: Paint,
        is_opaque_solid: bool,
        shape: &SceneShape,
        composite: SceneBlend,
        geometry: PaintGeometry,
    ) {
        match composite {
            SceneBlend::Native(BlendMode::Clear) => {
                self.clear_shape_with_geometry(shape, geometry);
            }
            SceneBlend::Native(BlendMode::Src) => {
                if !is_opaque_solid {
                    self.clear_shape_with_geometry(shape, geometry);
                }
                self.emit(SceneOp::Fill {
                    shape: shape.clone(),
                    transform: geometry.shape_transform,
                    paint,
                    blend: BlendMode::Normal,
                });
            }
            SceneBlend::Native(blend) => {
                self.emit(SceneOp::Fill {
                    shape: shape.clone(),
                    transform: geometry.shape_transform,
                    paint,
                    blend,
                });
            }
            SceneBlend::PlusDarker => {
                self.emit(SceneOp::Group {
                    opacity: 1.0,
                    blend: SceneBlend::PlusDarker,
                    blur_sigma: None,
                    children: vec![SceneOp::Fill {
                        shape: shape.clone(),
                        transform: geometry.shape_transform,
                        paint,
                        blend: BlendMode::Normal,
                    }],
                });
            }
        }
    }

    fn stroke_paint(
        &mut self,
        stroke: &Stroke,
        paint: &PaintBrush,
        shape: &SceneShape,
        composite: SceneBlend,
    ) {
        self.stroke_paint_with_geometry(
            stroke,
            paint,
            shape,
            composite,
            self.current_paint_geometry(),
        );
    }

    fn stroke_paint_with_geometry(
        &mut self,
        stroke: &Stroke,
        paint: &PaintBrush,
        shape: &SceneShape,
        composite: SceneBlend,
        geometry: PaintGeometry,
    ) {
        self.ensure_layers_encoded();
        match paint {
            PaintBrush::Solid(color) => {
                let working = color.multiply_alpha(self.state.alpha).to_working();
                self.stroke_vector_with_geometry(
                    stroke,
                    Paint::Solid(working),
                    shape,
                    composite,
                    geometry,
                );
            }
            PaintBrush::Gradient { paint, transform } => {
                let brush_transform = geometry
                    .corrected_brush_transform(Some(*transform))
                    .unwrap_or(Affine::IDENTITY);
                let paint =
                    apply_paint_alpha(paint.clone(), self.state.alpha).transformed(brush_transform);
                self.stroke_vector_with_geometry(stroke, paint, shape, composite, geometry);
            }
            PaintBrush::Pattern {
                image,
                image_to_user,
                repeat_x,
                repeat_y,
                interpolation_quality,
            } => {
                let image_to_device =
                    geometry.shape_transform * geometry.brush_correction * *image_to_user;
                assert!(
                    image_to_device.determinant().is_finite(),
                    "WebCore supplied a non-finite Cherenkov brush-pattern transform"
                );
                if image_to_device.determinant() == 0.0 {
                    return;
                }
                let effective_blend = match composite {
                    SceneBlend::Native(BlendMode::Clear) => {
                        self.clear_stroke_with_geometry(stroke, shape, geometry);
                        return;
                    }
                    SceneBlend::Native(BlendMode::Src) => {
                        self.clear_stroke_with_geometry(stroke, shape, geometry);
                        SceneBlend::Native(BlendMode::Normal)
                    }
                    other => other,
                };
                self.emit(SceneOp::ExternalPatternStroke {
                    image: image.clone(),
                    image_to_device,
                    repeat_x: *repeat_x,
                    repeat_y: *repeat_y,
                    interpolation_quality: *interpolation_quality,
                    shape: shape.clone(),
                    stroke: stroke.clone(),
                    transform: geometry.shape_transform,
                    alpha: self.state.alpha,
                    blend: effective_blend,
                });
            }
        }
    }

    fn stroke_vector_with_geometry(
        &mut self,
        stroke: &Stroke,
        paint: Paint,
        shape: &SceneShape,
        composite: SceneBlend,
        geometry: PaintGeometry,
    ) {
        match composite {
            SceneBlend::Native(BlendMode::Clear) => {
                self.clear_stroke_with_geometry(stroke, shape, geometry);
            }
            SceneBlend::Native(BlendMode::Src) => {
                self.clear_stroke_with_geometry(stroke, shape, geometry);
                self.emit(SceneOp::Stroke {
                    shape: shape.clone(),
                    transform: geometry.shape_transform,
                    stroke: stroke.clone(),
                    paint,
                    blend: BlendMode::Normal,
                });
            }
            SceneBlend::Native(blend) => {
                self.emit(SceneOp::Stroke {
                    shape: shape.clone(),
                    transform: geometry.shape_transform,
                    stroke: stroke.clone(),
                    paint,
                    blend,
                });
            }
            SceneBlend::PlusDarker => {
                self.emit(SceneOp::Group {
                    opacity: 1.0,
                    blend: SceneBlend::PlusDarker,
                    blur_sigma: None,
                    children: vec![SceneOp::Stroke {
                        shape: shape.clone(),
                        transform: geometry.shape_transform,
                        stroke: stroke.clone(),
                        paint,
                        blend: BlendMode::Normal,
                    }],
                });
            }
        }
    }

    fn push_clip(&mut self, shape: SceneShape) {
        self.push_clip_with_transform(shape, Affine::IDENTITY);
    }

    fn push_clip_with_transform(&mut self, shape: SceneShape, transform: Affine) {
        self.layers.push(LayerKind::Clip {
            shape,
            transform,
            encoded: false,
        });
    }

    fn ensure_layers_encoded(&mut self) {
        for layer in &mut self.layers {
            if let LayerKind::Clip {
                shape,
                transform,
                encoded,
            } = layer
            {
                if *encoded {
                    continue;
                }
                self.scopes.push(OpenScope::Clip {
                    shape: shape.clone(),
                    transform: *transform,
                    ops: Vec::new(),
                });
                *encoded = true;
            }
        }
    }

    fn close_layers(&mut self) {
        while let Some(layer) = self.layers.pop() {
            self.close_layer(&layer);
        }
    }

    fn close_layer(&mut self, layer: &LayerKind) {
        if matches!(layer, LayerKind::Clip { encoded: false, .. }) {
            return;
        }
        self.pop_scope();
    }

    fn pop_scope(&mut self) {
        let closed = self
            .scopes
            .pop()
            .expect("Cherenkov scope stack underflowed");
        let parent = self
            .scopes
            .last_mut()
            .expect("Cherenkov root scope missing");
        match closed {
            OpenScope::Root { .. } => {
                panic!("Cherenkov attempted to pop root scope");
            }
            OpenScope::Clip {
                shape,
                transform,
                ops,
            } => {
                emit_closed_clip(parent.ops_mut(), shape, transform, ops);
            }
            OpenScope::Group {
                opacity,
                blend,
                blur_sigma,
                ops,
            } => {
                let keep_empty = matches!(blend, SceneBlend::Native(m) if m.is_destructive());
                if !ops.is_empty() || keep_empty {
                    parent.ops_mut().push(SceneOp::Group {
                        opacity,
                        blend,
                        blur_sigma,
                        children: ops,
                    });
                }
            }
            OpenScope::ImageMask {
                image,
                image_transform,
                clip,
                ops,
            } => {
                if !ops.is_empty() {
                    parent.ops_mut().push(SceneOp::ImageMask {
                        image,
                        image_transform,
                        clip,
                        children: ops,
                    });
                }
            }
        }
    }

    fn reopen_layers(&mut self) {
        for layer in &mut self.layers {
            assert!(
                !matches!(
                    layer,
                    LayerKind::Transparency { .. } | LayerKind::FilteredTransparency { .. }
                ),
                "transparency layers cannot cross a Cherenkov submission"
            );
            Self::reopen_layer_into(&mut self.scopes, layer);
        }
    }

    fn reopen_layer_into(scopes: &mut Vec<OpenScope>, layer: &mut LayerKind) {
        match layer {
            LayerKind::Clip { encoded, .. } => {
                // Keep clips lazily unopened until a draw occurs.
                *encoded = false;
            }
            LayerKind::ImageMask(mask) => {
                scopes.push(OpenScope::ImageMask {
                    image: mask.image.clone(),
                    image_transform: mask.image_transform,
                    clip: mask.clip.clone(),
                    ops: Vec::new(),
                });
            }
            LayerKind::Transparency { .. } | LayerKind::FilteredTransparency { .. } => {}
        }
    }

    fn emit(&mut self, op: SceneOp) {
        self.scopes
            .last_mut()
            .expect("Cherenkov root scope missing")
            .ops_mut()
            .push(op);
    }

    fn finalize_scopes(mut scopes: Vec<OpenScope>) -> SceneProgram {
        while scopes.len() > 1 {
            let closed = scopes.pop().expect("scope checked above");
            let parent = scopes.last_mut().expect("root scope missing");
            match closed {
                OpenScope::Root { .. } => unreachable!(),
                OpenScope::Clip {
                    shape,
                    transform,
                    ops,
                } => {
                    emit_closed_clip(parent.ops_mut(), shape, transform, ops);
                }
                OpenScope::Group {
                    opacity,
                    blend,
                    blur_sigma,
                    ops,
                } => {
                    parent.ops_mut().push(SceneOp::Group {
                        opacity,
                        blend,
                        blur_sigma,
                        children: ops,
                    });
                }
                OpenScope::ImageMask {
                    image,
                    image_transform,
                    clip,
                    ops,
                } => {
                    if !ops.is_empty() {
                        parent.ops_mut().push(SceneOp::ImageMask {
                            image,
                            image_transform,
                            clip,
                            children: ops,
                        });
                    }
                }
            }
        }
        match scopes.pop() {
            Some(OpenScope::Root { ops }) => SceneProgram { ops },
            _ => SceneProgram::default(),
        }
    }
}

fn ops_support_transformed_clip(ops: &[SceneOp]) -> bool {
    ops.iter().all(|op| match op {
        SceneOp::Fill { blend, .. }
        | SceneOp::Stroke { blend, .. }
        | SceneOp::GlyphRun { blend, .. } => *blend == BlendMode::Normal,
        SceneOp::CircularArc { .. } | SceneOp::Shadow { .. } => true,
        SceneOp::Transform { children, .. } | SceneOp::Clip { children, .. } => {
            ops_support_transformed_clip(children)
        }
        SceneOp::Group {
            blend: SceneBlend::Native(BlendMode::Normal),
            blur_sigma: None,
            children,
            ..
        } => ops_support_transformed_clip(children),
        _ => false,
    })
}

fn emit_closed_clip(
    parent_ops: &mut Vec<SceneOp>,
    shape: SceneShape,
    transform: Affine,
    ops: Vec<SceneOp>,
) {
    if ops.is_empty() {
        return;
    }
    if transform != Affine::IDENTITY {
        let det = transform.determinant();
        if det.is_finite() && det.abs() > 1e-12 && ops_support_transformed_clip(&ops) {
            parent_ops.push(SceneOp::Transform {
                transform,
                children: vec![SceneOp::Clip {
                    shape,
                    children: vec![SceneOp::Transform {
                        transform: transform.inverse(),
                        children: ops,
                    }],
                }],
            });
            return;
        }
        parent_ops.push(SceneOp::Clip {
            shape: shape.transformed(transform),
            children: ops,
        });
        return;
    }
    parent_ops.push(SceneOp::Clip {
        shape,
        children: ops,
    });
}

fn min_transform_scale(affine: Affine) -> f64 {
    let spectral_norm = affine.spectral_norm();
    if spectral_norm == 0.0 {
        0.0
    } else {
        affine.determinant().abs() / spectral_norm
    }
}

/// Returns `(uniform_scale, rotation_radians)` when `affine` is a positive-
/// determinant similarity transform (uniform scale + optional rotation +
/// translation, no shear or reflection).
pub(crate) fn similarity_transform_scale_rotation(affine: Affine) -> Option<(f64, f64)> {
    let [a, b, c, d, _, _] = affine.as_coeffs();
    let scale = a.hypot(b);
    if !scale.is_finite() || scale <= 1e-9 {
        return None;
    }
    let eps = 1e-5 * scale;
    if (a - d).abs() > eps || (b + c).abs() > eps {
        return None;
    }
    Some((scale, b.atan2(a)))
}

fn apply_paint_alpha(paint: Paint, alpha: f32) -> Paint {
    if alpha >= 1.0 {
        return paint;
    }
    let scale_stops = |stops: Vec<ColorStop>| -> Vec<ColorStop> {
        stops
            .into_iter()
            .map(|stop| ColorStop {
                offset: stop.offset,
                color: stop.color.with_alpha(stop.color.components[3] * alpha),
            })
            .collect()
    };
    match paint {
        Paint::Solid(color) => Paint::Solid(color.with_alpha(color.components[3] * alpha)),
        Paint::Linear(mut g) => {
            g.stops = scale_stops(g.stops);
            Paint::Linear(g)
        }
        Paint::Radial(mut g) => {
            g.stops = scale_stops(g.stops);
            Paint::Radial(g)
        }
        Paint::Sweep(mut g) => {
            g.stops = scale_stops(g.stops);
            Paint::Sweep(g)
        }
        Paint::Transformed(tp) => {
            apply_paint_alpha((*tp.paint).clone(), alpha).transformed(tp.transform)
        }
        other => other,
    }
}

struct PatternCell {
    width: f64,
    height: f64,
}

impl PatternCell {
    fn new(tile: Rect, pattern: Affine, spacing: (f64, f64)) -> Self {
        assert!(
            pattern.determinant().is_finite() && pattern.determinant() != 0.0,
            "WebCore supplied a singular Cherenkov pattern transform"
        );
        let coefficients = pattern.as_coeffs();
        let horizontal_scale = coefficients[0].hypot(coefficients[1]);
        let vertical_scale = coefficients[2].hypot(coefficients[3]);
        let width = tile.width() + spacing.0 / horizontal_scale;
        let height = tile.height() + spacing.1 / vertical_scale;
        let _ = PageExtent::new(width, height).expect("validated Cherenkov pattern cell");
        Self { width, height }
    }
}

fn validate_interpolation_quality(interpolation_quality: u8) {
    assert!(
        interpolation_quality <= 4,
        "WebCore supplied an unknown Cherenkov image interpolation quality {interpolation_quality}"
    );
}

fn pattern_covers_area(
    destination: Rect,
    tile: Rect,
    phase: Point,
    spacing: (f64, f64),
    image_width: f64,
    image_height: f64,
) -> bool {
    assert!(
        destination.width().is_finite()
            && destination.height().is_finite()
            && destination.width() >= 0.0
            && destination.height() >= 0.0,
        "WebCore supplied an invalid Cherenkov pattern destination {destination:?}"
    );
    assert!(
        tile.x0.is_finite()
            && tile.y0.is_finite()
            && tile.width().is_finite()
            && tile.height().is_finite()
            && tile.x0 >= 0.0
            && tile.y0 >= 0.0
            && tile.width() >= 0.0
            && tile.height() >= 0.0,
        "WebCore supplied an invalid Cherenkov pattern tile {tile:?}"
    );
    assert!(
        tile.x1 <= image_width && tile.y1 <= image_height,
        "WebCore supplied a Cherenkov pattern tile {tile:?} outside its {image_width} by {image_height} image"
    );
    assert!(
        spacing.0.is_finite() && spacing.1.is_finite() && spacing.0 >= 0.0 && spacing.1 >= 0.0,
        "WebCore supplied invalid Cherenkov pattern spacing {spacing:?}"
    );
    if destination.is_zero_area()
        || tile.is_zero_area()
        || !phase.x.is_finite()
        || !phase.y.is_finite()
    {
        tracing::debug!(
            ?destination,
            ?tile,
            ?phase,
            "skipping a pattern that covers no area"
        );
        return false;
    }
    true
}

#[derive(Clone, Copy)]
struct FilteredImagePlacement {
    base_transform: Affine,
    blend: SceneBlend,
    alpha: f32,
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the range is asserted before narrowing"
)]
fn filter_parameter(value: f64) -> f32 {
    assert!(
        value.is_finite() && value.abs() <= f64::from(f32::MAX),
        "Cherenkov filter parameter {value} does not fit a GPU stage parameter"
    );
    value as f32
}

fn srgb_stop_to_working(components: [f32; 4]) -> WorkingColor {
    ColorF32 {
        r: components[0],
        g: components[1],
        b: components[2],
        a: components[3],
        space: ColorSpace::ExtendedSrgb,
    }
    .to_working()
}

/// Converts `WebCore` gradient stops into Cherenkov straight-alpha stops.
///
/// When `alpha_premultiplied` is true (CSS gradients), stop pairs whose alpha
/// differs are subdivided or color-matched at zero-alpha endpoints so
/// straight-alpha interpolation in Cherenkov matches CSS premultiplied sRGB
/// interpolation without dark fringing.
fn lower_gradient_stops(stops: &[GradientStop], alpha_premultiplied: bool) -> Vec<ColorStop> {
    const SUBDIVISIONS: u16 = 8;
    if stops.is_empty() {
        return Vec::new();
    }
    if !alpha_premultiplied || stops.len() == 1 {
        return stops
            .iter()
            .map(|stop| ColorStop {
                offset: stop.offset,
                color: srgb_stop_to_working(stop.components),
            })
            .collect();
    }

    let mut lowered = Vec::with_capacity(stops.len() * 2);
    for (index, window) in stops.windows(2).enumerate() {
        let s0 = window[0];
        let s1 = window[1];
        let [r0, g0, b0, a0] = s0.components;
        let [r1, g1, b1, a1] = s1.components;
        let same_alpha = (a0 - a1).abs() <= 1e-6;
        let same_rgb =
            (r0 - r1).abs() <= 1e-5 && (g0 - g1).abs() <= 1e-5 && (b0 - b1).abs() <= 1e-5;

        if same_alpha || same_rgb {
            if index == 0 {
                lowered.push(ColorStop {
                    offset: s0.offset,
                    color: srgb_stop_to_working(s0.components),
                });
            }
            lowered.push(ColorStop {
                offset: s1.offset,
                color: srgb_stop_to_working(s1.components),
            });
            continue;
        }

        if a0 <= 0.0 && a1 > 0.0 {
            lowered.push(ColorStop {
                offset: s0.offset,
                color: srgb_stop_to_working([r1, g1, b1, 0.0]),
            });
            lowered.push(ColorStop {
                offset: s1.offset,
                color: srgb_stop_to_working(s1.components),
            });
            continue;
        }

        if a1 <= 0.0 && a0 > 0.0 {
            if index == 0 {
                lowered.push(ColorStop {
                    offset: s0.offset,
                    color: srgb_stop_to_working(s0.components),
                });
            }
            lowered.push(ColorStop {
                offset: s1.offset,
                color: srgb_stop_to_working([r0, g0, b0, 0.0]),
            });
            continue;
        }

        // Both endpoints have nonzero differing alphas and differing RGB:
        // sample premultiplied linear interpolation across 8 sub-intervals.
        if index == 0 {
            lowered.push(ColorStop {
                offset: s0.offset,
                color: srgb_stop_to_working(s0.components),
            });
        }
        let p0 = [r0 * a0, g0 * a0, b0 * a0];
        let p1 = [r1 * a1, g1 * a1, b1 * a1];
        for step in 1..SUBDIVISIONS {
            let frac = f32::from(step) / f32::from(SUBDIVISIONS);
            let alpha = (a1 - a0).mul_add(frac, a0);
            let inv_alpha = if alpha > 0.0 { 1.0 / alpha } else { 0.0 };
            let red = (p1[0] - p0[0]).mul_add(frac, p0[0]) * inv_alpha;
            let green = (p1[1] - p0[1]).mul_add(frac, p0[1]) * inv_alpha;
            let blue = (p1[2] - p0[2]).mul_add(frac, p0[2]) * inv_alpha;
            lowered.push(ColorStop {
                offset: (s1.offset - s0.offset).mul_add(frac, s0.offset),
                color: srgb_stop_to_working([red, green, blue, alpha]),
            });
        }
        lowered.push(ColorStop {
            offset: s1.offset,
            color: srgb_stop_to_working(s1.components),
        });
    }
    lowered
}

fn webcore_gradient(
    definition: &GradientDefinition,
    mut brush_transform: Affine,
) -> (Paint, Affine) {
    let stops = lower_gradient_stops(&definition.stops, definition.alpha_premultiplied);
    if stops.is_empty() {
        return (Paint::Solid(WorkingColor::TRANSPARENT), Affine::IDENTITY);
    }
    if stops.len() == 1 {
        return (Paint::Solid(stops[0].color), Affine::IDENTITY);
    }
    let extend = match definition.spread_method {
        0 => Extend::Pad,
        1 => Extend::Reflect,
        2 => Extend::Repeat,
        _ => panic!("WebCore supplied an unknown Cherenkov gradient spread method"),
    };
    let paint = match definition.geometry {
        GradientGeometry::Linear { start, end } => {
            let mut grad = LinearGradient::new(start, end)
                .extend(extend)
                .interpolation(Interpolation::SrgbEncoded);
            grad.stops = stops;
            Paint::Linear(grad)
        }
        GradientGeometry::Radial {
            start_center,
            end_center,
            start_radius,
            end_radius,
            aspect_ratio,
        } => {
            assert!(
                aspect_ratio.is_finite() && aspect_ratio != 0.0,
                "WebCore supplied an invalid Cherenkov radial-gradient aspect ratio {aspect_ratio} for centers {start_center:?} and {end_center:?} with radii {start_radius} and {end_radius}"
            );
            let aspect_ratio = aspect_ratio.abs();
            if (aspect_ratio - 1.0).abs() > f32::EPSILON {
                let aspect_transform = Affine::translate(start_center.to_vec2())
                    * Affine::scale_non_uniform(1.0, 1.0 / f64::from(aspect_ratio))
                    * Affine::translate(-start_center.to_vec2());
                brush_transform *= aspect_transform;
            }
            let mut grad = RadialGradient::two_point(
                start_center,
                f64::from(start_radius),
                end_center,
                f64::from(end_radius),
            )
            .interpolation(Interpolation::SrgbEncoded);
            grad.extend = if grad.has_identical_circles()
                && matches!(extend, Extend::Repeat | Extend::Reflect)
            {
                Extend::Pad
            } else {
                extend
            };
            grad.stops = stops;
            Paint::Radial(grad)
        }
        GradientGeometry::Conic {
            center,
            angle_radians,
        } => {
            let start_angle = f64::from(angle_radians) - std::f64::consts::FRAC_PI_2;
            let end_angle = start_angle + std::f64::consts::TAU;
            let mut grad = SweepGradient::new(center, start_angle, end_angle)
                .extend(extend)
                .interpolation(Interpolation::SrgbEncoded);
            grad.stops = stops;
            Paint::Sweep(grad)
        }
    };
    (paint, brush_transform)
}

fn external_image_composition(
    format: PixelFormat,
    alpha: f32,
    composite_operator: u8,
) -> (bool, u8) {
    const COPY: u8 = 1;
    const SOURCE_OVER: u8 = 2;
    if composite_operator != COPY {
        return (false, composite_operator);
    }

    let source_is_opaque = format.is_opaque() && alpha >= 1.0;
    (!source_is_opaque, SOURCE_OVER)
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "linux")]
    use super::ExternalImageHandle;
    use super::{
        CherenkovScene, ColorF32, ColorSpace, GradientDefinition, GradientGeometry, GradientStop,
        ImageFilterGraph, ImageFilterNode, ImageFilterOperation, NativeImageDescriptor, PageExtent,
        PatternCell, PixelFormat, Rgba8, SceneOp, SceneShape, Transform2d,
        external_image_composition, lower_gradient_stops,
    };
    use kurbo::{Cap, Join, Point, Rect};
    #[cfg(target_os = "linux")]
    use std::{
        io::{Read, Write},
        os::{fd::AsRawFd, unix::net::UnixStream},
    };

    #[test]
    fn defaults_match_webcore_stroke_geometry() {
        let extent = PageExtent::new(640.0, 480.0).expect("page extent");
        let scene = CherenkovScene::new(extent);
        assert_eq!(scene.state.stroke_style.start_cap, Cap::Butt);
        assert_eq!(scene.state.stroke_style.end_cap, Cap::Butt);
        assert_eq!(scene.state.stroke_style.join, Join::Miter);
    }

    #[test]
    fn filtered_transparency_captures_source_outside_page_for_large_shadow_offset() {
        let extent = PageExtent::new(1600.0, 1200.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.set_graphics_drop_shadow(
            1600.0,
            1600.0,
            0.0,
            Rgba8 {
                red: 0,
                green: 128,
                blue: 0,
                alpha: 255,
            },
            1.0,
        );
        scene.begin_transparency_layer(1.0);
        scene.set_fill_color(Rgba8 {
            red: 255,
            green: 0,
            blue: 0,
            alpha: 255,
        });
        scene.fill_rect(Rect::new(-1600.0, -1600.0, -1000.0, -1000.0));
        scene.end_transparency_layer();

        let submission = scene.finish_submission();
        assert_eq!(submission.filtered_images.len(), 1);
        assert_eq!(submission.filtered_images[0].width.get(), 3200);
        assert_eq!(submission.filtered_images[0].height.get(), 2800);
    }

    #[test]
    fn opaque_external_image_copy_uses_source_over_without_a_clear() {
        assert_eq!(
            external_image_composition(PixelFormat::Bgrx8, 1.0, 1),
            (false, 2)
        );
        assert_eq!(
            external_image_composition(PixelFormat::Bgrx8, 1.0, 6),
            (false, 6)
        );
    }

    #[test]
    fn alpha_external_image_copy_clears_then_uses_source_over() {
        assert_eq!(
            external_image_composition(PixelFormat::Rgba8, 1.0, 1),
            (true, 2)
        );
        assert_eq!(
            external_image_composition(PixelFormat::Bgra8, 1.0, 1),
            (true, 2)
        );
        assert_eq!(
            external_image_composition(PixelFormat::Bgrx8, 0.5, 1),
            (true, 2)
        );
    }

    #[test]
    fn transparent_gradient_elides_only_source_over_work() {
        let rect = Rect::new(2.0, 3.0, 15.0, 17.0);
        let render = |operator, alpha| {
            let mut scene = CherenkovScene::new(PageExtent::new(20.0, 20.0).expect("extent"));
            scene.set_composite_mode(operator, 1);
            let before = scene.operation_count();
            scene.fill_gradient(
                rect,
                GradientDefinition {
                    geometry: GradientGeometry::Linear {
                        start: Point::new(2.0, 3.0),
                        end: Point::new(15.0, 17.0),
                    },
                    spread_method: 0,
                    alpha_premultiplied: false,
                    stops: vec![
                        GradientStop {
                            offset: 0.0,
                            components: [1.0, 0.0, 0.0, 0.0],
                        },
                        GradientStop {
                            offset: 1.0,
                            components: [0.0, 1.0, 0.0, alpha],
                        },
                    ],
                },
                Transform2d::IDENTITY,
            );
            assert_eq!(scene.operation_count(), before + 1);
            scene.finish_submission().program.ops
        };
        // WebCore composite operators: source-over, copy, and clear.
        assert!(render(2, 0.0).is_empty());
        assert!(matches!(render(2, 0.5).as_slice(), [SceneOp::Fill { .. }]));
        for operator in [1, 0] {
            assert!(matches!(
                render(operator, 0.0).first(),
                Some(SceneOp::Clear { .. })
            ));
        }
    }

    #[test]
    fn premultiplied_gradient_avoids_dark_fringing_toward_transparent() {
        let stops = [
            GradientStop {
                offset: 0.0,
                components: [1.0, 0.0, 0.0, 1.0],
            },
            GradientStop {
                offset: 1.0,
                components: [0.0, 0.0, 0.0, 0.0],
            },
        ];
        let lowered = lower_gradient_stops(&stops, true);
        assert_eq!(lowered.len(), 2);
        // Zero-alpha stop carries red RGB so straight-alpha interpolation
        // stays pure red all the way to transparent.
        assert!(lowered[1].color.components[0] > 0.7);
        assert_eq!(lowered[1].color.components[3], 0.0);
    }

    #[test]
    fn wide_gamut_and_hdr_colors_preserve_extended_range() {
        let hdr = ColorF32 {
            r: 3.5,
            g: 2.0,
            b: 1.25,
            a: 1.0,
            space: ColorSpace::LinearDisplayP3,
        }
        .to_working();
        assert_eq!(hdr.components, [3.5, 2.0, 1.25, 1.0]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn external_image_retains_an_independent_dma_buf_descriptor() {
        let (source, mut writer) = UnixStream::pair().expect("Unix socket pair");
        let original = source.as_raw_fd();
        let retained = ExternalImageHandle::retain(NativeImageDescriptor::from_bridge(
            usize::try_from(original).expect("nonnegative source descriptor"),
            16,
            16,
            PixelFormat::Rgba8,
            0,
            64,
            0,
        ));
        assert_ne!(retained.descriptor().as_raw_fd(), original);
        drop(source);

        writer.write_all(&[0x5a]).expect("write retained byte");
        let mut reader = UnixStream::from(
            retained
                .descriptor()
                .try_clone_to_owned()
                .expect("clone retained descriptor"),
        );
        let mut byte = [0_u8; 1];
        reader.read_exact(&mut byte).expect("read retained byte");
        assert_eq!(byte, [0x5a]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[should_panic(expected = "DMA-BUF stride smaller than one image row")]
    fn dma_buf_layout_rejects_an_undersized_row() {
        let _ = NativeImageDescriptor::from_bridge(0, 16, 16, PixelFormat::Rgba8, 0, 63, 0);
    }

    #[test]
    fn skewed_viewport_keeps_its_local_rectangle_across_transform_changes() {
        use crate::{
            renderer::{PageTexture, RenderSize, readback_rgba8},
            runtime::RenderRuntime,
        };
        use std::num::NonZeroU32;

        let mut scene = CherenkovScene::new(PageExtent::new(128.0, 96.0).unwrap());
        let viewport = Rect::new(0.0, 0.0, 80.0, 32.0);
        let skew = Transform2d {
            c: -0.25,
            e: 24.0,
            f: 16.0,
            ..Transform2d::IDENTITY
        };
        scene.save();
        scene.set_transform(skew);
        scene.clip_rect(viewport);
        scene.set_transform(Transform2d::IDENTITY);
        scene.begin_transparency_layer(0.5);
        scene.fill_rect(Rect::new(0.0, 0.0, 128.0, 96.0));
        scene.fill_rect(Rect::new(32.0, 0.0, 64.0, 96.0));
        scene.end_transparency_layer();
        scene.restore();

        let frame = scene.finish_submission();
        let [
            SceneOp::Transform {
                transform,
                children,
            },
        ] = frame.program.ops.as_slice()
        else {
            panic!("expected the viewport transform");
        };
        assert_eq!(*transform, skew.affine());
        let [
            SceneOp::Clip {
                shape: SceneShape::Rect(rect),
                children,
            },
        ] = children.as_slice()
        else {
            panic!("expected an analytic rectangle");
        };
        assert_eq!(*rect, viewport);
        let [
            SceneOp::Transform {
                transform: inverse, ..
            },
        ] = children.as_slice()
        else {
            panic!("expected the draw transform to be restored");
        };
        assert_eq!(*transform * *inverse, kurbo::Affine::IDENTITY);

        let runtime = RenderRuntime::new().expect("GPU runtime");
        let size = RenderSize {
            width: NonZeroU32::new(128).unwrap(),
            height: NonZeroU32::new(96).unwrap(),
        };
        let target = PageTexture::new(runtime.device(), size, Some("skewed viewport"));
        runtime
            .render(&frame, &target, PixelFormat::Rgba8, false)
            .unwrap();
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let alpha = |x: usize, y: usize| pixels[(y * 128 + x) * 4 + 3];
        assert_eq!(alpha(20, 18), 0);
        assert_eq!(alpha(100, 46), 0);
        for (x, y) in [(20, 46), (100, 18), (48, 32)] {
            assert!((126..=129).contains(&alpha(x, y)));
        }
    }

    #[test]
    fn records_balanced_transforms_clips_and_geometry() {
        let extent = PageExtent::new(640.0, 480.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.save();
        scene.translate(12.0, 24.0);
        scene.set_fill_color(Rgba8 {
            red: 15,
            green: 30,
            blue: 45,
            alpha: 255,
        });
        scene.clip_rect(Rect::new(0.0, 0.0, 320.0, 240.0));
        scene.fill_rect(Rect::new(1.0, 2.0, 101.0, 52.0));
        scene.begin_path();
        scene.path_move_to(Point::new(0.0, 0.0));
        scene.path_line_to(Point::new(40.0, 0.0));
        scene.path_line_to(Point::new(20.0, 30.0));
        scene.path_close();
        scene.fill_path(false);
        scene.restore();
        assert!(scene.operation_count() > 0);
        let submission = scene.finish_submission();
        assert!(!submission.program.ops.is_empty());
    }

    #[test]
    fn pattern_cell_expands_by_spacing_in_pattern_space() {
        let cell = PatternCell::new(
            Rect::new(0.0, 0.0, 10.0, 10.0),
            Transform2d {
                a: 2.0,
                b: 0.0,
                c: 0.0,
                d: 2.0,
                e: 0.0,
                f: 0.0,
            }
            .affine(),
            (4.0, 6.0),
        );
        assert!((cell.width - 12.0).abs() < 1e-9);
        assert!((cell.height - 13.0).abs() < 1e-9);
    }

    #[test]
    fn page_extent_rejects_non_positive_and_non_finite_dimensions() {
        assert!(PageExtent::new(0.0, 100.0).is_err());
        assert!(PageExtent::new(100.0, 0.0).is_err());
        assert!(PageExtent::new(-1.0, 100.0).is_err());
        assert!(PageExtent::new(f64::NAN, 100.0).is_err());
        assert!(PageExtent::new(f64::INFINITY, 100.0).is_err());
        assert!(PageExtent::new(100.0, f64::NEG_INFINITY).is_err());
    }

    #[test]
    fn pixel_format_and_color_space_reject_unknown_discriminants() {
        for raw in 0..=6 {
            assert!(PixelFormat::from_u8(raw).is_some());
        }
        assert!(PixelFormat::from_u8(7).is_none());
        assert!(PixelFormat::from_u8(u8::MAX).is_none());

        for raw in 0..=6 {
            assert!(ColorSpace::from_u8(raw).is_some());
        }
        assert!(ColorSpace::from_u8(7).is_none());
        assert!(ColorSpace::from_u8(u8::MAX).is_none());
    }

    #[test]
    #[should_panic(expected = "zero-width Cherenkov external image")]
    fn native_image_descriptor_rejects_zero_width() {
        let _ = NativeImageDescriptor::from_bridge(1, 0, 16, PixelFormat::Rgba8, 0, 64, 0);
    }

    #[test]
    #[should_panic(expected = "zero-height Cherenkov external image")]
    fn native_image_descriptor_rejects_zero_height() {
        let _ = NativeImageDescriptor::from_bridge(1, 16, 0, PixelFormat::Rgba8, 0, 64, 0);
    }

    #[test]
    #[should_panic(expected = "empty Cherenkov image-filter graph")]
    fn filter_graph_rejects_empty_node_list() {
        let graph = ImageFilterGraph {
            nodes: Vec::new(),
            output: 0,
        };
        graph.validate();
    }

    #[test]
    #[should_panic(expected = "invalid Cherenkov image-filter graph output")]
    fn filter_graph_rejects_out_of_range_output_index() {
        let graph = ImageFilterGraph {
            nodes: vec![ImageFilterNode {
                inputs: vec![0],
                operation: ImageFilterOperation::SourceAlpha,
                bounds: Rect::new(0.0, 0.0, 16.0, 16.0),
            }],
            output: 2,
        };
        graph.validate();
    }

    #[test]
    #[should_panic(expected = "cyclic or forward Cherenkov filter edge")]
    fn filter_graph_rejects_cyclic_and_forward_edges() {
        let graph = ImageFilterGraph {
            nodes: vec![ImageFilterNode {
                inputs: vec![1],
                operation: ImageFilterOperation::SourceAlpha,
                bounds: Rect::new(0.0, 0.0, 16.0, 16.0),
            }],
            output: 1,
        };
        graph.validate();
    }

    #[test]
    #[should_panic(expected = "wrong Cherenkov filter input count")]
    fn filter_graph_rejects_mismatched_input_arity() {
        let graph = ImageFilterGraph {
            nodes: vec![ImageFilterNode {
                inputs: vec![0],
                operation: ImageFilterOperation::Blend { mode: 0 },
                bounds: Rect::new(0.0, 0.0, 16.0, 16.0),
            }],
            output: 1,
        };
        graph.validate();
    }

    #[test]
    #[should_panic(expected = "wrong Cherenkov convolution coefficient count")]
    fn filter_graph_rejects_malformed_convolve_kernel() {
        let graph = ImageFilterGraph::linear(
            vec![ImageFilterOperation::ConvolveMatrix {
                kernel_size: [3, 3],
                kernel: vec![1.0; 4],
                divisor: 1.0,
                bias: 0.0,
                target: [1, 1],
                edge_mode: 1,
                unit_length: [1.0, 1.0],
                preserve_alpha: false,
            }],
            Rect::new(0.0, 0.0, 16.0, 16.0),
        );
        graph.validate();
    }

    #[test]
    #[should_panic(expected = "invalid Cherenkov filter bounds")]
    fn filter_graph_rejects_non_finite_bounds() {
        let graph = ImageFilterGraph::linear(
            vec![ImageFilterOperation::SourceAlpha],
            Rect::new(0.0, 0.0, f64::NAN, 16.0),
        );
        graph.validate();
    }

    #[test]
    #[should_panic(expected = "restored Cherenkov state without a matching save")]
    fn scene_rejects_unbalanced_restore() {
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.restore();
    }

    #[test]
    #[should_panic(expected = "active layer was not transparency")]
    fn scene_rejects_unbalanced_end_transparency_layer() {
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.end_transparency_layer();
    }

    #[test]
    #[should_panic(expected = "ended a Cherenkov transparency layer across an explicit save")]
    fn scene_rejects_end_transparency_layer_across_explicit_save() {
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.begin_transparency_layer(0.5);
        scene.save();
        scene.end_transparency_layer();
    }

    #[test]
    #[should_panic(expected = "submitted a Cherenkov scene inside a transparency layer")]
    fn scene_rejects_submission_inside_transparency_layer() {
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.begin_transparency_layer(0.5);
        let _ = scene.take_submission_scene();
    }

    #[test]
    #[should_panic(expected = "finished a Cherenkov scene with an unconsumed path")]
    fn scene_rejects_finish_with_unconsumed_path() {
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.begin_path();
        scene.path_move_to(Point::new(0.0, 0.0));
        let _ = scene.finish_submission();
    }

    #[test]
    #[should_panic(expected = "invalid Cherenkov global alpha")]
    fn scene_rejects_out_of_range_alpha() {
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.set_alpha(1.5);
    }

    #[test]
    #[should_panic(expected = "unknown Cherenkov blend mode")]
    fn scene_rejects_unknown_blend_mode() {
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.set_composite_mode(2, 99);
    }

    #[test]
    #[should_panic(expected = "unknown Cherenkov composite operator")]
    fn scene_rejects_unknown_composite_operator() {
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.set_composite_mode(99, 1);
    }

    #[test]
    #[should_panic(expected = "invalid Cherenkov radial-gradient aspect ratio")]
    fn scene_rejects_zero_radial_gradient_aspect_ratio() {
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.set_fill_gradient(
            GradientDefinition {
                geometry: GradientGeometry::Radial {
                    start_center: Point::new(8.0, 8.0),
                    end_center: Point::new(8.0, 8.0),
                    start_radius: 0.0,
                    end_radius: 8.0,
                    aspect_ratio: 0.0,
                },
                spread_method: 0,
                alpha_premultiplied: false,
                stops: vec![
                    GradientStop {
                        offset: 0.0,
                        components: [1.0, 0.0, 0.0, 1.0],
                    },
                    GradientStop {
                        offset: 1.0,
                        components: [0.0, 0.0, 1.0, 1.0],
                    },
                ],
            },
            Transform2d::IDENTITY,
        );
    }

    #[test]
    fn full_extent_clear_discards_overwritten_ops_and_shadows_avoid_filtered_images() {
        let extent = PageExtent::new(128.0, 128.0).expect("page extent");
        let mut scene = CherenkovScene::new(extent);
        scene.set_drop_shadow(
            2.0,
            4.0,
            6.0,
            Rgba8 {
                red: 0,
                green: 0,
                blue: 0,
                alpha: 128,
            },
            1.0,
        );
        scene.fill_rect(Rect::new(10.0, 10.0, 60.0, 40.0));
        scene.draw_box_shadow(
            Rect::new(10.0, 10.0, 60.0, 40.0),
            kurbo::RoundedRectRadii::from_single_radius(4.0),
            0.0,
            -2.0,
            2.0,
            0.0,
            ColorF32::srgb(0.0, 0.0, 0.0, 0.125),
            true,
        );
        // Native Cherenkov shadows and inset blur groups never create FilteredImages.
        let before_clear = scene.take_submission_scene().finish_submission();
        assert_eq!(before_clear.filtered_image_count(), 0);

        scene.clear_drop_shadow();
        scene.fill_rect(Rect::new(0.0, 0.0, 50.0, 50.0));
        scene.fill_rect(Rect::new(50.0, 50.0, 100.0, 100.0));
        scene.clear_rect(Rect::new(0.0, 0.0, 128.0, 128.0));
        scene.fill_rect(Rect::new(4.0, 4.0, 12.0, 12.0));
        let after_clear = scene.finish_submission();
        assert_eq!(after_clear.program.ops.len(), 2);
        assert!(matches!(
            after_clear.program.ops[0],
            super::SceneOp::Clear { .. }
        ));
        assert!(matches!(
            after_clear.program.ops[1],
            super::SceneOp::Fill { .. }
        ));
    }

    #[test]
    #[should_panic(expected = "exceeds native texture dimensions")]
    fn page_extent_pixel_size_rejects_oversized_dimensions() {
        let oversized = PageExtent::new(f64::from(u32::MAX) + 1024.0, 16.0).expect("finite");
        let _ = oversized.pixel_size();
    }

    #[test]
    fn retained_layer_animation_evaluates_roll_and_cubic_bezier() {
        let mut props = super::RetainedLayerProps::default();
        props.animations.push(super::RetainedLayerAnimation {
            duration_s: 2.0,
            elapsed_s: 0.0,
            iteration_count: 1.0,
            direction: super::RetainedAnimationDirection::Normal,
            fill_mode: super::RetainedAnimationFillMode::Forwards,
            paused: false,
            keyframes: vec![
                super::RetainedAnimationKeyframe {
                    offset: 0.0,
                    value: super::RetainedAnimationValue::Transform {
                        tx: 0.0,
                        ty: 0.0,
                        rotate_rad: 0.0,
                        sx: 1.0,
                        sy: 1.0,
                    },
                    timing: super::RetainedTimingFunction::Linear,
                },
                super::RetainedAnimationKeyframe {
                    offset: 1.0,
                    value: super::RetainedAnimationValue::Transform {
                        tx: -1000.0,
                        ty: 0.0,
                        rotate_rad: 0.0,
                        sx: 1.0,
                        sy: 1.0,
                    },
                    timing: super::RetainedTimingFunction::Linear,
                },
            ],
        });
        let (tf_mid, op_mid, running_mid) = props.evaluate_animations(1.0);
        assert!(running_mid);
        assert!((tf_mid.e - (-500.0)).abs() < 1e-6);
        assert!((op_mid - 1.0).abs() < 1e-6);

        let (tf_end, _, running_end) = props.evaluate_animations(2.5);
        assert!(!running_end);
        assert!((tf_end.e - (-1000.0)).abs() < 1e-6);

        // Cubic-bezier ease-in-out at t=0.5 must equal 0.5 symmetrically.
        let ease_in_out = super::RetainedTimingFunction::CubicBezier {
            x1: 0.42,
            y1: 0.0,
            x2: 0.58,
            y2: 1.0,
        };
        assert!((ease_in_out.sample(0.5) - 0.5).abs() < 1e-4);
    }
}
