//! Vello scene recording for `WebCore` display-list operations.

use std::{collections::HashSet, num::NonZeroU32, rc::Rc, sync::Arc};

#[cfg(target_os = "linux")]
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
#[cfg(target_os = "windows")]
use std::os::windows::io::{AsHandle, BorrowedHandle, OwnedHandle};
#[cfg(any(target_os = "android", target_os = "macos"))]
use std::ptr::NonNull;

#[cfg(target_os = "android")]
use ndk::hardware_buffer::{HardwareBuffer, HardwareBufferRef};
use num_traits::ToPrimitive;
#[cfg(target_os = "macos")]
use objc2_core_foundation::CFRetained;
#[cfg(target_os = "macos")]
use objc2_io_surface::IOSurfaceRef;
use thiserror::Error;
use vello::{
    Scene,
    kurbo::{
        Affine, BezPath, Cap, Ellipse, Join, Line, PathEl, Point, Rect, RoundedRect,
        RoundedRectRadii, Shape, Stroke,
    },
    peniko::{
        BlendMode, Blob, Brush, BrushRef, Color, ColorStop, Compose, Extend, Fill, Gradient,
        ImageAlphaType, ImageBrush, ImageData, ImageFormat, ImageQuality, InterpolationAlphaSpace,
        Mix,
        color::{ColorSpaceTag, DynamicColor, Flags},
    },
};

const GLYPH_SUBPIXEL_STEPS_PER_DEVICE_PIXEL: f64 = 256.0;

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

    fn rect(self) -> Rect {
        Rect::new(0.0, 0.0, self.width, self.height)
    }

    fn pixel_size(self) -> (NonZeroU32, NonZeroU32) {
        let width = self.width.ceil();
        let height = self.height.ceil();
        assert!(
            width <= f64::from(u32::MAX) && height <= f64::from(u32::MAX),
            "Vello filtered image exceeds native texture dimensions"
        );
        (
            NonZeroU32::new(
                width
                    .to_u32()
                    .expect("validated Vello filtered-image width"),
            )
            .expect("validated Vello filtered-image width"),
            NonZeroU32::new(
                height
                    .to_u32()
                    .expect("validated Vello filtered-image height"),
            )
            .expect("validated Vello filtered-image height"),
        )
    }
}

/// Invalid Vello page configuration.
#[derive(Debug, Error)]
#[error("Vello page extent must be finite and positive, received {width} by {height}")]
pub struct SceneConfigurationError {
    width: f64,
    height: f64,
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
    fn color(self) -> Color {
        Color::from_rgba8(self.red, self.green, self.blue, self.alpha)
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

    fn affine(self) -> Affine {
        Affine::new([self.a, self.b, self.c, self.d, self.e, self.f])
    }
}

/// Geometry for one `WebCore` gradient.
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
pub struct GradientStop {
    /// Normalized location in the gradient ramp.
    pub offset: f32,
    /// Extended sRGB components followed by alpha.
    pub components: [f32; 4],
}

/// Complete gradient data translated from `WebCore`.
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

/// One GPU-resident external image referenced by a Vello submission.
#[derive(Clone)]
pub struct ExternalImage {
    /// Platform-native image handle valid for the submission lifetime.
    pub native_handle: ExternalImageHandle,
    /// Physical source width.
    pub width: NonZeroU32,
    /// Physical source height.
    pub height: NonZeroU32,
    /// Native channel order.
    pub format: NativeImageFormat,
    /// Placeholder whose resource identity is overridden by the GPU texture.
    pub image: ImageData,
}

/// Complete native image metadata crossing the private WebCore bridge.
///
/// The platform-specific layout is kept with the native resource so callers
/// cannot accidentally import a DMA-BUF using unrelated plane metadata.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct NativeImageDescriptor {
    raw_handle: usize,
    width: NonZeroU32,
    height: NonZeroU32,
    format: NativeImageFormat,
    #[cfg(target_os = "linux")]
    dma_buf_layout: DmaBufLayout,
}

/// Single-plane DMA-BUF memory layout required by Vulkan explicit modifiers.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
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
    /// Panics for a zero dimension, an unsupported channel order, or invalid
    /// DMA-BUF plane metadata.
    #[doc(hidden)]
    pub fn from_bridge(
        raw_handle: usize,
        width: u32,
        height: u32,
        pixel_format: u8,
        modifier: u64,
        stride: u64,
        offset: u64,
    ) -> Self {
        let width =
            NonZeroU32::new(width).expect("WebCore supplied a zero-width Vello external image");
        let height =
            NonZeroU32::new(height).expect("WebCore supplied a zero-height Vello external image");
        let format = match pixel_format {
            0 => NativeImageFormat::Rgba8,
            1 => NativeImageFormat::Bgrx8,
            2 => NativeImageFormat::Bgra8,
            3 => NativeImageFormat::Rgb10a2,
            _ => panic!(
                "WebCore supplied unfinished Vello external-image pixel format {pixel_format}"
            ),
        };
        #[cfg(target_os = "linux")]
        let dma_buf_layout = DmaBufLayout::new(modifier, stride, offset, width, format);
        #[cfg(not(target_os = "linux"))]
        let _ = (modifier, stride, offset);
        Self {
            raw_handle,
            width,
            height,
            format,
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

    pub(crate) const fn format(self) -> NativeImageFormat {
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
        format: NativeImageFormat,
    ) -> Self {
        let bytes_per_pixel = match format {
            NativeImageFormat::Rgba8 | NativeImageFormat::Bgrx8 | NativeImageFormat::Bgra8 => 4_u64,
        };
        let minimum_stride = u64::from(width.get())
            .checked_mul(bytes_per_pixel)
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

/// Retained platform-native image storage for one Vello submission.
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

impl ExternalImageHandle {
    fn retain(image: NativeImageDescriptor) -> Self {
        let raw = image.raw_handle;
        #[cfg(target_os = "android")]
        {
            let pointer =
                NonNull::new(raw as *mut _).expect("WebCore supplied a null Vello AHardwareBuffer");
            let borrowed = unsafe { HardwareBuffer::from_ptr(pointer) };
            Self {
                buffer: borrowed.acquire(),
            }
        }
        #[cfg(target_os = "linux")]
        {
            let descriptor = i32::try_from(raw)
                .expect("WebCore supplied a Vello DMA-BUF descriptor outside the fd range");
            assert!(
                descriptor >= 0,
                "WebCore supplied a negative Vello DMA-BUF descriptor"
            );
            let borrowed = unsafe { BorrowedFd::borrow_raw(descriptor) };
            Self {
                descriptor: Arc::new(
                    borrowed
                        .try_clone_to_owned()
                        .expect("Monel failed to retain the Vello DMA-BUF descriptor"),
                ),
                layout: image.dma_buf_layout,
            }
        }
        #[cfg(target_os = "macos")]
        {
            let surface = NonNull::new(raw as *mut IOSurfaceRef)
                .expect("WebCore supplied a null Vello IOSurface");
            Self {
                surface: unsafe { CFRetained::retain(surface) },
            }
        }
        #[cfg(target_os = "windows")]
        {
            let handle = raw as *mut std::ffi::c_void;
            assert!(
                !handle.is_null(),
                "WebCore supplied a null Vello D3D12 handle"
            );
            let borrowed = unsafe { BorrowedHandle::borrow_raw(handle) };
            Self {
                handle: Arc::new(
                    borrowed
                        .try_clone_to_owned()
                        .expect("Monel failed to retain the Vello D3D12 shared handle"),
                ),
            }
        }
    }

    /// Returns the retained `AHardwareBuffer`.
    #[cfg(target_os = "android")]
    pub fn hardware_buffer(&self) -> &HardwareBuffer {
        &self.buffer
    }

    /// Returns the retained DMA-BUF descriptor.
    #[cfg(target_os = "linux")]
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

    /// Returns the retained `D3D12` shared handle.
    #[cfg(target_os = "windows")]
    pub fn shared_handle(&self) -> BorrowedHandle<'_> {
        self.handle.as_handle()
    }
}

/// One retained native image used as an SVG `FEImage` graph source.
#[derive(Clone)]
pub struct FilterImageSource {
    native_handle: ExternalImageHandle,
    width: NonZeroU32,
    height: NonZeroU32,
    format: NativeImageFormat,
}

impl FilterImageSource {
    /// Retains a platform image handle for the graph submission lifetime.
    pub fn from_native_image(image: NativeImageDescriptor) -> Self {
        Self {
            native_handle: ExternalImageHandle::retain(image),
            width: image.width,
            height: image.height,
            format: image.format,
        }
    }

    pub(crate) fn native_handle(&self) -> &ExternalImageHandle {
        &self.native_handle
    }

    pub(crate) const fn size(&self) -> (NonZeroU32, NonZeroU32) {
        (self.width, self.height)
    }

    pub(crate) const fn format(&self) -> NativeImageFormat {
        self.format
    }
}

/// Native 8-bit `IOSurface` channel order.
#[derive(Clone, Copy)]
pub enum NativeImageFormat {
    /// Red, green, blue, alpha.
    Rgba8,
    /// Blue, green, red, ignored; the imported image is always opaque.
    Bgrx8,
    /// Blue, green, red, alpha.
    Bgra8,
    /// Ten bits per colour channel with two bits of alpha, for wide gamut and
    /// high dynamic range surfaces.
    Rgb10a2,
}

/// Geometry and compositing state for one external image draw.
#[derive(Clone, Copy)]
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

/// A closed Vello scene plus its GPU-resident image dependencies.
pub struct SceneSubmission {
    /// Closed Vello scene ready for encoding.
    pub scene: Scene,
    /// External images referenced by the scene.
    pub external_images: Vec<ExternalImage>,
    /// GPU-generated images referenced by the scene.
    pub filtered_images: Vec<FilteredImage>,
    /// GPU-generated repeat cells referenced by the scene.
    pub pattern_images: Vec<PatternImage>,
}

/// One GPU-generated image produced by rendering and filtering a Vello scene.
pub struct FilteredImage {
    /// Placeholder resource overridden by the generated GPU texture.
    pub image: ImageData,
    /// Source scene rendered into an offscreen GPU texture.
    pub scene: Scene,
    /// Validated GPU filter graph applied to the rendered source.
    pub graph: ImageFilterGraph,
}

/// A topologically ordered GPU filter graph.
///
/// Texture index zero is always the rendered source. Node `n` produces texture
/// index `n + 1`, so every input index necessarily names an earlier value.
pub struct ImageFilterGraph {
    /// Topologically ordered operation nodes.
    pub nodes: Vec<ImageFilterNode>,
    /// Texture index drawn as the graph result.
    pub output: usize,
}

impl ImageFilterGraph {
    /// Builds the common one-input filter chain without weakening the graph
    /// representation used by SVG filters.
    fn linear(operations: Vec<ImageFilterOperation>, bounds: Rect) -> Self {
        assert!(
            !operations.is_empty(),
            "WebCore supplied an empty Vello image-filter graph"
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
            "WebCore supplied an empty Vello image-filter graph"
        );
        for (node_index, node) in self.nodes.iter().enumerate() {
            node.validate(node_index + 1);
        }
        assert!(
            self.output > 0 && self.output <= self.nodes.len(),
            "WebCore supplied an invalid Vello image-filter graph output"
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
            "WebCore supplied the wrong Vello filter input count"
        );
        assert!(
            self.inputs.iter().all(|input| *input < output),
            "WebCore supplied a cyclic or forward Vello filter edge"
        );
        assert!(
            self.bounds.x0.is_finite()
                && self.bounds.y0.is_finite()
                && self.bounds.x1.is_finite()
                && self.bounds.y1.is_finite()
                && self.bounds.width() >= 0.0
                && self.bounds.height() >= 0.0,
            "WebCore supplied invalid Vello filter bounds"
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
                    .expect("Vello filter origin exceeds f32 precision");
                light_position[1] -= origin
                    .1
                    .to_f32()
                    .expect("Vello filter origin exceeds f32 precision");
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
            _ => panic!("WebCore supplied a non-style filter for a Vello transparency group"),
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
                    "WebCore supplied an invalid Vello flood opacity"
                );
            }
            Self::Offset { x, y } => {
                assert!(
                    x.is_finite() && y.is_finite(),
                    "WebCore supplied a non-finite Vello filter offset"
                );
            }
            Self::Blend { mode } => {
                assert!(
                    (1..=18).contains(mode),
                    "WebCore supplied an unknown Vello blend mode"
                );
            }
            Self::Composite {
                operator,
                coefficients,
            } => {
                assert!(
                    (1..=7).contains(operator),
                    "WebCore supplied an unknown Vello composite operator"
                );
                assert!(
                    coefficients.iter().all(|value| value.is_finite()),
                    "WebCore supplied non-finite Vello arithmetic coefficients"
                );
            }
            _ => unreachable!("typed Vello composition validation invariant was violated"),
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
                    "WebCore supplied an unknown Vello morphology operator"
                );
                assert!(
                    radius_x.is_finite()
                        && radius_y.is_finite()
                        && *radius_x >= 0.0
                        && *radius_y >= 0.0,
                    "WebCore supplied an invalid Vello morphology radius"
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
                    "WebCore supplied an unknown Vello displacement channel"
                );
                assert!(
                    scale_x.is_finite() && scale_y.is_finite(),
                    "WebCore supplied a non-finite Vello displacement scale"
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
                    .expect("Vello convolution width exceeds usize")
                    .checked_mul(
                        usize::try_from(kernel_size[1])
                            .expect("Vello convolution height exceeds usize"),
                    )
                    .expect("Vello convolution size overflowed");
                assert_eq!(
                    kernel.len(),
                    coefficient_count,
                    "WebCore supplied the wrong Vello convolution coefficient count"
                );
                assert!(
                    kernel_size[0] > 0
                        && kernel_size[1] > 0
                        && target[0] < kernel_size[0]
                        && target[1] < kernel_size[1],
                    "WebCore supplied invalid Vello convolution geometry"
                );
                assert!(
                    kernel.iter().all(|value| value.is_finite())
                        && divisor.is_finite()
                        && *divisor != 0.0
                        && bias.is_finite()
                        && unit_length
                            .iter()
                            .all(|value| value.is_finite() && *value > 0.0),
                    "WebCore supplied invalid Vello convolution parameters"
                );
                assert!(
                    (1..=3).contains(edge_mode),
                    "WebCore supplied an unknown Vello convolution edge mode"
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
                    "WebCore supplied invalid Vello tile geometry"
                );
            }
            _ => unreachable!("typed Vello spatial validation invariant was violated"),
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
                    "WebCore supplied an unknown Vello turbulence type"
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
                    "WebCore supplied invalid Vello turbulence parameters"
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
                    "WebCore supplied invalid Vello Gaussian standard deviations"
                );
                assert!(
                    *edge_mode <= 2,
                    "WebCore supplied an unknown Vello Gaussian edge mode"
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
                    "WebCore supplied invalid Vello drop-shadow standard deviations"
                );
                assert!(
                    offset_x.is_finite() && offset_y.is_finite(),
                    "WebCore supplied a non-finite Vello drop-shadow offset"
                );
                assert!(
                    opacity.is_finite() && (0.0..=1.0).contains(opacity),
                    "WebCore supplied an invalid Vello drop-shadow opacity"
                );
            }
            Self::ColorMatrix { values } => {
                assert!(
                    values.iter().all(|value| value.is_finite()),
                    "WebCore supplied a non-finite Vello color matrix"
                );
            }
            _ => unreachable!("typed Vello advanced validation invariant was violated"),
        }
    }

    fn validate_image(&self) {
        let Self::Image {
            source_rect,
            destination_rect,
            ..
        } = self
        else {
            unreachable!("typed Vello FEImage validation invariant was violated");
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
            "WebCore supplied invalid Vello FEImage geometry"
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
            unreachable!("typed Vello lighting validation invariant was violated");
        };
        assert!(
            *light_type <= 2,
            "WebCore supplied an unknown Vello light type"
        );
        assert!(
            surface_scale.is_finite()
                && constant.is_finite()
                && specular_exponent.is_finite()
                && light_position.iter().all(|value| value.is_finite())
                && light_direction.iter().all(|value| value.is_finite())
                && light_specular_exponent.is_finite()
                && limiting_cone_angle.is_finite(),
            "WebCore supplied invalid Vello lighting parameters"
        );
    }
}

/// One repeat cell generated entirely on the GPU from an external image.
pub struct PatternImage {
    /// Placeholder resource overridden by the generated GPU texture.
    pub image: ImageData,
    /// Source scene that crops the tile and preserves transparent spacing.
    pub scene: Scene,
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

#[derive(Clone)]
struct GraphicsState {
    transform: Affine,
    fill: PaintBrush,
    stroke: PaintBrush,
    stroke_style: Stroke,
    composite: CompositeState,
    alpha: f32,
    drop_shadow: Option<DropShadow>,
    style: Option<ImageFilterOperation>,
    shadows_ignore_transforms: bool,
}

#[derive(Clone)]
struct PaintBrush {
    brush: Brush,
    transform: Option<Affine>,
    pattern: Option<PatternPaint>,
}

#[derive(Clone)]
struct PatternPaint {
    image: ExternalImage,
    image_to_user: Affine,
    repeat_x: bool,
    repeat_y: bool,
}

impl PaintBrush {
    fn solid(color: Color) -> Self {
        Self {
            brush: Brush::Solid(color),
            transform: None,
            pattern: None,
        }
    }

    fn gradient(definition: GradientDefinition, transform: Transform2d) -> Self {
        let (gradient, transform) = webcore_gradient(definition, transform.affine());
        Self {
            brush: Brush::Gradient(gradient),
            transform: Some(transform),
            pattern: None,
        }
    }

    fn pattern(
        image: ExternalImage,
        image_to_user: Transform2d,
        repeat_x: bool,
        repeat_y: bool,
        interpolation_quality: u8,
    ) -> Self {
        let image_to_user = image_to_user.affine();
        assert!(
            image_to_user.determinant().is_finite() && image_to_user.determinant() != 0.0,
            "WebCore supplied a singular Vello brush-pattern transform"
        );
        let x_extend = if repeat_x {
            Extend::Repeat
        } else {
            Extend::Pad
        };
        let y_extend = if repeat_y {
            Extend::Repeat
        } else {
            Extend::Pad
        };
        let brush = ImageBrush::new(image.image.clone())
            .with_x_extend(x_extend)
            .with_y_extend(y_extend)
            .with_quality(image_quality(interpolation_quality));
        Self {
            brush: Brush::Image(brush),
            transform: Some(image_to_user),
            pattern: Some(PatternPaint {
                image,
                image_to_user,
                repeat_x,
                repeat_y,
            }),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct CompositeState {
    blend: BlendMode,
}

impl CompositeState {
    fn from_webcore(composite_operator: u8, blend_mode: u8) -> Self {
        Self {
            blend: webcore_blend_mode(composite_operator, blend_mode),
        }
    }

    fn is_default(self) -> bool {
        self.blend == BlendMode::default()
    }
}

#[derive(Clone)]
struct DropShadow {
    offset: (f64, f64),
    radius: f64,
    color: Color,
    opacity: f32,
}

struct ShadowPaint {
    transform: Affine,
    sigma: f64,
    color: Color,
    requires_blur: bool,
}

#[derive(Clone, Copy)]
struct PaintGeometry {
    shape_transform: Affine,
    brush_correction: Affine,
}

impl PaintGeometry {
    fn current(shape_transform: Affine) -> Self {
        Self {
            shape_transform,
            brush_correction: Affine::IDENTITY,
        }
    }

    fn corrected_brush_transform(self, brush_transform: Option<Affine>) -> Option<Affine> {
        brush_transform.map(|transform| self.brush_correction * transform)
    }
}

impl Default for GraphicsState {
    fn default() -> Self {
        Self {
            transform: Affine::IDENTITY,
            fill: PaintBrush::solid(Color::BLACK),
            stroke: PaintBrush::solid(Color::BLACK),
            stroke_style: Stroke::new(1.0).with_caps(Cap::Butt).with_join(Join::Miter),
            composite: CompositeState::default(),
            alpha: 1.0,
            drop_shadow: None,
            style: None,
            shadows_ignore_transforms: false,
        }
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
        even_odd: bool,
        path: BezPath,
        encoded: bool,
    },
    ImageMask(Rc<ImageMaskLayer>),
    Transparency {
        restore_composite: CompositeState,
    },
    FilteredTransparency {
        restore_composite: CompositeState,
    },
}

impl PartialEq for LayerKind {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Clip {
                    even_odd: left_rule,
                    path: left_path,
                    ..
                },
                Self::Clip {
                    even_odd: right_rule,
                    path: right_path,
                    ..
                },
            ) => left_rule == right_rule && left_path == right_path,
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
    clip: BezPath,
}

struct FilteredTransparencyLayer {
    parent_scene: Scene,
    reopened_layers: Vec<LayerKind>,
    operations: Vec<ImageFilterOperation>,
    opacity: f32,
    composite: CompositeState,
}

/// Production Vello representation of one `WebCore` display list.
pub struct VelloScene {
    scene: Scene,
    extent: PageExtent,
    state: GraphicsState,
    saved_states: Vec<SavedState>,
    layers: Vec<LayerKind>,
    filtered_transparency_layers: Vec<FilteredTransparencyLayer>,
    current_path: Option<BezPath>,
    external_images: Vec<ExternalImage>,
    filtered_images: Vec<FilteredImage>,
    pattern_images: Vec<PatternImage>,
    operation_count: usize,
}

impl VelloScene {
    /// Creates an empty scene for the exact physical page extent.
    pub fn new(extent: PageExtent) -> Self {
        Self {
            scene: Scene::new(),
            extent,
            state: GraphicsState::default(),
            saved_states: Vec::new(),
            layers: Vec::new(),
            filtered_transparency_layers: Vec::new(),
            current_path: None,
            external_images: Vec::new(),
            filtered_images: Vec::new(),
            pattern_images: Vec::new(),
            operation_count: 0,
        }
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
            .expect("WebCore display list restored Vello state without a matching save");
        assert!(
            saved.purpose == SavedStatePurpose::Explicit,
            "WebCore display list restored Vello state across a transparency layer"
        );
        let saved_is_prefix = self.layers.len() >= saved.layers.len()
            && self.layers[..saved.layers.len()] == saved.layers;
        if saved_is_prefix {
            while self.layers.len() > saved.layers.len() {
                let layer = self
                    .layers
                    .pop()
                    .expect("Vello layer depth was checked before restore");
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
                "WebCore restored Vello clips across a transparency-layer reset"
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

    /// Sets the solid fill brush.
    pub fn set_fill_color(&mut self, color: Rgba8) {
        self.state.fill = PaintBrush::solid(color.color());
        self.operation_count += 1;
    }

    /// Sets the solid stroke brush.
    pub fn set_stroke_color(&mut self, color: Rgba8) {
        self.state.stroke = PaintBrush::solid(color.color());
        self.operation_count += 1;
    }

    /// Sets the current fill brush to a `WebCore` gradient.
    pub fn set_fill_gradient(
        &mut self,
        definition: GradientDefinition,
        gradient_space_transform: Transform2d,
    ) {
        self.state.fill = PaintBrush::gradient(definition, gradient_space_transform);
        self.operation_count += 1;
    }

    /// Sets the current stroke brush to a `WebCore` gradient.
    pub fn set_stroke_gradient(
        &mut self,
        definition: GradientDefinition,
        gradient_space_transform: Transform2d,
    ) {
        self.state.stroke = PaintBrush::gradient(definition, gradient_space_transform);
        self.operation_count += 1;
    }

    /// Sets the current fill brush to a GPU-resident external-image pattern.
    #[allow(clippy::too_many_arguments)]
    pub fn set_fill_external_pattern(
        &mut self,
        image: NativeImageDescriptor,
        pattern_transform: Transform2d,
        repeat_x: bool,
        repeat_y: bool,
        interpolation_quality: u8,
    ) {
        let image = Self::external_image(image);
        self.state.fill = PaintBrush::pattern(
            image,
            pattern_transform,
            repeat_x,
            repeat_y,
            interpolation_quality,
        );
        self.operation_count += 1;
    }

    /// Sets the current stroke brush to a GPU-resident external-image pattern.
    #[allow(clippy::too_many_arguments)]
    pub fn set_stroke_external_pattern(
        &mut self,
        image: NativeImageDescriptor,
        pattern_transform: Transform2d,
        repeat_x: bool,
        repeat_y: bool,
        interpolation_quality: u8,
    ) {
        let image = Self::external_image(image);
        self.state.stroke = PaintBrush::pattern(
            image,
            pattern_transform,
            repeat_x,
            repeat_y,
            interpolation_quality,
        );
        self.operation_count += 1;
    }

    /// Sets the current `WebCore` Porter-Duff operator and CSS blend mode.
    ///
    /// # Panics
    ///
    /// Panics when either discriminant is unknown or cannot be represented by
    /// Vello.
    pub fn set_composite_mode(&mut self, composite_operator: u8, blend_mode: u8) {
        self.state.composite = CompositeState::from_webcore(composite_operator, blend_mode);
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
            "WebCore supplied an invalid Vello global alpha"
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
            "WebCore supplied invalid Vello drop-shadow state"
        );
        self.state.drop_shadow = Some(DropShadow {
            offset: (offset_x, offset_y),
            radius,
            color: color.color(),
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

    /// Applies an anisotropic Gaussian style to the next transparency group.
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
        let path = self.transformed_path(&rect);
        self.push_clip(false, path);
        self.operation_count += 1;
    }

    /// Excludes the active path from the current clip.
    ///
    /// The hole is transformed into render-target coordinates and combined
    /// with the page extent using the even-odd rule.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn clip_out_path(&mut self) {
        let mut hole = self.take_path();
        hole.apply_affine(self.state.transform);
        let mut clip: BezPath = self.extent.rect().path_elements(0.1).collect();
        clip.extend(hole);
        self.push_clip(true, clip);
        self.operation_count += 1;
    }

    /// Intersects subsequent drawing with a GPU-resident alpha mask.
    ///
    /// # Panics
    ///
    /// Panics when the destination is empty or has non-finite dimensions, or
    /// when the external image format is unsupported.
    pub fn clip_to_external_image(&mut self, image: NativeImageDescriptor, destination: Rect) {
        assert!(
            destination.width().is_finite()
                && destination.height().is_finite()
                && destination.width() > 0.0
                && destination.height() > 0.0,
            "WebCore supplied an invalid Vello image-mask destination"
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
        let clip = self.transformed_path(&destination);
        self.ensure_layers_encoded();
        self.scene.push_layer(
            Fill::NonZero,
            BlendMode::default(),
            1.0,
            Affine::IDENTITY,
            &clip,
        );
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
            "WebCore reset the Vello clip inside a transparency layer"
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
            CompositeState::from_webcore(composite_operator, blend_mode),
            self.state.alpha,
        );
    }

    fn begin_transparency_layer_with_composite(&mut self, composite: CompositeState, opacity: f32) {
        assert!(
            opacity.is_finite() && (0.0..=1.0).contains(&opacity),
            "WebCore supplied an invalid Vello transparency opacity"
        );
        self.saved_states.push(SavedState {
            purpose: SavedStatePurpose::Transparency,
            state: self.state.clone(),
            layers: self.layers.clone(),
        });
        let restore_composite = self.state.composite;
        self.ensure_layers_encoded();
        if let Some(style) = self.state.style.clone() {
            let parent_scene = std::mem::replace(&mut self.scene, Scene::new());
            let mut reopened_layers = self
                .layers
                .iter()
                .filter(|layer| matches!(layer, LayerKind::Clip { .. } | LayerKind::ImageMask(_)))
                .cloned()
                .collect::<Vec<_>>();
            for layer in &mut reopened_layers {
                Self::reopen_layer(&mut self.scene, layer);
            }
            self.filtered_transparency_layers
                .push(FilteredTransparencyLayer {
                    parent_scene,
                    reopened_layers,
                    operations: vec![style],
                    opacity,
                    composite,
                });
            self.layers
                .push(LayerKind::FilteredTransparency { restore_composite });
            self.state.composite = CompositeState::default();
            self.operation_count += 1;
            return;
        }
        self.scene.push_layer(
            Fill::NonZero,
            composite.blend,
            opacity,
            Affine::IDENTITY,
            &self.extent.rect(),
        );
        self.layers
            .push(LayerKind::Transparency { restore_composite });
        self.state.composite = CompositeState::default();
        self.operation_count += 1;
    }

    /// Ends the most recent transparency layer.
    ///
    /// # Panics
    ///
    /// Panics when no Vello layer is active.
    pub fn end_transparency_layer(&mut self) {
        assert!(
            !self.saved_states.is_empty()
                || matches!(
                    self.layers.last(),
                    Some(LayerKind::Transparency { .. } | LayerKind::FilteredTransparency { .. })
                ),
            "WebCore ended Vello transparency while the active layer was not transparency"
        );
        let saved = self
            .saved_states
            .pop()
            .expect("WebCore ended a Vello transparency layer without saved graphics state");
        assert!(
            saved.purpose == SavedStatePurpose::Transparency,
            "WebCore ended a Vello transparency layer across an explicit save"
        );
        assert!(
            self.layers.len() > saved.layers.len(),
            "WebCore ended a Vello transparency layer after its layer state was removed"
        );
        while self.layers.len() > saved.layers.len() + 1 {
            let layer = self
                .layers
                .pop()
                .expect("Vello transparency layer depth was checked before restore");
            self.close_layer(&layer);
        }
        let restore_composite = match self.layers.last().cloned() {
            Some(LayerKind::Transparency { restore_composite }) => {
                self.scene.pop_layer();
                restore_composite
            }
            Some(LayerKind::FilteredTransparency { restore_composite }) => {
                let filtered_layer = self
                    .filtered_transparency_layers
                    .pop()
                    .expect("Vello filtered transparency lost its parent scene");
                self.finish_filtered_transparency_layer(filtered_layer);
                restore_composite
            }
            _ => {
                panic!(
                    "WebCore ended Vello transparency while the active layer was not transparency"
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
        let source_scene = std::mem::replace(&mut self.scene, filtered_layer.parent_scene);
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
            .expect("validated Vello filter capture extent");
        let (capture_width, capture_height) = capture_extent.pixel_size();
        let filtered_image = ImageData {
            data: Blob::new(Arc::new(Vec::<u8>::new())),
            format: ImageFormat::Rgba8,
            alpha_type: ImageAlphaType::AlphaPremultiplied,
            width: capture_width.get(),
            height: capture_height.get(),
        };
        let capture_scene = if capture.x0 == 0.0 && capture.y0 == 0.0 {
            source_scene
        } else {
            let mut capture_scene = Scene::new();
            capture_scene.append(
                &source_scene,
                Some(Affine::translate((-capture.x0, -capture.y0))),
            );
            capture_scene
        };
        self.scene.push_layer(
            Fill::NonZero,
            filtered_layer.composite.blend,
            filtered_layer.opacity,
            Affine::IDENTITY,
            &page,
        );
        self.scene.draw_image(
            &ImageBrush::new(filtered_image.clone()),
            if capture.x0 == 0.0 && capture.y0 == 0.0 {
                Affine::IDENTITY
            } else {
                Affine::translate((capture.x0, capture.y0))
            },
        );
        self.scene.pop_layer();
        self.filtered_images.push(FilteredImage {
            image: filtered_image,
            scene: capture_scene,
            graph: ImageFilterGraph::linear(filtered_layer.operations, capture_extent.rect()),
        });
    }

    /// Fills a rectangle using the current state.
    pub fn fill_rect(&mut self, rect: Rect) {
        let paint = self.state.fill.clone();
        let composite = self.state.composite;
        self.draw_with_shadow(
            composite,
            |sink| sink.draw_rounded_rect_shadow(rect, 0.0),
            |sink, composite| sink.fill_paint(Fill::NonZero, &paint, &rect, composite),
        );
        self.operation_count += 1;
    }

    /// Fills a rectangle with an explicit solid color.
    pub fn fill_rect_with_color(&mut self, rect: Rect, color: Rgba8) {
        let brush = color.color().multiply_alpha(self.state.alpha);
        let composite = self.state.composite;
        self.draw_with_shadow(
            composite,
            |sink| sink.draw_rounded_rect_shadow(rect, 0.0),
            |sink, composite| sink.fill_shape(Fill::NonZero, brush, None, &rect, composite),
        );
        self.operation_count += 1;
    }

    /// Fills a rectangle with `WebCore` Porter-Duff and blend semantics.
    ///
    /// # Panics
    ///
    /// Panics for composite or blend operations that Peniko cannot represent.
    pub fn fill_composited_rect(
        &mut self,
        rect: Rect,
        color: Rgba8,
        composite_operator: u8,
        blend_mode: u8,
    ) {
        let brush = color.color().multiply_alpha(self.state.alpha);
        self.draw_with_shadow(
            CompositeState::from_webcore(composite_operator, blend_mode),
            |sink| sink.draw_rounded_rect_shadow(rect, 0.0),
            |sink, composite| sink.fill_shape(Fill::NonZero, brush, None, &rect, composite),
        );
        self.operation_count += 1;
    }

    /// Fills a rectangle with an adaptively sampled `WebCore` gradient.
    ///
    /// # Panics
    ///
    /// Panics for unknown spread modes or invalid radial aspect ratios.
    pub fn fill_gradient(
        &mut self,
        rect: Rect,
        definition: GradientDefinition,
        gradient_space_transform: Transform2d,
    ) {
        let (gradient, brush_transform) =
            webcore_gradient(definition, gradient_space_transform.affine());
        let gradient = gradient.multiply_alpha(self.state.alpha);
        let composite = self.state.composite;
        self.draw_with_shadow(
            composite,
            |sink| sink.draw_rounded_rect_shadow(rect, 0.0),
            |sink, composite| {
                sink.fill_shape(
                    Fill::NonZero,
                    &gradient,
                    Some(brush_transform),
                    &rect,
                    composite,
                );
            },
        );
        self.operation_count += 1;
    }

    /// Strokes a rectangle using the current state.
    pub fn stroke_rect(&mut self, rect: Rect, width: f64) {
        let mut stroke = self.state.stroke_style.clone();
        stroke.width = width;
        let paint = self.state.stroke.clone();
        let composite = self.state.composite;
        self.draw_with_shadow(
            composite,
            |sink| sink.draw_stroke_shadow(&stroke, &rect),
            |sink, composite| sink.stroke_paint(&stroke, &paint, &rect, composite),
        );
        self.operation_count += 1;
    }

    /// Draws a line using the current stroke state.
    pub fn draw_line(&mut self, start: Point, end: Point) {
        let stroke = self.state.stroke_style.clone();
        let line = Line::new(start, end);
        let paint = self.state.stroke.clone();
        let composite = self.state.composite;
        self.draw_with_shadow(
            composite,
            |sink| sink.draw_stroke_shadow(&stroke, &line),
            |sink, composite| sink.stroke_paint(&stroke, &paint, &line, composite),
        );
        self.operation_count += 1;
    }

    /// Fills an ellipse bounded by a rectangle.
    ///
    /// # Panics
    ///
    pub fn fill_ellipse(&mut self, rect: Rect) {
        let ellipse = Ellipse::from_rect(rect);
        let paint = self.state.fill.clone();
        let composite = self.state.composite;
        self.draw_with_shadow(
            composite,
            |sink| sink.draw_shape_shadow(Fill::NonZero, &ellipse),
            |sink, composite| sink.fill_paint(Fill::NonZero, &paint, &ellipse, composite),
        );
        self.operation_count += 1;
    }

    /// Strokes an ellipse bounded by a rectangle.
    pub fn stroke_ellipse(&mut self, rect: Rect) {
        let stroke = self.state.stroke_style.clone();
        let ellipse = Ellipse::from_rect(rect);
        let paint = self.state.stroke.clone();
        let composite = self.state.composite;
        self.draw_with_shadow(
            composite,
            |sink| sink.draw_stroke_shadow(&stroke, &ellipse),
            |sink, composite| sink.stroke_paint(&stroke, &paint, &ellipse, composite),
        );
        self.operation_count += 1;
    }

    /// Fills a rounded rectangle with independent corner radii.
    ///
    /// # Panics
    ///
    /// Panics when an active drop shadow is combined with nonuniform radii.
    pub fn fill_rounded_rect(&mut self, rect: Rect, radii: RoundedRectRadii) {
        let paint = self.state.fill.clone();
        let composite = self.state.composite;
        let has_shadow = self.state.drop_shadow.is_some();
        self.draw_with_shadow(
            composite,
            |sink| {
                if has_shadow {
                    let corner_radius = radii.as_single_radius().expect(
                        "WebCore requested a drop shadow for a rounded rectangle with nonuniform radii",
                    );
                    sink.draw_rounded_rect_shadow(rect, corner_radius);
                }
            },
            |sink, composite| {
                sink.fill_paint(
                    Fill::NonZero,
                    &paint,
                    &RoundedRect::from_rect(rect, radii),
                    composite,
                );
            },
        );
        self.operation_count += 1;
    }

    /// Draws a GPU-resident external image through a Vello image override.
    ///
    /// # Panics
    ///
    /// Panics for zero-sized source or destination rectangles, an unknown
    /// interpolation quality, or an active drop shadow.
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
            "WebCore supplied an invalid Vello external-image rectangle"
        );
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
        let quality = image_quality(interpolation_quality);
        let (clear_destination, composite_operator) =
            external_image_composition(image.format(), self.state.alpha, composite_operator);
        if clear_destination {
            self.clear_shape(&destination);
        }
        let image = Self::external_image(image);
        let brush = ImageBrush::new(image.image.clone())
            .with_quality(quality)
            .multiply_alpha(self.state.alpha);
        let image_transform = image_transform.affine();
        assert!(
            image_transform.determinant().is_finite() && image_transform.determinant() != 0.0,
            "WebCore supplied a singular Vello external-image transform"
        );
        let image_transform = self.state.transform * image_transform;
        let clip = self.transformed_path(&destination);
        self.ensure_layers_encoded();
        self.scene.push_layer(
            Fill::NonZero,
            webcore_blend_mode(composite_operator, blend_mode),
            1.0,
            Affine::IDENTITY,
            &clip,
        );
        self.scene.draw_image(&brush, image_transform);
        self.scene.pop_layer();
        self.external_images.push(image);
        self.operation_count += 1;
    }

    /// The drop shadow that would actually paint, if any.
    ///
    /// A shadow with no alpha, or with neither blur nor offset, covers nothing,
    /// so a draw under it is an ordinary draw and must not pay for a filter
    /// round trip that would resample the result.
    fn painting_drop_shadow(&self) -> Option<&DropShadow> {
        let shadow = self.state.drop_shadow.as_ref()?;
        if shadow.color.components[3] <= 0.0
            || (shadow.radius == 0.0 && shadow.offset == (0.0, 0.0))
        {
            return None;
        }
        Some(shadow)
    }

    /// The active shadow's device-space offset and blur deviation.
    ///
    /// A canvas shadow offset and blur are defined to ignore the current
    /// transform, so they are already device-space quantities. Everywhere else
    /// the offset travels with the transform and the blur follows its smallest
    /// scale, matching `shadow_transform_and_sigma`.
    fn shadow_device_offset_and_sigma(&self, shadow: &DropShadow) -> ((f64, f64), f64) {
        if self.state.shadows_ignore_transforms {
            return (shadow.offset, shadow.radius / 2.0);
        }
        let coefficients = self.state.transform.as_coeffs();
        let offset = (
            coefficients[0] * shadow.offset.0 + coefficients[2] * shadow.offset.1,
            coefficients[1] * shadow.offset.0 + coefficients[3] * shadow.offset.1,
        );
        let spectral_norm = self.state.transform.spectral_norm();
        let minimum_scale = if spectral_norm == 0.0 {
            0.0
        } else {
            self.state.transform.determinant().abs() / spectral_norm
        };
        (offset, shadow.radius / 2.0 * minimum_scale)
    }

    /// Draws a GPU-resident external image together with the active drop
    /// shadow.
    ///
    /// The shadow is the image's own alpha, blurred, offset, and tinted, with
    /// the image composited over it. That is the `feDropShadow` decomposition,
    /// which the GPU filter graph already performs in one operation, so the
    /// shadow costs no CPU readback and no second image upload.
    ///
    /// The source is captured in device space, because a canvas shadow offset
    /// and blur do not follow the current transform and the filter would
    /// otherwise scale them with it.
    #[allow(
        clippy::too_many_arguments,
        reason = "the shadowed path takes the same draw parameters as the plain one"
    )]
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
        let quality = image_quality(interpolation_quality);
        let (clear_destination, composite_operator) =
            external_image_composition(image.format(), self.state.alpha, composite_operator);
        if clear_destination {
            self.clear_shape(&destination);
        }
        let external = Self::external_image(image);
        let brush = ImageBrush::new(external.image.clone())
            .with_quality(quality)
            .multiply_alpha(self.state.alpha);
        let image_transform = image_transform.affine();
        assert!(
            image_transform.determinant().is_finite() && image_transform.determinant() != 0.0,
            "WebCore supplied a singular Vello external-image transform"
        );
        let clip = self.transformed_path(&destination);
        let mut source_scene = Scene::new();
        source_scene.push_clip_layer(Fill::NonZero, Affine::IDENTITY, &clip);
        source_scene.draw_image(&brush, self.state.transform * image_transform);
        source_scene.pop_layer();

        let (offset, sigma) = self.shadow_device_offset_and_sigma(&shadow);
        let color = shadow.color.to_rgba8();
        let graph = ImageFilterGraph::linear(
            vec![ImageFilterOperation::DropShadow {
                sigma_x: filter_parameter(sigma),
                sigma_y: filter_parameter(sigma),
                offset_x: filter_parameter(offset.0),
                offset_y: filter_parameter(offset.1),
                color: Rgba8 {
                    red: color.r,
                    green: color.g,
                    blue: color.b,
                    alpha: color.a,
                },
                opacity: shadow.opacity * self.state.alpha,
            }],
            self.extent.rect(),
        );
        let blend = webcore_blend_mode(composite_operator, blend_mode);
        self.append_filtered_external_image(
            external,
            source_scene,
            clip.bounding_box(),
            graph,
            FilteredImagePlacement {
                base_transform: Affine::IDENTITY,
                blend,
                alpha: 1.0,
            },
        );
    }

    /// Draws a GPU-resident external image through ordered Gaussian stages.
    ///
    /// The source scene, intermediate textures, and final composition remain
    /// GPU-resident. The operation list is non-empty and every stage carries
    /// finite parameters valid for its operation type.
    ///
    /// # Panics
    ///
    /// Panics when geometry, transforms, image metadata, or a filter operation
    /// violates the typed WebCore-to-Vello contract.
    #[allow(clippy::too_many_arguments)]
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
            "WebCore supplied an invalid Vello filtered-image source rectangle"
        );
        assert!(
            !graph.nodes.is_empty(),
            "WebCore supplied an empty Vello image-filter pipeline"
        );
        assert!(
            self.state.drop_shadow.is_none(),
            "WebCore requested a filtered Vello image with a graphics-state drop shadow"
        );
        graph.validate();

        let quality = image_quality(interpolation_quality);
        let external = Self::external_image(image);
        let source_brush = ImageBrush::new(external.image.clone()).with_quality(quality);
        let image_transform = image_transform.affine();
        assert!(
            image_transform.determinant().is_finite() && image_transform.determinant() != 0.0,
            "WebCore supplied a singular Vello filtered-image transform"
        );
        let source_clip: BezPath = source_rect.path_elements(0.1).collect();
        let mut source_scene = Scene::new();
        source_scene.push_clip_layer(Fill::NonZero, Affine::IDENTITY, &source_clip);
        source_scene.draw_image(&source_brush, image_transform);
        source_scene.pop_layer();

        let placement = FilteredImagePlacement {
            base_transform: self.state.transform,
            blend: self.state.composite.blend,
            alpha: self.state.alpha,
        };
        self.append_filtered_external_image(external, source_scene, source_rect, graph, placement);
    }

    /// Runs a filter graph over a rendered source scene and composites it.
    ///
    /// `source_scene` is expressed in the space that `base_transform` maps to
    /// the page. An SVG filter renders its source in user space and lets the
    /// graphics state place the result; a canvas shadow renders in device space
    /// so its offset and blur stay independent of the current transform.
    fn append_filtered_external_image(
        &mut self,
        external: ExternalImage,
        mut source_scene: Scene,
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
            .expect("validated Vello external-filter capture extent");
        let (capture_width, capture_height) = capture_extent.pixel_size();
        if capture.x0 != 0.0 || capture.y0 != 0.0 {
            let mut capture_scene = Scene::new();
            capture_scene.append(
                &source_scene,
                Some(Affine::translate((-capture.x0, -capture.y0))),
            );
            source_scene = capture_scene;
            graph.translate_spatial_origin((capture.x0, capture.y0));
        }
        let filtered_image = ImageData {
            data: Blob::new(Arc::new(Vec::<u8>::new())),
            format: ImageFormat::Rgba8,
            alpha_type: ImageAlphaType::AlphaPremultiplied,
            width: capture_width.get(),
            height: capture_height.get(),
        };
        let output_transform = if capture.x0 == 0.0 && capture.y0 == 0.0 {
            placement.base_transform
        } else {
            placement.base_transform * Affine::translate((capture.x0, capture.y0))
        };
        self.ensure_layers_encoded();
        self.scene.push_layer(
            Fill::NonZero,
            placement.blend,
            placement.alpha,
            placement.base_transform,
            &page,
        );
        self.scene.draw_image(
            &ImageBrush::new(filtered_image.clone()).with_quality(ImageQuality::Low),
            output_transform,
        );
        self.scene.pop_layer();
        self.external_images.push(external);
        self.filtered_images.push(FilteredImage {
            image: filtered_image,
            scene: source_scene,
            graph,
        });
        self.operation_count += 1;
    }

    /// Draws a repeated, transformed external-image tile through a
    /// GPU-generated repeat cell.
    ///
    /// # Panics
    ///
    /// Panics for invalid geometry, a singular pattern transform, an unknown
    /// image option, or an active drop shadow.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_external_image_pattern(
        &mut self,
        image: NativeImageDescriptor,
        destination: Rect,
        tile: Rect,
        pattern_transform: Transform2d,
        phase: Point,
        spacing: (f64, f64),
        interpolation_quality: u8,
        composite_operator: u8,
        blend_mode: u8,
    ) {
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
            "WebCore requested a Vello image pattern with a drop shadow"
        );
        let pattern = pattern_transform.affine();
        let cell = PatternCell::new(tile, pattern, spacing);
        let cell_scale_x = f64::from(cell.pixel_width.get()) / cell.width;
        let cell_scale_y = f64::from(cell.pixel_height.get()) / cell.height;

        let external = Self::external_image(image);
        let quality = image_quality(interpolation_quality);
        let mut source = Scene::new();
        let tile_destination = Rect::new(
            0.0,
            0.0,
            tile.width() * cell_scale_x,
            tile.height() * cell_scale_y,
        );
        source.push_clip_layer(Fill::NonZero, Affine::IDENTITY, &tile_destination);
        source.draw_image(
            &ImageBrush::new(external.image.clone()).with_quality(quality),
            Affine::scale_non_uniform(cell_scale_x, cell_scale_y)
                * Affine::translate((-tile.x0, -tile.y0)),
        );
        source.pop_layer();

        let pattern_image = ImageData {
            data: Blob::new(Arc::new(Vec::<u8>::new())),
            format: ImageFormat::Rgba8,
            alpha_type: ImageAlphaType::AlphaPremultiplied,
            width: cell.pixel_width.get(),
            height: cell.pixel_height.get(),
        };
        let transformed_tile_origin = pattern * Point::new(tile.x0, tile.y0);
        let brush_transform = Affine::translate((
            phase.x + transformed_tile_origin.x,
            phase.y + transformed_tile_origin.y,
        )) * pattern
            * Affine::scale_non_uniform(
                cell.width / f64::from(cell.pixel_width.get()),
                cell.height / f64::from(cell.pixel_height.get()),
            );
        let brush = ImageBrush::new(pattern_image.clone())
            .with_extend(Extend::Repeat)
            .with_quality(quality)
            .multiply_alpha(self.state.alpha);
        self.fill_shape(
            Fill::NonZero,
            &brush,
            Some(brush_transform),
            &destination,
            CompositeState::from_webcore(composite_operator, blend_mode),
        );
        self.external_images.push(external);
        self.pattern_images.push(PatternImage {
            image: pattern_image,
            scene: source,
        });
        self.operation_count += 1;
    }

    fn external_image(descriptor: NativeImageDescriptor) -> ExternalImage {
        ExternalImage {
            native_handle: ExternalImageHandle::retain(descriptor),
            width: descriptor.width,
            height: descriptor.height,
            format: descriptor.format,
            image: ImageData {
                data: Blob::new(Arc::new(Vec::<u8>::new())),
                format: ImageFormat::Rgba8,
                alpha_type: ImageAlphaType::AlphaPremultiplied,
                width: descriptor.width.get(),
                height: descriptor.height.get(),
            },
        }
    }

    /// Draws a shape and the active drop shadow as one composited operation.
    ///
    /// A shape and its shadow reach the destination through a single
    /// composite: `WebCore` treats them as one drawing operation, so a
    /// non-default operator must see their union as its source. Drawing them
    /// one after the other would composite the destination against the shadow
    /// and then again against the shape, which is a different image for every
    /// operator that is not `source-over`.
    ///
    /// Grouping costs a layer, so it is only paid for when there is both a
    /// shadow to draw and an operator that can tell the difference.
    fn draw_with_shadow(
        &mut self,
        composite: CompositeState,
        shadow: impl FnOnce(&mut Self),
        paint: impl FnOnce(&mut Self, CompositeState),
    ) {
        if composite.is_default() || self.painting_drop_shadow().is_none() {
            shadow(self);
            paint(self, composite);
            return;
        }
        self.ensure_layers_encoded();
        let bounds = self.extent.rect();
        self.scene.push_layer(
            Fill::NonZero,
            composite.blend,
            1.0,
            Affine::IDENTITY,
            &bounds,
        );
        // The shadow is the group's initial content, so the shape composites
        // against it before the group reaches the page. `WebCore` resolves a
        // shape against its own shadow first and the destination second, which
        // is why the operator appears on both the inner draw and the group.
        shadow(self);
        paint(self, composite);
        self.scene.pop_layer();
    }

    fn draw_rounded_rect_shadow(&mut self, rect: Rect, corner_radius: f64) {
        self.draw_shape_shadow(
            Fill::NonZero,
            &RoundedRect::new(rect.x0, rect.y0, rect.x1, rect.y1, corner_radius),
        );
    }

    fn draw_shape_shadow(&mut self, fill: Fill, shape: &impl Shape) {
        self.draw_shape_shadow_with_geometry(fill, shape, self.current_paint_geometry());
    }

    fn draw_shape_shadow_with_geometry(
        &mut self,
        fill: Fill,
        shape: &impl Shape,
        geometry: PaintGeometry,
    ) {
        let Some(shadow) = self.shadow_paint_with_geometry(geometry) else {
            return;
        };
        self.ensure_layers_encoded();
        if !shadow.requires_blur {
            self.scene
                .fill(fill, shadow.transform, shadow.color, None, shape);
            return;
        }

        let mut source = Scene::new();
        source.fill(fill, shadow.transform, shadow.color, None, shape);
        self.append_blurred_shadow(source, shadow.sigma);
    }

    fn draw_stroke_shadow(&mut self, stroke: &Stroke, shape: &impl Shape) {
        self.draw_stroke_shadow_with_geometry(stroke, shape, self.current_paint_geometry());
    }

    fn draw_stroke_shadow_with_geometry(
        &mut self,
        stroke: &Stroke,
        shape: &impl Shape,
        geometry: PaintGeometry,
    ) {
        let Some(shadow) = self.shadow_paint_with_geometry(geometry) else {
            return;
        };
        self.ensure_layers_encoded();
        if !shadow.requires_blur {
            self.scene
                .stroke(stroke, shadow.transform, shadow.color, None, shape);
            return;
        }

        let mut source = Scene::new();
        source.stroke(stroke, shadow.transform, shadow.color, None, shape);
        self.append_blurred_shadow(source, shadow.sigma);
    }

    fn shadow_paint_with_geometry(&self, geometry: PaintGeometry) -> Option<ShadowPaint> {
        let shadow = self.state.drop_shadow.as_ref()?;
        if shadow.color.components[3] <= 0.0
            || (shadow.radius == 0.0 && shadow.offset == (0.0, 0.0))
        {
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

    fn append_blurred_shadow(&mut self, source: Scene, sigma: f64) {
        let (width, height) = self.extent.pixel_size();
        let image = ImageData {
            data: Blob::new(Arc::new(Vec::<u8>::new())),
            format: ImageFormat::Rgba8,
            alpha_type: ImageAlphaType::AlphaPremultiplied,
            width: width.get(),
            height: height.get(),
        };
        self.scene
            .draw_image(&ImageBrush::new(image.clone()), Affine::IDENTITY);
        self.filtered_images.push(FilteredImage {
            image,
            scene: source,
            graph: ImageFilterGraph::linear(
                vec![ImageFilterOperation::GaussianBlur {
                    sigma_x: sigma
                        .to_f32()
                        .expect("WebCore drop-shadow radius exceeds Vello precision"),
                    sigma_y: sigma
                        .to_f32()
                        .expect("WebCore drop-shadow radius exceeds Vello precision"),
                    edge_mode: 0,
                }],
                self.extent.rect(),
            ),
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

        let spectral_norm = shape_transform.spectral_norm();
        let minimum_scale = if spectral_norm == 0.0 {
            0.0
        } else {
            shape_transform.determinant().abs() / spectral_norm
        };
        (
            shape_transform * offset,
            shadow.radius / 2.0 * minimum_scale,
        )
    }

    /// Draws the active drop shadow inside the active hole path.
    ///
    /// The shadow source is the even-odd area between `outer` and the hole.
    /// Its blurred result is clipped back to the unshifted hole, producing
    /// `WebCore`'s inset-shadow semantics without CPU image transport.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn draw_inset_shadow(&mut self, outer: Rect) {
        let hole = self.take_path();
        let Some(shadow) = self.state.drop_shadow.clone() else {
            self.operation_count += 1;
            return;
        };
        if shadow.color.components[3] <= 0.0 {
            self.operation_count += 1;
            return;
        }

        let mut source_shape: BezPath = outer.path_elements(0.1).collect();
        source_shape.extend(hole.clone());
        let (source_transform, sigma) =
            self.shadow_transform_and_sigma(&shadow, self.state.transform);
        let color = shadow
            .color
            .multiply_alpha(shadow.opacity * self.state.alpha);
        let clip = self.transformed_path(&hole);
        let composite = self.state.composite;
        self.ensure_layers_encoded();
        // The clip is also the composite group: an inset shadow is one drawing
        // operation, so a non-default operator sees the whole shadow as its
        // source. A default operator makes this layer a plain clip.
        self.scene
            .push_layer(Fill::NonZero, composite.blend, 1.0, Affine::IDENTITY, &clip);
        if shadow.radius == 0.0 {
            self.scene
                .fill(Fill::EvenOdd, source_transform, color, None, &source_shape);
        } else {
            let mut source = Scene::new();
            source.fill(Fill::EvenOdd, source_transform, color, None, &source_shape);
            let (width, height) = self.extent.pixel_size();
            let image = ImageData {
                data: Blob::new(Arc::new(Vec::<u8>::new())),
                format: ImageFormat::Rgba8,
                alpha_type: ImageAlphaType::AlphaPremultiplied,
                width: width.get(),
                height: height.get(),
            };
            self.scene
                .draw_image(&ImageBrush::new(image.clone()), Affine::IDENTITY);
            self.filtered_images.push(FilteredImage {
                image,
                scene: source,
                graph: ImageFilterGraph::linear(
                    vec![ImageFilterOperation::GaussianBlur {
                        sigma_x: sigma
                            .to_f32()
                            .expect("WebCore inset-shadow radius exceeds Vello precision"),
                        sigma_y: sigma
                            .to_f32()
                            .expect("WebCore inset-shadow radius exceeds Vello precision"),
                        edge_mode: 0,
                    }],
                    self.extent.rect(),
                ),
            });
        }
        self.scene.pop_layer();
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
            "WebCore began a Vello path while another path was active"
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
        let fill = if even_odd {
            Fill::EvenOdd
        } else {
            Fill::NonZero
        };
        let paint = self.state.fill.clone();
        let composite = self.state.composite;
        self.draw_with_shadow(
            composite,
            |sink| sink.draw_shape_shadow(fill, &path),
            |sink, composite| sink.fill_paint(fill, &paint, &path, composite),
        );
        self.operation_count += 1;
    }

    /// Fills a glyph outline after canonicalizing equivalent text origins.
    ///
    /// `WebCore` can partition the same device-space glyph position between the
    /// graphics transform and the glyph anchor in multiple equivalent ways.
    /// Canonicalization prevents that partition from changing Vello coverage.
    pub fn fill_glyph_path(&mut self) {
        let mut path = self.take_path();
        let geometry = self.canonicalize_glyph_path(&mut path);
        let paint = self.state.fill.clone();
        let composite = self.state.composite;
        self.draw_with_shadow(
            composite,
            |sink| sink.draw_shape_shadow_with_geometry(Fill::NonZero, &path, geometry),
            |sink, composite| {
                sink.fill_paint_with_geometry(Fill::NonZero, &paint, &path, composite, geometry);
            },
        );
        self.operation_count += 1;
    }

    /// Strokes and consumes the active path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn stroke_path(&mut self) {
        let path = self.take_path();
        let stroke = self.state.stroke_style.clone();
        let paint = self.state.stroke.clone();
        let composite = self.state.composite;
        self.draw_with_shadow(
            composite,
            |sink| sink.draw_stroke_shadow(&stroke, &path),
            |sink, composite| sink.stroke_paint(&stroke, &paint, &path, composite),
        );
        self.operation_count += 1;
    }

    /// Strokes a glyph outline after canonicalizing equivalent text origins.
    pub fn stroke_glyph_path(&mut self) {
        let mut path = self.take_path();
        let geometry = self.canonicalize_glyph_path(&mut path);
        let stroke = self.state.stroke_style.clone();
        let paint = self.state.stroke.clone();
        let composite = self.state.composite;
        self.draw_with_shadow(
            composite,
            |sink| sink.draw_stroke_shadow_with_geometry(&stroke, &path, geometry),
            |sink, composite| {
                sink.stroke_paint_with_geometry(&stroke, &paint, &path, composite, geometry);
            },
        );
        self.operation_count += 1;
    }

    /// Clips and consumes the active path.
    ///
    /// # Panics
    ///
    /// Panics when no path is active.
    pub fn clip_path(&mut self, even_odd: bool) {
        let mut path = self.take_path();
        path.apply_affine(self.state.transform);
        self.push_clip(even_odd, path);
        self.operation_count += 1;
    }

    /// Closes the current Vello encoding for GPU submission while preserving
    /// logical graphics state and clip state for the next display-list batch.
    ///
    /// # Panics
    ///
    /// Panics when a path or transparency layer crosses a submission boundary.
    #[must_use]
    pub fn take_submission_scene(&mut self) -> Self {
        assert!(
            self.current_path.is_none(),
            "WebCore submitted a Vello scene with an unconsumed path"
        );
        assert!(
            !self.layers.iter().any(|layer| {
                matches!(
                    layer,
                    LayerKind::Transparency { .. } | LayerKind::FilteredTransparency { .. }
                )
            }),
            "WebCore submitted a Vello scene inside a transparency layer"
        );
        let layers = self.layers.clone();
        self.close_layers();
        let scene = std::mem::replace(&mut self.scene, Scene::new());
        self.layers = layers;
        self.reopen_layers();
        self.operation_count = 0;
        Self {
            scene,
            extent: self.extent,
            state: GraphicsState::default(),
            saved_states: Vec::new(),
            layers: Vec::new(),
            filtered_transparency_layers: Vec::new(),
            current_path: None,
            external_images: std::mem::take(&mut self.external_images),
            filtered_images: std::mem::take(&mut self.filtered_images),
            pattern_images: std::mem::take(&mut self.pattern_images),
            operation_count: 0,
        }
    }

    /// Clears a rectangle using Porter-Duff clear composition.
    pub fn clear_rect(&mut self, rect: Rect) {
        self.clear_shape(&rect);
        self.operation_count += 1;
    }

    fn clear_shape(&mut self, shape: &impl Shape) {
        self.clear_shape_with_geometry(shape, self.current_paint_geometry());
    }

    fn clear_shape_with_geometry(&mut self, shape: &impl Shape, geometry: PaintGeometry) {
        self.ensure_layers_encoded();
        self.scene.push_layer(
            Fill::NonZero,
            BlendMode::new(Mix::Normal, Compose::DestOut),
            1.0,
            geometry.shape_transform,
            shape,
        );
        self.scene.fill(
            Fill::NonZero,
            geometry.shape_transform,
            Color::WHITE,
            None,
            shape,
        );
        self.scene.pop_layer();
    }

    /// Returns the number of translated display-list operations.
    pub const fn operation_count(&self) -> usize {
        self.operation_count
    }

    /// Completes recording and returns the production Vello scene.
    ///
    /// # Panics
    ///
    /// Panics when the display list left a path, graphics state, or layer
    /// unbalanced.
    pub fn finish(self) -> Scene {
        let submission = self.finish_submission();
        assert!(
            submission.external_images.is_empty()
                && submission.filtered_images.is_empty()
                && submission.pattern_images.is_empty(),
            "Vello scene with dependent images requires submission-aware rendering"
        );
        submission.scene
    }

    /// Completes recording and returns the scene with external GPU resources.
    ///
    /// # Panics
    ///
    /// Panics when the display list left a path, graphics state, or layer
    /// unbalanced.
    pub fn finish_submission(self) -> SceneSubmission {
        assert!(
            self.current_path.is_none(),
            "WebCore finished a Vello scene with an unconsumed path"
        );
        assert!(
            self.saved_states.is_empty(),
            "WebCore finished a Vello scene with saved graphics state"
        );
        assert_eq!(
            self.layers.len(),
            0,
            "WebCore finished a Vello scene with active layers"
        );
        assert!(
            self.filtered_transparency_layers.is_empty(),
            "WebCore finished a Vello scene with detached filtered transparency groups"
        );
        SceneSubmission {
            scene: self.scene,
            external_images: unique_external_images(self.external_images),
            filtered_images: self.filtered_images,
            pattern_images: self.pattern_images,
        }
    }

    fn path(&mut self) -> &mut BezPath {
        self.current_path
            .as_mut()
            .expect("WebCore supplied a Vello path element without begin_path")
    }

    fn take_path(&mut self) -> BezPath {
        self.current_path
            .take()
            .expect("WebCore consumed a Vello path without begin_path")
    }

    fn current_paint_geometry(&self) -> PaintGeometry {
        PaintGeometry::current(self.state.transform)
    }

    fn canonicalize_glyph_path(&self, path: &mut BezPath) -> PaintGeometry {
        fn canonicalize_point(point: &mut Point) {
            point.x = f64::from(
                point
                    .x
                    .to_f32()
                    .expect("WebCore glyph path exceeds Vello coordinate precision"),
            );
            point.y = f64::from(
                point
                    .y
                    .to_f32()
                    .expect("WebCore glyph path exceeds Vello coordinate precision"),
            );
        }

        path.apply_affine(self.state.transform);
        let bounds = path.bounding_box();
        let origin = (bounds.x0, bounds.y0);
        path.apply_affine(Affine::translate((-origin.0, -origin.1)));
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

    fn transformed_path(&self, shape: &impl Shape) -> BezPath {
        let mut path: BezPath = shape.path_elements(0.1).collect();
        path.apply_affine(self.state.transform);
        path
    }

    fn fill_paint(
        &mut self,
        fill: Fill,
        paint: &PaintBrush,
        shape: &impl Shape,
        composite: CompositeState,
    ) {
        self.fill_paint_with_geometry(fill, paint, shape, composite, self.current_paint_geometry());
    }

    fn fill_paint_with_geometry(
        &mut self,
        fill: Fill,
        paint: &PaintBrush,
        shape: &impl Shape,
        composite: CompositeState,
        geometry: PaintGeometry,
    ) {
        self.ensure_layers_encoded();
        let pattern_clip = paint
            .pattern
            .as_ref()
            .and_then(|pattern| self.pattern_clip(pattern, geometry));
        if let Some(clip) = &pattern_clip {
            self.scene
                .push_clip_layer(Fill::NonZero, Affine::IDENTITY, clip);
        }
        self.fill_shape_with_geometry(
            fill,
            &paint.brush.clone().multiply_alpha(self.state.alpha),
            geometry.corrected_brush_transform(paint.transform),
            shape,
            composite,
            geometry,
        );
        if pattern_clip.is_some() {
            self.scene.pop_layer();
        }
        if let Some(pattern) = &paint.pattern {
            self.external_images.push(pattern.image.clone());
        }
    }

    fn stroke_paint(
        &mut self,
        stroke: &Stroke,
        paint: &PaintBrush,
        shape: &impl Shape,
        composite: CompositeState,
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
        shape: &impl Shape,
        composite: CompositeState,
        geometry: PaintGeometry,
    ) {
        self.ensure_layers_encoded();
        let pattern_clip = paint
            .pattern
            .as_ref()
            .and_then(|pattern| self.pattern_clip(pattern, geometry));
        if let Some(clip) = &pattern_clip {
            self.scene
                .push_clip_layer(Fill::NonZero, Affine::IDENTITY, clip);
        }
        self.stroke_shape_with_geometry(
            stroke,
            &paint.brush.clone().multiply_alpha(self.state.alpha),
            geometry.corrected_brush_transform(paint.transform),
            shape,
            composite,
            geometry,
        );
        if pattern_clip.is_some() {
            self.scene.pop_layer();
        }
        if let Some(pattern) = &paint.pattern {
            self.external_images.push(pattern.image.clone());
        }
    }

    fn pattern_clip(&self, pattern: &PatternPaint, geometry: PaintGeometry) -> Option<BezPath> {
        if pattern.repeat_x && pattern.repeat_y {
            return None;
        }
        let image_to_device =
            geometry.shape_transform * geometry.brush_correction * pattern.image_to_user;
        let determinant = image_to_device.determinant();
        assert!(
            determinant.is_finite(),
            "WebCore supplied a non-finite Vello brush-pattern transform"
        );
        if determinant == 0.0 {
            return Some(BezPath::new());
        }
        let page_in_image = image_to_device
            .inverse()
            .transform_rect_bbox(self.extent.rect());
        let image_rect = pattern_domain(
            page_in_image,
            f64::from(pattern.image.width.get()),
            f64::from(pattern.image.height.get()),
            pattern.repeat_x,
            pattern.repeat_y,
        );
        let mut clip: BezPath = image_rect.path_elements(0.1).collect();
        clip.apply_affine(image_to_device);
        Some(clip)
    }

    fn fill_shape<'a>(
        &mut self,
        fill: Fill,
        brush: impl Into<BrushRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
        composite: CompositeState,
    ) {
        self.fill_shape_with_geometry(
            fill,
            brush,
            brush_transform,
            shape,
            composite,
            self.current_paint_geometry(),
        );
    }

    fn fill_shape_with_geometry<'a>(
        &mut self,
        fill: Fill,
        brush: impl Into<BrushRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
        composite: CompositeState,
        geometry: PaintGeometry,
    ) {
        self.ensure_layers_encoded();
        let brush = brush.into();
        let mut blend = composite.blend;
        match blend.compose {
            Compose::Clear => {
                self.clear_shape_with_geometry(shape, geometry);
                return;
            }
            Compose::Copy => {
                if !matches!(brush, Brush::Solid(color) if color.components[3] >= 1.0) {
                    self.clear_shape_with_geometry(shape, geometry);
                }
                blend.compose = Compose::SrcOver;
            }
            _ => {}
        }
        if blend == BlendMode::default() {
            self.scene.fill(
                fill,
                geometry.shape_transform,
                brush,
                brush_transform,
                shape,
            );
            return;
        }

        self.scene
            .push_layer(fill, blend, 1.0, geometry.shape_transform, shape);
        self.scene.fill(
            fill,
            geometry.shape_transform,
            brush,
            brush_transform,
            shape,
        );
        self.scene.pop_layer();
    }

    fn stroke_shape_with_geometry<'a>(
        &mut self,
        stroke: &Stroke,
        brush: impl Into<BrushRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
        composite: CompositeState,
        geometry: PaintGeometry,
    ) {
        self.ensure_layers_encoded();
        let mut blend = composite.blend;
        match blend.compose {
            Compose::Clear => {
                self.clear_stroke_with_geometry(stroke, shape, geometry);
                return;
            }
            Compose::Copy => {
                self.clear_stroke_with_geometry(stroke, shape, geometry);
                blend.compose = Compose::SrcOver;
            }
            _ => {}
        }
        if blend == BlendMode::default() {
            self.scene.stroke(
                stroke,
                geometry.shape_transform,
                brush,
                brush_transform,
                shape,
            );
            return;
        }

        self.scene
            .push_layer(stroke, blend, 1.0, geometry.shape_transform, shape);
        self.scene.stroke(
            stroke,
            geometry.shape_transform,
            brush,
            brush_transform,
            shape,
        );
        self.scene.pop_layer();
    }

    fn clear_stroke_with_geometry(
        &mut self,
        stroke: &Stroke,
        shape: &impl Shape,
        geometry: PaintGeometry,
    ) {
        self.scene.push_layer(
            stroke,
            BlendMode::new(Mix::Normal, Compose::DestOut),
            1.0,
            geometry.shape_transform,
            shape,
        );
        self.scene
            .stroke(stroke, geometry.shape_transform, Color::WHITE, None, shape);
        self.scene.pop_layer();
    }

    fn push_clip(&mut self, even_odd: bool, path: BezPath) {
        self.layers.push(LayerKind::Clip {
            even_odd,
            path,
            encoded: false,
        });
    }

    fn ensure_layers_encoded(&mut self) {
        for layer in &mut self.layers {
            if let LayerKind::Clip {
                even_odd,
                path,
                encoded,
            } = layer
            {
                if *encoded {
                    continue;
                }
                let fill = if *even_odd {
                    Fill::EvenOdd
                } else {
                    Fill::NonZero
                };
                self.scene.push_clip_layer(fill, Affine::IDENTITY, path);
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
        if let LayerKind::ImageMask(mask) = layer {
            self.scene.push_layer(
                Fill::NonZero,
                BlendMode::new(Mix::Normal, Compose::DestIn),
                1.0,
                Affine::IDENTITY,
                &mask.clip,
            );
            self.scene.draw_image(
                &ImageBrush::new(mask.image.image.clone()).with_quality(ImageQuality::Medium),
                mask.image_transform,
            );
            self.scene.pop_layer();
            self.external_images.push(mask.image.clone());
        }
        self.scene.pop_layer();
    }

    fn reopen_layers(&mut self) {
        for layer in &mut self.layers {
            assert!(
                !matches!(
                    layer,
                    LayerKind::Transparency { .. } | LayerKind::FilteredTransparency { .. }
                ),
                "transparency layers cannot cross a Vello submission"
            );
            Self::reopen_layer(&mut self.scene, layer);
        }
    }

    fn reopen_layer(scene: &mut Scene, layer: &mut LayerKind) {
        match layer {
            LayerKind::Clip {
                even_odd,
                path,
                encoded,
            } => {
                let fill = if *even_odd {
                    Fill::EvenOdd
                } else {
                    Fill::NonZero
                };
                scene.push_clip_layer(fill, Affine::IDENTITY, path);
                *encoded = true;
            }
            LayerKind::ImageMask(mask) => scene.push_layer(
                Fill::NonZero,
                BlendMode::default(),
                1.0,
                Affine::IDENTITY,
                &mask.clip,
            ),
            LayerKind::Transparency { .. } | LayerKind::FilteredTransparency { .. } => {}
        }
    }
}

fn pattern_domain(
    page_in_image: Rect,
    image_width: f64,
    image_height: f64,
    repeat_x: bool,
    repeat_y: bool,
) -> Rect {
    Rect::new(
        if repeat_x { page_in_image.x0 } else { 0.0 },
        if repeat_y { page_in_image.y0 } else { 0.0 },
        if repeat_x {
            page_in_image.x1
        } else {
            image_width
        },
        if repeat_y {
            page_in_image.y1
        } else {
            image_height
        },
    )
}

struct PatternCell {
    width: f64,
    height: f64,
    pixel_width: NonZeroU32,
    pixel_height: NonZeroU32,
}

impl PatternCell {
    fn new(tile: Rect, pattern: Affine, spacing: (f64, f64)) -> Self {
        assert!(
            pattern.determinant().is_finite() && pattern.determinant() != 0.0,
            "WebCore supplied a singular Vello pattern transform"
        );
        let coefficients = pattern.as_coeffs();
        let horizontal_scale = coefficients[0].hypot(coefficients[1]);
        let vertical_scale = coefficients[2].hypot(coefficients[3]);
        let width = tile.width() + spacing.0 / horizontal_scale;
        let height = tile.height() + spacing.1 / vertical_scale;
        let extent = PageExtent::new(width, height).expect("validated Vello pattern cell");
        let (pixel_width, pixel_height) = extent.pixel_size();
        Self {
            width,
            height,
            pixel_width,
            pixel_height,
        }
    }
}

fn image_quality(interpolation_quality: u8) -> ImageQuality {
    match interpolation_quality {
        0 | 2 => ImageQuality::Medium,
        1 | 3 => ImageQuality::Low,
        4 => ImageQuality::High,
        _ => panic!("WebCore supplied an unknown Vello image interpolation quality"),
    }
}

/// Validates repeated-image geometry and reports whether it covers any area.
///
/// A degenerate pattern is not a malformed one, and CSS gives it a defined
/// result: paint nothing. A zero-extent destination or tile covers no area. A
/// non-finite phase means the repeat has no placement at all, which is what
/// `background-size: 0` produces, because `WebCore` derives the phase from that
/// specified size and divides by zero. The reference port paints nothing in the
/// same situation.
///
/// # Panics
///
/// Panics when the geometry is malformed rather than degenerate: a non-finite
/// or negative extent, a tile outside its image, or invalid spacing.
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
        "WebCore supplied an invalid Vello pattern destination {destination:?}"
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
        "WebCore supplied an invalid Vello pattern tile {tile:?}"
    );
    assert!(
        tile.x1 <= image_width && tile.y1 <= image_height,
        "WebCore supplied a Vello pattern tile {tile:?} outside its {image_width} by {image_height} image"
    );
    assert!(
        spacing.0.is_finite() && spacing.1.is_finite() && spacing.0 >= 0.0 && spacing.1 >= 0.0,
        "WebCore supplied invalid Vello pattern spacing {spacing:?}"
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

/// How a filtered external image is placed on the page.
#[derive(Clone, Copy)]
struct FilteredImagePlacement {
    /// Maps the captured source space onto the page.
    base_transform: Affine,
    /// Blend applied when the filtered result is composited.
    blend: BlendMode,
    /// Layer alpha applied when the filtered result is composited.
    alpha: f32,
}

/// Narrows a device-space filter parameter to the `f32` a GPU stage takes.
///
/// Blur deviations and shadow offsets are device pixel counts, so a real one is
/// far inside `f32` range. A value that is not is a geometry error rather than
/// a rounding one, so reject it instead of folding it to an infinity.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the range is asserted before narrowing"
)]
fn filter_parameter(value: f64) -> f32 {
    assert!(
        value.is_finite() && value.abs() <= f64::from(f32::MAX),
        "Vello filter parameter {value} does not fit a GPU stage parameter"
    );
    value as f32
}

/// Keeps one entry per image resource identity.
///
/// A paint records its image every time it is used, so two shapes filled with
/// the same pattern record the same resource twice. Vello binds a texture to a
/// resource identity and rejects binding one that already has an override, so
/// the duplicate has to be gone before the submission reaches the renderer.
fn unique_external_images(images: Vec<ExternalImage>) -> Vec<ExternalImage> {
    let mut seen = HashSet::new();
    images
        .into_iter()
        .filter(|image| seen.insert(image.image.data.id()))
        .collect()
}

fn webcore_gradient(
    definition: GradientDefinition,
    mut brush_transform: Affine,
) -> (Gradient, Affine) {
    let mut gradient = match definition.geometry {
        GradientGeometry::Linear { start, end } => Gradient::new_linear(start, end),
        GradientGeometry::Radial {
            start_center,
            end_center,
            start_radius,
            end_radius,
            aspect_ratio,
        } => {
            assert!(
                aspect_ratio.is_finite() && aspect_ratio != 0.0,
                "WebCore supplied an invalid Vello radial-gradient aspect ratio {aspect_ratio} for centers {start_center:?} and {end_center:?} with radii {start_radius} and {end_radius}"
            );
            // WebCore reports width divided by height, so a mirrored gradient
            // box makes the ratio negative. The ratio is applied as a scale
            // about the gradient's own center, and a radial gradient is
            // symmetric about that center, so mirroring an axis reproduces the
            // same ellipse. Only the magnitude changes the shape.
            let aspect_ratio = aspect_ratio.abs();
            if (aspect_ratio - 1.0).abs() > f32::EPSILON {
                let aspect_transform = Affine::translate(start_center.to_vec2())
                    * Affine::scale_non_uniform(1.0, 1.0 / f64::from(aspect_ratio))
                    * Affine::translate(-start_center.to_vec2());
                brush_transform *= aspect_transform;
            }
            Gradient::new_two_point_radial(start_center, start_radius, end_center, end_radius)
        }
        GradientGeometry::Conic {
            center,
            angle_radians,
        } => Gradient::new_sweep(
            center,
            angle_radians - std::f32::consts::FRAC_PI_2,
            angle_radians + std::f32::consts::TAU - std::f32::consts::FRAC_PI_2,
        ),
    };
    gradient.extend = match definition.spread_method {
        0 => Extend::Pad,
        1 => Extend::Reflect,
        2 => Extend::Repeat,
        _ => panic!("WebCore supplied an unknown Vello gradient spread method"),
    };
    gradient.interpolation_cs = ColorSpaceTag::Srgb;
    gradient.interpolation_alpha_space = if definition.alpha_premultiplied {
        InterpolationAlphaSpace::Premultiplied
    } else {
        InterpolationAlphaSpace::Unpremultiplied
    };
    gradient
        .stops
        .extend(definition.stops.into_iter().map(|stop| ColorStop {
            offset: stop.offset,
            color: DynamicColor {
                cs: ColorSpaceTag::Srgb,
                flags: Flags::default(),
                components: stop.components,
            },
        }));
    (gradient, brush_transform)
}

fn webcore_blend_mode(composite_operator: u8, blend_mode: u8) -> BlendMode {
    let mix = match blend_mode {
        1 | 17 | 18 => Mix::Normal,
        2 => Mix::Multiply,
        3 => Mix::Screen,
        4 => Mix::Darken,
        5 => Mix::Lighten,
        6 => Mix::Overlay,
        7 => Mix::ColorDodge,
        8 => Mix::ColorBurn,
        9 => Mix::HardLight,
        10 => Mix::SoftLight,
        11 => Mix::Difference,
        12 => Mix::Exclusion,
        13 => Mix::Hue,
        14 => Mix::Saturation,
        15 => Mix::Color,
        16 => Mix::Luminosity,
        _ => panic!("WebCore supplied an unknown Vello blend mode"),
    };
    let compose = match blend_mode {
        17 => Compose::PlusDarker,
        18 => Compose::PlusLighter,
        _ => match composite_operator {
            0 => Compose::Clear,
            1 => Compose::Copy,
            2 | 13 => Compose::SrcOver,
            3 => Compose::SrcIn,
            4 => Compose::SrcOut,
            5 => Compose::SrcAtop,
            6 => Compose::DestOver,
            7 => Compose::DestIn,
            8 => Compose::DestOut,
            9 => Compose::DestAtop,
            10 => Compose::Xor,
            11 => Compose::PlusDarker,
            12 => Compose::PlusLighter,
            _ => panic!("WebCore supplied an unknown Vello composite operator"),
        },
    };
    let mix = match (composite_operator, blend_mode) {
        (_, 17 | 18) | (11, _) => Mix::Normal,
        (13, _) => Mix::Difference,
        _ => mix,
    };
    BlendMode::new(mix, compose)
}

fn external_image_composition(
    format: NativeImageFormat,
    alpha: f32,
    composite_operator: u8,
) -> (bool, u8) {
    const COPY: u8 = 1;
    const SOURCE_OVER: u8 = 2;
    if composite_operator != COPY {
        return (false, composite_operator);
    }

    let source_is_opaque = matches!(format, NativeImageFormat::Bgrx8) && alpha >= 1.0;
    (!source_is_opaque, SOURCE_OVER)
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "linux")]
    use super::{ExternalImageHandle, NativeImageDescriptor};
    use super::{
        NativeImageFormat, PageExtent, PatternCell, Rgba8, Transform2d, VelloScene,
        external_image_composition, pattern_domain,
    };
    #[cfg(target_os = "linux")]
    use std::{
        io::{Read, Write},
        os::{fd::AsRawFd, unix::net::UnixStream},
    };
    use vello::kurbo::{BezPath, Cap, Join, Point, Rect};

    #[test]
    fn defaults_match_webcore_stroke_geometry() {
        let extent = PageExtent::new(640.0, 480.0).expect("page extent");
        let scene = VelloScene::new(extent);
        assert_eq!(scene.state.stroke_style.start_cap, Cap::Butt);
        assert_eq!(scene.state.stroke_style.end_cap, Cap::Butt);
        assert_eq!(scene.state.stroke_style.join, Join::Miter);
    }

    #[test]
    fn filtered_transparency_captures_source_outside_page_for_large_shadow_offset() {
        let extent = PageExtent::new(1600.0, 1200.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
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
        assert_eq!(submission.filtered_images[0].image.width, 3200);
        assert_eq!(submission.filtered_images[0].image.height, 2800);
    }

    #[test]
    fn opaque_external_image_copy_uses_source_over_without_a_clear() {
        assert_eq!(
            external_image_composition(NativeImageFormat::Bgrx8, 1.0, 1),
            (false, 2)
        );
        assert_eq!(
            external_image_composition(NativeImageFormat::Bgrx8, 1.0, 6),
            (false, 6)
        );
    }

    #[test]
    fn alpha_external_image_copy_clears_then_uses_source_over() {
        assert_eq!(
            external_image_composition(NativeImageFormat::Rgba8, 1.0, 1),
            (true, 2)
        );
        assert_eq!(
            external_image_composition(NativeImageFormat::Bgra8, 1.0, 1),
            (true, 2)
        );
        assert_eq!(
            external_image_composition(NativeImageFormat::Bgrx8, 0.5, 1),
            (true, 2)
        );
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
            0,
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
        let _ = NativeImageDescriptor::from_bridge(0, 16, 16, 0, 0, 63, 0);
    }

    #[test]
    fn records_balanced_transforms_clips_and_geometry() {
        let extent = PageExtent::new(640.0, 480.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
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
        assert_eq!(scene.operation_count(), 7);
        let encoded = scene.finish();
        assert!(!encoded.encoding().is_empty());
    }

    #[test]
    fn transform_component_order_matches_webcore() {
        let transform = Transform2d {
            a: 2.0,
            b: 3.0,
            c: 4.0,
            d: 5.0,
            e: 6.0,
            f: 7.0,
        }
        .affine();
        for (actual, expected) in transform
            .as_coeffs()
            .into_iter()
            .zip([2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        {
            assert!((actual - expected).abs() < f64::EPSILON);
        }
    }

    #[test]
    fn canonical_glyph_geometry_merges_equivalent_origin_partitions() {
        fn glyph_path(x: f64) -> BezPath {
            let mut path = BezPath::new();
            path.move_to((x, 4.0));
            path.line_to((x + 122.0, 4.0));
            path.line_to((x + 122.0, 88.0));
            path.close_path();
            path
        }

        let extent = PageExtent::new(800.0, 600.0).expect("page extent");
        let mut first = VelloScene::new(extent);
        first.set_transform(Transform2d {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 32.642_856_6,
            f: 129.0,
        });
        let mut first_path = glyph_path(0.749_998_093);
        let first_geometry = first.canonicalize_glyph_path(&mut first_path);

        let mut second = VelloScene::new(extent);
        second.set_transform(Transform2d {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 8.0,
            f: 129.0,
        });
        let mut second_path = glyph_path(25.392_850_9);
        let second_geometry = second.canonicalize_glyph_path(&mut second_path);

        assert_eq!(first_path, second_path);
        assert_eq!(
            first_geometry.shape_transform,
            second_geometry.shape_transform
        );
        assert_eq!(
            first_geometry.shape_transform * first_geometry.brush_correction,
            first.state.transform
        );
        assert_eq!(
            second_geometry.shape_transform * second_geometry.brush_correction,
            second.state.transform
        );
    }

    #[test]
    #[should_panic(
        expected = "WebCore ended Vello transparency while the active layer was not transparency"
    )]
    fn transparency_cannot_consume_a_clip_layer() {
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
        scene.clip_rect(Rect::new(0.0, 0.0, 32.0, 32.0));
        scene.end_transparency_layer();
    }

    #[test]
    fn a_shadow_under_a_non_default_operator_composites_once() {
        // `WebCore` composites a shape and its shadow against the destination
        // as a single operation. Both draws therefore have to reach the scene
        // inside one composite group, and the group has to close: an unbalanced
        // layer would corrupt every draw that follows it in the frame.
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
        scene.set_drop_shadow(
            4.0,
            4.0,
            2.0,
            Rgba8 {
                red: 0,
                green: 0,
                blue: 0,
                alpha: 255,
            },
            1.0,
        );
        // `source-in`, an operator whose result differs when the destination is
        // composited twice instead of once.
        scene.set_composite_mode(3, 1);
        let before = scene.operation_count();
        scene.fill_rect(Rect::new(8.0, 8.0, 32.0, 32.0));
        scene.stroke_rect(Rect::new(8.0, 8.0, 32.0, 32.0), 2.0);
        scene.fill_ellipse(Rect::new(8.0, 8.0, 32.0, 32.0));
        assert_eq!(scene.operation_count() - before, 3);
        // The blurred shadow makes the frame depend on a filtered image, so it
        // has to leave through the submission path; `finish` rejects it.
        let _ = scene.take_submission_scene().finish_submission();
    }

    #[test]
    fn an_inset_shadow_under_a_non_default_operator_composites_once() {
        let extent = PageExtent::new(64.0, 64.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
        scene.set_drop_shadow(
            2.0,
            2.0,
            1.0,
            Rgba8 {
                red: 0,
                green: 0,
                blue: 0,
                alpha: 255,
            },
            1.0,
        );
        scene.set_composite_mode(3, 1);
        scene.begin_path();
        scene.path_move_to(Point::new(8.0, 8.0));
        scene.path_line_to(Point::new(32.0, 8.0));
        scene.path_line_to(Point::new(32.0, 32.0));
        scene.path_close();
        let before = scene.operation_count();
        scene.draw_inset_shadow(Rect::new(0.0, 0.0, 64.0, 64.0));
        assert_eq!(scene.operation_count() - before, 1);
        let _ = scene.take_submission_scene().finish_submission();
    }

    #[test]
    fn reset_clip_returns_to_an_unlayered_scene() {
        let extent = PageExtent::new(32.0, 32.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
        scene.clip_rect(Rect::new(0.0, 0.0, 16.0, 16.0));
        scene.reset_clip();
        scene.fill_rect(Rect::new(0.0, 0.0, 32.0, 32.0));
        assert_eq!(scene.operation_count(), 3);
        let _ = scene.finish();
    }

    #[test]
    fn external_image_pattern_cell_preserves_affine_spacing() {
        let cell = PatternCell::new(
            Rect::new(6.0, 5.0, 38.0, 29.0),
            Transform2d {
                a: 1.25,
                b: 0.25,
                c: -0.125,
                d: 0.75,
                e: 0.0,
                f: 0.0,
            }
            .affine(),
            (9.0, 5.0),
        );

        assert!((39.0..40.0).contains(&cell.width));
        assert!((30.0..31.0).contains(&cell.height));
        assert_eq!(cell.pixel_width.get(), 40);
        assert_eq!(cell.pixel_height.get(), 31);
    }

    #[test]
    fn pattern_domain_clips_only_non_repeated_axes() {
        let visible = Rect::new(-17.0, -23.0, 301.0, 227.0);
        assert_eq!(
            pattern_domain(visible, 24.0, 32.0, true, false),
            Rect::new(-17.0, 0.0, 301.0, 32.0)
        );
        assert_eq!(
            pattern_domain(visible, 24.0, 32.0, false, true),
            Rect::new(0.0, -23.0, 24.0, 227.0)
        );
        assert_eq!(
            pattern_domain(visible, 24.0, 32.0, false, false),
            Rect::new(0.0, 0.0, 24.0, 32.0)
        );
    }
}
