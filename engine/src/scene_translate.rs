//! Lossless, bounded translator from validated `monel_ipc::draw::DrawOp` display
//! lists plus registered font/image/video-plane resource tables into
//! `monel_gpu_process::scene::CherenkovScene` submissions.

use std::collections::BTreeMap;

use kurbo::{Point, Rect, RoundedRectRadii};
use monel_gpu_process::scene::{
    CachedImageDraw, CherenkovScene, ColorF32 as GpuColorF32, ColorSpace as GpuColorSpace,
    GradientDefinition, GradientGeometry, GradientStop as GpuGradientStop, InterpolationQuality,
    PageExtent, PixelFormat, PositionedGlyph as GpuPositionedGlyph, RetainedAnimationDirection,
    RetainedAnimationFillMode, RetainedAnimationKeyframe, RetainedAnimationValue,
    RetainedLayerAnimation, RetainedLayerProps, RetainedTimingFunction, Rgba8,
    SceneConfigurationError, SceneSubmission, StrokeCap as GpuStrokeCap,
    StrokeJoin as GpuStrokeJoin, Transform2d as GpuTransform2d,
    VariationSetting as GpuVariationSetting,
};
use monel_ipc::draw::{
    BlendMode, CircularArc, ColorF32, ColorSpace, CompositeOperator, CornerRadii, DrawOp, FillRule,
    GradientSpread, GradientStop, ImageSampling, PathElement, RectF64, SceneReplaySummary,
    StrokeCap, StrokeJoin, Transform2d, VideoPlaneFormat, validate_draw_ops,
};
use monel_ipc::{
    ImagePixelFormat, LayerAnimation, LayerAnimationDirection, LayerAnimationFillMode,
    LayerAnimationValue, LayerTimingFunction, MAX_SCALE, MAX_VIEWPORT_DIM, ValidationError,
    for_each_packed_draw_op,
};
use thiserror::Error;

/// Metadata stored for one font registered via `EngineToHost::RegisterFont`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegisteredFontInfo {
    /// Engine-assigned font identifier.
    pub font_id: u64,
    /// Content hash for deduplication.
    pub content_hash: u64,
    /// Face index inside a font collection.
    pub face_index: u32,
}

/// Metadata stored for one raster image registered via `EngineToHost::RegisterImage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegisteredImageInfo {
    /// Engine-assigned image identifier.
    pub image_id: u64,
    /// Physical image width in pixels.
    pub width: u32,
    /// Physical image height in pixels.
    pub height: u32,
    /// Source pixel format.
    pub format: ImagePixelFormat,
    /// Whether alpha is premultiplied.
    pub premultiplied: bool,
}

impl RegisteredImageInfo {
    /// Returns whether this registered image ignores source alpha and is opaque.
    pub const fn is_opaque(self) -> bool {
        matches!(self.format, ImagePixelFormat::Bgrx8)
    }
}

/// Metadata binding a leased video plane to a GPU cached image slot in Cherenkov.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegisteredVideoPlaneInfo {
    /// Active IPC video plane lease identifier.
    pub lease_id: u64,
    /// Backing GPU cached image identifier registered with `SceneReplaySink`.
    pub cached_image_id: u64,
    /// Plane width in pixels.
    pub width: u32,
    /// Plane height in pixels.
    pub height: u32,
    /// Source video plane format.
    pub format: VideoPlaneFormat,
}

/// Host-side registry of fonts, images, and leased video planes referenced by
/// incoming `CommitFrame` display lists.
#[derive(Debug, Default, Clone)]
pub struct SceneResourceTable {
    fonts: BTreeMap<u64, RegisteredFontInfo>,
    images: BTreeMap<u64, RegisteredImageInfo>,
    video_planes: BTreeMap<u64, RegisteredVideoPlaneInfo>,
    // A newly registered ID cannot have been referenced by a validated picture.
    // Replacement or removal can change how the same commands are translated.
    invalidated_bindings: bool,
}

impl SceneResourceTable {
    /// Creates an empty resource table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or updates metadata for `font_id`.
    pub fn register_font(&mut self, font_id: u64, content_hash: u64, face_index: u32) {
        let old = self.fonts.insert(
            font_id,
            RegisteredFontInfo {
                font_id,
                content_hash,
                face_index,
            },
        );
        self.invalidated_bindings |= old.is_some();
    }

    /// Unregisters `font_id`, returning its prior metadata if present.
    pub fn unregister_font(&mut self, font_id: u64) -> Option<RegisteredFontInfo> {
        let removed = self.fonts.remove(&font_id);
        self.invalidated_bindings |= removed.is_some();
        removed
    }

    /// Registers or updates metadata for `image_id`.
    pub fn register_image(
        &mut self,
        image_id: u64,
        width: u32,
        height: u32,
        format: ImagePixelFormat,
        premultiplied: bool,
    ) {
        let image = RegisteredImageInfo {
            image_id,
            width,
            height,
            format,
            premultiplied,
        };
        // Pixel updates dirty the referencing layers in RenderRuntime. Only
        // changed metadata can alter translation of the same packed commands.
        let old = self.images.insert(image_id, image);
        self.invalidated_bindings |= old.is_some_and(|prior| prior != image);
    }

    /// Unregisters `image_id`, returning its prior metadata if present.
    pub fn unregister_image(&mut self, image_id: u64) -> Option<RegisteredImageInfo> {
        let removed = self.images.remove(&image_id);
        self.invalidated_bindings |= removed.is_some();
        removed
    }

    /// Binds a leased video plane (`lease_id`) to a Cherenkov cached image slot.
    pub fn register_video_plane(
        &mut self,
        lease_id: u64,
        cached_image_id: u64,
        width: u32,
        height: u32,
        format: VideoPlaneFormat,
    ) {
        let old = self.video_planes.insert(
            lease_id,
            RegisteredVideoPlaneInfo {
                lease_id,
                cached_image_id,
                width,
                height,
                format,
            },
        );
        self.invalidated_bindings |= old.is_some();
    }

    /// Unregisters a leased video plane, returning its prior binding if present.
    pub fn unregister_video_plane(&mut self, lease_id: u64) -> Option<RegisteredVideoPlaneInfo> {
        let removed = self.video_planes.remove(&lease_id);
        self.invalidated_bindings |= removed.is_some();
        removed
    }

    /// Returns metadata for `font_id`, if registered.
    pub fn font(&self, font_id: u64) -> Option<RegisteredFontInfo> {
        self.fonts.get(&font_id).copied()
    }

    /// Returns metadata for `image_id`, if registered.
    pub fn image(&self, image_id: u64) -> Option<RegisteredImageInfo> {
        self.images.get(&image_id).copied()
    }

    /// Returns metadata for video plane `lease_id`, if registered.
    pub fn video_plane(&self, lease_id: u64) -> Option<RegisteredVideoPlaneInfo> {
        self.video_planes.get(&lease_id).copied()
    }

    pub(crate) fn take_binding_invalidation(&mut self) -> bool {
        std::mem::take(&mut self.invalidated_bindings)
    }

    pub(crate) fn resource_counts(&self) -> (usize, usize) {
        (self.fonts.len(), self.images.len())
    }

    /// Returns all registered font IDs.
    pub fn font_ids(&self) -> Vec<u64> {
        self.fonts.keys().copied().collect()
    }

    /// Returns all registered image IDs.
    pub fn image_ids(&self) -> Vec<u64> {
        self.images.keys().copied().collect()
    }

    /// Clears every registered font, image, and video plane binding.
    pub fn clear(&mut self) {
        self.fonts.clear();
        self.images.clear();
        self.video_planes.clear();
        self.invalidated_bindings = true;
    }
}

/// Errors returned when validating or translating a `CommitFrame` display list.
#[derive(Debug, Error)]
pub enum SceneTranslateError {
    /// Viewport dimensions or scale factor were invalid.
    #[error("invalid frame viewport ({width}x{height} @ {scale}x): {reason}")]
    InvalidViewport {
        /// Logical viewport width.
        width: u32,
        /// Logical viewport height.
        height: u32,
        /// Device scale factor.
        scale: f32,
        /// Exact diagnostic reason.
        reason: &'static str,
    },
    /// Display-list validation via `monel_ipc::draw::validate_draw_ops` failed.
    #[error("invalid display list: {0}")]
    Validation(#[from] ValidationError),
    /// Cherenkov rejected the computed page extent.
    #[error("invalid Cherenkov page extent: {0}")]
    SceneConfig(#[from] SceneConfigurationError),
    /// A `DrawGlyphs` op referenced a font not registered in [`SceneResourceTable`].
    #[error("DrawGlyphs at op {op_index} referenced unregistered font {font_id}")]
    UnregisteredFont {
        /// Display-list operation index.
        op_index: usize,
        /// Missing font identifier.
        font_id: u64,
    },
    /// A `DrawImage` op referenced an image not registered in [`SceneResourceTable`].
    #[error("DrawImage at op {op_index} referenced unregistered image {image_id}")]
    UnregisteredImage {
        /// Display-list operation index.
        op_index: usize,
        /// Missing image identifier.
        image_id: u64,
    },
    /// A `DrawVideoPlane` op referenced a lease not bound in [`SceneResourceTable`].
    #[error("DrawVideoPlane at op {op_index} referenced unregistered video lease {lease_id}")]
    UnregisteredVideoPlane {
        /// Display-list operation index.
        op_index: usize,
        /// Missing video plane lease identifier.
        lease_id: u64,
    },
    /// Computed source-to-destination image transform was singular or non-finite.
    #[error("image/video draw at op {op_index} produced a singular or non-finite transform")]
    SingularImageTransform {
        /// Display-list operation index.
        op_index: usize,
    },
}

/// Output of [`translate_frame`]: compiled Cherenkov submission and replay summary.
pub struct TranslatedFrame {
    /// Compiled Cherenkov scene submission ready for `SceneReplaySink::submit_scene`.
    pub submission: SceneSubmission,
    /// Summary returned by `monel_ipc::draw::validate_draw_ops`.
    pub summary: SceneReplaySummary,
}

impl std::fmt::Debug for TranslatedFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TranslatedFrame")
            .field("extent", &self.submission.extent())
            .field(
                "filtered_image_count",
                &self.submission.filtered_image_count(),
            )
            .field("summary", &self.summary)
            .finish()
    }
}

/// Converts an IPC [`ImagePixelFormat`] into Cherenkov's [`PixelFormat`].
pub const fn ipc_pixel_format_to_gpu(format: ImagePixelFormat) -> PixelFormat {
    match format {
        ImagePixelFormat::Rgba8 => PixelFormat::Rgba8,
        ImagePixelFormat::Rgba8Unpremultiplied => PixelFormat::Rgba8Unpremultiplied,
        ImagePixelFormat::Bgra8 => PixelFormat::Bgra8,
        ImagePixelFormat::Bgrx8 => PixelFormat::Bgrx8,
        ImagePixelFormat::Rgb10 => PixelFormat::Rgb10,
        ImagePixelFormat::Rgb10A8 => PixelFormat::Rgb10A8,
        ImagePixelFormat::Rgba16F => PixelFormat::Rgba16F,
    }
}

/// Converts an IPC [`ColorSpace`] into Cherenkov's [`GpuColorSpace`].
pub const fn ipc_color_space_to_gpu(space: ColorSpace) -> GpuColorSpace {
    to_gpu_color_space(space)
}

/// Converts an IPC [`ImageSampling`] filter into Cherenkov's [`InterpolationQuality`].
pub const fn ipc_sampling_to_gpu(sampling: ImageSampling) -> InterpolationQuality {
    match sampling {
        ImageSampling::Nearest => InterpolationQuality::Nearest,
        ImageSampling::Linear => InterpolationQuality::Linear,
        ImageSampling::Cubic => InterpolationQuality::Cubic,
    }
}

fn translate_layer_animation(anim: &LayerAnimation) -> RetainedLayerAnimation {
    let direction = match anim.direction {
        LayerAnimationDirection::Normal => RetainedAnimationDirection::Normal,
        LayerAnimationDirection::Reverse => RetainedAnimationDirection::Reverse,
        LayerAnimationDirection::Alternate => RetainedAnimationDirection::Alternate,
        LayerAnimationDirection::AlternateReverse => RetainedAnimationDirection::AlternateReverse,
    };
    let fill_mode = match anim.fill_mode {
        LayerAnimationFillMode::None => RetainedAnimationFillMode::None,
        LayerAnimationFillMode::Forwards => RetainedAnimationFillMode::Forwards,
        LayerAnimationFillMode::Backwards => RetainedAnimationFillMode::Backwards,
        LayerAnimationFillMode::Both => RetainedAnimationFillMode::Both,
    };
    let keyframes = anim
        .keyframes
        .iter()
        .map(|kf| {
            let value = match kf.value {
                LayerAnimationValue::Opacity { value } => RetainedAnimationValue::Opacity(value),
                LayerAnimationValue::Transform {
                    tx,
                    ty,
                    rotate_rad,
                    sx,
                    sy,
                } => RetainedAnimationValue::Transform {
                    tx,
                    ty,
                    rotate_rad,
                    sx,
                    sy,
                },
            };
            let timing = match kf.timing {
                LayerTimingFunction::Linear => RetainedTimingFunction::Linear,
                LayerTimingFunction::CubicBezier { x1, y1, x2, y2 } => {
                    RetainedTimingFunction::CubicBezier { x1, y1, x2, y2 }
                }
            };
            RetainedAnimationKeyframe {
                offset: kf.offset,
                value,
                timing,
            }
        })
        .collect();
    RetainedLayerAnimation {
        duration_s: anim.duration_s,
        elapsed_s: anim.elapsed_s,
        iteration_count: anim.iteration_count,
        direction,
        fill_mode,
        paused: anim.paused,
        keyframes,
    }
}

/// Converts validated IPC [`monel_ipc::LayerProperties`] into GPU-process
/// [`RetainedLayerProps`].
pub fn translate_layer_properties(props: &monel_ipc::LayerProperties) -> RetainedLayerProps {
    RetainedLayerProps {
        bounds: to_kurbo_rect(props.bounds),
        anchor_point: props.anchor_point,
        transform: to_gpu_transform(props.transform),
        scroll_offset: props.scroll_offset,
        opacity: props.opacity,
        blend_mode: props.blend_mode.to_webcore(),
        masks_to_bounds: props.masks_to_bounds,
        rounded_clip: props
            .rounded_clip
            .map(|(rect, radii)| (to_kurbo_rect(rect), to_kurbo_radii(radii))),
        blur_sigma: props.blur_sigma,
        backdrop_blur_sigma: props.backdrop_blur_sigma,
        z_order: props.z_order,
        animations: props
            .animations
            .iter()
            .map(translate_layer_animation)
            .collect(),
    }
}

#[derive(Debug, Clone, Copy)]
struct TrackedDropShadow {
    offset_x: f64,
    offset_y: f64,
    blur_radius: f64,
    color: Rgba8,
    opacity: f32,
}

#[derive(Debug, Clone, Copy)]
struct TrackedGraphicsState {
    alpha: f32,
    composite_operator: CompositeOperator,
    blend_mode: BlendMode,
    drop_shadow: Option<TrackedDropShadow>,
}

impl Default for TrackedGraphicsState {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            composite_operator: CompositeOperator::SourceOver,
            blend_mode: BlendMode::Normal,
            drop_shadow: None,
        }
    }
}

impl TrackedGraphicsState {
    const fn is_default_composite(self) -> bool {
        matches!(self.composite_operator, CompositeOperator::SourceOver)
            && matches!(self.blend_mode, BlendMode::Normal)
    }
}

#[derive(Default)]
struct TranslateScratch {
    state_stack: Vec<TrackedGraphicsState>,
    glyphs: Vec<GpuPositionedGlyph>,
    variations: Vec<GpuVariationSetting>,
}

fn validate_frame_viewport(width: u32, height: u32, scale: f32) -> Result<(), SceneTranslateError> {
    if width == 0 || height == 0 || width > MAX_VIEWPORT_DIM || height > MAX_VIEWPORT_DIM {
        return Err(SceneTranslateError::InvalidViewport {
            width,
            height,
            scale,
            reason: "width and height must be in 1..=MAX_VIEWPORT_DIM",
        });
    }
    if !scale.is_finite() || scale <= 0.0 || scale > MAX_SCALE {
        return Err(SceneTranslateError::InvalidViewport {
            width,
            height,
            scale,
            reason: "scale must be finite and in (0.0, MAX_SCALE]",
        });
    }
    Ok(())
}

/// Validates `ops` via [`validate_draw_ops`] and translates every operation
/// losslessly into a [`CherenkovScene`] submission ready for GPU execution.
///
/// # Errors
///
/// Returns [`SceneTranslateError`] when viewport parameters are out of range,
/// display-list validation fails, or any glyph/image/video operation references
/// an unregistered resource.
pub fn translate_frame(
    width: u32,
    height: u32,
    scale: f32,
    ops: &[DrawOp],
    resources: &SceneResourceTable,
) -> Result<TranslatedFrame, SceneTranslateError> {
    validate_frame_viewport(width, height, scale)?;
    let summary = validate_draw_ops(ops)?;
    translate_prevalidated_frame_inner(width, height, scale, ops, resources, summary)
}

/// Translates a display list that was already validated by
/// `monel_ipc::ProtocolSession` (carrying its [`SceneReplaySummary`]) without
/// running a redundant second [`validate_draw_ops`] pass.
///
/// # Errors
///
/// Returns [`SceneTranslateError`] when viewport parameters are out of range or
/// any glyph/image/video operation references an unregistered resource.
pub fn translate_prevalidated_frame(
    width: u32,
    height: u32,
    scale: f32,
    ops: &[DrawOp],
    resources: &SceneResourceTable,
    summary: SceneReplaySummary,
) -> Result<TranslatedFrame, SceneTranslateError> {
    validate_frame_viewport(width, height, scale)?;
    translate_prevalidated_frame_inner(width, height, scale, ops, resources, summary)
}

/// Streams a compact binary `packed_ops` display list that has already been
/// validated by `monel_ipc::ProtocolSession` directly into a [`CherenkovScene`]
/// without allocating a temporary `Vec<DrawOp>` or per-op `Vec<PathElement>`s.
///
/// # Errors
///
/// Returns [`SceneTranslateError`] when viewport parameters are invalid, the
/// binary stream fails framing checks or `expected_op_count` mismatch, or any
/// operation references an unregistered resource.
pub fn translate_prevalidated_packed_frame(
    width: u32,
    height: u32,
    scale: f32,
    packed_ops: &[u8],
    expected_op_count: u32,
    resources: &SceneResourceTable,
) -> Result<SceneSubmission, SceneTranslateError> {
    validate_frame_viewport(width, height, scale)?;
    let physical_width = (f64::from(width) * f64::from(scale)).max(1.0);
    let physical_height = (f64::from(height) * f64::from(scale)).max(1.0);
    let extent = PageExtent::new(physical_width, physical_height)?;
    let mut scene = CherenkovScene::new(extent);
    if (scale - 1.0).abs() > f32::EPSILON {
        let scale_f64 = f64::from(scale);
        scene.scale(scale_f64, scale_f64);
    }

    let mut state = TrackedGraphicsState::default();
    let mut scratch = TranslateScratch {
        state_stack: Vec::with_capacity(16),
        glyphs: Vec::new(),
        variations: Vec::new(),
    };

    let decoded_count = for_each_packed_draw_op(
        packed_ops,
        SceneTranslateError::Validation,
        |op_index, op| {
            translate_op(
                op_index,
                op,
                resources,
                &mut scene,
                &mut state,
                &mut scratch,
            )
        },
    )?;
    if decoded_count != expected_op_count as usize {
        return Err(SceneTranslateError::Validation(
            ValidationError::InvalidValue {
                field: "op_count",
                reason: "declared op_count does not match packed_ops entry count",
            },
        ));
    }

    Ok(scene.finish_submission())
}

fn translate_prevalidated_frame_inner(
    width: u32,
    height: u32,
    scale: f32,
    ops: &[DrawOp],
    resources: &SceneResourceTable,
    summary: SceneReplaySummary,
) -> Result<TranslatedFrame, SceneTranslateError> {
    let physical_width = (f64::from(width) * f64::from(scale)).max(1.0);
    let physical_height = (f64::from(height) * f64::from(scale)).max(1.0);
    let extent = PageExtent::new(physical_width, physical_height)?;
    let mut scene = CherenkovScene::new(extent);
    if (scale - 1.0).abs() > f32::EPSILON {
        let scale_f64 = f64::from(scale);
        scene.scale(scale_f64, scale_f64);
    }

    let mut state = TrackedGraphicsState::default();
    let mut scratch = TranslateScratch {
        state_stack: Vec::with_capacity(summary.max_stack_depth.min(64)),
        glyphs: Vec::new(),
        variations: Vec::new(),
    };

    for (op_index, op) in ops.iter().enumerate() {
        translate_op(
            op_index,
            op,
            resources,
            &mut scene,
            &mut state,
            &mut scratch,
        )?;
    }

    let submission = scene.finish_submission();
    Ok(TranslatedFrame {
        submission,
        summary,
    })
}

fn translate_op(
    op_index: usize,
    op: &DrawOp,
    resources: &SceneResourceTable,
    scene: &mut CherenkovScene,
    state: &mut TrackedGraphicsState,
    scratch: &mut TranslateScratch,
) -> Result<(), SceneTranslateError> {
    match op {
        DrawOp::Save
        | DrawOp::Restore
        | DrawOp::ConcatTransform { .. }
        | DrawOp::ClipRect { .. }
        | DrawOp::ClipRoundedRect { .. }
        | DrawOp::ClipPath { .. }
        | DrawOp::SetFillColor { .. }
        | DrawOp::SetStrokeColor { .. }
        | DrawOp::SetStrokeStyle { .. }
        | DrawOp::SetAlpha { .. }
        | DrawOp::SetCompositeMode { .. }
        | DrawOp::SetDropShadow { .. }
        | DrawOp::ClearDropShadow
        | DrawOp::BeginTransparencyLayer { .. }
        | DrawOp::EndTransparencyLayer => {
            translate_state_op(op, scene, state, &mut scratch.state_stack);
            Ok(())
        }
        DrawOp::FillRect { .. }
        | DrawOp::FillRoundedRect { .. }
        | DrawOp::FillPath { .. }
        | DrawOp::StrokePath { .. }
        | DrawOp::StrokeCircularArc { .. }
        | DrawOp::FillCircularPie { .. }
        | DrawOp::DrawGlyphs { .. }
        | DrawOp::DrawImage { .. }
        | DrawOp::DrawVideoPlane { .. }
        | DrawOp::FillLinearGradient { .. }
        | DrawOp::FillRadialGradient { .. } => {
            if let Some(shadow) = state.drop_shadow
                && !state.is_default_composite()
            {
                // Cherenkov requires default compositing while painting a drop shadow.
                // Isolate the shadowed draw call in a transparency group using the caller's
                // active composite operator and blend mode so composition stays lossless.
                scene.begin_transparency_layer(1.0);
                scene.set_alpha(state.alpha);
                scene.set_drop_shadow(
                    shadow.offset_x,
                    shadow.offset_y,
                    shadow.blur_radius,
                    shadow.color,
                    shadow.opacity,
                );
                let isolated_state = TrackedGraphicsState {
                    alpha: state.alpha,
                    composite_operator: CompositeOperator::SourceOver,
                    blend_mode: BlendMode::Normal,
                    drop_shadow: Some(shadow),
                };
                let result =
                    translate_draw_call_op(op_index, op, resources, scene, isolated_state, scratch);
                scene.end_transparency_layer();
                result
            } else {
                translate_draw_call_op(op_index, op, resources, scene, *state, scratch)
            }
        }
    }
}

fn translate_state_op(
    op: &DrawOp,
    scene: &mut CherenkovScene,
    state: &mut TrackedGraphicsState,
    state_stack: &mut Vec<TrackedGraphicsState>,
) {
    match op {
        DrawOp::Save => {
            state_stack.push(*state);
            scene.save();
        }
        DrawOp::Restore => {
            if let Some(prev) = state_stack.pop() {
                *state = prev;
            }
            scene.restore();
        }
        DrawOp::ConcatTransform { transform } => {
            scene.concatenate_transform(to_gpu_transform(*transform));
        }
        DrawOp::ClipRect { rect } => {
            scene.clip_rect(to_kurbo_rect(*rect));
        }
        DrawOp::ClipRoundedRect { rect, radii } => {
            scene.clip_rounded_rect(to_kurbo_rect(*rect), to_kurbo_radii(*radii));
        }
        DrawOp::ClipPath {
            elements,
            fill_rule,
        } => {
            record_path(scene, elements);
            scene.clip_path(*fill_rule == FillRule::EvenOdd);
        }
        DrawOp::SetFillColor { color } => scene.set_fill_color_f32(to_gpu_color(*color)),
        DrawOp::SetStrokeColor { color } => scene.set_stroke_color_f32(to_gpu_color(*color)),
        DrawOp::SetStrokeStyle { style } => {
            scene.set_stroke_width(style.width);
            scene.set_line_cap(to_gpu_stroke_cap(style.cap));
            scene.set_line_join(to_gpu_stroke_join(style.join));
            scene.set_miter_limit(style.miter_limit);
            scene.set_line_dash(style.dash_pattern.clone(), style.dash_offset);
        }
        DrawOp::SetAlpha { alpha } => {
            state.alpha = *alpha;
            scene.set_alpha(*alpha);
        }
        DrawOp::SetCompositeMode {
            operator,
            blend_mode,
        } => {
            state.composite_operator = *operator;
            state.blend_mode = *blend_mode;
            scene.set_composite_mode(operator.to_webcore(), blend_mode.to_webcore());
        }
        DrawOp::SetDropShadow {
            offset_x,
            offset_y,
            blur_radius,
            color,
            opacity,
        } => {
            let rgba = color_f32_to_rgba8(*color);
            state.drop_shadow = Some(TrackedDropShadow {
                offset_x: *offset_x,
                offset_y: *offset_y,
                blur_radius: *blur_radius,
                color: rgba,
                opacity: *opacity,
            });
            scene.set_drop_shadow(*offset_x, *offset_y, *blur_radius, rgba, *opacity);
        }
        DrawOp::ClearDropShadow => {
            state.drop_shadow = None;
            scene.clear_drop_shadow();
        }
        DrawOp::BeginTransparencyLayer {
            opacity,
            composite_operator,
            blend_mode,
            blur_sigma,
        } => {
            // Save caller graphics state before staging layer-specific blend and blur
            // so EndTransparencyLayer + Restore restores the exact prior state.
            state_stack.push(*state);
            scene.save();
            scene.set_composite_mode(composite_operator.to_webcore(), blend_mode.to_webcore());
            if let Some(sigma) = *blur_sigma
                && sigma > 0.0
            {
                scene.set_graphics_gaussian_blur(sigma, sigma);
            }
            scene.begin_transparency_layer(*opacity);
            // Cherenkov resets inner group state to default composite and alpha 1.0.
            *state = TrackedGraphicsState::default();
        }
        DrawOp::EndTransparencyLayer => {
            scene.end_transparency_layer();
            scene.restore();
            if let Some(prev) = state_stack.pop() {
                *state = prev;
            }
        }
        _ => unreachable!("translate_state_op only called for graphics-state ops"),
    }
}

fn translate_draw_call_op(
    op_index: usize,
    op: &DrawOp,
    resources: &SceneResourceTable,
    scene: &mut CherenkovScene,
    state: TrackedGraphicsState,
    scratch: &mut TranslateScratch,
) -> Result<(), SceneTranslateError> {
    match op {
        DrawOp::FillRect { rect } => scene.fill_rect(to_kurbo_rect(*rect)),
        DrawOp::FillRoundedRect { rect, radii } => {
            scene.fill_rounded_rect(to_kurbo_rect(*rect), to_kurbo_radii(*radii));
        }
        DrawOp::FillPath {
            elements,
            fill_rule,
        } => {
            record_path(scene, elements);
            scene.fill_path(*fill_rule == FillRule::EvenOdd);
        }
        DrawOp::StrokeCircularArc { arc } | DrawOp::FillCircularPie { arc } => {
            record_circular_arc(scene, *arc, matches!(op, DrawOp::FillCircularPie { .. }));
        }
        DrawOp::StrokePath { elements } => record_stroke(scene, elements),
        DrawOp::DrawGlyphs {
            font_id,
            font_size,
            glyphs,
            variations,
            synthetic_oblique_skew,
            synthetic_bold_px,
        } => {
            translate_draw_glyphs(
                op_index,
                resources,
                scene,
                *font_id,
                *font_size,
                glyphs,
                variations,
                *synthetic_oblique_skew,
                *synthetic_bold_px,
                scratch,
            )?;
        }
        DrawOp::DrawImage {
            image_id,
            src_rect,
            dst_rect,
            sampling,
            opacity,
        } => {
            let image_info =
                resources
                    .image(*image_id)
                    .ok_or(SceneTranslateError::UnregisteredImage {
                        op_index,
                        image_id: *image_id,
                    })?;
            emit_cached_image_draw(
                op_index,
                scene,
                state,
                *image_id,
                *src_rect,
                *dst_rect,
                to_gpu_interpolation_quality(*sampling),
                image_info.is_opaque(),
                *opacity,
            )?;
        }
        DrawOp::DrawVideoPlane {
            lease_id,
            src_rect,
            dst_rect,
            opacity,
            ..
        } => {
            let plane = resources.video_plane(*lease_id).ok_or(
                SceneTranslateError::UnregisteredVideoPlane {
                    op_index,
                    lease_id: *lease_id,
                },
            )?;
            emit_cached_image_draw(
                op_index,
                scene,
                state,
                plane.cached_image_id,
                *src_rect,
                *dst_rect,
                to_gpu_interpolation_quality(ImageSampling::Linear),
                false,
                *opacity,
            )?;
        }
        DrawOp::FillLinearGradient { .. } | DrawOp::FillRadialGradient { .. } => {
            translate_gradient_op(op, scene);
        }
        _ => unreachable!("translate_draw_call_op only called for draw-call ops"),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn translate_draw_glyphs(
    op_index: usize,
    resources: &SceneResourceTable,
    scene: &mut CherenkovScene,
    font_id: u64,
    font_size: f32,
    glyphs: &[monel_ipc::draw::PositionedGlyph],
    variations: &[monel_ipc::draw::VariationSetting],
    synthetic_oblique_skew: f32,
    synthetic_bold_px: f32,
    scratch: &mut TranslateScratch,
) -> Result<(), SceneTranslateError> {
    if resources.font(font_id).is_none() {
        return Err(SceneTranslateError::UnregisteredFont { op_index, font_id });
    }
    if glyphs.is_empty() {
        return Ok(());
    }
    scratch.glyphs.clear();
    scratch
        .glyphs
        .extend(glyphs.iter().map(|glyph| GpuPositionedGlyph {
            glyph_id: glyph.glyph_id,
            x: glyph.x,
            y: glyph.y,
        }));
    scratch.variations.clear();
    scratch
        .variations
        .extend(variations.iter().map(|variation| GpuVariationSetting {
            tag: variation.tag,
            value: variation.value,
        }));
    scene.draw_glyph_run(
        font_id,
        font_size,
        &scratch.glyphs,
        &scratch.variations,
        synthetic_oblique_skew,
        synthetic_bold_px,
    );
    Ok(())
}

fn translate_gradient_op(op: &DrawOp, scene: &mut CherenkovScene) {
    match op {
        DrawOp::FillLinearGradient {
            rect,
            start_x,
            start_y,
            end_x,
            end_y,
            spread,
            stops,
        } => {
            let definition = GradientDefinition {
                geometry: GradientGeometry::Linear {
                    start: Point::new(*start_x, *start_y),
                    end: Point::new(*end_x, *end_y),
                },
                spread_method: to_gpu_spread(*spread),
                alpha_premultiplied: false,
                stops: convert_gradient_stops(stops),
            };
            scene.fill_gradient(to_kurbo_rect(*rect), definition, GpuTransform2d::IDENTITY);
        }
        DrawOp::FillRadialGradient {
            rect,
            start_x,
            start_y,
            start_radius,
            end_x,
            end_y,
            end_radius,
            aspect_ratio,
            spread,
            stops,
        } => {
            let definition = GradientDefinition {
                geometry: GradientGeometry::Radial {
                    start_center: Point::new(*start_x, *start_y),
                    end_center: Point::new(*end_x, *end_y),
                    start_radius: *start_radius,
                    end_radius: *end_radius,
                    aspect_ratio: *aspect_ratio,
                },
                spread_method: to_gpu_spread(*spread),
                alpha_premultiplied: false,
                stops: convert_gradient_stops(stops),
            };
            scene.fill_gradient(to_kurbo_rect(*rect), definition, GpuTransform2d::IDENTITY);
        }
        _ => unreachable!("translate_gradient_op only called for gradient ops"),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_cached_image_draw(
    op_index: usize,
    scene: &mut CherenkovScene,
    state: TrackedGraphicsState,
    image_id: u64,
    src_rect: RectF64,
    dst_rect: RectF64,
    interpolation_quality: u8,
    is_opaque: bool,
    opacity: f32,
) -> Result<(), SceneTranslateError> {
    let image_transform = compute_image_transform(op_index, src_rect, dst_rect)?;
    let needs_alpha_override = (opacity - 1.0).abs() > f32::EPSILON;
    if needs_alpha_override {
        scene.set_alpha((state.alpha * opacity).clamp(0.0, 1.0));
    }
    scene.draw_cached_image(CachedImageDraw {
        image_id,
        destination: to_kurbo_rect(dst_rect),
        image_transform,
        interpolation_quality,
        composite_operator: state.composite_operator.to_webcore(),
        blend_mode: state.blend_mode.to_webcore(),
        is_opaque,
    });
    if needs_alpha_override {
        scene.set_alpha(state.alpha);
    }
    Ok(())
}

fn compute_image_transform(
    op_index: usize,
    src_rect: RectF64,
    dst_rect: RectF64,
) -> Result<GpuTransform2d, SceneTranslateError> {
    let scale_x = dst_rect.width / src_rect.width;
    let scale_y = dst_rect.height / src_rect.height;
    let offset_x = dst_rect.x - src_rect.x * scale_x;
    let offset_y = dst_rect.y - src_rect.y * scale_y;
    let det = scale_x * scale_y;
    if !scale_x.is_finite()
        || !scale_y.is_finite()
        || !offset_x.is_finite()
        || !offset_y.is_finite()
        || !det.is_finite()
        || det == 0.0
    {
        return Err(SceneTranslateError::SingularImageTransform { op_index });
    }
    Ok(GpuTransform2d {
        a: scale_x,
        b: 0.0,
        c: 0.0,
        d: scale_y,
        e: offset_x,
        f: offset_y,
    })
}

fn record_circular_arc(scene: &mut CherenkovScene, arc: CircularArc, filled: bool) {
    let center = Point::new(arc.center_x, arc.center_y);
    let handled = if filled {
        scene.try_fill_circular_pie(center, arc.radius, arc.start_angle, arc.sweep_angle)
    } else {
        scene.try_stroke_circular_arc(center, arc.radius, arc.start_angle, arc.sweep_angle)
    };
    if handled {
        return;
    }

    // General paints, caps, shadows and non-similarity transforms need the
    // regular path renderer. Build the directed curve in user space so the
    // graphics state is applied exactly once.
    let curve = kurbo::Arc::new(
        center,
        (arc.radius, arc.radius),
        arc.start_angle,
        arc.sweep_angle,
        0.0,
    );
    let start = center + kurbo::Vec2::from_angle(arc.start_angle) * arc.radius;
    scene.begin_path();
    if filled {
        scene.path_move_to(center);
        scene.path_line_to(start);
    } else {
        scene.path_move_to(start);
    }
    // Same curve tolerance as the GPU recorder's circular path conversion.
    curve.to_cubic_beziers(0.1, |a, b, end| scene.path_curve_to(a, b, end));
    if filled {
        scene.path_close();
        scene.fill_path(false);
    } else {
        scene.stroke_path();
    }
}

fn record_stroke(scene: &mut CherenkovScene, elements: &[PathElement]) {
    if let [
        PathElement::MoveTo { x, y },
        PathElement::LineTo { x: end_x, y: end_y },
    ] = elements
    {
        let start = Point::new(*x, *y);
        let end = Point::new(*end_x, *end_y);
        // Coincident endpoints still need the path stroker's cap semantics.
        if start != end {
            scene.draw_line(start, end);
            return;
        }
    }
    record_path(scene, elements);
    scene.stroke_path();
}

fn record_path(scene: &mut CherenkovScene, elements: &[PathElement]) {
    scene.begin_path();
    for element in elements {
        match *element {
            PathElement::MoveTo { x, y } => scene.path_move_to(Point::new(x, y)),
            PathElement::LineTo { x, y } => scene.path_line_to(Point::new(x, y)),
            PathElement::QuadTo { cx, cy, x, y } => {
                scene.path_quad_to(Point::new(cx, cy), Point::new(x, y));
            }
            PathElement::CubicTo {
                c1x,
                c1y,
                c2x,
                c2y,
                x,
                y,
            } => {
                scene.path_curve_to(Point::new(c1x, c1y), Point::new(c2x, c2y), Point::new(x, y));
            }
            PathElement::Close => scene.path_close(),
        }
    }
}

const fn to_kurbo_rect(rect: RectF64) -> Rect {
    Rect::new(rect.x, rect.y, rect.x + rect.width, rect.y + rect.height)
}

const fn to_kurbo_radii(radii: CornerRadii) -> RoundedRectRadii {
    RoundedRectRadii {
        top_left: radii.top_left,
        top_right: radii.top_right,
        bottom_right: radii.bottom_right,
        bottom_left: radii.bottom_left,
    }
}

const fn to_gpu_transform(transform: Transform2d) -> GpuTransform2d {
    GpuTransform2d {
        a: transform.a,
        b: transform.b,
        c: transform.c,
        d: transform.d,
        e: transform.e,
        f: transform.f,
    }
}

const fn to_gpu_color_space(space: ColorSpace) -> GpuColorSpace {
    match space {
        ColorSpace::Srgb => GpuColorSpace::Srgb,
        ColorSpace::LinearSrgb => GpuColorSpace::LinearSrgb,
        ColorSpace::DisplayP3 => GpuColorSpace::DisplayP3,
        ColorSpace::LinearDisplayP3 => GpuColorSpace::LinearDisplayP3,
        ColorSpace::Rec2020 => GpuColorSpace::Rec2020,
        ColorSpace::ExtendedSrgb => GpuColorSpace::ExtendedSrgb,
        ColorSpace::ExtendedLinearSrgb => GpuColorSpace::ExtendedLinearSrgb,
    }
}

const fn to_gpu_color(color: ColorF32) -> GpuColorF32 {
    GpuColorF32 {
        r: color.r,
        g: color.g,
        b: color.b,
        a: color.a,
        space: to_gpu_color_space(color.space),
    }
}

const fn to_gpu_stroke_cap(cap: StrokeCap) -> GpuStrokeCap {
    match cap {
        StrokeCap::Butt => GpuStrokeCap::Butt,
        StrokeCap::Square => GpuStrokeCap::Square,
        StrokeCap::Round => GpuStrokeCap::Round,
    }
}

const fn to_gpu_stroke_join(join: StrokeJoin) -> GpuStrokeJoin {
    match join {
        StrokeJoin::Bevel => GpuStrokeJoin::Bevel,
        StrokeJoin::Miter => GpuStrokeJoin::Miter,
        StrokeJoin::Round => GpuStrokeJoin::Round,
    }
}

const fn to_gpu_spread(spread: GradientSpread) -> u8 {
    match spread {
        GradientSpread::Pad => 0,
        GradientSpread::Reflect => 1,
        GradientSpread::Repeat => 2,
    }
}

const fn to_gpu_interpolation_quality(sampling: ImageSampling) -> u8 {
    match sampling {
        ImageSampling::Nearest => 1,
        ImageSampling::Linear => 2,
        ImageSampling::Cubic => 4,
    }
}

fn convert_gradient_stops(stops: &[GradientStop]) -> Vec<GpuGradientStop> {
    stops
        .iter()
        .map(|stop| GpuGradientStop {
            offset: stop.offset,
            components: color_f32_to_extended_srgb(stop.color),
        })
        .collect()
}

/// Converts any [`ColorF32`] into extended gamma-encoded sRGB `[r, g, b, a]`
/// suitable for Cherenkov's `GradientStop` input.
fn color_f32_to_extended_srgb(color: ColorF32) -> [f32; 4] {
    match color.space {
        ColorSpace::Srgb | ColorSpace::ExtendedSrgb => [color.r, color.g, color.b, color.a],
        ColorSpace::LinearSrgb | ColorSpace::ExtendedLinearSrgb => [
            srgb_encode_signed(color.r),
            srgb_encode_signed(color.g),
            srgb_encode_signed(color.b),
            color.a,
        ],
        ColorSpace::DisplayP3 => {
            let lin = [
                srgb_decode_signed(color.r),
                srgb_decode_signed(color.g),
                srgb_decode_signed(color.b),
            ];
            let srgb_lin = mat3_mul(P3_TO_SRGB, lin);
            [
                srgb_encode_signed(srgb_lin[0]),
                srgb_encode_signed(srgb_lin[1]),
                srgb_encode_signed(srgb_lin[2]),
                color.a,
            ]
        }
        ColorSpace::LinearDisplayP3 => {
            let srgb_lin = mat3_mul(P3_TO_SRGB, [color.r, color.g, color.b]);
            [
                srgb_encode_signed(srgb_lin[0]),
                srgb_encode_signed(srgb_lin[1]),
                srgb_encode_signed(srgb_lin[2]),
                color.a,
            ]
        }
        ColorSpace::Rec2020 => {
            let lin = [
                rec2020_decode_signed(color.r),
                rec2020_decode_signed(color.g),
                rec2020_decode_signed(color.b),
            ];
            let srgb_lin = mat3_mul(REC2020_TO_SRGB, lin);
            [
                srgb_encode_signed(srgb_lin[0]),
                srgb_encode_signed(srgb_lin[1]),
                srgb_encode_signed(srgb_lin[2]),
                color.a,
            ]
        }
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "channels are explicitly clamped to 0.0..=1.0 before scaling to 0..=255"
)]
fn color_f32_to_rgba8(color: ColorF32) -> Rgba8 {
    let [r, g, b, a] = color_f32_to_extended_srgb(color);
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    Rgba8 {
        red: to_u8(r),
        green: to_u8(g),
        blue: to_u8(b),
        alpha: to_u8(a),
    }
}

// Linear Display P3 (D65) -> linear sRGB (D65) conversion matrix (CSS Color 4).
const P3_TO_SRGB: [[f32; 3]; 3] = [
    [1.224_940_2, -0.224_940_2, 0.0],
    [-0.042_056_955, 1.042_057, 0.0],
    [-0.019_637_555, -0.078_636_04, 1.098_273_6],
];

// Linear Rec. 2020 (D65) -> linear sRGB (D65) conversion matrix (CSS Color 4).
const REC2020_TO_SRGB: [[f32; 3]; 3] = [
    [1.660_491, -0.587_641_1, -0.072_849_86],
    [-0.124_550_48, 1.132_899_9, -0.008_349_422],
    [-0.018_150_764, -0.100_578_9, 1.118_729_7],
];

fn mat3_mul(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn srgb_encode_signed(v: f32) -> f32 {
    let sign = v.signum();
    let abs = v.abs();
    let encoded = if abs <= 0.003_130_8 {
        12.92 * abs
    } else {
        1.055 * abs.powf(1.0 / 2.4) - 0.055
    };
    sign * encoded
}

fn srgb_decode_signed(v: f32) -> f32 {
    let sign = v.signum();
    let abs = v.abs();
    let decoded = if abs <= 0.040_45 {
        abs / 12.92
    } else {
        ((abs + 0.055) / 1.055).powf(2.4)
    };
    sign * decoded
}

fn rec2020_decode_signed(v: f32) -> f32 {
    const ALPHA: f32 = 1.099_296_8;
    const BETA: f32 = 0.018_053_97;
    let sign = v.signum();
    let abs = v.abs();
    let decoded = if abs < 4.5 * BETA {
        abs / 4.5
    } else {
        ((abs + (ALPHA - 1.0)) / ALPHA).powf(1.0 / 0.45)
    };
    sign * decoded
}

#[cfg(test)]
mod tests {
    use monel_ipc::draw::{PositionedGlyph, StrokeStyle, VariationSetting, VideoPlaneFormat};

    use super::*;

    fn sample_path() -> Vec<PathElement> {
        vec![
            PathElement::MoveTo { x: 10.0, y: 10.0 },
            PathElement::LineTo { x: 60.0, y: 10.0 },
            PathElement::QuadTo {
                cx: 50.0,
                cy: 45.0,
                x: 35.0,
                y: 60.0,
            },
            PathElement::CubicTo {
                c1x: 20.0,
                c1y: 55.0,
                c2x: 12.0,
                c2y: 35.0,
                x: 10.0,
                y: 10.0,
            },
            PathElement::Close,
        ]
    }

    fn sample_state_and_shape_ops(triangle: &[PathElement]) -> Vec<DrawOp> {
        vec![
            DrawOp::Save,
            DrawOp::ConcatTransform {
                transform: Transform2d {
                    a: 1.0,
                    b: 0.0,
                    c: 0.0,
                    d: 1.0,
                    e: 4.0,
                    f: 6.0,
                },
            },
            DrawOp::ClipRect {
                rect: RectF64::new(0.0, 0.0, 400.0, 300.0),
            },
            DrawOp::ClipRoundedRect {
                rect: RectF64::new(4.0, 4.0, 392.0, 292.0),
                radii: CornerRadii::uniform(12.0),
            },
            DrawOp::ClipPath {
                elements: triangle.to_vec(),
                fill_rule: FillRule::EvenOdd,
            },
            DrawOp::SetFillColor {
                color: ColorF32 {
                    r: 0.2,
                    g: 0.5,
                    b: 0.9,
                    a: 1.0,
                    space: ColorSpace::DisplayP3,
                },
            },
            DrawOp::SetStrokeColor {
                color: ColorF32::srgb(0.1, 0.1, 0.1, 0.9),
            },
            DrawOp::SetStrokeStyle {
                style: StrokeStyle {
                    width: 2.5,
                    cap: StrokeCap::Round,
                    join: StrokeJoin::Bevel,
                    miter_limit: 4.0,
                    dash_pattern: vec![6.0, 3.0],
                    dash_offset: 1.0,
                },
            },
            DrawOp::SetAlpha { alpha: 0.85 },
            DrawOp::SetCompositeMode {
                operator: CompositeOperator::SourceOver,
                blend_mode: BlendMode::Multiply,
            },
            DrawOp::SetDropShadow {
                offset_x: 2.0,
                offset_y: 4.0,
                blur_radius: 6.0,
                color: ColorF32::srgb(0.0, 0.0, 0.0, 0.4),
                opacity: 0.75,
            },
            DrawOp::FillRect {
                rect: RectF64::new(8.0, 8.0, 120.0, 80.0),
            },
            DrawOp::ClearDropShadow,
            DrawOp::FillRoundedRect {
                rect: RectF64::new(20.0, 20.0, 80.0, 40.0),
                radii: CornerRadii {
                    top_left: 4.0,
                    top_right: 6.0,
                    bottom_right: 8.0,
                    bottom_left: 10.0,
                },
            },
            DrawOp::FillPath {
                elements: triangle.to_vec(),
                fill_rule: FillRule::NonZero,
            },
            DrawOp::StrokePath {
                elements: triangle.to_vec(),
            },
        ]
    }

    fn sample_layer_and_media_ops() -> Vec<DrawOp> {
        vec![
            DrawOp::BeginTransparencyLayer {
                opacity: 0.7,
                composite_operator: CompositeOperator::SourceOver,
                blend_mode: BlendMode::Screen,
                blur_sigma: Some(2.0),
            },
            DrawOp::DrawGlyphs {
                font_id: 1,
                font_size: 16.0,
                glyphs: vec![
                    PositionedGlyph {
                        glyph_id: 42,
                        x: 12.0,
                        y: 28.0,
                    },
                    PositionedGlyph {
                        glyph_id: 43,
                        x: 24.0,
                        y: 28.0,
                    },
                ],
                variations: vec![VariationSetting {
                    tag: u32::from_be_bytes(*b"wght"),
                    value: 0.5,
                }],
                synthetic_oblique_skew: 0.0,
                synthetic_bold_px: 0.5,
            },
            DrawOp::DrawImage {
                image_id: 2,
                src_rect: RectF64::new(0.0, 0.0, 64.0, 64.0),
                dst_rect: RectF64::new(100.0, 20.0, 128.0, 128.0),
                sampling: ImageSampling::Cubic,
                opacity: 0.9,
            },
            DrawOp::DrawVideoPlane {
                lease_id: 3,
                width: 128,
                height: 72,
                format: VideoPlaneFormat::Nv12,
                src_rect: RectF64::new(0.0, 0.0, 128.0, 72.0),
                dst_rect: RectF64::new(10.0, 120.0, 256.0, 144.0),
                opacity: 1.0,
            },
        ]
    }

    fn sample_gradient_and_close_ops() -> Vec<DrawOp> {
        vec![
            DrawOp::FillLinearGradient {
                rect: RectF64::new(0.0, 0.0, 200.0, 40.0),
                start_x: 0.0,
                start_y: 0.0,
                end_x: 200.0,
                end_y: 40.0,
                spread: GradientSpread::Reflect,
                stops: vec![
                    GradientStop {
                        offset: 0.0,
                        color: ColorF32::srgb(1.0, 0.0, 0.0, 1.0),
                    },
                    GradientStop {
                        offset: 1.0,
                        color: ColorF32 {
                            r: 0.0,
                            g: 0.0,
                            b: 1.0,
                            a: 0.5,
                            space: ColorSpace::LinearSrgb,
                        },
                    },
                ],
            },
            DrawOp::FillRadialGradient {
                rect: RectF64::new(200.0, 0.0, 100.0, 100.0),
                start_x: 250.0,
                start_y: 50.0,
                start_radius: 5.0,
                end_x: 250.0,
                end_y: 50.0,
                end_radius: 50.0,
                aspect_ratio: 1.25,
                spread: GradientSpread::Repeat,
                stops: vec![
                    GradientStop {
                        offset: 0.0,
                        color: ColorF32 {
                            r: 0.9,
                            g: 0.8,
                            b: 0.1,
                            a: 1.0,
                            space: ColorSpace::Rec2020,
                        },
                    },
                    GradientStop {
                        offset: 1.0,
                        color: ColorF32 {
                            r: 0.1,
                            g: 0.2,
                            b: 0.3,
                            a: 1.0,
                            space: ColorSpace::LinearDisplayP3,
                        },
                    },
                ],
            },
            DrawOp::EndTransparencyLayer,
            DrawOp::Restore,
        ]
    }

    #[test]
    fn translates_all_draw_op_variants_losslessly() {
        let mut resources = SceneResourceTable::new();
        resources.register_font(1, 0xDEAD_BEEF, 0);
        resources.register_image(2, 64, 64, ImagePixelFormat::Rgba8, true);
        resources.register_video_plane(3, 99, 128, 72, VideoPlaneFormat::Nv12);

        let triangle = sample_path();
        let mut ops = sample_state_and_shape_ops(&triangle);
        ops.extend(sample_layer_and_media_ops());
        ops.extend(sample_gradient_and_close_ops());

        let arc = CircularArc {
            center_x: 20.0,
            center_y: 15.0,
            radius: 8.0,
            start_angle: 6.0,
            sweep_angle: -2.0,
        };
        ops.push(DrawOp::StrokeCircularArc { arc });
        ops.push(DrawOp::FillCircularPie { arc });
        assert_eq!(ops.len(), 26);
        let translated =
            translate_frame(640, 480, 2.0, &ops, &resources).expect("all ops translate cleanly");
        assert_eq!(translated.summary.op_count, 26);
        assert_eq!(translated.summary.draw_call_count, 11);
        assert_eq!(translated.summary.max_stack_depth, 2);
        assert!(translated.summary.referenced_fonts.contains(&1));
        assert!(translated.summary.referenced_images.contains(&2));
        assert!(translated.summary.referenced_video_leases.contains(&3));
        assert!((translated.submission.extent().width() - 1280.0).abs() < 1e-6);
        assert!((translated.submission.extent().height() - 960.0).abs() < 1e-6);
    }

    #[test]
    fn rejects_unbalanced_stack_and_unregistered_resources() {
        let resources = SceneResourceTable::new();

        let unbalanced = vec![DrawOp::Save];
        let err = translate_frame(800, 600, 1.0, &unbalanced, &resources)
            .expect_err("unbalanced Save must fail");
        assert!(matches!(err, SceneTranslateError::Validation(_)));

        let missing_font = vec![DrawOp::DrawGlyphs {
            font_id: 77,
            font_size: 14.0,
            glyphs: vec![PositionedGlyph {
                glyph_id: 1,
                x: 0.0,
                y: 0.0,
            }],
            variations: Vec::new(),
            synthetic_oblique_skew: 0.0,
            synthetic_bold_px: 0.0,
        }];
        let err = translate_frame(800, 600, 1.0, &missing_font, &resources)
            .expect_err("missing font must fail");
        assert!(matches!(
            err,
            SceneTranslateError::UnregisteredFont { font_id: 77, .. }
        ));

        let missing_image = vec![DrawOp::DrawImage {
            image_id: 88,
            src_rect: RectF64::new(0.0, 0.0, 10.0, 10.0),
            dst_rect: RectF64::new(0.0, 0.0, 10.0, 10.0),
            sampling: ImageSampling::Linear,
            opacity: 1.0,
        }];
        let err = translate_frame(800, 600, 1.0, &missing_image, &resources)
            .expect_err("missing image must fail");
        assert!(matches!(
            err,
            SceneTranslateError::UnregisteredImage { image_id: 88, .. }
        ));

        let missing_video = vec![DrawOp::DrawVideoPlane {
            lease_id: 99,
            width: 320,
            height: 240,
            format: VideoPlaneFormat::Rgba8,
            src_rect: RectF64::new(0.0, 0.0, 320.0, 240.0),
            dst_rect: RectF64::new(0.0, 0.0, 320.0, 240.0),
            opacity: 1.0,
        }];
        let err = translate_frame(800, 600, 1.0, &missing_video, &resources)
            .expect_err("missing video lease must fail");
        assert!(matches!(
            err,
            SceneTranslateError::UnregisteredVideoPlane { lease_id: 99, .. }
        ));
    }

    #[test]
    fn rejects_invalid_viewport() {
        let resources = SceneResourceTable::new();
        let err = translate_frame(0, 600, 1.0, &[], &resources).expect_err("zero width must fail");
        assert!(matches!(err, SceneTranslateError::InvalidViewport { .. }));

        let err =
            translate_frame(800, 600, f32::NAN, &[], &resources).expect_err("NaN scale must fail");
        assert!(matches!(err, SceneTranslateError::InvalidViewport { .. }));
    }

    #[test]
    fn translate_prevalidated_frame_matches_translate_frame() {
        let mut resources = SceneResourceTable::new();
        resources.register_font(11, 0x1111, 0);
        let ops = vec![
            DrawOp::Save,
            DrawOp::SetFillColor {
                color: ColorF32::srgb(0.1, 0.2, 0.3, 1.0),
            },
            DrawOp::DrawGlyphs {
                font_id: 11,
                font_size: 16.0,
                glyphs: vec![
                    PositionedGlyph {
                        glyph_id: 1,
                        x: 0.0,
                        y: 12.0,
                    },
                    PositionedGlyph {
                        glyph_id: 2,
                        x: 10.0,
                        y: 12.0,
                    },
                ],
                variations: vec![VariationSetting {
                    tag: u32::from_be_bytes(*b"wght"),
                    value: 0.25,
                }],
                synthetic_oblique_skew: 0.0,
                synthetic_bold_px: 0.0,
            },
            DrawOp::DrawGlyphs {
                font_id: 11,
                font_size: 14.0,
                glyphs: vec![PositionedGlyph {
                    glyph_id: 3,
                    x: 4.0,
                    y: 28.0,
                }],
                variations: Vec::new(),
                synthetic_oblique_skew: 0.0,
                synthetic_bold_px: 0.0,
            },
            DrawOp::Restore,
        ];
        let summary = validate_draw_ops(&ops).expect("validate ops");
        let full = translate_frame(800, 600, 2.0, &ops, &resources).expect("translate_frame");
        let fast = translate_prevalidated_frame(800, 600, 2.0, &ops, &resources, summary)
            .expect("translate_prevalidated_frame");
        assert_eq!(full.summary, fast.summary);
        assert_eq!(full.submission.extent(), fast.submission.extent());
    }

    #[test]
    fn packed_strokes_preserve_caps_dashes_transforms_and_joins() {
        use std::num::NonZeroU32;

        use monel_gpu_process::renderer::{PageTexture, RenderSize, readback_rgba8};
        use monel_gpu_process::runtime::RenderRuntime;

        let mut ops = vec![
            DrawOp::ConcatTransform {
                transform: Transform2d {
                    e: 4.0,
                    f: 4.0,
                    ..Transform2d::IDENTITY
                },
            },
            DrawOp::SetStrokeColor {
                color: ColorF32::srgb(0.0, 1.0, 0.0, 0.5),
            },
        ];
        let style = |cap, dash_pattern| DrawOp::SetStrokeStyle {
            style: StrokeStyle {
                width: 8.0,
                cap,
                join: StrokeJoin::Miter,
                miter_limit: 10.0,
                dash_pattern,
                dash_offset: 0.0,
            },
        };
        for (y, cap, dash_pattern) in [
            (8.0, StrokeCap::Butt, vec![]),
            (24.0, StrokeCap::Square, vec![]),
            (40.0, StrokeCap::Round, vec![]),
            (56.0, StrokeCap::Butt, vec![8.0, 8.0]),
        ] {
            ops.push(style(cap, dash_pattern));
            ops.push(DrawOp::StrokePath {
                elements: vec![
                    PathElement::MoveTo { x: 16.0, y },
                    PathElement::LineTo { x: 48.0, y },
                ],
            });
        }
        ops.push(style(StrokeCap::Butt, vec![]));
        ops.push(DrawOp::StrokePath {
            elements: vec![
                PathElement::MoveTo { x: 16.0, y: 72.0 },
                PathElement::LineTo { x: 48.0, y: 72.0 },
                PathElement::LineTo { x: 48.0, y: 88.0 },
            ],
        });
        ops.push(DrawOp::StrokePath {
            elements: vec![
                PathElement::MoveTo { x: 8.0, y: 88.0 },
                PathElement::LineTo { x: 8.0, y: 88.0 },
            ],
        });

        let submission = translate_prevalidated_packed_frame(
            64,
            96,
            1.0,
            &monel_ipc::encode_packed_draw_ops(&ops),
            u32::try_from(ops.len()).unwrap(),
            &SceneResourceTable::new(),
        )
        .expect("translate packed lines");
        let runtime = RenderRuntime::new().expect("create renderer");
        let target = PageTexture::new(
            runtime.device(),
            RenderSize {
                width: NonZeroU32::new(64).unwrap(),
                height: NonZeroU32::new(96).unwrap(),
            },
            Some("packed strokes"),
        );
        runtime
            .render(&submission, &target, PixelFormat::Rgba8, false)
            .expect("render lines");
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let alpha = |x: usize, y: usize| pixels[(y * 64 + x) * 4 + 3];
        for (x, y) in [(22, 12), (16, 24), (17, 44), (22, 60), (54, 74), (52, 88)] {
            assert!(
                alpha(x, y).abs_diff(128) <= 1,
                "expected half opacity at {x},{y}, got {}",
                alpha(x, y)
            );
        }
        for (x, y) in [(17, 12), (15, 28), (16, 40), (31, 60), (12, 92)] {
            assert_eq!(alpha(x, y), 0, "unexpected stroke at {x},{y}");
        }
    }

    fn destination_in_mask_test_ops() -> Vec<DrawOp> {
        vec![
            // White page background.
            DrawOp::SetFillColor {
                color: ColorF32::srgb(1.0, 1.0, 1.0, 1.0),
            },
            DrawOp::FillRect {
                rect: RectF64::new(0.0, 0.0, 120.0, 60.0),
            },
            // Case 1 (Wikipedia icon CSS mask-image): blue icon rect [10..50, 10..50]
            // masked with a centered black bar [15..45, 25..35] via DestinationIn layer.
            DrawOp::Save,
            DrawOp::ClipRect {
                rect: RectF64::new(10.0, 10.0, 40.0, 40.0),
            },
            DrawOp::BeginTransparencyLayer {
                opacity: 1.0,
                composite_operator: CompositeOperator::SourceOver,
                blend_mode: BlendMode::Normal,
                blur_sigma: None,
            },
            DrawOp::SetFillColor {
                color: ColorF32::srgb(0.2, 0.4, 0.8, 1.0),
            },
            DrawOp::FillRect {
                rect: RectF64::new(10.0, 10.0, 40.0, 40.0),
            },
            DrawOp::SetCompositeMode {
                operator: CompositeOperator::DestinationIn,
                blend_mode: BlendMode::Normal,
            },
            DrawOp::BeginTransparencyLayer {
                opacity: 1.0,
                composite_operator: CompositeOperator::DestinationIn,
                blend_mode: BlendMode::Normal,
                blur_sigma: None,
            },
            DrawOp::SetFillColor {
                color: ColorF32::srgb(0.0, 0.0, 0.0, 1.0),
            },
            DrawOp::FillRect {
                rect: RectF64::new(15.0, 25.0, 30.0, 10.0),
            },
            DrawOp::EndTransparencyLayer,
            DrawOp::EndTransparencyLayer,
            DrawOp::Restore,
            // Case 2 (YouTube description fade-out mask-image: linear-gradient(black, transparent)):
            // red content rect [70..110, 10..50] faded vertically from opaque at y=10 to transparent at y=50.
            DrawOp::Save,
            DrawOp::ClipRect {
                rect: RectF64::new(70.0, 10.0, 40.0, 40.0),
            },
            DrawOp::BeginTransparencyLayer {
                opacity: 1.0,
                composite_operator: CompositeOperator::SourceOver,
                blend_mode: BlendMode::Normal,
                blur_sigma: None,
            },
            DrawOp::SetFillColor {
                color: ColorF32::srgb(0.8, 0.1, 0.1, 1.0),
            },
            DrawOp::FillRect {
                rect: RectF64::new(70.0, 10.0, 40.0, 40.0),
            },
            DrawOp::SetCompositeMode {
                operator: CompositeOperator::DestinationIn,
                blend_mode: BlendMode::Normal,
            },
            DrawOp::BeginTransparencyLayer {
                opacity: 1.0,
                composite_operator: CompositeOperator::DestinationIn,
                blend_mode: BlendMode::Normal,
                blur_sigma: None,
            },
            DrawOp::FillLinearGradient {
                rect: RectF64::new(70.0, 10.0, 40.0, 40.0),
                start_x: 70.0,
                start_y: 10.0,
                end_x: 70.0,
                end_y: 50.0,
                spread: GradientSpread::Pad,
                stops: vec![
                    GradientStop {
                        offset: 0.0,
                        color: ColorF32::srgb(0.0, 0.0, 0.0, 1.0),
                    },
                    GradientStop {
                        offset: 1.0,
                        color: ColorF32::srgb(0.0, 0.0, 0.0, 0.0),
                    },
                ],
            },
            DrawOp::EndTransparencyLayer,
            DrawOp::EndTransparencyLayer,
            DrawOp::Restore,
        ]
    }

    #[test]
    fn destination_in_mask_layers_preserve_content_and_gradient_fade() {
        use std::num::NonZeroU32;

        use monel_gpu_process::renderer::{PageTexture, RenderSize, readback_rgba8};
        use monel_gpu_process::runtime::RenderRuntime;

        let resources = SceneResourceTable::new();
        let ops = destination_in_mask_test_ops();

        let translated = translate_frame(120, 60, 1.0, &ops, &resources)
            .expect("translate DestinationIn mask display list");
        let runtime = RenderRuntime::new().expect("create real Cherenkov RenderRuntime");
        let target = PageTexture::new(
            runtime.device(),
            RenderSize {
                width: NonZeroU32::new(120).expect("nonzero width"),
                height: NonZeroU32::new(60).expect("nonzero height"),
            },
            Some("destination_in_mask_layers"),
        );
        runtime
            .render(&translated.submission, &target, PixelFormat::Rgba8, false)
            .expect("render DestinationIn mask display list");
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 120 + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };

        // Case 1: inside mask bar (30, 30) keeps icon blue (NOT black!), outside mask bar (30, 15) reveals white.
        let inside_icon = px(30, 30);
        assert!(
            inside_icon[2] > 180 && inside_icon[0] < 80,
            "masked icon interior must preserve blue icon color, got {inside_icon:?}"
        );
        assert_eq!(
            px(30, 15),
            [255, 255, 255, 255],
            "unmasked icon margin must reveal white background"
        );

        // Case 2: top of fade (90, 12) stays red (NOT black!), middle (90, 30) fades smoothly toward white,
        // bottom (90, 48) fades near white.
        let top_fade = px(90, 12);
        let mid_fade = px(90, 30);
        let bot_fade = px(90, 48);
        assert!(
            top_fade[0] > 180 && top_fade[1] < 60 && top_fade[2] < 60,
            "top of gradient-masked box must keep red content (not black mask), got {top_fade:?}"
        );
        assert!(
            mid_fade[0] > 180 && mid_fade[1] > 100 && mid_fade[1] < 210,
            "middle of gradient-masked box must blend red toward white, got {mid_fade:?}"
        );
        assert!(
            bot_fade[0] > 235 && bot_fade[1] > 220 && bot_fade[2] > 220,
            "bottom of gradient-masked box must fade out to near-white, got {bot_fade:?}"
        );
    }

    #[test]
    fn translate_layer_properties_and_sampling_preserve_all_fields() {
        let props = monel_ipc::LayerProperties {
            bounds: RectF64 {
                x: 10.0,
                y: 20.0,
                width: 100.0,
                height: 50.0,
            },
            anchor_point: [0.5, 0.25],
            transform: Transform2d {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: 12.0,
                f: 34.0,
            },
            scroll_offset: [5.0, 15.0],
            opacity: 0.75,
            blend_mode: BlendMode::Multiply,
            masks_to_bounds: true,
            rounded_clip: Some((
                RectF64 {
                    x: 0.0,
                    y: 0.0,
                    width: 100.0,
                    height: 50.0,
                },
                CornerRadii {
                    top_left: 4.0,
                    top_right: 6.0,
                    bottom_right: 8.0,
                    bottom_left: 10.0,
                },
            )),
            blur_sigma: Some(3.0),
            backdrop_blur_sigma: Some(6.0),
            z_order: -2,
            animations: Vec::new(),
        };
        let gpu = translate_layer_properties(&props);
        assert_eq!(gpu.bounds, Rect::new(10.0, 20.0, 110.0, 70.0));
        assert_eq!(gpu.anchor_point, [0.5, 0.25]);
        assert!((gpu.transform.e - 12.0).abs() < f64::EPSILON);
        assert!((gpu.transform.f - 34.0).abs() < f64::EPSILON);
        assert_eq!(gpu.scroll_offset, [5.0, 15.0]);
        assert!((gpu.opacity - 0.75).abs() < f32::EPSILON);
        assert_eq!(gpu.blend_mode, BlendMode::Multiply.to_webcore());
        assert!(gpu.masks_to_bounds);
        assert!(gpu.rounded_clip.is_some());
        assert_eq!(gpu.blur_sigma, Some(3.0));
        assert_eq!(gpu.backdrop_blur_sigma, Some(6.0));
        assert_eq!(gpu.z_order, -2);
        assert_eq!(
            ipc_sampling_to_gpu(ImageSampling::Nearest),
            InterpolationQuality::Nearest
        );
        assert_eq!(
            ipc_sampling_to_gpu(ImageSampling::Linear),
            InterpolationQuality::Linear
        );
        assert_eq!(
            ipc_sampling_to_gpu(ImageSampling::Cubic),
            InterpolationQuality::Cubic
        );
    }
}
