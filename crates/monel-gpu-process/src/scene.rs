//! Vello scene recording for `WebCore` display-list operations.

use std::{num::NonZeroU32, sync::Arc};

use thiserror::Error;
use vello::{
    Scene,
    kurbo::{
        Affine, BezPath, Cap, Ellipse, Join, Line, Point, Rect, RoundedRect, RoundedRectRadii,
        Shape, Stroke,
    },
    peniko::{
        BlendMode, Blob, Color, ColorStop, Compose, Extend, Fill, Gradient, ImageAlphaType,
        ImageBrush, ImageData, ImageFormat, ImageQuality, InterpolationAlphaSpace, Mix,
        color::{ColorSpaceTag, DynamicColor, Flags},
    },
};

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
pub struct ExternalImage {
    /// Platform-native image handle valid for the submission lifetime.
    pub native_handle: usize,
    /// Physical source width.
    pub width: NonZeroU32,
    /// Physical source height.
    pub height: NonZeroU32,
    /// Native channel order.
    pub format: NativeImageFormat,
    /// Placeholder whose resource identity is overridden by the GPU texture.
    pub image: ImageData,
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
}

/// Geometry and compositing state for one external image draw.
#[derive(Clone, Copy)]
pub struct ExternalImageDraw {
    /// Physical source rectangle.
    pub source: Rect,
    /// Logical destination rectangle.
    pub destination: Rect,
    /// `WebCore` interpolation-quality discriminant.
    pub interpolation_quality: u8,
    /// `WebCore` composite-operator discriminant.
    pub composite_operator: u8,
    /// `WebCore` blend-mode discriminant.
    pub blend_mode: u8,
    /// `WebCore` pixel-format discriminant.
    pub pixel_format: u8,
}

/// A closed Vello scene plus its GPU-resident image dependencies.
pub struct SceneSubmission {
    /// Closed Vello scene ready for encoding.
    pub scene: Scene,
    /// External images referenced by the scene.
    pub external_images: Vec<ExternalImage>,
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
    fill: Color,
    stroke: Color,
    stroke_style: Stroke,
    alpha: f32,
    drop_shadow: Option<DropShadow>,
    shadows_ignore_transforms: bool,
}

#[derive(Clone)]
struct DropShadow {
    offset: (f64, f64),
    radius: f64,
    color: Color,
    opacity: f32,
}

impl Default for GraphicsState {
    fn default() -> Self {
        Self {
            transform: Affine::IDENTITY,
            fill: Color::BLACK,
            stroke: Color::BLACK,
            stroke_style: Stroke::new(1.0),
            alpha: 1.0,
            drop_shadow: None,
            shadows_ignore_transforms: false,
        }
    }
}

struct SavedState {
    state: GraphicsState,
    layers: Vec<LayerKind>,
}

#[derive(Debug, Clone, PartialEq)]
enum LayerKind {
    Clip { even_odd: bool, path: BezPath },
    Transparency,
}

/// Production Vello representation of one `WebCore` display list.
pub struct VelloScene {
    scene: Scene,
    extent: PageExtent,
    state: GraphicsState,
    saved_states: Vec<SavedState>,
    layers: Vec<LayerKind>,
    current_path: Option<BezPath>,
    external_images: Vec<ExternalImage>,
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
            current_path: None,
            external_images: Vec::new(),
            operation_count: 0,
        }
    }

    /// Saves graphics state and the current clip-layer depth.
    pub fn save(&mut self) {
        self.saved_states.push(SavedState {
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
        let saved_is_prefix = self.layers.len() >= saved.layers.len()
            && self.layers[..saved.layers.len()] == saved.layers;
        if saved_is_prefix {
            while self.layers.len() > saved.layers.len() {
                self.scene.pop_layer();
                self.layers.pop();
            }
        } else {
            assert!(
                !self
                    .layers
                    .iter()
                    .chain(saved.layers.iter())
                    .any(|layer| matches!(layer, LayerKind::Transparency)),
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
        self.state.fill = color.color();
        self.operation_count += 1;
    }

    /// Sets the solid stroke brush.
    pub fn set_stroke_color(&mut self, color: Rgba8) {
        self.state.stroke = color.color();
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

    /// Removes every active clip and restores the full render target.
    ///
    /// # Panics
    ///
    /// Panics when reset occurs inside a transparency layer.
    pub fn reset_clip(&mut self) {
        assert!(
            !self
                .layers
                .iter()
                .any(|layer| matches!(layer, LayerKind::Transparency)),
            "WebCore reset the Vello clip inside a transparency layer"
        );
        self.close_layers();
        self.operation_count += 1;
    }

    /// Begins a source-over transparency layer.
    pub fn begin_transparency_layer(&mut self, opacity: f32) {
        self.scene.push_layer(
            Fill::NonZero,
            BlendMode::default(),
            opacity,
            Affine::IDENTITY,
            &self.extent.rect(),
        );
        self.layers.push(LayerKind::Transparency);
        self.operation_count += 1;
    }

    /// Ends the most recent transparency layer.
    ///
    /// # Panics
    ///
    /// Panics when no Vello layer is active.
    pub fn end_transparency_layer(&mut self) {
        assert!(
            matches!(self.layers.last(), Some(LayerKind::Transparency)),
            "WebCore ended Vello transparency while the active layer was not transparency"
        );
        self.scene.pop_layer();
        self.layers.pop();
        self.operation_count += 1;
    }

    /// Fills a rectangle using the current state.
    pub fn fill_rect(&mut self, rect: Rect) {
        self.draw_rounded_rect_shadow(rect, 0.0);
        self.scene.fill(
            Fill::NonZero,
            self.state.transform,
            self.state.fill.multiply_alpha(self.state.alpha),
            None,
            &rect,
        );
        self.operation_count += 1;
    }

    /// Fills a rectangle with an explicit solid color.
    pub fn fill_rect_with_color(&mut self, rect: Rect, color: Rgba8) {
        self.draw_rounded_rect_shadow(rect, 0.0);
        self.scene.fill(
            Fill::NonZero,
            self.state.transform,
            color.color().multiply_alpha(self.state.alpha),
            None,
            &rect,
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
        self.scene.push_layer(
            Fill::NonZero,
            webcore_blend_mode(composite_operator, blend_mode),
            1.0,
            self.state.transform,
            &rect,
        );
        self.scene.fill(
            Fill::NonZero,
            self.state.transform,
            color.color().multiply_alpha(self.state.alpha),
            None,
            &rect,
        );
        self.scene.pop_layer();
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
        self.draw_rounded_rect_shadow(rect, 0.0);
        let mut brush_transform = gradient_space_transform.affine();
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
                    aspect_ratio.is_finite() && aspect_ratio > 0.0,
                    "WebCore supplied an invalid Vello radial-gradient aspect ratio"
                );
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
        let gradient = gradient.multiply_alpha(self.state.alpha);
        self.scene.fill(
            Fill::NonZero,
            self.state.transform,
            &gradient,
            Some(brush_transform),
            &rect,
        );
        self.operation_count += 1;
    }

    /// Strokes a rectangle using the current state.
    pub fn stroke_rect(&mut self, rect: Rect, width: f64) {
        let mut stroke = self.state.stroke_style.clone();
        stroke.width = width;
        self.scene.stroke(
            &stroke,
            self.state.transform,
            self.state.stroke.multiply_alpha(self.state.alpha),
            None,
            &rect,
        );
        self.operation_count += 1;
    }

    /// Draws a line using the current stroke state.
    pub fn draw_line(&mut self, start: Point, end: Point) {
        self.scene.stroke(
            &self.state.stroke_style,
            self.state.transform,
            self.state.stroke.multiply_alpha(self.state.alpha),
            None,
            &Line::new(start, end),
        );
        self.operation_count += 1;
    }

    /// Fills an ellipse bounded by a rectangle.
    pub fn fill_ellipse(&mut self, rect: Rect) {
        self.scene.fill(
            Fill::NonZero,
            self.state.transform,
            self.state.fill.multiply_alpha(self.state.alpha),
            None,
            &Ellipse::from_rect(rect),
        );
        self.operation_count += 1;
    }

    /// Strokes an ellipse bounded by a rectangle.
    pub fn stroke_ellipse(&mut self, rect: Rect) {
        self.scene.stroke(
            &self.state.stroke_style,
            self.state.transform,
            self.state.stroke.multiply_alpha(self.state.alpha),
            None,
            &Ellipse::from_rect(rect),
        );
        self.operation_count += 1;
    }

    /// Fills a rounded rectangle with independent corner radii.
    ///
    /// # Panics
    ///
    /// Panics when an active drop shadow is combined with nonuniform radii.
    pub fn fill_rounded_rect(&mut self, rect: Rect, radii: RoundedRectRadii) {
        if self.state.drop_shadow.is_some() {
            let corner_radius = radii.as_single_radius().expect(
                "WebCore requested a drop shadow for a rounded rectangle with nonuniform radii",
            );
            self.draw_rounded_rect_shadow(rect, corner_radius);
        }
        self.scene.fill(
            Fill::NonZero,
            self.state.transform,
            self.state.fill.multiply_alpha(self.state.alpha),
            None,
            &RoundedRect::from_rect(rect, radii),
        );
        self.operation_count += 1;
    }

    /// Draws a GPU-resident external image through a Vello image override.
    ///
    /// # Panics
    ///
    /// Panics for zero-sized source or destination rectangles, an unknown
    /// interpolation quality, or an active drop shadow.
    pub fn draw_external_image(
        &mut self,
        native_handle: usize,
        width: NonZeroU32,
        height: NonZeroU32,
        draw: ExternalImageDraw,
    ) {
        let ExternalImageDraw {
            source,
            destination,
            interpolation_quality,
            composite_operator,
            blend_mode,
            pixel_format,
        } = draw;
        let format = match pixel_format {
            0 => NativeImageFormat::Rgba8,
            1 => NativeImageFormat::Bgrx8,
            2 => NativeImageFormat::Bgra8,
            _ => panic!(
                "WebCore supplied unfinished Vello external-image pixel format {pixel_format}"
            ),
        };
        assert!(
            source.width().is_finite()
                && source.height().is_finite()
                && source.width() > 0.0
                && source.height() > 0.0
                && destination.width().is_finite()
                && destination.height().is_finite()
                && destination.width() > 0.0
                && destination.height() > 0.0,
            "WebCore supplied an invalid Vello external-image rectangle"
        );
        assert!(
            self.state.drop_shadow.is_none(),
            "WebCore requested a Vello external image with a drop shadow"
        );
        let quality = match interpolation_quality {
            0 | 2 => ImageQuality::Medium,
            1 | 3 => ImageQuality::Low,
            4 => ImageQuality::High,
            _ => panic!("WebCore supplied an unknown Vello image interpolation quality"),
        };
        let image = ImageData {
            data: Blob::new(Arc::new(Vec::<u8>::new())),
            format: ImageFormat::Rgba8,
            alpha_type: ImageAlphaType::AlphaPremultiplied,
            width: width.get(),
            height: height.get(),
        };
        let brush = ImageBrush::new(image.clone())
            .with_quality(quality)
            .multiply_alpha(self.state.alpha);
        let scale_x = destination.width() / source.width();
        let scale_y = destination.height() / source.height();
        let image_transform = self.state.transform
            * Affine::translate((
                destination.x0 - source.x0 * scale_x,
                destination.y0 - source.y0 * scale_y,
            ))
            * Affine::scale_non_uniform(scale_x, scale_y);
        let clip = self.transformed_path(&destination);
        self.scene.push_layer(
            Fill::NonZero,
            webcore_blend_mode(composite_operator, blend_mode),
            1.0,
            Affine::IDENTITY,
            &clip,
        );
        self.scene.draw_image(&brush, image_transform);
        self.scene.pop_layer();
        self.external_images.push(ExternalImage {
            native_handle,
            width,
            height,
            format,
            image,
        });
        self.operation_count += 1;
    }

    fn draw_rounded_rect_shadow(&mut self, rect: Rect, corner_radius: f64) {
        let Some(shadow) = &self.state.drop_shadow else {
            return;
        };
        assert!(
            !self.state.shadows_ignore_transforms,
            "WebCore requested a Vello shadow that ignores the current transform"
        );
        if shadow.color.components[3] <= 0.0
            || (shadow.radius == 0.0 && shadow.offset == (0.0, 0.0))
        {
            return;
        }
        let shadow_rect = Rect::new(
            rect.x0 + shadow.offset.0,
            rect.y0 + shadow.offset.1,
            rect.x1 + shadow.offset.0,
            rect.y1 + shadow.offset.1,
        );
        let color = shadow
            .color
            .multiply_alpha(shadow.opacity * self.state.alpha);
        self.scene.draw_blurred_rounded_rect(
            self.state.transform,
            shadow_rect,
            color,
            corner_radius,
            shadow.radius / 2.0,
        );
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
        self.scene.fill(
            fill,
            self.state.transform,
            self.state.fill.multiply_alpha(self.state.alpha),
            None,
            &path,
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
        self.scene.stroke(
            &self.state.stroke_style,
            self.state.transform,
            self.state.stroke.multiply_alpha(self.state.alpha),
            None,
            &path,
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
            !self
                .layers
                .iter()
                .any(|layer| matches!(layer, LayerKind::Transparency)),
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
            current_path: None,
            external_images: std::mem::take(&mut self.external_images),
            operation_count: 0,
        }
    }

    /// Clears a rectangle using Porter-Duff clear composition.
    pub fn clear_rect(&mut self, rect: Rect) {
        self.scene.push_layer(
            Fill::NonZero,
            BlendMode::new(Mix::Normal, Compose::Clear),
            1.0,
            self.state.transform,
            &rect,
        );
        self.scene.pop_layer();
        self.operation_count += 1;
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
            submission.external_images.is_empty(),
            "Vello scene with external images requires submission-aware rendering"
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
        SceneSubmission {
            scene: self.scene,
            external_images: self.external_images,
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

    fn transformed_path(&self, shape: &impl Shape) -> BezPath {
        let mut path: BezPath = shape.path_elements(0.1).collect();
        path.apply_affine(self.state.transform);
        path
    }

    fn push_clip(&mut self, even_odd: bool, path: BezPath) {
        let fill = if even_odd {
            Fill::EvenOdd
        } else {
            Fill::NonZero
        };
        self.scene.push_clip_layer(fill, Affine::IDENTITY, &path);
        self.layers.push(LayerKind::Clip { even_odd, path });
    }

    fn close_layers(&mut self) {
        for _ in 0..self.layers.len() {
            self.scene.pop_layer();
        }
        self.layers.clear();
    }

    fn reopen_layers(&mut self) {
        for layer in &self.layers {
            match layer {
                LayerKind::Clip { even_odd, path } => {
                    let fill = if *even_odd {
                        Fill::EvenOdd
                    } else {
                        Fill::NonZero
                    };
                    self.scene.push_clip_layer(fill, Affine::IDENTITY, path);
                }
                LayerKind::Transparency => {
                    unreachable!("transparency layers cannot cross a Vello submission")
                }
            }
        }
    }
}

fn webcore_blend_mode(composite_operator: u8, blend_mode: u8) -> BlendMode {
    let mix = match blend_mode {
        1 | 18 => Mix::Normal,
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
        17 => panic!("WebCore requested PlusDarker, which Vello cannot yet represent"),
        _ => panic!("WebCore supplied an unknown Vello blend mode"),
    };
    let compose = match composite_operator {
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
        11 => panic!("WebCore requested PlusDarker, which Vello cannot yet represent"),
        12 => Compose::PlusLighter,
        _ => panic!("WebCore supplied an unknown Vello composite operator"),
    };
    let mix = if composite_operator == 13 {
        Mix::Difference
    } else {
        mix
    };
    BlendMode::new(mix, compose)
}

#[cfg(test)]
mod tests {
    use super::{PageExtent, Rgba8, Transform2d, VelloScene};
    use vello::kurbo::{Point, Rect};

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
    fn reset_clip_returns_to_an_unlayered_scene() {
        let extent = PageExtent::new(32.0, 32.0).expect("page extent");
        let mut scene = VelloScene::new(extent);
        scene.clip_rect(Rect::new(0.0, 0.0, 16.0, 16.0));
        scene.reset_clip();
        scene.fill_rect(Rect::new(0.0, 0.0, 32.0, 32.0));
        assert_eq!(scene.operation_count(), 3);
        let _ = scene.finish();
    }
}
