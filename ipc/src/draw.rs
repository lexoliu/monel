//! Typed display-list operations mirroring `gpu-process/src/scene.rs`
//! and the [`SceneReplay`] graphics-state validator.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::error::ValidationError;
use crate::{
    MAX_DASH_PATTERN_LEN, MAX_DRAW_OPS_PER_FRAME, MAX_GLYPHS_PER_RUN, MAX_GRADIENT_STOPS,
    MAX_PATH_ELEMENTS_PER_OP, MAX_STATE_STACK_DEPTH, MAX_VARIATIONS_PER_RUN, MAX_VIEWPORT_DIM,
};

/// Finite, non-negative-extent 2D rectangle in logical or source pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RectF64 {
    /// Left X coordinate.
    pub x: f64,
    /// Top Y coordinate.
    pub y: f64,
    /// Non-negative width.
    pub width: f64,
    /// Non-negative height.
    pub height: f64,
}

impl RectF64 {
    /// Creates a new rectangle.
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Validates that all coordinates are finite and width/height are non-negative.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::InvalidFloat`] if any component is non-finite or negative.
    pub fn validate(&self, field: &'static str) -> Result<(), ValidationError> {
        check_finite_f64(self.x, field)?;
        check_finite_f64(self.y, field)?;
        check_non_negative_f64(self.width, field)?;
        check_non_negative_f64(self.height, field)?;
        check_finite_f64(self.x + self.width, field)?;
        check_finite_f64(self.y + self.height, field)?;
        Ok(())
    }

    /// Validates that all coordinates are finite and width/height are strictly positive.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::InvalidFloat`] if any component is non-finite or non-positive.
    pub fn validate_non_empty(&self, field: &'static str) -> Result<(), ValidationError> {
        self.validate(field)?;
        if self.width <= 0.0 {
            return Err(ValidationError::InvalidFloat {
                field,
                value: self.width,
            });
        }
        if self.height <= 0.0 {
            return Err(ValidationError::InvalidFloat {
                field,
                value: self.height,
            });
        }
        Ok(())
    }
}

/// Independent corner radii for a rounded rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CornerRadii {
    /// Top-left corner radius.
    pub top_left: f64,
    /// Top-right corner radius.
    pub top_right: f64,
    /// Bottom-right corner radius.
    pub bottom_right: f64,
    /// Bottom-left corner radius.
    pub bottom_left: f64,
}

impl CornerRadii {
    /// Creates uniform corner radii.
    pub const fn uniform(radius: f64) -> Self {
        Self {
            top_left: radius,
            top_right: radius,
            bottom_right: radius,
            bottom_left: radius,
        }
    }

    /// Validates that every corner radius is finite and non-negative.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::InvalidFloat`] on NaN, infinite, or negative radii.
    pub fn validate(&self) -> Result<(), ValidationError> {
        check_non_negative_f64(self.top_left, "radii.top_left")?;
        check_non_negative_f64(self.top_right, "radii.top_right")?;
        check_non_negative_f64(self.bottom_right, "radii.bottom_right")?;
        check_non_negative_f64(self.bottom_left, "radii.bottom_left")?;
        Ok(())
    }
}

/// `WebCore`-compatible 2D affine transform components `[a, b, c, d, e, f]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transform2d {
    /// Horizontal scale (`m11`).
    pub a: f64,
    /// Vertical shear (`m12`).
    pub b: f64,
    /// Horizontal shear (`m21`).
    pub c: f64,
    /// Vertical scale (`m22`).
    pub d: f64,
    /// Horizontal translation (`dx`).
    pub e: f64,
    /// Vertical translation (`dy`).
    pub f: f64,
}

impl Default for Transform2d {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform2d {
    /// Identity 2D affine transform.
    pub const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };

    /// Validates that all six matrix elements are finite.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::InvalidFloat`] if any element is NaN or infinite.
    pub fn validate(&self) -> Result<(), ValidationError> {
        check_finite_f64(self.a, "transform.a")?;
        check_finite_f64(self.b, "transform.b")?;
        check_finite_f64(self.c, "transform.c")?;
        check_finite_f64(self.d, "transform.d")?;
        check_finite_f64(self.e, "transform.e")?;
        check_finite_f64(self.f, "transform.f")?;
        Ok(())
    }

    /// Concatenates `other` onto `self` (`self * other`) and validates finiteness.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::InvalidFloat`] if concatenation overflows to NaN or Inf.
    pub fn concat(self, other: Self) -> Result<Self, ValidationError> {
        let next = Self {
            a: self.a * other.a + self.c * other.b,
            b: self.b * other.a + self.d * other.b,
            c: self.a * other.c + self.c * other.d,
            d: self.b * other.c + self.d * other.d,
            e: self.a * other.e + self.c * other.f + self.e,
            f: self.b * other.e + self.d * other.f + self.f,
        };
        next.validate()?;
        Ok(next)
    }
}

/// Wide-gamut and HDR color space selector mirroring `gpu-process/src/scene.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ColorSpace {
    /// Gamma-encoded sRGB.
    #[default]
    Srgb,
    /// Linear-light sRGB.
    LinearSrgb,
    /// Gamma-encoded Display P3.
    DisplayP3,
    /// Linear-light Display P3 (Cherenkov working space).
    LinearDisplayP3,
    /// Gamma-encoded Rec. 2020.
    Rec2020,
    /// Signed extended-range gamma-encoded sRGB.
    ExtendedSrgb,
    /// Signed extended-range linear sRGB (scRGB).
    ExtendedLinearSrgb,
}

/// Floating-point straight-alpha color with an explicit [`ColorSpace`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ColorF32 {
    /// Red channel.
    pub r: f32,
    /// Green channel.
    pub g: f32,
    /// Blue channel.
    pub b: f32,
    /// Straight alpha channel in `0.0..=1.0`.
    pub a: f32,
    /// Explicit color space of `(r, g, b)`.
    pub space: ColorSpace,
}

impl ColorF32 {
    /// Creates an sRGB color.
    pub const fn srgb(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self {
            r,
            g,
            b,
            a,
            space: ColorSpace::Srgb,
        }
    }

    /// Validates that RGB channels are finite and alpha is in `0.0..=1.0`.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::InvalidFloat`] if any channel is NaN/Inf or alpha is out of range.
    pub fn validate(&self) -> Result<(), ValidationError> {
        check_finite_f32(self.r, "color.r")?;
        check_finite_f32(self.g, "color.g")?;
        check_finite_f32(self.b, "color.b")?;
        check_unit_f32(self.a, "color.a")?;
        Ok(())
    }
}

/// Path winding rule for fills and clips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum FillRule {
    /// Non-zero winding rule.
    #[default]
    NonZero,
    /// Even-odd parity winding rule.
    EvenOdd,
}

/// A circular arc in user space. Positive sweeps turn clockwise in a
/// canvas with a downward Y axis. A full turn is distinct from an empty arc.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CircularArc {
    /// Horizontal center coordinate.
    pub center_x: f64,
    /// Vertical center coordinate.
    pub center_y: f64,
    /// Positive radius, bounded by the viewport limit for path subdivision.
    pub radius: f64,
    /// Start angle in radians, normalized to one turn.
    pub start_angle: f64,
    /// Signed sweep in radians, at most one turn.
    pub sweep_angle: f64,
}

impl CircularArc {
    fn validate(self) -> Result<(), ValidationError> {
        use std::f64::consts::TAU;
        check_finite_f64(self.center_x, "arc.center_x")?;
        check_finite_f64(self.center_y, "arc.center_y")?;
        if !(0.0 < self.radius && self.radius <= f64::from(MAX_VIEWPORT_DIM)) {
            return Err(ValidationError::InvalidFloat {
                field: "arc.radius",
                value: self.radius,
            });
        }
        if !(0.0..TAU).contains(&self.start_angle) {
            return Err(ValidationError::InvalidFloat {
                field: "arc.start_angle",
                value: self.start_angle,
            });
        }
        if self.sweep_angle == 0.0 || !(-TAU..=TAU).contains(&self.sweep_angle) {
            return Err(ValidationError::InvalidFloat {
                field: "arc.sweep_angle",
                value: self.sweep_angle,
            });
        }
        Ok(())
    }
}

/// One typed Bezier path segment.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum PathElement {
    /// Starts a new subpath at `(x, y)`.
    MoveTo {
        /// Target X coordinate.
        x: f64,
        /// Target Y coordinate.
        y: f64,
    },
    /// Appends a straight line segment to `(x, y)`.
    LineTo {
        /// Target X coordinate.
        x: f64,
        /// Target Y coordinate.
        y: f64,
    },
    /// Appends a quadratic Bezier segment.
    QuadTo {
        /// Control point X coordinate.
        cx: f64,
        /// Control point Y coordinate.
        cy: f64,
        /// End point X coordinate.
        x: f64,
        /// End point Y coordinate.
        y: f64,
    },
    /// Appends a cubic Bezier segment.
    CubicTo {
        /// First control point X coordinate.
        c1x: f64,
        /// First control point Y coordinate.
        c1y: f64,
        /// Second control point X coordinate.
        c2x: f64,
        /// Second control point Y coordinate.
        c2y: f64,
        /// End point X coordinate.
        x: f64,
        /// End point Y coordinate.
        y: f64,
    },
    /// Closes the current subpath.
    Close,
}

impl PathElement {
    /// Validates that all coordinates in the path segment are finite.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::InvalidFloat`] if any coordinate is NaN or infinite.
    pub fn validate(&self) -> Result<(), ValidationError> {
        match *self {
            Self::MoveTo { x, y } | Self::LineTo { x, y } => {
                check_finite_f64(x, "path.x")?;
                check_finite_f64(y, "path.y")?;
            }
            Self::QuadTo { cx, cy, x, y } => {
                check_finite_f64(cx, "path.cx")?;
                check_finite_f64(cy, "path.cy")?;
                check_finite_f64(x, "path.x")?;
                check_finite_f64(y, "path.y")?;
            }
            Self::CubicTo {
                c1x,
                c1y,
                c2x,
                c2y,
                x,
                y,
            } => {
                check_finite_f64(c1x, "path.c1x")?;
                check_finite_f64(c1y, "path.c1y")?;
                check_finite_f64(c2x, "path.c2x")?;
                check_finite_f64(c2y, "path.c2y")?;
                check_finite_f64(x, "path.x")?;
                check_finite_f64(y, "path.y")?;
            }
            Self::Close => {}
        }
        Ok(())
    }
}

/// Stroke cap semantics mirroring `gpu-process/src/scene.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum StrokeCap {
    /// Flat end at the final path coordinate.
    #[default]
    Butt,
    /// Square end extending by half the stroke width.
    Square,
    /// Circular end.
    Round,
}

/// Stroke join semantics mirroring `gpu-process/src/scene.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum StrokeJoin {
    /// Beveled corner.
    Bevel,
    /// Mitered corner.
    #[default]
    Miter,
    /// Rounded corner.
    Round,
}

/// Complete stroke styling parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrokeStyle {
    /// Stroke width in user coordinates (`>= 0.0`).
    pub width: f64,
    /// Line end cap.
    pub cap: StrokeCap,
    /// Line corner join.
    pub join: StrokeJoin,
    /// Miter limit (`> 0.0`).
    pub miter_limit: f64,
    /// Alternating on/off dash lengths (each finite and `>= 0.0`).
    pub dash_pattern: Vec<f64>,
    /// Dash pattern phase offset.
    pub dash_offset: f64,
}

impl StrokeStyle {
    /// Validates stroke width, miter limit, dash pattern bounds, and finiteness.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] if any parameter is non-finite, negative, or exceeds bounds.
    pub fn validate(&self) -> Result<(), ValidationError> {
        check_non_negative_f64(self.width, "stroke.width")?;
        check_positive_f64(self.miter_limit, "stroke.miter_limit")?;
        check_finite_f64(self.dash_offset, "stroke.dash_offset")?;
        if self.dash_pattern.len() > MAX_DASH_PATTERN_LEN {
            return Err(ValidationError::LengthExceeded {
                field: "stroke.dash_pattern",
                len: self.dash_pattern.len(),
                max: MAX_DASH_PATTERN_LEN,
            });
        }
        for &dash in &self.dash_pattern {
            check_non_negative_f64(dash, "stroke.dash_pattern")?;
        }
        Ok(())
    }
}

/// `WebCore` Porter-Duff composite operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CompositeOperator {
    /// `Clear` (0).
    Clear,
    /// `Copy` / `Src` (1).
    Copy,
    /// `SourceOver` (2).
    #[default]
    SourceOver,
    /// `SourceIn` (3).
    SourceIn,
    /// `SourceOut` (4).
    SourceOut,
    /// `SourceAtop` (5).
    SourceAtop,
    /// `DestinationOver` (6).
    DestinationOver,
    /// `DestinationIn` (7).
    DestinationIn,
    /// `DestinationOut` (8).
    DestinationOut,
    /// `DestinationAtop` (9).
    DestinationAtop,
    /// `Xor` (10).
    Xor,
    /// `PlusDarker` (11).
    PlusDarker,
    /// `PlusLighter` (12).
    PlusLighter,
    /// `Difference` (13).
    Difference,
}

impl CompositeOperator {
    /// Converts a `WebCore` composite operator discriminant to [`CompositeOperator`].
    pub const fn from_webcore(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Clear),
            1 => Some(Self::Copy),
            2 => Some(Self::SourceOver),
            3 => Some(Self::SourceIn),
            4 => Some(Self::SourceOut),
            5 => Some(Self::SourceAtop),
            6 => Some(Self::DestinationOver),
            7 => Some(Self::DestinationIn),
            8 => Some(Self::DestinationOut),
            9 => Some(Self::DestinationAtop),
            10 => Some(Self::Xor),
            11 => Some(Self::PlusDarker),
            12 => Some(Self::PlusLighter),
            13 => Some(Self::Difference),
            _ => None,
        }
    }

    /// Converts this operator back to its `WebCore` discriminant.
    pub const fn to_webcore(self) -> u8 {
        match self {
            Self::Clear => 0,
            Self::Copy => 1,
            Self::SourceOver => 2,
            Self::SourceIn => 3,
            Self::SourceOut => 4,
            Self::SourceAtop => 5,
            Self::DestinationOver => 6,
            Self::DestinationIn => 7,
            Self::DestinationOut => 8,
            Self::DestinationAtop => 9,
            Self::Xor => 10,
            Self::PlusDarker => 11,
            Self::PlusLighter => 12,
            Self::Difference => 13,
        }
    }
}

/// `WebCore` CSS blend mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BlendMode {
    /// `Normal` (1).
    #[default]
    Normal,
    /// `Multiply` (2).
    Multiply,
    /// `Screen` (3).
    Screen,
    /// `Darken` (4).
    Darken,
    /// `Lighten` (5).
    Lighten,
    /// `Overlay` (6).
    Overlay,
    /// `ColorDodge` (7).
    ColorDodge,
    /// `ColorBurn` (8).
    ColorBurn,
    /// `HardLight` (9).
    HardLight,
    /// `SoftLight` (10).
    SoftLight,
    /// `Difference` (11).
    Difference,
    /// `Exclusion` (12).
    Exclusion,
    /// `Hue` (13).
    Hue,
    /// `Saturation` (14).
    Saturation,
    /// `Color` (15).
    Color,
    /// `Luminosity` (16).
    Luminosity,
    /// `PlusDarker` (17).
    PlusDarker,
    /// `PlusLighter` (18).
    PlusLighter,
}

impl BlendMode {
    /// Converts a `WebCore` blend mode discriminant to [`BlendMode`].
    pub const fn from_webcore(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Normal),
            2 => Some(Self::Multiply),
            3 => Some(Self::Screen),
            4 => Some(Self::Darken),
            5 => Some(Self::Lighten),
            6 => Some(Self::Overlay),
            7 => Some(Self::ColorDodge),
            8 => Some(Self::ColorBurn),
            9 => Some(Self::HardLight),
            10 => Some(Self::SoftLight),
            11 => Some(Self::Difference),
            12 => Some(Self::Exclusion),
            13 => Some(Self::Hue),
            14 => Some(Self::Saturation),
            15 => Some(Self::Color),
            16 => Some(Self::Luminosity),
            17 => Some(Self::PlusDarker),
            18 => Some(Self::PlusLighter),
            _ => None,
        }
    }

    /// Converts this blend mode back to its `WebCore` discriminant.
    pub const fn to_webcore(self) -> u8 {
        match self {
            Self::Normal => 1,
            Self::Multiply => 2,
            Self::Screen => 3,
            Self::Darken => 4,
            Self::Lighten => 5,
            Self::Overlay => 6,
            Self::ColorDodge => 7,
            Self::ColorBurn => 8,
            Self::HardLight => 9,
            Self::SoftLight => 10,
            Self::Difference => 11,
            Self::Exclusion => 12,
            Self::Hue => 13,
            Self::Saturation => 14,
            Self::Color => 15,
            Self::Luminosity => 16,
            Self::PlusDarker => 17,
            Self::PlusLighter => 18,
        }
    }
}

/// Gradient spread behavior outside `0.0..=1.0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GradientSpread {
    /// Clamp to the endpoint colors.
    #[default]
    Pad,
    /// Mirror the gradient ramp.
    Reflect,
    /// Repeat the gradient ramp periodically.
    Repeat,
}

/// One stop in a linear or radial gradient ramp.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GradientStop {
    /// Normalized position in `0.0..=1.0`.
    pub offset: f32,
    /// Stop color.
    pub color: ColorF32,
}

impl GradientStop {
    /// Validates stop offset and color channels.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::InvalidFloat`] on invalid offset or color channels.
    pub fn validate(&self) -> Result<(), ValidationError> {
        check_unit_f32(self.offset, "gradient.stop.offset")?;
        self.color.validate()?;
        Ok(())
    }
}

/// One positioned glyph in a direct glyph run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PositionedGlyph {
    /// Glyph index in the registered font.
    pub glyph_id: u32,
    /// Horizontal glyph origin in user coordinates.
    pub x: f32,
    /// Vertical glyph origin in user coordinates.
    pub y: f32,
}

impl PositionedGlyph {
    /// Validates that glyph coordinates are finite.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::InvalidFloat`] on non-finite coordinates.
    pub fn validate(&self) -> Result<(), ValidationError> {
        check_finite_f32(self.x, "glyph.x")?;
        check_finite_f32(self.y, "glyph.y")?;
        Ok(())
    }
}

/// One OpenType variable-font axis coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VariationSetting {
    /// Four-byte OpenType axis tag packed as big-endian `u32`.
    pub tag: u32,
    /// Normalized axis value in `-1.0..=1.0`.
    pub value: f32,
}

impl VariationSetting {
    /// Validates that the axis value is finite and within `-1.0..=1.0`.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::InvalidFloat`] if out of bounds or non-finite.
    pub fn validate(&self) -> Result<(), ValidationError> {
        if !self.value.is_finite() || !(-1.0..=1.0).contains(&self.value) {
            return Err(ValidationError::InvalidFloat {
                field: "variation.value",
                value: f64::from(self.value),
            });
        }
        Ok(())
    }
}

/// Image sampling quality for `DrawImage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ImageSampling {
    /// Nearest-neighbor texel sampling.
    Nearest,
    /// Bilinear filtering.
    #[default]
    Linear,
    /// High-quality bicubic filtering.
    Cubic,
}

/// Pixel format for leased video plane textures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VideoPlaneFormat {
    /// Bi-planar 8-bit 4:2:0 YCbCr (NV12).
    Nv12,
    /// Tri-planar 8-bit 4:2:0 YCbCr (I420).
    I420,
    /// Bi-planar 10-bit 4:2:0 YCbCr (P010).
    P010,
    /// Packed 8-bit RGBA.
    Rgba8,
    /// Packed 8-bit BGRA.
    Bgra8,
}

/// Typed display-list operation emitted by the sandboxed `WebCore` engine
/// and replayed into Cherenkov in the host process.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum DrawOp {
    /// Saves the current graphics state and clip stack.
    Save,
    /// Restores the graphics state and clip stack saved by the matching `Save`.
    Restore,
    /// Post-multiplies the current transform by `transform`.
    ConcatTransform {
        /// 2D affine transform to concatenate.
        transform: Transform2d,
    },
    /// Intersects subsequent drawing with an axis-aligned rectangle.
    ClipRect {
        /// Clip rectangle in user coordinates.
        rect: RectF64,
    },
    /// Intersects subsequent drawing with a rounded rectangle.
    ClipRoundedRect {
        /// Clip rectangle in user coordinates.
        rect: RectF64,
        /// Independent corner radii.
        radii: CornerRadii,
    },
    /// Intersects subsequent drawing with a Bezier path.
    ClipPath {
        /// Path elements.
        elements: Vec<PathElement>,
        /// Winding rule for the clip path.
        fill_rule: FillRule,
    },
    /// Sets the solid fill brush color.
    SetFillColor {
        /// Fill color.
        color: ColorF32,
    },
    /// Sets the solid stroke brush color.
    SetStrokeColor {
        /// Stroke color.
        color: ColorF32,
    },
    /// Sets stroke width, caps, joins, miter limit, and dash pattern.
    SetStrokeStyle {
        /// Stroke style parameters.
        style: StrokeStyle,
    },
    /// Sets the global graphics-state alpha in `0.0..=1.0`.
    SetAlpha {
        /// Global alpha factor.
        alpha: f32,
    },
    /// Sets the active Porter-Duff composite operator and CSS blend mode.
    SetCompositeMode {
        /// Porter-Duff composite operator.
        operator: CompositeOperator,
        /// CSS blend mode.
        blend_mode: BlendMode,
    },
    /// Enables a drop shadow applied to subsequent primitives.
    SetDropShadow {
        /// Horizontal shadow offset in logical pixels.
        offset_x: f64,
        /// Vertical shadow offset in logical pixels.
        offset_y: f64,
        /// Gaussian blur radius (`>= 0.0`).
        blur_radius: f64,
        /// Unpremultiplied shadow color.
        color: ColorF32,
        /// Additional shadow opacity in `0.0..=1.0`.
        opacity: f32,
    },
    /// Clears the active drop shadow.
    ClearDropShadow,
    /// Begins an isolated transparency/compositing layer.
    BeginTransparencyLayer {
        /// Layer opacity in `0.0..=1.0`.
        opacity: f32,
        /// Layer composite operator.
        composite_operator: CompositeOperator,
        /// Layer CSS blend mode.
        blend_mode: BlendMode,
        /// Optional isotropic Gaussian blur sigma (`>= 0.0`).
        blur_sigma: Option<f32>,
    },
    /// Ends the active transparency layer started by `BeginTransparencyLayer`.
    EndTransparencyLayer,
    /// Fills a rectangle using the current fill color and alpha.
    FillRect {
        /// Destination rectangle in user coordinates.
        rect: RectF64,
    },
    /// Fills a rounded rectangle analytically.
    FillRoundedRect {
        /// Destination rectangle in user coordinates.
        rect: RectF64,
        /// Independent corner radii.
        radii: CornerRadii,
    },
    /// Fills a Bezier path using the current fill color and alpha.
    FillPath {
        /// Path elements.
        elements: Vec<PathElement>,
        /// Winding rule.
        fill_rule: FillRule,
    },
    /// Strokes a Bezier path using the current stroke color and stroke style.
    StrokePath {
        /// Path elements.
        elements: Vec<PathElement>,
    },
    /// Draws a direct glyph run using a previously registered font.
    DrawGlyphs {
        /// Registered font identifier (`> 0`).
        font_id: u64,
        /// Font size in user coordinates (`> 0.0`).
        font_size: f32,
        /// Positioned glyphs.
        glyphs: Vec<PositionedGlyph>,
        /// Variable-font axis settings.
        variations: Vec<VariationSetting>,
        /// Synthetic oblique shear factor.
        synthetic_oblique_skew: f32,
        /// Synthetic bold stroke dilation in pixels (`>= 0.0`).
        synthetic_bold_px: f32,
    },
    /// Draws a previously registered image into `dst_rect`.
    DrawImage {
        /// Registered image identifier (`> 0`).
        image_id: u64,
        /// Source crop rectangle in physical image pixels.
        src_rect: RectF64,
        /// Destination rectangle in user coordinates.
        dst_rect: RectF64,
        /// Texture sampling mode.
        sampling: ImageSampling,
        /// Additional image opacity in `0.0..=1.0`.
        opacity: f32,
    },
    /// Draws a leased decoded video plane into `dst_rect`.
    DrawVideoPlane {
        /// Active lease identifier referencing the video plane (`> 0`).
        lease_id: u64,
        /// Video plane width in pixels (`1..=MAX_VIEWPORT_DIM`).
        width: u32,
        /// Video plane height in pixels (`1..=MAX_VIEWPORT_DIM`).
        height: u32,
        /// Pixel format of the video plane.
        format: VideoPlaneFormat,
        /// Source crop rectangle in pixels.
        src_rect: RectF64,
        /// Destination rectangle in user coordinates.
        dst_rect: RectF64,
        /// Additional opacity in `0.0..=1.0`.
        opacity: f32,
    },
    /// Fills a rectangle with a linear gradient.
    FillLinearGradient {
        /// Destination rectangle in user coordinates.
        rect: RectF64,
        /// Gradient start X coordinate.
        start_x: f64,
        /// Gradient start Y coordinate.
        start_y: f64,
        /// Gradient end X coordinate.
        end_x: f64,
        /// Gradient end Y coordinate.
        end_y: f64,
        /// Spread mode outside `0.0..=1.0`.
        spread: GradientSpread,
        /// Ordered gradient stops (`2..=MAX_GRADIENT_STOPS`).
        stops: Vec<GradientStop>,
    },
    /// Fills a rectangle with a two-circle radial gradient.
    FillRadialGradient {
        /// Destination rectangle in user coordinates.
        rect: RectF64,
        /// Start circle center X coordinate.
        start_x: f64,
        /// Start circle center Y coordinate.
        start_y: f64,
        /// Start circle radius (`>= 0.0`).
        start_radius: f32,
        /// End circle center X coordinate.
        end_x: f64,
        /// End circle center Y coordinate.
        end_y: f64,
        /// End circle radius (`>= 0.0`).
        end_radius: f32,
        /// Elliptical aspect ratio (`> 0.0`).
        aspect_ratio: f32,
        /// Spread mode outside `0.0..=1.0`.
        spread: GradientSpread,
        /// Ordered gradient stops (`2..=MAX_GRADIENT_STOPS`).
        stops: Vec<GradientStop>,
    },
    /// Strokes an open circular arc using the current stroke state.
    StrokeCircularArc {
        /// Original circle geometry and directed sweep.
        arc: CircularArc,
    },
    /// Fills a circular sector closed by two radii.
    FillCircularPie {
        /// Original circle geometry and directed sweep.
        arc: CircularArc,
    },
}

impl DrawOp {
    /// Validates a single [`DrawOp`] for finite numbers, legal ranges, and collection bounds.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] when any field contains NaN/Inf, out-of-range values,
    /// zero resource identifiers, or oversized collections.
    pub fn validate(&self) -> Result<(), ValidationError> {
        match self {
            Self::Save
            | Self::Restore
            | Self::ClearDropShadow
            | Self::EndTransparencyLayer
            | Self::SetCompositeMode { .. } => Ok(()),
            Self::ConcatTransform { transform } => transform.validate(),
            Self::ClipRect { rect } | Self::FillRect { rect } => rect.validate("rect"),
            Self::ClipRoundedRect { rect, radii } | Self::FillRoundedRect { rect, radii } => {
                rect.validate("rect")?;
                radii.validate()
            }
            Self::StrokeCircularArc { arc } | Self::FillCircularPie { arc } => arc.validate(),
            Self::ClipPath { elements, .. }
            | Self::FillPath { elements, .. }
            | Self::StrokePath { elements } => validate_path_elements(elements),
            Self::SetFillColor { color } | Self::SetStrokeColor { color } => color.validate(),
            Self::SetStrokeStyle { style } => style.validate(),
            Self::SetAlpha { alpha } => check_unit_f32(*alpha, "alpha"),
            Self::SetDropShadow {
                offset_x,
                offset_y,
                blur_radius,
                color,
                opacity,
            } => validate_drop_shadow(*offset_x, *offset_y, *blur_radius, *color, *opacity),
            Self::BeginTransparencyLayer {
                opacity,
                blur_sigma,
                ..
            } => {
                check_unit_f32(*opacity, "transparency_layer.opacity")?;
                if let Some(sigma) = blur_sigma {
                    check_non_negative_f32(*sigma, "transparency_layer.blur_sigma")?;
                }
                Ok(())
            }
            Self::DrawGlyphs {
                font_id,
                font_size,
                glyphs,
                variations,
                synthetic_oblique_skew,
                synthetic_bold_px,
            } => validate_draw_glyphs(
                *font_id,
                *font_size,
                glyphs,
                variations,
                *synthetic_oblique_skew,
                *synthetic_bold_px,
            ),
            Self::DrawImage {
                image_id,
                src_rect,
                dst_rect,
                opacity,
                ..
            } => validate_draw_image(*image_id, *src_rect, *dst_rect, *opacity),
            Self::DrawVideoPlane {
                lease_id,
                width,
                height,
                src_rect,
                dst_rect,
                opacity,
                ..
            } => validate_draw_video_plane(
                *lease_id, *width, *height, *src_rect, *dst_rect, *opacity,
            ),
            Self::FillLinearGradient {
                rect,
                start_x,
                start_y,
                end_x,
                end_y,
                stops,
                ..
            } => validate_linear_gradient(*rect, *start_x, *start_y, *end_x, *end_y, stops),
            Self::FillRadialGradient {
                rect,
                start_x,
                start_y,
                start_radius,
                end_x,
                end_y,
                end_radius,
                aspect_ratio,
                stops,
                ..
            } => validate_radial_gradient(
                *rect,
                (*start_x, *start_y, *start_radius),
                (*end_x, *end_y, *end_radius),
                *aspect_ratio,
                stops,
            ),
        }
    }

    /// Returns whether this operation emits visible geometry/media rather than mutating state.
    pub const fn is_draw_call(&self) -> bool {
        matches!(
            self,
            Self::FillRect { .. }
                | Self::FillRoundedRect { .. }
                | Self::FillPath { .. }
                | Self::StrokePath { .. }
                | Self::StrokeCircularArc { .. }
                | Self::FillCircularPie { .. }
                | Self::DrawGlyphs { .. }
                | Self::DrawImage { .. }
                | Self::DrawVideoPlane { .. }
                | Self::FillLinearGradient { .. }
                | Self::FillRadialGradient { .. }
        )
    }
}

/// Validates a full frame's draw operation stream (bounds, per-op validity,
/// `Save`/`Restore` and transparency-layer nesting, and accumulated transform finiteness).
///
/// # Errors
///
/// Returns [`ValidationError`] on any invalid op, unbalanced stack, or exceeded bound.
pub fn validate_draw_ops(ops: &[DrawOp]) -> Result<SceneReplaySummary, ValidationError> {
    SceneReplay::validate_ops(ops)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScopeKind {
    Save,
    TransparencyLayer,
}

#[derive(Debug, Clone, Copy)]
struct ReplayFrameState {
    scope: ScopeKind,
    transform: Transform2d,
}

/// Summary produced by [`SceneReplay`] after validating a complete display list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneReplaySummary {
    /// Total number of draw operations in the frame.
    pub op_count: usize,
    /// Number of drawing primitives (fills, strokes, glyphs, images, video, gradients).
    pub draw_call_count: usize,
    /// Peak depth of the combined `Save` + `BeginTransparencyLayer` stack.
    pub max_stack_depth: usize,
    /// Distinct font IDs referenced by `DrawGlyphs`.
    pub referenced_fonts: BTreeSet<u64>,
    /// Distinct image IDs referenced by `DrawImage`.
    pub referenced_images: BTreeSet<u64>,
    /// Distinct video plane lease IDs referenced by `DrawVideoPlane`.
    pub referenced_video_leases: BTreeSet<u64>,
}

/// Stateful display-list replay validator ensuring frame-level invariants before
/// dispatching operations to the Cherenkov renderer.
#[derive(Debug, Default)]
pub struct SceneReplay {
    stack: Vec<ReplayFrameState>,
    current_transform: Transform2d,
    op_count: usize,
    draw_call_count: usize,
    max_stack_depth: usize,
    referenced_fonts: BTreeSet<u64>,
    referenced_images: BTreeSet<u64>,
    referenced_video_leases: BTreeSet<u64>,
}

impl SceneReplay {
    /// Creates a fresh [`SceneReplay`] state machine at identity transform and depth zero.
    pub fn new() -> Self {
        Self {
            stack: Vec::new(),
            current_transform: Transform2d::IDENTITY,
            op_count: 0,
            draw_call_count: 0,
            max_stack_depth: 0,
            referenced_fonts: BTreeSet::new(),
            referenced_images: BTreeSet::new(),
            referenced_video_leases: BTreeSet::new(),
        }
    }

    /// Validates an entire slice of [`DrawOp`]s without requiring pre-registered resources.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] if any bound, op, transform, or stack invariant fails.
    pub fn validate_ops(ops: &[DrawOp]) -> Result<SceneReplaySummary, ValidationError> {
        Self::validate_internal(ops, None, None)
    }

    /// Validates an entire slice of [`DrawOp`]s and additionally enforces that every
    /// `DrawGlyphs` references a registered font and every `DrawImage` references a
    /// registered image.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] on any invalid op, unbalanced stack, or unregistered resource.
    pub fn validate_ops_with_resources(
        ops: &[DrawOp],
        registered_fonts: &BTreeSet<u64>,
        registered_images: &BTreeSet<u64>,
    ) -> Result<SceneReplaySummary, ValidationError> {
        Self::validate_internal(ops, Some(registered_fonts), Some(registered_images))
    }

    fn validate_internal(
        ops: &[DrawOp],
        registered_fonts: Option<&BTreeSet<u64>>,
        registered_images: Option<&BTreeSet<u64>>,
    ) -> Result<SceneReplaySummary, ValidationError> {
        if ops.len() > MAX_DRAW_OPS_PER_FRAME {
            return Err(ValidationError::TooManyDrawOps {
                count: ops.len(),
                max: MAX_DRAW_OPS_PER_FRAME,
            });
        }
        let mut replay = Self::new();
        for (index, op) in ops.iter().enumerate() {
            replay.step(index, op, registered_fonts, registered_images)?;
        }
        replay.finish()
    }

    /// Replays and validates a single operation at `index`.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] when the op or stack transition is invalid.
    pub fn step(
        &mut self,
        index: usize,
        op: &DrawOp,
        registered_fonts: Option<&BTreeSet<u64>>,
        registered_images: Option<&BTreeSet<u64>>,
    ) -> Result<(), ValidationError> {
        if self.op_count >= MAX_DRAW_OPS_PER_FRAME {
            return Err(ValidationError::TooManyDrawOps {
                count: self.op_count + 1,
                max: MAX_DRAW_OPS_PER_FRAME,
            });
        }
        op.validate()
            .map_err(|err| ValidationError::InvalidDrawOp {
                index,
                reason: err.to_string(),
            })?;

        match op {
            DrawOp::Save => self.push_scope(index, ScopeKind::Save)?,
            DrawOp::Restore => self.pop_scope(
                index,
                ScopeKind::Save,
                "Restore attempted to cross an open BeginTransparencyLayer",
                "Restore without a matching Save",
            )?,
            DrawOp::BeginTransparencyLayer { .. } => {
                self.push_scope(index, ScopeKind::TransparencyLayer)?;
            }
            DrawOp::EndTransparencyLayer => self.pop_scope(
                index,
                ScopeKind::TransparencyLayer,
                "EndTransparencyLayer attempted to cross an open Save",
                "EndTransparencyLayer without a matching BeginTransparencyLayer",
            )?,
            DrawOp::ConcatTransform { transform } => {
                self.current_transform =
                    self.current_transform.concat(*transform).map_err(|err| {
                        ValidationError::InvalidDrawOp {
                            index,
                            reason: format!("accumulated transform overflow: {err}"),
                        }
                    })?;
            }
            DrawOp::DrawGlyphs { font_id, .. } => {
                if let Some(fonts) = registered_fonts
                    && !fonts.contains(font_id)
                {
                    return Err(ValidationError::UnregisteredResource {
                        index,
                        resource_kind: "font",
                        id: *font_id,
                    });
                }
                self.referenced_fonts.insert(*font_id);
            }
            DrawOp::DrawImage { image_id, .. } => {
                if let Some(images) = registered_images
                    && !images.contains(image_id)
                {
                    return Err(ValidationError::UnregisteredResource {
                        index,
                        resource_kind: "image",
                        id: *image_id,
                    });
                }
                self.referenced_images.insert(*image_id);
            }
            DrawOp::DrawVideoPlane { lease_id, .. } => {
                self.referenced_video_leases.insert(*lease_id);
            }
            _ => {}
        }

        if op.is_draw_call() {
            self.draw_call_count += 1;
        }
        self.op_count += 1;
        Ok(())
    }

    fn push_scope(&mut self, index: usize, scope: ScopeKind) -> Result<(), ValidationError> {
        if self.stack.len() >= MAX_STATE_STACK_DEPTH {
            return Err(ValidationError::StateStackOverflow {
                index,
                max: MAX_STATE_STACK_DEPTH,
            });
        }
        self.stack.push(ReplayFrameState {
            scope,
            transform: self.current_transform,
        });
        self.max_stack_depth = self.max_stack_depth.max(self.stack.len());
        Ok(())
    }

    fn pop_scope(
        &mut self,
        index: usize,
        expected: ScopeKind,
        mismatch_reason: &'static str,
        empty_reason: &'static str,
    ) -> Result<(), ValidationError> {
        match self.stack.pop() {
            Some(frame) if frame.scope == expected => {
                self.current_transform = frame.transform;
                Ok(())
            }
            Some(_) => Err(ValidationError::UnbalancedStateStack {
                index,
                reason: mismatch_reason,
            }),
            None => Err(ValidationError::UnbalancedStateStack {
                index,
                reason: empty_reason,
            }),
        }
    }

    /// Verifies that all `Save` and `BeginTransparencyLayer` scopes were closed and
    /// returns the frame summary.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::UnbalancedStateStack`] if any scope remains open.
    pub fn finish(self) -> Result<SceneReplaySummary, ValidationError> {
        if let Some(unclosed) = self.stack.last() {
            let reason = match unclosed.scope {
                ScopeKind::Save => "unclosed Save at end of frame",
                ScopeKind::TransparencyLayer => "unclosed BeginTransparencyLayer at end of frame",
            };
            return Err(ValidationError::UnbalancedStateStack {
                index: self.op_count,
                reason,
            });
        }
        Ok(SceneReplaySummary {
            op_count: self.op_count,
            draw_call_count: self.draw_call_count,
            max_stack_depth: self.max_stack_depth,
            referenced_fonts: self.referenced_fonts,
            referenced_images: self.referenced_images,
            referenced_video_leases: self.referenced_video_leases,
        })
    }
}

fn validate_drop_shadow(
    offset_x: f64,
    offset_y: f64,
    blur_radius: f64,
    color: ColorF32,
    opacity: f32,
) -> Result<(), ValidationError> {
    check_finite_f64(offset_x, "drop_shadow.offset_x")?;
    check_finite_f64(offset_y, "drop_shadow.offset_y")?;
    check_non_negative_f64(blur_radius, "drop_shadow.blur_radius")?;
    color.validate()?;
    check_unit_f32(opacity, "drop_shadow.opacity")
}

fn validate_draw_image(
    image_id: u64,
    src_rect: RectF64,
    dst_rect: RectF64,
    opacity: f32,
) -> Result<(), ValidationError> {
    if image_id == 0 {
        return Err(ValidationError::ZeroIdentifier { field: "image_id" });
    }
    src_rect.validate_non_empty("draw_image.src_rect")?;
    dst_rect.validate_non_empty("draw_image.dst_rect")?;
    check_unit_f32(opacity, "draw_image.opacity")
}

fn validate_path_elements(elements: &[PathElement]) -> Result<(), ValidationError> {
    if elements.len() > MAX_PATH_ELEMENTS_PER_OP {
        return Err(ValidationError::LengthExceeded {
            field: "path.elements",
            len: elements.len(),
            max: MAX_PATH_ELEMENTS_PER_OP,
        });
    }
    for element in elements {
        element.validate()?;
    }
    Ok(())
}

fn validate_draw_glyphs(
    font_id: u64,
    font_size: f32,
    glyphs: &[PositionedGlyph],
    variations: &[VariationSetting],
    synthetic_oblique_skew: f32,
    synthetic_bold_px: f32,
) -> Result<(), ValidationError> {
    if font_id == 0 {
        return Err(ValidationError::ZeroIdentifier { field: "font_id" });
    }
    check_positive_f32(font_size, "draw_glyphs.font_size")?;
    check_finite_f32(synthetic_oblique_skew, "draw_glyphs.synthetic_oblique_skew")?;
    check_non_negative_f32(synthetic_bold_px, "draw_glyphs.synthetic_bold_px")?;
    if glyphs.len() > MAX_GLYPHS_PER_RUN {
        return Err(ValidationError::LengthExceeded {
            field: "draw_glyphs.glyphs",
            len: glyphs.len(),
            max: MAX_GLYPHS_PER_RUN,
        });
    }
    if variations.len() > MAX_VARIATIONS_PER_RUN {
        return Err(ValidationError::LengthExceeded {
            field: "draw_glyphs.variations",
            len: variations.len(),
            max: MAX_VARIATIONS_PER_RUN,
        });
    }
    for glyph in glyphs {
        glyph.validate()?;
    }
    for variation in variations {
        variation.validate()?;
    }
    Ok(())
}

fn validate_draw_video_plane(
    lease_id: u64,
    width: u32,
    height: u32,
    src_rect: RectF64,
    dst_rect: RectF64,
    opacity: f32,
) -> Result<(), ValidationError> {
    if lease_id == 0 {
        return Err(ValidationError::ZeroIdentifier { field: "lease_id" });
    }
    if width == 0 || height == 0 || width > MAX_VIEWPORT_DIM || height > MAX_VIEWPORT_DIM {
        return Err(ValidationError::InvalidDimensions {
            field: "draw_video_plane",
            width,
            height,
            max: MAX_VIEWPORT_DIM,
        });
    }
    src_rect.validate_non_empty("draw_video_plane.src_rect")?;
    dst_rect.validate_non_empty("draw_video_plane.dst_rect")?;
    check_unit_f32(opacity, "draw_video_plane.opacity")
}

fn validate_linear_gradient(
    rect: RectF64,
    start_x: f64,
    start_y: f64,
    end_x: f64,
    end_y: f64,
    stops: &[GradientStop],
) -> Result<(), ValidationError> {
    rect.validate("linear_gradient.rect")?;
    check_finite_f64(start_x, "linear_gradient.start_x")?;
    check_finite_f64(start_y, "linear_gradient.start_y")?;
    check_finite_f64(end_x, "linear_gradient.end_x")?;
    check_finite_f64(end_y, "linear_gradient.end_y")?;
    validate_gradient_stops(stops)
}

fn validate_radial_gradient(
    rect: RectF64,
    start: (f64, f64, f32),
    end: (f64, f64, f32),
    aspect_ratio: f32,
    stops: &[GradientStop],
) -> Result<(), ValidationError> {
    rect.validate("radial_gradient.rect")?;
    check_finite_f64(start.0, "radial_gradient.start_x")?;
    check_finite_f64(start.1, "radial_gradient.start_y")?;
    check_non_negative_f32(start.2, "radial_gradient.start_radius")?;
    check_finite_f64(end.0, "radial_gradient.end_x")?;
    check_finite_f64(end.1, "radial_gradient.end_y")?;
    check_non_negative_f32(end.2, "radial_gradient.end_radius")?;
    check_positive_f32(aspect_ratio, "radial_gradient.aspect_ratio")?;
    validate_gradient_stops(stops)
}

fn validate_gradient_stops(stops: &[GradientStop]) -> Result<(), ValidationError> {
    if stops.len() < 2 {
        return Err(ValidationError::OutOfRange {
            field: "gradient.stops.len",
            value: stops.len() as u64,
            min: 2,
            max: MAX_GRADIENT_STOPS as u64,
        });
    }
    if stops.len() > MAX_GRADIENT_STOPS {
        return Err(ValidationError::LengthExceeded {
            field: "gradient.stops",
            len: stops.len(),
            max: MAX_GRADIENT_STOPS,
        });
    }
    let mut prev_offset = 0.0_f32;
    for stop in stops {
        stop.validate()?;
        if stop.offset < prev_offset {
            return Err(ValidationError::InvalidFloat {
                field: "gradient.stop.offset",
                value: f64::from(stop.offset),
            });
        }
        prev_offset = stop.offset;
    }
    Ok(())
}

pub(crate) fn check_finite_f64(value: f64, field: &'static str) -> Result<(), ValidationError> {
    if !value.is_finite() {
        return Err(ValidationError::InvalidFloat { field, value });
    }
    Ok(())
}

pub(crate) fn check_non_negative_f64(
    value: f64,
    field: &'static str,
) -> Result<(), ValidationError> {
    if !value.is_finite() || value < 0.0 {
        return Err(ValidationError::InvalidFloat { field, value });
    }
    Ok(())
}

pub(crate) fn check_positive_f64(value: f64, field: &'static str) -> Result<(), ValidationError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(ValidationError::InvalidFloat { field, value });
    }
    Ok(())
}

pub(crate) fn check_finite_f32(value: f32, field: &'static str) -> Result<(), ValidationError> {
    if !value.is_finite() {
        return Err(ValidationError::InvalidFloat {
            field,
            value: f64::from(value),
        });
    }
    Ok(())
}

pub(crate) fn check_non_negative_f32(
    value: f32,
    field: &'static str,
) -> Result<(), ValidationError> {
    if !value.is_finite() || value < 0.0 {
        return Err(ValidationError::InvalidFloat {
            field,
            value: f64::from(value),
        });
    }
    Ok(())
}

pub(crate) fn check_positive_f32(value: f32, field: &'static str) -> Result<(), ValidationError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(ValidationError::InvalidFloat {
            field,
            value: f64::from(value),
        });
    }
    Ok(())
}

pub(crate) fn check_unit_f32(value: f32, field: &'static str) -> Result<(), ValidationError> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(ValidationError::InvalidFloat {
            field,
            value: f64::from(value),
        });
    }
    Ok(())
}
