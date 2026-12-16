//! Compact little-endian binary codec for [`DrawOp`] display lists carried by
//! [`crate::EngineToHost::CommitFramePacked`].
//!
//! Eliminates per-operation string-keyed `MessagePack` map serialization on the
//! hot frame-submission path while enforcing exact bounds, finite-float,
//! enum-tag, truncation, and trailing-byte validation before dispatch.

use std::collections::BTreeSet;

use crate::draw::{
    BlendMode, ColorF32, ColorSpace, CompositeOperator, CornerRadii, DrawOp, FillRule,
    GradientSpread, GradientStop, ImageSampling, PathElement, PositionedGlyph, RectF64,
    SceneReplay, SceneReplaySummary, StrokeCap, StrokeJoin, StrokeStyle, Transform2d,
    VariationSetting, VideoPlaneFormat, validate_draw_ops,
};
use crate::error::ValidationError;
use crate::{
    MAX_DASH_PATTERN_LEN, MAX_DRAW_OPS_PER_FRAME, MAX_GLYPHS_PER_RUN, MAX_GRADIENT_STOPS,
    MAX_PATH_ELEMENTS_PER_OP, MAX_VARIATIONS_PER_RUN,
};

const OP_SAVE: u8 = 0;
const OP_RESTORE: u8 = 1;
const OP_CONCAT_TRANSFORM: u8 = 2;
const OP_CLIP_RECT: u8 = 3;
const OP_CLIP_ROUNDED_RECT: u8 = 4;
const OP_CLIP_PATH: u8 = 5;
const OP_SET_FILL_COLOR: u8 = 6;
const OP_SET_STROKE_COLOR: u8 = 7;
const OP_SET_STROKE_STYLE: u8 = 8;
const OP_SET_ALPHA: u8 = 9;
const OP_SET_COMPOSITE_MODE: u8 = 10;
const OP_SET_DROP_SHADOW: u8 = 11;
const OP_CLEAR_DROP_SHADOW: u8 = 12;
const OP_BEGIN_TRANSPARENCY_LAYER: u8 = 13;
const OP_END_TRANSPARENCY_LAYER: u8 = 14;
const OP_FILL_RECT: u8 = 15;
const OP_FILL_ROUNDED_RECT: u8 = 16;
const OP_FILL_PATH: u8 = 17;
const OP_STROKE_PATH: u8 = 18;
const OP_DRAW_GLYPHS: u8 = 19;
const OP_DRAW_IMAGE: u8 = 20;
const OP_DRAW_VIDEO_PLANE: u8 = 21;
const OP_FILL_LINEAR_GRADIENT: u8 = 22;
const OP_FILL_RADIAL_GRADIENT: u8 = 23;

const PATH_MOVE_TO: u8 = 0;
const PATH_LINE_TO: u8 = 1;
const PATH_QUAD_TO: u8 = 2;
const PATH_CUBIC_TO: u8 = 3;
const PATH_CLOSE: u8 = 4;

/// Encodes a slice of [`DrawOp`]s into Monel's compact little-endian binary format.
#[must_use]
pub fn encode_packed_draw_ops(ops: &[DrawOp]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + ops.len().saturating_mul(24));
    let count = u32::try_from(ops.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&count.to_le_bytes());
    for op in ops {
        encode_op(&mut out, op);
    }
    out
}

/// Decodes and validates a compact binary [`DrawOp`] stream produced by
/// Process 2 or [`encode_packed_draw_ops`].
///
/// Enforces strict collection caps, valid enum tags, no truncation, no trailing
/// bytes, and full [`validate_draw_ops`] semantic + graphics-state stack checks.
///
/// # Errors
///
/// Returns [`ValidationError`] if the stream is truncated, contains trailing
/// bytes, has unknown opcodes/enum discriminants, exceeds protocol bounds, or
/// fails [`validate_draw_ops`].
pub fn decode_packed_draw_ops(bytes: &[u8]) -> Result<Vec<DrawOp>, ValidationError> {
    let ops = decode_packed_draw_ops_raw(bytes)?;
    validate_draw_ops(&ops)?;
    Ok(ops)
}

/// Decodes a compact binary [`DrawOp`] stream enforcing binary framing, collection
/// caps, valid enum tags, truncation, and trailing-byte checks without running
/// [`validate_draw_ops`].
///
/// Used internally by [`crate::ProtocolSession`] so `SceneReplay::validate_ops_with_resources`
/// validates every op, stack transition, and resource reference in a single pass.
pub(crate) fn decode_packed_draw_ops_raw(bytes: &[u8]) -> Result<Vec<DrawOp>, ValidationError> {
    let mut cursor = BinaryCursor::new(bytes);
    let op_count = cursor.read_u32("packed_ops.op_count")? as usize;
    if op_count > MAX_DRAW_OPS_PER_FRAME {
        return Err(ValidationError::TooManyDrawOps {
            count: op_count,
            max: MAX_DRAW_OPS_PER_FRAME,
        });
    }
    let mut ops = Vec::with_capacity(op_count.min(cursor.remaining()));
    for _ in 0..op_count {
        ops.push(decode_op(&mut cursor)?);
    }
    if cursor.remaining() != 0 {
        return Err(ValidationError::InvalidValue {
            field: "packed_ops",
            reason: "unexpected trailing bytes after packed draw operations",
        });
    }
    Ok(ops)
}

/// Streams a compact binary [`DrawOp`] payload, invoking `on_op` for each
/// operation while reusing internal scratch vectors across operations to avoid
/// per-operation heap allocations (crucial on 60,000+ op `Canvas2D` frames).
///
/// Enforces binary framing, collection caps, enum tags, truncation, and
/// trailing-byte validation identically to [`decode_packed_draw_ops_raw`].
///
/// # Errors
///
/// Returns [`ValidationError`] if the binary stream is malformed, or the
/// caller's error `E` mapped via `map_validation`.
pub fn for_each_packed_draw_op<E, F, M>(
    bytes: &[u8],
    mut map_validation: M,
    mut on_op: F,
) -> Result<usize, E>
where
    F: FnMut(usize, &DrawOp) -> Result<(), E>,
    M: FnMut(ValidationError) -> E,
{
    let mut cursor = BinaryCursor::new(bytes);
    let op_count = cursor
        .read_u32("packed_ops.op_count")
        .map_err(&mut map_validation)? as usize;
    if op_count > MAX_DRAW_OPS_PER_FRAME {
        return Err(map_validation(ValidationError::TooManyDrawOps {
            count: op_count,
            max: MAX_DRAW_OPS_PER_FRAME,
        }));
    }
    let mut scratch = PackedDecodeScratch::default();
    for index in 0..op_count {
        let mut op =
            decode_op_with_scratch(&mut cursor, &mut scratch).map_err(&mut map_validation)?;
        let res = on_op(index, &op);
        scratch.recycle(&mut op);
        res?;
    }
    if cursor.remaining() != 0 {
        return Err(map_validation(ValidationError::InvalidValue {
            field: "packed_ops",
            reason: "unexpected trailing bytes after packed draw operations",
        }));
    }
    Ok(op_count)
}

/// Validates a compact binary [`DrawOp`] stream in a single streaming pass with
/// zero per-operation heap allocations, enforcing identical bounds, semantic,
/// and graphics-state stack checks to [`decode_packed_draw_ops`].
///
/// # Errors
///
/// Returns [`ValidationError`] on any malformed encoding, exceeded bound,
/// invalid op, or unbalanced stack.
pub fn validate_packed_draw_ops(bytes: &[u8]) -> Result<SceneReplaySummary, ValidationError> {
    validate_packed_draw_ops_internal(bytes, None, None)
}

/// Validates a compact binary [`DrawOp`] stream in a single streaming pass with
/// zero per-operation heap allocations, also verifying that every referenced
/// font and image ID is registered.
///
/// # Errors
///
/// Returns [`ValidationError`] on any malformed encoding, exceeded bound,
/// invalid op, unbalanced stack, or unregistered resource.
pub fn validate_packed_draw_ops_with_resources(
    bytes: &[u8],
    registered_fonts: &BTreeSet<u64>,
    registered_images: &BTreeSet<u64>,
) -> Result<SceneReplaySummary, ValidationError> {
    validate_packed_draw_ops_internal(bytes, Some(registered_fonts), Some(registered_images))
}

fn validate_packed_draw_ops_internal(
    bytes: &[u8],
    registered_fonts: Option<&BTreeSet<u64>>,
    registered_images: Option<&BTreeSet<u64>>,
) -> Result<SceneReplaySummary, ValidationError> {
    let mut replay = SceneReplay::new();
    let _ = for_each_packed_draw_op(
        bytes,
        |err| err,
        |index, op| replay.step(index, op, registered_fonts, registered_images),
    )?;
    replay.finish()
}

#[derive(Default)]
struct PackedDecodeScratch {
    path_elements: Vec<PathElement>,
    dash_pattern: Vec<f64>,
    glyphs: Vec<PositionedGlyph>,
    variations: Vec<VariationSetting>,
    gradient_stops: Vec<GradientStop>,
}

impl PackedDecodeScratch {
    fn recycle(&mut self, op: &mut DrawOp) {
        match op {
            DrawOp::ClipPath { elements, .. }
            | DrawOp::FillPath { elements, .. }
            | DrawOp::StrokePath { elements } => {
                elements.clear();
                self.path_elements = std::mem::take(elements);
            }
            DrawOp::SetStrokeStyle { style } => {
                style.dash_pattern.clear();
                self.dash_pattern = std::mem::take(&mut style.dash_pattern);
            }
            DrawOp::DrawGlyphs {
                glyphs, variations, ..
            } => {
                glyphs.clear();
                variations.clear();
                self.glyphs = std::mem::take(glyphs);
                self.variations = std::mem::take(variations);
            }
            DrawOp::FillLinearGradient { stops, .. } | DrawOp::FillRadialGradient { stops, .. } => {
                stops.clear();
                self.gradient_stops = std::mem::take(stops);
            }
            _ => {}
        }
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "single dispatch switch across packed draw opcodes reusing scratch buffers"
)]
fn decode_op_with_scratch(
    cursor: &mut BinaryCursor<'_>,
    scratch: &mut PackedDecodeScratch,
) -> Result<DrawOp, ValidationError> {
    let tag = cursor.read_u8("packed_ops.op_tag")?;
    match tag {
        OP_CLIP_PATH => {
            let fill_rule = decode_fill_rule(cursor.read_u8("clip_path.fill_rule")?)?;
            let mut elements = std::mem::take(&mut scratch.path_elements);
            cursor.read_path_elements_into(&mut elements)?;
            Ok(DrawOp::ClipPath {
                fill_rule,
                elements,
            })
        }
        OP_FILL_PATH => {
            let fill_rule = decode_fill_rule(cursor.read_u8("fill_path.fill_rule")?)?;
            let mut elements = std::mem::take(&mut scratch.path_elements);
            cursor.read_path_elements_into(&mut elements)?;
            Ok(DrawOp::FillPath {
                fill_rule,
                elements,
            })
        }
        OP_STROKE_PATH => {
            let mut elements = std::mem::take(&mut scratch.path_elements);
            cursor.read_path_elements_into(&mut elements)?;
            Ok(DrawOp::StrokePath { elements })
        }
        OP_SET_STROKE_STYLE => {
            let width = f64::from(cursor.read_f32("stroke.width")?);
            let cap = decode_stroke_cap(cursor.read_u8("stroke.cap")?)?;
            let join = decode_stroke_join(cursor.read_u8("stroke.join")?)?;
            let miter_limit = f64::from(cursor.read_f32("stroke.miter_limit")?);
            let dash_offset = f64::from(cursor.read_f32("stroke.dash_offset")?);
            let dash_count = cursor.read_u32("stroke.dash_pattern")? as usize;
            if dash_count > MAX_DASH_PATTERN_LEN {
                return Err(ValidationError::LengthExceeded {
                    field: "stroke.dash_pattern",
                    len: dash_count,
                    max: MAX_DASH_PATTERN_LEN,
                });
            }
            let mut dash_pattern = std::mem::take(&mut scratch.dash_pattern);
            dash_pattern.clear();
            dash_pattern.reserve(dash_count.min(cursor.remaining() / 4));
            for _ in 0..dash_count {
                dash_pattern.push(f64::from(cursor.read_f32("stroke.dash_pattern")?));
            }
            Ok(DrawOp::SetStrokeStyle {
                style: StrokeStyle {
                    width,
                    cap,
                    join,
                    miter_limit,
                    dash_pattern,
                    dash_offset,
                },
            })
        }
        OP_DRAW_GLYPHS => decode_draw_glyphs_with_scratch(cursor, scratch),
        OP_FILL_LINEAR_GRADIENT => {
            let rect = cursor.read_rect("linear_gradient.rect")?;
            let start_x = cursor.read_f64("linear_gradient.start_x")?;
            let start_y = cursor.read_f64("linear_gradient.start_y")?;
            let end_x = cursor.read_f64("linear_gradient.end_x")?;
            let end_y = cursor.read_f64("linear_gradient.end_y")?;
            let spread = decode_gradient_spread(cursor.read_u8("linear_gradient.spread")?)?;
            let mut stops = std::mem::take(&mut scratch.gradient_stops);
            cursor.read_gradient_stops_into(&mut stops)?;
            Ok(DrawOp::FillLinearGradient {
                rect,
                start_x,
                start_y,
                end_x,
                end_y,
                spread,
                stops,
            })
        }
        OP_FILL_RADIAL_GRADIENT => {
            let rect = cursor.read_rect("radial_gradient.rect")?;
            let start_x = cursor.read_f64("radial_gradient.start_x")?;
            let start_y = cursor.read_f64("radial_gradient.start_y")?;
            let start_radius = cursor.read_f32("radial_gradient.start_radius")?;
            let end_x = cursor.read_f64("radial_gradient.end_x")?;
            let end_y = cursor.read_f64("radial_gradient.end_y")?;
            let end_radius = cursor.read_f32("radial_gradient.end_radius")?;
            let aspect_ratio = cursor.read_f32("radial_gradient.aspect_ratio")?;
            let spread = decode_gradient_spread(cursor.read_u8("radial_gradient.spread")?)?;
            let mut stops = std::mem::take(&mut scratch.gradient_stops);
            cursor.read_gradient_stops_into(&mut stops)?;
            Ok(DrawOp::FillRadialGradient {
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
            })
        }
        OP_SAVE..=OP_END_TRANSPARENCY_LAYER => decode_state_op(cursor, tag),
        OP_FILL_RECT..=OP_FILL_RADIAL_GRADIENT => decode_primitive_op(cursor, tag),
        _ => Err(ValidationError::InvalidValue {
            field: "packed_ops.op_tag",
            reason: "unknown packed DrawOp opcode tag",
        }),
    }
}

fn decode_draw_glyphs_with_scratch(
    cursor: &mut BinaryCursor<'_>,
    scratch: &mut PackedDecodeScratch,
) -> Result<DrawOp, ValidationError> {
    let font_id = cursor.read_u64("draw_glyphs.font_id")?;
    let font_size = cursor.read_f32("draw_glyphs.font_size")?;
    let synthetic_oblique_skew = cursor.read_f32("draw_glyphs.synthetic_oblique_skew")?;
    let synthetic_bold_px = cursor.read_f32("draw_glyphs.synthetic_bold_px")?;

    let glyph_count = cursor.read_u32("draw_glyphs.glyphs")? as usize;
    if glyph_count > MAX_GLYPHS_PER_RUN {
        return Err(ValidationError::LengthExceeded {
            field: "draw_glyphs.glyphs",
            len: glyph_count,
            max: MAX_GLYPHS_PER_RUN,
        });
    }
    let mut glyphs = std::mem::take(&mut scratch.glyphs);
    glyphs.clear();
    glyphs.reserve(glyph_count.min(cursor.remaining() / 12));
    for _ in 0..glyph_count {
        glyphs.push(PositionedGlyph {
            glyph_id: cursor.read_u32("glyph.glyph_id")?,
            x: cursor.read_f32("glyph.x")?,
            y: cursor.read_f32("glyph.y")?,
        });
    }

    let var_count = cursor.read_u32("draw_glyphs.variations")? as usize;
    if var_count > MAX_VARIATIONS_PER_RUN {
        return Err(ValidationError::LengthExceeded {
            field: "draw_glyphs.variations",
            len: var_count,
            max: MAX_VARIATIONS_PER_RUN,
        });
    }
    let mut variations = std::mem::take(&mut scratch.variations);
    variations.clear();
    variations.reserve(var_count.min(cursor.remaining() / 8));
    for _ in 0..var_count {
        variations.push(VariationSetting {
            tag: cursor.read_u32("variation.tag")?,
            value: cursor.read_f32("variation.value")?,
        });
    }

    Ok(DrawOp::DrawGlyphs {
        font_id,
        font_size,
        glyphs,
        variations,
        synthetic_oblique_skew,
        synthetic_bold_px,
    })
}

// ============================================================================
// Binary Encoder Helpers
// ============================================================================

fn encode_op(out: &mut Vec<u8>, op: &DrawOp) {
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
        | DrawOp::EndTransparencyLayer => encode_state_op(out, op),
        DrawOp::FillRect { .. }
        | DrawOp::FillRoundedRect { .. }
        | DrawOp::FillPath { .. }
        | DrawOp::StrokePath { .. }
        | DrawOp::DrawGlyphs { .. }
        | DrawOp::DrawImage { .. }
        | DrawOp::DrawVideoPlane { .. } => encode_primitive_op(out, op),
        DrawOp::FillLinearGradient { .. } | DrawOp::FillRadialGradient { .. } => {
            encode_gradient_op(out, op);
        }
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "packed wire format stores StrokeStyle scalar fields as f32 per protocol spec"
)]
fn encode_state_op(out: &mut Vec<u8>, op: &DrawOp) {
    match op {
        DrawOp::Save => out.push(OP_SAVE),
        DrawOp::Restore => out.push(OP_RESTORE),
        DrawOp::ConcatTransform { transform } => {
            out.push(OP_CONCAT_TRANSFORM);
            write_f64(out, transform.a);
            write_f64(out, transform.b);
            write_f64(out, transform.c);
            write_f64(out, transform.d);
            write_f64(out, transform.e);
            write_f64(out, transform.f);
        }
        DrawOp::ClipRect { rect } => {
            out.push(OP_CLIP_RECT);
            write_rect(out, *rect);
        }
        DrawOp::ClipRoundedRect { rect, radii } => {
            out.push(OP_CLIP_ROUNDED_RECT);
            write_rect(out, *rect);
            write_radii(out, *radii);
        }
        DrawOp::ClipPath {
            elements,
            fill_rule,
        } => {
            out.push(OP_CLIP_PATH);
            out.push(encode_fill_rule(*fill_rule));
            write_path_elements(out, elements);
        }
        DrawOp::SetFillColor { color } => {
            out.push(OP_SET_FILL_COLOR);
            write_color(out, *color);
        }
        DrawOp::SetStrokeColor { color } => {
            out.push(OP_SET_STROKE_COLOR);
            write_color(out, *color);
        }
        DrawOp::SetStrokeStyle { style } => {
            out.push(OP_SET_STROKE_STYLE);
            write_f32(out, style.width as f32);
            out.push(encode_stroke_cap(style.cap));
            out.push(encode_stroke_join(style.join));
            write_f32(out, style.miter_limit as f32);
            write_f32(out, style.dash_offset as f32);
            let count = u32::try_from(style.dash_pattern.len()).unwrap_or(u32::MAX);
            write_u32(out, count);
            for &dash in &style.dash_pattern {
                write_f32(out, dash as f32);
            }
        }
        DrawOp::SetAlpha { alpha } => {
            out.push(OP_SET_ALPHA);
            write_f32(out, *alpha);
        }
        DrawOp::SetCompositeMode {
            operator,
            blend_mode,
        } => {
            out.push(OP_SET_COMPOSITE_MODE);
            out.push(operator.to_webcore());
            out.push(encode_blend_mode(*blend_mode));
        }
        DrawOp::SetDropShadow {
            offset_x,
            offset_y,
            blur_radius,
            color,
            opacity,
        } => {
            out.push(OP_SET_DROP_SHADOW);
            write_f64(out, *offset_x);
            write_f64(out, *offset_y);
            write_f64(out, *blur_radius);
            write_color(out, *color);
            write_f32(out, *opacity);
        }
        DrawOp::ClearDropShadow => out.push(OP_CLEAR_DROP_SHADOW),
        DrawOp::BeginTransparencyLayer {
            opacity,
            composite_operator,
            blend_mode,
            blur_sigma,
        } => {
            out.push(OP_BEGIN_TRANSPARENCY_LAYER);
            write_f32(out, *opacity);
            out.push(composite_operator.to_webcore());
            out.push(encode_blend_mode(*blend_mode));
            if let Some(sigma) = blur_sigma {
                out.push(1);
                write_f32(out, *sigma);
            } else {
                out.push(0);
            }
        }
        DrawOp::EndTransparencyLayer => out.push(OP_END_TRANSPARENCY_LAYER),
        _ => unreachable!("encode_state_op only called for state/clip/layer ops"),
    }
}

fn encode_primitive_op(out: &mut Vec<u8>, op: &DrawOp) {
    match op {
        DrawOp::FillRect { rect } => {
            out.push(OP_FILL_RECT);
            write_rect(out, *rect);
        }
        DrawOp::FillRoundedRect { rect, radii } => {
            out.push(OP_FILL_ROUNDED_RECT);
            write_rect(out, *rect);
            write_radii(out, *radii);
        }
        DrawOp::FillPath {
            elements,
            fill_rule,
        } => {
            out.push(OP_FILL_PATH);
            out.push(encode_fill_rule(*fill_rule));
            write_path_elements(out, elements);
        }
        DrawOp::StrokePath { elements } => {
            out.push(OP_STROKE_PATH);
            write_path_elements(out, elements);
        }
        DrawOp::DrawGlyphs {
            font_id,
            font_size,
            glyphs,
            variations,
            synthetic_oblique_skew,
            synthetic_bold_px,
        } => {
            out.push(OP_DRAW_GLYPHS);
            write_u64(out, *font_id);
            write_f32(out, *font_size);
            write_f32(out, *synthetic_oblique_skew);
            write_f32(out, *synthetic_bold_px);
            write_u32(out, u32::try_from(glyphs.len()).unwrap_or(u32::MAX));
            for glyph in glyphs {
                write_u32(out, glyph.glyph_id);
                write_f32(out, glyph.x);
                write_f32(out, glyph.y);
            }
            write_u32(out, u32::try_from(variations.len()).unwrap_or(u32::MAX));
            for var in variations {
                write_u32(out, var.tag);
                write_f32(out, var.value);
            }
        }
        DrawOp::DrawImage {
            image_id,
            src_rect,
            dst_rect,
            sampling,
            opacity,
        } => {
            out.push(OP_DRAW_IMAGE);
            write_u64(out, *image_id);
            write_rect(out, *src_rect);
            write_rect(out, *dst_rect);
            out.push(encode_image_sampling(*sampling));
            write_f32(out, *opacity);
        }
        DrawOp::DrawVideoPlane {
            lease_id,
            width,
            height,
            format,
            src_rect,
            dst_rect,
            opacity,
        } => {
            out.push(OP_DRAW_VIDEO_PLANE);
            write_u64(out, *lease_id);
            write_u32(out, *width);
            write_u32(out, *height);
            out.push(encode_video_plane_format(*format));
            write_rect(out, *src_rect);
            write_rect(out, *dst_rect);
            write_f32(out, *opacity);
        }
        _ => unreachable!("encode_primitive_op only called for primitive/media ops"),
    }
}

fn encode_gradient_op(out: &mut Vec<u8>, op: &DrawOp) {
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
            out.push(OP_FILL_LINEAR_GRADIENT);
            write_rect(out, *rect);
            write_f64(out, *start_x);
            write_f64(out, *start_y);
            write_f64(out, *end_x);
            write_f64(out, *end_y);
            out.push(encode_gradient_spread(*spread));
            write_gradient_stops(out, stops);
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
            out.push(OP_FILL_RADIAL_GRADIENT);
            write_rect(out, *rect);
            write_f64(out, *start_x);
            write_f64(out, *start_y);
            write_f32(out, *start_radius);
            write_f64(out, *end_x);
            write_f64(out, *end_y);
            write_f32(out, *end_radius);
            write_f32(out, *aspect_ratio);
            out.push(encode_gradient_spread(*spread));
            write_gradient_stops(out, stops);
        }
        _ => unreachable!("encode_gradient_op only called for gradient ops"),
    }
}

fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_rect(out: &mut Vec<u8>, rect: RectF64) {
    write_f64(out, rect.x);
    write_f64(out, rect.y);
    write_f64(out, rect.width);
    write_f64(out, rect.height);
}

fn write_radii(out: &mut Vec<u8>, radii: CornerRadii) {
    write_f64(out, radii.top_left);
    write_f64(out, radii.top_right);
    write_f64(out, radii.bottom_right);
    write_f64(out, radii.bottom_left);
}

fn write_color(out: &mut Vec<u8>, color: ColorF32) {
    write_f32(out, color.r);
    write_f32(out, color.g);
    write_f32(out, color.b);
    write_f32(out, color.a);
    out.push(encode_color_space(color.space));
}

fn write_path_elements(out: &mut Vec<u8>, elements: &[PathElement]) {
    write_u32(out, u32::try_from(elements.len()).unwrap_or(u32::MAX));
    for el in elements {
        match *el {
            PathElement::MoveTo { x, y } => {
                out.push(PATH_MOVE_TO);
                write_f64(out, x);
                write_f64(out, y);
            }
            PathElement::LineTo { x, y } => {
                out.push(PATH_LINE_TO);
                write_f64(out, x);
                write_f64(out, y);
            }
            PathElement::QuadTo { cx, cy, x, y } => {
                out.push(PATH_QUAD_TO);
                write_f64(out, cx);
                write_f64(out, cy);
                write_f64(out, x);
                write_f64(out, y);
            }
            PathElement::CubicTo {
                c1x,
                c1y,
                c2x,
                c2y,
                x,
                y,
            } => {
                out.push(PATH_CUBIC_TO);
                write_f64(out, c1x);
                write_f64(out, c1y);
                write_f64(out, c2x);
                write_f64(out, c2y);
                write_f64(out, x);
                write_f64(out, y);
            }
            PathElement::Close => out.push(PATH_CLOSE),
        }
    }
}

fn write_gradient_stops(out: &mut Vec<u8>, stops: &[GradientStop]) {
    write_u32(out, u32::try_from(stops.len()).unwrap_or(u32::MAX));
    for stop in stops {
        write_f32(out, stop.offset);
        write_color(out, stop.color);
    }
}

// ============================================================================
// Binary Decoder Helpers
// ============================================================================

struct BinaryCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> BinaryCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.offset)
    }

    fn read_exact<const N: usize>(
        &mut self,
        field: &'static str,
    ) -> Result<[u8; N], ValidationError> {
        let end = self
            .offset
            .checked_add(N)
            .ok_or(ValidationError::InvalidValue {
                field,
                reason: "packed_ops cursor overflow",
            })?;
        let slice = self
            .bytes
            .get(self.offset..end)
            .ok_or(ValidationError::InvalidValue {
                field,
                reason: "truncated packed_ops binary buffer",
            })?;
        self.offset = end;
        let mut out = [0_u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    fn read_u8(&mut self, field: &'static str) -> Result<u8, ValidationError> {
        Ok(self.read_exact::<1>(field)?[0])
    }

    fn read_u32(&mut self, field: &'static str) -> Result<u32, ValidationError> {
        Ok(u32::from_le_bytes(self.read_exact::<4>(field)?))
    }

    fn read_u64(&mut self, field: &'static str) -> Result<u64, ValidationError> {
        Ok(u64::from_le_bytes(self.read_exact::<8>(field)?))
    }

    fn read_f32(&mut self, field: &'static str) -> Result<f32, ValidationError> {
        Ok(f32::from_le_bytes(self.read_exact::<4>(field)?))
    }

    fn read_f64(&mut self, field: &'static str) -> Result<f64, ValidationError> {
        Ok(f64::from_le_bytes(self.read_exact::<8>(field)?))
    }

    fn read_rect(&mut self, field: &'static str) -> Result<RectF64, ValidationError> {
        Ok(RectF64 {
            x: self.read_f64(field)?,
            y: self.read_f64(field)?,
            width: self.read_f64(field)?,
            height: self.read_f64(field)?,
        })
    }

    fn read_radii(&mut self, field: &'static str) -> Result<CornerRadii, ValidationError> {
        Ok(CornerRadii {
            top_left: self.read_f64(field)?,
            top_right: self.read_f64(field)?,
            bottom_right: self.read_f64(field)?,
            bottom_left: self.read_f64(field)?,
        })
    }

    fn read_color(&mut self, field: &'static str) -> Result<ColorF32, ValidationError> {
        let r = self.read_f32(field)?;
        let g = self.read_f32(field)?;
        let b = self.read_f32(field)?;
        let a = self.read_f32(field)?;
        let space = decode_color_space(self.read_u8(field)?)?;
        Ok(ColorF32 { r, g, b, a, space })
    }

    fn read_path_elements(&mut self) -> Result<Vec<PathElement>, ValidationError> {
        let mut elements = Vec::new();
        self.read_path_elements_into(&mut elements)?;
        Ok(elements)
    }

    fn read_path_elements_into(
        &mut self,
        elements: &mut Vec<PathElement>,
    ) -> Result<(), ValidationError> {
        let count = self.read_u32("path.elements")? as usize;
        if count > MAX_PATH_ELEMENTS_PER_OP {
            return Err(ValidationError::LengthExceeded {
                field: "path.elements",
                len: count,
                max: MAX_PATH_ELEMENTS_PER_OP,
            });
        }
        elements.clear();
        elements.reserve(count.min(self.remaining()));
        for _ in 0..count {
            let tag = self.read_u8("path.element.tag")?;
            let el = match tag {
                PATH_MOVE_TO => PathElement::MoveTo {
                    x: self.read_f64("path.move_to.x")?,
                    y: self.read_f64("path.move_to.y")?,
                },
                PATH_LINE_TO => PathElement::LineTo {
                    x: self.read_f64("path.line_to.x")?,
                    y: self.read_f64("path.line_to.y")?,
                },
                PATH_QUAD_TO => PathElement::QuadTo {
                    cx: self.read_f64("path.quad_to.cx")?,
                    cy: self.read_f64("path.quad_to.cy")?,
                    x: self.read_f64("path.quad_to.x")?,
                    y: self.read_f64("path.quad_to.y")?,
                },
                PATH_CUBIC_TO => PathElement::CubicTo {
                    c1x: self.read_f64("path.cubic_to.c1x")?,
                    c1y: self.read_f64("path.cubic_to.c1y")?,
                    c2x: self.read_f64("path.cubic_to.c2x")?,
                    c2y: self.read_f64("path.cubic_to.c2y")?,
                    x: self.read_f64("path.cubic_to.x")?,
                    y: self.read_f64("path.cubic_to.y")?,
                },
                PATH_CLOSE => PathElement::Close,
                _ => {
                    return Err(ValidationError::InvalidValue {
                        field: "path.element.tag",
                        reason: "unknown packed PathElement tag",
                    });
                }
            };
            elements.push(el);
        }
        Ok(())
    }

    fn read_gradient_stops(&mut self) -> Result<Vec<GradientStop>, ValidationError> {
        let mut stops = Vec::new();
        self.read_gradient_stops_into(&mut stops)?;
        Ok(stops)
    }

    fn read_gradient_stops_into(
        &mut self,
        stops: &mut Vec<GradientStop>,
    ) -> Result<(), ValidationError> {
        let count = self.read_u32("gradient.stops")? as usize;
        if count > MAX_GRADIENT_STOPS {
            return Err(ValidationError::LengthExceeded {
                field: "gradient.stops",
                len: count,
                max: MAX_GRADIENT_STOPS,
            });
        }
        stops.clear();
        stops.reserve(count.min(self.remaining() / 21));
        for _ in 0..count {
            let offset = self.read_f32("gradient.stop.offset")?;
            let color = self.read_color("gradient.stop.color")?;
            stops.push(GradientStop { offset, color });
        }
        Ok(())
    }
}

fn decode_op(cursor: &mut BinaryCursor<'_>) -> Result<DrawOp, ValidationError> {
    let tag = cursor.read_u8("packed_ops.op_tag")?;
    match tag {
        OP_SAVE..=OP_END_TRANSPARENCY_LAYER => decode_state_op(cursor, tag),
        OP_FILL_RECT..=OP_FILL_RADIAL_GRADIENT => decode_primitive_op(cursor, tag),
        _ => Err(ValidationError::InvalidValue {
            field: "packed_ops.op_tag",
            reason: "unknown packed DrawOp opcode tag",
        }),
    }
}

fn decode_state_op(cursor: &mut BinaryCursor<'_>, tag: u8) -> Result<DrawOp, ValidationError> {
    match tag {
        OP_SAVE => Ok(DrawOp::Save),
        OP_RESTORE => Ok(DrawOp::Restore),
        OP_CONCAT_TRANSFORM => Ok(DrawOp::ConcatTransform {
            transform: Transform2d {
                a: cursor.read_f64("transform.a")?,
                b: cursor.read_f64("transform.b")?,
                c: cursor.read_f64("transform.c")?,
                d: cursor.read_f64("transform.d")?,
                e: cursor.read_f64("transform.e")?,
                f: cursor.read_f64("transform.f")?,
            },
        }),
        OP_CLIP_RECT => Ok(DrawOp::ClipRect {
            rect: cursor.read_rect("clip_rect")?,
        }),
        OP_CLIP_ROUNDED_RECT => Ok(DrawOp::ClipRoundedRect {
            rect: cursor.read_rect("clip_rounded_rect.rect")?,
            radii: cursor.read_radii("clip_rounded_rect.radii")?,
        }),
        OP_CLIP_PATH => Ok(DrawOp::ClipPath {
            fill_rule: decode_fill_rule(cursor.read_u8("clip_path.fill_rule")?)?,
            elements: cursor.read_path_elements()?,
        }),
        OP_SET_FILL_COLOR => Ok(DrawOp::SetFillColor {
            color: cursor.read_color("set_fill_color")?,
        }),
        OP_SET_STROKE_COLOR => Ok(DrawOp::SetStrokeColor {
            color: cursor.read_color("set_stroke_color")?,
        }),
        OP_SET_STROKE_STYLE => {
            let width = f64::from(cursor.read_f32("stroke.width")?);
            let cap = decode_stroke_cap(cursor.read_u8("stroke.cap")?)?;
            let join = decode_stroke_join(cursor.read_u8("stroke.join")?)?;
            let miter_limit = f64::from(cursor.read_f32("stroke.miter_limit")?);
            let dash_offset = f64::from(cursor.read_f32("stroke.dash_offset")?);
            let dash_count = cursor.read_u32("stroke.dash_pattern")? as usize;
            if dash_count > MAX_DASH_PATTERN_LEN {
                return Err(ValidationError::LengthExceeded {
                    field: "stroke.dash_pattern",
                    len: dash_count,
                    max: MAX_DASH_PATTERN_LEN,
                });
            }
            let mut dash_pattern = Vec::with_capacity(dash_count.min(cursor.remaining() / 4));
            for _ in 0..dash_count {
                dash_pattern.push(f64::from(cursor.read_f32("stroke.dash_pattern")?));
            }
            Ok(DrawOp::SetStrokeStyle {
                style: StrokeStyle {
                    width,
                    cap,
                    join,
                    miter_limit,
                    dash_pattern,
                    dash_offset,
                },
            })
        }
        OP_SET_ALPHA => Ok(DrawOp::SetAlpha {
            alpha: cursor.read_f32("set_alpha.alpha")?,
        }),
        OP_SET_COMPOSITE_MODE => Ok(DrawOp::SetCompositeMode {
            operator: decode_composite_operator(cursor.read_u8("composite.operator")?)?,
            blend_mode: decode_blend_mode(cursor.read_u8("composite.blend_mode")?)?,
        }),
        OP_SET_DROP_SHADOW => Ok(DrawOp::SetDropShadow {
            offset_x: cursor.read_f64("drop_shadow.offset_x")?,
            offset_y: cursor.read_f64("drop_shadow.offset_y")?,
            blur_radius: cursor.read_f64("drop_shadow.blur_radius")?,
            color: cursor.read_color("drop_shadow.color")?,
            opacity: cursor.read_f32("drop_shadow.opacity")?,
        }),
        OP_CLEAR_DROP_SHADOW => Ok(DrawOp::ClearDropShadow),
        OP_BEGIN_TRANSPARENCY_LAYER => {
            let opacity = cursor.read_f32("layer.opacity")?;
            let composite_operator = decode_composite_operator(cursor.read_u8("layer.operator")?)?;
            let blend_mode = decode_blend_mode(cursor.read_u8("layer.blend_mode")?)?;
            let has_blur = cursor.read_u8("layer.has_blur")?;
            let blur_sigma = match has_blur {
                0 => None,
                1 => Some(cursor.read_f32("layer.blur_sigma")?),
                _ => {
                    return Err(ValidationError::InvalidValue {
                        field: "layer.has_blur",
                        reason: "has_blur flag must be 0 or 1",
                    });
                }
            };
            Ok(DrawOp::BeginTransparencyLayer {
                opacity,
                composite_operator,
                blend_mode,
                blur_sigma,
            })
        }
        OP_END_TRANSPARENCY_LAYER => Ok(DrawOp::EndTransparencyLayer),
        _ => unreachable!("decode_state_op only called for state/clip/layer tags"),
    }
}

fn decode_primitive_op(cursor: &mut BinaryCursor<'_>, tag: u8) -> Result<DrawOp, ValidationError> {
    match tag {
        OP_FILL_RECT => Ok(DrawOp::FillRect {
            rect: cursor.read_rect("fill_rect")?,
        }),
        OP_FILL_ROUNDED_RECT => Ok(DrawOp::FillRoundedRect {
            rect: cursor.read_rect("fill_rounded_rect.rect")?,
            radii: cursor.read_radii("fill_rounded_rect.radii")?,
        }),
        OP_FILL_PATH => Ok(DrawOp::FillPath {
            fill_rule: decode_fill_rule(cursor.read_u8("fill_path.fill_rule")?)?,
            elements: cursor.read_path_elements()?,
        }),
        OP_STROKE_PATH => Ok(DrawOp::StrokePath {
            elements: cursor.read_path_elements()?,
        }),
        OP_DRAW_GLYPHS => decode_draw_glyphs(cursor),
        OP_DRAW_IMAGE => Ok(DrawOp::DrawImage {
            image_id: cursor.read_u64("draw_image.image_id")?,
            src_rect: cursor.read_rect("draw_image.src_rect")?,
            dst_rect: cursor.read_rect("draw_image.dst_rect")?,
            sampling: decode_image_sampling(cursor.read_u8("draw_image.sampling")?)?,
            opacity: cursor.read_f32("draw_image.opacity")?,
        }),
        OP_DRAW_VIDEO_PLANE => Ok(DrawOp::DrawVideoPlane {
            lease_id: cursor.read_u64("draw_video_plane.lease_id")?,
            width: cursor.read_u32("draw_video_plane.width")?,
            height: cursor.read_u32("draw_video_plane.height")?,
            format: decode_video_plane_format(cursor.read_u8("draw_video_plane.format")?)?,
            src_rect: cursor.read_rect("draw_video_plane.src_rect")?,
            dst_rect: cursor.read_rect("draw_video_plane.dst_rect")?,
            opacity: cursor.read_f32("draw_video_plane.opacity")?,
        }),
        OP_FILL_LINEAR_GRADIENT => Ok(DrawOp::FillLinearGradient {
            rect: cursor.read_rect("linear_gradient.rect")?,
            start_x: cursor.read_f64("linear_gradient.start_x")?,
            start_y: cursor.read_f64("linear_gradient.start_y")?,
            end_x: cursor.read_f64("linear_gradient.end_x")?,
            end_y: cursor.read_f64("linear_gradient.end_y")?,
            spread: decode_gradient_spread(cursor.read_u8("linear_gradient.spread")?)?,
            stops: cursor.read_gradient_stops()?,
        }),
        OP_FILL_RADIAL_GRADIENT => Ok(DrawOp::FillRadialGradient {
            rect: cursor.read_rect("radial_gradient.rect")?,
            start_x: cursor.read_f64("radial_gradient.start_x")?,
            start_y: cursor.read_f64("radial_gradient.start_y")?,
            start_radius: cursor.read_f32("radial_gradient.start_radius")?,
            end_x: cursor.read_f64("radial_gradient.end_x")?,
            end_y: cursor.read_f64("radial_gradient.end_y")?,
            end_radius: cursor.read_f32("radial_gradient.end_radius")?,
            aspect_ratio: cursor.read_f32("radial_gradient.aspect_ratio")?,
            spread: decode_gradient_spread(cursor.read_u8("radial_gradient.spread")?)?,
            stops: cursor.read_gradient_stops()?,
        }),
        _ => unreachable!("decode_primitive_op only called for primitive/gradient tags"),
    }
}

fn decode_draw_glyphs(cursor: &mut BinaryCursor<'_>) -> Result<DrawOp, ValidationError> {
    let font_id = cursor.read_u64("draw_glyphs.font_id")?;
    let font_size = cursor.read_f32("draw_glyphs.font_size")?;
    let synthetic_oblique_skew = cursor.read_f32("draw_glyphs.synthetic_oblique_skew")?;
    let synthetic_bold_px = cursor.read_f32("draw_glyphs.synthetic_bold_px")?;

    let glyph_count = cursor.read_u32("draw_glyphs.glyphs")? as usize;
    if glyph_count > MAX_GLYPHS_PER_RUN {
        return Err(ValidationError::LengthExceeded {
            field: "draw_glyphs.glyphs",
            len: glyph_count,
            max: MAX_GLYPHS_PER_RUN,
        });
    }
    let mut glyphs = Vec::with_capacity(glyph_count.min(cursor.remaining() / 12));
    for _ in 0..glyph_count {
        glyphs.push(PositionedGlyph {
            glyph_id: cursor.read_u32("glyph.glyph_id")?,
            x: cursor.read_f32("glyph.x")?,
            y: cursor.read_f32("glyph.y")?,
        });
    }

    let var_count = cursor.read_u32("draw_glyphs.variations")? as usize;
    if var_count > MAX_VARIATIONS_PER_RUN {
        return Err(ValidationError::LengthExceeded {
            field: "draw_glyphs.variations",
            len: var_count,
            max: MAX_VARIATIONS_PER_RUN,
        });
    }
    let mut variations = Vec::with_capacity(var_count.min(cursor.remaining() / 8));
    for _ in 0..var_count {
        variations.push(VariationSetting {
            tag: cursor.read_u32("variation.tag")?,
            value: cursor.read_f32("variation.value")?,
        });
    }

    Ok(DrawOp::DrawGlyphs {
        font_id,
        font_size,
        glyphs,
        variations,
        synthetic_oblique_skew,
        synthetic_bold_px,
    })
}

// ============================================================================
// Enum Discriminant Codecs (Locked 1-to-1 with C++ IpcProtocol.cpp)
// ============================================================================

const fn encode_color_space(space: ColorSpace) -> u8 {
    match space {
        ColorSpace::Srgb => 0,
        ColorSpace::LinearSrgb => 1,
        ColorSpace::DisplayP3 => 2,
        ColorSpace::LinearDisplayP3 => 3,
        ColorSpace::Rec2020 => 4,
        ColorSpace::ExtendedSrgb => 5,
        ColorSpace::ExtendedLinearSrgb => 6,
    }
}

const fn decode_color_space(raw: u8) -> Result<ColorSpace, ValidationError> {
    match raw {
        0 => Ok(ColorSpace::Srgb),
        1 => Ok(ColorSpace::LinearSrgb),
        2 => Ok(ColorSpace::DisplayP3),
        3 => Ok(ColorSpace::LinearDisplayP3),
        4 => Ok(ColorSpace::Rec2020),
        5 => Ok(ColorSpace::ExtendedSrgb),
        6 => Ok(ColorSpace::ExtendedLinearSrgb),
        _ => Err(ValidationError::InvalidValue {
            field: "color.space",
            reason: "unknown packed ColorSpace discriminant",
        }),
    }
}

const fn decode_composite_operator(raw: u8) -> Result<CompositeOperator, ValidationError> {
    match CompositeOperator::from_webcore(raw) {
        Some(op) => Ok(op),
        None => Err(ValidationError::InvalidValue {
            field: "composite.operator",
            reason: "unknown packed CompositeOperator discriminant",
        }),
    }
}

const fn encode_blend_mode(mode: BlendMode) -> u8 {
    match mode {
        BlendMode::Normal => 0,
        BlendMode::Multiply => 1,
        BlendMode::Screen => 2,
        BlendMode::Darken => 3,
        BlendMode::Lighten => 4,
        BlendMode::Overlay => 5,
        BlendMode::ColorDodge => 6,
        BlendMode::ColorBurn => 7,
        BlendMode::HardLight => 8,
        BlendMode::SoftLight => 9,
        BlendMode::Difference => 10,
        BlendMode::Exclusion => 11,
        BlendMode::Hue => 12,
        BlendMode::Saturation => 13,
        BlendMode::Color => 14,
        BlendMode::Luminosity => 15,
        BlendMode::PlusDarker => 16,
        BlendMode::PlusLighter => 17,
    }
}

const fn decode_blend_mode(raw: u8) -> Result<BlendMode, ValidationError> {
    match raw {
        0 => Ok(BlendMode::Normal),
        1 => Ok(BlendMode::Multiply),
        2 => Ok(BlendMode::Screen),
        3 => Ok(BlendMode::Darken),
        4 => Ok(BlendMode::Lighten),
        5 => Ok(BlendMode::Overlay),
        6 => Ok(BlendMode::ColorDodge),
        7 => Ok(BlendMode::ColorBurn),
        8 => Ok(BlendMode::HardLight),
        9 => Ok(BlendMode::SoftLight),
        10 => Ok(BlendMode::Difference),
        11 => Ok(BlendMode::Exclusion),
        12 => Ok(BlendMode::Hue),
        13 => Ok(BlendMode::Saturation),
        14 => Ok(BlendMode::Color),
        15 => Ok(BlendMode::Luminosity),
        16 => Ok(BlendMode::PlusDarker),
        17 => Ok(BlendMode::PlusLighter),
        _ => Err(ValidationError::InvalidValue {
            field: "composite.blend_mode",
            reason: "unknown packed BlendMode discriminant",
        }),
    }
}

const fn encode_fill_rule(rule: FillRule) -> u8 {
    match rule {
        FillRule::NonZero => 0,
        FillRule::EvenOdd => 1,
    }
}

const fn decode_fill_rule(raw: u8) -> Result<FillRule, ValidationError> {
    match raw {
        0 => Ok(FillRule::NonZero),
        1 => Ok(FillRule::EvenOdd),
        _ => Err(ValidationError::InvalidValue {
            field: "path.fill_rule",
            reason: "unknown packed FillRule discriminant",
        }),
    }
}

const fn encode_stroke_cap(cap: StrokeCap) -> u8 {
    match cap {
        StrokeCap::Butt => 0,
        StrokeCap::Round => 1,
        StrokeCap::Square => 2,
    }
}

const fn decode_stroke_cap(raw: u8) -> Result<StrokeCap, ValidationError> {
    match raw {
        0 => Ok(StrokeCap::Butt),
        1 => Ok(StrokeCap::Round),
        2 => Ok(StrokeCap::Square),
        _ => Err(ValidationError::InvalidValue {
            field: "stroke.cap",
            reason: "unknown packed StrokeCap discriminant",
        }),
    }
}

const fn encode_stroke_join(join: StrokeJoin) -> u8 {
    match join {
        StrokeJoin::Miter => 0,
        StrokeJoin::Round => 1,
        StrokeJoin::Bevel => 2,
    }
}

const fn decode_stroke_join(raw: u8) -> Result<StrokeJoin, ValidationError> {
    match raw {
        0 => Ok(StrokeJoin::Miter),
        1 => Ok(StrokeJoin::Round),
        2 => Ok(StrokeJoin::Bevel),
        _ => Err(ValidationError::InvalidValue {
            field: "stroke.join",
            reason: "unknown packed StrokeJoin discriminant",
        }),
    }
}

const fn encode_image_sampling(sampling: ImageSampling) -> u8 {
    match sampling {
        ImageSampling::Nearest => 0,
        ImageSampling::Linear => 1,
        ImageSampling::Cubic => 2,
    }
}

const fn decode_image_sampling(raw: u8) -> Result<ImageSampling, ValidationError> {
    match raw {
        0 => Ok(ImageSampling::Nearest),
        1 => Ok(ImageSampling::Linear),
        2 => Ok(ImageSampling::Cubic),
        _ => Err(ValidationError::InvalidValue {
            field: "draw_image.sampling",
            reason: "unknown packed ImageSampling discriminant",
        }),
    }
}

const fn encode_video_plane_format(format: VideoPlaneFormat) -> u8 {
    match format {
        VideoPlaneFormat::Nv12 => 0,
        VideoPlaneFormat::I420 => 1,
        VideoPlaneFormat::P010 => 2,
        VideoPlaneFormat::Rgba8 => 3,
        VideoPlaneFormat::Bgra8 => 4,
    }
}

const fn decode_video_plane_format(raw: u8) -> Result<VideoPlaneFormat, ValidationError> {
    match raw {
        0 => Ok(VideoPlaneFormat::Nv12),
        1 => Ok(VideoPlaneFormat::I420),
        2 => Ok(VideoPlaneFormat::P010),
        3 => Ok(VideoPlaneFormat::Rgba8),
        4 => Ok(VideoPlaneFormat::Bgra8),
        _ => Err(ValidationError::InvalidValue {
            field: "draw_video_plane.format",
            reason: "unknown packed VideoPlaneFormat discriminant",
        }),
    }
}

const fn encode_gradient_spread(spread: GradientSpread) -> u8 {
    match spread {
        GradientSpread::Pad => 0,
        GradientSpread::Reflect => 1,
        GradientSpread::Repeat => 2,
    }
}

const fn decode_gradient_spread(raw: u8) -> Result<GradientSpread, ValidationError> {
    match raw {
        0 => Ok(GradientSpread::Pad),
        1 => Ok(GradientSpread::Reflect),
        2 => Ok(GradientSpread::Repeat),
        _ => Err(ValidationError::InvalidValue {
            field: "gradient.spread",
            reason: "unknown packed GradientSpread discriminant",
        }),
    }
}
