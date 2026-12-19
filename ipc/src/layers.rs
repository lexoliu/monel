//! Retained compositing layer tree wire types, bounds validation, and
//! acyclicity/ownership enforcement for [`crate::EngineToHost::CommitLayerTree`].

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::draw::{
    BlendMode, CornerRadii, ImageSampling, RectF64, Transform2d, check_finite_f64, check_unit_f32,
};
use crate::error::ValidationError;
use crate::{
    MAX_ANIMATIONS_PER_LAYER, MAX_DRAW_OPS_PER_FRAME, MAX_KEYFRAMES_PER_ANIMATION,
    MAX_LAYER_BLUR_SIGMA, MAX_LAYER_CHILDREN, MAX_LAYER_MUTATIONS_PER_COMMIT, MAX_LAYERS_PER_PAGE,
    MAX_MESSAGE_BYTES, MAX_VIEWPORT_DIM,
};

/// Easing curve between consecutive keyframes of a compositor-accelerated animation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum LayerTimingFunction {
    /// Linear interpolation (`t -> t`).
    Linear,
    /// CSS `cubic-bezier(x1, y1, x2, y2)` with `x1, x2 in 0.0..=1.0`.
    CubicBezier {
        /// First control point X (`0.0..=1.0`).
        x1: f64,
        /// First control point Y (finite).
        y1: f64,
        /// Second control point X (`0.0..=1.0`).
        x2: f64,
        /// Second control point Y (finite).
        y2: f64,
    },
}

impl LayerTimingFunction {
    /// Validates finite coordinates and CSS `x1, x2 in 0.0..=1.0`.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] on non-finite or out-of-range control points.
    pub fn validate(&self) -> Result<(), ValidationError> {
        match *self {
            Self::Linear => Ok(()),
            Self::CubicBezier { x1, y1, x2, y2 } => {
                check_finite_f64(x1, "layer.animation.timing.x1")?;
                check_finite_f64(y1, "layer.animation.timing.y1")?;
                check_finite_f64(x2, "layer.animation.timing.x2")?;
                check_finite_f64(y2, "layer.animation.timing.y2")?;
                if !(0.0..=1.0).contains(&x1) || !(0.0..=1.0).contains(&x2) {
                    return Err(ValidationError::InvalidValue {
                        field: "layer.animation.timing",
                        reason: "cubic-bezier x1 and x2 must be in 0.0..=1.0",
                    });
                }
                Ok(())
            }
        }
    }
}

/// Animated property value stored at one keyframe.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum LayerAnimationValue {
    /// Layer opacity in `0.0..=1.0`.
    Opacity {
        /// Target opacity.
        value: f32,
    },
    /// Decomposed 2D transform (`translate(tx, ty) rotate(rotate_rad) scale(sx, sy)`).
    Transform {
        /// Horizontal translation in logical CSS pixels.
        tx: f64,
        /// Vertical translation in logical CSS pixels.
        ty: f64,
        /// Rotation angle in radians.
        rotate_rad: f64,
        /// Horizontal scale factor (finite, non-zero).
        sx: f64,
        /// Vertical scale factor (finite, non-zero).
        sy: f64,
    },
}

impl LayerAnimationValue {
    const fn is_opacity(self) -> bool {
        matches!(self, Self::Opacity { .. })
    }

    /// Validates numeric finiteness and bounds.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] if any channel is non-finite or out of range.
    pub fn validate(&self) -> Result<(), ValidationError> {
        match *self {
            Self::Opacity { value } => check_unit_f32(value, "layer.animation.keyframe.opacity"),
            Self::Transform {
                tx,
                ty,
                rotate_rad,
                sx,
                sy,
            } => {
                check_finite_f64(tx, "layer.animation.keyframe.tx")?;
                check_finite_f64(ty, "layer.animation.keyframe.ty")?;
                check_finite_f64(rotate_rad, "layer.animation.keyframe.rotate_rad")?;
                check_finite_f64(sx, "layer.animation.keyframe.sx")?;
                check_finite_f64(sy, "layer.animation.keyframe.sy")?;
                Ok(())
            }
        }
    }
}

/// Single keyframe in a compositor-accelerated [`LayerAnimation`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LayerAnimationKeyframe {
    /// Normalized offset in `0.0..=1.0`, monotonically non-decreasing.
    pub offset: f64,
    /// Property value at `offset`.
    pub value: LayerAnimationValue,
    /// Timing function easing from this keyframe to the next.
    pub timing: LayerTimingFunction,
}

/// CSS `animation-direction` for a compositor-accelerated [`LayerAnimation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerAnimationDirection {
    /// Plays forwards (`0 -> 1`) on every iteration.
    Normal,
    /// Plays backwards (`1 -> 0`) on every iteration.
    Reverse,
    /// Alternates forwards on even iterations and backwards on odd iterations.
    Alternate,
    /// Alternates backwards on even iterations and forwards on odd iterations.
    AlternateReverse,
}

/// CSS `animation-fill-mode` for a compositor-accelerated [`LayerAnimation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerAnimationFillMode {
    /// Does not apply styles outside the active interval.
    None,
    /// Retains the final keyframe after completion.
    Forwards,
    /// Applies the initial keyframe during negative elapsed delay.
    Backwards,
    /// Applies both `Backwards` and `Forwards`.
    Both,
}

/// Bounded compositor-accelerated CSS `transform` or `opacity` animation executed
/// directly on Process 1's GPU display-link cadence with zero main-thread repaints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerAnimation {
    /// Single-iteration duration in seconds (strictly positive, finite).
    pub duration_s: f64,
    /// Elapsed active time accrued at commit time in seconds (negative during delay).
    pub elapsed_s: f64,
    /// Number of iterations (`> 0.0`, or `-1.0` for infinite).
    pub iteration_count: f64,
    /// Playback direction.
    pub direction: LayerAnimationDirection,
    /// Fill mode outside the active interval.
    pub fill_mode: LayerAnimationFillMode,
    /// Whether the animation is currently paused at `elapsed_s`.
    pub paused: bool,
    /// Sorted keyframes (`2..=MAX_KEYFRAMES_PER_ANIMATION`) of a single value kind.
    pub keyframes: Vec<LayerAnimationKeyframe>,
}

impl LayerAnimation {
    /// Validates duration, elapsed time, iteration count, keyframe ordering, and value bounds.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] on any invalid field or out-of-bounds keyframe list.
    pub fn validate(&self) -> Result<(), ValidationError> {
        check_finite_f64(self.duration_s, "layer.animation.duration_s")?;
        if self.duration_s <= 0.0 {
            return Err(ValidationError::InvalidValue {
                field: "layer.animation.duration_s",
                reason: "animation duration_s must be strictly positive",
            });
        }
        check_finite_f64(self.elapsed_s, "layer.animation.elapsed_s")?;
        check_finite_f64(self.iteration_count, "layer.animation.iteration_count")?;
        let is_infinite = (self.iteration_count + 1.0).abs() <= f64::EPSILON;
        if !is_infinite && self.iteration_count <= 0.0 {
            return Err(ValidationError::InvalidValue {
                field: "layer.animation.iteration_count",
                reason: "iteration_count must be strictly positive or -1.0 for infinite",
            });
        }
        if self.keyframes.len() < 2 {
            return Err(ValidationError::InvalidValue {
                field: "layer.animation.keyframes",
                reason: "animation must contain at least 2 keyframes",
            });
        }
        if self.keyframes.len() > MAX_KEYFRAMES_PER_ANIMATION {
            return Err(ValidationError::LengthExceeded {
                field: "layer.animation.keyframes",
                len: self.keyframes.len(),
                max: MAX_KEYFRAMES_PER_ANIMATION,
            });
        }
        let first_is_opacity = self.keyframes[0].value.is_opacity();
        let mut prev_offset = -1.0_f64;
        for kf in &self.keyframes {
            check_finite_f64(kf.offset, "layer.animation.keyframe.offset")?;
            if !(0.0..=1.0).contains(&kf.offset) || kf.offset < prev_offset {
                return Err(ValidationError::InvalidValue {
                    field: "layer.animation.keyframe.offset",
                    reason: "keyframe offsets must be monotonically non-decreasing in 0.0..=1.0",
                });
            }
            prev_offset = kf.offset;
            if kf.value.is_opacity() != first_is_opacity {
                return Err(ValidationError::InvalidValue {
                    field: "layer.animation.keyframes",
                    reason: "all keyframes in a layer animation must share the same value kind",
                });
            }
            kf.value.validate()?;
            kf.timing.validate()?;
        }
        Ok(())
    }
}

/// Visual and geometric properties of one retained compositing layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerProperties {
    /// Layer bounds in its own coordinate space.
    pub bounds: RectF64,
    /// Normalized anchor point `[ax, ay]` around which `transform` pivots.
    pub anchor_point: [f64; 2],
    /// Local 2D affine transform relative to the layer's parent.
    pub transform: Transform2d,
    /// Scroll offset `[scroll_x, scroll_y]` applied to descendant content.
    pub scroll_offset: [f64; 2],
    /// Layer opacity in `0.0..=1.0`.
    pub opacity: f32,
    /// CSS blend mode applied when compositing this layer into its parent.
    pub blend_mode: BlendMode,
    /// Whether descendant layers and content are clipped to `bounds`.
    pub masks_to_bounds: bool,
    /// Optional rounded-rectangle clip in layer-local coordinates.
    pub rounded_clip: Option<(RectF64, CornerRadii)>,
    /// Optional foreground Gaussian blur sigma (`0.0..=MAX_LAYER_BLUR_SIGMA`).
    pub blur_sigma: Option<f32>,
    /// Optional backdrop Gaussian blur sigma (`0.0..=MAX_LAYER_BLUR_SIGMA`).
    pub backdrop_blur_sigma: Option<f32>,
    /// Stacking order hint among sibling layers.
    pub z_order: i32,
    /// Active compositor-accelerated CSS `transform`/`opacity` animations (`<= MAX_ANIMATIONS_PER_LAYER`).
    #[serde(default)]
    pub animations: Vec<LayerAnimation>,
}

impl LayerProperties {
    /// Validates all numeric fields, transform finiteness, opacity, rounded clip,
    /// and blur sigma bounds.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] if any coordinate, transform element, opacity,
    /// or blur sigma is non-finite or out of range.
    pub fn validate(&self) -> Result<(), ValidationError> {
        self.bounds.validate("layer.bounds")?;
        check_finite_f64(self.anchor_point[0], "layer.anchor_point.x")?;
        check_finite_f64(self.anchor_point[1], "layer.anchor_point.y")?;
        self.transform.validate()?;
        check_finite_f64(self.scroll_offset[0], "layer.scroll_offset.x")?;
        check_finite_f64(self.scroll_offset[1], "layer.scroll_offset.y")?;
        check_unit_f32(self.opacity, "layer.opacity")?;
        if let Some((rect, radii)) = self.rounded_clip {
            rect.validate("layer.rounded_clip.rect")?;
            radii.validate()?;
        }
        if let Some(sigma) = self.blur_sigma {
            validate_layer_blur_sigma(sigma, "layer.blur_sigma")?;
        }
        if let Some(sigma) = self.backdrop_blur_sigma {
            validate_layer_blur_sigma(sigma, "layer.backdrop_blur_sigma")?;
        }
        if self.animations.len() > MAX_ANIMATIONS_PER_LAYER {
            return Err(ValidationError::LengthExceeded {
                field: "layer.animations",
                len: self.animations.len(),
                max: MAX_ANIMATIONS_PER_LAYER,
            });
        }
        for anim in &self.animations {
            anim.validate()?;
        }
        Ok(())
    }
}

/// Content source bound to one retained compositing layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum LayerContentKind {
    /// Structural container layer with no painted surface of its own.
    None,
    /// Vector display list encoded in Monel's compact binary format (`packed_draw`).
    PicturePacked {
        /// Compact little-endian binary draw-op buffer (`<= MAX_MESSAGE_BYTES`).
        #[serde(with = "crate::wire_bytes")]
        packed_ops: Vec<u8>,
        /// Exact number of encoded [`crate::DrawOp`] entries (`<= MAX_DRAW_OPS_PER_FRAME`).
        op_count: u32,
        /// Physical or logical content dimensions `[width, height]`.
        content_size: [u32; 2],
    },
    /// External GPU texture slot (regular cached image, Remote 2D Canvas `0x2000...`,
    /// GPU 3D `0x4000...`, or decoded video frame `0x8000...`).
    ExternalSlot {
        /// Non-zero GPU image slot identifier.
        image_id: u64,
        /// Source texture size `[width, height]` in pixels.
        src_size: [u32; 2],
        /// Texture sampling filter used during compositing.
        sampling: ImageSampling,
    },
}

impl LayerContentKind {
    /// Validates structural bounds and decodes/validates any embedded `PicturePacked`
    /// display list.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] on zero identifiers, oversized dimensions/buffers,
    /// `op_count` mismatch, or invalid draw operations.
    pub fn validate(&self) -> Result<(), ValidationError> {
        match self {
            Self::None => Ok(()),
            Self::PicturePacked {
                packed_ops,
                op_count,
                content_size,
            } => {
                validate_layer_content_header(packed_ops, *op_count, *content_size)?;
                let summary = crate::packed_draw::validate_packed_draw_ops(packed_ops)?;
                if summary.op_count != *op_count as usize {
                    return Err(ValidationError::InvalidValue {
                        field: "layer.content.op_count",
                        reason: "declared op_count does not match packed_ops entry count",
                    });
                }
                Ok(())
            }
            Self::ExternalSlot {
                image_id, src_size, ..
            } => {
                if *image_id == 0 {
                    return Err(ValidationError::ZeroIdentifier {
                        field: "layer.content.image_id",
                    });
                }
                validate_layer_dim_pair(*src_size, "layer.content.src_size")
            }
        }
    }
}

/// Independently movable root scroll layer exported on
/// [`crate::EngineToHost::CommitLayerTree`].
///
/// Identifies the retained layer the host may translate asynchronously in
/// response to wheel input ahead of the next engine commit, together with the
/// engine-authoritative scroll position. The scrollable interval is normalized
/// to the rasterized page coverage the engine actually committed, intersected
/// with the document scroll bounds: per axis the covered position interval is
/// `[lo, hi]` where `lo = max(minimum, coverageStart)` and
/// `hi = min(maximum, coverageEnd - visibleLength)`, `offset = position - lo`
/// is the current covered position and `extent = hi - lo` is how far staging
/// may still travel before new tiles must arrive. A later commit rebases the
/// interval and naturally extends the predicted travel.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScrollRoot {
    /// Retained layer identifier of the root scroll layer (non-zero, must exist).
    pub layer_id: u64,
    /// Authoritative scroll offset `[x, y]` relative to the covered interval start.
    pub offset: [f64; 2],
    /// Remaining travel `[x, y]` covered by committed raster tiles (`hi - lo` per axis).
    pub extent: [f64; 2],
}

impl ScrollRoot {
    /// Validates the layer identifier and scroll geometry invariants:
    /// non-zero `layer_id`, finite non-negative integer-valued `offset` and
    /// `extent` bounded by the source coordinate range, and `offset <= extent`
    /// per axis.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] when any identifier or geometry invariant fails.
    pub fn validate(&self) -> Result<(), ValidationError> {
        check_non_zero_layer_id(self.layer_id, "scroll_root.layer_id")?;
        validate_scroll_root_axis(
            self.offset[0],
            self.extent[0],
            "scroll_root.offset[0]",
            "scroll_root.extent[0]",
        )?;
        validate_scroll_root_axis(
            self.offset[1],
            self.extent[1],
            "scroll_root.offset[1]",
            "scroll_root.extent[1]",
        )?;
        Ok(())
    }
}

/// Atomic mutation applied to a page's retained compositing layer tree inside
/// [`crate::EngineToHost::CommitLayerTree`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum LayerMutation {
    /// Creates a new layer and optionally attaches it to `parent_id`.
    Create {
        /// Engine-assigned non-zero layer identifier.
        layer_id: u64,
        /// Optional parent layer identifier (must differ from `layer_id`).
        parent_id: Option<u64>,
        /// Initial layer properties.
        properties: LayerProperties,
    },
    /// Replaces the ordered child list of `parent_id`.
    SetChildren {
        /// Parent layer identifier.
        parent_id: u64,
        /// Ordered unique child layer identifiers (`<= MAX_LAYER_CHILDREN`).
        children: Vec<u64>,
    },
    /// Updates visual/geometric properties without repainting layer content.
    UpdateProperties {
        /// Target layer identifier.
        layer_id: u64,
        /// Updated layer properties.
        properties: LayerProperties,
    },
    /// Replaces the painted or external-slot content bound to `layer_id`.
    UpdateContent {
        /// Target layer identifier.
        layer_id: u64,
        /// New content payload.
        content: LayerContentKind,
    },
    /// Destroys an existing layer and detaches it from its parent.
    Destroy {
        /// Layer identifier to destroy.
        layer_id: u64,
    },
}

impl LayerMutation {
    /// Validates one mutation's identifiers, bounds, and embedded payloads.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] if any identifier, property, child list, or
    /// content payload is invalid.
    pub fn validate(&self) -> Result<(), ValidationError> {
        match self {
            Self::Create {
                layer_id,
                parent_id,
                properties,
            } => {
                check_non_zero_layer_id(*layer_id, "layer.layer_id")?;
                if let Some(pid) = parent_id {
                    check_non_zero_layer_id(*pid, "layer.parent_id")?;
                    if *pid == *layer_id {
                        return Err(ValidationError::InvalidValue {
                            field: "layer.parent_id",
                            reason: "layer cannot be its own parent",
                        });
                    }
                }
                properties.validate()
            }
            Self::SetChildren {
                parent_id,
                children,
            } => {
                check_non_zero_layer_id(*parent_id, "layer.parent_id")?;
                validate_layer_id_list(children, Some(*parent_id), "layer.children")
            }
            Self::UpdateProperties {
                layer_id,
                properties,
            } => {
                check_non_zero_layer_id(*layer_id, "layer.layer_id")?;
                properties.validate()
            }
            Self::UpdateContent { layer_id, content } => {
                check_non_zero_layer_id(*layer_id, "layer.layer_id")?;
                content.validate()
            }
            Self::Destroy { layer_id } => check_non_zero_layer_id(*layer_id, "layer.layer_id"),
        }
    }
}

/// Validates structural invariants of a [`crate::EngineToHost::CommitLayerTree`]
/// payload (viewport, root layer IDs, mutation cap, and each mutation).
///
/// # Errors
///
/// Returns [`ValidationError`] on any invalid header, duplicate root ID,
/// oversized mutation list, or invalid mutation payload.
pub(crate) fn validate_commit_layer_tree_payload(
    root_layers: &[u64],
    mutations: &[LayerMutation],
) -> Result<(), ValidationError> {
    validate_layer_id_list(root_layers, None, "commit_layer_tree.root_layers")?;
    if mutations.len() > MAX_LAYER_MUTATIONS_PER_COMMIT {
        return Err(ValidationError::LengthExceeded {
            field: "commit_layer_tree.mutations",
            len: mutations.len(),
            max: MAX_LAYER_MUTATIONS_PER_COMMIT,
        });
    }
    for mutation in mutations {
        mutation.validate()?;
    }
    Ok(())
}

/// Validates that a complete retained layer tree is strictly acyclic, respects
/// [`MAX_LAYERS_PER_PAGE`] and [`MAX_LAYER_CHILDREN`], has no dangling child/root
/// references, and assigns every layer at most one parent (single-parent forest).
///
/// Uses an iterative 3-color DFS so adversarially deep trees cannot overflow the
/// Rust call stack.
///
/// # Errors
///
/// Returns [`ValidationError`] if the tree exceeds bounds, contains unknown or
/// duplicate IDs, gives a layer multiple parents (including root + child), or
/// contains any cycle (reachable or disconnected).
pub fn validate_layer_tree_acyclic(
    root_layers: &[u64],
    children_by_layer: &BTreeMap<u64, Vec<u64>>,
) -> Result<(), ValidationError> {
    if children_by_layer.len() > MAX_LAYERS_PER_PAGE {
        return Err(ValidationError::LengthExceeded {
            field: "layer_tree.layers",
            len: children_by_layer.len(),
            max: MAX_LAYERS_PER_PAGE,
        });
    }
    validate_layer_id_list(root_layers, None, "layer_tree.root_layers")?;

    let mut claimed_nodes = BTreeSet::new();
    for &root_id in root_layers {
        if !children_by_layer.contains_key(&root_id) {
            return Err(ValidationError::InvalidValue {
                field: "layer_tree.root_layers",
                reason: "root layer id does not exist in layer tree",
            });
        }
        claimed_nodes.insert(root_id);
    }

    for (&parent_id, children) in children_by_layer {
        check_non_zero_layer_id(parent_id, "layer_tree.layer_id")?;
        validate_layer_id_list(children, Some(parent_id), "layer_tree.children")?;
        for &child_id in children {
            if !children_by_layer.contains_key(&child_id) {
                return Err(ValidationError::InvalidValue {
                    field: "layer_tree.children",
                    reason: "child layer id does not exist in layer tree",
                });
            }
            if !claimed_nodes.insert(child_id) {
                return Err(ValidationError::InvalidValue {
                    field: "layer_tree.children",
                    reason: "layer has multiple parents or is both a root and a child",
                });
            }
        }
    }

    // Iterative 3-color DFS: 0 = unvisited, 1 = visiting (on stack), 2 = done.
    let mut color: BTreeMap<u64, u8> = BTreeMap::new();
    let mut stack: Vec<(u64, usize)> = Vec::new();
    for &start_id in children_by_layer.keys() {
        if color.get(&start_id).copied().unwrap_or(0) != 0 {
            continue;
        }
        color.insert(start_id, 1);
        stack.push((start_id, 0));
        while let Some((node_id, next_idx)) = stack.last_mut() {
            let children = &children_by_layer[node_id];
            if *next_idx < children.len() {
                let child_id = children[*next_idx];
                *next_idx += 1;
                match color.get(&child_id).copied().unwrap_or(0) {
                    0 => {
                        color.insert(child_id, 1);
                        stack.push((child_id, 0));
                    }
                    1 => {
                        return Err(ValidationError::InvalidValue {
                            field: "layer_tree",
                            reason: "cycle detected in retained layer tree",
                        });
                    }
                    _ => {}
                }
            } else {
                let finished = *node_id;
                color.insert(finished, 2);
                stack.pop();
            }
        }
    }

    Ok(())
}

pub(crate) fn validate_layer_content_header(
    packed_ops: &[u8],
    op_count: u32,
    content_size: [u32; 2],
) -> Result<(), ValidationError> {
    validate_layer_dim_pair(content_size, "layer.content.content_size")?;
    if (op_count as usize) > MAX_DRAW_OPS_PER_FRAME {
        return Err(ValidationError::TooManyDrawOps {
            count: op_count as usize,
            max: MAX_DRAW_OPS_PER_FRAME,
        });
    }
    if packed_ops.len() > MAX_MESSAGE_BYTES {
        return Err(ValidationError::LengthExceeded {
            field: "layer.content.packed_ops",
            len: packed_ops.len(),
            max: MAX_MESSAGE_BYTES,
        });
    }
    Ok(())
}

fn validate_layer_blur_sigma(sigma: f32, field: &'static str) -> Result<(), ValidationError> {
    if !sigma.is_finite() || !(0.0..=MAX_LAYER_BLUR_SIGMA).contains(&sigma) {
        return Err(ValidationError::InvalidFloat {
            field,
            value: f64::from(sigma),
        });
    }
    Ok(())
}

fn validate_layer_dim_pair(size: [u32; 2], field: &'static str) -> Result<(), ValidationError> {
    let [width, height] = size;
    if width == 0 || height == 0 || width > MAX_VIEWPORT_DIM || height > MAX_VIEWPORT_DIM {
        return Err(ValidationError::InvalidDimensions {
            field,
            width,
            height,
            max: MAX_VIEWPORT_DIM,
        });
    }
    Ok(())
}

fn validate_layer_id_list(
    ids: &[u64],
    forbid_self: Option<u64>,
    field: &'static str,
) -> Result<(), ValidationError> {
    if ids.len() > MAX_LAYER_CHILDREN {
        return Err(ValidationError::LengthExceeded {
            field,
            len: ids.len(),
            max: MAX_LAYER_CHILDREN,
        });
    }
    let mut seen = BTreeSet::new();
    for &id in ids {
        check_non_zero_layer_id(id, field)?;
        if forbid_self == Some(id) {
            return Err(ValidationError::InvalidValue {
                field,
                reason: "layer cannot list itself as a child",
            });
        }
        if !seen.insert(id) {
            return Err(ValidationError::InvalidValue {
                field,
                reason: "duplicate layer id in list",
            });
        }
    }
    Ok(())
}

fn check_non_zero_layer_id(id: u64, field: &'static str) -> Result<(), ValidationError> {
    if id == 0 {
        return Err(ValidationError::ZeroIdentifier { field });
    }
    Ok(())
}

/// Validates one [`ScrollRoot`] axis: finite, non-negative, integer-valued
/// source coordinates bounded by `i32::MAX`, with `offset <= extent`.
fn validate_scroll_root_axis(
    offset: f64,
    extent: f64,
    offset_field: &'static str,
    extent_field: &'static str,
) -> Result<(), ValidationError> {
    for (value, field) in [(offset, offset_field), (extent, extent_field)] {
        if !value.is_finite() || value < 0.0 || value > f64::from(i32::MAX) || value.fract() != 0.0
        {
            return Err(ValidationError::InvalidFloat { field, value });
        }
    }
    if offset > extent {
        return Err(ValidationError::InvalidValue {
            field: offset_field,
            reason: "scroll offset exceeds scroll extent",
        });
    }
    Ok(())
}
