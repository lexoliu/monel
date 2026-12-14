//! Asynchronous scrolling tree and hardware compositing layer tree engine.
//!
//! This module implements a `WebKit`-inspired [`ScrollingTree`] paired with a
//! [`CompositedLayerTree`] on top of [`PageCompositor`]:
//!
//! - [`ScrollingTree`] manages typed scroll nodes (`RootViewportNode`,
//!   `OverflowScrollNode`, `FixedNode`, and `StickyNode`), compositor-thread
//!   scroll delta clamping/rubber-banding, analytical fling deceleration and
//!   critically damped overscroll spring-back physics, and scroll-node process
//!   ownership.
//! - [`CompositedLayerTree`] maps retained `WebKit` `GraphicsLayer` properties
//!   (bounds, anchor point, affine transform, opacity, blend mode, clipping,
//!   layer blur, backdrop blur, z-order, scroll attachment, and retained
//!   `Picture` / external RGB / external YUV backing content) into minimal
//!   atomic [`CompositorTransaction`] diffs with zero main-thread `Picture`
//!   re-recording during async scrolling, plus scrolled-space hit-testing and
//!   atomic `WebContent` process crash revocation.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::num::NonZeroU64;
use std::time::Duration;

use cherenkov::kurbo::{Affine, Point, Rect, RoundedRect, Size, Vec2};
use cherenkov::{BlendMode, FrameRate, Picture};
use cherenkov_gpu::interop::{FrameColor, RgbAlpha};
use thiserror::Error;
use tracing::{debug, trace};

use crate::compositor::{
    CompositorError, CompositorTransaction, PageCompositor, RevokeProcessReport,
};
pub use crate::compositor::{CompositorLayerId, WebContentProcessId};

const DEFAULT_MAX_OVERSCROLL: f64 = 120.0;
const DEFAULT_OVERSCROLL_RESISTANCE: f64 = 0.35;
const DEFAULT_DECELERATION_RATE: f64 = 3.25;
const DEFAULT_STOP_VELOCITY_THRESHOLD: f64 = 5.0;
const DEFAULT_SPRING_OMEGA: f64 = 14.0;
const DEFAULT_SPRING_SETTLE_EPSILON: f64 = 0.25;
const DEFAULT_SPRING_VELOCITY_EPSILON: f64 = 1.0;
const SINGULAR_DETERMINANT_EPSILON: f64 = 1e-12;

/// Domain-scoped identifier for a node in [`ScrollingTree`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScrollNodeId(NonZeroU64);

impl ScrollNodeId {
    /// Wraps a non-zero raw scroll node identifier.
    pub const fn new(raw: NonZeroU64) -> Self {
        Self(raw)
    }

    /// Creates a scroll node identifier from a raw `u64`, returning `None` for zero.
    pub const fn from_u64(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(id) => Some(Self(id)),
            None => None,
        }
    }

    /// Returns the raw non-zero numeric identifier.
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for ScrollNodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "scroll:{}", self.0)
    }
}

/// Errors produced by [`ScrollingTree`] and [`CompositedLayerTree`] operations.
#[derive(Debug, Error)]
pub enum ScrollingError {
    /// A numeric or geometric parameter violated its domain invariants.
    #[error("invalid scrolling parameter: {0}")]
    InvalidParameter(&'static str),
    /// A scroll node identifier already exists in the scrolling tree.
    #[error("scroll node {0} already exists")]
    ScrollNodeAlreadyExists(ScrollNodeId),
    /// A scroll node identifier does not exist in the scrolling tree.
    #[error("unknown scroll node {0}")]
    UnknownScrollNode(ScrollNodeId),
    /// A scroll operation targeted a non-scrollable node (fixed or sticky).
    #[error("scroll node {0} is not scrollable")]
    NodeNotScrollable(ScrollNodeId),
    /// Reparenting a scroll node would introduce a cycle.
    #[error("scroll tree cycle detected attaching child {child} under parent {parent}")]
    ScrollCycleDetected {
        /// Candidate parent scroll node.
        parent: ScrollNodeId,
        /// Candidate child scroll node.
        child: ScrollNodeId,
    },
    /// A timestamp moved backwards relative to the node's previous event or tick.
    #[error("non-monotonic scroll timestamp: {timestamp:?} < previous {previous:?}")]
    NonMonotonicTimestamp {
        /// Previous recorded monotonic timestamp.
        previous: Duration,
        /// Incoming out-of-order timestamp.
        timestamp: Duration,
    },
    /// A composited layer identifier already exists in the layer tree.
    #[error("composited layer {0} already exists")]
    LayerAlreadyExists(CompositorLayerId),
    /// A composited layer identifier does not exist in the layer tree.
    #[error("unknown composited layer {0}")]
    UnknownLayer(CompositorLayerId),
    /// Reparenting a composited layer would introduce a cycle.
    #[error("layer tree cycle detected attaching child {child} under parent {parent}")]
    LayerCycleDetected {
        /// Candidate parent layer.
        parent: CompositorLayerId,
        /// Candidate child layer.
        child: CompositorLayerId,
    },
    /// The underlying [`PageCompositor`] rejected a transaction or disconnected.
    #[error("page compositor error: {0}")]
    Compositor(#[from] CompositorError),
}

/// Overscroll clamping or rubber-band policy for a scrollable node.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum OverscrollBehavior {
    /// Clamp scroll offsets strictly within `[0, max_scroll]`.
    #[default]
    Clamp,
    /// Allow damped rubber-band excursion beyond `[0, max_scroll]` and spring back.
    RubberBand {
        /// Maximum excursion past a scroll boundary in CSS pixels (`> 0.0`).
        max_overscroll: f64,
        /// Resistance factor in `(0.0, 1.0]` applied to outward overscroll deltas.
        resistance: f64,
    },
}

impl OverscrollBehavior {
    /// Returns the default rubber-band overscroll configuration.
    pub const fn default_rubber_band() -> Self {
        Self::RubberBand {
            max_overscroll: DEFAULT_MAX_OVERSCROLL,
            resistance: DEFAULT_OVERSCROLL_RESISTANCE,
        }
    }

    fn validate(self) -> Result<(), ScrollingError> {
        match self {
            Self::Clamp => Ok(()),
            Self::RubberBand {
                max_overscroll,
                resistance,
            } => {
                if !max_overscroll.is_finite() || max_overscroll <= 0.0 {
                    return Err(ScrollingError::InvalidParameter(
                        "rubber-band max_overscroll must be finite and > 0.0",
                    ));
                }
                if !resistance.is_finite() || resistance <= 0.0 || resistance > 1.0 {
                    return Err(ScrollingError::InvalidParameter(
                        "rubber-band resistance must be finite and within (0.0, 1.0]",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Physics constants controlling fling deceleration and overscroll spring-back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScrollPhysicsConfig {
    /// Exponential velocity decay rate in `1/seconds` (`> 0.0`).
    pub deceleration_rate: f64,
    /// Speed threshold in `px/s` below which an in-bounds fling snaps to rest (`> 0.0`).
    pub stop_velocity_threshold: f64,
    /// Natural angular frequency `omega` (`rad/s`, `> 0.0`) of the critically damped
    /// overscroll return spring.
    pub spring_omega: f64,
    /// Overscroll displacement tolerance in pixels (`> 0.0`) to snap cleanly to bounds.
    pub spring_settle_epsilon: f64,
    /// Overscroll velocity tolerance in `px/s` (`> 0.0`) to snap cleanly to bounds.
    pub spring_velocity_epsilon: f64,
}

impl Default for ScrollPhysicsConfig {
    fn default() -> Self {
        Self {
            deceleration_rate: DEFAULT_DECELERATION_RATE,
            stop_velocity_threshold: DEFAULT_STOP_VELOCITY_THRESHOLD,
            spring_omega: DEFAULT_SPRING_OMEGA,
            spring_settle_epsilon: DEFAULT_SPRING_SETTLE_EPSILON,
            spring_velocity_epsilon: DEFAULT_SPRING_VELOCITY_EPSILON,
        }
    }
}

impl ScrollPhysicsConfig {
    fn validate(&self) -> Result<(), ScrollingError> {
        if !self.deceleration_rate.is_finite() || self.deceleration_rate <= 0.0 {
            return Err(ScrollingError::InvalidParameter(
                "deceleration_rate must be finite and > 0.0",
            ));
        }
        if !self.stop_velocity_threshold.is_finite() || self.stop_velocity_threshold <= 0.0 {
            return Err(ScrollingError::InvalidParameter(
                "stop_velocity_threshold must be finite and > 0.0",
            ));
        }
        if !self.spring_omega.is_finite() || self.spring_omega <= 0.0 {
            return Err(ScrollingError::InvalidParameter(
                "spring_omega must be finite and > 0.0",
            ));
        }
        if !self.spring_settle_epsilon.is_finite() || self.spring_settle_epsilon <= 0.0 {
            return Err(ScrollingError::InvalidParameter(
                "spring_settle_epsilon must be finite and > 0.0",
            ));
        }
        if !self.spring_velocity_epsilon.is_finite() || self.spring_velocity_epsilon <= 0.0 {
            return Err(ScrollingError::InvalidParameter(
                "spring_velocity_epsilon must be finite and > 0.0",
            ));
        }
        Ok(())
    }
}

/// Clamped scroll offset bounds `[min, max]` of a scrollable node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScrollBounds {
    /// Minimum scroll offset (typically `Vec2::ZERO`).
    pub min: Vec2,
    /// Maximum scroll offset (`max(0, content_size - viewport_size)`).
    pub max: Vec2,
}

impl ScrollBounds {
    /// Clamps `offset` strictly within `[self.min, self.max]`.
    pub fn clamp(self, offset: Vec2) -> Vec2 {
        Vec2::new(
            offset.x.clamp(self.min.x, self.max.x),
            offset.y.clamp(self.min.y, self.max.y),
        )
    }

    /// Returns `true` when `offset` lies outside `[self.min, self.max]` on either axis.
    pub fn is_overscrolled(self, offset: Vec2) -> bool {
        offset.x < self.min.x
            || offset.x > self.max.x
            || offset.y < self.min.y
            || offset.y > self.max.y
    }
}

/// Root document viewport scroll node mirroring `WebKit`'s `ScrollingTreeFrameScrollingNode`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootViewportNode {
    /// Visible layout viewport size in CSS pixels.
    pub viewport_size: Size,
    /// Total document content size in CSS pixels.
    pub content_size: Size,
    /// Overscroll clamping or rubber-band behavior.
    pub overscroll_behavior: OverscrollBehavior,
}

impl RootViewportNode {
    /// Creates a root viewport node with clamping overscroll behavior.
    pub const fn new(viewport_size: Size, content_size: Size) -> Self {
        Self {
            viewport_size,
            content_size,
            overscroll_behavior: OverscrollBehavior::Clamp,
        }
    }

    /// Sets the overscroll behavior policy.
    #[must_use]
    pub const fn with_overscroll_behavior(
        mut self,
        overscroll_behavior: OverscrollBehavior,
    ) -> Self {
        self.overscroll_behavior = overscroll_behavior;
        self
    }

    /// Computes the clamped scroll bounds for this viewport.
    pub fn scroll_bounds(self) -> ScrollBounds {
        ScrollBounds {
            min: Vec2::ZERO,
            max: Vec2::new(
                (self.content_size.width - self.viewport_size.width).max(0.0),
                (self.content_size.height - self.viewport_size.height).max(0.0),
            ),
        }
    }

    fn validate(self) -> Result<(), ScrollingError> {
        validate_size(self.viewport_size, "root viewport_size")?;
        validate_size(self.content_size, "root content_size")?;
        self.overscroll_behavior.validate()
    }
}

/// Nested overflow scroll container mirroring `WebKit`'s `ScrollingTreeOverflowScrollingNode`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OverflowScrollNode {
    /// Container clip rectangle in parent coordinate space.
    pub clip_bounds: Rect,
    /// Scrollable content extent inside the container.
    pub content_size: Size,
    /// Overscroll clamping or rubber-band behavior.
    pub overscroll_behavior: OverscrollBehavior,
}

impl OverflowScrollNode {
    /// Creates a nested overflow scroll node with clamping overscroll behavior.
    pub const fn new(clip_bounds: Rect, content_size: Size) -> Self {
        Self {
            clip_bounds,
            content_size,
            overscroll_behavior: OverscrollBehavior::Clamp,
        }
    }

    /// Sets the overscroll behavior policy.
    #[must_use]
    pub const fn with_overscroll_behavior(
        mut self,
        overscroll_behavior: OverscrollBehavior,
    ) -> Self {
        self.overscroll_behavior = overscroll_behavior;
        self
    }

    /// Returns the visible scrollport size of this overflow container.
    pub fn viewport_size(self) -> Size {
        self.clip_bounds.size()
    }

    /// Computes the clamped scroll bounds for this overflow container.
    pub fn scroll_bounds(self) -> ScrollBounds {
        let viewport = self.viewport_size();
        ScrollBounds {
            min: Vec2::ZERO,
            max: Vec2::new(
                (self.content_size.width - viewport.width).max(0.0),
                (self.content_size.height - viewport.height).max(0.0),
            ),
        }
    }

    fn validate(self) -> Result<(), ScrollingError> {
        validate_non_inverted_rect(self.clip_bounds, "overflow clip_bounds")?;
        validate_size(self.content_size, "overflow content_size")?;
        self.overscroll_behavior.validate()
    }
}

/// Viewport-anchored `position: fixed` node mirroring `WebKit`'s `ScrollingTreeFixedNode`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedNode {
    /// Scroll offset of the root viewport at the time this node was laid out.
    pub layout_viewport_origin: Vec2,
    /// Viewport-anchored rectangle of the fixed overlay.
    pub viewport_rect: Rect,
}

impl FixedNode {
    /// Creates a fixed node anchored at `viewport_rect` with zero layout scroll origin.
    pub const fn new(viewport_rect: Rect) -> Self {
        Self {
            layout_viewport_origin: Vec2::ZERO,
            viewport_rect,
        }
    }

    /// Overrides the layout-time root viewport scroll origin.
    #[must_use]
    pub const fn with_layout_viewport_origin(mut self, origin: Vec2) -> Self {
        self.layout_viewport_origin = origin;
        self
    }

    fn validate(self) -> Result<(), ScrollingError> {
        validate_vec2(self.layout_viewport_origin, "fixed layout_viewport_origin")?;
        validate_non_inverted_rect(self.viewport_rect, "fixed viewport_rect")
    }
}

/// CSS `position: sticky` edge inset constraints.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StickyInsets {
    /// Minimum distance from the scrollport top edge.
    pub top: Option<f64>,
    /// Minimum distance from the scrollport bottom edge.
    pub bottom: Option<f64>,
    /// Minimum distance from the scrollport left edge.
    pub left: Option<f64>,
    /// Minimum distance from the scrollport right edge.
    pub right: Option<f64>,
}

impl StickyInsets {
    /// Creates a sticky inset constraint pinned to `top`.
    pub const fn top(top: f64) -> Self {
        Self {
            top: Some(top),
            bottom: None,
            left: None,
            right: None,
        }
    }

    /// Creates a sticky inset constraint pinned to `bottom`.
    pub const fn bottom(bottom: f64) -> Self {
        Self {
            top: None,
            bottom: Some(bottom),
            left: None,
            right: None,
        }
    }

    /// Creates a sticky inset constraint pinned to `left`.
    pub const fn left(left: f64) -> Self {
        Self {
            top: None,
            bottom: None,
            left: Some(left),
            right: None,
        }
    }

    /// Creates a sticky inset constraint pinned to `right`.
    pub const fn right(right: f64) -> Self {
        Self {
            top: None,
            bottom: None,
            left: None,
            right: Some(right),
        }
    }

    fn validate(self) -> Result<(), ScrollingError> {
        for value in [self.top, self.bottom, self.left, self.right]
            .into_iter()
            .flatten()
        {
            if !value.is_finite() {
                return Err(ScrollingError::InvalidParameter(
                    "sticky inset values must be finite",
                ));
            }
        }
        Ok(())
    }
}

/// CSS `position: sticky` node mirroring `WebKit`'s `ScrollingTreeStickyNode`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StickyNode {
    /// Normal-flow border box of the sticky element in its scrolling ancestor's content space.
    pub sticky_box_rect: Rect,
    /// Containing block rectangle in its scrolling ancestor's content space.
    pub containing_block_rect: Rect,
    /// Edge inset constraints (`top`, `bottom`, `left`, `right`).
    pub insets: StickyInsets,
}

impl StickyNode {
    /// Creates a sticky node with the given sticky box, containing block, and edge insets.
    pub const fn new(
        sticky_box_rect: Rect,
        containing_block_rect: Rect,
        insets: StickyInsets,
    ) -> Self {
        Self {
            sticky_box_rect,
            containing_block_rect,
            insets,
        }
    }

    /// Computes the sticky translation offset in the scrolling ancestor's content space
    /// for a scrollport located at `scroll_offset` with size `viewport_size`.
    pub fn compute_offset(self, scroll_offset: Vec2, viewport_size: Size) -> Vec2 {
        let viewport_left = scroll_offset.x;
        let viewport_top = scroll_offset.y;
        let viewport_right = viewport_left + viewport_size.width;
        let viewport_bottom = viewport_top + viewport_size.height;

        let box_w = self.sticky_box_rect.width();
        let box_h = self.sticky_box_rect.height();
        let cb = self.containing_block_rect;

        let mut x = self.sticky_box_rect.x0;
        if let Some(right_inset) = self.insets.right {
            let min_x = cb.x0;
            let target_x = (viewport_right - right_inset - box_w).max(min_x);
            if target_x < x {
                x = target_x;
            }
        }
        if let Some(left_inset) = self.insets.left {
            let max_x = (cb.x1 - box_w).max(cb.x0);
            let target_x = (viewport_left + left_inset).min(max_x);
            if target_x > x {
                x = target_x;
            }
        }

        let mut y = self.sticky_box_rect.y0;
        if let Some(bottom_inset) = self.insets.bottom {
            let min_y = cb.y0;
            let target_y = (viewport_bottom - bottom_inset - box_h).max(min_y);
            if target_y < y {
                y = target_y;
            }
        }
        if let Some(top_inset) = self.insets.top {
            let max_y = (cb.y1 - box_h).max(cb.y0);
            let target_y = (viewport_top + top_inset).min(max_y);
            if target_y > y {
                y = target_y;
            }
        }

        Vec2::new(x - self.sticky_box_rect.x0, y - self.sticky_box_rect.y0)
    }

    fn validate(self) -> Result<(), ScrollingError> {
        validate_non_inverted_rect(self.sticky_box_rect, "sticky sticky_box_rect")?;
        validate_non_inverted_rect(self.containing_block_rect, "sticky containing_block_rect")?;
        self.insets.validate()
    }
}

/// Discriminated scroll node kind mirroring `WebKit`'s `ScrollingTreeNode` hierarchy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScrollNodeKind {
    /// Root document viewport scroller.
    RootViewport(RootViewportNode),
    /// Nested scrollable overflow container.
    OverflowScroll(OverflowScrollNode),
    /// Viewport-anchored `position: fixed` overlay.
    Fixed(FixedNode),
    /// Containing-block-clamped `position: sticky` element.
    Sticky(StickyNode),
}

impl ScrollNodeKind {
    fn validate(self) -> Result<(), ScrollingError> {
        match self {
            Self::RootViewport(node) => node.validate(),
            Self::OverflowScroll(node) => node.validate(),
            Self::Fixed(node) => node.validate(),
            Self::Sticky(node) => node.validate(),
        }
    }

    fn scroll_bounds(self) -> Option<ScrollBounds> {
        match self {
            Self::RootViewport(node) => Some(node.scroll_bounds()),
            Self::OverflowScroll(node) => Some(node.scroll_bounds()),
            Self::Fixed(_) | Self::Sticky(_) => None,
        }
    }

    fn viewport_size(self) -> Option<Size> {
        match self {
            Self::RootViewport(node) => Some(node.viewport_size),
            Self::OverflowScroll(node) => Some(node.viewport_size()),
            Self::Fixed(_) | Self::Sticky(_) => None,
        }
    }

    const fn overscroll_behavior(self) -> Option<OverscrollBehavior> {
        match self {
            Self::RootViewport(node) => Some(node.overscroll_behavior),
            Self::OverflowScroll(node) => Some(node.overscroll_behavior),
            Self::Fixed(_) | Self::Sticky(_) => None,
        }
    }
}

/// Descriptor used to insert a node into [`ScrollingTree`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScrollNodeDescriptor {
    /// Unique scroll node identifier.
    pub id: ScrollNodeId,
    /// Owning `WebContent` process for crash-containment revocation.
    pub owner_process: WebContentProcessId,
    /// Parent scroll node (`None` for root viewport nodes).
    pub parent: Option<ScrollNodeId>,
    /// Scroll node geometry and behavior.
    pub kind: ScrollNodeKind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ActiveScrollAnimation {
    velocity: Vec2,
    last_timestamp: Duration,
}

#[derive(Clone, Debug)]
struct ScrollNodeEntry {
    owner_process: WebContentProcessId,
    parent: Option<ScrollNodeId>,
    children: Vec<ScrollNodeId>,
    kind: ScrollNodeKind,
    scroll_offset: Vec2,
    animation: Option<ActiveScrollAnimation>,
    last_input_timestamp: Option<Duration>,
    attached_layer: Option<CompositorLayerId>,
    last_committed_offset: Option<Vec2>,
    last_committed_transform: Option<Affine>,
    dirty: bool,
}

/// Summary of mutations committed to [`PageCompositor`] in a single atomic transaction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommitReport {
    /// Total compositor operations included in the committed transaction.
    pub operations_committed: usize,
    /// Number of retained layers created.
    pub layers_created: usize,
    /// Number of retained layers removed.
    pub layers_removed: usize,
    /// Number of layer transforms updated.
    pub transforms_updated: usize,
    /// Number of layer scroll offsets updated.
    pub scroll_offsets_updated: usize,
    /// Number of layer clips updated.
    pub clips_updated: usize,
    /// Number of layer backing contents updated (`0` during async scrolling).
    pub contents_updated: usize,
    /// Number of parent child-order lists updated.
    pub children_orders_updated: usize,
}

/// Compositor-side asynchronous scrolling tree managing scroll offsets,
/// rubber-band overscroll, fling deceleration, spring-back, and sticky/fixed math.
#[derive(Debug)]
pub struct ScrollingTree {
    physics: ScrollPhysicsConfig,
    nodes: HashMap<ScrollNodeId, ScrollNodeEntry>,
    roots: Vec<ScrollNodeId>,
}

impl Default for ScrollingTree {
    fn default() -> Self {
        Self::new()
    }
}

impl ScrollingTree {
    /// Creates an empty scrolling tree with default physics constants.
    pub fn new() -> Self {
        Self {
            physics: ScrollPhysicsConfig::default(),
            nodes: HashMap::new(),
            roots: Vec::new(),
        }
    }

    /// Creates an empty scrolling tree with custom physics constants.
    ///
    /// # Errors
    /// Returns [`ScrollingError::InvalidParameter`] if any physics constant is invalid.
    pub fn with_physics(physics: ScrollPhysicsConfig) -> Result<Self, ScrollingError> {
        physics.validate()?;
        Ok(Self {
            physics,
            nodes: HashMap::new(),
            roots: Vec::new(),
        })
    }

    /// Returns the active physics configuration.
    pub const fn physics(&self) -> ScrollPhysicsConfig {
        self.physics
    }

    /// Returns the total number of live scroll nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if `id` is present in the scrolling tree.
    pub fn contains_node(&self, id: ScrollNodeId) -> bool {
        self.nodes.contains_key(&id)
    }

    /// Inserts a new node into the scrolling tree.
    ///
    /// # Errors
    /// Returns [`ScrollingError`] if the ID already exists, the parent does not exist,
    /// a `RootViewport` node specifies a parent, or any geometry parameter is invalid.
    pub fn add_node(&mut self, descriptor: ScrollNodeDescriptor) -> Result<(), ScrollingError> {
        descriptor.kind.validate()?;
        if self.nodes.contains_key(&descriptor.id) {
            return Err(ScrollingError::ScrollNodeAlreadyExists(descriptor.id));
        }
        if matches!(descriptor.kind, ScrollNodeKind::RootViewport(_)) && descriptor.parent.is_some()
        {
            return Err(ScrollingError::InvalidParameter(
                "RootViewportNode cannot have a parent scroll node",
            ));
        }
        if let Some(parent_id) = descriptor.parent {
            if !self.nodes.contains_key(&parent_id) {
                return Err(ScrollingError::UnknownScrollNode(parent_id));
            }
            if let Some(parent_entry) = self.nodes.get_mut(&parent_id) {
                parent_entry.children.push(descriptor.id);
            }
        } else {
            self.roots.push(descriptor.id);
        }

        self.nodes.insert(
            descriptor.id,
            ScrollNodeEntry {
                owner_process: descriptor.owner_process,
                parent: descriptor.parent,
                children: Vec::new(),
                kind: descriptor.kind,
                scroll_offset: Vec2::ZERO,
                animation: None,
                last_input_timestamp: None,
                attached_layer: None,
                last_committed_offset: None,
                last_committed_transform: None,
                dirty: true,
            },
        );
        Ok(())
    }

    /// Updates the kind/geometry of an existing scroll node and re-clamps its scroll offset
    /// if its bounds shrank under [`OverscrollBehavior::Clamp`].
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownScrollNode`] or [`ScrollingError::InvalidParameter`].
    pub fn update_node_kind(
        &mut self,
        id: ScrollNodeId,
        kind: ScrollNodeKind,
    ) -> Result<(), ScrollingError> {
        kind.validate()?;
        let entry = self
            .nodes
            .get_mut(&id)
            .ok_or(ScrollingError::UnknownScrollNode(id))?;
        if matches!(kind, ScrollNodeKind::RootViewport(_)) && entry.parent.is_some() {
            return Err(ScrollingError::InvalidParameter(
                "RootViewportNode cannot have a parent scroll node",
            ));
        }
        entry.kind = kind;
        if let Some(bounds) = kind.scroll_bounds() {
            if matches!(kind.overscroll_behavior(), Some(OverscrollBehavior::Clamp)) {
                entry.scroll_offset = bounds.clamp(entry.scroll_offset);
            }
        } else {
            entry.scroll_offset = Vec2::ZERO;
            entry.animation = None;
        }
        self.mark_subtree_dirty(id);
        Ok(())
    }

    /// Reparents `id` under `new_parent`, rejecting any operation that would create a cycle.
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownScrollNode`], [`ScrollingError::ScrollCycleDetected`],
    /// or [`ScrollingError::InvalidParameter`].
    pub fn reparent_node(
        &mut self,
        id: ScrollNodeId,
        new_parent: Option<ScrollNodeId>,
    ) -> Result<(), ScrollingError> {
        let (old_parent, is_root_viewport) = {
            let entry = self
                .nodes
                .get(&id)
                .ok_or(ScrollingError::UnknownScrollNode(id))?;
            (
                entry.parent,
                matches!(entry.kind, ScrollNodeKind::RootViewport(_)),
            )
        };
        if is_root_viewport && new_parent.is_some() {
            return Err(ScrollingError::InvalidParameter(
                "RootViewportNode cannot have a parent scroll node",
            ));
        }
        if let Some(parent_id) = new_parent {
            if !self.nodes.contains_key(&parent_id) {
                return Err(ScrollingError::UnknownScrollNode(parent_id));
            }
            if self.would_create_cycle(parent_id, id) {
                return Err(ScrollingError::ScrollCycleDetected {
                    parent: parent_id,
                    child: id,
                });
            }
        }
        if old_parent == new_parent {
            return Ok(());
        }

        match old_parent {
            Some(old_id) => {
                if let Some(old_entry) = self.nodes.get_mut(&old_id) {
                    old_entry.children.retain(|&child| child != id);
                }
            }
            None => {
                self.roots.retain(|&root| root != id);
            }
        }
        match new_parent {
            Some(new_id) => {
                if let Some(new_entry) = self.nodes.get_mut(&new_id) {
                    new_entry.children.push(id);
                }
            }
            None => {
                self.roots.push(id);
            }
        }
        if let Some(entry) = self.nodes.get_mut(&id) {
            entry.parent = new_parent;
        }
        self.mark_subtree_dirty(id);
        Ok(())
    }

    /// Removes a scroll node, detaching any direct children cleanly.
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownScrollNode`] if `id` does not exist.
    pub fn remove_node(&mut self, id: ScrollNodeId) -> Result<(), ScrollingError> {
        let removed = self
            .nodes
            .remove(&id)
            .ok_or(ScrollingError::UnknownScrollNode(id))?;
        match removed.parent {
            Some(parent_id) => {
                if let Some(parent_entry) = self.nodes.get_mut(&parent_id) {
                    parent_entry.children.retain(|&child| child != id);
                }
            }
            None => {
                self.roots.retain(|&root| root != id);
            }
        }
        for child_id in removed.children {
            if let Some(child_entry) = self.nodes.get_mut(&child_id) {
                child_entry.parent = None;
                if !self.roots.contains(&child_id) {
                    self.roots.push(child_id);
                }
            }
            self.mark_subtree_dirty(child_id);
        }
        Ok(())
    }

    /// Removes all scroll nodes owned by a crashed `WebContent` process.
    pub fn revoke_process(&mut self, owner_process: WebContentProcessId) -> usize {
        let doomed: Vec<ScrollNodeId> = self
            .nodes
            .iter()
            .filter_map(|(&id, entry)| (entry.owner_process == owner_process).then_some(id))
            .collect();
        let removed_count = doomed.len();
        for id in doomed {
            let _ = self.remove_node(id);
        }
        debug!(
            %owner_process,
            removed_scroll_nodes = removed_count,
            "revoked crashed WebContent process scroll nodes"
        );
        removed_count
    }

    /// Attaches a [`CompositorLayerId`] directly to a scroll node for standalone
    /// [`ScrollingTree::commit_to_compositor`] usage.
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownScrollNode`] if `node` does not exist.
    pub fn bind_layer(
        &mut self,
        node: ScrollNodeId,
        layer: Option<CompositorLayerId>,
    ) -> Result<(), ScrollingError> {
        let entry = self
            .nodes
            .get_mut(&node)
            .ok_or(ScrollingError::UnknownScrollNode(node))?;
        entry.attached_layer = layer;
        entry.last_committed_offset = None;
        entry.last_committed_transform = None;
        entry.dirty = true;
        Ok(())
    }

    /// Returns the kind of `node`.
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownScrollNode`] if `node` does not exist.
    pub fn node_kind(&self, node: ScrollNodeId) -> Result<ScrollNodeKind, ScrollingError> {
        self.nodes
            .get(&node)
            .map(|entry| entry.kind)
            .ok_or(ScrollingError::UnknownScrollNode(node))
    }

    /// Returns the current scroll offset of a scrollable node.
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownScrollNode`] or [`ScrollingError::NodeNotScrollable`].
    pub fn scroll_offset(&self, node: ScrollNodeId) -> Result<Vec2, ScrollingError> {
        let entry = self
            .nodes
            .get(&node)
            .ok_or(ScrollingError::UnknownScrollNode(node))?;
        if entry.kind.scroll_bounds().is_none() {
            return Err(ScrollingError::NodeNotScrollable(node));
        }
        Ok(entry.scroll_offset)
    }

    /// Returns the clamped `[min, max]` scroll bounds of a scrollable node.
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownScrollNode`] or [`ScrollingError::NodeNotScrollable`].
    pub fn scroll_bounds(&self, node: ScrollNodeId) -> Result<ScrollBounds, ScrollingError> {
        let entry = self
            .nodes
            .get(&node)
            .ok_or(ScrollingError::UnknownScrollNode(node))?;
        entry
            .kind
            .scroll_bounds()
            .ok_or(ScrollingError::NodeNotScrollable(node))
    }

    /// Returns the current fling or spring velocity of a scrollable node (`Vec2::ZERO` at rest).
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownScrollNode`] or [`ScrollingError::NodeNotScrollable`].
    pub fn scroll_velocity(&self, node: ScrollNodeId) -> Result<Vec2, ScrollingError> {
        let entry = self
            .nodes
            .get(&node)
            .ok_or(ScrollingError::UnknownScrollNode(node))?;
        if entry.kind.scroll_bounds().is_none() {
            return Err(ScrollingError::NodeNotScrollable(node));
        }
        Ok(entry
            .animation
            .map_or(Vec2::ZERO, |animation| animation.velocity))
    }

    /// Returns `true` when any scroll node has an active fling or overscroll spring animation.
    pub fn is_animating(&self) -> bool {
        self.nodes.values().any(|entry| entry.animation.is_some())
    }

    /// Directly sets a scrollable node's scroll offset (clamped when [`OverscrollBehavior::Clamp`],
    /// or bounded by `max_overscroll` when [`OverscrollBehavior::RubberBand`]) and stops any
    /// running fling on that node.
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownScrollNode`], [`ScrollingError::NodeNotScrollable`],
    /// or [`ScrollingError::InvalidParameter`].
    pub fn set_scroll_offset(
        &mut self,
        node: ScrollNodeId,
        offset: Vec2,
    ) -> Result<Vec2, ScrollingError> {
        validate_vec2(offset, "scroll offset")?;
        let entry = self
            .nodes
            .get_mut(&node)
            .ok_or(ScrollingError::UnknownScrollNode(node))?;
        let bounds = entry
            .kind
            .scroll_bounds()
            .ok_or(ScrollingError::NodeNotScrollable(node))?;
        let behavior = entry
            .kind
            .overscroll_behavior()
            .ok_or(ScrollingError::NodeNotScrollable(node))?;

        let applied = match behavior {
            OverscrollBehavior::Clamp => bounds.clamp(offset),
            OverscrollBehavior::RubberBand { max_overscroll, .. } => Vec2::new(
                offset
                    .x
                    .clamp(bounds.min.x - max_overscroll, bounds.max.x + max_overscroll),
                offset
                    .y
                    .clamp(bounds.min.y - max_overscroll, bounds.max.y + max_overscroll),
            ),
        };
        entry.scroll_offset = applied;
        entry.animation = None;
        self.mark_subtree_dirty(node);
        Ok(applied)
    }

    /// Applies an incremental compositor scroll delta to `node` at monotonic `timestamp`,
    /// honoring clamping or smooth rubber-band overscroll resistance.
    ///
    /// If the node ends up overscrolled under [`OverscrollBehavior::RubberBand`], a
    /// spring-back animation is armed so subsequent [`Self::advance_animations`] ticks
    /// settle monotonically back to the clamped bounds once input ceases.
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownScrollNode`], [`ScrollingError::NodeNotScrollable`],
    /// [`ScrollingError::InvalidParameter`], or [`ScrollingError::NonMonotonicTimestamp`].
    pub fn apply_scroll_delta(
        &mut self,
        node: ScrollNodeId,
        delta: Vec2,
        timestamp: Duration,
    ) -> Result<Vec2, ScrollingError> {
        validate_vec2(delta, "scroll delta")?;
        let entry = self
            .nodes
            .get_mut(&node)
            .ok_or(ScrollingError::UnknownScrollNode(node))?;
        let bounds = entry
            .kind
            .scroll_bounds()
            .ok_or(ScrollingError::NodeNotScrollable(node))?;
        let behavior = entry
            .kind
            .overscroll_behavior()
            .ok_or(ScrollingError::NodeNotScrollable(node))?;

        if let Some(previous) = entry.last_input_timestamp
            && timestamp < previous
        {
            return Err(ScrollingError::NonMonotonicTimestamp {
                previous,
                timestamp,
            });
        }
        if let Some(anim) = entry.animation
            && timestamp < anim.last_timestamp
        {
            return Err(ScrollingError::NonMonotonicTimestamp {
                previous: anim.last_timestamp,
                timestamp,
            });
        }

        let new_offset = Vec2::new(
            apply_axis_delta(
                entry.scroll_offset.x,
                delta.x,
                bounds.min.x,
                bounds.max.x,
                behavior,
            ),
            apply_axis_delta(
                entry.scroll_offset.y,
                delta.y,
                bounds.min.y,
                bounds.max.y,
                behavior,
            ),
        );

        entry.scroll_offset = new_offset;
        entry.last_input_timestamp = Some(timestamp);
        if bounds.is_overscrolled(new_offset) {
            entry.animation = Some(ActiveScrollAnimation {
                velocity: Vec2::ZERO,
                last_timestamp: timestamp,
            });
        } else {
            entry.animation = None;
        }
        self.mark_subtree_dirty(node);
        trace!(%node, ?delta, ?new_offset, "applied compositor scroll delta");
        Ok(new_offset)
    }

    /// Starts a momentum fling (or overscroll spring-back when `initial_velocity` is near zero
    /// while overscrolled) on `node` at monotonic `timestamp`.
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownScrollNode`], [`ScrollingError::NodeNotScrollable`],
    /// [`ScrollingError::InvalidParameter`], or [`ScrollingError::NonMonotonicTimestamp`].
    pub fn start_fling(
        &mut self,
        node: ScrollNodeId,
        initial_velocity: Vec2,
        timestamp: Duration,
    ) -> Result<(), ScrollingError> {
        validate_vec2(initial_velocity, "fling initial_velocity")?;
        let entry = self
            .nodes
            .get_mut(&node)
            .ok_or(ScrollingError::UnknownScrollNode(node))?;
        let bounds = entry
            .kind
            .scroll_bounds()
            .ok_or(ScrollingError::NodeNotScrollable(node))?;

        if let Some(previous) = entry.last_input_timestamp
            && timestamp < previous
        {
            return Err(ScrollingError::NonMonotonicTimestamp {
                previous,
                timestamp,
            });
        }
        if let Some(anim) = entry.animation
            && timestamp < anim.last_timestamp
        {
            return Err(ScrollingError::NonMonotonicTimestamp {
                previous: anim.last_timestamp,
                timestamp,
            });
        }

        let overscrolled = bounds.is_overscrolled(entry.scroll_offset);
        let speed_sq =
            initial_velocity.x * initial_velocity.x + initial_velocity.y * initial_velocity.y;
        let threshold = self.physics.stop_velocity_threshold;

        if !overscrolled && speed_sq < threshold * threshold {
            entry.animation = None;
            entry.last_input_timestamp = Some(timestamp);
            return Ok(());
        }

        entry.animation = Some(ActiveScrollAnimation {
            velocity: initial_velocity,
            last_timestamp: timestamp,
        });
        entry.last_input_timestamp = Some(timestamp);
        debug!(%node, ?initial_velocity, overscrolled, "started compositor scroll fling");
        Ok(())
    }

    /// Advances all active fling deceleration and overscroll spring-back animations
    /// to monotonic `timestamp`.
    ///
    /// Returns `true` when at least one animation still requires another vsync tick,
    /// or `false` once every scrolling node has settled.
    ///
    /// # Errors
    /// Returns [`ScrollingError::NonMonotonicTimestamp`] if `timestamp` is earlier than
    /// any active animation's previous timestamp.
    pub fn advance_animations(&mut self, timestamp: Duration) -> Result<bool, ScrollingError> {
        for entry in self.nodes.values() {
            if let Some(anim) = entry.animation
                && timestamp < anim.last_timestamp
            {
                return Err(ScrollingError::NonMonotonicTimestamp {
                    previous: anim.last_timestamp,
                    timestamp,
                });
            }
        }

        let animated_ids: Vec<ScrollNodeId> = self
            .nodes
            .iter()
            .filter_map(|(&id, entry)| entry.animation.is_some().then_some(id))
            .collect();

        let physics = self.physics;
        let mut any_still_active = false;
        let mut moved_nodes = Vec::new();

        for id in animated_ids {
            let Some(entry) = self.nodes.get_mut(&id) else {
                continue;
            };
            let Some(anim) = entry.animation else {
                continue;
            };
            let Some(bounds) = entry.kind.scroll_bounds() else {
                entry.animation = None;
                continue;
            };
            let Some(behavior) = entry.kind.overscroll_behavior() else {
                entry.animation = None;
                continue;
            };

            let dt = timestamp.saturating_sub(anim.last_timestamp).as_secs_f64();
            if dt == 0.0 {
                any_still_active = true;
                continue;
            }

            let (new_x, vel_x, active_x) = step_axis_animation(
                entry.scroll_offset.x,
                anim.velocity.x,
                bounds.min.x,
                bounds.max.x,
                behavior,
                physics,
                dt,
            );
            let (new_y, vel_y, active_y) = step_axis_animation(
                entry.scroll_offset.y,
                anim.velocity.y,
                bounds.min.y,
                bounds.max.y,
                behavior,
                physics,
                dt,
            );

            let new_offset = Vec2::new(new_x, new_y);
            if new_offset != entry.scroll_offset {
                entry.scroll_offset = new_offset;
                moved_nodes.push(id);
            }

            if active_x || active_y {
                entry.animation = Some(ActiveScrollAnimation {
                    velocity: Vec2::new(vel_x, vel_y),
                    last_timestamp: timestamp,
                });
                any_still_active = true;
            } else {
                entry.animation = None;
            }
            entry.last_input_timestamp = Some(timestamp);
        }

        for id in moved_nodes {
            self.mark_subtree_dirty(id);
        }

        Ok(any_still_active)
    }

    /// Computes the sticky translation offset of a `StickyNode` relative to its normal-flow
    /// position in its nearest scrolling ancestor's content space.
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownScrollNode`] or [`ScrollingError::InvalidParameter`]
    /// if `node` is not a `StickyNode`.
    pub fn computed_sticky_offset(&self, node: ScrollNodeId) -> Result<Vec2, ScrollingError> {
        let entry = self
            .nodes
            .get(&node)
            .ok_or(ScrollingError::UnknownScrollNode(node))?;
        let ScrollNodeKind::Sticky(sticky) = entry.kind else {
            return Err(ScrollingError::InvalidParameter(
                "computed_sticky_offset requires a StickyNode",
            ));
        };
        let Some(scroller_id) = self.nearest_scrolling_ancestor(node) else {
            return Ok(Vec2::ZERO);
        };
        let Some(scroller) = self.nodes.get(&scroller_id) else {
            return Ok(Vec2::ZERO);
        };
        let Some(viewport_size) = scroller.kind.viewport_size() else {
            return Ok(Vec2::ZERO);
        };
        Ok(sticky.compute_offset(scroller.scroll_offset, viewport_size))
    }

    /// Computes the counter-compensation translation offset of a `FixedNode` to keep it
    /// stationary relative to the root viewport.
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownScrollNode`] or [`ScrollingError::InvalidParameter`]
    /// if `node` is not a `FixedNode`.
    pub fn computed_fixed_offset(&self, node: ScrollNodeId) -> Result<Vec2, ScrollingError> {
        let entry = self
            .nodes
            .get(&node)
            .ok_or(ScrollingError::UnknownScrollNode(node))?;
        let ScrollNodeKind::Fixed(fixed) = entry.kind else {
            return Err(ScrollingError::InvalidParameter(
                "computed_fixed_offset requires a FixedNode",
            ));
        };
        let ancestor_scroll = self.cumulative_ancestor_scroll(node);
        Ok(ancestor_scroll - fixed.layout_viewport_origin)
    }

    /// Commits only changed scroll offsets and sticky/fixed compensation transforms for
    /// scroll nodes with bound layers via [`Self::bind_layer`] in a single atomic
    /// [`CompositorTransaction`] without rebuilding any `Picture`.
    ///
    /// # Errors
    /// Returns [`ScrollingError::Compositor`] if committing the transaction fails.
    pub fn commit_to_compositor(
        &mut self,
        compositor: &PageCompositor,
    ) -> Result<CommitReport, ScrollingError> {
        let mut tx = CompositorTransaction::new();
        let mut report = CommitReport::default();
        let mut updates: Vec<(ScrollNodeId, Option<Vec2>, Option<Affine>)> = Vec::new();

        let node_ids: Vec<ScrollNodeId> = self.nodes.keys().copied().collect();
        for id in node_ids {
            let Some(entry) = self.nodes.get(&id) else {
                continue;
            };
            let Some(layer_id) = entry.attached_layer else {
                continue;
            };
            match entry.kind {
                ScrollNodeKind::RootViewport(_) | ScrollNodeKind::OverflowScroll(_) => {
                    if entry.last_committed_offset != Some(entry.scroll_offset) {
                        tx.set_scroll_offset(layer_id, entry.scroll_offset);
                        report.scroll_offsets_updated += 1;
                        updates.push((id, Some(entry.scroll_offset), None));
                    }
                }
                ScrollNodeKind::Fixed(_) => {
                    let offset = self.computed_fixed_offset(id)?;
                    let transform = Affine::translate(offset);
                    if entry.last_committed_transform != Some(transform) {
                        tx.set_transform(layer_id, transform);
                        report.transforms_updated += 1;
                        updates.push((id, None, Some(transform)));
                    }
                }
                ScrollNodeKind::Sticky(_) => {
                    let offset = self.computed_sticky_offset(id)?;
                    let transform = Affine::translate(offset);
                    if entry.last_committed_transform != Some(transform) {
                        tx.set_transform(layer_id, transform);
                        report.transforms_updated += 1;
                        updates.push((id, None, Some(transform)));
                    }
                }
            }
        }

        report.operations_committed = tx.len();
        if tx.is_empty() {
            return Ok(report);
        }

        compositor.commit(tx)?;
        for (id, committed_offset, committed_transform) in updates {
            if let Some(entry) = self.nodes.get_mut(&id) {
                if let Some(offset) = committed_offset {
                    entry.last_committed_offset = Some(offset);
                }
                if let Some(transform) = committed_transform {
                    entry.last_committed_transform = Some(transform);
                }
                entry.dirty = false;
            }
        }
        Ok(report)
    }

    fn nearest_scrolling_ancestor(&self, node: ScrollNodeId) -> Option<ScrollNodeId> {
        let mut cursor = self.nodes.get(&node)?.parent;
        while let Some(current) = cursor {
            let entry = self.nodes.get(&current)?;
            if matches!(
                entry.kind,
                ScrollNodeKind::RootViewport(_) | ScrollNodeKind::OverflowScroll(_)
            ) {
                return Some(current);
            }
            cursor = entry.parent;
        }
        None
    }

    fn cumulative_ancestor_scroll(&self, node: ScrollNodeId) -> Vec2 {
        let mut sum = Vec2::ZERO;
        let mut cursor = self.nodes.get(&node).and_then(|entry| entry.parent);
        while let Some(current) = cursor {
            let Some(entry) = self.nodes.get(&current) else {
                break;
            };
            if matches!(
                entry.kind,
                ScrollNodeKind::RootViewport(_) | ScrollNodeKind::OverflowScroll(_)
            ) {
                sum += entry.scroll_offset;
            }
            cursor = entry.parent;
        }
        sum
    }

    fn would_create_cycle(&self, parent: ScrollNodeId, child: ScrollNodeId) -> bool {
        let mut cursor = Some(parent);
        while let Some(current) = cursor {
            if current == child {
                return true;
            }
            cursor = self.nodes.get(&current).and_then(|entry| entry.parent);
        }
        false
    }

    fn mark_subtree_dirty(&mut self, root: ScrollNodeId) {
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            if let Some(entry) = self.nodes.get_mut(&id) {
                entry.dirty = true;
                stack.extend(entry.children.iter().copied());
            }
        }
    }

    fn clear_dirty_flags(&mut self) {
        for entry in self.nodes.values_mut() {
            entry.dirty = false;
        }
    }
}

/// Backing content attached to a [`CompositedLayerTree`] node.
#[derive(Clone, Debug)]
pub enum LayerBackingContent {
    /// No backing content (container layer).
    None,
    /// Retained vector display list (`cherenkov::Picture`).
    Picture(Picture),
    /// Zero-copy external RGB(A) GPU texture frame.
    ExternalRgb {
        /// Shared `wgpu::Texture` containing RGB(A) pixels.
        texture: wgpu::Texture,
        /// Premultiplied or straight/opaque alpha convention.
        alpha: RgbAlpha,
        /// Source color space description.
        color: FrameColor,
    },
    /// Zero-copy biplanar 4:2:0 YUV (`NV12` / `P010`) video frame.
    ExternalYuv {
        /// Luma plane texture.
        y_tex: wgpu::Texture,
        /// Interleaved chroma plane texture.
        uv_tex: wgpu::Texture,
        /// Video color space description.
        color: FrameColor,
        /// Optional nominal video frame rate for cadence tracking.
        source_rate: Option<FrameRate>,
    },
}

/// Visual and layout properties mirroring `WebKit`'s `GraphicsLayer`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraphicsLayerProperties {
    /// Layer bounds `(origin + size)` in parent coordinate space.
    pub bounds: Rect,
    /// Normalized transform anchor point in `bounds` (`(0.5, 0.5)` is layer center).
    pub anchor_point: Point,
    /// Local affine transform applied around `anchor_point`.
    pub transform: Affine,
    /// Layer opacity in `0.0..=1.0`.
    pub opacity: f32,
    /// Layer compositing blend mode.
    pub blend_mode: BlendMode,
    /// Clips content and descendant layers to `bounds.size()` when `true`.
    pub masks_to_bounds: bool,
    /// Optional analytic rounded-rectangle clip in layer-local space.
    pub rounded_clip: Option<RoundedRect>,
    /// Optional Gaussian layer blur radius (sigma) in pixels.
    pub blur_radius: Option<f32>,
    /// Optional backdrop blur radius (sigma) in pixels.
    pub backdrop_blur: Option<f32>,
    /// Sibling stacking order (higher values composite on top).
    pub z_order: i32,
    /// Optional attached node in [`ScrollingTree`].
    pub scroll_node: Option<ScrollNodeId>,
    /// Whether this layer participates in [`CompositedLayerTree::hit_test`].
    pub hit_testable: bool,
}

impl Default for GraphicsLayerProperties {
    fn default() -> Self {
        Self {
            bounds: Rect::ZERO,
            anchor_point: Point::new(0.5, 0.5),
            transform: Affine::IDENTITY,
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            masks_to_bounds: false,
            rounded_clip: None,
            blur_radius: None,
            backdrop_blur: None,
            z_order: 0,
            scroll_node: None,
            hit_testable: true,
        }
    }
}

impl GraphicsLayerProperties {
    /// Creates default layer properties with the specified `bounds`.
    pub fn with_bounds(bounds: Rect) -> Self {
        Self {
            bounds,
            ..Self::default()
        }
    }

    fn validate(&self) -> Result<(), ScrollingError> {
        validate_non_inverted_rect(self.bounds, "layer bounds")?;
        validate_point(self.anchor_point, "layer anchor_point")?;
        validate_affine(self.transform)?;
        if !self.opacity.is_finite() || !(0.0..=1.0).contains(&self.opacity) {
            return Err(ScrollingError::InvalidParameter(
                "layer opacity must be finite and within 0.0..=1.0",
            ));
        }
        if let Some(rounded) = self.rounded_clip {
            validate_rounded_rect(rounded)?;
        }
        if let Some(blur) = self.blur_radius {
            validate_sigma(blur, "blur_radius")?;
        }
        if let Some(backdrop) = self.backdrop_blur {
            validate_sigma(backdrop, "backdrop_blur")?;
        }
        Ok(())
    }

    /// Computes the base local-to-parent transform from `bounds`, `anchor_point`, and `transform`.
    fn base_transform(&self) -> Affine {
        let origin = self.bounds.origin().to_vec2();
        let pivot = Vec2::new(
            self.anchor_point.x * self.bounds.width(),
            self.anchor_point.y * self.bounds.height(),
        );
        Affine::translate(origin)
            * Affine::translate(pivot)
            * self.transform
            * Affine::translate(-pivot)
    }

    fn effective_clip(&self) -> EffectiveClip {
        if let Some(rounded) = self.rounded_clip {
            EffectiveClip::RoundedRect(rounded)
        } else if self.masks_to_bounds {
            EffectiveClip::Rect(Rect::from_origin_size(Point::ZERO, self.bounds.size()))
        } else {
            EffectiveClip::None
        }
    }
}

/// Descriptor for creating a layer in [`CompositedLayerTree`].
#[derive(Debug)]
pub struct CompositedLayerDescriptor {
    /// Unique compositor layer identifier.
    pub id: CompositorLayerId,
    /// Owning `WebContent` process for crash-containment revocation.
    pub owner_process: WebContentProcessId,
    /// Parent layer (`None` attaches under the surface root).
    pub parent: Option<CompositorLayerId>,
    /// Initial `GraphicsLayer` visual and scroll properties.
    pub properties: GraphicsLayerProperties,
    /// Initial backing content (pushed once on commit, then retained by `PageCompositor`).
    pub content: LayerBackingContent,
}

impl CompositedLayerDescriptor {
    /// Creates a new layer descriptor with default properties and empty backing content.
    pub fn new(
        id: CompositorLayerId,
        owner_process: WebContentProcessId,
        parent: Option<CompositorLayerId>,
        bounds: Rect,
    ) -> Self {
        Self {
            id,
            owner_process,
            parent,
            properties: GraphicsLayerProperties::with_bounds(bounds),
            content: LayerBackingContent::None,
        }
    }

    /// Overrides the normalized transform anchor point.
    #[must_use]
    pub const fn with_anchor_point(mut self, anchor_point: Point) -> Self {
        self.properties.anchor_point = anchor_point;
        self
    }

    /// Overrides the local affine transform.
    #[must_use]
    pub const fn with_transform(mut self, transform: Affine) -> Self {
        self.properties.transform = transform;
        self
    }

    /// Overrides the layer opacity (`0.0..=1.0`).
    #[must_use]
    pub const fn with_opacity(mut self, opacity: f32) -> Self {
        self.properties.opacity = opacity;
        self
    }

    /// Overrides the layer blend mode.
    #[must_use]
    pub const fn with_blend_mode(mut self, blend_mode: BlendMode) -> Self {
        self.properties.blend_mode = blend_mode;
        self
    }

    /// Enables or disables `masks_to_bounds` clipping to `bounds.size()`.
    #[must_use]
    pub const fn with_masks_to_bounds(mut self, masks_to_bounds: bool) -> Self {
        self.properties.masks_to_bounds = masks_to_bounds;
        self
    }

    /// Sets an analytic rounded-rectangle clip in layer-local space.
    #[must_use]
    pub const fn with_rounded_clip(mut self, rounded_clip: Option<RoundedRect>) -> Self {
        self.properties.rounded_clip = rounded_clip;
        self
    }

    /// Sets a Gaussian layer blur radius in pixels.
    #[must_use]
    pub const fn with_blur_radius(mut self, blur_radius: Option<f32>) -> Self {
        self.properties.blur_radius = blur_radius;
        self
    }

    /// Sets a backdrop blur radius in pixels.
    #[must_use]
    pub const fn with_backdrop_blur(mut self, backdrop_blur: Option<f32>) -> Self {
        self.properties.backdrop_blur = backdrop_blur;
        self
    }

    /// Sets the sibling z-order.
    #[must_use]
    pub const fn with_z_order(mut self, z_order: i32) -> Self {
        self.properties.z_order = z_order;
        self
    }

    /// Attaches this layer to a node in [`ScrollingTree`].
    #[must_use]
    pub const fn with_scroll_node(mut self, scroll_node: Option<ScrollNodeId>) -> Self {
        self.properties.scroll_node = scroll_node;
        self
    }

    /// Controls whether this layer participates in [`CompositedLayerTree::hit_test`].
    #[must_use]
    pub const fn with_hit_testable(mut self, hit_testable: bool) -> Self {
        self.properties.hit_testable = hit_testable;
        self
    }

    /// Attaches a retained vector `Picture` as the layer's backing content.
    #[must_use]
    pub fn with_picture(mut self, picture: Picture) -> Self {
        self.content = LayerBackingContent::Picture(picture);
        self
    }

    /// Attaches a zero-copy external RGB(A) texture frame.
    #[must_use]
    pub fn with_external_rgb(
        mut self,
        texture: wgpu::Texture,
        alpha: RgbAlpha,
        color: FrameColor,
    ) -> Self {
        self.content = LayerBackingContent::ExternalRgb {
            texture,
            alpha,
            color,
        };
        self
    }

    /// Attaches a zero-copy biplanar 4:2:0 YUV video frame.
    #[must_use]
    pub fn with_external_yuv(
        mut self,
        y_tex: wgpu::Texture,
        uv_tex: wgpu::Texture,
        color: FrameColor,
        source_rate: Option<FrameRate>,
    ) -> Self {
        self.content = LayerBackingContent::ExternalYuv {
            y_tex,
            uv_tex,
            color,
            source_rate,
        };
        self
    }
}

/// Result returned by [`CompositedLayerTree::hit_test`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HitTestResult {
    /// Topmost hit composited layer.
    pub layer_id: CompositorLayerId,
    /// Owning `WebContent` process of `layer_id`.
    pub owner_process: WebContentProcessId,
    /// Scroll node governing `layer_id` (either its own attached scroll node or
    /// the nearest scrolling ancestor layer's scroll node).
    pub scroll_node_id: Option<ScrollNodeId>,
    /// Hit coordinates transformed into the layer's scrolled local content space.
    pub local_point: Point,
}

/// Summary returned by [`CompositedLayerTree::revoke_process`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessRevocationReport {
    /// Revoked `WebContent` process identifier.
    pub process: WebContentProcessId,
    /// Number of scroll nodes removed from [`ScrollingTree`].
    pub removed_scroll_nodes: usize,
    /// Number of composited layers removed from [`CompositedLayerTree`].
    pub removed_layers: usize,
    /// Atomic revocation report returned by [`PageCompositor::revoke_process`].
    pub compositor_report: RevokeProcessReport,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum EffectiveClip {
    None,
    Rect(Rect),
    RoundedRect(RoundedRect),
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct CommittedLayerSnapshot {
    transform: Affine,
    scroll_offset: Vec2,
    opacity: f32,
    blend_mode: BlendMode,
    clip: EffectiveClip,
    blur_radius: Option<f32>,
    backdrop_blur: Option<f32>,
}

impl CommittedLayerSnapshot {
    const INITIAL: Self = Self {
        transform: Affine::IDENTITY,
        scroll_offset: Vec2::ZERO,
        opacity: 1.0,
        blend_mode: BlendMode::Normal,
        clip: EffectiveClip::None,
        blur_radius: None,
        backdrop_blur: None,
    };
}

#[derive(Debug)]
struct LayerRecord {
    owner_process: WebContentProcessId,
    parent: Option<CompositorLayerId>,
    creation_seq: u64,
    properties: GraphicsLayerProperties,
    pending_content: Option<LayerBackingContent>,
}

#[derive(Clone, Copy, Debug)]
struct ComputedLayerMotion {
    transform: Affine,
    scroll_offset: Vec2,
}

/// Hardware compositing layer tree combining a [`ScrollingTree`] with retained
/// `WebKit`-style `GraphicsLayer` nodes, atomic [`PageCompositor`] diffing,
/// scrolled-space hit-testing, and per-process crash revocation.
#[derive(Debug)]
pub struct CompositedLayerTree {
    scrolling: ScrollingTree,
    layers: HashMap<CompositorLayerId, LayerRecord>,
    committed_layers: HashMap<CompositorLayerId, CommittedLayerSnapshot>,
    committed_children: HashMap<Option<CompositorLayerId>, Vec<CompositorLayerId>>,
    next_creation_seq: u64,
}

impl Default for CompositedLayerTree {
    fn default() -> Self {
        Self::new()
    }
}

impl CompositedLayerTree {
    /// Creates an empty composited layer tree with a default [`ScrollingTree`].
    pub fn new() -> Self {
        Self::with_scrolling_tree(ScrollingTree::new())
    }

    /// Creates an empty composited layer tree backed by `scrolling`.
    pub fn with_scrolling_tree(scrolling: ScrollingTree) -> Self {
        let mut committed_children = HashMap::new();
        committed_children.insert(None, Vec::new());
        Self {
            scrolling,
            layers: HashMap::new(),
            committed_layers: HashMap::new(),
            committed_children,
            next_creation_seq: 0,
        }
    }

    /// Returns a shared reference to the owned [`ScrollingTree`].
    pub const fn scrolling(&self) -> &ScrollingTree {
        &self.scrolling
    }

    /// Returns a mutable reference to the owned [`ScrollingTree`].
    pub const fn scrolling_mut(&mut self) -> &mut ScrollingTree {
        &mut self.scrolling
    }

    /// Returns the number of live composited layers tracked by this tree.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Returns `true` if `id` exists in this composited layer tree.
    pub fn contains_layer(&self, id: CompositorLayerId) -> bool {
        self.layers.contains_key(&id)
    }

    /// Returns a reference to the current properties of `id`.
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownLayer`] if `id` does not exist.
    pub fn layer_properties(
        &self,
        id: CompositorLayerId,
    ) -> Result<&GraphicsLayerProperties, ScrollingError> {
        self.layers
            .get(&id)
            .map(|record| &record.properties)
            .ok_or(ScrollingError::UnknownLayer(id))
    }

    /// Inserts a new scroll node into the owned [`ScrollingTree`].
    ///
    /// # Errors
    /// Returns [`ScrollingError`] if validation fails.
    pub fn add_scroll_node(
        &mut self,
        descriptor: ScrollNodeDescriptor,
    ) -> Result<(), ScrollingError> {
        self.scrolling.add_node(descriptor)
    }

    /// Applies an async compositor scroll delta to `node` at monotonic `timestamp`.
    ///
    /// # Errors
    /// Returns [`ScrollingError`] if the node is unknown/non-scrollable or inputs are invalid.
    pub fn apply_scroll_delta(
        &mut self,
        node: ScrollNodeId,
        delta: Vec2,
        timestamp: Duration,
    ) -> Result<Vec2, ScrollingError> {
        self.scrolling.apply_scroll_delta(node, delta, timestamp)
    }

    /// Starts a fling deceleration or overscroll spring-back animation on `node`.
    ///
    /// # Errors
    /// Returns [`ScrollingError`] if the node is unknown/non-scrollable or inputs are invalid.
    pub fn start_fling(
        &mut self,
        node: ScrollNodeId,
        initial_velocity: Vec2,
        timestamp: Duration,
    ) -> Result<(), ScrollingError> {
        self.scrolling
            .start_fling(node, initial_velocity, timestamp)
    }

    /// Advances all active scroll fling and overscroll spring-back animations to `timestamp`.
    ///
    /// Returns `true` when another vsync tick is required.
    ///
    /// # Errors
    /// Returns [`ScrollingError::NonMonotonicTimestamp`] if `timestamp` moves backwards.
    pub fn advance_animations(&mut self, timestamp: Duration) -> Result<bool, ScrollingError> {
        self.scrolling.advance_animations(timestamp)
    }

    /// Adds a composited layer to the tree.
    ///
    /// # Errors
    /// Returns [`ScrollingError`] if the layer ID already exists, the parent layer or
    /// attached scroll node is unknown, or any layer property is invalid.
    pub fn add_layer(
        &mut self,
        descriptor: CompositedLayerDescriptor,
    ) -> Result<(), ScrollingError> {
        descriptor.properties.validate()?;
        if self.layers.contains_key(&descriptor.id) {
            return Err(ScrollingError::LayerAlreadyExists(descriptor.id));
        }
        if let Some(parent_id) = descriptor.parent
            && !self.layers.contains_key(&parent_id)
        {
            return Err(ScrollingError::UnknownLayer(parent_id));
        }
        if let Some(scroll_node_id) = descriptor.properties.scroll_node
            && !self.scrolling.contains_node(scroll_node_id)
        {
            return Err(ScrollingError::UnknownScrollNode(scroll_node_id));
        }

        let seq = self.next_creation_seq;
        self.next_creation_seq = self.next_creation_seq.wrapping_add(1);

        let pending_content = match descriptor.content {
            LayerBackingContent::None => None,
            other => Some(other),
        };

        self.layers.insert(
            descriptor.id,
            LayerRecord {
                owner_process: descriptor.owner_process,
                parent: descriptor.parent,
                creation_seq: seq,
                properties: descriptor.properties,
                pending_content,
            },
        );
        Ok(())
    }

    /// Updates the visual/scroll properties of an existing composited layer without
    /// touching its retained backing content.
    ///
    /// # Errors
    /// Returns [`ScrollingError`] if `id` or its attached `scroll_node` is unknown, or any
    /// property fails validation.
    pub fn update_layer_properties(
        &mut self,
        id: CompositorLayerId,
        properties: GraphicsLayerProperties,
    ) -> Result<(), ScrollingError> {
        properties.validate()?;
        if let Some(scroll_node_id) = properties.scroll_node
            && !self.scrolling.contains_node(scroll_node_id)
        {
            return Err(ScrollingError::UnknownScrollNode(scroll_node_id));
        }
        let record = self
            .layers
            .get_mut(&id)
            .ok_or(ScrollingError::UnknownLayer(id))?;
        record.properties = properties;
        Ok(())
    }

    /// Stages new backing content (`Picture`, `ExternalRgb`, `ExternalYuv`, or `None`)
    /// to be committed to `PageCompositor` on the next [`Self::commit_to_compositor`].
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownLayer`] if `id` does not exist.
    pub fn set_layer_content(
        &mut self,
        id: CompositorLayerId,
        content: LayerBackingContent,
    ) -> Result<(), ScrollingError> {
        let record = self
            .layers
            .get_mut(&id)
            .ok_or(ScrollingError::UnknownLayer(id))?;
        record.pending_content = Some(content);
        Ok(())
    }

    /// Reparents `id` under `new_parent`, rejecting cycles atomically.
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownLayer`] or [`ScrollingError::LayerCycleDetected`].
    pub fn reparent_layer(
        &mut self,
        id: CompositorLayerId,
        new_parent: Option<CompositorLayerId>,
    ) -> Result<(), ScrollingError> {
        if !self.layers.contains_key(&id) {
            return Err(ScrollingError::UnknownLayer(id));
        }
        if let Some(parent_id) = new_parent {
            if !self.layers.contains_key(&parent_id) {
                return Err(ScrollingError::UnknownLayer(parent_id));
            }
            if self.would_create_layer_cycle(parent_id, id) {
                return Err(ScrollingError::LayerCycleDetected {
                    parent: parent_id,
                    child: id,
                });
            }
        }
        if let Some(record) = self.layers.get_mut(&id) {
            record.parent = new_parent;
        }
        Ok(())
    }

    /// Removes `id` from the composited layer tree, detaching any direct children to root.
    ///
    /// # Errors
    /// Returns [`ScrollingError::UnknownLayer`] if `id` does not exist.
    pub fn remove_layer(&mut self, id: CompositorLayerId) -> Result<(), ScrollingError> {
        if self.layers.remove(&id).is_none() {
            return Err(ScrollingError::UnknownLayer(id));
        }
        for record in self.layers.values_mut() {
            if record.parent == Some(id) {
                record.parent = None;
            }
        }
        Ok(())
    }

    /// Atomically revokes all scroll nodes, composited layers, and GPU frame producers
    /// owned by a crashed `WebContent` process.
    ///
    /// Local scroll nodes and composited layers owned by `owner_process` are always
    /// purged before forwarding to [`PageCompositor::revoke_process`], so a disconnected
    /// compositor never leaks crashed-process state locally.
    ///
    /// # Errors
    /// Returns [`ScrollingError::Compositor`] if the compositor worker has disconnected.
    pub fn revoke_process(
        &mut self,
        owner_process: WebContentProcessId,
        compositor: &PageCompositor,
    ) -> Result<ProcessRevocationReport, ScrollingError> {
        let removed_scroll_nodes = self.scrolling.revoke_process(owner_process);

        let doomed: HashSet<CompositorLayerId> = self
            .layers
            .iter()
            .filter_map(|(&id, record)| (record.owner_process == owner_process).then_some(id))
            .collect();
        let removed_layers = doomed.len();

        for &id in &doomed {
            self.layers.remove(&id);
            self.committed_layers.remove(&id);
            self.committed_children.remove(&Some(id));
        }
        for siblings in self.committed_children.values_mut() {
            siblings.retain(|child_id| !doomed.contains(child_id));
        }
        for record in self.layers.values_mut() {
            if let Some(parent_id) = record.parent
                && doomed.contains(&parent_id)
            {
                record.parent = None;
            }
            if let Some(scroll_id) = record.properties.scroll_node
                && !self.scrolling.contains_node(scroll_id)
            {
                record.properties.scroll_node = None;
            }
        }

        let compositor_report = compositor.revoke_process(owner_process)?;

        let report = ProcessRevocationReport {
            process: owner_process,
            removed_scroll_nodes,
            removed_layers,
            compositor_report,
        };
        debug!(
            %owner_process,
            removed_scroll_nodes,
            removed_layers,
            compositor_removed = compositor_report.removed_layers,
            retired_producers = compositor_report.retired_frame_producers,
            "revoked crashed WebContent process across scrolling and composited layer trees"
        );
        Ok(report)
    }

    /// Diffs the current scrolling and composited layer tree state against the last
    /// committed snapshot and pushes ONLY changed operations into a single atomic
    /// [`CompositorTransaction`].
    ///
    /// Async scroll and animation commits never rebuild or resend unchanged `Picture`s.
    ///
    /// # Errors
    /// Returns [`ScrollingError::Compositor`] if the transaction fails validation or the
    /// compositor worker has disconnected.
    #[expect(
        clippy::too_many_lines,
        reason = "single atomic diff builder keeps creation, ordering, property, and shadow-state updates consistent"
    )]
    pub fn commit_to_compositor(
        &mut self,
        compositor: &PageCompositor,
    ) -> Result<CommitReport, ScrollingError> {
        let mut tx = CompositorTransaction::new();
        let mut report = CommitReport::default();

        let desired_children = self.compute_sorted_children_map();
        let topo_order = self.topological_layer_order(&desired_children);
        let motions = self.compute_all_layer_motions(&topo_order);

        let mut projected_children = self.committed_children.clone();
        let mut next_committed_layers = self.committed_layers.clone();

        // 1. Remove layers no longer present in the desired tree.
        let removed_ids: Vec<CompositorLayerId> = self
            .committed_layers
            .keys()
            .copied()
            .filter(|id| !self.layers.contains_key(id))
            .collect();
        for id in removed_ids {
            tx.remove_layer(id);
            report.layers_removed += 1;
            next_committed_layers.remove(&id);
            projected_children.remove(&Some(id));
            for siblings in projected_children.values_mut() {
                siblings.retain(|&child| child != id);
            }
        }

        // 2. Create newly added layers in topological parent-before-child order.
        for &id in &topo_order {
            if let Entry::Vacant(slot) = next_committed_layers.entry(id) {
                let record = &self.layers[&id];
                tx.create_layer(id, record.owner_process, record.parent);
                report.layers_created += 1;
                slot.insert(CommittedLayerSnapshot::INITIAL);
                projected_children
                    .entry(record.parent)
                    .or_default()
                    .push(id);
                projected_children.entry(Some(id)).or_default();
            }
        }

        // 3. Synchronize child z-ordering and reparenting only where order differs.
        let mut parents_to_check: Vec<Option<CompositorLayerId>> =
            Vec::with_capacity(topo_order.len() + 1);
        parents_to_check.push(None);
        for &id in &topo_order {
            parents_to_check.push(Some(id));
        }

        for parent in parents_to_check {
            let desired = desired_children.get(&parent).map_or(&[][..], Vec::as_slice);
            let current = projected_children
                .get(&parent)
                .map_or(&[][..], Vec::as_slice);
            if current != desired {
                tx.set_children_order(parent, desired.to_vec());
                report.children_orders_updated += 1;
                for &child in desired {
                    for (other_parent, siblings) in &mut projected_children {
                        if *other_parent != parent {
                            siblings.retain(|&c| c != child);
                        }
                    }
                }
                projected_children.insert(parent, desired.to_vec());
            }
        }

        // 4. Diff per-layer visual properties, scroll offsets, and staged content.
        // Clone staged content into the transaction and only clear `pending_content`
        // after `compositor.commit(tx)` succeeds so retries never lose staged updates.
        let mut staged_content_ids: Vec<CompositorLayerId> = Vec::new();
        for &id in &topo_order {
            let Some(record) = self.layers.get(&id) else {
                continue;
            };
            let motion = motions[&id];
            let effective_clip = record.properties.effective_clip();
            let desired_snapshot = CommittedLayerSnapshot {
                transform: motion.transform,
                scroll_offset: motion.scroll_offset,
                opacity: record.properties.opacity,
                blend_mode: record.properties.blend_mode,
                clip: effective_clip,
                blur_radius: record.properties.blur_radius,
                backdrop_blur: record.properties.backdrop_blur,
            };
            let committed = next_committed_layers
                .get(&id)
                .copied()
                .unwrap_or(CommittedLayerSnapshot::INITIAL);

            if desired_snapshot.transform != committed.transform {
                tx.set_transform(id, desired_snapshot.transform);
                report.transforms_updated += 1;
            }
            if desired_snapshot.scroll_offset != committed.scroll_offset {
                tx.set_scroll_offset(id, desired_snapshot.scroll_offset);
                report.scroll_offsets_updated += 1;
            }
            if desired_snapshot.opacity.to_bits() != committed.opacity.to_bits() {
                tx.set_opacity(id, desired_snapshot.opacity);
            }
            if desired_snapshot.blend_mode != committed.blend_mode {
                tx.set_blend_mode(id, desired_snapshot.blend_mode);
            }
            if desired_snapshot.clip != committed.clip {
                match desired_snapshot.clip {
                    EffectiveClip::None => {
                        tx.set_clip_rect(id, None);
                    }
                    EffectiveClip::Rect(rect) => {
                        tx.set_clip_rect(id, Some(rect));
                    }
                    EffectiveClip::RoundedRect(rounded) => {
                        tx.set_clip_rounded_rect(id, Some(rounded));
                    }
                }
                report.clips_updated += 1;
            }
            if option_f32_bits(desired_snapshot.blur_radius)
                != option_f32_bits(committed.blur_radius)
            {
                tx.set_blur_filter(id, desired_snapshot.blur_radius);
            }
            if option_f32_bits(desired_snapshot.backdrop_blur)
                != option_f32_bits(committed.backdrop_blur)
            {
                tx.set_backdrop_blur(id, desired_snapshot.backdrop_blur);
            }
            if let Some(content) = record.pending_content.as_ref() {
                match content.clone() {
                    LayerBackingContent::None => {
                        tx.clear_content(id);
                    }
                    LayerBackingContent::Picture(picture) => {
                        tx.set_picture(id, picture);
                    }
                    LayerBackingContent::ExternalRgb {
                        texture,
                        alpha,
                        color,
                    } => {
                        tx.attach_external_rgb_frame(id, texture, alpha, color);
                    }
                    LayerBackingContent::ExternalYuv {
                        y_tex,
                        uv_tex,
                        color,
                        source_rate,
                    } => {
                        tx.attach_external_yuv_frame(id, y_tex, uv_tex, color, source_rate);
                    }
                }
                staged_content_ids.push(id);
                report.contents_updated += 1;
            }

            next_committed_layers.insert(id, desired_snapshot);
        }

        report.operations_committed = tx.len();
        if tx.is_empty() {
            self.scrolling.clear_dirty_flags();
            return Ok(report);
        }

        compositor.commit(tx)?;
        for id in staged_content_ids {
            if let Some(record) = self.layers.get_mut(&id) {
                record.pending_content = None;
            }
        }
        self.committed_layers = next_committed_layers;
        self.committed_children = desired_children;
        self.scrolling.clear_dirty_flags();
        trace!(?report, "committed atomic composited layer tree diff");
        Ok(report)
    }

    /// Performs scrolled-space hit-testing at `viewport_point`, returning the topmost
    /// hit layer, its owning scroll node, and coordinates in that layer's local space.
    ///
    /// Respects z-order, scroll offsets, `position: sticky` and `position: fixed`
    /// positioning, arbitrary invertible affine transforms, `masks_to_bounds`, and
    /// `rounded_clip` clipping.
    pub fn hit_test(&self, viewport_point: Point) -> Option<HitTestResult> {
        if !viewport_point.x.is_finite() || !viewport_point.y.is_finite() {
            return None;
        }
        let children_map = self.compute_sorted_children_map();
        let topo_order = self.topological_layer_order(&children_map);
        let motions = self.compute_all_layer_motions(&topo_order);

        let root_children = children_map.get(&None)?;
        for &child_id in root_children.iter().rev() {
            if let Some(hit) = self.hit_test_subtree(
                child_id,
                viewport_point,
                Affine::IDENTITY,
                None,
                &children_map,
                &motions,
            ) {
                return Some(hit);
            }
        }
        None
    }

    fn hit_test_subtree(
        &self,
        layer_id: CompositorLayerId,
        viewport_point: Point,
        parent_content_to_viewport: Affine,
        inherited_scroll_node: Option<ScrollNodeId>,
        children_map: &HashMap<Option<CompositorLayerId>, Vec<CompositorLayerId>>,
        motions: &HashMap<CompositorLayerId, ComputedLayerMotion>,
    ) -> Option<HitTestResult> {
        let record = self.layers.get(&layer_id)?;
        let motion = motions.get(&layer_id)?;

        let layer_to_viewport = parent_content_to_viewport * motion.transform;
        if layer_to_viewport.determinant().abs() < SINGULAR_DETERMINANT_EPSILON {
            return None;
        }
        let layer_space_point = layer_to_viewport.inverse() * viewport_point;

        // Clip check in layer-own space (before scroll_offset applies to content/children).
        match record.properties.effective_clip() {
            EffectiveClip::None => {}
            EffectiveClip::Rect(rect) => {
                if !rect.contains(layer_space_point) {
                    return None;
                }
            }
            EffectiveClip::RoundedRect(rounded) => {
                if !point_in_rounded_rect(layer_space_point, rounded) {
                    return None;
                }
            }
        }

        let content_to_viewport = layer_to_viewport * Affine::translate(-motion.scroll_offset);
        let effective_scroll_node = record.properties.scroll_node.or(inherited_scroll_node);

        // Descend front-to-back (reverse paint order).
        if let Some(children) = children_map.get(&Some(layer_id)) {
            for &child_id in children.iter().rev() {
                if let Some(hit) = self.hit_test_subtree(
                    child_id,
                    viewport_point,
                    content_to_viewport,
                    effective_scroll_node,
                    children_map,
                    motions,
                ) {
                    return Some(hit);
                }
            }
        }

        if !record.properties.hit_testable {
            return None;
        }

        let bounds_local = Rect::from_origin_size(Point::ZERO, record.properties.bounds.size());
        if !bounds_local.contains(layer_space_point) {
            return None;
        }

        let local_point = layer_space_point + motion.scroll_offset;
        Some(HitTestResult {
            layer_id,
            owner_process: record.owner_process,
            scroll_node_id: effective_scroll_node,
            local_point,
        })
    }

    fn compute_sorted_children_map(
        &self,
    ) -> HashMap<Option<CompositorLayerId>, Vec<CompositorLayerId>> {
        let mut children: HashMap<Option<CompositorLayerId>, Vec<CompositorLayerId>> =
            HashMap::with_capacity(self.layers.len() + 1);
        children.insert(None, Vec::new());
        for &id in self.layers.keys() {
            children.entry(Some(id)).or_default();
        }
        for (&id, record) in &self.layers {
            children.entry(record.parent).or_default().push(id);
        }
        for siblings in children.values_mut() {
            siblings.sort_by_key(|id| {
                let record = &self.layers[id];
                (record.properties.z_order, record.creation_seq)
            });
        }
        children
    }

    fn topological_layer_order(
        &self,
        children_map: &HashMap<Option<CompositorLayerId>, Vec<CompositorLayerId>>,
    ) -> Vec<CompositorLayerId> {
        let mut order = Vec::with_capacity(self.layers.len());
        let mut stack: Vec<CompositorLayerId> = children_map
            .get(&None)
            .map_or_else(Vec::new, |roots| roots.iter().rev().copied().collect());
        while let Some(id) = stack.pop() {
            order.push(id);
            if let Some(children) = children_map.get(&Some(id)) {
                stack.extend(children.iter().rev().copied());
            }
        }
        order
    }

    fn compute_all_layer_motions(
        &self,
        topo_order: &[CompositorLayerId],
    ) -> HashMap<CompositorLayerId, ComputedLayerMotion> {
        let mut motions: HashMap<CompositorLayerId, ComputedLayerMotion> =
            HashMap::with_capacity(topo_order.len());
        // Track scrolling ancestor scroll-node IDs and cumulative scroll offsets applied
        // by ancestor composited layers along each layer's path from the surface root.
        let mut applied_scroll_sum: HashMap<CompositorLayerId, Vec2> =
            HashMap::with_capacity(topo_order.len());
        let mut applied_scroller_nodes: HashMap<CompositorLayerId, HashSet<ScrollNodeId>> =
            HashMap::with_capacity(topo_order.len());

        for &id in topo_order {
            let record = &self.layers[&id];
            let parent_scroll_sum = record
                .parent
                .and_then(|parent_id| applied_scroll_sum.get(&parent_id).copied())
                .unwrap_or(Vec2::ZERO);
            let mut ancestor_scrollers = record
                .parent
                .and_then(|parent_id| applied_scroller_nodes.get(&parent_id).cloned())
                .unwrap_or_default();

            let base = record.properties.base_transform();
            let mut effective_transform = base;
            let mut effective_scroll_offset = Vec2::ZERO;

            if let Some(scroll_id) = record.properties.scroll_node
                && let Some(scroll_entry) = self.scrolling.nodes.get(&scroll_id)
            {
                match scroll_entry.kind {
                    ScrollNodeKind::RootViewport(_) | ScrollNodeKind::OverflowScroll(_) => {
                        effective_scroll_offset = scroll_entry.scroll_offset;
                    }
                    ScrollNodeKind::Fixed(fixed) => {
                        let compensation = parent_scroll_sum - fixed.layout_viewport_origin;
                        effective_transform = Affine::translate(compensation) * base;
                    }
                    ScrollNodeKind::Sticky(_) => {
                        let sticky_offset = self
                            .scrolling
                            .computed_sticky_offset(scroll_id)
                            .unwrap_or(Vec2::ZERO);
                        let net_offset = if let Some(scroller_id) =
                            self.scrolling.nearest_scrolling_ancestor(scroll_id)
                        {
                            if ancestor_scrollers.contains(&scroller_id) {
                                sticky_offset
                            } else {
                                let scroller_offset = self
                                    .scrolling
                                    .scroll_offset(scroller_id)
                                    .unwrap_or(Vec2::ZERO);
                                sticky_offset - scroller_offset
                            }
                        } else {
                            sticky_offset
                        };
                        effective_transform = Affine::translate(net_offset) * base;
                    }
                }
            }

            motions.insert(
                id,
                ComputedLayerMotion {
                    transform: effective_transform,
                    scroll_offset: effective_scroll_offset,
                },
            );

            let total_scroll_for_children = parent_scroll_sum + effective_scroll_offset;
            applied_scroll_sum.insert(id, total_scroll_for_children);
            if let Some(scroll_id) = record.properties.scroll_node
                && let Some(scroll_entry) = self.scrolling.nodes.get(&scroll_id)
                && matches!(
                    scroll_entry.kind,
                    ScrollNodeKind::RootViewport(_) | ScrollNodeKind::OverflowScroll(_)
                )
            {
                ancestor_scrollers.insert(scroll_id);
            }
            applied_scroller_nodes.insert(id, ancestor_scrollers);
        }

        motions
    }

    fn would_create_layer_cycle(
        &self,
        parent: CompositorLayerId,
        child: CompositorLayerId,
    ) -> bool {
        let mut cursor = Some(parent);
        while let Some(current) = cursor {
            if current == child {
                return true;
            }
            cursor = self.layers.get(&current).and_then(|record| record.parent);
        }
        false
    }
}

fn apply_axis_delta(pos: f64, delta: f64, min: f64, max: f64, behavior: OverscrollBehavior) -> f64 {
    match behavior {
        OverscrollBehavior::Clamp => (pos + delta).clamp(min, max),
        OverscrollBehavior::RubberBand {
            max_overscroll,
            resistance,
        } => {
            if delta == 0.0 {
                return pos;
            }
            let raw = pos + delta;
            if raw >= min && raw <= max {
                return raw;
            }
            if raw < min {
                // Moving past or deeper below `min`.
                if delta > 0.0 {
                    // Moving back toward `min` from negative overscroll: no resistance.
                    return raw.min(max);
                }
                let (current_overscroll, outward_delta) = if pos < min {
                    (min - pos, -delta)
                } else {
                    (0.0, min - raw)
                };
                let damping =
                    (1.0 - (current_overscroll / max_overscroll).clamp(0.0, 1.0)).max(0.0);
                let step = outward_delta * resistance * damping;
                let next_overscroll = (current_overscroll + step).min(max_overscroll);
                min - next_overscroll
            } else {
                // `raw > max`: moving past or deeper above `max`.
                if delta < 0.0 {
                    // Moving back toward `max` from positive overscroll: no resistance.
                    return raw.max(min);
                }
                let (current_overscroll, outward_delta) = if pos > max {
                    (pos - max, delta)
                } else {
                    (0.0, raw - max)
                };
                let damping =
                    (1.0 - (current_overscroll / max_overscroll).clamp(0.0, 1.0)).max(0.0);
                let step = outward_delta * resistance * damping;
                let next_overscroll = (current_overscroll + step).min(max_overscroll);
                max + next_overscroll
            }
        }
    }
}

/// Steps one axis of fling deceleration or critically damped overscroll spring-back.
/// Returns `(new_position, new_velocity, still_active)`.
fn step_axis_animation(
    pos: f64,
    vel: f64,
    min: f64,
    max: f64,
    behavior: OverscrollBehavior,
    physics: ScrollPhysicsConfig,
    dt: f64,
) -> (f64, f64, bool) {
    const EXP_UNDERFLOW_EXPONENT: f64 = 700.0;
    let is_overscrolled = pos < min || pos > max;

    if is_overscrolled {
        let bound = pos.clamp(min, max);
        let max_excursion = match behavior {
            OverscrollBehavior::Clamp => return (bound, 0.0, false),
            OverscrollBehavior::RubberBand { max_overscroll, .. } => max_overscroll,
        };

        // Critically damped spring: u'' + 2*w*u' + w^2*u = 0 around `bound`.
        // Short-circuit when `omega * dt > 700.0` so `exp(-omega * dt) == 0.0` never
        // multiplies an overflowed `b * dt` into `NaN`.
        let omega = physics.spring_omega;
        let exponent = omega * dt;
        if !exponent.is_finite() || exponent > EXP_UNDERFLOW_EXPONENT {
            return (bound, 0.0, false);
        }

        let u0 = pos - bound;
        let decay = (-exponent).exp();
        let decayed_u0 = u0 * decay;
        let decayed_vel = vel * decay;
        let decayed_b = decayed_vel + omega * decayed_u0;
        let mut u_next = decayed_u0 + decayed_b * dt;
        let mut v_next = decayed_vel - omega * decayed_b * dt;

        if !u_next.is_finite() || !v_next.is_finite() {
            return (bound, 0.0, false);
        }

        // If an inward fling carried us back across the boundary into [min, max],
        // snap cleanly onto the in-bounds side and continue decelerating if moving fast.
        if u0.signum() * u_next.signum() < 0.0 {
            let landed = (bound + u_next).clamp(min, max);
            if v_next.abs() < physics.stop_velocity_threshold {
                return (landed, 0.0, false);
            }
            return (landed, v_next, true);
        }

        if u_next.abs() > max_excursion {
            u_next = u_next.signum() * max_excursion;
            if u_next.signum() * v_next > 0.0 {
                v_next = 0.0;
            }
        }

        if u_next.abs() <= physics.spring_settle_epsilon
            && v_next.abs() <= physics.spring_velocity_epsilon
        {
            return (bound, 0.0, false);
        }

        return (bound + u_next, v_next, true);
    }

    // In-bounds analytical exponential deceleration: v(t) = v0 * exp(-k * dt).
    if vel.abs() < physics.stop_velocity_threshold {
        return (pos.clamp(min, max), 0.0, false);
    }

    let k = physics.deceleration_rate;
    let exponent = k * dt;
    let (decay, v_next) = if !exponent.is_finite() || exponent > EXP_UNDERFLOW_EXPONENT {
        (0.0, 0.0)
    } else {
        let d = (-exponent).exp();
        (d, vel * d)
    };
    let dx = (vel / k) * (1.0 - decay);
    let candidate = pos + dx;

    if !candidate.is_finite() || candidate < min || candidate > max {
        let bound = if candidate.is_nan() {
            pos.clamp(min, max)
        } else {
            candidate.clamp(min, max)
        };
        match behavior {
            OverscrollBehavior::Clamp => return (bound, 0.0, false),
            OverscrollBehavior::RubberBand {
                max_overscroll,
                resistance,
            } => {
                let excess = candidate - bound;
                let damped_excursion = if excess.is_finite() {
                    (excess * resistance).clamp(-max_overscroll, max_overscroll)
                } else {
                    vel.signum() * max_overscroll
                };
                let damped_vel = if v_next.is_finite() {
                    v_next * resistance
                } else {
                    0.0
                };
                if damped_excursion.abs() <= physics.spring_settle_epsilon
                    && damped_vel.abs() <= physics.spring_velocity_epsilon
                {
                    return (bound, 0.0, false);
                }
                return (bound + damped_excursion, damped_vel, true);
            }
        }
    }

    if !v_next.is_finite() || v_next.abs() < physics.stop_velocity_threshold {
        (candidate, 0.0, false)
    } else {
        (candidate, v_next, true)
    }
}

fn point_in_rounded_rect(point: Point, rounded: RoundedRect) -> bool {
    let rect = rounded.rect();
    if !rect.contains(point) {
        return false;
    }
    let half_w = rect.width() * 0.5;
    let half_h = rect.height() * 0.5;
    let max_r = half_w.min(half_h);
    let radii = rounded.radii();

    let tl = radii.top_left.clamp(0.0, max_r);
    if tl > 0.0 && point.x < rect.x0 + tl && point.y < rect.y0 + tl {
        let dx = point.x - (rect.x0 + tl);
        let dy = point.y - (rect.y0 + tl);
        if dx * dx + dy * dy > tl * tl {
            return false;
        }
    }

    let tr = radii.top_right.clamp(0.0, max_r);
    if tr > 0.0 && point.x > rect.x1 - tr && point.y < rect.y0 + tr {
        let dx = point.x - (rect.x1 - tr);
        let dy = point.y - (rect.y0 + tr);
        if dx * dx + dy * dy > tr * tr {
            return false;
        }
    }

    let br = radii.bottom_right.clamp(0.0, max_r);
    if br > 0.0 && point.x > rect.x1 - br && point.y > rect.y1 - br {
        let dx = point.x - (rect.x1 - br);
        let dy = point.y - (rect.y1 - br);
        if dx * dx + dy * dy > br * br {
            return false;
        }
    }

    let bl = radii.bottom_left.clamp(0.0, max_r);
    if bl > 0.0 && point.x < rect.x0 + bl && point.y > rect.y1 - bl {
        let dx = point.x - (rect.x0 + bl);
        let dy = point.y - (rect.y1 - bl);
        if dx * dx + dy * dy > bl * bl {
            return false;
        }
    }

    true
}

fn option_f32_bits(value: Option<f32>) -> Option<u32> {
    value.map(f32::to_bits)
}

fn validate_size(size: Size, _field: &'static str) -> Result<(), ScrollingError> {
    if size.width.is_finite() && size.height.is_finite() && size.width >= 0.0 && size.height >= 0.0
    {
        Ok(())
    } else {
        Err(ScrollingError::InvalidParameter(
            "size width and height must be finite and >= 0.0",
        ))
    }
}

fn validate_vec2(vec: Vec2, _field: &'static str) -> Result<(), ScrollingError> {
    if vec.x.is_finite() && vec.y.is_finite() {
        Ok(())
    } else {
        Err(ScrollingError::InvalidParameter(
            "vector components must be finite",
        ))
    }
}

fn validate_point(point: Point, _field: &'static str) -> Result<(), ScrollingError> {
    if point.x.is_finite() && point.y.is_finite() {
        Ok(())
    } else {
        Err(ScrollingError::InvalidParameter(
            "point coordinates must be finite",
        ))
    }
}

fn validate_non_inverted_rect(rect: Rect, _field: &'static str) -> Result<(), ScrollingError> {
    if rect.x0.is_finite()
        && rect.y0.is_finite()
        && rect.x1.is_finite()
        && rect.y1.is_finite()
        && rect.x1 >= rect.x0
        && rect.y1 >= rect.y0
    {
        Ok(())
    } else {
        Err(ScrollingError::InvalidParameter(
            "rectangle coordinates must be finite and non-inverted",
        ))
    }
}

fn validate_rounded_rect(rounded: RoundedRect) -> Result<(), ScrollingError> {
    validate_non_inverted_rect(rounded.rect(), "rounded_clip rect")?;
    let radii = rounded.radii();
    let all_valid = [
        radii.top_left,
        radii.top_right,
        radii.bottom_right,
        radii.bottom_left,
    ]
    .iter()
    .all(|radius| radius.is_finite() && *radius >= 0.0);
    if all_valid {
        Ok(())
    } else {
        Err(ScrollingError::InvalidParameter(
            "rounded_clip radii must be finite and >= 0.0",
        ))
    }
}

fn validate_affine(affine: Affine) -> Result<(), ScrollingError> {
    if affine.as_coeffs().iter().all(|coeff| coeff.is_finite()) {
        Ok(())
    } else {
        Err(ScrollingError::InvalidParameter(
            "affine transform coefficients must be finite",
        ))
    }
}

fn validate_sigma(sigma: f32, _field: &'static str) -> Result<(), ScrollingError> {
    if sigma.is_finite() && sigma >= 0.0 {
        Ok(())
    } else {
        Err(ScrollingError::InvalidParameter(
            "blur sigma must be finite and >= 0.0",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scroll_id(raw: u64) -> ScrollNodeId {
        ScrollNodeId::from_u64(raw).expect("non-zero scroll node id")
    }

    fn layer_id(raw: u64) -> CompositorLayerId {
        CompositorLayerId::from_u64(raw).expect("non-zero layer id")
    }

    fn process_id(raw: u64) -> WebContentProcessId {
        WebContentProcessId::from_u64(raw).expect("non-zero process id")
    }

    #[test]
    fn scroll_node_id_rejects_zero() {
        assert!(ScrollNodeId::from_u64(0).is_none());
        assert_eq!(ScrollNodeId::from_u64(9).map(ScrollNodeId::get), Some(9));
        assert_eq!(scroll_id(9).to_string(), "scroll:9");
    }

    #[test]
    fn sticky_position_clamps_inside_containing_block_on_both_axes() {
        let sticky = StickyNode::new(
            Rect::new(20.0, 40.0, 120.0, 70.0),
            Rect::new(20.0, 40.0, 300.0, 200.0),
            StickyInsets {
                top: Some(10.0),
                left: Some(15.0),
                bottom: None,
                right: None,
            },
        );
        let vp = Size::new(200.0, 200.0);

        // Normal flow before threshold.
        assert_eq!(sticky.compute_offset(Vec2::new(0.0, 0.0), vp), Vec2::ZERO);

        // Stuck to top: 10px and left: 15px.
        let stuck = sticky.compute_offset(Vec2::new(50.0, 100.0), vp);
        assert_eq!(stuck, Vec2::new(45.0, 70.0));

        // Clamped at bottom/right edge of containing block:
        // max_x = 300 - 100 = 200 -> dx = 180; max_y = 200 - 30 = 170 -> dy = 130.
        let pushed = sticky.compute_offset(Vec2::new(250.0, 220.0), vp);
        assert_eq!(pushed, Vec2::new(180.0, 130.0));
    }

    #[test]
    fn scroll_tree_rejects_cycles_and_invalid_inputs() {
        let mut tree = ScrollingTree::new();
        let proc_a = process_id(1);
        let root = scroll_id(1);
        let child_a = scroll_id(2);
        let child_b = scroll_id(3);

        tree.add_node(ScrollNodeDescriptor {
            id: root,
            owner_process: proc_a,
            parent: None,
            kind: ScrollNodeKind::RootViewport(RootViewportNode::new(
                Size::new(200.0, 200.0),
                Size::new(200.0, 800.0),
            )),
        })
        .expect("add root");
        tree.add_node(ScrollNodeDescriptor {
            id: child_a,
            owner_process: proc_a,
            parent: Some(root),
            kind: ScrollNodeKind::OverflowScroll(OverflowScrollNode::new(
                Rect::new(0.0, 0.0, 100.0, 100.0),
                Size::new(100.0, 300.0),
            )),
        })
        .expect("add child_a");
        tree.add_node(ScrollNodeDescriptor {
            id: child_b,
            owner_process: proc_a,
            parent: Some(child_a),
            kind: ScrollNodeKind::OverflowScroll(OverflowScrollNode::new(
                Rect::new(0.0, 0.0, 80.0, 80.0),
                Size::new(80.0, 200.0),
            )),
        })
        .expect("add child_b");

        assert!(matches!(
            tree.reparent_node(child_a, Some(child_a)),
            Err(ScrollingError::ScrollCycleDetected { .. })
        ));
        assert!(matches!(
            tree.reparent_node(child_a, Some(child_b)),
            Err(ScrollingError::ScrollCycleDetected { .. })
        ));
        assert!(matches!(
            tree.apply_scroll_delta(root, Vec2::new(f64::NAN, 10.0), Duration::from_millis(16)),
            Err(ScrollingError::InvalidParameter(_))
        ));
        assert!(matches!(
            tree.start_fling(
                root,
                Vec2::new(0.0, f64::INFINITY),
                Duration::from_millis(16)
            ),
            Err(ScrollingError::InvalidParameter(_))
        ));
        assert!(
            tree.apply_scroll_delta(root, Vec2::new(0.0, 10.0), Duration::from_millis(16))
                .is_ok()
        );
        assert!(matches!(
            tree.apply_scroll_delta(root, Vec2::new(0.0, 10.0), Duration::from_millis(8)),
            Err(ScrollingError::NonMonotonicTimestamp { .. })
        ));
    }

    #[test]
    fn layer_tree_rejects_cycles() {
        let mut tree = CompositedLayerTree::new();
        let proc_a = process_id(1);
        let a = layer_id(1);
        let b = layer_id(2);
        tree.add_layer(CompositedLayerDescriptor::new(
            a,
            proc_a,
            None,
            Rect::new(0.0, 0.0, 100.0, 100.0),
        ))
        .expect("add a");
        tree.add_layer(CompositedLayerDescriptor::new(
            b,
            proc_a,
            Some(a),
            Rect::new(0.0, 0.0, 50.0, 50.0),
        ))
        .expect("add b");

        assert!(matches!(
            tree.reparent_layer(a, Some(b)),
            Err(ScrollingError::LayerCycleDetected { .. })
        ));
    }

    #[test]
    fn step_axis_animation_handles_extreme_velocity_and_large_dt_without_nan() {
        let physics = ScrollPhysicsConfig::default();
        let rubber = OverscrollBehavior::RubberBand {
            max_overscroll: 80.0,
            resistance: 0.35,
        };

        // Extreme velocity + large dt in overscroll (`omega * dt > 700.0`) settles cleanly
        // without `inf * 0.0 = NaN`.
        let (pos, vel, active) =
            step_axis_animation(240.0, f64::MAX * 0.5, 0.0, 200.0, rubber, physics, 100.0);
        assert!(pos.is_finite() && vel.is_finite());
        assert!((pos - 200.0).abs() < 1e-9);
        assert!(vel.abs() < 1e-9);
        assert!(!active);

        // Extreme velocity + moderate dt in overscroll (`b * dt` would overflow unfactored).
        let (pos_mod, vel_mod, _) =
            step_axis_animation(-40.0, -1e305, 0.0, 200.0, rubber, physics, 10.0);
        assert!(pos_mod.is_finite() && vel_mod.is_finite());
        assert!((-80.0..=200.0).contains(&pos_mod));

        // Extreme velocity + tiny dt in overscroll settles cleanly without NaN.
        let (pos_tiny, vel_tiny, _) =
            step_axis_animation(240.0, f64::MAX, 0.0, 200.0, rubber, physics, 1e-3);
        assert!(pos_tiny.is_finite() && vel_tiny.is_finite());
        assert!((0.0..=280.0).contains(&pos_tiny));

        // Extreme in-bounds fling velocity with both Clamp and RubberBand stays finite.
        let (pos_clamp, vel_clamp, active_clamp) = step_axis_animation(
            50.0,
            f64::MAX,
            0.0,
            200.0,
            OverscrollBehavior::Clamp,
            physics,
            1000.0,
        );
        assert!(pos_clamp.is_finite() && vel_clamp.is_finite());
        assert!((pos_clamp - 200.0).abs() < 1e-9);
        assert!(!active_clamp);

        let (pos_rb, vel_rb, _) =
            step_axis_animation(50.0, f64::MAX, 0.0, 200.0, rubber, physics, 1000.0);
        assert!(pos_rb.is_finite() && vel_rb.is_finite());
        assert!((200.0..=280.0).contains(&pos_rb));

        // End-to-end via ScrollingTree with a huge jump in timestamp.
        let mut tree = ScrollingTree::new();
        let proc_a = process_id(1);
        let root = scroll_id(1);
        tree.add_node(ScrollNodeDescriptor {
            id: root,
            owner_process: proc_a,
            parent: None,
            kind: ScrollNodeKind::RootViewport(
                RootViewportNode::new(Size::new(100.0, 100.0), Size::new(100.0, 300.0))
                    .with_overscroll_behavior(rubber),
            ),
        })
        .expect("add root");
        tree.apply_scroll_delta(root, Vec2::new(0.0, 260.0), Duration::from_millis(16))
            .expect("drag into overscroll");
        tree.start_fling(root, Vec2::new(0.0, 1e300), Duration::from_millis(16))
            .expect("start extreme fling");
        let still_active = tree
            .advance_animations(Duration::from_secs(3600))
            .expect("advance across 1 hour");
        assert!(!still_active);
        let settled = tree.scroll_offset(root).expect("settled offset");
        assert!(settled.x.is_finite() && settled.y.is_finite());
        assert_eq!(settled, Vec2::new(0.0, 200.0));
    }
}
