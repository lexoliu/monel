//! Zero-copy GPU rendering surface bridging `monel-gpu-process` Cherenkov
//! scenes onto `WaterUI`'s [`GpuView`] (`GpuContent`).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use cherenkov_gpu::interop::SharedDevice;
use kurbo::{Size, Vec2};
use monel_gpu_process::compositor::WebContentProcessId;
use monel_gpu_process::renderer::{PageTexture, RenderSize};
use monel_gpu_process::runtime::RenderRuntime;
use monel_gpu_process::scene::{
    ColorSpace, PixelFormat, RetainedLayerCommit, RetainedLayerOp, SceneSubmission,
};
use monel_gpu_process::scrolling::{
    RootViewportNode, ScrollNodeDescriptor, ScrollNodeId, ScrollNodeKind, ScrollingTree,
};
use tracing::{error, trace, warn};
use waterui::graphics::gpu::{Context, Frame, GpuContent, RedrawHandle};

const SCROLL_DAMPING_RATE: f32 = 22.0;
const SCROLL_SNAP_EPSILON_PX: f32 = 0.25;
/// Bound on unacknowledged staged wheel deltas before speculative scrolling
/// pauses until the engine's `wheel_ack` catches up.
const MAX_STAGED_SCROLL_DELTAS: usize = 64;
/// Nominal display rate assumed before a valid timestamp pair is measured;
/// matches the headless clock's fixed pacing.
const DEFAULT_PRESENTATION_FPS: u32 = 60;
/// A timestamp pair spaced wider than this is an idle gap, not a display
/// cadence: nothing a presentation-driven compositor draws continuously is
/// slower than this bound.
const MAX_PRESENTATION_GAP: std::time::Duration = std::time::Duration::from_millis(500);

/// Nominal display rate for the current frame, or `None` when it provides no
/// trustworthy cadence: callers then keep their last valid rate. Consecutive
/// presentation timestamps win; the frame delta covers frames without a
/// timestamp pair (first frame after setup, platforms reporting none).
fn presentation_fps(
    previous: Option<std::time::Instant>,
    current: Option<std::time::Instant>,
    delta: std::time::Duration,
) -> Option<u32> {
    let cadence = match (previous, current) {
        (Some(prev), Some(now)) => now.checked_duration_since(prev)?,
        _ => delta,
    };
    if cadence.is_zero() || cadence > MAX_PRESENTATION_GAP {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let fps = (1.0 / cadence.as_secs_f64()).round().clamp(1.0, 240.0) as u32;
    Some(fps)
}

/// Scroll-root metadata exported atomically on a retained layer commit
/// (mirrors `monel_ipc::layers::ScrollRoot` without an IPC dependency).
/// The interval is normalized to the committed raster coverage intersected
/// with the document scroll bounds: `offset` is the scroll position relative
/// to the covered interval start and `extent` is the remaining covered travel
/// per axis, so clamping `offset + staged <= extent` can never reveal
/// unrasterized document space.
#[derive(Clone, Copy, Debug)]
pub struct RetainedScrollRoot {
    /// Retained layer id of the independently movable scrolled-contents layer.
    pub layer_id: u64,
    /// Authoritative scroll offset `[x, y]` in page coordinates.
    pub offset: [f64; 2],
    /// Scrollable range `[x, y]` in page coordinates.
    pub extent: [f64; 2],
}

/// One queued asynchronous-scroll update for the GPU runtime: `Set` applies a
/// staged delta to one retained layer, `Clear` revokes the staged delta.
#[derive(Clone, Copy, Debug, PartialEq)]
enum RetainedScrollSet {
    Clear,
    Set(u64, [f64; 2]),
}

/// Host-staged asynchronous scroll state for a single eligible root scroll
/// layer: a `ScrollingTree` with one [`RootViewportNode`] tracking the
/// authoritative committed offset plus every wheel delta the engine has not
/// yet acknowledged.
struct RetainedScrollGrant {
    /// Retained layer id of the scrolled-contents layer.
    layer_id: u64,
    /// Single-node scrolling tree used for bounds clamping.
    tree: ScrollingTree,
    /// The scroll node (`ScrollNodeId::from_u64(layer_id)`).
    node_id: ScrollNodeId,
    /// Authoritative offset from the latest commit's scroll-root metadata.
    base_offset: [f64; 2],
    /// Unacknowledged wheel deltas `(host envelope seq, delta)` in arrival order.
    pending: VecDeque<(u64, [f64; 2])>,
    /// Host envelope seq of the newest wheel skipped for FIFO saturation.
    /// Staging stays paused until `wheel_ack` covers that seq, so staged
    /// deltas never jump over skipped wheel events; a partial ack cannot
    /// resume it early.
    paused_through: Option<u64>,
    /// Real monotonic epoch for scroll operation timestamps.
    created_at: std::time::Instant,
}

impl RetainedScrollGrant {
    fn ts(&self) -> std::time::Duration {
        self.created_at.elapsed()
    }

    /// Current staged offset relative to `base_offset`, bounds-clamped.
    /// `None` when the grant's scroll node is gone from the tree.
    fn staged_delta(&self) -> Option<[f64; 2]> {
        let current = self.tree.scroll_offset(self.node_id).ok()?;
        Some([
            current.x - self.base_offset[0],
            current.y - self.base_offset[1],
        ])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct BlitUniforms {
    scroll_uv: [f32; 2],
    viewport_px: [f32; 2],
}

#[derive(Debug)]
enum FontCommand {
    Register {
        font_id: u64,
        data: Arc<[u8]>,
        face_index: u32,
    },
    Unregister {
        font_id: u64,
    },
}

#[derive(Debug)]
enum ImageCommand {
    Register {
        image_id: u64,
        width: u32,
        height: u32,
        bytes: Vec<u8>,
        format: PixelFormat,
        color_space: ColorSpace,
        premultiplied: bool,
    },
    Unregister {
        image_id: u64,
    },
}

#[derive(Debug)]
enum Canvas2DCommand {
    Create {
        canvas_id: u64,
        width: u32,
        height: u32,
        format: PixelFormat,
        color_space: ColorSpace,
    },
    CommitOps {
        canvas_id: u64,
        submission: SceneSubmission,
        reset: bool,
    },
    PutPixels {
        canvas_id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        pixels: Vec<u8>,
        format: PixelFormat,
        premultiplied: bool,
    },
    Readback {
        canvas_id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        format: PixelFormat,
        unpremultiplied: bool,
        reply: async_channel::Sender<Result<Vec<u8>, String>>,
    },
    Destroy {
        canvas_id: u64,
        clear_retained: bool,
        prior_commits: VecDeque<(u64, RetainedLayerCommit)>,
    },
}

/// Unobserved writes to one canvas. A pixel upload can only replace
/// earlier uploads after the most recent draw.
#[derive(Default)]
struct CanvasWrites {
    draws: Vec<usize>,
    pixels: Vec<usize>,
}

impl CanvasWrites {
    fn protect_samples(&mut self, last_draw: Option<usize>) {
        // A draw can sample any other canvas. If our latest write predates
        // it, keep those commands in the FIFO but forget their index. Doing
        // this lazily avoids visiting every canvas when a draw arrives.
        if self.pixels.last().or(self.draws.last()) < last_draw.as_ref() {
            self.draws.clear();
            self.pixels.clear();
        }
    }

    fn discard(&mut self, commands: &mut BTreeMap<usize, Canvas2DCommand>) {
        for key in self.draws.drain(..).chain(self.pixels.drain(..)) {
            commands.remove(&key);
        }
    }
}

/// Sequence keys preserve global FIFO order even when a later write
/// supersedes an earlier one in the middle of a batch.
#[derive(Default)]
struct CanvasQueue {
    commands: BTreeMap<usize, Canvas2DCommand>,
    writes: HashMap<u64, CanvasWrites>,
    last_draw: Option<usize>,
}

impl CanvasQueue {
    fn discard_writes(&mut self, canvas_id: u64) {
        if let Some(mut writes) = self.writes.remove(&canvas_id) {
            writes.protect_samples(self.last_draw);
            writes.discard(&mut self.commands);
        }
    }

    fn push(&mut self, command: Canvas2DCommand) {
        let key = self
            .commands
            .last_key_value()
            .map_or(0, |(last, _)| last + 1);
        match &command {
            Canvas2DCommand::Create { canvas_id, .. }
            | Canvas2DCommand::Readback { canvas_id, .. }
            | Canvas2DCommand::Destroy { canvas_id, .. } => {
                self.writes.remove(canvas_id);
            }
            Canvas2DCommand::CommitOps {
                canvas_id, reset, ..
            } => {
                let writes = self.writes.entry(*canvas_id).or_default();
                writes.protect_samples(self.last_draw);
                if *reset {
                    writes.discard(&mut self.commands);
                }
                writes.draws.append(&mut writes.pixels);
                writes.draws.push(key);
                self.last_draw = Some(key);
            }
            Canvas2DCommand::PutPixels {
                canvas_id,
                x,
                y,
                width,
                height,
                ..
            } => {
                let writes = self.writes.entry(*canvas_id).or_default();
                writes.protect_samples(self.last_draw);
                writes.pixels.retain(|&prior| {
                    if let Canvas2DCommand::PutPixels {
                        x: old_x,
                        y: old_y,
                        width: old_w,
                        height: old_h,
                        ..
                    } = &self.commands[&prior]
                        && rect_contains_subrect(
                            *x, *y, *width, *height, *old_x, *old_y, *old_w, *old_h,
                        )
                    {
                        self.commands.remove(&prior);
                        return false;
                    }
                    true
                });
                writes.pixels.push(key);
            }
        }
        self.commands.insert(key, command);
    }

    fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    fn drain(&mut self) -> impl Iterator<Item = Canvas2DCommand> + use<> {
        self.writes.clear();
        self.last_draw = None;
        std::mem::take(&mut self.commands).into_values()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ActiveRenderMode {
    #[default]
    FlatScene,
    RetainedLayers,
}

/// Frame update returned by [`SceneReplaySink::drain_frame_into_runtime`].
#[derive(Debug)]
pub enum DrainedFrame {
    /// Legacy flat scene submission (`CommitFrame` / `CommitFramePacked`).
    Flat(SceneSubmission),
    /// Retained compositing layer tree (`CommitLayerTree`) ready for
    /// [`RenderRuntime::render_retained_layers`].
    RetainedLayers {
        /// Device scale factor from the latest committed layer tree.
        scale: f32,
    },
}

type VsyncCallback = Arc<dyn Fn(u32) + Send + Sync>;

type DetachCallback = Arc<dyn Fn() + Send + Sync>;

#[derive(Default)]
struct VsyncState {
    demand: Option<async_channel::Sender<bool>>,
    active: bool,
    resuming: bool,
    callback: Option<VsyncCallback>,
    detach_callback: Option<DetachCallback>,
}

struct MailboxInner {
    submission: Option<SceneSubmission>,
    submission_generation: u64,
    fonts: VecDeque<FontCommand>,
    images: VecDeque<ImageCommand>,
    canvas_2d: CanvasQueue,
    retained_commits: VecDeque<(u64, RetainedLayerCommit)>,
    clear_retained_pending: bool,
    active_mode: ActiveRenderMode,
    retained_scale: f32,
    has_retained_state: bool,
    external_resources_dirty: bool,
    scroll_current: [f32; 2],
    scroll_target: [f32; 2],
    /// Async scroll grant for the current retained root scroll layer, if eligible.
    scroll_grant: Option<RetainedScrollGrant>,
    /// Live identity of the web-content process the grant's scroll nodes are
    /// owned by (`0` until the backend reports the spawned engine pid).
    scroll_process_id: u64,
    /// Latest transient scroll op to apply after the queued retained commits on
    /// the next drain.
    pending_scroll_set: Option<RetainedScrollSet>,
    viewport_px: (u32, u32),
    redraw: Option<RedrawHandle>,
    runtime: Option<Arc<RenderRuntime>>,
    vsync: VsyncState,
}

impl Default for MailboxInner {
    fn default() -> Self {
        Self {
            submission: None,
            submission_generation: 0,
            fonts: VecDeque::new(),
            images: VecDeque::new(),
            canvas_2d: CanvasQueue::default(),
            retained_commits: VecDeque::new(),
            clear_retained_pending: false,
            active_mode: ActiveRenderMode::FlatScene,
            retained_scale: 1.0,
            has_retained_state: false,
            external_resources_dirty: false,
            scroll_current: [0.0, 0.0],
            scroll_target: [0.0, 0.0],
            scroll_grant: None,
            scroll_process_id: 0,
            pending_scroll_set: None,
            viewport_px: (0, 0),
            redraw: None,
            runtime: None,
            vsync: VsyncState::default(),
        }
    }
}

impl MailboxInner {
    /// Drops the async scroll grant, queuing a clear for the GPU drain.
    fn drop_scroll_grant(&mut self) {
        if self.scroll_grant.take().is_some() {
            self.pending_scroll_set = Some(RetainedScrollSet::Clear);
        }
    }

    /// Rebuilds or rebases the async scroll grant from a commit's scroll-root
    /// metadata, dropping `wheel_ack`-acknowledged deltas and replaying the
    /// rest in FIFO order against the new authoritative offset.
    fn rebase_scroll_grant(
        &mut self,
        commit: &RetainedLayerCommit,
        wheel_ack: u64,
        scroll_root: Option<RetainedScrollRoot>,
    ) {
        let Some(desc) = scroll_root else {
            self.drop_scroll_grant();
            return;
        };
        let Some(node_id) = ScrollNodeId::from_u64(desc.layer_id) else {
            warn!(
                layer_id = desc.layer_id,
                "scroll_root carries a zero layer id; dropping scroll grant"
            );
            self.drop_scroll_grant();
            return;
        };
        let Some(owner) = WebContentProcessId::from_u64(self.scroll_process_id) else {
            warn!(
                process_id = self.scroll_process_id,
                "no live web-content process identity for scroll grant; dropping"
            );
            self.drop_scroll_grant();
            return;
        };

        // A replaced scroll layer rebuilds the grant and drops its pending
        // deltas; they staged against a dead layer and the engine re-acks
        // against the fresh one.
        let Some(mut grant) = self.grant_for_root(commit, desc, node_id, owner) else {
            self.pending_scroll_set = Some(RetainedScrollSet::Clear);
            return;
        };

        grant.base_offset = desc.offset;
        if let Err(err) = grant
            .tree
            .set_scroll_offset(node_id, Vec2::new(desc.offset[0], desc.offset[1]))
        {
            warn!(
                layer_id = desc.layer_id,
                error = %err,
                "failed to set authoritative scroll offset; dropping grant"
            );
            self.pending_scroll_set = Some(RetainedScrollSet::Clear);
            return;
        }
        while grant
            .pending
            .front()
            .is_some_and(|(seq, _)| *seq <= wheel_ack)
        {
            grant.pending.pop_front();
        }
        // Staging resumes once the ack horizon covers the last skipped wheel.
        if let Some(through) = grant.paused_through
            && wheel_ack >= through
        {
            grant.paused_through = None;
        }
        let RetainedScrollGrant {
            tree,
            pending,
            created_at,
            ..
        } = &mut grant;
        for &(_, delta) in pending.iter() {
            let ts = created_at.elapsed();
            if let Err(err) = tree.apply_scroll_delta(node_id, Vec2::new(delta[0], delta[1]), ts) {
                warn!(
                    layer_id = desc.layer_id,
                    error = %err,
                    "failed to replay unacked wheel delta; dropping grant"
                );
                self.pending_scroll_set = Some(RetainedScrollSet::Clear);
                return;
            }
        }
        let Some(staged) = grant.staged_delta() else {
            error!(
                layer_id = desc.layer_id,
                "scroll grant tree lost its node; dropping grant"
            );
            self.pending_scroll_set = Some(RetainedScrollSet::Clear);
            return;
        };
        self.scroll_grant = Some(grant);
        self.pending_scroll_set = Some(RetainedScrollSet::Set(desc.layer_id, staged));
    }

    /// Returns the grant for `desc`: the live grant rebased onto the commit's
    /// coverage when the same layer stays granted, or a freshly built grant
    /// for a new scroll layer. `None` signals a tree failure already logged;
    /// the caller queues the clear.
    fn grant_for_root(
        &mut self,
        commit: &RetainedLayerCommit,
        desc: RetainedScrollRoot,
        node_id: ScrollNodeId,
        owner: WebContentProcessId,
    ) -> Option<RetainedScrollGrant> {
        let make_node = || {
            RootViewportNode::new(
                Size::new(
                    f64::from(commit.viewport_width),
                    f64::from(commit.viewport_height),
                ),
                Size::new(
                    f64::from(commit.viewport_width) + desc.extent[0],
                    f64::from(commit.viewport_height) + desc.extent[1],
                ),
            )
        };
        match self.scroll_grant.take() {
            Some(mut grant) if grant.layer_id == desc.layer_id => {
                if let Err(err) = grant
                    .tree
                    .update_node_kind(node_id, ScrollNodeKind::RootViewport(make_node()))
                {
                    warn!(
                        layer_id = desc.layer_id,
                        error = %err,
                        "failed to rebase scroll grant tree; dropping grant"
                    );
                    return None;
                }
                Some(grant)
            }
            _ => {
                let mut tree = ScrollingTree::new();
                if let Err(err) = tree.add_node(ScrollNodeDescriptor {
                    id: node_id,
                    owner_process: owner,
                    parent: None,
                    kind: ScrollNodeKind::RootViewport(make_node()),
                }) {
                    warn!(
                        layer_id = desc.layer_id,
                        error = %err,
                        "failed to add scroll root node; dropping grant"
                    );
                    return None;
                }
                Some(RetainedScrollGrant {
                    layer_id: desc.layer_id,
                    tree,
                    node_id,
                    base_offset: [0.0, 0.0],
                    pending: VecDeque::new(),
                    paused_through: None,
                    created_at: std::time::Instant::now(),
                })
            }
        }
    }
}

/// Thread-safe sink accepting committed [`SceneSubmission`]s, retained layer
/// commits, Remote 2D Canvas commands, font/image registrations, and smooth
/// scroll targets for a [`MonelGpuSurface`].
///
/// Wave 2/3 IPC receivers and [`crate::LocalSceneBackend`] push frames into
/// this sink from any thread; `WaterUI` wakes the GPU render thread
/// automatically.
#[derive(Clone)]
pub struct SceneReplaySink {
    inner: Arc<Mutex<MailboxInner>>,
    drain_lock: Arc<Mutex<()>>,
}

impl std::fmt::Debug for SceneReplaySink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = self.inner.lock();
        match guard {
            Ok(inner) => f
                .debug_struct("SceneReplaySink")
                .field("generation", &inner.submission_generation)
                .field("viewport_px", &inner.viewport_px)
                .field("scroll_target", &inner.scroll_target)
                .finish(),
            Err(_) => f.debug_struct("SceneReplaySink").finish_non_exhaustive(),
        }
    }
}

impl Default for SceneReplaySink {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneReplaySink {
    /// Creates an empty [`SceneReplaySink`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(MailboxInner::default())),
            drain_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Attaches a shared [`RenderRuntime`] handle so asynchronous Remote 2D Canvas
    /// readbacks can flush pending canvas operations and resolve immediately even
    /// when `MonelGpuSurface::render` is not actively ticking (for example in
    /// occluded windows or headless runners).
    pub fn attach_runtime(&self, runtime: Arc<RenderRuntime>) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.runtime = Some(runtime);
        }
    }

    /// Detaches `runtime` if it is currently installed on this sink. The
    /// compare-and-take holds one mailbox lock and clears the redraw handle
    /// (its owner is gone), so a stale surface cannot clear a newer surface's
    /// redraw; the registered detach callback runs outside the lock.
    pub fn detach_runtime(&self, runtime: &Arc<RenderRuntime>) {
        let detach = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            if !inner
                .runtime
                .as_ref()
                .is_some_and(|installed| Arc::ptr_eq(installed, runtime))
            {
                return;
            }
            inner.runtime = None;
            inner.redraw = None;
            inner.vsync.detach_callback.clone()
        };
        if let Some(cb) = detach {
            cb();
        }
    }

    /// Returns `true` when a [`RenderRuntime`] handle is currently attached.
    #[must_use]
    pub fn has_attached_runtime(&self) -> bool {
        self.inner.lock().is_ok_and(|inner| inner.runtime.is_some())
    }

    /// Returns `true` when a `WaterUI` [`RedrawHandle`] is currently installed.
    #[must_use]
    pub fn has_redraw_handle(&self) -> bool {
        self.inner.lock().is_ok_and(|inner| inner.redraw.is_some())
    }

    /// Registers a non-blocking callback invoked on each presentation `VSync` while
    /// the engine has requested active display-link ticks.
    pub fn set_vsync_callback(&self, callback: Arc<dyn Fn(u32) + Send + Sync>) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.vsync.callback = Some(callback);
        }
    }

    /// Registers the callback invoked once when the presentation surface that
    /// owned the attached runtime is dropped, so the host can switch back to
    /// its explicit headless clock.
    pub fn set_detach_callback(&self, callback: Arc<dyn Fn() + Send + Sync>) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.vsync.detach_callback = Some(callback);
        }
    }

    /// Records the live identity of the web-content process that produces
    /// retained commits; scroll grants are owned by this process id (`0`
    /// disables grant arming until a real identity is known).
    pub fn set_scroll_process_id(&self, raw: u64) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.scroll_process_id = raw;
        }
    }

    /// Enables or disables hardware display-link `VSync` delivery to the engine.
    pub fn set_vsync_active(&self, active: bool) {
        let Ok(mut inner) = self.inner.lock() else {
            error!("scene replay mailbox mutex poisoned during display demand change");
            return;
        };
        let vsync = &mut inner.vsync;
        if vsync.active == active {
            return;
        }
        vsync.active = active;
        vsync.resuming = active;
        // The view needs only the latest state. A dropped view closes its
        // receiver and the next mount reads the current demand below.
        if let Some(demand) = &vsync.demand
            && demand.force_send(active).is_err()
        {
            vsync.demand = None;
        }
        trace!(active, "display demand changed");
    }

    pub(crate) fn subscribe_display(
        &self,
    ) -> Result<(bool, async_channel::Receiver<bool>), &'static str> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| "Cannot subscribe to the display clock: scene mailbox poisoned")?;
        let (tx, rx) = async_channel::bounded(1);
        inner.vsync.demand = Some(tx);
        Ok((inner.vsync.active, rx))
    }

    fn next_vsync_callback(&self) -> Option<(VsyncCallback, bool)> {
        let mut inner = self.inner.lock().ok()?;
        let vsync = &mut inner.vsync;
        if !vsync.active {
            return None;
        }
        let callback = vsync.callback.clone()?;
        Some((callback, std::mem::take(&mut vsync.resuming)))
    }

    /// Submits a completed Cherenkov flat scene for zero-copy GPU rendering,
    /// switching the active render mode back to flat-scene composition.
    pub fn submit_scene(&self, submission: SceneSubmission) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                error!("scene replay mailbox mutex poisoned during submit_scene");
                return;
            };
            inner.submission = Some(submission);
            if inner.active_mode == ActiveRenderMode::RetainedLayers || inner.has_retained_state {
                inner.retained_commits.clear();
                inner.clear_retained_pending = true;
                inner.has_retained_state = false;
            }
            inner.drop_scroll_grant();
            inner.active_mode = ActiveRenderMode::FlatScene;
            inner.submission_generation = inner.submission_generation.saturating_add(1);
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Enqueues a persistent GPU Remote 2D Canvas creation command.
    pub fn create_canvas_2d(
        &self,
        canvas_id: u64,
        width: u32,
        height: u32,
        format: PixelFormat,
        color_space: ColorSpace,
    ) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                error!("scene replay mailbox mutex poisoned during create_canvas_2d");
                return;
            };
            inner.canvas_2d.push(Canvas2DCommand::Create {
                canvas_id,
                width,
                height,
                format,
                color_space,
            });
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Enqueues an incremental (`reset == false`) or full-clear (`reset == true`)
    /// Cherenkov draw submission onto a persistent Remote 2D Canvas.
    ///
    /// A reset replaces writes to this canvas since its last readback,
    /// lifetime boundary or potential use as the source of another draw.
    pub fn commit_canvas_2d_ops(&self, canvas_id: u64, submission: SceneSubmission, reset: bool) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                error!("scene replay mailbox mutex poisoned during commit_canvas_2d_ops");
                return;
            };
            inner.canvas_2d.push(Canvas2DCommand::CommitOps {
                canvas_id,
                submission,
                reset,
            });
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Enqueues a raw pixel sub-rectangle upload (`putImageData`) into a
    /// persistent Remote 2D Canvas.
    ///
    /// Superseded earlier `PutPixels` commands for the same `canvas_id` whose
    /// rectangle is identical to or completely contained within `(x, y, width,
    /// height)` after the most recent `Create`/`CommitOps`/`Readback`/`Destroy`
    /// barrier are coalesced away so backlogged `putImageData` loops stay O(1)
    /// per canvas while preserving exact FIFO semantics across barriers.
    #[allow(clippy::too_many_arguments)]
    pub fn put_canvas_2d_pixels(
        &self,
        canvas_id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        pixels: Vec<u8>,
        format: PixelFormat,
        premultiplied: bool,
    ) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                error!("scene replay mailbox mutex poisoned during put_canvas_2d_pixels");
                return;
            };
            inner.canvas_2d.push(Canvas2DCommand::PutPixels {
                canvas_id,
                x,
                y,
                width,
                height,
                pixels,
                format,
                premultiplied,
            });
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Enqueues a FIFO GPU pixel readback (`getImageData` / `toDataURL`) for a
    /// persistent Remote 2D Canvas, waking any attached `WaterUI` surface and
    /// returning a single-shot receiver that resolves with tightly packed pixel
    /// bytes or an error string.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn request_canvas_2d_readback(
        &self,
        canvas_id: u64,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        format: PixelFormat,
        unpremultiplied: bool,
    ) -> async_channel::Receiver<Result<Vec<u8>, String>> {
        let (reply, rx) = async_channel::bounded(1);
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                let _ = reply.try_send(Err("scene replay mailbox mutex poisoned".to_owned()));
                return rx;
            };
            inner.canvas_2d.push(Canvas2DCommand::Readback {
                canvas_id,
                x,
                y,
                width,
                height,
                format,
                unpremultiplied,
                reply,
            });
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
        rx
    }

    /// Enqueues destruction after any retained pictures that can still sample
    /// the canvas. Readbacks and earlier draws can also observe the last writes.
    pub fn destroy_canvas_2d(&self, canvas_id: u64) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            if !inner.has_retained_state {
                inner.canvas_2d.discard_writes(canvas_id);
            }
            // The resource queue drains before the layer queue, including on a
            // readback flush. Do not let a destroy overtake an earlier picture.
            let prior_commits = std::mem::take(&mut inner.retained_commits);
            let clear_retained = std::mem::take(&mut inner.clear_retained_pending);
            inner.canvas_2d.push(Canvas2DCommand::Destroy {
                canvas_id,
                clear_retained,
                prior_commits,
            });
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Enqueues an atomic retained compositing layer tree commit, switching the
    /// active render mode to retained-layer composition and waking redraw.
    ///
    /// Superseded `UpdateProperties`, `UpdateContent`, and `SetChildren`
    /// mutations for the same `layer_id` in earlier queued commits are coalesced
    /// up to any `Create`/`Destroy` barrier for that layer, keeping queued
    /// memory bounded at O(live layers) even under heavy backlogs.
    ///
    /// `wheel_ack` is the highest host wheel envelope sequence the engine
    /// consumed before emitting this commit; `scroll_root` grants (or revokes
    /// with `None`) asynchronous scrolling on that commit's root scroll layer.
    /// Under the same lock the mailbox rebases its staged wheel deltas onto the
    /// commit's authoritative offset and replays only sequences > `wheel_ack`.
    pub fn submit_retained_layer_commit_with_scroll(
        &self,
        generation: u64,
        commit: RetainedLayerCommit,
        wheel_ack: u64,
        scroll_root: Option<RetainedScrollRoot>,
    ) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                error!("scene replay mailbox mutex poisoned during submit_retained_layer_commit");
                return;
            };
            inner.retained_scale = if commit.scale.is_finite() && commit.scale > 0.0 {
                commit.scale
            } else {
                1.0
            };
            inner.rebase_scroll_grant(&commit, wheel_ack, scroll_root);
            coalesce_retained_layer_commits(&mut inner.retained_commits, &commit);
            inner.retained_commits.push_back((generation, commit));
            inner.active_mode = ActiveRenderMode::RetainedLayers;
            inner.has_retained_state = true;
            inner.submission_generation = inner.submission_generation.saturating_add(1);
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Non-scrolling variant of [`Self::submit_retained_layer_commit_with_scroll`]
    /// that revokes any async scroll grant.
    pub fn submit_retained_layer_commit(&self, generation: u64, commit: RetainedLayerCommit) {
        self.submit_retained_layer_commit_with_scroll(generation, commit, 0, None);
    }

    /// Stages an incoming precise-pixel wheel delta for asynchronous scrolling.
    /// `wheel_seq` is the host envelope sequence stamped onto the corresponding
    /// `HostToEngine::Wheel` message; the delta is rebased away once a commit's
    /// `wheel_ack` covers it. No-ops while no eligible scroll root is granted
    /// or while `MAX_STAGED_SCROLL_DELTAS` remain unacknowledged.
    pub fn stage_scroll(&self, wheel_seq: u64, delta: [f64; 2]) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            let mut failed = false;
            {
                let Some(grant) = inner.scroll_grant.as_mut() else {
                    return;
                };
                if !delta[0].is_finite()
                    || !delta[1].is_finite()
                    || (delta[0] == 0.0 && delta[1] == 0.0)
                {
                    return;
                }
                // Saturation or an outstanding pause: every skipped nonzero
                // wheel extends the pause horizon to its own seq.
                if grant.pending.len() >= MAX_STAGED_SCROLL_DELTAS || grant.paused_through.is_some()
                {
                    grant.paused_through = Some(wheel_seq);
                    return;
                }
                let node_id = grant.node_id;
                let ts = grant.ts();
                grant.pending.push_back((wheel_seq, delta));
                let staged = grant
                    .tree
                    .apply_scroll_delta(node_id, Vec2::new(delta[0], delta[1]), ts)
                    .ok()
                    .and_then(|_| grant.staged_delta());
                if let Some(staged) = staged {
                    inner.pending_scroll_set = Some(RetainedScrollSet::Set(grant.layer_id, staged));
                } else {
                    error!(
                        layer_id = grant.layer_id,
                        wheel_seq,
                        "scrolling tree rejected staged wheel delta; revoking scroll grant"
                    );
                    failed = true;
                }
            }
            if failed {
                inner.drop_scroll_grant();
            }
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Revokes the async scroll grant immediately, queuing a clear on the next
    /// GPU drain. Used on navigation, resize, zoom, flat-scene mode, crash
    /// containment, and teardown so no stale grant is re-armed before a fresh
    /// commit re-grants it.
    pub fn clear_scroll_grant(&self) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            inner.drop_scroll_grant();
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Clears all retained compositing layers, queued flat scenes, and cached
    /// layer textures on the next GPU drain (used on navigation teardown, crash
    /// containment, or restart).
    pub fn clear_retained_layers(&self) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            inner.retained_commits.clear();
            inner.submission = None;
            inner.clear_retained_pending = true;
            inner.has_retained_state = false;
            inner.active_mode = ActiveRenderMode::FlatScene;
            inner.drop_scroll_grant();
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Synchronously flushes queued font, image, and Remote 2D Canvas commands
    /// (including pending readbacks) into the attached [`RenderRuntime`] in
    /// strict FIFO order.
    ///
    /// Intended to be invoked from a blocking thread pool when serving
    /// `Canvas2DReadbackRequest` so readbacks complete immediately even if
    /// `MonelGpuSurface::render` is not ticking. Returns `true` when an
    /// attached runtime was present and flushed.
    pub fn flush_attached_runtime(&self) -> bool {
        let _drain_guard = self
            .drain_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (runtime, mut fonts, mut images, mut canvas_2d) = {
            let Ok(mut inner) = self.inner.lock() else {
                return false;
            };
            let Some(rt) = inner.runtime.clone() else {
                return false;
            };
            let fonts: Vec<_> = inner.fonts.drain(..).collect();
            let images: Vec<_> = inner.images.drain(..).collect();
            let canvas_2d: Vec<_> = inner.canvas_2d.drain().collect();
            (rt, fonts, images, canvas_2d)
        };

        let mutated_scene_inputs = MonelGpuSurface::process_resource_batches(
            &runtime,
            &mut fonts,
            &mut images,
            &mut canvas_2d,
        );
        if mutated_scene_inputs {
            let redraw = {
                let Ok(mut inner) = self.inner.lock() else {
                    return true;
                };
                inner.external_resources_dirty = true;
                inner.redraw.clone()
            };
            if let Some(handle) = redraw {
                handle.request_redraw();
            }
        }
        true
    }

    /// Enqueues a font face registration for Cherenkov glyph rendering.
    pub fn register_font(&self, font_id: u64, data: impl Into<Arc<[u8]>>, face_index: u32) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                error!("scene replay mailbox mutex poisoned during register_font");
                return;
            };
            inner.fonts.push_back(FontCommand::Register {
                font_id,
                data: data.into(),
                face_index,
            });
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Enqueues font unregistration on the GPU render runtime.
    pub fn unregister_font(&self, font_id: u64) {
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        inner.fonts.push_back(FontCommand::Unregister { font_id });
    }

    /// Enqueues an image upload into Cherenkov's persistent GPU image cache.
    #[allow(clippy::too_many_arguments)]
    pub fn register_cached_image(
        &self,
        image_id: u64,
        width: u32,
        height: u32,
        bytes: Vec<u8>,
        format: PixelFormat,
        color_space: ColorSpace,
        premultiplied: bool,
    ) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                error!("scene replay mailbox mutex poisoned during register_cached_image");
                return;
            };
            let mut pending_cmd = Some(ImageCommand::Register {
                image_id,
                width,
                height,
                bytes,
                format,
                color_space,
                premultiplied,
            });
            // Coalesce repeated Register updates to the same image_id (e.g., animated
            // canvas or video frames) while preserving ordering across any intervening
            // Unregister for that image_id so background tabs or throttled surfaces
            // never accumulate unbounded frame buffers.
            for entry in inner.images.iter_mut().rev() {
                match entry {
                    ImageCommand::Register {
                        image_id: existing_id,
                        ..
                    } if *existing_id == image_id => {
                        if let Some(cmd) = pending_cmd.take() {
                            *entry = cmd;
                        }
                        break;
                    }
                    ImageCommand::Unregister {
                        image_id: existing_id,
                    } if *existing_id == image_id => {
                        break;
                    }
                    _ => {}
                }
            }
            if let Some(cmd) = pending_cmd {
                inner.images.push_back(cmd);
            }
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Removes an image from Cherenkov's GPU image cache.
    pub fn unregister_cached_image(&self, image_id: u64) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            // Drop stale pending uploads for this image_id so we never upload
            // bytes that are immediately unregistered in the same drain.
            inner.images.retain(|entry| {
                !matches!(
                    entry,
                    ImageCommand::Register {
                        image_id: existing_id,
                        ..
                    } if *existing_id == image_id
                )
            });
            let already_unregistered = inner.images.iter().any(|entry| {
                matches!(
                    entry,
                    ImageCommand::Unregister {
                        image_id: existing_id,
                    } if *existing_id == image_id
                )
            });
            if !already_unregistered {
                inner
                    .images
                    .push_back(ImageCommand::Unregister { image_id });
            }
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Sets a smooth scroll target offset in physical pixels (interpolated at 120Hz).
    pub fn set_scroll_target(&self, x: f32, y: f32) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            inner.scroll_target = [x.max(0.0), y.max(0.0)];
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Applies an incremental scroll delta in physical pixels and schedules smooth animation.
    pub fn add_scroll_delta(&self, dx: f32, dy: f32) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            let next_x = (inner.scroll_target[0] + dx).clamp(0.0, 2000.0);
            let next_y = (inner.scroll_target[1] + dy).clamp(0.0, 4000.0);
            inner.scroll_target = [next_x, next_y];
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Jumps scroll offset immediately without animation.
    pub fn set_scroll_immediate(&self, x: f32, y: f32) {
        let redraw = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            let clamped = [x.max(0.0), y.max(0.0)];
            inner.scroll_current = clamped;
            inner.scroll_target = clamped;
            inner.redraw.clone()
        };
        if let Some(handle) = redraw {
            handle.request_redraw();
        }
    }

    /// Returns the last observed physical viewport dimensions `(width, height)`.
    #[must_use]
    pub fn viewport_size(&self) -> (u32, u32) {
        self.inner.lock().map_or((0, 0), |inner| inner.viewport_px)
    }

    /// Returns the number of committed scene generations received so far.
    #[must_use]
    pub fn submission_generation(&self) -> u64 {
        self.inner
            .lock()
            .map_or(0, |inner| inner.submission_generation)
    }

    /// Returns the current smooth scroll offset `[x, y]` in pixels.
    #[must_use]
    pub fn scroll_offset(&self) -> [f32; 2] {
        self.inner
            .lock()
            .map_or([0.0, 0.0], |inner| inner.scroll_current)
    }

    /// Drains any queued font, image, Remote 2D Canvas, and retained-layer
    /// mutations into `runtime` and returns the latest flat [`SceneSubmission`]
    /// if the active mode is flat-scene and either its generation advanced past
    /// `last_generation` or any cached image/font/canvas resource updated.
    ///
    /// Used by offscreen visual end-to-end tests to replay the exact production
    /// scene stream through Cherenkov's [`RenderRuntime`].
    pub fn drain_into_runtime(
        &self,
        runtime: &RenderRuntime,
        last_generation: &mut u64,
        viewport_px: (u32, u32),
    ) -> Option<SceneSubmission> {
        match self.drain_frame_into_runtime(runtime, last_generation, viewport_px) {
            Some(DrainedFrame::Flat(submission)) => Some(submission),
            Some(DrainedFrame::RetainedLayers { .. }) | None => None,
        }
    }

    /// Drains queued font, image, Remote 2D Canvas, and retained-layer updates
    /// into `runtime` in strict FIFO order and returns either a flat
    /// [`SceneSubmission`] or a [`DrainedFrame::RetainedLayers`] signal ready
    /// for [`RenderRuntime::render_retained_layers`].
    pub fn drain_frame_into_runtime(
        &self,
        runtime: &RenderRuntime,
        last_generation: &mut u64,
        viewport_px: (u32, u32),
    ) -> Option<DrainedFrame> {
        let _drain_guard = self
            .drain_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut work = self.take_pending_updates(*last_generation, viewport_px);
        MonelGpuSurface::process_resources(runtime, &mut work);
        let needs_render = work.needs_scene_render(*last_generation, false);
        if work.generation > *last_generation {
            *last_generation = work.generation;
        }
        if !needs_render {
            return None;
        }
        match work.active_mode {
            ActiveRenderMode::FlatScene => work.submission.map(DrainedFrame::Flat),
            ActiveRenderMode::RetainedLayers => {
                work.has_retained_state
                    .then_some(DrainedFrame::RetainedLayers {
                        scale: work.retained_scale,
                    })
            }
        }
    }

    /// Discards queued font, image, canvas, retained-layer, and scene updates
    /// when no GPU surface is attached (for example in headless JS/WPT/benchmark
    /// runs without frame rendering) so Process-1 memory stays bounded.
    ///
    /// Any pending Remote 2D Canvas readback requests are failed immediately
    /// instead of waiting for a timeout.
    pub fn discard_pending_resources(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            for cmd in inner.canvas_2d.drain() {
                if let Canvas2DCommand::Readback { reply, .. } = cmd {
                    let _ = reply.try_send(Err(
                        "Remote 2D Canvas readback unavailable without a GPU runtime".to_owned(),
                    ));
                }
            }
            inner.fonts.clear();
            inner.images.clear();
            inner.retained_commits.clear();
            inner.submission = None;
            inner.external_resources_dirty = false;
            inner.drop_scroll_grant();
        }
    }

    fn install_redraw(&self, redraw: &RedrawHandle) {
        let should_wake = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            let pending = inner.submission.is_some()
                || !inner.images.is_empty()
                || !inner.fonts.is_empty()
                || !inner.canvas_2d.is_empty()
                || !inner.retained_commits.is_empty()
                || inner.pending_scroll_set.is_some()
                || inner.has_retained_state;
            inner.redraw = Some(redraw.clone());
            pending
        };
        if should_wake {
            redraw.request_redraw();
        }
    }

    fn take_pending_updates(
        &self,
        last_generation: u64,
        viewport_px: (u32, u32),
    ) -> PendingSurfaceWork {
        let Ok(mut inner) = self.inner.lock() else {
            return PendingSurfaceWork::default();
        };
        inner.viewport_px = viewport_px;
        let fonts: Vec<_> = inner.fonts.drain(..).collect();
        let images: Vec<_> = inner.images.drain(..).collect();
        let canvas_2d: Vec<_> = inner.canvas_2d.drain().collect();
        let retained_commits: Vec<_> = inner.retained_commits.drain(..).collect();
        let retained_scroll_set = inner.pending_scroll_set.take();
        let clear_retained = std::mem::take(&mut inner.clear_retained_pending);
        let external_dirty = std::mem::take(&mut inner.external_resources_dirty);
        let canvas_mutated = canvas_2d.iter().any(|cmd| {
            matches!(
                cmd,
                Canvas2DCommand::CommitOps { .. }
                    | Canvas2DCommand::PutPixels { .. }
                    | Canvas2DCommand::Destroy { .. }
            )
        });
        let resources_dirty =
            !fonts.is_empty() || !images.is_empty() || canvas_mutated || external_dirty;
        let dirty = resources_dirty
            || clear_retained
            || !retained_commits.is_empty()
            || retained_scroll_set.is_some();
        let submission = if inner.active_mode == ActiveRenderMode::FlatScene
            && (inner.submission_generation > last_generation || resources_dirty)
        {
            inner.submission.clone()
        } else {
            None
        };
        PendingSurfaceWork {
            submission,
            generation: inner.submission_generation,
            fonts,
            images,
            canvas_2d,
            retained_commits,
            retained_scroll_set,
            clear_retained,
            active_mode: inner.active_mode,
            retained_scale: inner.retained_scale,
            has_retained_state: inner.has_retained_state,
            dirty,
            scroll_current: inner.scroll_current,
            scroll_target: inner.scroll_target,
        }
    }

    fn finish_frame(&self, current: [f32; 2]) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.scroll_current = current;
        }
    }
}

struct PendingSurfaceWork {
    submission: Option<SceneSubmission>,
    generation: u64,
    fonts: Vec<FontCommand>,
    images: Vec<ImageCommand>,
    canvas_2d: Vec<Canvas2DCommand>,
    retained_commits: Vec<(u64, RetainedLayerCommit)>,
    retained_scroll_set: Option<RetainedScrollSet>,
    clear_retained: bool,
    active_mode: ActiveRenderMode,
    retained_scale: f32,
    has_retained_state: bool,
    dirty: bool,
    scroll_current: [f32; 2],
    scroll_target: [f32; 2],
}

impl Default for PendingSurfaceWork {
    fn default() -> Self {
        Self {
            submission: None,
            generation: 0,
            fonts: Vec::new(),
            images: Vec::new(),
            canvas_2d: Vec::new(),
            retained_commits: Vec::new(),
            retained_scroll_set: None,
            clear_retained: false,
            active_mode: ActiveRenderMode::FlatScene,
            retained_scale: 1.0,
            has_retained_state: false,
            dirty: false,
            scroll_current: [0.0, 0.0],
            scroll_target: [0.0, 0.0],
        }
    }
}

impl PendingSurfaceWork {
    const fn needs_scene_render(&self, last_rendered_generation: u64, resized: bool) -> bool {
        self.generation > last_rendered_generation || self.dirty || resized
    }
}

struct BlitPipeline {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_buffer: wgpu::Buffer,
    format: wgpu::TextureFormat,
}

impl BlitPipeline {
    fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("monel-waterui-blit-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/blit.wgsl").into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("monel-waterui-blit-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("monel-waterui-blit-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("monel-waterui-blit-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("monel-waterui-blit-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("monel-waterui-blit-uniforms"),
            size: std::mem::size_of::<BlitUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            bind_group_layout,
            sampler,
            uniform_buffer,
            format: target_format,
        }
    }

    fn create_bind_group(
        &self,
        device: &wgpu::Device,
        page_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("monel-waterui-blit-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(page_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
            ],
        })
    }
}

/// The mounted view owns the clock, independently of the GPU worker.
pub(crate) struct DisplayClock {
    sink: SceneReplaySink,
    last_presentation: Option<std::time::Instant>,
    /// Last valid nominal display rate; kept across frames that provide no
    /// trustworthy cadence (missing, non-increasing, or idle-gapped
    /// timestamps, zero delta) and starts at [`DEFAULT_PRESENTATION_FPS`].
    last_nominal_fps: u32,
}

impl DisplayClock {
    pub(crate) const fn new(sink: SceneReplaySink) -> Self {
        Self {
            sink,
            last_presentation: None,
            last_nominal_fps: DEFAULT_PRESENTATION_FPS,
        }
    }

    pub(crate) fn tick(
        &mut self,
        presentation: Option<std::time::Instant>,
        delta: std::time::Duration,
    ) {
        if let Some((callback, resuming)) = self.sink.next_vsync_callback() {
            // Intervals spanning idle time say nothing about display cadence,
            // even when the pause is shorter than MAX_PRESENTATION_GAP.
            if !resuming
                && !delta.is_zero()
                && let Some(fps) = presentation_fps(self.last_presentation, presentation, delta)
            {
                self.last_nominal_fps = fps;
            }
            trace!(fps = self.last_nominal_fps, "forwarding display tick");
            callback(self.last_nominal_fps);
        }
        self.last_presentation = presentation;
    }
}

/// `WaterUI` [`GpuContent`] implementation that renders committed Monel
/// [`SceneSubmission`]s and retained compositing layer trees via Cherenkov
/// on `WaterUI`'s shared `wgpu::Device` and blits them into the `WaterUI`
/// surface with 120Hz smooth scroll offsets.
pub struct MonelGpuSurface {
    sink: SceneReplaySink,
    runtime: Option<Arc<RenderRuntime>>,
    offscreen: Option<PageTexture>,
    blit_pipeline: Option<BlitPipeline>,
    blit_bind_group: Option<wgpu::BindGroup>,
    last_submission: Option<SceneSubmission>,
    last_rendered_generation: u64,
    last_size: Option<(u32, u32)>,
    setup_error: Option<String>,
}

impl Drop for MonelGpuSurface {
    fn drop(&mut self) {
        if let Some(rt) = &self.runtime {
            self.sink.detach_runtime(rt);
        }
    }
}

impl std::fmt::Debug for MonelGpuSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MonelGpuSurface")
            .field("sink", &self.sink)
            .field("last_rendered_generation", &self.last_rendered_generation)
            .field("last_size", &self.last_size)
            .field("has_runtime", &self.runtime.is_some())
            .field("setup_error", &self.setup_error)
            .finish_non_exhaustive()
    }
}

impl MonelGpuSurface {
    /// Creates a new [`MonelGpuSurface`] consuming scenes from `sink`.
    #[must_use]
    pub const fn new(sink: SceneReplaySink) -> Self {
        Self {
            sink,
            runtime: None,
            offscreen: None,
            blit_pipeline: None,
            blit_bind_group: None,
            last_submission: None,
            last_rendered_generation: 0,
            last_size: None,
            setup_error: None,
        }
    }

    fn ensure_offscreen_target(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> Option<(RenderSize, bool)> {
        let nz_w = NonZeroU32::new(width)?;
        let nz_h = NonZeroU32::new(height)?;
        let size = RenderSize {
            width: nz_w,
            height: nz_h,
        };
        let needs_alloc = self.last_size != Some((width, height)) || self.offscreen.is_none();
        if needs_alloc {
            let texture = PageTexture::new_with_format(
                device,
                size,
                Some("monel-waterui-page-offscreen"),
                wgpu::TextureFormat::Rgba16Float,
            );
            if let Some(pipeline) = &self.blit_pipeline {
                self.blit_bind_group = Some(pipeline.create_bind_group(device, texture.view()));
            }
            self.offscreen = Some(texture);
            self.last_size = Some((width, height));
        }
        Some((size, needs_alloc))
    }

    fn process_resource_batches(
        runtime: &RenderRuntime,
        fonts: &mut Vec<FontCommand>,
        images: &mut Vec<ImageCommand>,
        canvas_2d: &mut Vec<Canvas2DCommand>,
    ) -> bool {
        let mut mutated_scene_inputs = !fonts.is_empty() || !images.is_empty();
        for font in fonts.drain(..) {
            match font {
                FontCommand::Register {
                    font_id,
                    data,
                    face_index,
                } => {
                    if let Err(err) = runtime.register_font(font_id, &data, face_index) {
                        warn!(font_id, error = %err, "failed to register font in MonelGpuSurface");
                    }
                }
                FontCommand::Unregister { font_id } => {
                    runtime.unregister_font(font_id);
                }
            }
        }
        for image in images.drain(..) {
            match image {
                ImageCommand::Register {
                    image_id,
                    width,
                    height,
                    bytes,
                    format,
                    color_space,
                    premultiplied,
                } => {
                    if let Err(err) = runtime.replace_cached_image_owned(
                        image_id,
                        width,
                        height,
                        bytes,
                        format,
                        color_space,
                        premultiplied,
                    ) {
                        warn!(
                            image_id,
                            error = %err,
                            "failed to register cached image in MonelGpuSurface"
                        );
                    }
                }
                ImageCommand::Unregister { image_id } => {
                    runtime.unregister_cached_image(image_id);
                }
            }
        }
        if Self::process_canvas_2d_commands(runtime, canvas_2d) {
            mutated_scene_inputs = true;
        }
        mutated_scene_inputs
    }

    fn process_canvas_2d_commands(
        runtime: &RenderRuntime,
        canvas_2d: &mut Vec<Canvas2DCommand>,
    ) -> bool {
        let mut mutated = false;
        for cmd in canvas_2d.drain(..) {
            match cmd {
                Canvas2DCommand::Create {
                    canvas_id,
                    width,
                    height,
                    format,
                    color_space,
                } => {
                    if let Err(err) =
                        runtime.create_canvas_2d(canvas_id, width, height, format, color_space)
                    {
                        warn!(
                            canvas_id,
                            width,
                            height,
                            error = %err,
                            "failed to create Remote 2D Canvas in MonelGpuSurface"
                        );
                    }
                }
                Canvas2DCommand::CommitOps {
                    canvas_id,
                    submission,
                    reset,
                } => {
                    mutated = true;
                    if let Err(err) =
                        runtime.commit_canvas_2d_ops_async(canvas_id, submission, reset)
                    {
                        warn!(
                            canvas_id,
                            reset,
                            error = %err,
                            "failed to commit Remote 2D Canvas ops in MonelGpuSurface"
                        );
                    }
                }
                Canvas2DCommand::PutPixels {
                    canvas_id,
                    x,
                    y,
                    width,
                    height,
                    pixels,
                    format,
                    premultiplied,
                } => {
                    mutated = true;
                    if let Err(err) = runtime.put_canvas_2d_pixels_async(
                        canvas_id,
                        x,
                        y,
                        width,
                        height,
                        pixels,
                        format,
                        premultiplied,
                    ) {
                        warn!(
                            canvas_id,
                            error = %err,
                            "failed to put Remote 2D Canvas pixels in MonelGpuSurface"
                        );
                    }
                }
                Canvas2DCommand::Readback {
                    canvas_id,
                    x,
                    y,
                    width,
                    height,
                    format,
                    unpremultiplied,
                    reply,
                } => {
                    let result = runtime
                        .readback_canvas_2d(canvas_id, x, y, width, height, format, unpremultiplied)
                        .map_err(|err| err.to_string());
                    let _ = reply.try_send(result);
                }
                Canvas2DCommand::Destroy {
                    canvas_id,
                    clear_retained,
                    prior_commits,
                } => {
                    mutated = true;
                    Self::apply_retained_commits(runtime, clear_retained, prior_commits);
                    runtime.destroy_canvas_2d(canvas_id);
                }
            }
        }
        mutated
    }

    fn apply_retained_commits(
        runtime: &RenderRuntime,
        clear: bool,
        commits: impl IntoIterator<Item = (u64, RetainedLayerCommit)>,
    ) {
        if clear {
            runtime.clear_retained_layers();
        }
        for (generation, commit) in commits {
            if let Err(err) = runtime.apply_retained_layer_commit_async(commit) {
                warn!(
                    generation,
                    error = %err,
                    "failed to apply retained layer commit in MonelGpuSurface"
                );
            }
        }
    }

    fn process_resources(runtime: &RenderRuntime, work: &mut PendingSurfaceWork) {
        let _ = Self::process_resource_batches(
            runtime,
            &mut work.fonts,
            &mut work.images,
            &mut work.canvas_2d,
        );
        Self::apply_retained_commits(
            runtime,
            work.clear_retained,
            work.retained_commits.drain(..),
        );
        // The transient scroll op always follows the drained commits so its
        // delta applies on top of the latest committed layer state.
        if let Some(set) = work.retained_scroll_set.take() {
            let grant = match set {
                RetainedScrollSet::Clear => None,
                RetainedScrollSet::Set(layer_id, delta) => Some((layer_id, delta)),
            };
            if let Err(err) = runtime.set_retained_scroll(grant) {
                warn!(
                    error = %err,
                    "failed to apply retained scroll offset in MonelGpuSurface"
                );
            }
        }
    }
}

impl GpuContent for MonelGpuSurface {
    type Params = ();

    fn setup(&mut self, gpu: &Context<'_>) {
        if let Some(prev) = self.runtime.take() {
            self.sink.detach_runtime(&prev);
        }
        self.offscreen = None;
        self.blit_bind_group = None;
        self.last_size = None;
        self.setup_error = None;

        let shared = SharedDevice {
            instance: gpu.instance().clone(),
            adapter: gpu.adapter().clone(),
            device: gpu.device().clone(),
            queue: gpu.queue().clone(),
        };
        match RenderRuntime::with_shared_device(shared) {
            Ok(runtime) => {
                let shared_rt = Arc::new(runtime);
                self.sink.install_redraw(gpu.redraw());
                self.sink.attach_runtime(Arc::clone(&shared_rt));
                self.runtime = Some(shared_rt);
            }
            Err(err) => {
                error!(error = %err, "failed to initialize Cherenkov RenderRuntime on WaterUI device");
                self.runtime = None;
                self.setup_error = Some(err.to_string());
            }
        }
        self.blit_pipeline = Some(BlitPipeline::new(gpu.device(), gpu.format()));
    }

    #[allow(clippy::too_many_lines)]
    fn render(&mut self, frame: &mut Frame<'_>) {
        let width = frame.width();
        let height = frame.height();
        if width == 0 || height == 0 {
            return;
        }

        if self
            .blit_pipeline
            .as_ref()
            .is_none_or(|p| p.format != frame.format())
        {
            self.blit_pipeline = Some(BlitPipeline::new(frame.device(), frame.format()));
            self.blit_bind_group = None;
        }

        let Some((_render_size, resized)) =
            self.ensure_offscreen_target(frame.device(), width, height)
        else {
            return;
        };

        let (scroll_current, scroll_target, retained_animating) = {
            let _drain_guard = self
                .sink
                .drain_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut work = self
                .sink
                .take_pending_updates(self.last_rendered_generation, (width, height));

            if let Some(submission) = work.submission.take() {
                self.last_submission = Some(submission);
            }

            let mut retained_animating = false;
            if let Some(runtime) = &self.runtime {
                Self::process_resources(runtime, &mut work);

                let animations_active = work.active_mode == ActiveRenderMode::RetainedLayers
                    && work.has_retained_state
                    && runtime.has_active_retained_animations();
                let needs_scene_render = work
                    .needs_scene_render(self.last_rendered_generation, resized)
                    || animations_active;
                if needs_scene_render && let Some(target) = &self.offscreen {
                    match work.active_mode {
                        ActiveRenderMode::FlatScene => {
                            if let Some(submission) = &self.last_submission {
                                if let Err(err) = runtime.render_with_color_space_pipelined(
                                    submission,
                                    target,
                                    PixelFormat::Rgba16F,
                                    ColorSpace::LinearDisplayP3,
                                    1.0,
                                    false,
                                ) {
                                    error!(
                                        error = %err,
                                        "Cherenkov scene render failed inside MonelGpuSurface"
                                    );
                                } else {
                                    self.last_rendered_generation = work.generation;
                                    trace!(
                                        generation = self.last_rendered_generation,
                                        width,
                                        height,
                                        "rendered Cherenkov scene to offscreen PageTexture"
                                    );
                                }
                            }
                        }
                        ActiveRenderMode::RetainedLayers => {
                            if work.has_retained_state {
                                if let Err(err) = runtime.render_retained_layers(
                                    target,
                                    PixelFormat::Rgba16F,
                                    ColorSpace::LinearDisplayP3,
                                    work.retained_scale,
                                ) {
                                    error!(
                                        error = %err,
                                        "Cherenkov retained layer render failed inside MonelGpuSurface"
                                    );
                                } else {
                                    self.last_rendered_generation = work.generation;
                                    trace!(
                                        generation = self.last_rendered_generation,
                                        width,
                                        height,
                                        scale = work.retained_scale,
                                        "rendered retained layers to offscreen PageTexture"
                                    );
                                }
                            }
                        }
                    }
                }
                retained_animating = work.active_mode == ActiveRenderMode::RetainedLayers
                    && work.has_retained_state
                    && runtime.has_active_retained_animations();
            }
            (work.scroll_current, work.scroll_target, retained_animating)
        };

        // Smooth 120Hz scroll interpolation and native display-link compositor animations.
        let dt = frame.delta().as_secs_f32();
        let (next_scroll, animating) = step_smooth_scroll(scroll_current, scroll_target, dt);
        self.sink.finish_frame(next_scroll);

        self.blit_to_frame(frame, next_scroll);

        if animating || retained_animating {
            frame.request_redraw();
        }
    }

    fn is_opaque(&self) -> bool {
        true
    }
}

impl MonelGpuSurface {
    fn blit_to_frame(&mut self, frame: &mut Frame<'_>, scroll_offset: [f32; 2]) {
        let Some(pipeline) = &self.blit_pipeline else {
            return;
        };
        if self.blit_bind_group.is_none()
            && let Some(offscreen) = &self.offscreen
        {
            self.blit_bind_group =
                Some(pipeline.create_bind_group(frame.device(), offscreen.view()));
        }
        let Some(bind_group) = &self.blit_bind_group else {
            return;
        };

        #[allow(clippy::cast_precision_loss)]
        let width_f = frame.width() as f32;
        #[allow(clippy::cast_precision_loss)]
        let height_f = frame.height() as f32;
        let uniforms = BlitUniforms {
            scroll_uv: [scroll_offset[0] / width_f, scroll_offset[1] / height_f],
            viewport_px: [width_f, height_f],
        };
        frame
            .queue()
            .write_buffer(&pipeline.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let mut encoder = frame
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("monel-waterui-blit-encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("monel-waterui-blit-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: frame.view(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.06,
                            g: 0.07,
                            b: 0.09,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        frame.queue().submit([encoder.finish()]);
    }
}

#[allow(clippy::too_many_arguments)]
const fn rect_contains_subrect(
    outer_x: u32,
    outer_y: u32,
    outer_w: u32,
    outer_h: u32,
    inner_x: u32,
    inner_y: u32,
    inner_w: u32,
    inner_h: u32,
) -> bool {
    let outer_right = outer_x as u64 + outer_w as u64;
    let outer_bottom = outer_y as u64 + outer_h as u64;
    let inner_right = inner_x as u64 + inner_w as u64;
    let inner_bottom = inner_y as u64 + inner_h as u64;
    outer_x <= inner_x
        && outer_y <= inner_y
        && inner_right <= outer_right
        && inner_bottom <= outer_bottom
}

/// Coalesces superseded non-barrier mutations (`UpdateProperties`,
/// `UpdateContent`, `SetChildren`) in earlier queued retained-layer commits
/// when overwritten by `incoming`, stopping per `layer_id` at any `Create` or
/// `Destroy` barrier and dropping earlier commits whose `mutations` become
/// empty (their `root_layers`/`viewport`/`scale` are superseded by `incoming`).
fn coalesce_retained_layer_commits(
    queued: &mut VecDeque<(u64, RetainedLayerCommit)>,
    incoming: &RetainedLayerCommit,
) {
    if queued.is_empty() {
        return;
    }

    let mut superseded_props = HashSet::new();
    let mut superseded_content = HashSet::new();
    let mut superseded_children = HashSet::new();
    let mut incoming_barrier = HashSet::new();

    for op in &incoming.mutations {
        match op {
            RetainedLayerOp::Create { layer_id, .. } => {
                incoming_barrier.insert(*layer_id);
            }
            RetainedLayerOp::Destroy { layer_id } => {
                if incoming_barrier.insert(*layer_id) {
                    superseded_props.insert(*layer_id);
                    superseded_content.insert(*layer_id);
                    superseded_children.insert(*layer_id);
                }
            }
            RetainedLayerOp::UpdateProperties { layer_id, .. } => {
                if !incoming_barrier.contains(layer_id) {
                    superseded_props.insert(*layer_id);
                }
            }
            RetainedLayerOp::UpdateContent { layer_id, .. } => {
                if !incoming_barrier.contains(layer_id) {
                    superseded_content.insert(*layer_id);
                }
            }
            RetainedLayerOp::SetChildren { parent_id, .. } => {
                if !incoming_barrier.contains(parent_id) {
                    superseded_children.insert(*parent_id);
                }
            }
        }
    }

    if !superseded_props.is_empty()
        || !superseded_content.is_empty()
        || !superseded_children.is_empty()
    {
        for (_, prev) in queued.iter_mut().rev() {
            if superseded_props.is_empty()
                && superseded_content.is_empty()
                && superseded_children.is_empty()
            {
                break;
            }
            let old_ops = std::mem::take(&mut prev.mutations);
            let mut kept_rev = Vec::with_capacity(old_ops.len());
            for op in old_ops.into_iter().rev() {
                let keep = match &op {
                    RetainedLayerOp::Create { layer_id, .. }
                    | RetainedLayerOp::Destroy { layer_id } => {
                        superseded_props.remove(layer_id);
                        superseded_content.remove(layer_id);
                        superseded_children.remove(layer_id);
                        true
                    }
                    RetainedLayerOp::UpdateProperties { layer_id, .. } => {
                        !superseded_props.contains(layer_id)
                    }
                    RetainedLayerOp::UpdateContent { layer_id, .. } => {
                        !superseded_content.contains(layer_id)
                    }
                    RetainedLayerOp::SetChildren { parent_id, .. } => {
                        !superseded_children.contains(parent_id)
                    }
                };
                if keep {
                    kept_rev.push(op);
                }
            }
            kept_rev.reverse();
            prev.mutations = kept_rev;
        }
    }

    // Earlier commits with no remaining mutations only carried stale
    // `root_layers`/`viewport`/`scale`, which `incoming` supersedes.
    queued.retain(|(_, prev)| !prev.mutations.is_empty());
}

/// Advances smooth scroll interpolation by `delta_secs`. Returns `(next, still_animating)`.
#[must_use]
pub fn step_smooth_scroll(
    current: [f32; 2],
    target: [f32; 2],
    delta_secs: f32,
) -> ([f32; 2], bool) {
    let dx = target[0] - current[0];
    let dy = target[1] - current[1];
    if dx.abs() <= SCROLL_SNAP_EPSILON_PX && dy.abs() <= SCROLL_SNAP_EPSILON_PX {
        return (target, false);
    }
    let dt = if delta_secs.is_finite() && delta_secs > 0.0 {
        delta_secs.clamp(0.001, 0.05)
    } else {
        1.0 / 120.0
    };
    let factor = 1.0 - (-SCROLL_DAMPING_RATE * dt).exp();
    let next = [current[0] + dx * factor, current[1] + dy * factor];
    let rem_x = (target[0] - next[0]).abs();
    let rem_y = (target[1] - next[1]).abs();
    if rem_x <= SCROLL_SNAP_EPSILON_PX && rem_y <= SCROLL_SNAP_EPSILON_PX {
        (target, false)
    } else {
        (next, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blit_pipeline_and_shared_runtime_work_without_bgra_storage() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let adapter_features = adapter.features();
        let mut required_features = wgpu::Features::empty();
        for feature in [
            wgpu::Features::PASSTHROUGH_SHADERS,
            wgpu::Features::SHADER_F16,
            wgpu::Features::FLOAT32_FILTERABLE,
            wgpu::Features::FLOAT32_BLENDABLE,
        ] {
            if adapter_features.contains(feature) {
                required_features |= feature;
            }
        }
        // Intentionally omit BGRA8UNORM_STORAGE to match WaterUI's shared GpuView device.
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("monel-waterui-no-bgra-storage-test"),
            required_features,
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .expect("request wgpu device without BGRA8UNORM_STORAGE");

        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _pipeline = BlitPipeline::new(&device, wgpu::TextureFormat::Bgra8UnormSrgb);
        let err = pollster::block_on(guard.pop());
        assert!(err.is_none(), "blit.wgsl failed wgpu validation: {err:?}");

        if required_features.contains(wgpu::Features::SHADER_F16) {
            let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let shared = SharedDevice {
                instance,
                adapter,
                device: device.clone(),
                queue,
            };
            let runtime = RenderRuntime::with_shared_device(shared)
                .expect("RenderRuntime::with_shared_device must work without BGRA8UNORM_STORAGE");
            drop(runtime);
            let err = pollster::block_on(guard.pop());
            assert!(
                err.is_none(),
                "RenderRuntime produced wgpu validation error without BGRA8UNORM_STORAGE: {err:?}"
            );
        }
    }

    fn make_cached_image_scene(image_id: u64, width: u32, height: u32) -> SceneSubmission {
        use kurbo::Rect;
        use monel_gpu_process::scene::{CachedImageDraw, CherenkovScene, PageExtent, Transform2d};

        let extent =
            PageExtent::new(f64::from(width), f64::from(height)).expect("valid test extent");
        let mut scene = CherenkovScene::new(extent);
        scene.draw_cached_image(CachedImageDraw {
            image_id,
            destination: Rect::new(0.0, 0.0, f64::from(width), f64::from(height)),
            image_transform: Transform2d::IDENTITY,
            interpolation_quality: 1,
            composite_operator: 2, // SourceOver
            blend_mode: 1,         // Normal
            is_opaque: true,
        });
        scene.finish_submission()
    }

    #[test]
    fn cached_image_update_marks_scene_dirty_without_generation_bump() {
        let sink = SceneReplaySink::new();
        let video_id = 0x8000_0000_0000_0001_u64;

        sink.register_cached_image(
            video_id,
            2,
            2,
            [0, 0, 255, 255].repeat(4),
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );
        sink.submit_scene(make_cached_image_scene(video_id, 2, 2));

        let first = sink.take_pending_updates(0, (2, 2));
        assert_eq!(first.generation, 1);
        assert!(first.submission.is_some());
        assert!(first.needs_scene_render(0, false));

        // Idle drain with no new scene or resource updates must skip re-render.
        let idle = sink.take_pending_updates(1, (2, 2));
        assert_eq!(idle.generation, 1);
        assert!(!idle.dirty);
        assert!(idle.submission.is_none());
        assert!(!idle.needs_scene_render(1, false));

        // In-place cached image update must trigger scene re-render with generation unchanged.
        sink.register_cached_image(
            video_id,
            2,
            2,
            [0, 255, 0, 255].repeat(4),
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );
        let updated = sink.take_pending_updates(1, (2, 2));
        assert_eq!(updated.generation, 1);
        assert!(updated.dirty);
        assert_eq!(updated.images.len(), 1);
        assert!(updated.submission.is_some());
        assert!(updated.needs_scene_render(1, false));

        // Subsequent idle drain must clear dirty state again.
        let idle_after = sink.take_pending_updates(1, (2, 2));
        assert!(!idle_after.dirty);
        assert!(idle_after.submission.is_none());
        assert!(!idle_after.needs_scene_render(1, false));
    }

    #[test]
    fn register_cached_image_coalesces_same_id_and_preserves_unregister_order() {
        let sink = SceneReplaySink::new();
        let video_id = 0x8000_0000_0000_0007_u64;
        let other_id = 42_u64;

        sink.register_cached_image(
            video_id,
            2,
            2,
            vec![1; 16],
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );
        sink.register_cached_image(
            other_id,
            1,
            1,
            vec![9; 4],
            PixelFormat::Rgba8,
            ColorSpace::Srgb,
            true,
        );
        sink.register_cached_image(
            video_id,
            2,
            2,
            vec![2; 16],
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );
        sink.register_cached_image(
            video_id,
            4,
            4,
            vec![3; 64],
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );

        let work = sink.take_pending_updates(0, (4, 4));
        assert_eq!(work.images.len(), 2);
        assert!(matches!(
            &work.images[0],
            ImageCommand::Register {
                image_id,
                width: 4,
                height: 4,
                bytes,
                ..
            } if *image_id == video_id && bytes.len() == 64 && bytes[0] == 3
        ));
        assert!(matches!(
            &work.images[1],
            ImageCommand::Register { image_id, .. } if *image_id == other_id
        ));

        // Stale pending Register is dropped by Unregister, and a subsequent Register stays ordered after Unregister.
        sink.register_cached_image(
            video_id,
            2,
            2,
            vec![4; 16],
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );
        sink.unregister_cached_image(video_id);
        sink.register_cached_image(
            video_id,
            2,
            2,
            vec![5; 16],
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );
        let ordered = sink.take_pending_updates(0, (4, 4));
        assert_eq!(ordered.images.len(), 2);
        assert!(matches!(
            ordered.images[0],
            ImageCommand::Unregister { image_id } if image_id == video_id
        ));
        assert!(matches!(
            &ordered.images[1],
            ImageCommand::Register {
                image_id,
                bytes,
                ..
            } if *image_id == video_id && bytes[0] == 5
        ));
    }

    #[test]
    fn drain_into_runtime_rerenders_retained_scene_on_in_place_video_frame_update() {
        use monel_gpu_process::renderer::readback_rgba8;

        let Ok(runtime) = RenderRuntime::new() else {
            return;
        };
        let sink = SceneReplaySink::new();
        let video_id = 0x8000_0000_0000_0099_u64;
        let width = 16_u32;
        let height = 16_u32;
        let pixel_count = (width * height) as usize;

        // Frame 1: solid red in BGRA8 ([B=0, G=0, R=255, A=255]).
        sink.register_cached_image(
            video_id,
            width,
            height,
            [0_u8, 0, 255, 255].repeat(pixel_count),
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );
        sink.submit_scene(make_cached_image_scene(video_id, width, height));

        let target = PageTexture::new(
            runtime.device(),
            RenderSize {
                width: NonZeroU32::new(width).expect("nonzero width"),
                height: NonZeroU32::new(height).expect("nonzero height"),
            },
            Some("video_in_place_update_test"),
        );

        let mut last_gen = 0_u64;
        let sub1 = sink
            .drain_into_runtime(&runtime, &mut last_gen, (width, height))
            .expect("initial scene submission");
        assert_eq!(last_gen, 1);
        runtime
            .render(&sub1, &target, PixelFormat::Rgba8, false)
            .expect("render initial video frame");
        let px1 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert!(
            px1[0] > 230 && px1[1] < 20 && px1[2] < 20,
            "initial frame must be red, got {:?}",
            &px1[0..4]
        );

        // Queue two back-to-back in-place video frames (green, then blue) with ZERO submit_scene calls.
        sink.register_cached_image(
            video_id,
            width,
            height,
            [0_u8, 255, 0, 255].repeat(pixel_count),
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );
        sink.register_cached_image(
            video_id,
            width,
            height,
            [255_u8, 0, 0, 255].repeat(pixel_count),
            PixelFormat::Bgra8,
            ColorSpace::Srgb,
            true,
        );

        let sub2 = sink
            .drain_into_runtime(&runtime, &mut last_gen, (width, height))
            .expect("in-place video frame update must trigger retained scene re-render");
        assert_eq!(
            last_gen, 1,
            "generation stays unchanged when only cached video texture updated"
        );
        runtime
            .render(&sub2, &target, PixelFormat::Rgba8, false)
            .expect("re-render retained scene with updated video texture");
        let px2 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert!(
            px2[2] > 230 && px2[0] < 20 && px2[1] < 20,
            "coalesced in-place update must render blue frame, got {:?}",
            &px2[0..4]
        );
    }

    #[test]
    fn discard_pending_resources_fails_queued_canvas_readback_immediately() {
        let sink = SceneReplaySink::new();
        sink.create_canvas_2d(1, 32, 32, PixelFormat::Rgba8, ColorSpace::Srgb);
        let rx = sink.request_canvas_2d_readback(1, 0, 0, 8, 8, PixelFormat::Rgba8, false);
        assert!(rx.try_recv().is_err());

        sink.discard_pending_resources();
        let reply = rx
            .try_recv()
            .expect("discard_pending_resources must resolve queued readback");
        assert!(reply.is_err());
    }

    #[test]
    fn retained_layers_and_flat_scene_modes_switch_cleanly() {
        let sink = SceneReplaySink::new();
        let commit = RetainedLayerCommit {
            viewport_width: 64,
            viewport_height: 64,
            scale: 2.0,
            root_layers: Vec::new(),
            mutations: Vec::new(),
        };
        sink.submit_retained_layer_commit(1, commit);

        let work = sink.take_pending_updates(0, (64, 64));
        assert_eq!(work.active_mode, ActiveRenderMode::RetainedLayers);
        assert!(work.has_retained_state);
        assert!(work.dirty);
        assert_eq!(work.retained_commits.len(), 1);
        assert!((work.retained_scale - 2.0).abs() < f32::EPSILON);

        // Switching back to flat scene clears retained layers cleanly.
        sink.submit_scene(make_cached_image_scene(1, 64, 64));
        let back_to_flat = sink.take_pending_updates(work.generation, (64, 64));
        assert_eq!(back_to_flat.active_mode, ActiveRenderMode::FlatScene);
        assert!(!back_to_flat.has_retained_state);
        assert!(back_to_flat.clear_retained);
        assert!(back_to_flat.submission.is_some());
    }

    #[test]
    fn remote_canvas_2d_fifo_ops_and_flush_attached_runtime_readback_on_gpu() {
        use kurbo::Rect;
        use monel_gpu_process::scene::{CherenkovScene, ColorF32, PageExtent};

        let Ok(runtime) = RenderRuntime::new() else {
            return;
        };
        let runtime = Arc::new(runtime);
        let sink = SceneReplaySink::new();
        sink.attach_runtime(Arc::clone(&runtime));

        let canvas_id = 7_u64;
        let width = 32_u32;
        let height = 32_u32;
        sink.create_canvas_2d(
            canvas_id,
            width,
            height,
            PixelFormat::Rgba8,
            ColorSpace::Srgb,
        );

        let extent = PageExtent::new(f64::from(width), f64::from(height)).expect("valid extent");
        let mut s1 = CherenkovScene::new(extent);
        s1.set_fill_color_f32(ColorF32 {
            r: 1.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
            space: ColorSpace::Srgb,
        });
        s1.fill_rect(Rect::new(0.0, 0.0, 16.0, 32.0));
        sink.commit_canvas_2d_ops(canvas_id, s1.finish_submission(), true);

        let mut s2 = CherenkovScene::new(extent);
        s2.set_fill_color_f32(ColorF32 {
            r: 0.0,
            g: 0.0,
            b: 1.0,
            a: 1.0,
            space: ColorSpace::Srgb,
        });
        s2.fill_rect(Rect::new(16.0, 0.0, 32.0, 32.0));
        sink.commit_canvas_2d_ops(canvas_id, s2.finish_submission(), false);

        let rx = sink.request_canvas_2d_readback(
            canvas_id,
            0,
            0,
            width,
            height,
            PixelFormat::Rgba8,
            false,
        );
        assert!(sink.flush_attached_runtime());
        let pixels = rx
            .try_recv()
            .expect("flush_attached_runtime resolves readback immediately")
            .expect("GPU readback succeeds");
        assert_eq!(pixels.len(), (width * height * 4) as usize);

        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * width as usize + x) * 4;
            [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
        };
        let left = px(8, 16);
        let right = px(24, 16);
        assert!(
            left[0] > 230 && left[2] < 20,
            "left half must retain red from reset=true commit, got {left:?}"
        );
        assert!(
            right[2] > 230 && right[0] < 20,
            "right half must contain blue from incremental commit, got {right:?}"
        );

        sink.destroy_canvas_2d(canvas_id);
        assert!(sink.flush_attached_runtime());
        sink.detach_runtime(&runtime);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end GPU test verifying retained layer render and transform-only update"
    )]
    fn drain_frame_into_runtime_renders_retained_layers_and_transform_updates_on_gpu() {
        use kurbo::Rect;
        use monel_gpu_process::renderer::readback_rgba8;
        use monel_gpu_process::scene::{
            CherenkovScene, ColorF32, PageExtent, RetainedLayerContent, RetainedLayerOp,
            RetainedLayerProps, Transform2d,
        };

        let Ok(runtime) = RenderRuntime::new() else {
            return;
        };
        let sink = SceneReplaySink::new();
        let width = 64_u32;
        let height = 64_u32;

        let extent = PageExtent::new(16.0, 16.0).expect("valid layer extent");
        let mut layer_scene = CherenkovScene::new(extent);
        layer_scene.set_fill_color_f32(ColorF32 {
            r: 0.0,
            g: 1.0,
            b: 0.0,
            a: 1.0,
            space: ColorSpace::Srgb,
        });
        layer_scene.fill_rect(Rect::new(0.0, 0.0, 16.0, 16.0));
        let submission = Arc::new(layer_scene.finish_submission());

        let base_props = RetainedLayerProps {
            bounds: Rect::new(0.0, 0.0, 16.0, 16.0),
            anchor_point: [0.0, 0.0],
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
        };
        sink.submit_retained_layer_commit(
            1,
            RetainedLayerCommit {
                viewport_width: width,
                viewport_height: height,
                scale: 1.0,
                root_layers: vec![1],
                mutations: vec![
                    RetainedLayerOp::Create {
                        layer_id: 1,
                        parent_id: None,
                        properties: base_props.clone(),
                    },
                    RetainedLayerOp::UpdateContent {
                        layer_id: 1,
                        content: RetainedLayerContent::Picture {
                            submission,
                            content_size: [16, 16],
                        },
                    },
                ],
            },
        );

        let target = PageTexture::new(
            runtime.device(),
            RenderSize {
                width: NonZeroU32::new(width).expect("nonzero width"),
                height: NonZeroU32::new(height).expect("nonzero height"),
            },
            Some("retained_layer_sink_test"),
        );

        let mut last_gen = 0_u64;
        let first = sink
            .drain_frame_into_runtime(&runtime, &mut last_gen, (width, height))
            .expect("first retained frame drained");
        assert!(matches!(first, DrainedFrame::RetainedLayers { .. }));
        runtime
            .render_retained_layers(&target, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("render initial retained layer");
        let px1 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let at1 = (8 * width as usize + 8) * 4;
        assert!(
            px1[at1 + 1] > 230 && px1[at1] < 20,
            "initial layer must paint green at (8,8), got {:?}",
            &px1[at1..at1 + 4]
        );

        // Shift transform by (+32, +24) with ZERO UpdateContent.
        let mut shifted_props = base_props;
        shifted_props.transform = Transform2d {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 32.0,
            f: 24.0,
        };
        sink.submit_retained_layer_commit(
            2,
            RetainedLayerCommit {
                viewport_width: width,
                viewport_height: height,
                scale: 1.0,
                root_layers: vec![1],
                mutations: vec![RetainedLayerOp::UpdateProperties {
                    layer_id: 1,
                    properties: shifted_props,
                }],
            },
        );

        let second = sink
            .drain_frame_into_runtime(&runtime, &mut last_gen, (width, height))
            .expect("second retained frame drained");
        assert!(matches!(second, DrainedFrame::RetainedLayers { .. }));
        runtime
            .render_retained_layers(&target, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("render shifted retained layer");
        let px2 = readback_rgba8(runtime.device(), runtime.queue(), &target);
        let at2 = (32 * width as usize + 40) * 4;
        assert!(
            px2[at2 + 1] > 230 && px2[at2] < 20,
            "shifted layer must paint green at (40,32), got {:?}",
            &px2[at2..at2 + 4]
        );
    }

    #[test]
    fn a_canvas_draw_samples_the_source_before_replacement_or_destruction() {
        use monel_gpu_process::runtime::RenderRuntimeError;

        let sink = SceneReplaySink::new();
        let source = 1;
        let target = 2;
        // Remote Canvas2D images use the high nibble of the IPC image ID.
        let source_image = 0x2000_0000_0000_0000 | source;
        for id in [source, target] {
            sink.create_canvas_2d(id, 4, 4, PixelFormat::Rgba8, ColorSpace::Srgb);
        }
        let upload = |color: [u8; 4]| {
            sink.put_canvas_2d_pixels(
                source,
                0,
                0,
                4,
                4,
                color.repeat(16),
                PixelFormat::Rgba8,
                true,
            );
        };
        let sample = || {
            sink.commit_canvas_2d_ops(target, make_cached_image_scene(source_image, 4, 4), true);
            sink.request_canvas_2d_readback(target, 1, 1, 1, 1, PixelFormat::Rgba8, false)
        };
        let red = [255, 0, 0, 255];
        let blue = [0, 0, 255, 255];
        upload(red);
        let before_upload = sample();
        upload(blue);
        let before_reset = sample();
        sink.commit_canvas_2d_ops(
            source,
            make_cached_image_scene(0x2000_0000_0000_0000 | target, 4, 4),
            true,
        );
        let before_destroy = sample();
        sink.destroy_canvas_2d(source);

        let mut work = sink.take_pending_updates(0, (4, 4));
        assert_eq!(work.canvas_2d.len(), 12);
        let runtime = match RenderRuntime::new() {
            Ok(runtime) => runtime,
            Err(RenderRuntimeError::Adapter(wgpu::RequestAdapterError::NotFound { .. })) => return,
            Err(error) => panic!("create GPU runtime: {error}"),
        };
        MonelGpuSurface::process_resources(&runtime, &mut work);
        for (reply, color) in [
            (before_upload, red),
            (before_reset, blue),
            (before_destroy, blue),
        ] {
            let pixel = reply.try_recv().expect("canvas reply").expect("readback");
            assert_eq!(pixel, color);
        }
    }

    #[test]
    fn queued_picture_keeps_the_last_canvas_write_across_id_reuse() {
        use monel_gpu_process::renderer::readback_rgba8;
        use monel_gpu_process::runtime::RenderRuntimeError;
        use monel_gpu_process::scene::{RetainedLayerContent, RetainedLayerProps};

        let sink = SceneReplaySink::new();
        let canvas = 1;
        // The remote Canvas2D namespace occupies the high nibble of an IPC image ID.
        let image_id = 0x2000_0000_0000_0000 | canvas;
        let bounds = kurbo::Rect::new(0.0, 0.0, 4.0, 4.0);
        sink.create_canvas_2d(canvas, 4, 4, PixelFormat::Rgba8, ColorSpace::Srgb);
        let red = [255, 0, 0, 255];
        sink.put_canvas_2d_pixels(canvas, 0, 0, 4, 4, red.repeat(16), PixelFormat::Rgba8, true);
        sink.submit_retained_layer_commit(
            1,
            RetainedLayerCommit {
                viewport_width: 4,
                viewport_height: 4,
                scale: 1.0,
                root_layers: vec![1],
                mutations: vec![
                    RetainedLayerOp::Create {
                        layer_id: 1,
                        parent_id: None,
                        properties: RetainedLayerProps {
                            bounds,
                            ..Default::default()
                        },
                    },
                    RetainedLayerOp::UpdateContent {
                        layer_id: 1,
                        content: RetainedLayerContent::Picture {
                            submission: Arc::new(make_cached_image_scene(image_id, 4, 4)),
                            content_size: [4, 4],
                        },
                    },
                ],
            },
        );
        sink.destroy_canvas_2d(canvas);
        sink.create_canvas_2d(canvas, 4, 4, PixelFormat::Rgba8, ColorSpace::Srgb);
        let mut work = sink.take_pending_updates(0, (4, 4));
        assert!(work.retained_commits.is_empty());
        assert!(matches!(
            work.canvas_2d.as_slice(),
            [
                Canvas2DCommand::Create { canvas_id: 1, .. },
                Canvas2DCommand::PutPixels { canvas_id: 1, pixels, .. },
                Canvas2DCommand::Destroy { canvas_id: 1, prior_commits, .. },
                Canvas2DCommand::Create { canvas_id: 1, .. },
            ] if *pixels == red.repeat(16) && prior_commits.len() == 1 && prior_commits[0].0 == 1
        ));

        let runtime = match RenderRuntime::new() {
            Ok(runtime) => runtime,
            Err(RenderRuntimeError::Adapter(wgpu::RequestAdapterError::NotFound { .. })) => return,
            Err(error) => panic!("create GPU runtime: {error}"),
        };
        let side = NonZeroU32::new(4).expect("nonzero");
        let target = PageTexture::new(
            runtime.device(),
            RenderSize {
                width: side,
                height: side,
            },
            Some("retained-canvas"),
        );
        MonelGpuSurface::process_resources(&runtime, &mut work);
        runtime
            .render_retained_layers(&target, PixelFormat::Rgba8, ColorSpace::Srgb, 1.0)
            .expect("render");
        let pixels = readback_rgba8(runtime.device(), runtime.queue(), &target);
        assert_eq!(pixels, red.repeat(16));
        runtime.clear_retained_layers();
        runtime.destroy_canvas_2d(canvas);
    }

    #[test]
    fn commit_canvas_2d_ops_coalesces_500_resets_while_preserving_readback_barriers() {
        let sink = SceneReplaySink::new();
        let canvas_a = 1_u64;
        let canvas_b = 2_u64;

        sink.create_canvas_2d(canvas_a, 32, 32, PixelFormat::Rgba8, ColorSpace::Srgb);
        for i in 1..=500_u64 {
            sink.commit_canvas_2d_ops(canvas_a, make_cached_image_scene(i, 32, 32), true);
        }
        // Interleave a PutPixels and an incremental op on canvas_a, then another reset=true.
        sink.put_canvas_2d_pixels(
            canvas_a,
            0,
            0,
            2,
            2,
            vec![255; 16],
            PixelFormat::Rgba8,
            true,
        );
        sink.commit_canvas_2d_ops(canvas_a, make_cached_image_scene(501, 32, 32), false);
        sink.commit_canvas_2d_ops(canvas_a, make_cached_image_scene(502, 32, 32), true);

        // Readback barrier must protect commit #502 from subsequent resets.
        let _rx =
            sink.request_canvas_2d_readback(canvas_a, 0, 0, 32, 32, PixelFormat::Rgba8, false);
        sink.commit_canvas_2d_ops(canvas_b, make_cached_image_scene(999, 16, 16), false);
        for i in 600..1100_u64 {
            sink.commit_canvas_2d_ops(canvas_a, make_cached_image_scene(i, 32, 32), true);
        }

        {
            let inner = sink.inner.lock().expect("lock mailbox");
            // Expected FIFO: [Create(A), CommitOps(A, #502), Readback(A), CommitOps(B), CommitOps(A, #1099)].
            let queued: Vec<_> = inner.canvas_2d.commands.values().collect();
            assert_eq!(queued.len(), 5);
            assert!(matches!(
                queued[0],
                Canvas2DCommand::Create { canvas_id: 1, .. }
            ));
            assert!(matches!(
                queued[1],
                Canvas2DCommand::CommitOps {
                    canvas_id: 1,
                    reset: true,
                    ..
                }
            ));
            assert!(matches!(
                queued[2],
                Canvas2DCommand::Readback { canvas_id: 1, .. }
            ));
            assert!(matches!(
                queued[3],
                Canvas2DCommand::CommitOps {
                    canvas_id: 2,
                    reset: false,
                    ..
                }
            ));
            assert!(matches!(
                queued[4],
                Canvas2DCommand::CommitOps {
                    canvas_id: 1,
                    reset: true,
                    ..
                }
            ));
        }

        // Destroying canvas_a must drop CommitOps(A, #1099) after Readback(A)
        // while preserving CommitOps(A, #502) before Readback(A) and CommitOps(B).
        sink.destroy_canvas_2d(canvas_a);
        let work = sink.take_pending_updates(0, (32, 32));
        assert_eq!(work.canvas_2d.len(), 5);
        assert!(matches!(
            work.canvas_2d[0],
            Canvas2DCommand::Create { canvas_id: 1, .. }
        ));
        assert!(matches!(
            work.canvas_2d[1],
            Canvas2DCommand::CommitOps { canvas_id: 1, .. }
        ));
        assert!(matches!(
            work.canvas_2d[2],
            Canvas2DCommand::Readback { canvas_id: 1, .. }
        ));
        assert!(matches!(
            work.canvas_2d[3],
            Canvas2DCommand::CommitOps { canvas_id: 2, .. }
        ));
        assert!(matches!(
            work.canvas_2d[4],
            Canvas2DCommand::Destroy { canvas_id: 1, .. }
        ));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies O(1) coalescing across 500 retained layer updates and Destroy barriers"
    )]
    fn submit_retained_layer_commit_coalesces_500_updates_to_o1_memory() {
        use kurbo::Rect;
        use monel_gpu_process::scene::{RetainedLayerContent, RetainedLayerProps, Transform2d};

        let sink = SceneReplaySink::new();
        let make_props = |tx: f64| RetainedLayerProps {
            bounds: Rect::new(0.0, 0.0, 32.0, 32.0),
            anchor_point: [0.0, 0.0],
            transform: Transform2d {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: tx,
                f: 0.0,
            },
            scroll_offset: [0.0, 0.0],
            opacity: 1.0,
            blend_mode: 1,
            masks_to_bounds: false,
            rounded_clip: None,
            blur_sigma: None,
            backdrop_blur_sigma: None,
            z_order: 0,
            animations: Vec::new(),
        };

        sink.submit_retained_layer_commit(
            1,
            RetainedLayerCommit {
                viewport_width: 128,
                viewport_height: 128,
                scale: 1.0,
                root_layers: vec![1],
                mutations: vec![
                    RetainedLayerOp::Create {
                        layer_id: 1,
                        parent_id: None,
                        properties: make_props(0.0),
                    },
                    RetainedLayerOp::UpdateContent {
                        layer_id: 1,
                        content: RetainedLayerContent::Picture {
                            submission: Arc::new(make_cached_image_scene(1, 32, 32)),
                            content_size: [32, 32],
                        },
                    },
                ],
            },
        );

        for i in 1..=500_u32 {
            let mut mutations = vec![RetainedLayerOp::UpdateProperties {
                layer_id: 1,
                properties: make_props(f64::from(i)),
            }];
            if i % 10 == 0 {
                mutations.push(RetainedLayerOp::UpdateContent {
                    layer_id: 1,
                    content: RetainedLayerContent::Picture {
                        submission: Arc::new(make_cached_image_scene(u64::from(i), 32, 32)),
                        content_size: [32, 32],
                    },
                });
            }
            sink.submit_retained_layer_commit(
                u64::from(i) + 1,
                RetainedLayerCommit {
                    viewport_width: 128,
                    viewport_height: 128,
                    scale: 1.0,
                    root_layers: vec![1],
                    mutations,
                },
            );
        }

        {
            let inner = sink.inner.lock().expect("lock mailbox");
            // Only the initial Create commit and the single latest UpdateProperties+UpdateContent
            // commit remain queued (O(1) memory across 500 commits).
            assert_eq!(inner.retained_commits.len(), 2);
            assert_eq!(inner.retained_commits[0].1.mutations.len(), 1);
            assert!(matches!(
                inner.retained_commits[0].1.mutations[0],
                RetainedLayerOp::Create { layer_id: 1, .. }
            ));
            assert_eq!(inner.retained_commits[1].1.mutations.len(), 2);
            assert!(matches!(
                &inner.retained_commits[1].1.mutations[0],
                RetainedLayerOp::UpdateProperties {
                    layer_id: 1,
                    properties
                } if (properties.transform.e - 500.0).abs() < f64::EPSILON
            ));
            assert!(matches!(
                inner.retained_commits[1].1.mutations[1],
                RetainedLayerOp::UpdateContent { layer_id: 1, .. }
            ));
        }

        // Destroy(1) strips earlier non-barrier updates after Create(1), leaving [Create(1), Destroy(1)].
        sink.submit_retained_layer_commit(
            600,
            RetainedLayerCommit {
                viewport_width: 128,
                viewport_height: 128,
                scale: 1.0,
                root_layers: Vec::new(),
                mutations: vec![RetainedLayerOp::Destroy { layer_id: 1 }],
            },
        );
        let work = sink.take_pending_updates(0, (128, 128));
        assert_eq!(work.retained_commits.len(), 2);
        assert!(matches!(
            work.retained_commits[0].1.mutations.as_slice(),
            [RetainedLayerOp::Create { layer_id: 1, .. }]
        ));
        assert!(matches!(
            work.retained_commits[1].1.mutations.as_slice(),
            [RetainedLayerOp::Destroy { layer_id: 1 }]
        ));
        assert_eq!(work.retained_commits[1].1.root_layers, Vec::<u64>::new());
    }

    #[test]
    fn interleaved_canvas_uploads_keep_global_order_across_barriers_and_drains() {
        let sink = SceneReplaySink::new();
        let upload = |id, byte| {
            sink.put_canvas_2d_pixels(id, 0, 0, 1, 1, vec![byte; 4], PixelFormat::Rgba8, true);
        };
        for id in 1..=512 {
            upload(id, 1);
        }
        let _reply = sink.request_canvas_2d_readback(33, 0, 0, 1, 1, PixelFormat::Rgba8, false);
        for id in (1..=512).rev() {
            upload(id, 2);
        }
        let work = sink.take_pending_updates(0, (1, 1));
        let [
            Canvas2DCommand::PutPixels {
                canvas_id: 33,
                pixels,
                ..
            },
            Canvas2DCommand::Readback { canvas_id: 33, .. },
            rest @ ..,
        ] = work.canvas_2d.as_slice()
        else {
            panic!("readback lost its preceding upload");
        };
        assert_eq!(pixels, &[1; 4]);
        assert_eq!(rest.len(), 512);
        for (cmd, id) in rest.iter().zip((1..=512).rev()) {
            assert!(
                matches!(cmd, Canvas2DCommand::PutPixels { canvas_id, pixels, .. } if *canvas_id == id && pixels == &[2; 4])
            );
        }
        upload(33, 3);
        let work = sink.take_pending_updates(0, (1, 1));
        assert!(
            matches!(work.canvas_2d.as_slice(), [Canvas2DCommand::PutPixels { canvas_id: 33, pixels, .. }] if pixels == &[3; 4])
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies 500 back-to-back PutPixels coalesce cleanly across CommitOps and Readback barriers"
    )]
    fn put_canvas_2d_pixels_coalesces_500_updates_while_preserving_commit_and_readback_barriers() {
        let sink = SceneReplaySink::new();
        let canvas_a = 1_u64;
        let canvas_b = 2_u64;

        sink.create_canvas_2d(canvas_a, 50, 50, PixelFormat::Rgba8, ColorSpace::Srgb);
        // Queue a smaller subrect followed by 500 full-canvas PutPixels -> all coalesce to 1!
        sink.put_canvas_2d_pixels(
            canvas_a,
            10,
            10,
            10,
            10,
            vec![1; 10 * 10 * 4],
            PixelFormat::Rgba8,
            true,
        );
        for i in 1..=500_u32 {
            let tag = u8::try_from(i % 251).expect("tag fits u8");
            sink.put_canvas_2d_pixels(
                canvas_a,
                0,
                0,
                50,
                50,
                vec![tag; 50 * 50 * 4],
                PixelFormat::Rgba8,
                true,
            );
        }

        // CommitOps barrier must protect the pre-draw PutPixels.
        sink.commit_canvas_2d_ops(canvas_a, make_cached_image_scene(1, 50, 50), false);
        sink.put_canvas_2d_pixels(
            canvas_a,
            0,
            0,
            50,
            50,
            vec![77; 50 * 50 * 4],
            PixelFormat::Rgba8,
            true,
        );

        // Readback barrier must protect the pre-readback PutPixels.
        let _rx =
            sink.request_canvas_2d_readback(canvas_a, 0, 0, 50, 50, PixelFormat::Rgba8, false);
        sink.put_canvas_2d_pixels(
            canvas_b,
            0,
            0,
            8,
            8,
            vec![99; 8 * 8 * 4],
            PixelFormat::Rgba8,
            true,
        );
        for i in 1..=500_u32 {
            let tag = u8::try_from((i + 7) % 251).expect("tag fits u8");
            sink.put_canvas_2d_pixels(
                canvas_a,
                0,
                0,
                50,
                50,
                vec![tag; 50 * 50 * 4],
                PixelFormat::Rgba8,
                true,
            );
        }

        let work = sink.take_pending_updates(0, (50, 50));
        // Expected FIFO:
        // 0: Create(A)
        // 1: PutPixels(A, tag=500%251=249)
        // 2: CommitOps(A)
        // 3: PutPixels(A, tag=77)
        // 4: Readback(A)
        // 5: PutPixels(B, tag=99)
        // 6: PutPixels(A, tag=507%251=5)
        assert_eq!(work.canvas_2d.len(), 7);
        assert!(matches!(
            work.canvas_2d[0],
            Canvas2DCommand::Create { canvas_id: 1, .. }
        ));
        assert!(matches!(
            &work.canvas_2d[1],
            Canvas2DCommand::PutPixels {
                canvas_id: 1,
                pixels,
                ..
            } if pixels[0] == 249
        ));
        assert!(matches!(
            work.canvas_2d[2],
            Canvas2DCommand::CommitOps { canvas_id: 1, .. }
        ));
        assert!(matches!(
            &work.canvas_2d[3],
            Canvas2DCommand::PutPixels {
                canvas_id: 1,
                pixels,
                ..
            } if pixels[0] == 77
        ));
        assert!(matches!(
            work.canvas_2d[4],
            Canvas2DCommand::Readback { canvas_id: 1, .. }
        ));
        assert!(matches!(
            &work.canvas_2d[5],
            Canvas2DCommand::PutPixels {
                canvas_id: 2,
                pixels,
                ..
            } if pixels[0] == 99
        ));
        assert!(matches!(
            &work.canvas_2d[6],
            Canvas2DCommand::PutPixels {
                canvas_id: 1,
                pixels,
                ..
            } if pixels[0] == 5
        ));
    }

    #[test]
    fn clear_retained_layers_also_clears_stale_flat_submission() {
        let sink = SceneReplaySink::new();
        sink.submit_scene(make_cached_image_scene(1, 320, 200));
        sink.submit_retained_layer_commit(
            1,
            RetainedLayerCommit {
                viewport_width: 320,
                viewport_height: 200,
                scale: 1.0,
                root_layers: Vec::new(),
                mutations: Vec::new(),
            },
        );

        sink.clear_retained_layers();

        let work = sink.take_pending_updates(0, (320, 200));
        assert!(work.clear_retained);
        assert!(work.submission.is_none());
        assert_eq!(work.retained_commits.len(), 0);
        assert!(!work.has_retained_state);
    }

    fn scroll_test_commit(generation: u64) -> (u64, RetainedLayerCommit) {
        use monel_gpu_process::scene::{RetainedLayerProps, Transform2d};
        (
            generation,
            RetainedLayerCommit {
                viewport_width: 320,
                viewport_height: 200,
                scale: 1.0,
                root_layers: vec![1],
                mutations: vec![RetainedLayerOp::Create {
                    layer_id: 1,
                    parent_id: None,
                    properties: RetainedLayerProps {
                        bounds: kurbo::Rect::new(0.0, 0.0, 320.0, 2000.0),
                        anchor_point: [0.0, 0.0],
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
                    },
                }],
            },
        )
    }

    fn scroll_root(layer_id: u64, offset_y: f64, extent_y: f64) -> RetainedScrollRoot {
        RetainedScrollRoot {
            layer_id,
            offset: [0.0, offset_y],
            extent: [0.0, extent_y],
        }
    }

    #[test]
    fn staged_scroll_replays_unacked_and_clamps_to_extent() {
        let sink = SceneReplaySink::new();
        sink.set_scroll_process_id(7);
        let (generation, commit) = scroll_test_commit(1);
        sink.submit_retained_layer_commit_with_scroll(
            generation,
            commit,
            0,
            Some(scroll_root(1, 0.0, 600.0)),
        );
        let work = sink.take_pending_updates(0, (320, 200));
        // Grant establishment itself queues a scroll op with zero delta.
        assert_eq!(
            work.retained_scroll_set,
            Some(RetainedScrollSet::Set(1, [0.0, 0.0]))
        );

        sink.stage_scroll(10, [0.0, 80.0]);
        sink.stage_scroll(11, [0.0, 40.0]);
        sink.stage_scroll(12, [0.0, 900.0]); // clamps to extent
        let work = sink.take_pending_updates(0, (320, 200));
        assert_eq!(
            work.retained_scroll_set,
            Some(RetainedScrollSet::Set(1, [0.0, 600.0]))
        );

        // Commit acks wheel seq 10 and moves authoritative offset to 120: the
        // staged offset becomes 120 + clamped replay of 40+900 = 600 total.
        let (generation2, commit2) = scroll_test_commit(2);
        sink.submit_retained_layer_commit_with_scroll(
            generation2,
            commit2,
            10,
            Some(scroll_root(1, 120.0, 600.0)),
        );
        let work = sink.take_pending_updates(0, (320, 200));
        assert_eq!(
            work.retained_scroll_set,
            Some(RetainedScrollSet::Set(1, [0.0, 480.0]))
        );
    }

    #[test]
    fn staged_scroll_without_grant_is_noop_and_clear_revokes() {
        let sink = SceneReplaySink::new();
        sink.set_scroll_process_id(7);
        sink.stage_scroll(1, [0.0, 50.0]);
        let work = sink.take_pending_updates(0, (320, 200));
        assert!(work.retained_scroll_set.is_none());

        let (generation, commit) = scroll_test_commit(1);
        sink.submit_retained_layer_commit_with_scroll(
            generation,
            commit,
            0,
            Some(scroll_root(1, 0.0, 600.0)),
        );
        sink.stage_scroll(1, [0.0, 50.0]);
        sink.clear_scroll_grant();
        let work = sink.take_pending_updates(0, (320, 200));
        assert_eq!(work.retained_scroll_set, Some(RetainedScrollSet::Clear));

        // Once revoked, staging resumes no-ops until a fresh commit re-grants.
        sink.stage_scroll(2, [0.0, 50.0]);
        let work = sink.take_pending_updates(0, (320, 200));
        assert!(work.retained_scroll_set.is_none());
    }

    #[test]
    fn scroll_root_none_revokes_grant_on_commit() {
        let sink = SceneReplaySink::new();
        sink.set_scroll_process_id(7);
        let (generation, commit) = scroll_test_commit(1);
        sink.submit_retained_layer_commit_with_scroll(
            generation,
            commit,
            0,
            Some(scroll_root(1, 0.0, 600.0)),
        );
        sink.stage_scroll(7, [0.0, 50.0]);
        let (generation2, commit2) = scroll_test_commit(2);
        // An eligibility loss arrives as scroll_root: None on the commit.
        sink.submit_retained_layer_commit_with_scroll(generation2, commit2, 0, None);
        let work = sink.take_pending_updates(0, (320, 200));
        assert_eq!(work.retained_scroll_set, Some(RetainedScrollSet::Clear));
    }

    #[test]
    fn staged_scroll_pending_fifo_bounds_staging() {
        let sink = SceneReplaySink::new();
        sink.set_scroll_process_id(7);
        let (generation, commit) = scroll_test_commit(1);
        sink.submit_retained_layer_commit_with_scroll(
            generation,
            commit,
            0,
            Some(scroll_root(1, 0.0, 600.0)),
        );
        for seq in 1..=MAX_STAGED_SCROLL_DELTAS + 4 {
            sink.stage_scroll(u64::try_from(seq).expect("seq fits"), [0.0, 1.0]);
        }
        {
            let inner = sink.inner.lock().expect("lock mailbox");
            let grant = inner.scroll_grant.as_ref().expect("grant armed");
            assert_eq!(grant.pending.len(), MAX_STAGED_SCROLL_DELTAS);
        }
        let work = sink.take_pending_updates(0, (320, 200));
        let staged_max = f64::from(u32::try_from(MAX_STAGED_SCROLL_DELTAS).expect("fits"));
        assert_eq!(
            work.retained_scroll_set,
            Some(RetainedScrollSet::Set(1, [0.0, staged_max]))
        );
    }

    #[test]
    fn staged_scroll_pause_persists_through_skipped_seq() {
        let sink = SceneReplaySink::new();
        sink.set_scroll_process_id(7);
        let (generation, commit) = scroll_test_commit(1);
        sink.submit_retained_layer_commit_with_scroll(
            generation,
            commit,
            0,
            Some(scroll_root(1, 0.0, 600.0)),
        );
        for seq in 1..=u64::try_from(MAX_STAGED_SCROLL_DELTAS).expect("fits") {
            sink.stage_scroll(seq, [0.0, 1.0]);
        }
        // Saturated: this wheel is skipped and staging pauses behind its seq.
        sink.stage_scroll(1_000, [0.0, 5.0]);
        {
            let inner = sink.inner.lock().expect("lock mailbox");
            let grant = inner.scroll_grant.as_ref().expect("grant armed");
            assert_eq!(grant.paused_through, Some(1_000));
            assert_eq!(grant.pending.len(), MAX_STAGED_SCROLL_DELTAS);
        }

        // A partial ack frees FIFO space but must NOT resume staging: the
        // skipped wheel (and everything after it) is still unaccounted.
        let (generation2, commit2) = scroll_test_commit(2);
        sink.submit_retained_layer_commit_with_scroll(
            generation2,
            commit2,
            4,
            Some(scroll_root(1, 4.0, 600.0)),
        );
        // The paused window itself skips new wheels and extends the horizon.
        sink.stage_scroll(1_001, [0.0, 5.0]);
        {
            let inner = sink.inner.lock().expect("lock mailbox");
            let grant = inner.scroll_grant.as_ref().expect("grant armed");
            assert_eq!(
                grant.paused_through,
                Some(1_001),
                "partial ack must not resume staged scrolling"
            );
            assert_eq!(grant.pending.len(), MAX_STAGED_SCROLL_DELTAS - 4);
        }

        // Acknowledging only the originally staged seqs still cannot resume:
        // the horizon sits at the last skipped wheel.
        let last_staged = u64::try_from(MAX_STAGED_SCROLL_DELTAS).expect("fits");
        let (generation3, commit3) = scroll_test_commit(3);
        sink.submit_retained_layer_commit_with_scroll(
            generation3,
            commit3,
            last_staged,
            Some(scroll_root(1, 40.0, 600.0)),
        );
        sink.stage_scroll(1_002, [0.0, 5.0]);
        {
            let inner = sink.inner.lock().expect("lock mailbox");
            let grant = inner.scroll_grant.as_ref().expect("grant armed");
            assert_eq!(grant.paused_through, Some(1_002));
            assert!(grant.pending.is_empty());
        }

        // Once the ack horizon covers the skipped-through seq, staging resumes.
        let (generation4, commit4) = scroll_test_commit(4);
        sink.submit_retained_layer_commit_with_scroll(
            generation4,
            commit4,
            1_002,
            Some(scroll_root(1, 40.0, 600.0)),
        );
        sink.stage_scroll(1_003, [0.0, 10.0]);
        let work = sink.take_pending_updates(0, (320, 200));
        assert_eq!(
            work.retained_scroll_set,
            Some(RetainedScrollSet::Set(1, [0.0, 10.0]))
        );
    }

    #[test]
    fn staged_scroll_reversal_and_stale_layer_reset() {
        let sink = SceneReplaySink::new();
        sink.set_scroll_process_id(7);
        let (generation, commit) = scroll_test_commit(1);
        sink.submit_retained_layer_commit_with_scroll(
            generation,
            commit,
            0,
            Some(scroll_root(1, 0.0, 600.0)),
        );
        // Down then back up: deltas compose, net 150px.
        sink.stage_scroll(1, [0.0, 200.0]);
        sink.stage_scroll(2, [0.0, -50.0]);
        let work = sink.take_pending_updates(0, (320, 200));
        assert_eq!(
            work.retained_scroll_set,
            Some(RetainedScrollSet::Set(1, [0.0, 150.0]))
        );

        // A commit naming a DIFFERENT scroll layer replaces the grant and drops
        // pending deltas staged against the dead layer.
        let (generation2, commit2) = scroll_test_commit(2);
        sink.submit_retained_layer_commit_with_scroll(
            generation2,
            commit2,
            0,
            Some(scroll_root(9, 30.0, 500.0)),
        );
        let work = sink.take_pending_updates(0, (320, 200));
        assert_eq!(
            work.retained_scroll_set,
            Some(RetainedScrollSet::Set(9, [0.0, 0.0]))
        );
        {
            let inner = sink.inner.lock().expect("lock mailbox");
            let grant = inner.scroll_grant.as_ref().expect("grant armed");
            assert_eq!(grant.layer_id, 9);
            assert!(grant.pending.is_empty());
        }
        // Staging now applies to the replacement layer only.
        sink.stage_scroll(5, [0.0, 40.0]);
        let work = sink.take_pending_updates(0, (320, 200));
        assert_eq!(
            work.retained_scroll_set,
            Some(RetainedScrollSet::Set(9, [0.0, 40.0]))
        );
    }

    #[test]
    fn surface_drop_detaches_only_when_owning_runtime() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let sink = SceneReplaySink::new();
        let detached = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&detached);
        sink.set_detach_callback(Arc::new(move || {
            flag.store(true, Ordering::Relaxed);
        }));

        // A surface that never owned the attached runtime must not detach or
        // fire the presentation-detach callback.
        drop(MonelGpuSurface::new(sink.clone()));
        assert!(!detached.load(Ordering::Relaxed));

        let Ok(runtime) = RenderRuntime::new() else {
            return; // no GPU in this test environment
        };
        let runtime = Arc::new(runtime);
        sink.attach_runtime(Arc::clone(&runtime));
        let mut surface = MonelGpuSurface::new(sink.clone());
        surface.runtime = Some(Arc::clone(&runtime));
        drop(surface);
        assert!(
            detached.load(Ordering::Relaxed),
            "owning surface drop must fire the detach callback"
        );
        assert!(
            !sink.has_attached_runtime(),
            "owning surface drop must detach the runtime"
        );

        // An explicit detach notifies the same way outside the lock.
        sink.attach_runtime(Arc::clone(&runtime));
        detached.store(false, Ordering::Relaxed);
        sink.detach_runtime(&runtime);
        assert!(
            detached.load(Ordering::Relaxed),
            "explicit detach_runtime must fire the detach callback"
        );
        assert!(!sink.has_attached_runtime());
    }

    #[test]
    fn display_subscription_reports_a_poisoned_mailbox() {
        let sink = SceneReplaySink::new();
        let mailbox = Arc::clone(&sink.inner);
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = mailbox.lock().unwrap();
            panic!("poison the scene mailbox");
        }));
        assert!(failed.is_err());
        assert!(sink.subscribe_display().is_err());
    }

    #[test]
    fn display_subscription_tracks_the_latest_demand_across_remounts() {
        let sink = SceneReplaySink::new();
        sink.set_vsync_active(true);
        let (active, rx) = sink.subscribe_display().unwrap();
        assert!(active);
        sink.set_vsync_active(false);
        sink.set_vsync_active(true);
        assert!(rx.try_recv().unwrap());
        assert!(rx.is_empty());
        drop(rx);
        sink.set_vsync_active(false);
        let (active, rx) = sink.subscribe_display().unwrap();
        assert!(!active);
        sink.set_vsync_active(true);
        assert!(rx.try_recv().unwrap());
    }

    #[test]
    fn display_tick_does_not_wait_for_gpu_resource_drain() {
        let sink = SceneReplaySink::new();
        let mut clock = DisplayClock::new(sink.clone());
        let (tx, rx) = std::sync::mpsc::channel();
        sink.set_vsync_callback(Arc::new(move |fps| tx.send(fps).unwrap()));
        sink.set_vsync_active(true);
        let _draining = sink.drain_lock.lock().unwrap();
        clock.tick(None, std::time::Duration::ZERO);
        assert_eq!(rx.try_recv().unwrap(), DEFAULT_PRESENTATION_FPS);
    }

    #[test]
    fn display_demand_can_stop_during_a_frame_and_restart_after_idle() {
        use std::time::{Duration, Instant};
        let sink = SceneReplaySink::new();
        let mut clock = DisplayClock::new(sink.clone());
        let (tx, rx) = std::sync::mpsc::channel();
        let mailbox = Arc::downgrade(&sink.inner);
        let drain = Arc::clone(&sink.drain_lock);
        sink.set_vsync_callback(Arc::new(move |fps| {
            let _guard = drain
                .try_lock()
                .expect("tick must precede the resource drain");
            mailbox.upgrade().unwrap().try_lock().unwrap().vsync.active = false;
            tx.send(fps).unwrap();
        }));
        let start = Instant::now();
        let interval = Duration::from_secs_f64(1.0 / 60.0);
        clock.tick(Some(start), interval);
        assert!(rx.try_recv().is_err());
        for elapsed in [interval, Duration::from_millis(300), Duration::from_secs(4)] {
            sink.set_vsync_active(true);
            clock.tick(Some(start + elapsed), elapsed);
            assert_eq!(rx.try_recv().unwrap(), 60);
            clock.tick(Some(start + elapsed + interval), interval);
            assert!(rx.try_recv().is_err());
        }
    }

    #[test]
    fn display_cadence_tracks_continuous_frames_but_excludes_idle_time() {
        use std::time::{Duration, Instant};
        let sink = SceneReplaySink::new();
        let mut clock = DisplayClock::new(sink.clone());
        let (tx, rx) = std::sync::mpsc::channel();
        sink.set_vsync_callback(Arc::new(move |fps| tx.send(fps).unwrap()));
        let start = Instant::now();
        let interval = Duration::from_secs_f64(1.0 / 120.0);
        sink.set_vsync_active(true);
        clock.tick(Some(start), Duration::ZERO);
        assert_eq!(rx.try_recv().unwrap(), DEFAULT_PRESENTATION_FPS);
        sink.set_vsync_active(true);
        clock.tick(Some(start + interval), interval);
        assert_eq!(rx.try_recv().unwrap(), 120);
        sink.set_vsync_active(false);
        sink.set_vsync_active(true);
        let idle = Duration::from_millis(300);
        clock.tick(Some(start + interval + idle), idle);
        assert_eq!(rx.try_recv().unwrap(), 120);
        clock.tick(Some(start + interval + idle + idle), Duration::ZERO);
        assert_eq!(rx.try_recv().unwrap(), 120);
    }

    #[test]
    fn presentation_fps_measures_pairs_and_rejects_stale_cadence() {
        use std::time::{Duration, Instant};

        let t0 = Instant::now();
        let d60 = Duration::from_secs_f64(1.0 / 60.0);
        let d90 = Duration::from_secs_f64(1.0 / 90.0);
        let d120 = Duration::from_secs_f64(1.0 / 120.0);

        // Consecutive presentation pairs measure the true cadence.
        assert_eq!(presentation_fps(Some(t0), Some(t0 + d60), d60), Some(60));
        assert_eq!(presentation_fps(Some(t0), Some(t0 + d90), d90), Some(90));
        assert_eq!(presentation_fps(Some(t0), Some(t0 + d120), d120), Some(120));

        // Missing timestamps fall back to the frame delta.
        assert_eq!(presentation_fps(None, Some(t0), d60), Some(60));
        assert_eq!(presentation_fps(None, None, d120), Some(120));
        assert_eq!(presentation_fps(Some(t0), None, d90), Some(90));

        // Non-increasing or idle-gapped pairs are no cadence: `None` keeps the
        // caller's last valid rate.
        assert_eq!(presentation_fps(Some(t0), Some(t0), d60), None);
        assert_eq!(presentation_fps(Some(t0 + d60), Some(t0), d60), None);
        assert_eq!(
            presentation_fps(Some(t0), Some(t0 + Duration::from_secs(5)), d60),
            None
        );

        // A zero delta is not a 240Hz display, and a stale delta is not a
        // 1fps display after a long idle.
        assert_eq!(presentation_fps(None, None, Duration::ZERO), None);
        assert_eq!(presentation_fps(None, Some(t0), Duration::ZERO), None);
        assert_eq!(presentation_fps(None, None, Duration::from_secs(2)), None);
    }
}
