//! Protocol lifecycle state machine (`ProtocolSession`) enforcing handshake ordering,
//! active page tracking, request correlation, frame replay validation, lease discipline,
//! and crash revocation.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::draw::{ColorSpace, SceneReplay, SceneReplaySummary};
use crate::error::{SessionError, ValidationError};
use crate::framing::IpcEnvelope;
use crate::layers::{
    LayerContentKind, LayerMutation, ScrollRoot, validate_layer_content_header,
    validate_layer_tree_acyclic,
};
use crate::lease::{LeaseKind, LeaseMetadata, LeaseTable};
use crate::messages::{EngineToHost, HostToEngine, ImagePixelFormat};
use crate::{
    MAX_ACTIVE_PAGES, MAX_CANVASES_PER_PAGE, MAX_LAYER_CHILDREN, MAX_LAYER_MUTATIONS_PER_COMMIT,
    MAX_LAYERS_PER_PAGE, PROTOCOL_VERSION, Validate, canvas_2d_image_id,
};

struct CommitFrameOutcome {
    summary: SceneReplaySummary,
    unpacked_ops: Option<Vec<crate::draw::DrawOp>>,
}

/// Lifecycle state of one IPC session between the host and an engine process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionState {
    /// Initial state before [`HostToEngine::Hello`] is sent.
    AwaitingHello,
    /// `Hello` was sent; awaiting [`EngineToHost::Ready`].
    AwaitingReady {
        /// Frame payload budget proposed in `Hello`.
        negotiated_max_message_bytes: usize,
    },
    /// Handshake complete; normal page, network, and rendering commands allowed.
    Active {
        /// Negotiated maximum `MessagePack` payload size in bytes.
        negotiated_max_message_bytes: usize,
        /// Engine name reported in `Ready`.
        engine_name: String,
    },
    /// [`HostToEngine::Shutdown`] was issued; no further host commands allowed.
    ShuttingDown,
    /// Terminal state after an engine crash or unrecoverable disconnect.
    Failed {
        /// Diagnostic failure reason.
        reason: String,
    },
}

impl SessionState {
    /// Returns a concise static label for error reporting.
    pub const fn label(&self) -> &'static str {
        match self {
            Self::AwaitingHello => "AwaitingHello",
            Self::AwaitingReady { .. } => "AwaitingReady",
            Self::Active { .. } => "Active",
            Self::ShuttingDown => "ShuttingDown",
            Self::Failed { .. } => "Failed",
        }
    }
}

/// Tracked per-page state inside [`ProtocolSession`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageSessionState {
    /// Page identifier.
    pub page_id: u64,
    /// Current viewport width in logical pixels.
    pub width: u32,
    /// Current viewport height in logical pixels.
    pub height: u32,
    /// Current device scale factor.
    pub scale: f32,
    /// Current page zoom multiplier.
    pub zoom: f32,
    /// Highest committed frame generation (`0` before first frame).
    pub last_frame_generation: u64,
    /// Highest host->engine envelope sequence carrying a `Wheel` to this page
    /// (`0` before the first wheel event).
    pub last_wheel_seq: u64,
    /// Highest `wheel_ack` value committed via `CommitLayerTree` (`0` when none).
    pub last_wheel_ack: u64,
    /// Highest `processed_seq` watermark committed via `CommitLayerTree` (`0`
    /// when none).
    pub last_processed_seq: u64,
}

/// Tracked per-canvas state for a Remote 2D Canvas inside [`ProtocolSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Canvas2DSessionState {
    /// Owning page identifier.
    pub page_id: u64,
    /// Remote 2D Canvas identifier.
    pub canvas_id: u64,
    /// Canvas width in pixels.
    pub width: u32,
    /// Canvas height in pixels.
    pub height: u32,
    /// Backing pixel format.
    pub format: ImagePixelFormat,
    /// Backing color space.
    pub color_space: ColorSpace,
    /// Highest committed canvas op generation (`0` before first commit).
    pub last_generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Canvas2DReadbackTrack {
    page_id: u64,
    canvas_id: u64,
    width: u32,
    height: u32,
    format: ImagePixelFormat,
}

#[derive(Debug, Clone, Default)]
struct PageLayerTreeState {
    root_layers: Vec<u64>,
    children_by_layer: BTreeMap<u64, Vec<u64>>,
    parent_by_layer: BTreeMap<u64, Option<u64>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FetchTrack {
    page_id: u64,
    head_received: bool,
}

/// Summary of state torn down when [`ProtocolSession::on_engine_crash`] executes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrashRevocationReport {
    /// All active leases revoked on crash.
    pub revoked_leases: Vec<LeaseMetadata>,
    /// Active pages invalidated by the crash.
    pub closed_pages: Vec<u64>,
    /// In-flight fetch request IDs aborted by the crash.
    pub aborted_fetches: Vec<u64>,
    /// In-flight `EvalJs` request IDs aborted by the crash.
    pub aborted_js_requests: Vec<u64>,
    /// In-flight canvas readback request IDs aborted by the crash.
    pub aborted_readbacks: Vec<u64>,
}

const MAX_COMPLETED_FETCH_HISTORY: usize = 1024;

/// Validates every host and engine message against the IPC protocol state machine,
/// [`SceneReplay`] display-list invariants, and [`LeaseTable`] capability rules.
#[derive(Debug)]
pub struct ProtocolSession {
    state: SessionState,
    pages: BTreeMap<u64, PageSessionState>,
    canvases: BTreeMap<(u64, u64), Canvas2DSessionState>,
    layer_trees: BTreeMap<u64, PageLayerTreeState>,
    pending_fetches: BTreeMap<u64, FetchTrack>,
    completed_fetches: VecDeque<u64>,
    pending_js: BTreeMap<u64, u64>,
    pending_readbacks: BTreeMap<u64, u64>,
    pending_canvas2d_readbacks: BTreeMap<u64, Canvas2DReadbackTrack>,
    registered_fonts: BTreeSet<u64>,
    registered_images: BTreeSet<u64>,
    leases: LeaseTable,
    last_host_seq: Option<u64>,
    last_engine_seq: Option<u64>,
}

impl Default for ProtocolSession {
    fn default() -> Self {
        Self::new()
    }
}

impl ProtocolSession {
    /// Creates a new session in [`SessionState::AwaitingHello`].
    pub fn new() -> Self {
        Self {
            state: SessionState::AwaitingHello,
            pages: BTreeMap::new(),
            canvases: BTreeMap::new(),
            layer_trees: BTreeMap::new(),
            pending_fetches: BTreeMap::new(),
            completed_fetches: VecDeque::new(),
            pending_js: BTreeMap::new(),
            pending_readbacks: BTreeMap::new(),
            pending_canvas2d_readbacks: BTreeMap::new(),
            registered_fonts: BTreeSet::new(),
            registered_images: BTreeSet::new(),
            leases: LeaseTable::new(),
            last_host_seq: None,
            last_engine_seq: None,
        }
    }

    /// Returns the current [`SessionState`].
    pub const fn state(&self) -> &SessionState {
        &self.state
    }

    /// Returns `true` if the session handshake succeeded and is currently active.
    pub const fn is_active(&self) -> bool {
        matches!(self.state, SessionState::Active { .. })
    }

    /// Returns the tracked state for `page_id`, if currently open.
    pub fn page(&self, page_id: u64) -> Option<&PageSessionState> {
        self.pages.get(&page_id)
    }

    /// Returns an iterator over currently open page identifiers.
    pub fn active_page_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.pages.keys().copied()
    }

    /// Returns the number of currently open pages.
    pub fn active_page_count(&self) -> usize {
        self.pages.len()
    }

    /// Returns read-only access to the session's [`LeaseTable`].
    pub const fn leases(&self) -> &LeaseTable {
        &self.leases
    }

    /// Returns mutable access to the session's [`LeaseTable`].
    pub const fn leases_mut(&mut self) -> &mut LeaseTable {
        &mut self.leases
    }

    /// Returns whether `font_id` has been registered in this session.
    pub fn is_font_registered(&self, font_id: u64) -> bool {
        self.registered_fonts.contains(&font_id)
    }

    /// Returns whether `image_id` has been registered in this session.
    pub fn is_image_registered(&self, image_id: u64) -> bool {
        self.registered_images.contains(&image_id)
    }

    /// Registers a Process-1 host-uploaded image ID (such as a decoded video frame)
    /// so subsequent `CommitFrame` `OpDrawImage` commands referencing it pass validation.
    pub fn register_host_image(&mut self, image_id: u64) {
        if image_id != 0 {
            self.registered_images.insert(image_id);
        }
    }

    /// Unregisters a previously registered Process-1 host-uploaded image ID.
    pub fn unregister_host_image(&mut self, image_id: u64) {
        self.registered_images.remove(&image_id);
    }

    /// Returns tracked state for a Remote 2D Canvas on `page_id`, if active.
    pub fn canvas(&self, page_id: u64, canvas_id: u64) -> Option<&Canvas2DSessionState> {
        self.canvases.get(&(page_id, canvas_id))
    }

    /// Returns the number of active retained layers on `page_id`.
    pub fn page_layer_count(&self, page_id: u64) -> usize {
        self.layer_trees
            .get(&page_id)
            .map_or(0, |tree| tree.children_by_layer.len())
    }

    /// Validates a framed host->engine envelope (version, monotonic `seq`, and state transition).
    ///
    /// # Errors
    ///
    /// Returns [`SessionError`] on wrong version, non-monotonic sequence, validation failure,
    /// or out-of-state command.
    pub fn on_host_envelope(
        &mut self,
        envelope: &IpcEnvelope<HostToEngine>,
    ) -> Result<(), SessionError> {
        if envelope.version != PROTOCOL_VERSION {
            return Err(SessionError::UnsupportedVersion {
                expected: PROTOCOL_VERSION,
                actual: envelope.version,
            });
        }
        if let Some(last) = self.last_host_seq
            && envelope.seq <= last
        {
            return Err(SessionError::NonMonotonicSequence {
                direction: "host->engine",
                last,
                actual: envelope.seq,
            });
        }
        self.on_host_message(&envelope.payload)?;
        if let HostToEngine::Wheel { page_id, .. } = &envelope.payload
            && let Some(page) = self.pages.get_mut(page_id)
        {
            page.last_wheel_seq = envelope.seq;
        }
        self.last_host_seq = Some(envelope.seq);
        Ok(())
    }

    /// Validates a framed engine->host envelope (version, monotonic `seq`, and state transition).
    ///
    /// Returns `Some(SceneReplaySummary)` when the message is [`EngineToHost::CommitFrame`].
    ///
    /// # Errors
    ///
    /// Returns [`SessionError`] on wrong version, non-monotonic sequence, validation failure,
    /// or out-of-state event.
    pub fn on_engine_envelope(
        &mut self,
        envelope: &IpcEnvelope<EngineToHost>,
    ) -> Result<Option<SceneReplaySummary>, SessionError> {
        self.on_engine_envelope_take_ops(envelope)
            .map(|(summary, _)| summary)
    }

    /// Validates a framed engine->host envelope and, for
    /// [`EngineToHost::CommitFramePacked`], returns the decoded [`crate::draw::DrawOp`]
    /// list so callers avoid decoding `packed_ops` a second time.
    ///
    /// # Errors
    ///
    /// Returns [`SessionError`] on wrong version, non-monotonic sequence, validation
    /// failure, malformed packed ops, or out-of-state event.
    pub fn on_engine_envelope_take_ops(
        &mut self,
        envelope: &IpcEnvelope<EngineToHost>,
    ) -> Result<(Option<SceneReplaySummary>, Option<Vec<crate::draw::DrawOp>>), SessionError> {
        if envelope.version != PROTOCOL_VERSION {
            return Err(SessionError::UnsupportedVersion {
                expected: PROTOCOL_VERSION,
                actual: envelope.version,
            });
        }
        if let Some(last) = self.last_engine_seq
            && envelope.seq <= last
        {
            return Err(SessionError::NonMonotonicSequence {
                direction: "engine->host",
                last,
                actual: envelope.seq,
            });
        }
        let result = self.on_engine_message_take_ops(&envelope.payload)?;
        self.last_engine_seq = Some(envelope.seq);
        Ok(result)
    }

    /// Validates and applies one [`HostToEngine`] message against the session state machine.
    ///
    /// # Errors
    ///
    /// Returns [`SessionError`] if validation fails or the message is illegal in the current state.
    pub fn on_host_message(&mut self, msg: &HostToEngine) -> Result<(), SessionError> {
        msg.validate()?;

        match msg {
            HostToEngine::Hello {
                max_message_bytes, ..
            } => {
                if !matches!(self.state, SessionState::AwaitingHello) {
                    return Err(SessionError::OutOfState {
                        message: msg.variant_name(),
                        state: self.state.label(),
                    });
                }
                self.state = SessionState::AwaitingReady {
                    negotiated_max_message_bytes: *max_message_bytes as usize,
                };
                return Ok(());
            }
            HostToEngine::Shutdown => {
                if matches!(
                    self.state,
                    SessionState::ShuttingDown | SessionState::Failed { .. }
                ) {
                    return Err(SessionError::OutOfState {
                        message: msg.variant_name(),
                        state: self.state.label(),
                    });
                }
                self.state = SessionState::ShuttingDown;
                return Ok(());
            }
            _ => {}
        }

        self.require_active(msg.variant_name())?;
        self.apply_active_host_message(msg)
    }

    fn apply_active_host_message(&mut self, msg: &HostToEngine) -> Result<(), SessionError> {
        match msg {
            HostToEngine::CreatePage {
                page_id,
                width,
                height,
                scale,
            } => self.apply_create_page(*page_id, *width, *height, *scale)?,
            HostToEngine::ClosePage { page_id } => self.apply_close_page(*page_id)?,
            HostToEngine::Resize {
                page_id,
                width,
                height,
                scale,
            } => {
                let page = self.require_page_mut(*page_id)?;
                page.width = *width;
                page.height = *height;
                page.scale = *scale;
            }
            HostToEngine::SetZoom { page_id, zoom } => {
                let page = self.require_page_mut(*page_id)?;
                page.zoom = *zoom;
            }
            HostToEngine::Navigate { page_id, .. }
            | HostToEngine::LoadHtml { page_id, .. }
            | HostToEngine::Reload { page_id }
            | HostToEngine::Stop { page_id }
            | HostToEngine::GoBack { page_id }
            | HostToEngine::GoForward { page_id }
            | HostToEngine::VsyncTick { page_id, .. }
            | HostToEngine::PointerMove { page_id, .. }
            | HostToEngine::PointerButton { page_id, .. }
            | HostToEngine::Wheel { page_id, .. }
            | HostToEngine::Key { page_id, .. }
            | HostToEngine::TextInput { page_id, .. }
            | HostToEngine::CompositionUpdate { page_id, .. }
            | HostToEngine::CompositionCommit { page_id, .. }
            | HostToEngine::FindInPage { page_id, .. } => {
                self.require_page(*page_id)?;
            }
            HostToEngine::EvalJs {
                page_id,
                request_id,
                ..
            } => {
                self.require_page(*page_id)?;
                if self.pending_js.contains_key(request_id) {
                    return Err(SessionError::DuplicateRequest {
                        kind: "eval_js",
                        request_id: *request_id,
                    });
                }
                self.pending_js.insert(*request_id, *page_id);
            }
            HostToEngine::FetchResponseHead { request_id, .. }
            | HostToEngine::FetchResponseChunk { request_id, .. }
            | HostToEngine::FetchResponseComplete { request_id }
            | HostToEngine::FetchResponseFailed { request_id, .. } => {
                self.apply_host_fetch_response(*request_id, msg)?;
            }
            HostToEngine::CanvasReadbackReply { request_id, .. } => {
                self.pending_readbacks
                    .remove(request_id)
                    .ok_or(SessionError::UnknownRequest {
                        kind: "canvas_readback",
                        request_id: *request_id,
                    })?;
            }
            HostToEngine::Canvas2DReadbackReply {
                page_id,
                request_id,
                ok,
                width,
                height,
                pixels,
                ..
            } => self.apply_host_canvas2d_readback_reply(
                *page_id,
                *request_id,
                *ok,
                *width,
                *height,
                pixels,
            )?,
            HostToEngine::MediaCapabilities { .. }
            | HostToEngine::MediaAppendAck { .. }
            | HostToEngine::MediaStateUpdate { .. }
            | HostToEngine::Phase2 { .. }
            | HostToEngine::WsOpened { .. }
            | HostToEngine::WsMessage { .. }
            | HostToEngine::WsError { .. }
            | HostToEngine::WsClosed { .. } => {}
            HostToEngine::ReleaseLease { lease_id } => {
                self.leases.release_by_id(*lease_id)?;
            }
            HostToEngine::Hello { .. } | HostToEngine::Shutdown => {
                unreachable!("Hello and Shutdown are handled before require_active")
            }
        }
        Ok(())
    }

    fn apply_create_page(
        &mut self,
        page_id: u64,
        width: u32,
        height: u32,
        scale: f32,
    ) -> Result<(), SessionError> {
        if self.pages.contains_key(&page_id) {
            return Err(SessionError::DuplicatePage { page_id });
        }
        if self.pages.len() >= MAX_ACTIVE_PAGES {
            return Err(SessionError::TooManyPages {
                max: MAX_ACTIVE_PAGES,
            });
        }
        self.pages.insert(
            page_id,
            PageSessionState {
                page_id,
                width,
                height,
                scale,
                zoom: 1.0,
                last_frame_generation: 0,
                last_wheel_seq: 0,
                last_wheel_ack: 0,
                last_processed_seq: 0,
            },
        );
        Ok(())
    }

    fn apply_close_page(&mut self, page_id: u64) -> Result<(), SessionError> {
        if self.pages.remove(&page_id).is_none() {
            return Err(SessionError::UnknownPage { page_id });
        }
        let closed_canvas_ids: Vec<u64> = self
            .canvases
            .keys()
            .filter_map(|&(pid, cid)| (pid == page_id).then_some(cid))
            .collect();
        for canvas_id in closed_canvas_ids {
            self.canvases.remove(&(page_id, canvas_id));
            self.cleanup_canvas_image_slot(canvas_id);
        }
        self.layer_trees.remove(&page_id);
        self.pending_fetches
            .retain(|_, track| track.page_id != page_id);
        self.pending_js.retain(|_, pid| *pid != page_id);
        self.pending_readbacks.retain(|_, pid| *pid != page_id);
        self.pending_canvas2d_readbacks
            .retain(|_, track| track.page_id != page_id);
        let _ = self.leases.revoke_page(page_id);
        Ok(())
    }

    fn apply_host_canvas2d_readback_reply(
        &mut self,
        page_id: u64,
        request_id: u64,
        ok: bool,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<(), SessionError> {
        let Some(&track) = self.pending_canvas2d_readbacks.get(&request_id) else {
            return Err(SessionError::UnknownRequest {
                kind: "canvas2d_readback",
                request_id,
            });
        };
        if track.page_id != page_id {
            return Err(SessionError::UnknownPage { page_id });
        }
        if ok {
            if width != track.width || height != track.height {
                return Err(SessionError::Validation(
                    ValidationError::InvalidDimensions {
                        field: "canvas2d_readback",
                        width,
                        height,
                        max: crate::MAX_CANVAS_2D_DIM,
                    },
                ));
            }
            let expected = (width as usize)
                .saturating_mul(height as usize)
                .saturating_mul(track.format.bytes_per_pixel());
            if pixels.len() != expected {
                return Err(SessionError::Validation(
                    ValidationError::ByteLengthMismatch {
                        field: "pixels",
                        expected,
                        actual: pixels.len(),
                    },
                ));
            }
        }
        self.pending_canvas2d_readbacks.remove(&request_id);
        Ok(())
    }

    fn apply_host_fetch_response(
        &mut self,
        request_id: u64,
        msg: &HostToEngine,
    ) -> Result<(), SessionError> {
        match msg {
            HostToEngine::FetchResponseHead { .. } => {
                let track = self.pending_fetches.get_mut(&request_id).ok_or(
                    SessionError::UnknownRequest {
                        kind: "fetch",
                        request_id,
                    },
                )?;
                if track.head_received {
                    return Err(SessionError::InvalidFetchState {
                        request_id,
                        reason: "FetchResponseHead already sent for this request",
                    });
                }
                track.head_received = true;
            }
            HostToEngine::FetchResponseChunk { .. } => {
                let track =
                    self.pending_fetches
                        .get(&request_id)
                        .ok_or(SessionError::UnknownRequest {
                            kind: "fetch",
                            request_id,
                        })?;
                if !track.head_received {
                    return Err(SessionError::InvalidFetchState {
                        request_id,
                        reason: "FetchResponseChunk arrived before FetchResponseHead",
                    });
                }
            }
            HostToEngine::FetchResponseComplete { .. } => {
                let track =
                    self.pending_fetches
                        .get(&request_id)
                        .ok_or(SessionError::UnknownRequest {
                            kind: "fetch",
                            request_id,
                        })?;
                if !track.head_received {
                    return Err(SessionError::InvalidFetchState {
                        request_id,
                        reason: "FetchResponseComplete arrived before FetchResponseHead",
                    });
                }
                self.pending_fetches.remove(&request_id);
                self.record_completed_fetch(request_id);
            }
            HostToEngine::FetchResponseFailed { .. } => {
                if self.pending_fetches.remove(&request_id).is_none() {
                    return Err(SessionError::UnknownRequest {
                        kind: "fetch",
                        request_id,
                    });
                }
                self.record_completed_fetch(request_id);
            }
            _ => unreachable!("apply_host_fetch_response only called for fetch responses"),
        }
        Ok(())
    }

    /// Validates and applies one [`EngineToHost`] message against the session state machine.
    ///
    /// Returns `Some(SceneReplaySummary)` when `msg` is [`EngineToHost::CommitFrame`].
    ///
    /// # Errors
    ///
    /// Returns [`SessionError`] if validation fails, display-list replay fails,
    /// a lease is invalid, or the message is illegal in the current state.
    pub fn on_engine_message(
        &mut self,
        msg: &EngineToHost,
    ) -> Result<Option<SceneReplaySummary>, SessionError> {
        self.on_engine_message_take_ops(msg)
            .map(|(summary, _)| summary)
    }

    fn on_engine_message_take_ops(
        &mut self,
        msg: &EngineToHost,
    ) -> Result<(Option<SceneReplaySummary>, Option<Vec<crate::draw::DrawOp>>), SessionError> {
        if let Some(outcome) = self.try_handle_commit_frame(msg)? {
            return Ok((Some(outcome.summary), outcome.unpacked_ops));
        }
        if self.try_handle_canvas_or_layer_commit(msg)? {
            return Ok((None, None));
        }

        msg.validate()?;

        match msg {
            EngineToHost::Ready { engine_name, .. } => {
                let SessionState::AwaitingReady {
                    negotiated_max_message_bytes,
                } = self.state
                else {
                    return Err(SessionError::OutOfState {
                        message: msg.variant_name(),
                        state: self.state.label(),
                    });
                };
                self.state = SessionState::Active {
                    negotiated_max_message_bytes,
                    engine_name: engine_name.clone(),
                };
                return Ok((None, None));
            }
            EngineToHost::Error { .. } => {
                if matches!(
                    self.state,
                    SessionState::AwaitingHello | SessionState::Failed { .. }
                ) {
                    return Err(SessionError::OutOfState {
                        message: msg.variant_name(),
                        state: self.state.label(),
                    });
                }
                return Ok((None, None));
            }
            _ => {}
        }

        self.require_active(msg.variant_name())?;
        self.apply_active_engine_message(msg)
            .map(|summary| (summary, None))
    }

    fn try_handle_commit_frame(
        &mut self,
        msg: &EngineToHost,
    ) -> Result<Option<CommitFrameOutcome>, SessionError> {
        match msg {
            EngineToHost::CommitFrame {
                page_id,
                generation,
                width,
                height,
                scale,
                ops,
                lease_id,
            } => {
                crate::messages::validate_commit_frame_header(
                    *page_id,
                    *generation,
                    *width,
                    *height,
                    *scale,
                    *lease_id,
                )?;
                self.require_active(msg.variant_name())?;
                let summary = self.apply_commit_frame(
                    *page_id,
                    *generation,
                    *width,
                    *height,
                    ops,
                    *lease_id,
                )?;
                Ok(Some(CommitFrameOutcome {
                    summary,
                    unpacked_ops: None,
                }))
            }
            EngineToHost::CommitFramePacked {
                page_id,
                generation,
                width,
                height,
                scale,
                packed_ops,
                lease_id,
            } => {
                crate::messages::validate_commit_frame_header(
                    *page_id,
                    *generation,
                    *width,
                    *height,
                    *scale,
                    *lease_id,
                )?;
                if packed_ops.len() > crate::MAX_MESSAGE_BYTES {
                    return Err(SessionError::Validation(
                        crate::error::ValidationError::LengthExceeded {
                            field: "packed_ops",
                            len: packed_ops.len(),
                            max: crate::MAX_MESSAGE_BYTES,
                        },
                    ));
                }
                let ops = crate::packed_draw::decode_packed_draw_ops_raw(packed_ops)?;
                self.require_active(msg.variant_name())?;
                let summary = self.apply_commit_frame(
                    *page_id,
                    *generation,
                    *width,
                    *height,
                    &ops,
                    *lease_id,
                )?;
                Ok(Some(CommitFrameOutcome {
                    summary,
                    unpacked_ops: Some(ops),
                }))
            }
            _ => Ok(None),
        }
    }

    fn apply_active_engine_message(
        &mut self,
        msg: &EngineToHost,
    ) -> Result<Option<SceneReplaySummary>, SessionError> {
        match msg {
            EngineToHost::NavigationStarted { page_id, .. }
            | EngineToHost::NavigationCommitted { page_id, .. }
            | EngineToHost::LoadProgress { page_id, .. }
            | EngineToHost::SetVsyncActive { page_id, .. }
            | EngineToHost::TitleChanged { page_id, .. }
            | EngineToHost::FaviconChanged { page_id, .. }
            | EngineToHost::NavigationFinished { page_id, .. }
            | EngineToHost::NavigationFailed { page_id, .. }
            | EngineToHost::CursorChanged { page_id, .. }
            | EngineToHost::DownloadRequested { page_id, .. }
            | EngineToHost::FindResult { page_id, .. }
            | EngineToHost::OpenNewTab { page_id, .. }
            | EngineToHost::ImeCaretChanged { page_id, .. }
            | EngineToHost::MediaCreate { page_id, .. }
            | EngineToHost::WsConnect { page_id, .. } => {
                self.require_page(*page_id)?;
            }
            EngineToHost::MediaDestroy { .. }
            | EngineToHost::MediaAppendBytes { .. }
            | EngineToHost::MediaSetTimestampOffset { .. }
            | EngineToHost::MediaSetDuration { .. }
            | EngineToHost::MediaRemoveRange { .. }
            | EngineToHost::MediaAbortBuffer { .. }
            | EngineToHost::MediaEndOfStream { .. }
            | EngineToHost::MediaControl { .. }
            | EngineToHost::WsSend { .. }
            | EngineToHost::WsClose { .. } => {}
            EngineToHost::Phase2 { payload } => {
                self.require_page(payload.page_id())?;
            }
            EngineToHost::FetchRequest { .. } | EngineToHost::FetchCancel { .. } => {
                self.apply_engine_fetch_message(msg)?;
            }
            EngineToHost::RegisterFont { .. } | EngineToHost::RegisterImage { .. } => {
                self.apply_engine_resource_message(msg)?;
            }
            EngineToHost::CommitFrame {
                page_id,
                generation,
                width,
                height,
                ops,
                lease_id,
                ..
            } => {
                return self
                    .apply_commit_frame(*page_id, *generation, *width, *height, ops, *lease_id)
                    .map(Some);
            }
            EngineToHost::CanvasReadbackRequest {
                request_id,
                page_id,
                ..
            } => {
                self.require_page(*page_id)?;
                if self.pending_readbacks.contains_key(request_id) {
                    return Err(SessionError::DuplicateRequest {
                        kind: "canvas_readback",
                        request_id: *request_id,
                    });
                }
                self.pending_readbacks.insert(*request_id, *page_id);
            }
            EngineToHost::JsResult { request_id, .. } => {
                if self.pending_js.remove(request_id).is_none() {
                    return Err(SessionError::UnknownRequest {
                        kind: "eval_js",
                        request_id: *request_id,
                    });
                }
            }
            EngineToHost::CreateCanvas2D { .. }
            | EngineToHost::Canvas2DPutPixels { .. }
            | EngineToHost::Canvas2DReadbackRequest { .. }
            | EngineToHost::DestroyCanvas2D { .. } => {
                self.apply_engine_canvas2d_message(msg)?;
            }
            EngineToHost::Ready { .. }
            | EngineToHost::Error { .. }
            | EngineToHost::CommitFramePacked { .. }
            | EngineToHost::Canvas2DCommitOps { .. }
            | EngineToHost::CommitLayerTree { .. } => {
                unreachable!(
                    "Ready, Error, CommitFramePacked, Canvas2DCommitOps, and CommitLayerTree are handled earlier"
                )
            }
        }
        Ok(None)
    }

    fn apply_engine_fetch_message(&mut self, msg: &EngineToHost) -> Result<(), SessionError> {
        match msg {
            EngineToHost::FetchRequest {
                request_id,
                page_id,
                ..
            } => {
                self.require_page(*page_id)?;
                if self.pending_fetches.contains_key(request_id) {
                    return Err(SessionError::DuplicateRequest {
                        kind: "fetch",
                        request_id: *request_id,
                    });
                }
                self.pending_fetches.insert(
                    *request_id,
                    FetchTrack {
                        page_id: *page_id,
                        head_received: false,
                    },
                );
            }
            EngineToHost::FetchCancel { request_id } => {
                if self.pending_fetches.remove(request_id).is_none()
                    && !self.take_completed_fetch(*request_id)
                {
                    return Err(SessionError::UnknownRequest {
                        kind: "fetch",
                        request_id: *request_id,
                    });
                }
            }
            _ => unreachable!("apply_engine_fetch_message only called for fetch messages"),
        }
        Ok(())
    }

    fn apply_engine_resource_message(&mut self, msg: &EngineToHost) -> Result<(), SessionError> {
        match msg {
            EngineToHost::RegisterFont {
                font_id, shm_lease, ..
            } => {
                if let Some(slice) = shm_lease {
                    self.leases.ensure_engine_shm_slice(*slice, None)?;
                }
                self.registered_fonts.insert(*font_id);
            }
            EngineToHost::RegisterImage {
                image_id,
                shm_lease,
                ..
            } => {
                if let Some(slice) = shm_lease {
                    self.leases.ensure_engine_shm_slice(*slice, None)?;
                }
                self.registered_images.insert(*image_id);
            }
            _ => unreachable!("apply_engine_resource_message only called for resource messages"),
        }
        Ok(())
    }

    fn apply_commit_frame(
        &mut self,
        page_id: u64,
        generation: u64,
        width: u32,
        height: u32,
        ops: &[crate::draw::DrawOp],
        lease_id: Option<u64>,
    ) -> Result<SceneReplaySummary, SessionError> {
        let last_gen = self.require_page(page_id)?.last_frame_generation;
        if generation <= last_gen {
            return Err(SessionError::StaleFrameGeneration {
                page_id,
                last: last_gen,
                actual: generation,
            });
        }
        let summary = SceneReplay::validate_ops_with_resources(
            ops,
            &self.registered_fonts,
            &self.registered_images,
        )?;
        if let Some(id) = lease_id {
            let frame_bytes = (width as usize)
                .saturating_mul(height as usize)
                .saturating_mul(4)
                .clamp(1, crate::MAX_SHM_LEASE_BYTES);
            let _ = self
                .leases
                .register(id, LeaseKind::FrameBuffer, frame_bytes, Some(page_id))?;
        }
        for &video_lease_id in &summary.referenced_video_leases {
            if !self.leases.is_active(video_lease_id) {
                let _ = self.leases.register(
                    video_lease_id,
                    LeaseKind::VideoPlane,
                    1,
                    Some(page_id),
                )?;
            }
        }
        self.require_page_mut(page_id)?.last_frame_generation = generation;
        // Flat CommitFrame / CommitFramePacked supersedes the page's retained
        // layer tree (matching SceneReplaySink::submit_scene and Process 2's
        // flat-fallback reset), so a subsequent CommitLayerTree must recreate
        // layers with Create rather than updating stale layer IDs.
        self.layer_trees.remove(&page_id);
        Ok(summary)
    }

    /// Transitions the session into terminal [`SessionState::Failed`], revokes every
    /// active lease via [`LeaseTable::revoke_all`], clears all pages/resources, and
    /// returns a [`CrashRevocationReport`] for host recovery.
    pub fn on_engine_crash(&mut self, reason: impl Into<String>) -> CrashRevocationReport {
        self.state = SessionState::Failed {
            reason: reason.into(),
        };
        let revoked_leases = self.leases.revoke_all();
        let closed_pages = std::mem::take(&mut self.pages).into_keys().collect();
        let aborted_fetches = std::mem::take(&mut self.pending_fetches)
            .into_keys()
            .collect();
        let aborted_js_requests = std::mem::take(&mut self.pending_js).into_keys().collect();
        self.canvases.clear();
        self.layer_trees.clear();
        self.completed_fetches.clear();
        self.registered_fonts.clear();
        self.registered_images.clear();
        let mut aborted_readbacks: Vec<u64> = std::mem::take(&mut self.pending_readbacks)
            .into_keys()
            .collect();
        aborted_readbacks.extend(std::mem::take(&mut self.pending_canvas2d_readbacks).into_keys());
        CrashRevocationReport {
            revoked_leases,
            closed_pages,
            aborted_fetches,
            aborted_js_requests,
            aborted_readbacks,
        }
    }

    fn try_handle_canvas_or_layer_commit(
        &mut self,
        msg: &EngineToHost,
    ) -> Result<bool, SessionError> {
        match msg {
            EngineToHost::Canvas2DCommitOps {
                page_id,
                canvas_id,
                generation,
                packed_ops,
                op_count,
                ..
            } => {
                crate::messages::validate_canvas2d_commit_ops_header(
                    *page_id,
                    *canvas_id,
                    *generation,
                    packed_ops,
                    *op_count,
                )?;
                self.require_active(msg.variant_name())?;
                self.apply_canvas2d_commit_ops(
                    *page_id,
                    *canvas_id,
                    *generation,
                    packed_ops,
                    *op_count,
                )?;
                Ok(true)
            }
            EngineToHost::CommitLayerTree {
                page_id,
                generation,
                viewport_width,
                viewport_height,
                scale,
                wheel_ack,
                processed_seq,
                scroll_root,
                root_layers,
                mutations,
            } => {
                crate::messages::validate_commit_layer_tree_header(
                    *page_id,
                    *generation,
                    *viewport_width,
                    *viewport_height,
                    *scale,
                )?;
                // The fast path bypasses `msg.validate()`, so the scroll root
                // geometry must be validated here before applying.
                if let Some(root) = scroll_root {
                    root.validate()?;
                }
                self.require_active(msg.variant_name())?;
                self.apply_commit_layer_tree(
                    *page_id,
                    *generation,
                    *viewport_width,
                    *viewport_height,
                    *scale,
                    *wheel_ack,
                    *processed_seq,
                    *scroll_root,
                    root_layers,
                    mutations,
                )?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn apply_engine_canvas2d_message(&mut self, msg: &EngineToHost) -> Result<(), SessionError> {
        match msg {
            EngineToHost::CreateCanvas2D {
                page_id,
                canvas_id,
                width,
                height,
                format,
                color_space,
            } => self.apply_create_canvas2d(
                *page_id,
                *canvas_id,
                *width,
                *height,
                *format,
                *color_space,
            )?,
            EngineToHost::Canvas2DPutPixels {
                page_id,
                canvas_id,
                x,
                y,
                width,
                height,
                ..
            } => {
                self.require_page(*page_id)?;
                let canvas = self.require_canvas(*page_id, *canvas_id)?;
                check_canvas_subrect(*canvas, *x, *y, *width, *height)?;
            }
            EngineToHost::Canvas2DReadbackRequest {
                page_id,
                request_id,
                canvas_id,
                x,
                y,
                width,
                height,
                format,
                ..
            } => {
                self.require_page(*page_id)?;
                let canvas = self.require_canvas(*page_id, *canvas_id)?;
                check_canvas_subrect(*canvas, *x, *y, *width, *height)?;
                if self.pending_canvas2d_readbacks.contains_key(request_id) {
                    return Err(SessionError::DuplicateRequest {
                        kind: "canvas2d_readback",
                        request_id: *request_id,
                    });
                }
                self.pending_canvas2d_readbacks.insert(
                    *request_id,
                    Canvas2DReadbackTrack {
                        page_id: *page_id,
                        canvas_id: *canvas_id,
                        width: *width,
                        height: *height,
                        format: *format,
                    },
                );
            }
            EngineToHost::DestroyCanvas2D { page_id, canvas_id } => {
                self.require_page(*page_id)?;
                if self.canvases.remove(&(*page_id, *canvas_id)).is_none() {
                    return Err(SessionError::UnknownCanvas {
                        page_id: *page_id,
                        canvas_id: *canvas_id,
                    });
                }
                self.pending_canvas2d_readbacks.retain(|_, track| {
                    !(track.page_id == *page_id && track.canvas_id == *canvas_id)
                });
                self.cleanup_canvas_image_slot(*canvas_id);
            }
            _ => unreachable!("apply_engine_canvas2d_message only called for Canvas2D variants"),
        }
        Ok(())
    }

    fn apply_create_canvas2d(
        &mut self,
        page_id: u64,
        canvas_id: u64,
        width: u32,
        height: u32,
        format: ImagePixelFormat,
        color_space: ColorSpace,
    ) -> Result<(), SessionError> {
        self.require_page(page_id)?;
        if self.canvases.contains_key(&(page_id, canvas_id)) {
            return Err(SessionError::DuplicateCanvas { page_id, canvas_id });
        }
        let page_canvas_count = self
            .canvases
            .keys()
            .filter(|&&(pid, _)| pid == page_id)
            .count();
        if page_canvas_count >= MAX_CANVASES_PER_PAGE {
            return Err(SessionError::TooManyCanvases {
                page_id,
                max: MAX_CANVASES_PER_PAGE,
            });
        }
        self.canvases.insert(
            (page_id, canvas_id),
            Canvas2DSessionState {
                page_id,
                canvas_id,
                width,
                height,
                format,
                color_space,
                last_generation: 0,
            },
        );
        self.registered_images.insert(canvas_2d_image_id(canvas_id));
        Ok(())
    }

    fn apply_canvas2d_commit_ops(
        &mut self,
        page_id: u64,
        canvas_id: u64,
        generation: u64,
        packed_ops: &[u8],
        op_count: u32,
    ) -> Result<(), SessionError> {
        self.require_page(page_id)?;
        let last_gen = self.require_canvas(page_id, canvas_id)?.last_generation;
        if generation <= last_gen {
            return Err(SessionError::StaleCanvasGeneration {
                page_id,
                canvas_id,
                last: last_gen,
                actual: generation,
            });
        }
        let summary = crate::packed_draw::validate_packed_draw_ops_with_resources(
            packed_ops,
            &self.registered_fonts,
            &self.registered_images,
        )?;
        if summary.op_count != op_count as usize {
            return Err(SessionError::Validation(ValidationError::InvalidValue {
                field: "op_count",
                reason: "declared op_count does not match packed_ops entry count",
            }));
        }
        if let Some(canvas) = self.canvases.get_mut(&(page_id, canvas_id)) {
            canvas.last_generation = generation;
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors CommitLayerTree fields directly for atomic transactional validation"
    )]
    fn apply_commit_layer_tree(
        &mut self,
        page_id: u64,
        generation: u64,
        viewport_width: u32,
        viewport_height: u32,
        scale: f32,
        wheel_ack: u64,
        processed_seq: u64,
        scroll_root: Option<ScrollRoot>,
        root_layers: &[u64],
        mutations: &[LayerMutation],
    ) -> Result<(), SessionError> {
        let page_state = self.require_page(page_id)?;
        let last_gen = page_state.last_frame_generation;
        if generation <= last_gen {
            return Err(SessionError::StaleFrameGeneration {
                page_id,
                last: last_gen,
                actual: generation,
            });
        }
        if wheel_ack > page_state.last_wheel_seq {
            return Err(SessionError::Validation(ValidationError::InvalidValue {
                field: "commit_layer_tree.wheel_ack",
                reason: "ack exceeds the last wheel sequence sent to this page",
            }));
        }
        if wheel_ack < page_state.last_wheel_ack {
            return Err(SessionError::Validation(ValidationError::InvalidValue {
                field: "commit_layer_tree.wheel_ack",
                reason: "ack regressed below the previously committed ack",
            }));
        }
        if processed_seq < page_state.last_processed_seq {
            return Err(SessionError::Validation(ValidationError::InvalidValue {
                field: "commit_layer_tree.processed_seq",
                reason: "processed sequence regressed below the previous watermark",
            }));
        }
        if wheel_ack > processed_seq {
            return Err(SessionError::Validation(ValidationError::InvalidValue {
                field: "commit_layer_tree.wheel_ack",
                reason: "ack exceeds the processed envelope watermark",
            }));
        }
        if processed_seq > self.last_host_seq.unwrap_or(0) {
            return Err(SessionError::Validation(ValidationError::InvalidValue {
                field: "commit_layer_tree.processed_seq",
                reason: "processed sequence exceeds the last host envelope sequence",
            }));
        }
        if mutations.len() > MAX_LAYER_MUTATIONS_PER_COMMIT {
            return Err(SessionError::Validation(ValidationError::LengthExceeded {
                field: "commit_layer_tree.mutations",
                len: mutations.len(),
                max: MAX_LAYER_MUTATIONS_PER_COMMIT,
            }));
        }

        // Only structural mutations need a private copy. A borrowed tree with the
        // same roots has already passed the full forest validation.
        let mut staged = self
            .layer_trees
            .get(&page_id)
            .map_or_else(|| Cow::Owned(PageLayerTreeState::default()), Cow::Borrowed);
        for mutation in mutations {
            self.apply_staged_layer_mutation(page_id, &mut staged, mutation)?;
        }
        let roots_changed = staged.root_layers != root_layers;
        if matches!(staged, Cow::Owned(_)) || roots_changed {
            validate_layer_tree_acyclic(root_layers, &staged.children_by_layer)?;
            if roots_changed {
                root_layers.clone_into(&mut staged.to_mut().root_layers);
            }
        }
        if let Some(scroll_root) = &scroll_root {
            validate_scroll_root_reachable(page_id, &staged, scroll_root)?;
        }
        if let Cow::Owned(tree) = staged {
            self.layer_trees.insert(page_id, tree);
        }
        let page = self.require_page_mut(page_id)?;
        page.width = viewport_width;
        page.height = viewport_height;
        page.scale = scale;
        page.last_frame_generation = generation;
        page.last_wheel_ack = wheel_ack;
        page.last_processed_seq = processed_seq;
        Ok(())
    }

    fn apply_staged_layer_mutation(
        &self,
        page_id: u64,
        staged: &mut Cow<'_, PageLayerTreeState>,
        mutation: &LayerMutation,
    ) -> Result<(), SessionError> {
        match mutation {
            LayerMutation::Create {
                layer_id,
                parent_id,
                ..
            } => {
                mutation.validate()?;
                if staged.children_by_layer.contains_key(layer_id) {
                    return Err(SessionError::DuplicateLayer {
                        page_id,
                        layer_id: *layer_id,
                    });
                }
                if staged.children_by_layer.len() >= MAX_LAYERS_PER_PAGE {
                    return Err(SessionError::TooManyLayers {
                        page_id,
                        max: MAX_LAYERS_PER_PAGE,
                    });
                }
                let staged = staged.to_mut();
                if let Some(pid) = parent_id {
                    let parent_children = staged.children_by_layer.get_mut(pid).ok_or(
                        SessionError::UnknownLayer {
                            page_id,
                            layer_id: *pid,
                        },
                    )?;
                    if parent_children.len() >= MAX_LAYER_CHILDREN {
                        return Err(SessionError::Validation(ValidationError::LengthExceeded {
                            field: "layer.children",
                            len: parent_children.len() + 1,
                            max: MAX_LAYER_CHILDREN,
                        }));
                    }
                    parent_children.push(*layer_id);
                }
                staged.children_by_layer.insert(*layer_id, Vec::new());
                staged.parent_by_layer.insert(*layer_id, *parent_id);
            }
            LayerMutation::SetChildren {
                parent_id,
                children,
            } => {
                mutation.validate()?;
                apply_staged_set_children(page_id, staged.to_mut(), *parent_id, children)?;
            }
            LayerMutation::UpdateProperties { layer_id, .. } => {
                mutation.validate()?;
                if !staged.children_by_layer.contains_key(layer_id) {
                    return Err(SessionError::UnknownLayer {
                        page_id,
                        layer_id: *layer_id,
                    });
                }
            }
            LayerMutation::UpdateContent { layer_id, content } => {
                self.validate_staged_layer_content(page_id, staged, *layer_id, content)?;
            }
            LayerMutation::Destroy { layer_id } => {
                mutation.validate()?;
                apply_staged_destroy_layer(page_id, staged.to_mut(), *layer_id)?;
            }
        }
        Ok(())
    }

    fn validate_staged_layer_content(
        &self,
        page_id: u64,
        staged: &PageLayerTreeState,
        layer_id: u64,
        content: &LayerContentKind,
    ) -> Result<(), SessionError> {
        if layer_id == 0 {
            return Err(SessionError::Validation(ValidationError::ZeroIdentifier {
                field: "layer.layer_id",
            }));
        }
        if !staged.children_by_layer.contains_key(&layer_id) {
            return Err(SessionError::UnknownLayer { page_id, layer_id });
        }
        match content {
            LayerContentKind::None => Ok(()),
            LayerContentKind::PicturePacked {
                packed_ops,
                op_count,
                content_size,
            } => {
                validate_layer_content_header(packed_ops, *op_count, *content_size)?;
                let summary = crate::packed_draw::validate_packed_draw_ops_with_resources(
                    packed_ops,
                    &self.registered_fonts,
                    &self.registered_images,
                )?;
                if summary.op_count != *op_count as usize {
                    return Err(SessionError::Validation(ValidationError::InvalidValue {
                        field: "layer.content.op_count",
                        reason: "declared op_count does not match packed_ops entry count",
                    }));
                }
                Ok(())
            }
            LayerContentKind::ExternalSlot { image_id, .. } => {
                content.validate()?;
                if !self.registered_images.contains(image_id) {
                    return Err(SessionError::Validation(
                        ValidationError::UnregisteredResource {
                            index: 0,
                            resource_kind: "image",
                            id: *image_id,
                        },
                    ));
                }
                Ok(())
            }
        }
    }

    fn cleanup_canvas_image_slot(&mut self, canvas_id: u64) {
        let still_active = self.canvases.keys().any(|&(_, cid)| cid == canvas_id);
        if !still_active {
            self.registered_images
                .remove(&canvas_2d_image_id(canvas_id));
        }
    }

    fn require_canvas(
        &self,
        page_id: u64,
        canvas_id: u64,
    ) -> Result<&Canvas2DSessionState, SessionError> {
        self.canvases
            .get(&(page_id, canvas_id))
            .ok_or(SessionError::UnknownCanvas { page_id, canvas_id })
    }

    fn record_completed_fetch(&mut self, request_id: u64) {
        if self.completed_fetches.len() >= MAX_COMPLETED_FETCH_HISTORY {
            self.completed_fetches.pop_front();
        }
        self.completed_fetches.push_back(request_id);
    }

    fn take_completed_fetch(&mut self, request_id: u64) -> bool {
        if let Some(pos) = self
            .completed_fetches
            .iter()
            .position(|&id| id == request_id)
        {
            self.completed_fetches.remove(pos);
            true
        } else {
            false
        }
    }

    fn require_active(&self, message: &'static str) -> Result<(), SessionError> {
        if !matches!(self.state, SessionState::Active { .. }) {
            return Err(SessionError::OutOfState {
                message,
                state: self.state.label(),
            });
        }
        Ok(())
    }

    fn require_page(&self, page_id: u64) -> Result<&PageSessionState, SessionError> {
        self.pages
            .get(&page_id)
            .ok_or(SessionError::UnknownPage { page_id })
    }

    fn require_page_mut(&mut self, page_id: u64) -> Result<&mut PageSessionState, SessionError> {
        self.pages
            .get_mut(&page_id)
            .ok_or(SessionError::UnknownPage { page_id })
    }
}

fn check_canvas_subrect(
    canvas: Canvas2DSessionState,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> Result<(), SessionError> {
    let end_x = u64::from(x) + u64::from(width);
    let end_y = u64::from(y) + u64::from(height);
    if end_x > u64::from(canvas.width) || end_y > u64::from(canvas.height) {
        return Err(SessionError::CanvasBoundsExceeded {
            canvas_id: canvas.canvas_id,
            x,
            y,
            width,
            height,
            canvas_width: canvas.width,
            canvas_height: canvas.height,
        });
    }
    Ok(())
}

fn apply_staged_set_children(
    page_id: u64,
    staged: &mut PageLayerTreeState,
    parent_id: u64,
    children: &[u64],
) -> Result<(), SessionError> {
    if !staged.children_by_layer.contains_key(&parent_id) {
        return Err(SessionError::UnknownLayer {
            page_id,
            layer_id: parent_id,
        });
    }
    for &child_id in children {
        if !staged.children_by_layer.contains_key(&child_id) {
            return Err(SessionError::UnknownLayer {
                page_id,
                layer_id: child_id,
            });
        }
    }
    if let Some(old_children) = staged.children_by_layer.get(&parent_id) {
        for &old_child in old_children {
            if let Some(slot) = staged.parent_by_layer.get_mut(&old_child)
                && *slot == Some(parent_id)
            {
                *slot = None;
            }
        }
    }
    for &child_id in children {
        if let Some(prev_parent) = staged.parent_by_layer.get(&child_id).copied().flatten()
            && prev_parent != parent_id
            && let Some(prev_children) = staged.children_by_layer.get_mut(&prev_parent)
        {
            prev_children.retain(|&id| id != child_id);
        }
        staged.parent_by_layer.insert(child_id, Some(parent_id));
    }
    staged
        .children_by_layer
        .insert(parent_id, children.to_vec());
    Ok(())
}

/// Verifies that a [`ScrollRoot`]'s layer exists in the staged tree and is
/// reachable from `root_layers` by walking its parent chain (the tree is
/// already proven acyclic and single-parented).
fn validate_scroll_root_reachable(
    page_id: u64,
    staged: &PageLayerTreeState,
    scroll_root: &ScrollRoot,
) -> Result<(), SessionError> {
    if !staged.children_by_layer.contains_key(&scroll_root.layer_id) {
        return Err(SessionError::UnknownLayer {
            page_id,
            layer_id: scroll_root.layer_id,
        });
    }
    // The scroll root is reachable exactly when its parent chain terminates at
    // a committed root layer (the tree is already proven acyclic, so the walk
    // cannot loop).
    let mut current = scroll_root.layer_id;
    while let Some(parent) = staged.parent_by_layer.get(&current).copied().flatten() {
        current = parent;
    }
    if staged.root_layers.contains(&current) {
        return Ok(());
    }
    Err(SessionError::Validation(ValidationError::InvalidValue {
        field: "commit_layer_tree.scroll_root",
        reason: "scroll root layer is not reachable from root layers",
    }))
}

fn apply_staged_destroy_layer(
    page_id: u64,
    staged: &mut PageLayerTreeState,
    layer_id: u64,
) -> Result<(), SessionError> {
    let Some(removed_children) = staged.children_by_layer.remove(&layer_id) else {
        return Err(SessionError::UnknownLayer { page_id, layer_id });
    };
    if let Some(parent_id) = staged.parent_by_layer.remove(&layer_id).flatten()
        && let Some(siblings) = staged.children_by_layer.get_mut(&parent_id)
    {
        siblings.retain(|&id| id != layer_id);
    }
    for child_id in removed_children {
        if let Some(slot) = staged.parent_by_layer.get_mut(&child_id)
            && *slot == Some(layer_id)
        {
            *slot = None;
        }
    }
    Ok(())
}
