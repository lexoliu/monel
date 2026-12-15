//! Protocol lifecycle state machine (`ProtocolSession`) enforcing handshake ordering,
//! active page tracking, request correlation, frame replay validation, lease discipline,
//! and crash revocation.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::draw::{SceneReplay, SceneReplaySummary};
use crate::error::SessionError;
use crate::framing::IpcEnvelope;
use crate::lease::{LeaseKind, LeaseMetadata, LeaseTable};
use crate::messages::{EngineToHost, HostToEngine};
use crate::{MAX_ACTIVE_PAGES, PROTOCOL_VERSION, Validate};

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
    pending_fetches: BTreeMap<u64, FetchTrack>,
    completed_fetches: VecDeque<u64>,
    pending_js: BTreeMap<u64, u64>,
    pending_readbacks: BTreeMap<u64, u64>,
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
            pending_fetches: BTreeMap::new(),
            completed_fetches: VecDeque::new(),
            pending_js: BTreeMap::new(),
            pending_readbacks: BTreeMap::new(),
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
                if self.pending_readbacks.remove(request_id).is_none() {
                    return Err(SessionError::UnknownRequest {
                        kind: "canvas_readback",
                        request_id: *request_id,
                    });
                }
            }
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
            },
        );
        Ok(())
    }

    fn apply_close_page(&mut self, page_id: u64) -> Result<(), SessionError> {
        if self.pages.remove(&page_id).is_none() {
            return Err(SessionError::UnknownPage { page_id });
        }
        self.pending_fetches
            .retain(|_, track| track.page_id != page_id);
        self.pending_js.retain(|_, pid| *pid != page_id);
        self.pending_readbacks.retain(|_, pid| *pid != page_id);
        let _ = self.leases.revoke_page(page_id);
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
            | EngineToHost::TitleChanged { page_id, .. }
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
            EngineToHost::Ready { .. }
            | EngineToHost::Error { .. }
            | EngineToHost::CommitFramePacked { .. } => {
                unreachable!(
                    "Ready, Error, and CommitFramePacked are handled before apply_active_engine_message"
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
        let aborted_readbacks = std::mem::take(&mut self.pending_readbacks)
            .into_keys()
            .collect();
        self.completed_fetches.clear();
        self.registered_fonts.clear();
        self.registered_images.clear();
        CrashRevocationReport {
            revoked_leases,
            closed_pages,
            aborted_fetches,
            aborted_js_requests,
            aborted_readbacks,
        }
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
