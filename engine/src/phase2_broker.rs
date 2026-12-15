//! Thread-safe, origin-isolated Process-1 host broker for Monel Phase 2 capabilities.
//!
//! [`Phase2Broker`] runs exclusively in memory-safe Rust Process 1 (`#![forbid(unsafe_code)]`)
//! and brokers:
//! 1. Persistent origin-scoped `localStorage` and `IndexedDB` stored atomically under an
//!    explicit `data_dir` path with collision-resistant SHA-256 partition keys.
//! 2. Origin-scoped `ServiceWorker` registration, lifecycle tracking, `postMessage` queues,
//!    and fetch interception (defaulting unintercepted fetches to Process-1 Zenwave).
//! 3. `WebGL2` / `WebGPU` (`Gpu3d`) context ownership, counter monotonicity, and delegation
//!    through the pluggable [`Gpu3dExecutor`] trait.
//! 4. `WebRTC` peer ownership, RFC 4566/8866 signaling state transitions, ICE candidate
//!    ordering, and `DataChannel` tracking while Process 2 keeps `heel::DenyAll` intact.
//! 5. Crash and page-close resource revocation via [`Phase2Broker::revoke_page`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use monel_ipc::phase2::{
    Gpu3dApiKind, Gpu3dCreateContext, Gpu3dDestroyContext, Gpu3dErrorCode, Gpu3dPresentFrame,
    Gpu3dReply, Gpu3dSubmitCommands, IdbClearStore, IdbDeleteRecord, IdbGetRecord, IdbListKeys,
    IdbOpenDb, IdbPutRecord, IdbReply, LocalStorageReply, LocalStorageRequest,
    MAX_GPU3D_CONTEXTS_PER_PAGE, MAX_GPU3D_DIMENSION, MAX_GPU3D_PRESENT_RGBA_BYTES,
    MAX_GPU3D_TOTAL_CONTEXTS, MAX_RTC_DATA_CHANNELS_PER_PEER, MAX_RTC_PEERS_PER_PAGE,
    MAX_RTC_TOTAL_PEERS, OriginStorageSnapshot, PersistedIdbDatabase, Phase2EngineToHost,
    Phase2HostToEngine, Phase2IpcError, Phase2Validate, Phase2ValidationError, RtcAddIceCandidate,
    RtcClosePeer, RtcCreatePeer, RtcErrorCode, RtcEvent, RtcIceConnectionState,
    RtcIceTransportPolicy, RtcSdpType, RtcSendDataChannel, RtcSetLocalDescription,
    RtcSetRemoteDescription, RtcSignalingState, StorageErrorCode, StorageOriginKey, SwErrorCode,
    SwFetchDisposition, SwFetchIntercept, SwLifecycleState, SwLookup, SwPostMessage, SwRegister,
    SwRegistrationRecord, SwReply, SwUnregister, decode_origin_snapshot, encode_origin_snapshot,
    transition_local_sdp, transition_remote_sdp,
};
use thiserror::Error;
use tracing::{debug, warn};

/// Default per-origin `localStorage` quota (10 MiB).
pub const DEFAULT_MAX_LOCAL_STORAGE_BYTES: usize = 10 * 1024 * 1024;

/// Default per-origin `IndexedDB` quota (64 MiB).
pub const DEFAULT_MAX_IDB_BYTES: usize = 64 * 1024 * 1024;

/// Default maximum encoded origin snapshot size written or read on disk (80 MiB).
pub const DEFAULT_MAX_SNAPSHOT_BYTES: usize = 80 * 1024 * 1024;

/// Default maximum number of `IndexedDB` databases per origin.
pub const DEFAULT_MAX_DATABASES_PER_ORIGIN: usize = 64;

/// Default maximum number of object stores per `IndexedDB` database.
pub const DEFAULT_MAX_STORES_PER_DATABASE: usize = 64;

/// Default maximum number of records per `IndexedDB` object store.
pub const DEFAULT_MAX_RECORDS_PER_STORE: usize = 10_000;

/// Default maximum `ServiceWorker` registrations per origin.
pub const DEFAULT_MAX_SW_REGISTRATIONS_PER_ORIGIN: usize = 64;

/// Default maximum `ServiceWorker` registrations across all origins.
pub const DEFAULT_MAX_SW_REGISTRATIONS_TOTAL: usize = 1_024;

/// Default maximum queued `postMessage` payloads retained per `ServiceWorker` registration.
pub const DEFAULT_MAX_SW_MESSAGES_PER_REG: usize = 1_024;

/// Configuration for [`Phase2Broker`].
#[derive(Debug, Clone)]
pub struct Phase2BrokerConfig {
    /// Explicit host filesystem directory where origin-partitioned storage is persisted.
    pub data_dir: PathBuf,
    /// Per-origin `localStorage` byte quota.
    pub max_local_storage_bytes_per_origin: usize,
    /// Per-origin `IndexedDB` byte quota.
    pub max_idb_bytes_per_origin: usize,
    /// Hard byte ceiling for serialized origin snapshot files on disk.
    pub max_snapshot_bytes: usize,
    /// Maximum `IndexedDB` databases per origin.
    pub max_databases_per_origin: usize,
    /// Maximum object stores per database.
    pub max_stores_per_database: usize,
    /// Maximum records per object store.
    pub max_records_per_store: usize,
    /// Maximum `ServiceWorker` registrations per origin.
    pub max_sw_registrations_per_origin: usize,
    /// Maximum `ServiceWorker` registrations across all origins.
    pub max_sw_registrations_total: usize,
    /// Maximum queued messages retained per `ServiceWorker` registration.
    pub max_sw_messages_per_registration: usize,
    /// Maximum concurrently active `Gpu3d` contexts owned by one page.
    pub max_gpu3d_contexts_per_page: usize,
    /// Maximum concurrently active `Gpu3d` contexts across all pages.
    pub max_gpu3d_total_contexts: usize,
    /// Maximum concurrently active `WebRTC` peers owned by one page.
    pub max_rtc_peers_per_page: usize,
    /// Maximum concurrently active `WebRTC` peers across all pages.
    pub max_rtc_total_peers: usize,
    /// Maximum distinct `DataChannel`s tracked per `WebRTC` peer.
    pub max_rtc_data_channels_per_peer: usize,
}

impl Phase2BrokerConfig {
    /// Creates a [`Phase2BrokerConfig`] rooted at `data_dir` with strict default quotas.
    pub fn new(data_dir: impl Into<PathBuf>) -> Self {
        Self {
            data_dir: data_dir.into(),
            max_local_storage_bytes_per_origin: DEFAULT_MAX_LOCAL_STORAGE_BYTES,
            max_idb_bytes_per_origin: DEFAULT_MAX_IDB_BYTES,
            max_snapshot_bytes: DEFAULT_MAX_SNAPSHOT_BYTES,
            max_databases_per_origin: DEFAULT_MAX_DATABASES_PER_ORIGIN,
            max_stores_per_database: DEFAULT_MAX_STORES_PER_DATABASE,
            max_records_per_store: DEFAULT_MAX_RECORDS_PER_STORE,
            max_sw_registrations_per_origin: DEFAULT_MAX_SW_REGISTRATIONS_PER_ORIGIN,
            max_sw_registrations_total: DEFAULT_MAX_SW_REGISTRATIONS_TOTAL,
            max_sw_messages_per_registration: DEFAULT_MAX_SW_MESSAGES_PER_REG,
            max_gpu3d_contexts_per_page: MAX_GPU3D_CONTEXTS_PER_PAGE,
            max_gpu3d_total_contexts: MAX_GPU3D_TOTAL_CONTEXTS,
            max_rtc_peers_per_page: MAX_RTC_PEERS_PER_PAGE,
            max_rtc_total_peers: MAX_RTC_TOTAL_PEERS,
            max_rtc_data_channels_per_peer: MAX_RTC_DATA_CHANNELS_PER_PEER,
        }
    }
}

/// Top-level initialization or management errors returned by [`Phase2Broker`].
#[derive(Debug, Error)]
pub enum Phase2BrokerError {
    /// Configured `data_dir` was empty or contained invalid path components.
    #[error("invalid phase2 broker data_dir '{path}': {reason}")]
    InvalidDataDir {
        /// Configured path.
        path: PathBuf,
        /// Precise reason.
        reason: &'static str,
    },

    /// Origin failed strict validation.
    #[error("invalid storage origin: {0}")]
    Validation(#[from] Phase2ValidationError),

    /// Snapshot codec failed while loading or saving persisted origin state.
    #[error("origin snapshot codec error: {0}")]
    SnapshotCodec(#[from] Phase2IpcError),

    /// Filesystem I/O failed while reading or persisting origin state.
    #[error("origin storage I/O error at '{path}': {source}")]
    Io {
        /// File or directory path.
        path: PathBuf,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Persisted snapshot origin did not match the expected origin partition.
    #[error("corrupted origin partition: expected '{expected}', found '{actual}'")]
    OriginPartitionMismatch {
        /// Expected canonical origin.
        expected: String,
        /// Canonical origin stored in the file.
        actual: String,
    },
}

// ============================================================================
// Pluggable Backend Traits (Gpu3d, ServiceWorker Fetch, WebRTC)
// ============================================================================

/// Error returned by a [`Gpu3dExecutor`] implementation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct Gpu3dExecutorError {
    /// Structured error code surfaced to Process 2.
    pub code: Gpu3dErrorCode,
    /// Human-readable ASCII diagnostic.
    pub message: String,
}

impl Gpu3dExecutorError {
    /// Constructs a new [`Gpu3dExecutorError`].
    pub fn new(code: Gpu3dErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

/// Presented surface output produced by [`Gpu3dExecutor::present_frame`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gpu3dPresentedFrame {
    /// Surface width in pixels.
    pub width: u32,
    /// Surface height in pixels.
    pub height: u32,
    /// Optional inline RGBA8 pixel buffer (empty if handed off host-side directly to Cherenkov).
    pub rgba8: Vec<u8>,
}

/// Clean delegation trait connecting Process-1 [`Phase2Broker`] to the `wgpu` 3D renderer
/// (`monel-gpu-process` `Gpu3dBridge`).
pub trait Gpu3dExecutor: Send + Sync + std::fmt::Debug {
    /// Initializes an offscreen `WebGL2` or `WebGPU` context.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dExecutorError`] if the backend cannot allocate the context.
    fn create_context(&self, req: &Gpu3dCreateContext) -> Result<(), Gpu3dExecutorError>;

    /// Destroys a context owned by `page_id` and releases all GPU resources.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dExecutorError`] if the context cannot be destroyed.
    fn destroy_context(&self, page_id: u64, context_id: u64) -> Result<(), Gpu3dExecutorError>;

    /// Executes a validated batch of [`monel_ipc::Gpu3dCommand`] operations.
    ///
    /// Returns the number of executed commands.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dExecutorError`] if command execution or shader compilation fails.
    fn submit_commands(&self, req: &Gpu3dSubmitCommands) -> Result<u32, Gpu3dExecutorError>;

    /// Presents the latest rendered frame for composition into Cherenkov.
    ///
    /// # Errors
    ///
    /// Returns [`Gpu3dExecutorError`] if readback or presentation fails.
    fn present_frame(
        &self,
        req: &Gpu3dPresentFrame,
    ) -> Result<Gpu3dPresentedFrame, Gpu3dExecutorError>;

    /// Releases every GPU context owned by `page_id` on page close or engine crash.
    fn revoke_page(&self, page_id: u64);
}

/// Default fail-fast [`Gpu3dExecutor`] used until a real `wgpu` `Gpu3dBridge` is attached.
#[derive(Debug, Default)]
pub struct UnconfiguredGpu3dExecutor;

impl Gpu3dExecutor for UnconfiguredGpu3dExecutor {
    fn create_context(&self, _req: &Gpu3dCreateContext) -> Result<(), Gpu3dExecutorError> {
        Err(Gpu3dExecutorError::new(
            Gpu3dErrorCode::BackendUnavailable,
            "no wgpu Gpu3dExecutor backend is attached to Phase2Broker",
        ))
    }

    fn destroy_context(&self, _page_id: u64, _context_id: u64) -> Result<(), Gpu3dExecutorError> {
        Err(Gpu3dExecutorError::new(
            Gpu3dErrorCode::BackendUnavailable,
            "no wgpu Gpu3dExecutor backend is attached to Phase2Broker",
        ))
    }

    fn submit_commands(&self, _req: &Gpu3dSubmitCommands) -> Result<u32, Gpu3dExecutorError> {
        Err(Gpu3dExecutorError::new(
            Gpu3dErrorCode::BackendUnavailable,
            "no wgpu Gpu3dExecutor backend is attached to Phase2Broker",
        ))
    }

    fn present_frame(
        &self,
        _req: &Gpu3dPresentFrame,
    ) -> Result<Gpu3dPresentedFrame, Gpu3dExecutorError> {
        Err(Gpu3dExecutorError::new(
            Gpu3dErrorCode::BackendUnavailable,
            "no wgpu Gpu3dExecutor backend is attached to Phase2Broker",
        ))
    }

    fn revoke_page(&self, _page_id: u64) {}
}

/// Hook allowing an active `ServiceWorker` runtime to handle a fetch event or fall back
/// explicitly to Process-1 Zenwave `NetworkBroker`.
pub trait SwFetchInterceptor: Send + Sync + std::fmt::Debug {
    /// Evaluates whether `registration` handles `req` or falls back to Zenwave network fetch.
    fn intercept_fetch(
        &self,
        registration: &SwRegistrationRecord,
        req: &SwFetchIntercept,
    ) -> SwFetchDisposition;
}

/// Default [`SwFetchInterceptor`] that always delegates unintercepted fetches to Process-1 Zenwave.
#[derive(Debug, Default)]
pub struct ZenwaveFallbackSwInterceptor;

impl SwFetchInterceptor for ZenwaveFallbackSwInterceptor {
    fn intercept_fetch(
        &self,
        _registration: &SwRegistrationRecord,
        _req: &SwFetchIntercept,
    ) -> SwFetchDisposition {
        SwFetchDisposition::FallbackToZenwaveNetwork
    }
}

/// Error returned by an [`RtcPeerExecutor`] implementation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct RtcExecutorError {
    /// Structured error code surfaced to Process 2.
    pub code: RtcErrorCode,
    /// Human-readable ASCII diagnostic.
    pub message: String,
}

impl RtcExecutorError {
    /// Constructs a new [`RtcExecutorError`].
    pub fn new(code: RtcErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

/// Clean delegation trait connecting Process-1 [`Phase2Broker`] to a network `WebRTC` transport
/// implementation (such as `monel-network`'s `WebRtcBroker`).
pub trait RtcPeerExecutor: Send + Sync + std::fmt::Debug {
    /// Initializes host-side networking state for a newly created peer.
    ///
    /// # Errors
    ///
    /// Returns [`RtcExecutorError`] on transport setup failure.
    fn create_peer(&self, req: &RtcCreatePeer) -> Result<(), RtcExecutorError>;

    /// Releases host-side networking resources for a closed peer.
    ///
    /// # Errors
    ///
    /// Returns [`RtcExecutorError`] if teardown fails.
    fn close_peer(&self, page_id: u64, peer_id: u64) -> Result<(), RtcExecutorError>;

    /// Applies a validated local SDP description on the transport backend.
    ///
    /// # Errors
    ///
    /// Returns [`RtcExecutorError`] if the backend rejects the description.
    fn on_local_description(&self, req: &RtcSetLocalDescription) -> Result<(), RtcExecutorError>;

    /// Applies a validated remote SDP description on the transport backend.
    ///
    /// # Errors
    ///
    /// Returns [`RtcExecutorError`] if the backend rejects the description.
    fn on_remote_description(&self, req: &RtcSetRemoteDescription) -> Result<(), RtcExecutorError>;

    /// Delivers a validated remote ICE candidate to the transport backend.
    ///
    /// # Errors
    ///
    /// Returns [`RtcExecutorError`] if the candidate is rejected by transport policy.
    fn on_ice_candidate(&self, req: &RtcAddIceCandidate) -> Result<(), RtcExecutorError>;

    /// Transmits a validated `DataChannel` payload on the transport backend.
    ///
    /// # Errors
    ///
    /// Returns [`RtcExecutorError`] if transmission fails.
    fn send_data_channel(&self, req: &RtcSendDataChannel) -> Result<(), RtcExecutorError>;

    /// Releases every peer owned by `page_id` on page close or crash.
    fn revoke_page(&self, page_id: u64);
}

/// Default broker-local [`RtcPeerExecutor`] used when only signaling/state tracking is enabled.
#[derive(Debug, Default)]
pub struct StateOnlyRtcPeerExecutor;

impl RtcPeerExecutor for StateOnlyRtcPeerExecutor {
    fn create_peer(&self, _req: &RtcCreatePeer) -> Result<(), RtcExecutorError> {
        Ok(())
    }

    fn close_peer(&self, _page_id: u64, _peer_id: u64) -> Result<(), RtcExecutorError> {
        Ok(())
    }

    fn on_local_description(&self, _req: &RtcSetLocalDescription) -> Result<(), RtcExecutorError> {
        Ok(())
    }

    fn on_remote_description(
        &self,
        _req: &RtcSetRemoteDescription,
    ) -> Result<(), RtcExecutorError> {
        Ok(())
    }

    fn on_ice_candidate(&self, _req: &RtcAddIceCandidate) -> Result<(), RtcExecutorError> {
        Ok(())
    }

    fn send_data_channel(&self, _req: &RtcSendDataChannel) -> Result<(), RtcExecutorError> {
        Ok(())
    }

    fn revoke_page(&self, _page_id: u64) {}
}

// ============================================================================
// Internal Broker State Structs
// ============================================================================

/// Summary of active host-side Phase 2 resources torn down during page or crash revocation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Phase2BrokerRevocationReport {
    /// Page IDs whose ephemeral resources were revoked.
    pub revoked_pages: Vec<u64>,
    /// `Gpu3d` context IDs destroyed.
    pub revoked_gpu3d_contexts: Vec<u64>,
    /// `WebRTC` peer IDs closed.
    pub revoked_rtc_peers: Vec<u64>,
}

/// Queued `ServiceWorker` `postMessage` record retained by Process 1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueuedSwMessage {
    /// Monotonic sequence number for this registration.
    pub sequence: u64,
    /// Originating page ID.
    pub page_id: u64,
    /// Validated payload bytes.
    pub payload: Vec<u8>,
}

#[derive(Debug, Clone)]
struct SwRegistrationRuntime {
    record: SwRegistrationRecord,
    next_message_seq: u64,
    inbox: VecDeque<QueuedSwMessage>,
}

/// Tracked metadata for an active `Gpu3d` context in [`Phase2Broker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackedGpu3dContextInfo {
    /// Owning page ID.
    pub page_id: u64,
    /// Context ID.
    pub context_id: u64,
    /// API flavor (`WebGl2` or `WebGpu`).
    pub api: Gpu3dApiKind,
    /// Current surface width.
    pub width: u32,
    /// Current surface height.
    pub height: u32,
    /// Highest accepted submission ID.
    pub last_submission_id: u64,
    /// Highest accepted frame generation.
    pub last_frame_generation: u64,
}

/// Tracked metadata for an active `WebRTC` peer in [`Phase2Broker`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackedRtcPeerInfo {
    /// Owning page ID.
    pub page_id: u64,
    /// Peer ID.
    pub peer_id: u64,
    /// Owning origin.
    pub origin: StorageOriginKey,
    /// Active ICE transport policy.
    pub ice_transport_policy: RtcIceTransportPolicy,
    /// Current W3C signaling state.
    pub signaling_state: RtcSignalingState,
    /// Current ICE connection state.
    pub ice_connection_state: RtcIceConnectionState,
    /// Whether a remote description has been applied.
    pub has_remote_description: bool,
    /// Count of accepted remote ICE candidates.
    pub accepted_ice_candidates: u64,
    /// Distinct `DataChannel` IDs opened/used on this peer.
    pub active_channels: BTreeSet<u16>,
    /// Total `DataChannel` messages sent.
    pub sent_messages: u64,
}

#[derive(Debug)]
struct Phase2BrokerInner {
    config: Phase2BrokerConfig,
    origins_root: PathBuf,
    temp_counter: AtomicU64,
    next_sw_reg_id: AtomicU64,
    page_origins: RwLock<BTreeMap<u64, StorageOriginKey>>,
    storage_partitions: Mutex<BTreeMap<StorageOriginKey, OriginStorageSnapshot>>,
    sw_by_id: Mutex<BTreeMap<u64, SwRegistrationRuntime>>,
    sw_scope_index: Mutex<BTreeMap<(StorageOriginKey, String), u64>>,
    gpu3d_contexts: Mutex<BTreeMap<u64, TrackedGpu3dContextInfo>>,
    rtc_peers: Mutex<BTreeMap<u64, TrackedRtcPeerInfo>>,
    gpu3d_executor: Arc<dyn Gpu3dExecutor>,
    sw_fetch_interceptor: Arc<dyn SwFetchInterceptor>,
    rtc_executor: Arc<dyn RtcPeerExecutor>,
}

/// Thread-safe, origin-isolated Process-1 broker for Monel Phase 2 IPC capabilities.
#[derive(Clone, Debug)]
pub struct Phase2Broker {
    inner: Arc<Phase2BrokerInner>,
}

impl Phase2Broker {
    /// Initializes a new [`Phase2Broker`] rooted at `config.data_dir` with default executors.
    ///
    /// Loads existing persisted `ServiceWorker` registration indexes from `data_dir` and
    /// prepares the `origins/` storage root.
    ///
    /// # Errors
    ///
    /// Returns [`Phase2BrokerError`] if `data_dir` is invalid or cannot be created.
    pub fn new(config: Phase2BrokerConfig) -> Result<Self, Phase2BrokerError> {
        Self::with_executors(
            config,
            Arc::new(UnconfiguredGpu3dExecutor),
            Arc::new(ZenwaveFallbackSwInterceptor),
            Arc::new(StateOnlyRtcPeerExecutor),
        )
    }

    /// Initializes a [`Phase2Broker`] with custom `Gpu3d`, `ServiceWorker`, and `WebRTC` executors.
    ///
    /// # Errors
    ///
    /// Returns [`Phase2BrokerError`] if `data_dir` is invalid or cannot be initialized.
    pub fn with_executors(
        config: Phase2BrokerConfig,
        gpu3d_executor: Arc<dyn Gpu3dExecutor>,
        sw_fetch_interceptor: Arc<dyn SwFetchInterceptor>,
        rtc_executor: Arc<dyn RtcPeerExecutor>,
    ) -> Result<Self, Phase2BrokerError> {
        validate_data_dir(&config.data_dir)?;
        let origins_root = config.data_dir.join("origins");
        fs::create_dir_all(&origins_root).map_err(|source| Phase2BrokerError::Io {
            path: origins_root.clone(),
            source,
        })?;

        let broker = Self {
            inner: Arc::new(Phase2BrokerInner {
                config,
                origins_root,
                temp_counter: AtomicU64::new(1),
                next_sw_reg_id: AtomicU64::new(1),
                page_origins: RwLock::new(BTreeMap::new()),
                storage_partitions: Mutex::new(BTreeMap::new()),
                sw_by_id: Mutex::new(BTreeMap::new()),
                sw_scope_index: Mutex::new(BTreeMap::new()),
                gpu3d_contexts: Mutex::new(BTreeMap::new()),
                rtc_peers: Mutex::new(BTreeMap::new()),
                gpu3d_executor,
                sw_fetch_interceptor,
                rtc_executor,
            }),
        };

        broker.restore_persisted_sw_registrations()?;
        Ok(broker)
    }

    /// Returns the configured persistence root directory.
    pub fn data_dir(&self) -> &Path {
        &self.inner.config.data_dir
    }

    /// Binds `page_id` to `origin` so cross-origin requests from that page are rejected.
    ///
    /// # Errors
    ///
    /// Returns [`Phase2BrokerError`] if `origin` fails validation.
    pub fn bind_page_origin(
        &self,
        page_id: u64,
        origin: StorageOriginKey,
    ) -> Result<(), Phase2BrokerError> {
        origin.validate()?;
        if let Ok(mut map) = self.inner.page_origins.write() {
            map.insert(page_id, origin);
        }
        Ok(())
    }

    /// Removes any origin binding associated with `page_id`.
    pub fn unbind_page_origin(&self, page_id: u64) {
        if let Ok(mut map) = self.inner.page_origins.write() {
            map.remove(&page_id);
        }
    }

    /// Computes the validated, path-traversal-proof snapshot path for `origin` under `data_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`Phase2BrokerError`] if `origin` fails strict origin validation.
    pub fn origin_snapshot_path(
        &self,
        origin: &StorageOriginKey,
    ) -> Result<PathBuf, Phase2BrokerError> {
        let dir_key = origin.storage_dir_key()?;
        let rel = Path::new(&dir_key);
        let mut comps = rel.components();
        match (comps.next(), comps.next()) {
            (Some(Component::Normal(_)), None) => {}
            _ => {
                return Err(Phase2BrokerError::Validation(
                    Phase2ValidationError::InvalidOrigin {
                        field: "origin",
                        reason: "derived directory key is not a single normal path component",
                    },
                ));
            }
        }
        Ok(self.inner.origins_root.join(dir_key).join("storage.bin"))
    }

    /// Returns a snapshot of an active `Gpu3d` context, if present.
    pub fn gpu3d_context_info(&self, context_id: u64) -> Option<TrackedGpu3dContextInfo> {
        self.inner
            .gpu3d_contexts
            .lock()
            .ok()
            .and_then(|map| map.get(&context_id).copied())
    }

    /// Returns the number of currently active `Gpu3d` contexts.
    pub fn active_gpu3d_context_count(&self) -> usize {
        self.inner.gpu3d_contexts.lock().map_or(0, |map| map.len())
    }

    /// Returns a snapshot of an active `WebRTC` peer, if present.
    pub fn rtc_peer_info(&self, peer_id: u64) -> Option<TrackedRtcPeerInfo> {
        self.inner
            .rtc_peers
            .lock()
            .ok()
            .and_then(|map| map.get(&peer_id).cloned())
    }

    /// Returns the number of currently active `WebRTC` peers.
    pub fn active_rtc_peer_count(&self) -> usize {
        self.inner.rtc_peers.lock().map_or(0, |map| map.len())
    }

    /// Updates the lifecycle state of a registered `ServiceWorker` and persists the transition.
    ///
    /// # Errors
    ///
    /// Returns [`Phase2BrokerError`] if persistence fails. Returns `Ok(None)` if unknown.
    pub fn set_sw_lifecycle_state(
        &self,
        registration_id: u64,
        new_state: SwLifecycleState,
    ) -> Result<Option<SwRegistrationRecord>, Phase2BrokerError> {
        let updated = {
            let mut by_id = self
                .inner
                .sw_by_id
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(entry) = by_id.get_mut(&registration_id) else {
                return Ok(None);
            };
            entry.record.state = new_state;
            entry.record.clone()
        };

        let mut partitions = self
            .inner
            .storage_partitions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let snapshot = self.load_or_init_partition_locked(&mut partitions, &updated.origin)?;
        snapshot
            .sw_registrations
            .insert(updated.scope.clone(), updated.clone());
        self.persist_partition_locked(snapshot)?;
        Ok(Some(updated))
    }

    /// Drains all queued `postMessage` payloads for `registration_id`.
    pub fn drain_sw_messages(&self, registration_id: u64) -> Vec<QueuedSwMessage> {
        let mut by_id = self
            .inner
            .sw_by_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        by_id
            .get_mut(&registration_id)
            .map_or_default(|entry| entry.inbox.drain(..).collect())
    }

    /// Dispatches any [`Phase2EngineToHost`] message with upfront validation and returns
    /// the corresponding [`Phase2HostToEngine`] reply.
    pub fn handle_message(&self, msg: &Phase2EngineToHost) -> Phase2HostToEngine {
        match msg {
            Phase2EngineToHost::IdbOpenDb(req) => {
                Phase2HostToEngine::IdbReply(self.handle_idb_open_db(req))
            }
            Phase2EngineToHost::IdbPutRecord(req) => {
                Phase2HostToEngine::IdbReply(self.handle_idb_put_record(req))
            }
            Phase2EngineToHost::IdbGetRecord(req) => {
                Phase2HostToEngine::IdbReply(self.handle_idb_get_record(req))
            }
            Phase2EngineToHost::IdbDeleteRecord(req) => {
                Phase2HostToEngine::IdbReply(self.handle_idb_delete_record(req))
            }
            Phase2EngineToHost::IdbClearStore(req) => {
                Phase2HostToEngine::IdbReply(self.handle_idb_clear_store(req))
            }
            Phase2EngineToHost::IdbListKeys(req) => {
                Phase2HostToEngine::IdbReply(self.handle_idb_list_keys(req))
            }
            Phase2EngineToHost::LocalStorage(req) => {
                Phase2HostToEngine::LocalStorageReply(self.handle_local_storage(req))
            }
            Phase2EngineToHost::SwRegister(req) => {
                Phase2HostToEngine::SwReply(self.handle_sw_register(req))
            }
            Phase2EngineToHost::SwUnregister(req) => {
                Phase2HostToEngine::SwReply(self.handle_sw_unregister(req))
            }
            Phase2EngineToHost::SwLookup(req) => {
                Phase2HostToEngine::SwReply(self.handle_sw_lookup(req))
            }
            Phase2EngineToHost::SwPostMessage(req) => {
                Phase2HostToEngine::SwReply(self.handle_sw_post_message(req))
            }
            Phase2EngineToHost::SwFetchIntercept(req) => {
                Phase2HostToEngine::SwReply(self.handle_sw_fetch_intercept(req))
            }
            Phase2EngineToHost::Gpu3dCreateContext(req) => {
                Phase2HostToEngine::Gpu3dReply(self.handle_gpu3d_create_context(req))
            }
            Phase2EngineToHost::Gpu3dDestroyContext(req) => {
                Phase2HostToEngine::Gpu3dReply(self.handle_gpu3d_destroy_context(req))
            }
            Phase2EngineToHost::Gpu3dSubmitCommands(req) => {
                Phase2HostToEngine::Gpu3dReply(self.handle_gpu3d_submit_commands(req))
            }
            Phase2EngineToHost::Gpu3dPresentFrame(req) => {
                Phase2HostToEngine::Gpu3dReply(self.handle_gpu3d_present_frame(req))
            }
            Phase2EngineToHost::RtcCreatePeer(req) => {
                Phase2HostToEngine::RtcEvent(self.handle_rtc_create_peer(req))
            }
            Phase2EngineToHost::RtcClosePeer(req) => {
                Phase2HostToEngine::RtcEvent(self.handle_rtc_close_peer(req))
            }
            Phase2EngineToHost::RtcSetLocalDescription(req) => {
                Phase2HostToEngine::RtcEvent(self.handle_rtc_set_local_description(req))
            }
            Phase2EngineToHost::RtcSetRemoteDescription(req) => {
                Phase2HostToEngine::RtcEvent(self.handle_rtc_set_remote_description(req))
            }
            Phase2EngineToHost::RtcAddIceCandidate(req) => {
                Phase2HostToEngine::RtcEvent(self.handle_rtc_add_ice_candidate(req))
            }
            Phase2EngineToHost::RtcSendDataChannel(req) => {
                Phase2HostToEngine::RtcEvent(self.handle_rtc_send_data_channel(req))
            }
        }
    }

    // ------------------------------------------------------------------------
    // 1. IndexedDB & Persistent LocalStorage Handlers
    // ------------------------------------------------------------------------

    /// Handles [`IdbOpenDb`]: validates origin, upgrades/creates database and object stores,
    /// and atomically persists the origin snapshot.
    pub fn handle_idb_open_db(&self, req: &IdbOpenDb) -> IdbReply {
        if let Err(err) = req.validate() {
            return idb_validation_error(req.request_id, req.page_id, &err);
        }
        if let Err(msg) = self.verify_page_origin(req.page_id, &req.origin) {
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::CrossOriginDenied,
                message: msg,
            };
        }

        let mut partitions = self
            .inner
            .storage_partitions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let snapshot = match self.load_or_init_partition_locked(&mut partitions, &req.origin) {
            Ok(s) => s,
            Err(err) => {
                return IdbReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    code: StorageErrorCode::PersistenceIo,
                    message: err.to_string(),
                };
            }
        };

        if !snapshot.idb_databases.contains_key(&req.db_name)
            && snapshot.idb_databases.len() >= self.inner.config.max_databases_per_origin
        {
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::QuotaExceeded,
                message: format!(
                    "origin exceeded maximum {} IndexedDB databases",
                    self.inner.config.max_databases_per_origin
                ),
            };
        }

        let previous = snapshot.idb_databases.get(&req.db_name).cloned();
        let db = snapshot
            .idb_databases
            .entry(req.db_name.clone())
            .or_insert_with(|| PersistedIdbDatabase {
                version: req.version,
                stores: BTreeMap::new(),
            });

        if req.version < db.version {
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::VersionDowngrade,
                message: format!(
                    "requested IndexedDB version {} is lower than persisted version {}",
                    req.version, db.version
                ),
            };
        }
        db.version = req.version;

        for store in &req.object_stores {
            if !db.stores.contains_key(store) {
                if db.stores.len() >= self.inner.config.max_stores_per_database {
                    restore_db_entry(snapshot, &req.db_name, previous);
                    return IdbReply::Error {
                        request_id: req.request_id,
                        page_id: req.page_id,
                        code: StorageErrorCode::QuotaExceeded,
                        message: format!(
                            "database '{}' exceeded maximum {} object stores",
                            req.db_name, self.inner.config.max_stores_per_database
                        ),
                    };
                }
                db.stores.insert(store.clone(), BTreeMap::new());
            }
        }

        let version = db.version;
        let object_stores: Vec<String> = db.stores.keys().cloned().collect();

        if let Err(err) = self.persist_partition_locked(snapshot) {
            restore_db_entry(snapshot, &req.db_name, previous);
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::PersistenceIo,
                message: err.to_string(),
            };
        }

        IdbReply::Opened {
            request_id: req.request_id,
            page_id: req.page_id,
            version,
            object_stores,
        }
    }

    /// Handles [`IdbPutRecord`]: enforces origin isolation, quotas, overwrite semantics, and disk persistence.
    pub fn handle_idb_put_record(&self, req: &IdbPutRecord) -> IdbReply {
        if let Err(err) = req.validate() {
            return idb_validation_error(req.request_id, req.page_id, &err);
        }
        if let Err(msg) = self.verify_page_origin(req.page_id, &req.origin) {
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::CrossOriginDenied,
                message: msg,
            };
        }

        let mut partitions = self
            .inner
            .storage_partitions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let snapshot = match self.load_or_init_partition_locked(&mut partitions, &req.origin) {
            Ok(s) => s,
            Err(err) => {
                return IdbReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    code: StorageErrorCode::PersistenceIo,
                    message: err.to_string(),
                };
            }
        };

        let existing_val = match check_idb_put_preconditions(
            snapshot,
            req,
            self.inner.config.max_records_per_store,
            self.inner.config.max_idb_bytes_per_origin,
        ) {
            Ok(prev) => prev,
            Err(reply) => return *reply,
        };

        let created = existing_val.is_none();
        if let Some(db_mut) = snapshot.idb_databases.get_mut(&req.db_name)
            && let Some(store_mut) = db_mut.stores.get_mut(&req.store_name)
        {
            store_mut.insert(req.key.clone(), req.value.clone());
        }

        if let Err(err) = self.persist_partition_locked(snapshot) {
            if let Some(db_mut) = snapshot.idb_databases.get_mut(&req.db_name)
                && let Some(store_mut) = db_mut.stores.get_mut(&req.store_name)
            {
                match existing_val {
                    Some(prev) => {
                        store_mut.insert(req.key.clone(), prev);
                    }
                    None => {
                        store_mut.remove(&req.key);
                    }
                }
            }
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::PersistenceIo,
                message: err.to_string(),
            };
        }

        IdbReply::PutOk {
            request_id: req.request_id,
            page_id: req.page_id,
            created,
        }
    }

    /// Handles [`IdbGetRecord`].
    pub fn handle_idb_get_record(&self, req: &IdbGetRecord) -> IdbReply {
        if let Err(err) = req.validate() {
            return idb_validation_error(req.request_id, req.page_id, &err);
        }
        if let Err(msg) = self.verify_page_origin(req.page_id, &req.origin) {
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::CrossOriginDenied,
                message: msg,
            };
        }

        let mut partitions = self
            .inner
            .storage_partitions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let snapshot = match self.load_or_init_partition_locked(&mut partitions, &req.origin) {
            Ok(s) => s,
            Err(err) => {
                return IdbReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    code: StorageErrorCode::PersistenceIo,
                    message: err.to_string(),
                };
            }
        };

        let Some(db) = snapshot.idb_databases.get(&req.db_name) else {
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::DatabaseNotFound,
                message: format!("IndexedDB database '{}' not found", req.db_name),
            };
        };
        let Some(store) = db.stores.get(&req.store_name) else {
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::StoreNotFound,
                message: format!(
                    "object store '{}' not found in database '{}'",
                    req.store_name, req.db_name
                ),
            };
        };

        match store.get(&req.key) {
            Some(value) => IdbReply::Record {
                request_id: req.request_id,
                page_id: req.page_id,
                found: true,
                value: value.clone(),
            },
            None => IdbReply::Record {
                request_id: req.request_id,
                page_id: req.page_id,
                found: false,
                value: Vec::new(),
            },
        }
    }

    /// Handles [`IdbDeleteRecord`].
    pub fn handle_idb_delete_record(&self, req: &IdbDeleteRecord) -> IdbReply {
        if let Err(err) = req.validate() {
            return idb_validation_error(req.request_id, req.page_id, &err);
        }
        if let Err(msg) = self.verify_page_origin(req.page_id, &req.origin) {
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::CrossOriginDenied,
                message: msg,
            };
        }

        let mut partitions = self
            .inner
            .storage_partitions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let snapshot = match self.load_or_init_partition_locked(&mut partitions, &req.origin) {
            Ok(s) => s,
            Err(err) => {
                return IdbReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    code: StorageErrorCode::PersistenceIo,
                    message: err.to_string(),
                };
            }
        };

        let Some(db) = snapshot.idb_databases.get_mut(&req.db_name) else {
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::DatabaseNotFound,
                message: format!("IndexedDB database '{}' not found", req.db_name),
            };
        };
        let Some(store) = db.stores.get_mut(&req.store_name) else {
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::StoreNotFound,
                message: format!(
                    "object store '{}' not found in database '{}'",
                    req.store_name, req.db_name
                ),
            };
        };

        let removed = store.remove(&req.key);
        let existed = removed.is_some();
        if existed && let Err(err) = self.persist_partition_locked(snapshot) {
            if let Some(prev) = removed
                && let Some(db_mut) = snapshot.idb_databases.get_mut(&req.db_name)
                && let Some(store_mut) = db_mut.stores.get_mut(&req.store_name)
            {
                store_mut.insert(req.key.clone(), prev);
            }
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::PersistenceIo,
                message: err.to_string(),
            };
        }

        IdbReply::Deleted {
            request_id: req.request_id,
            page_id: req.page_id,
            existed,
        }
    }

    /// Handles [`IdbClearStore`].
    pub fn handle_idb_clear_store(&self, req: &IdbClearStore) -> IdbReply {
        if let Err(err) = req.validate() {
            return idb_validation_error(req.request_id, req.page_id, &err);
        }
        if let Err(msg) = self.verify_page_origin(req.page_id, &req.origin) {
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::CrossOriginDenied,
                message: msg,
            };
        }

        let mut partitions = self
            .inner
            .storage_partitions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let snapshot = match self.load_or_init_partition_locked(&mut partitions, &req.origin) {
            Ok(s) => s,
            Err(err) => {
                return IdbReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    code: StorageErrorCode::PersistenceIo,
                    message: err.to_string(),
                };
            }
        };

        let Some(db) = snapshot.idb_databases.get_mut(&req.db_name) else {
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::DatabaseNotFound,
                message: format!("IndexedDB database '{}' not found", req.db_name),
            };
        };
        let Some(store) = db.stores.get_mut(&req.store_name) else {
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::StoreNotFound,
                message: format!(
                    "object store '{}' not found in database '{}'",
                    req.store_name, req.db_name
                ),
            };
        };

        let previous = std::mem::take(store);
        let removed_count = previous.len() as u64;
        if removed_count > 0
            && let Err(err) = self.persist_partition_locked(snapshot)
        {
            if let Some(db_mut) = snapshot.idb_databases.get_mut(&req.db_name)
                && let Some(store_mut) = db_mut.stores.get_mut(&req.store_name)
            {
                *store_mut = previous;
            }
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::PersistenceIo,
                message: err.to_string(),
            };
        }

        IdbReply::Cleared {
            request_id: req.request_id,
            page_id: req.page_id,
            removed_count,
        }
    }

    /// Handles [`IdbListKeys`].
    pub fn handle_idb_list_keys(&self, req: &IdbListKeys) -> IdbReply {
        if let Err(err) = req.validate() {
            return idb_validation_error(req.request_id, req.page_id, &err);
        }
        if let Err(msg) = self.verify_page_origin(req.page_id, &req.origin) {
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::CrossOriginDenied,
                message: msg,
            };
        }

        let mut partitions = self
            .inner
            .storage_partitions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let snapshot = match self.load_or_init_partition_locked(&mut partitions, &req.origin) {
            Ok(s) => s,
            Err(err) => {
                return IdbReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    code: StorageErrorCode::PersistenceIo,
                    message: err.to_string(),
                };
            }
        };

        let Some(db) = snapshot.idb_databases.get(&req.db_name) else {
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::DatabaseNotFound,
                message: format!("IndexedDB database '{}' not found", req.db_name),
            };
        };
        let Some(store) = db.stores.get(&req.store_name) else {
            return IdbReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: StorageErrorCode::StoreNotFound,
                message: format!(
                    "object store '{}' not found in database '{}'",
                    req.store_name, req.db_name
                ),
            };
        };

        let limit = req.limit as usize;
        let mut keys = Vec::new();
        let mut truncated = false;
        for key in store.keys() {
            if let Some(prefix) = &req.prefix
                && !key.starts_with(prefix)
            {
                continue;
            }
            if keys.len() == limit {
                truncated = true;
                break;
            }
            keys.push(key.clone());
        }

        IdbReply::Keys {
            request_id: req.request_id,
            page_id: req.page_id,
            keys,
            truncated,
        }
    }

    /// Handles persistent origin-scoped [`LocalStorageRequest`].
    pub fn handle_local_storage(&self, req: &LocalStorageRequest) -> LocalStorageReply {
        let request_id = req.request_id();
        let page_id = req.page_id();
        if let Err(err) = req.validate() {
            let code = match err {
                Phase2ValidationError::InvalidOrigin { .. } => StorageErrorCode::InvalidOrigin,
                _ => StorageErrorCode::InvalidRequest,
            };
            return LocalStorageReply::Error {
                request_id,
                page_id,
                code,
                message: err.to_string(),
            };
        }
        if let Err(msg) = self.verify_page_origin(page_id, req.origin()) {
            return LocalStorageReply::Error {
                request_id,
                page_id,
                code: StorageErrorCode::CrossOriginDenied,
                message: msg,
            };
        }

        let mut partitions = self
            .inner
            .storage_partitions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let snapshot = match self.load_or_init_partition_locked(&mut partitions, req.origin()) {
            Ok(s) => s,
            Err(err) => {
                return LocalStorageReply::Error {
                    request_id,
                    page_id,
                    code: StorageErrorCode::PersistenceIo,
                    message: err.to_string(),
                };
            }
        };

        match req {
            LocalStorageRequest::Get { key, .. } => match snapshot.local_storage.get(key) {
                Some(value) => LocalStorageReply::Value {
                    request_id,
                    page_id,
                    found: true,
                    value: value.clone(),
                },
                None => LocalStorageReply::Value {
                    request_id,
                    page_id,
                    found: false,
                    value: String::new(),
                },
            },
            LocalStorageRequest::Set { key, value, .. } => {
                self.local_storage_set_locked(snapshot, request_id, page_id, key, value)
            }
            LocalStorageRequest::Remove { key, .. } => {
                self.local_storage_remove_locked(snapshot, request_id, page_id, key)
            }
            LocalStorageRequest::Clear { .. } => {
                self.local_storage_clear_locked(snapshot, request_id, page_id)
            }
            LocalStorageRequest::LoadSnapshot { .. } => {
                let entries = snapshot
                    .local_storage
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                LocalStorageReply::Snapshot {
                    request_id,
                    page_id,
                    entries,
                }
            }
        }
    }

    fn local_storage_set_locked(
        &self,
        snapshot: &mut OriginStorageSnapshot,
        request_id: u64,
        page_id: u64,
        key: &str,
        value: &str,
    ) -> LocalStorageReply {
        let current_bytes = compute_local_storage_bytes(snapshot);
        let prev = snapshot.local_storage.get(key).cloned();
        let old_bytes = prev
            .as_ref()
            .map_or(0, |v| key.len().saturating_add(v.len()));
        let new_bytes = key.len().saturating_add(value.len());
        let projected = current_bytes
            .saturating_sub(old_bytes)
            .saturating_add(new_bytes);
        if projected > self.inner.config.max_local_storage_bytes_per_origin {
            return LocalStorageReply::Error {
                request_id,
                page_id,
                code: StorageErrorCode::QuotaExceeded,
                message: format!(
                    "origin localStorage quota {} bytes exceeded",
                    self.inner.config.max_local_storage_bytes_per_origin
                ),
            };
        }
        snapshot
            .local_storage
            .insert(key.to_string(), value.to_string());
        if let Err(err) = self.persist_partition_locked(snapshot) {
            match prev {
                Some(old_val) => {
                    snapshot.local_storage.insert(key.to_string(), old_val);
                }
                None => {
                    snapshot.local_storage.remove(key);
                }
            }
            return LocalStorageReply::Error {
                request_id,
                page_id,
                code: StorageErrorCode::PersistenceIo,
                message: err.to_string(),
            };
        }
        LocalStorageReply::Updated {
            request_id,
            page_id,
            total_bytes: projected as u64,
        }
    }

    fn local_storage_remove_locked(
        &self,
        snapshot: &mut OriginStorageSnapshot,
        request_id: u64,
        page_id: u64,
        key: &str,
    ) -> LocalStorageReply {
        let prev = snapshot.local_storage.remove(key);
        let existed = prev.is_some();
        if existed && let Err(err) = self.persist_partition_locked(snapshot) {
            if let Some(old_val) = prev {
                snapshot.local_storage.insert(key.to_string(), old_val);
            }
            return LocalStorageReply::Error {
                request_id,
                page_id,
                code: StorageErrorCode::PersistenceIo,
                message: err.to_string(),
            };
        }
        LocalStorageReply::Removed {
            request_id,
            page_id,
            existed,
        }
    }

    fn local_storage_clear_locked(
        &self,
        snapshot: &mut OriginStorageSnapshot,
        request_id: u64,
        page_id: u64,
    ) -> LocalStorageReply {
        let prev = std::mem::take(&mut snapshot.local_storage);
        let removed_count = prev.len() as u64;
        if removed_count > 0
            && let Err(err) = self.persist_partition_locked(snapshot)
        {
            snapshot.local_storage = prev;
            return LocalStorageReply::Error {
                request_id,
                page_id,
                code: StorageErrorCode::PersistenceIo,
                message: err.to_string(),
            };
        }
        LocalStorageReply::Cleared {
            request_id,
            page_id,
            removed_count,
        }
    }

    // ------------------------------------------------------------------------
    // 2. ServiceWorker Registration, Messaging & Fetch Interception
    // ------------------------------------------------------------------------

    /// Handles [`SwRegister`], enforcing same-origin scope/script checks and persisting state.
    pub fn handle_sw_register(&self, req: &SwRegister) -> SwReply {
        if let Err(err) = req.validate() {
            return sw_validation_error(req.request_id, req.page_id, &err);
        }
        if let Err(msg) = self.verify_page_origin(req.page_id, &req.origin) {
            return SwReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: SwErrorCode::CrossOriginDenied,
                message: msg,
            };
        }

        let record = match self.upsert_sw_registration(req) {
            Ok(rec) => rec,
            Err(reply) => return *reply,
        };

        let mut partitions = self
            .inner
            .storage_partitions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let persist_result = self
            .load_or_init_partition_locked(&mut partitions, &req.origin)
            .and_then(|snapshot| {
                snapshot
                    .sw_registrations
                    .insert(record.scope.clone(), record.clone());
                self.persist_partition_locked(snapshot)
            });

        if let Err(err) = persist_result {
            return SwReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: SwErrorCode::PersistenceIo,
                message: err.to_string(),
            };
        }

        SwReply::Registered {
            request_id: req.request_id,
            page_id: req.page_id,
            registration: record,
        }
    }

    fn upsert_sw_registration(
        &self,
        req: &SwRegister,
    ) -> Result<SwRegistrationRecord, Box<SwReply>> {
        let scope_key = (req.origin.clone(), req.scope.clone());
        let mut by_id = self
            .inner
            .sw_by_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scope_index = self
            .inner
            .sw_scope_index
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if let Some(&existing_id) = scope_index.get(&scope_key)
            && let Some(entry) = by_id.get_mut(&existing_id)
        {
            entry.record.script_url.clone_from(&req.script_url);
            entry.record.update_via_cache = req.update_via_cache;
            entry.record.version = entry.record.version.saturating_add(1);
            entry.record.state = SwLifecycleState::Activated;
            return Ok(entry.record.clone());
        }

        if by_id.len() >= self.inner.config.max_sw_registrations_total {
            return Err(Box::new(SwReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: SwErrorCode::LimitExceeded,
                message: format!(
                    "global ServiceWorker registration limit {} reached",
                    self.inner.config.max_sw_registrations_total
                ),
            }));
        }
        let origin_count = by_id
            .values()
            .filter(|r| r.record.origin == req.origin)
            .count();
        if origin_count >= self.inner.config.max_sw_registrations_per_origin {
            return Err(Box::new(SwReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: SwErrorCode::LimitExceeded,
                message: format!(
                    "origin ServiceWorker registration limit {} reached",
                    self.inner.config.max_sw_registrations_per_origin
                ),
            }));
        }
        let registration_id = self.inner.next_sw_reg_id.fetch_add(1, Ordering::Relaxed);
        let rec = SwRegistrationRecord {
            registration_id,
            origin: req.origin.clone(),
            scope: req.scope.clone(),
            script_url: req.script_url.clone(),
            state: SwLifecycleState::Activated,
            version: 1,
            update_via_cache: req.update_via_cache,
        };
        scope_index.insert(scope_key, registration_id);
        by_id.insert(
            registration_id,
            SwRegistrationRuntime {
                record: rec.clone(),
                next_message_seq: 1,
                inbox: VecDeque::new(),
            },
        );
        Ok(rec)
    }

    /// Handles [`SwUnregister`].
    pub fn handle_sw_unregister(&self, req: &SwUnregister) -> SwReply {
        if let Err(err) = req.validate() {
            return sw_validation_error(req.request_id, req.page_id, &err);
        }
        if let Err(msg) = self.verify_page_origin(req.page_id, &req.origin) {
            return SwReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: SwErrorCode::CrossOriginDenied,
                message: msg,
            };
        }

        let removed = {
            let mut by_id = self
                .inner
                .sw_by_id
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut scope_index = self
                .inner
                .sw_scope_index
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(reg_id) = scope_index.remove(&(req.origin.clone(), req.scope.clone())) {
                by_id.remove(&reg_id);
                true
            } else {
                false
            }
        };

        if removed {
            let mut partitions = self
                .inner
                .storage_partitions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let persist_result = self
                .load_or_init_partition_locked(&mut partitions, &req.origin)
                .and_then(|snapshot| {
                    snapshot.sw_registrations.remove(&req.scope);
                    self.persist_partition_locked(snapshot)
                });
            if let Err(err) = persist_result {
                return SwReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    code: SwErrorCode::PersistenceIo,
                    message: err.to_string(),
                };
            }
        }

        SwReply::Unregistered {
            request_id: req.request_id,
            page_id: req.page_id,
            removed,
        }
    }

    /// Handles [`SwLookup`], selecting the longest matching scope prefix within `req.origin`.
    pub fn handle_sw_lookup(&self, req: &SwLookup) -> SwReply {
        if let Err(err) = req.validate() {
            return sw_validation_error(req.request_id, req.page_id, &err);
        }
        if let Err(msg) = self.verify_page_origin(req.page_id, &req.origin) {
            return SwReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: SwErrorCode::CrossOriginDenied,
                message: msg,
            };
        }

        let by_id = self
            .inner
            .sw_by_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let best = by_id
            .values()
            .filter(|entry| {
                entry.record.origin == req.origin
                    && entry.record.state != SwLifecycleState::Redundant
                    && req.document_url.starts_with(&entry.record.scope)
            })
            .max_by_key(|entry| entry.record.scope.len())
            .map(|entry| entry.record.clone());

        SwReply::LookupResult {
            request_id: req.request_id,
            page_id: req.page_id,
            registration: best,
        }
    }

    /// Handles [`SwPostMessage`], enforcing same-origin ownership and bounded inbox queues.
    pub fn handle_sw_post_message(&self, req: &SwPostMessage) -> SwReply {
        if let Err(err) = req.validate() {
            return sw_validation_error(req.request_id, req.page_id, &err);
        }
        if let Err(msg) = self.verify_page_origin(req.page_id, &req.origin) {
            return SwReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: SwErrorCode::CrossOriginDenied,
                message: msg,
            };
        }

        let mut by_id = self
            .inner
            .sw_by_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = by_id.get_mut(&req.registration_id) else {
            return SwReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: SwErrorCode::RegistrationNotFound,
                message: format!(
                    "ServiceWorker registration {} not found",
                    req.registration_id
                ),
            };
        };
        if entry.record.origin != req.origin {
            return SwReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: SwErrorCode::CrossOriginDenied,
                message: "caller origin does not own target ServiceWorker registration".to_string(),
            };
        }
        if entry.record.state == SwLifecycleState::Redundant {
            return SwReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: SwErrorCode::InvalidLifecycleState,
                message: "cannot postMessage to a redundant ServiceWorker".to_string(),
            };
        }
        if entry.inbox.len() >= self.inner.config.max_sw_messages_per_registration {
            return SwReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: SwErrorCode::LimitExceeded,
                message: format!(
                    "ServiceWorker message queue limit {} reached",
                    self.inner.config.max_sw_messages_per_registration
                ),
            };
        }

        let seq = entry.next_message_seq;
        entry.next_message_seq = entry.next_message_seq.saturating_add(1);
        entry.inbox.push_back(QueuedSwMessage {
            sequence: seq,
            page_id: req.page_id,
            payload: req.payload.clone(),
        });

        SwReply::MessageQueued {
            request_id: req.request_id,
            page_id: req.page_id,
            registration_id: req.registration_id,
            delivered_sequence: seq,
        }
    }

    /// Handles [`SwFetchIntercept`], delegating to [`SwFetchInterceptor`] (defaulting to
    /// [`SwFetchDisposition::FallbackToZenwaveNetwork`] so Process 1 Zenwave handles egress).
    pub fn handle_sw_fetch_intercept(&self, req: &SwFetchIntercept) -> SwReply {
        if let Err(err) = req.validate() {
            return sw_validation_error(req.request_id, req.page_id, &err);
        }
        if let Err(msg) = self.verify_page_origin(req.page_id, &req.origin) {
            return SwReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                code: SwErrorCode::CrossOriginDenied,
                message: msg,
            };
        }

        let registration = {
            let by_id = self
                .inner
                .sw_by_id
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(entry) = by_id.get(&req.registration_id) else {
                return SwReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    code: SwErrorCode::RegistrationNotFound,
                    message: format!(
                        "ServiceWorker registration {} not found",
                        req.registration_id
                    ),
                };
            };
            if entry.record.origin != req.origin {
                return SwReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    code: SwErrorCode::CrossOriginDenied,
                    message: "caller origin does not own target ServiceWorker registration"
                        .to_string(),
                };
            }
            if entry.record.state != SwLifecycleState::Activated {
                return SwReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    code: SwErrorCode::InvalidLifecycleState,
                    message: "only Activated ServiceWorkers may intercept fetch events".to_string(),
                };
            }
            entry.record.clone()
        };

        let disposition = self
            .inner
            .sw_fetch_interceptor
            .intercept_fetch(&registration, req);
        if let Err(err) = disposition.validate() {
            warn!(
                registration_id = req.registration_id,
                fetch_id = req.fetch_id,
                error = %err,
                "ServiceWorker fetch interceptor produced invalid disposition; falling back to Zenwave"
            );
            return SwReply::FetchResult {
                request_id: req.request_id,
                page_id: req.page_id,
                fetch_id: req.fetch_id,
                disposition: SwFetchDisposition::FallbackToZenwaveNetwork,
            };
        }

        SwReply::FetchResult {
            request_id: req.request_id,
            page_id: req.page_id,
            fetch_id: req.fetch_id,
            disposition,
        }
    }

    // ------------------------------------------------------------------------
    // 3. WebGL / WebGPU (Gpu3d) Context Tracking & Execution Delegation
    // ------------------------------------------------------------------------

    /// Handles [`Gpu3dCreateContext`].
    pub fn handle_gpu3d_create_context(&self, req: &Gpu3dCreateContext) -> Gpu3dReply {
        if let Err(err) = req.validate() {
            return Gpu3dReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                context_id: req.context_id,
                code: Gpu3dErrorCode::ExecutionFailed,
                message: err.to_string(),
            };
        }

        {
            let contexts = self
                .inner
                .gpu3d_contexts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if contexts.contains_key(&req.context_id) {
                return Gpu3dReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    context_id: req.context_id,
                    code: Gpu3dErrorCode::DuplicateContext,
                    message: format!("Gpu3d context {} already exists", req.context_id),
                };
            }
            if contexts.len() >= self.inner.config.max_gpu3d_total_contexts {
                return Gpu3dReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    context_id: req.context_id,
                    code: Gpu3dErrorCode::ContextLimitExceeded,
                    message: format!(
                        "global Gpu3d context limit {} reached",
                        self.inner.config.max_gpu3d_total_contexts
                    ),
                };
            }
            let page_count = contexts
                .values()
                .filter(|c| c.page_id == req.page_id)
                .count();
            if page_count >= self.inner.config.max_gpu3d_contexts_per_page {
                return Gpu3dReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    context_id: req.context_id,
                    code: Gpu3dErrorCode::ContextLimitExceeded,
                    message: format!(
                        "page {} reached Gpu3d context limit {}",
                        req.page_id, self.inner.config.max_gpu3d_contexts_per_page
                    ),
                };
            }
        }

        if let Err(err) = self.inner.gpu3d_executor.create_context(req) {
            return Gpu3dReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                context_id: req.context_id,
                code: err.code,
                message: err.message,
            };
        }

        let mut contexts = self
            .inner
            .gpu3d_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        contexts.insert(
            req.context_id,
            TrackedGpu3dContextInfo {
                page_id: req.page_id,
                context_id: req.context_id,
                api: req.api,
                width: req.width,
                height: req.height,
                last_submission_id: 0,
                last_frame_generation: 0,
            },
        );

        Gpu3dReply::ContextCreated {
            request_id: req.request_id,
            page_id: req.page_id,
            context_id: req.context_id,
            width: req.width,
            height: req.height,
        }
    }

    /// Handles [`Gpu3dDestroyContext`].
    pub fn handle_gpu3d_destroy_context(&self, req: &Gpu3dDestroyContext) -> Gpu3dReply {
        if let Err(err) = req.validate() {
            return Gpu3dReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                context_id: req.context_id,
                code: Gpu3dErrorCode::ExecutionFailed,
                message: err.to_string(),
            };
        }

        let removed = {
            let mut contexts = self
                .inner
                .gpu3d_contexts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(ctx) = contexts.get(&req.context_id).copied() else {
                return Gpu3dReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    context_id: req.context_id,
                    code: Gpu3dErrorCode::UnknownContext,
                    message: format!("Gpu3d context {} does not exist", req.context_id),
                };
            };
            if ctx.page_id != req.page_id {
                return Gpu3dReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    context_id: req.context_id,
                    code: Gpu3dErrorCode::CrossPageDenied,
                    message: format!(
                        "page {} cannot destroy Gpu3d context {} owned by page {}",
                        req.page_id, req.context_id, ctx.page_id
                    ),
                };
            }
            contexts.remove(&req.context_id);
            ctx
        };

        if let Err(err) = self
            .inner
            .gpu3d_executor
            .destroy_context(removed.page_id, removed.context_id)
        {
            return Gpu3dReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                context_id: req.context_id,
                code: err.code,
                message: err.message,
            };
        }

        Gpu3dReply::ContextDestroyed {
            request_id: req.request_id,
            page_id: req.page_id,
            context_id: req.context_id,
        }
    }

    /// Handles [`Gpu3dSubmitCommands`].
    pub fn handle_gpu3d_submit_commands(&self, req: &Gpu3dSubmitCommands) -> Gpu3dReply {
        if let Err(err) = req.validate() {
            return Gpu3dReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                context_id: req.context_id,
                code: Gpu3dErrorCode::ExecutionFailed,
                message: err.to_string(),
            };
        }

        {
            let contexts = self
                .inner
                .gpu3d_contexts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(ctx) = contexts.get(&req.context_id) else {
                return Gpu3dReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    context_id: req.context_id,
                    code: Gpu3dErrorCode::UnknownContext,
                    message: format!("Gpu3d context {} does not exist", req.context_id),
                };
            };
            if ctx.page_id != req.page_id {
                return Gpu3dReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    context_id: req.context_id,
                    code: Gpu3dErrorCode::CrossPageDenied,
                    message: format!(
                        "page {} cannot submit commands to Gpu3d context {} owned by page {}",
                        req.page_id, req.context_id, ctx.page_id
                    ),
                };
            }
            if req.submission_id <= ctx.last_submission_id {
                return Gpu3dReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    context_id: req.context_id,
                    code: Gpu3dErrorCode::StaleCounter,
                    message: format!(
                        "non-monotonic submission_id {} (last {})",
                        req.submission_id, ctx.last_submission_id
                    ),
                };
            }
        }

        let executed = match self.inner.gpu3d_executor.submit_commands(req) {
            Ok(n) => n,
            Err(err) => {
                return Gpu3dReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    context_id: req.context_id,
                    code: err.code,
                    message: err.message,
                };
            }
        };

        let mut contexts = self
            .inner
            .gpu3d_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(ctx) = contexts.get_mut(&req.context_id) {
            ctx.last_submission_id = req.submission_id;
            for cmd in &req.commands {
                if let monel_ipc::Gpu3dCommand::ResizeSurface { width, height } = cmd {
                    ctx.width = *width;
                    ctx.height = *height;
                }
            }
        }

        Gpu3dReply::CommandsSubmitted {
            request_id: req.request_id,
            page_id: req.page_id,
            context_id: req.context_id,
            submission_id: req.submission_id,
            executed_commands: executed,
        }
    }

    /// Handles [`Gpu3dPresentFrame`].
    pub fn handle_gpu3d_present_frame(&self, req: &Gpu3dPresentFrame) -> Gpu3dReply {
        if let Err(err) = req.validate() {
            return Gpu3dReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                context_id: req.context_id,
                code: Gpu3dErrorCode::ExecutionFailed,
                message: err.to_string(),
            };
        }

        {
            let contexts = self
                .inner
                .gpu3d_contexts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(ctx) = contexts.get(&req.context_id) else {
                return Gpu3dReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    context_id: req.context_id,
                    code: Gpu3dErrorCode::UnknownContext,
                    message: format!("Gpu3d context {} does not exist", req.context_id),
                };
            };
            if ctx.page_id != req.page_id {
                return Gpu3dReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    context_id: req.context_id,
                    code: Gpu3dErrorCode::CrossPageDenied,
                    message: format!(
                        "page {} cannot present Gpu3d context {} owned by page {}",
                        req.page_id, req.context_id, ctx.page_id
                    ),
                };
            }
            if req.frame_generation <= ctx.last_frame_generation {
                return Gpu3dReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    context_id: req.context_id,
                    code: Gpu3dErrorCode::StaleCounter,
                    message: format!(
                        "non-monotonic frame_generation {} (last {})",
                        req.frame_generation, ctx.last_frame_generation
                    ),
                };
            }
        }

        let presented = match self.inner.gpu3d_executor.present_frame(req) {
            Ok(frame) => frame,
            Err(err) => {
                return Gpu3dReply::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    context_id: req.context_id,
                    code: err.code,
                    message: err.message,
                };
            }
        };

        if let Err(msg) = validate_presented_frame(&presented) {
            return Gpu3dReply::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                context_id: req.context_id,
                code: Gpu3dErrorCode::ExecutionFailed,
                message: msg,
            };
        }

        let mut contexts = self
            .inner
            .gpu3d_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(ctx) = contexts.get_mut(&req.context_id) {
            ctx.last_frame_generation = req.frame_generation;
            ctx.width = presented.width;
            ctx.height = presented.height;
        }

        Gpu3dReply::FramePresented {
            request_id: req.request_id,
            page_id: req.page_id,
            context_id: req.context_id,
            frame_generation: req.frame_generation,
            target_image_id: req.target_image_id,
            width: presented.width,
            height: presented.height,
            rgba8: presented.rgba8,
        }
    }

    // ------------------------------------------------------------------------
    // 4. WebRTC Peer State Tracking & Process-1 Brokering
    // ------------------------------------------------------------------------

    /// Handles [`RtcCreatePeer`].
    pub fn handle_rtc_create_peer(&self, req: &RtcCreatePeer) -> RtcEvent {
        if let Err(err) = req.validate() {
            return RtcEvent::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                peer_id: req.peer_id,
                code: RtcErrorCode::InvalidSignalingState,
                message: err.to_string(),
            };
        }
        if let Err(msg) = self.verify_page_origin(req.page_id, &req.origin) {
            return RtcEvent::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                peer_id: req.peer_id,
                code: RtcErrorCode::CrossPageDenied,
                message: msg,
            };
        }

        {
            let peers = self
                .inner
                .rtc_peers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if peers.contains_key(&req.peer_id) {
                return RtcEvent::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    peer_id: req.peer_id,
                    code: RtcErrorCode::DuplicatePeer,
                    message: format!("WebRTC peer {} already exists", req.peer_id),
                };
            }
            if peers.len() >= self.inner.config.max_rtc_total_peers {
                return RtcEvent::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    peer_id: req.peer_id,
                    code: RtcErrorCode::PeerLimitExceeded,
                    message: format!(
                        "global WebRTC peer limit {} reached",
                        self.inner.config.max_rtc_total_peers
                    ),
                };
            }
            let page_count = peers.values().filter(|p| p.page_id == req.page_id).count();
            if page_count >= self.inner.config.max_rtc_peers_per_page {
                return RtcEvent::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    peer_id: req.peer_id,
                    code: RtcErrorCode::PeerLimitExceeded,
                    message: format!(
                        "page {} reached WebRTC peer limit {}",
                        req.page_id, self.inner.config.max_rtc_peers_per_page
                    ),
                };
            }
        }

        if let Err(err) = self.inner.rtc_executor.create_peer(req) {
            return RtcEvent::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                peer_id: req.peer_id,
                code: err.code,
                message: err.message,
            };
        }

        let mut peers = self
            .inner
            .rtc_peers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        peers.insert(
            req.peer_id,
            TrackedRtcPeerInfo {
                page_id: req.page_id,
                peer_id: req.peer_id,
                origin: req.origin.clone(),
                ice_transport_policy: req.ice_transport_policy,
                signaling_state: RtcSignalingState::Stable,
                ice_connection_state: RtcIceConnectionState::New,
                has_remote_description: false,
                accepted_ice_candidates: 0,
                active_channels: BTreeSet::new(),
                sent_messages: 0,
            },
        );

        RtcEvent::PeerCreated {
            request_id: req.request_id,
            page_id: req.page_id,
            peer_id: req.peer_id,
            signaling_state: RtcSignalingState::Stable,
        }
    }

    /// Handles [`RtcClosePeer`].
    pub fn handle_rtc_close_peer(&self, req: &RtcClosePeer) -> RtcEvent {
        if let Err(err) = req.validate() {
            return RtcEvent::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                peer_id: req.peer_id,
                code: RtcErrorCode::InvalidSignalingState,
                message: err.to_string(),
            };
        }

        let owner_page = {
            let mut peers = self
                .inner
                .rtc_peers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(peer) = peers.get(&req.peer_id) else {
                return RtcEvent::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    peer_id: req.peer_id,
                    code: RtcErrorCode::UnknownPeer,
                    message: format!("WebRTC peer {} does not exist", req.peer_id),
                };
            };
            if peer.page_id != req.page_id {
                return RtcEvent::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    peer_id: req.peer_id,
                    code: RtcErrorCode::CrossPageDenied,
                    message: format!(
                        "page {} cannot close WebRTC peer {} owned by page {}",
                        req.page_id, req.peer_id, peer.page_id
                    ),
                };
            }
            let p = peer.page_id;
            peers.remove(&req.peer_id);
            p
        };

        if let Err(err) = self.inner.rtc_executor.close_peer(owner_page, req.peer_id) {
            return RtcEvent::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                peer_id: req.peer_id,
                code: err.code,
                message: err.message,
            };
        }

        RtcEvent::PeerClosed {
            request_id: req.request_id,
            page_id: req.page_id,
            peer_id: req.peer_id,
        }
    }

    /// Handles [`RtcSetLocalDescription`].
    pub fn handle_rtc_set_local_description(&self, req: &RtcSetLocalDescription) -> RtcEvent {
        if let Err(err) = req.validate() {
            return RtcEvent::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                peer_id: req.peer_id,
                code: RtcErrorCode::InvalidSignalingState,
                message: err.to_string(),
            };
        }

        let next_state = {
            let peers = self
                .inner
                .rtc_peers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(peer) = peers.get(&req.peer_id) else {
                return RtcEvent::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    peer_id: req.peer_id,
                    code: RtcErrorCode::UnknownPeer,
                    message: format!("WebRTC peer {} does not exist", req.peer_id),
                };
            };
            if peer.page_id != req.page_id {
                return RtcEvent::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    peer_id: req.peer_id,
                    code: RtcErrorCode::CrossPageDenied,
                    message: format!(
                        "page {} cannot modify WebRTC peer {} owned by page {}",
                        req.page_id, req.peer_id, peer.page_id
                    ),
                };
            }
            match transition_local_sdp(peer.signaling_state, req.sdp_type) {
                Ok(state) => state,
                Err(reason) => {
                    return RtcEvent::Error {
                        request_id: req.request_id,
                        page_id: req.page_id,
                        peer_id: req.peer_id,
                        code: RtcErrorCode::InvalidSignalingState,
                        message: reason.to_string(),
                    };
                }
            }
        };

        if let Err(err) = self.inner.rtc_executor.on_local_description(req) {
            return RtcEvent::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                peer_id: req.peer_id,
                code: err.code,
                message: err.message,
            };
        }

        let mut peers = self
            .inner
            .rtc_peers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(peer) = peers.get_mut(&req.peer_id) {
            peer.signaling_state = next_state;
        }

        RtcEvent::SignalingStateChanged {
            request_id: req.request_id,
            page_id: req.page_id,
            peer_id: req.peer_id,
            state: next_state,
        }
    }

    /// Handles [`RtcSetRemoteDescription`].
    pub fn handle_rtc_set_remote_description(&self, req: &RtcSetRemoteDescription) -> RtcEvent {
        if let Err(err) = req.validate() {
            return RtcEvent::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                peer_id: req.peer_id,
                code: RtcErrorCode::InvalidSignalingState,
                message: err.to_string(),
            };
        }

        let next_state = {
            let peers = self
                .inner
                .rtc_peers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(peer) = peers.get(&req.peer_id) else {
                return RtcEvent::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    peer_id: req.peer_id,
                    code: RtcErrorCode::UnknownPeer,
                    message: format!("WebRTC peer {} does not exist", req.peer_id),
                };
            };
            if peer.page_id != req.page_id {
                return RtcEvent::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    peer_id: req.peer_id,
                    code: RtcErrorCode::CrossPageDenied,
                    message: format!(
                        "page {} cannot modify WebRTC peer {} owned by page {}",
                        req.page_id, req.peer_id, peer.page_id
                    ),
                };
            }
            match transition_remote_sdp(peer.signaling_state, req.sdp_type) {
                Ok(state) => state,
                Err(reason) => {
                    return RtcEvent::Error {
                        request_id: req.request_id,
                        page_id: req.page_id,
                        peer_id: req.peer_id,
                        code: RtcErrorCode::InvalidSignalingState,
                        message: reason.to_string(),
                    };
                }
            }
        };

        if let Err(err) = self.inner.rtc_executor.on_remote_description(req) {
            return RtcEvent::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                peer_id: req.peer_id,
                code: err.code,
                message: err.message,
            };
        }

        let mut peers = self
            .inner
            .rtc_peers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(peer) = peers.get_mut(&req.peer_id) {
            peer.signaling_state = next_state;
            if req.sdp_type != RtcSdpType::Rollback {
                peer.has_remote_description = true;
            }
        }

        RtcEvent::SignalingStateChanged {
            request_id: req.request_id,
            page_id: req.page_id,
            peer_id: req.peer_id,
            state: next_state,
        }
    }

    /// Handles [`RtcAddIceCandidate`].
    pub fn handle_rtc_add_ice_candidate(&self, req: &RtcAddIceCandidate) -> RtcEvent {
        if let Err(err) = req.validate() {
            return RtcEvent::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                peer_id: req.peer_id,
                code: RtcErrorCode::InvalidSignalingState,
                message: err.to_string(),
            };
        }

        {
            let peers = self
                .inner
                .rtc_peers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(peer) = peers.get(&req.peer_id) else {
                return RtcEvent::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    peer_id: req.peer_id,
                    code: RtcErrorCode::UnknownPeer,
                    message: format!("WebRTC peer {} does not exist", req.peer_id),
                };
            };
            if peer.page_id != req.page_id {
                return RtcEvent::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    peer_id: req.peer_id,
                    code: RtcErrorCode::CrossPageDenied,
                    message: format!(
                        "page {} cannot add ICE candidate to WebRTC peer {} owned by page {}",
                        req.page_id, req.peer_id, peer.page_id
                    ),
                };
            }
            if !peer.has_remote_description {
                return RtcEvent::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    peer_id: req.peer_id,
                    code: RtcErrorCode::InvalidSignalingState,
                    message: "remote description must be set before adding ICE candidates"
                        .to_string(),
                };
            }
        }

        if let Err(err) = self.inner.rtc_executor.on_ice_candidate(req) {
            return RtcEvent::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                peer_id: req.peer_id,
                code: err.code,
                message: err.message,
            };
        }

        let mut peers = self
            .inner
            .rtc_peers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(peer) = peers.get_mut(&req.peer_id) {
            peer.accepted_ice_candidates = peer.accepted_ice_candidates.saturating_add(1);
            if peer.ice_connection_state == RtcIceConnectionState::New {
                peer.ice_connection_state = RtcIceConnectionState::Checking;
            }
        }

        RtcEvent::IceCandidateAccepted {
            request_id: req.request_id,
            page_id: req.page_id,
            peer_id: req.peer_id,
            end_of_candidates: req.candidate.is_empty(),
        }
    }

    /// Handles [`RtcSendDataChannel`].
    pub fn handle_rtc_send_data_channel(&self, req: &RtcSendDataChannel) -> RtcEvent {
        if let Err(err) = req.validate() {
            return RtcEvent::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                peer_id: req.peer_id,
                code: RtcErrorCode::DataChannelRejected,
                message: err.to_string(),
            };
        }

        {
            let peers = self
                .inner
                .rtc_peers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(peer) = peers.get(&req.peer_id) else {
                return RtcEvent::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    peer_id: req.peer_id,
                    code: RtcErrorCode::UnknownPeer,
                    message: format!("WebRTC peer {} does not exist", req.peer_id),
                };
            };
            if peer.page_id != req.page_id {
                return RtcEvent::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    peer_id: req.peer_id,
                    code: RtcErrorCode::CrossPageDenied,
                    message: format!(
                        "page {} cannot send DataChannel message on WebRTC peer {} owned by page {}",
                        req.page_id, req.peer_id, peer.page_id
                    ),
                };
            }
            if !peer.active_channels.contains(&req.channel_id)
                && peer.active_channels.len() >= self.inner.config.max_rtc_data_channels_per_peer
            {
                return RtcEvent::Error {
                    request_id: req.request_id,
                    page_id: req.page_id,
                    peer_id: req.peer_id,
                    code: RtcErrorCode::DataChannelRejected,
                    message: format!(
                        "WebRTC peer {} reached maximum {} DataChannels",
                        req.peer_id, self.inner.config.max_rtc_data_channels_per_peer
                    ),
                };
            }
        }

        if let Err(err) = self.inner.rtc_executor.send_data_channel(req) {
            return RtcEvent::Error {
                request_id: req.request_id,
                page_id: req.page_id,
                peer_id: req.peer_id,
                code: err.code,
                message: err.message,
            };
        }

        let mut peers = self
            .inner
            .rtc_peers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(peer) = peers.get_mut(&req.peer_id) {
            peer.active_channels.insert(req.channel_id);
            peer.sent_messages = peer.sent_messages.saturating_add(1);
        }

        let bytes = u32::try_from(req.payload.byte_len()).unwrap_or(u32::MAX);
        RtcEvent::DataChannelSent {
            request_id: req.request_id,
            page_id: req.page_id,
            peer_id: req.peer_id,
            channel_id: req.channel_id,
            bytes,
        }
    }

    // ------------------------------------------------------------------------
    // 5. Crash & Page-Close Revocation
    // ------------------------------------------------------------------------

    /// Revokes all ephemeral Phase 2 resources owned by `page_id` (page origin binding,
    /// `Gpu3d` contexts, and `WebRTC` peers) while leaving persistent origin storage intact.
    pub fn revoke_page(&self, page_id: u64) -> Phase2BrokerRevocationReport {
        self.unbind_page_origin(page_id);

        let revoked_gpu3d_contexts = {
            let mut contexts = self
                .inner
                .gpu3d_contexts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let ids: Vec<u64> = contexts
                .iter()
                .filter_map(|(&id, ctx)| (ctx.page_id == page_id).then_some(id))
                .collect();
            for &id in &ids {
                contexts.remove(&id);
            }
            ids
        };

        let revoked_rtc_peers = {
            let mut peers = self
                .inner
                .rtc_peers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let ids: Vec<u64> = peers
                .iter()
                .filter_map(|(&id, peer)| (peer.page_id == page_id).then_some(id))
                .collect();
            for &id in &ids {
                peers.remove(&id);
            }
            ids
        };

        self.inner.gpu3d_executor.revoke_page(page_id);
        self.inner.rtc_executor.revoke_page(page_id);

        debug!(
            page_id,
            gpu3d_count = revoked_gpu3d_contexts.len(),
            rtc_count = revoked_rtc_peers.len(),
            "revoked Phase 2 page resources"
        );

        Phase2BrokerRevocationReport {
            revoked_pages: vec![page_id],
            revoked_gpu3d_contexts,
            revoked_rtc_peers,
        }
    }

    /// Revokes ephemeral resources for every active page after a Process-2 engine crash.
    pub fn revoke_all_pages(&self) -> Phase2BrokerRevocationReport {
        let mut page_ids = BTreeSet::new();
        if let Ok(map) = self.inner.page_origins.read() {
            page_ids.extend(map.keys().copied());
        }
        if let Ok(contexts) = self.inner.gpu3d_contexts.lock() {
            page_ids.extend(contexts.values().map(|c| c.page_id));
        }
        if let Ok(peers) = self.inner.rtc_peers.lock() {
            page_ids.extend(peers.values().map(|p| p.page_id));
        }

        let mut combined = Phase2BrokerRevocationReport::default();
        for page_id in page_ids {
            let sub = self.revoke_page(page_id);
            combined.revoked_pages.extend(sub.revoked_pages);
            combined
                .revoked_gpu3d_contexts
                .extend(sub.revoked_gpu3d_contexts);
            combined.revoked_rtc_peers.extend(sub.revoked_rtc_peers);
        }
        combined
    }

    // ------------------------------------------------------------------------
    // Internal Persistence & Origin Isolation Helpers
    // ------------------------------------------------------------------------

    fn verify_page_origin(&self, page_id: u64, requested: &StorageOriginKey) -> Result<(), String> {
        let bound = self
            .inner
            .page_origins
            .read()
            .ok()
            .and_then(|map| map.get(&page_id).cloned());
        if let Some(bound_origin) = bound
            && &bound_origin != requested
        {
            return Err(format!(
                "cross-origin access denied: page {} is bound to '{}', requested '{}'",
                page_id,
                bound_origin.canonical_origin(),
                requested.canonical_origin()
            ));
        }
        Ok(())
    }

    fn load_or_init_partition_locked<'a>(
        &self,
        partitions: &'a mut BTreeMap<StorageOriginKey, OriginStorageSnapshot>,
        origin: &StorageOriginKey,
    ) -> Result<&'a mut OriginStorageSnapshot, Phase2BrokerError> {
        if !partitions.contains_key(origin) {
            let path = self.origin_snapshot_path(origin)?;
            let snapshot = if path.exists() {
                let bytes = fs::read(&path).map_err(|source| Phase2BrokerError::Io {
                    path: path.clone(),
                    source,
                })?;
                let decoded = decode_origin_snapshot(&bytes, self.inner.config.max_snapshot_bytes)?;
                if &decoded.origin != origin {
                    return Err(Phase2BrokerError::OriginPartitionMismatch {
                        expected: origin.canonical_origin(),
                        actual: decoded.origin.canonical_origin(),
                    });
                }
                decoded
            } else {
                OriginStorageSnapshot::empty(origin.clone())
            };
            partitions.insert(origin.clone(), snapshot);
        }

        Ok(partitions
            .get_mut(origin)
            .expect("origin partition was just ensured present"))
    }

    fn persist_partition_locked(
        &self,
        snapshot: &OriginStorageSnapshot,
    ) -> Result<(), Phase2BrokerError> {
        let final_path = self.origin_snapshot_path(&snapshot.origin)?;
        let parent = final_path
            .parent()
            .ok_or_else(|| Phase2BrokerError::InvalidDataDir {
                path: final_path.clone(),
                reason: "snapshot path has no parent directory",
            })?;
        fs::create_dir_all(parent).map_err(|source| Phase2BrokerError::Io {
            path: parent.to_path_buf(),
            source,
        })?;

        let encoded = encode_origin_snapshot(snapshot, self.inner.config.max_snapshot_bytes)?;
        let seq = self.inner.temp_counter.fetch_add(1, Ordering::Relaxed);
        let temp_path = parent.join(format!("storage.bin.tmp.{}.{seq}", std::process::id()));

        let write_res = (|| -> std::io::Result<()> {
            let mut file = fs::File::create(&temp_path)?;
            file.write_all(&encoded)?;
            file.sync_all()?;
            fs::rename(&temp_path, &final_path)?;
            Ok(())
        })();

        if let Err(source) = write_res {
            let _ = fs::remove_file(&temp_path);
            return Err(Phase2BrokerError::Io {
                path: final_path,
                source,
            });
        }
        Ok(())
    }

    fn restore_persisted_sw_registrations(&self) -> Result<(), Phase2BrokerError> {
        let entries = match fs::read_dir(&self.inner.origins_root) {
            Ok(iter) => iter,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(source) => {
                return Err(Phase2BrokerError::Io {
                    path: self.inner.origins_root.clone(),
                    source,
                });
            }
        };

        let mut max_id = 0u64;
        let mut by_id = self
            .inner
            .sw_by_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scope_index = self
            .inner
            .sw_scope_index
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        for entry_res in entries {
            let entry = entry_res.map_err(|source| Phase2BrokerError::Io {
                path: self.inner.origins_root.clone(),
                source,
            })?;
            let snapshot_path = entry.path().join("storage.bin");
            if !snapshot_path.is_file() {
                continue;
            }
            let bytes = fs::read(&snapshot_path).map_err(|source| Phase2BrokerError::Io {
                path: snapshot_path.clone(),
                source,
            })?;
            let snapshot = decode_origin_snapshot(&bytes, self.inner.config.max_snapshot_bytes)?;
            for reg in snapshot.sw_registrations.values() {
                max_id = max_id.max(reg.registration_id);
                scope_index.insert((reg.origin.clone(), reg.scope.clone()), reg.registration_id);
                by_id.insert(
                    reg.registration_id,
                    SwRegistrationRuntime {
                        record: reg.clone(),
                        next_message_seq: 1,
                        inbox: VecDeque::new(),
                    },
                );
            }
        }

        self.inner
            .next_sw_reg_id
            .store(max_id.saturating_add(1), Ordering::Relaxed);
        Ok(())
    }
}

fn check_idb_put_preconditions(
    snapshot: &OriginStorageSnapshot,
    req: &IdbPutRecord,
    max_records_per_store: usize,
    max_idb_bytes_per_origin: usize,
) -> Result<Option<Vec<u8>>, Box<IdbReply>> {
    let current_idb_bytes = compute_idb_bytes(snapshot);
    let Some(db) = snapshot.idb_databases.get(&req.db_name) else {
        return Err(Box::new(IdbReply::Error {
            request_id: req.request_id,
            page_id: req.page_id,
            code: StorageErrorCode::DatabaseNotFound,
            message: format!("IndexedDB database '{}' not found", req.db_name),
        }));
    };
    let Some(store) = db.stores.get(&req.store_name) else {
        return Err(Box::new(IdbReply::Error {
            request_id: req.request_id,
            page_id: req.page_id,
            code: StorageErrorCode::StoreNotFound,
            message: format!(
                "object store '{}' not found in database '{}'",
                req.store_name, req.db_name
            ),
        }));
    };
    let existing_val = store.get(&req.key).cloned();
    if existing_val.is_some() && !req.overwrite {
        return Err(Box::new(IdbReply::Error {
            request_id: req.request_id,
            page_id: req.page_id,
            code: StorageErrorCode::ConstraintExists,
            message: "record key already exists and overwrite is false".to_string(),
        }));
    }
    if existing_val.is_none() && store.len() >= max_records_per_store {
        return Err(Box::new(IdbReply::Error {
            request_id: req.request_id,
            page_id: req.page_id,
            code: StorageErrorCode::QuotaExceeded,
            message: format!(
                "object store '{}' exceeded maximum {max_records_per_store} records",
                req.store_name
            ),
        }));
    }
    let old_entry_bytes = existing_val
        .as_ref()
        .map_or(0, |v| req.key.len().saturating_add(v.len()));
    let new_entry_bytes = req.key.len().saturating_add(req.value.len());
    let projected_bytes = current_idb_bytes
        .saturating_sub(old_entry_bytes)
        .saturating_add(new_entry_bytes);
    if projected_bytes > max_idb_bytes_per_origin {
        return Err(Box::new(IdbReply::Error {
            request_id: req.request_id,
            page_id: req.page_id,
            code: StorageErrorCode::QuotaExceeded,
            message: format!("origin IndexedDB quota {max_idb_bytes_per_origin} bytes exceeded"),
        }));
    }
    Ok(existing_val)
}

fn validate_presented_frame(presented: &Gpu3dPresentedFrame) -> Result<(), String> {
    if presented.width == 0
        || presented.height == 0
        || presented.width > MAX_GPU3D_DIMENSION
        || presented.height > MAX_GPU3D_DIMENSION
    {
        return Err(format!(
            "Gpu3d backend returned invalid presented dimensions {}x{}",
            presented.width, presented.height
        ));
    }
    if !presented.rgba8.is_empty() {
        let expected = (presented.width as usize)
            .saturating_mul(presented.height as usize)
            .saturating_mul(4);
        if presented.rgba8.len() > MAX_GPU3D_PRESENT_RGBA_BYTES || presented.rgba8.len() != expected
        {
            return Err(format!(
                "Gpu3d backend returned invalid RGBA8 buffer length {} (expected {expected})",
                presented.rgba8.len(),
            ));
        }
    }
    Ok(())
}

fn validate_data_dir(path: &Path) -> Result<(), Phase2BrokerError> {
    if path.as_os_str().is_empty() {
        return Err(Phase2BrokerError::InvalidDataDir {
            path: path.to_path_buf(),
            reason: "data_dir must not be empty",
        });
    }
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(Phase2BrokerError::InvalidDataDir {
            path: path.to_path_buf(),
            reason: "data_dir must not contain '..' parent traversal components",
        });
    }
    Ok(())
}

fn restore_db_entry(
    snapshot: &mut OriginStorageSnapshot,
    db_name: &str,
    previous: Option<PersistedIdbDatabase>,
) {
    match previous {
        Some(prev) => {
            snapshot.idb_databases.insert(db_name.to_string(), prev);
        }
        None => {
            snapshot.idb_databases.remove(db_name);
        }
    }
}

fn compute_local_storage_bytes(snapshot: &OriginStorageSnapshot) -> usize {
    snapshot.local_storage.iter().fold(0usize, |acc, (k, v)| {
        acc.saturating_add(k.len()).saturating_add(v.len())
    })
}

fn compute_idb_bytes(snapshot: &OriginStorageSnapshot) -> usize {
    snapshot
        .idb_databases
        .values()
        .flat_map(|db| db.stores.values())
        .flat_map(|store| store.iter())
        .fold(0usize, |acc, (k, v)| {
            acc.saturating_add(k.len()).saturating_add(v.len())
        })
}

fn idb_validation_error(request_id: u64, page_id: u64, err: &Phase2ValidationError) -> IdbReply {
    let code = match err {
        Phase2ValidationError::InvalidOrigin { .. } => StorageErrorCode::InvalidOrigin,
        _ => StorageErrorCode::InvalidRequest,
    };
    IdbReply::Error {
        request_id,
        page_id,
        code,
        message: err.to_string(),
    }
}

fn sw_validation_error(request_id: u64, page_id: u64, err: &Phase2ValidationError) -> SwReply {
    let code = match err {
        Phase2ValidationError::InvalidOrigin { .. } => SwErrorCode::CrossOriginDenied,
        Phase2ValidationError::InvalidFormat { reason, .. }
            if reason.contains("does not match declared origin") =>
        {
            SwErrorCode::CrossOriginDenied
        }
        _ => SwErrorCode::InvalidRequest,
    };
    SwReply::Error {
        request_id,
        page_id,
        code,
        message: err.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use monel_ipc::phase2::{
        Gpu3dCommand, MAX_RTC_SDP_BYTES, MAX_STORAGE_VALUE_BYTES, RtcDataChannelPayload,
        RtcIceServerConfig, SwUpdateViaCache,
    };
    use tempfile::TempDir;

    use super::*;

    fn origin_a() -> StorageOriginKey {
        StorageOriginKey::new("https", "alpha.example", 443).expect("origin a")
    }

    fn origin_b() -> StorageOriginKey {
        StorageOriginKey::new("https", "beta.example", 443).expect("origin b")
    }

    fn valid_sdp() -> String {
        "v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n".to_string()
    }

    #[derive(Debug, Default)]
    struct MockGpu3dExecutor {
        contexts: Mutex<BTreeMap<u64, (u64, u32, u32)>>,
        revoked_calls: AtomicUsize,
    }

    impl Gpu3dExecutor for MockGpu3dExecutor {
        fn create_context(&self, req: &Gpu3dCreateContext) -> Result<(), Gpu3dExecutorError> {
            self.contexts
                .lock()
                .expect("lock")
                .insert(req.context_id, (req.page_id, req.width, req.height));
            Ok(())
        }

        fn destroy_context(
            &self,
            _page_id: u64,
            context_id: u64,
        ) -> Result<(), Gpu3dExecutorError> {
            self.contexts.lock().expect("lock").remove(&context_id);
            Ok(())
        }

        fn submit_commands(&self, req: &Gpu3dSubmitCommands) -> Result<u32, Gpu3dExecutorError> {
            Ok(u32::try_from(req.commands.len()).unwrap_or(u32::MAX))
        }

        fn present_frame(
            &self,
            req: &Gpu3dPresentFrame,
        ) -> Result<Gpu3dPresentedFrame, Gpu3dExecutorError> {
            let guard = self.contexts.lock().expect("lock");
            let &(_, width, height) = guard.get(&req.context_id).ok_or_else(|| {
                Gpu3dExecutorError::new(Gpu3dErrorCode::UnknownContext, "missing mock context")
            })?;
            Ok(Gpu3dPresentedFrame {
                width,
                height,
                rgba8: vec![255u8; (width as usize) * (height as usize) * 4],
            })
        }

        fn revoke_page(&self, page_id: u64) {
            self.revoked_calls.fetch_add(1, Ordering::Relaxed);
            self.contexts
                .lock()
                .expect("lock")
                .retain(|_, (owner, _, _)| *owner != page_id);
        }
    }

    #[derive(Debug, Default)]
    struct RecordingRtcExecutor {
        revoked_pages: Mutex<Vec<u64>>,
    }

    impl RtcPeerExecutor for RecordingRtcExecutor {
        fn create_peer(&self, _req: &RtcCreatePeer) -> Result<(), RtcExecutorError> {
            Ok(())
        }
        fn close_peer(&self, _page_id: u64, _peer_id: u64) -> Result<(), RtcExecutorError> {
            Ok(())
        }
        fn on_local_description(
            &self,
            _req: &RtcSetLocalDescription,
        ) -> Result<(), RtcExecutorError> {
            Ok(())
        }
        fn on_remote_description(
            &self,
            _req: &RtcSetRemoteDescription,
        ) -> Result<(), RtcExecutorError> {
            Ok(())
        }
        fn on_ice_candidate(&self, _req: &RtcAddIceCandidate) -> Result<(), RtcExecutorError> {
            Ok(())
        }
        fn send_data_channel(&self, _req: &RtcSendDataChannel) -> Result<(), RtcExecutorError> {
            Ok(())
        }
        fn revoke_page(&self, page_id: u64) {
            self.revoked_pages.lock().expect("lock").push(page_id);
        }
    }

    #[test]
    fn disk_backed_idb_and_local_storage_persist_across_restarts() {
        let dir = TempDir::new().expect("temp dir");
        let broker = Phase2Broker::new(Phase2BrokerConfig::new(dir.path())).expect("broker");

        assert!(matches!(
            broker.handle_idb_open_db(&IdbOpenDb {
                request_id: 1,
                page_id: 10,
                origin: origin_a(),
                db_name: "appdb".into(),
                version: 1,
                object_stores: vec!["kv".into()],
            }),
            IdbReply::Opened { version: 1, .. }
        ));
        assert!(matches!(
            broker.handle_idb_put_record(&IdbPutRecord {
                request_id: 2,
                page_id: 10,
                origin: origin_a(),
                db_name: "appdb".into(),
                store_name: "kv".into(),
                key: b"user:1".to_vec(),
                value: b"alice".to_vec(),
                overwrite: false,
            }),
            IdbReply::PutOk { created: true, .. }
        ));
        assert!(matches!(
            broker.handle_local_storage(&LocalStorageRequest::Set {
                request_id: 4,
                page_id: 10,
                origin: origin_a(),
                key: "theme".into(),
                value: "dark".into(),
            }),
            LocalStorageReply::Updated { .. }
        ));

        // Drop and reload a fresh broker from the same data_dir.
        drop(broker);
        let reloaded = Phase2Broker::new(Phase2BrokerConfig::new(dir.path())).expect("reloaded");

        assert_eq!(
            reloaded.handle_idb_get_record(&IdbGetRecord {
                request_id: 7,
                page_id: 11,
                origin: origin_a(),
                db_name: "appdb".into(),
                store_name: "kv".into(),
                key: b"user:1".to_vec(),
            }),
            IdbReply::Record {
                request_id: 7,
                page_id: 11,
                found: true,
                value: b"alice".to_vec(),
            }
        );
        assert_eq!(
            reloaded.handle_local_storage(&LocalStorageRequest::Get {
                request_id: 8,
                page_id: 11,
                origin: origin_a(),
                key: "theme".into(),
            }),
            LocalStorageReply::Value {
                request_id: 8,
                page_id: 11,
                found: true,
                value: "dark".into(),
            }
        );
        assert_eq!(
            reloaded.handle_idb_list_keys(&IdbListKeys {
                request_id: 9,
                page_id: 11,
                origin: origin_a(),
                db_name: "appdb".into(),
                store_name: "kv".into(),
                prefix: Some(b"user:".to_vec()),
                limit: 10,
            }),
            IdbReply::Keys {
                request_id: 9,
                page_id: 11,
                keys: vec![b"user:1".to_vec()],
                truncated: false,
            }
        );
    }

    #[test]
    fn idb_constraints_version_downgrade_delete_and_clear() {
        let dir = TempDir::new().expect("temp dir");
        let broker = Phase2Broker::new(Phase2BrokerConfig::new(dir.path())).expect("broker");

        assert!(matches!(
            broker.handle_idb_open_db(&IdbOpenDb {
                request_id: 1,
                page_id: 10,
                origin: origin_a(),
                db_name: "appdb".into(),
                version: 2,
                object_stores: vec!["kv".into(), "logs".into()],
            }),
            IdbReply::Opened { version: 2, .. }
        ));
        assert!(matches!(
            broker.handle_idb_open_db(&IdbOpenDb {
                request_id: 2,
                page_id: 10,
                origin: origin_a(),
                db_name: "appdb".into(),
                version: 1,
                object_stores: vec![],
            }),
            IdbReply::Error {
                code: StorageErrorCode::VersionDowngrade,
                ..
            }
        ));
        assert!(matches!(
            broker.handle_idb_put_record(&IdbPutRecord {
                request_id: 3,
                page_id: 10,
                origin: origin_a(),
                db_name: "appdb".into(),
                store_name: "kv".into(),
                key: b"k1".to_vec(),
                value: b"v1".to_vec(),
                overwrite: false,
            }),
            IdbReply::PutOk { created: true, .. }
        ));
        assert!(matches!(
            broker.handle_idb_put_record(&IdbPutRecord {
                request_id: 4,
                page_id: 10,
                origin: origin_a(),
                db_name: "appdb".into(),
                store_name: "kv".into(),
                key: b"k1".to_vec(),
                value: b"v2".to_vec(),
                overwrite: false,
            }),
            IdbReply::Error {
                code: StorageErrorCode::ConstraintExists,
                ..
            }
        ));
        assert_eq!(
            broker.handle_idb_delete_record(&IdbDeleteRecord {
                request_id: 5,
                page_id: 10,
                origin: origin_a(),
                db_name: "appdb".into(),
                store_name: "kv".into(),
                key: b"k1".to_vec(),
            }),
            IdbReply::Deleted {
                request_id: 5,
                page_id: 10,
                existed: true,
            }
        );
        assert_eq!(
            broker.handle_idb_clear_store(&IdbClearStore {
                request_id: 6,
                page_id: 10,
                origin: origin_a(),
                db_name: "appdb".into(),
                store_name: "kv".into(),
            }),
            IdbReply::Cleared {
                request_id: 6,
                page_id: 10,
                removed_count: 0,
            }
        );
    }

    #[test]
    fn cross_origin_isolation_and_path_traversal_rejection() {
        let dir = TempDir::new().expect("temp dir");
        // Reject parent traversal in data_dir itself.
        let bad_dir_err = Phase2Broker::new(Phase2BrokerConfig::new(dir.path().join("../escape")));
        assert!(bad_dir_err.is_err());

        let broker = Phase2Broker::new(Phase2BrokerConfig::new(dir.path())).expect("broker");
        broker.bind_page_origin(1, origin_a()).expect("bind page 1");
        broker.bind_page_origin(2, origin_b()).expect("bind page 2");

        // Page 1 writes to origin A.
        let set_a = broker.handle_local_storage(&LocalStorageRequest::Set {
            request_id: 1,
            page_id: 1,
            origin: origin_a(),
            key: "secret".into(),
            value: "alpha-only".into(),
        });
        assert!(matches!(set_a, LocalStorageReply::Updated { .. }));

        // Page 2 (bound to origin B) cannot read origin A.
        let cross_read = broker.handle_local_storage(&LocalStorageRequest::Get {
            request_id: 2,
            page_id: 2,
            origin: origin_a(),
            key: "secret".into(),
        });
        assert!(matches!(
            cross_read,
            LocalStorageReply::Error {
                code: StorageErrorCode::CrossOriginDenied,
                ..
            }
        ));

        // Origin B's own partition does not see origin A's data.
        let own_read_b = broker.handle_local_storage(&LocalStorageRequest::Get {
            request_id: 3,
            page_id: 2,
            origin: origin_b(),
            key: "secret".into(),
        });
        assert_eq!(
            own_read_b,
            LocalStorageReply::Value {
                request_id: 3,
                page_id: 2,
                found: false,
                value: String::new(),
            }
        );

        // Path-traversal origin rejected cleanly without touching filesystem.
        let traversal = broker.handle_idb_open_db(&IdbOpenDb {
            request_id: 4,
            page_id: 99,
            origin: StorageOriginKey {
                scheme: "https".into(),
                host: "../../etc".into(),
                port: 443,
            },
            db_name: "evil".into(),
            version: 1,
            object_stores: vec![],
        });
        assert!(matches!(
            traversal,
            IdbReply::Error {
                code: StorageErrorCode::InvalidOrigin,
                ..
            }
        ));

        // Oversized IDB value rejected cleanly.
        let oversized = broker.handle_idb_put_record(&IdbPutRecord {
            request_id: 5,
            page_id: 1,
            origin: origin_a(),
            db_name: "db".into(),
            store_name: "s".into(),
            key: b"k".to_vec(),
            value: vec![0u8; MAX_STORAGE_VALUE_BYTES + 1],
            overwrite: true,
        });
        assert!(matches!(
            oversized,
            IdbReply::Error {
                code: StorageErrorCode::InvalidRequest,
                ..
            }
        ));
    }

    #[test]
    fn service_worker_lifecycle_isolation_and_zenwave_fallback() {
        let dir = TempDir::new().expect("temp dir");
        let broker = Phase2Broker::new(Phase2BrokerConfig::new(dir.path())).expect("broker");

        let SwReply::Registered { registration, .. } = broker.handle_sw_register(&SwRegister {
            request_id: 1,
            page_id: 1,
            origin: origin_a(),
            scope: "https://alpha.example/app/".into(),
            script_url: "https://alpha.example/app/sw.js".into(),
            update_via_cache: SwUpdateViaCache::Imports,
        }) else {
            panic!("expected Registered reply");
        };
        let reg_id = registration.registration_id;
        assert_eq!(registration.state, SwLifecycleState::Activated);

        // Origin B cannot postMessage on Origin A's registration.
        assert!(matches!(
            broker.handle_sw_post_message(&SwPostMessage {
                request_id: 3,
                page_id: 2,
                origin: origin_b(),
                registration_id: reg_id,
                payload: b"hijack".to_vec(),
            }),
            SwReply::Error {
                code: SwErrorCode::CrossOriginDenied,
                ..
            }
        ));

        // Same-origin postMessage queues deterministically.
        assert_eq!(
            broker.handle_sw_post_message(&SwPostMessage {
                request_id: 4,
                page_id: 1,
                origin: origin_a(),
                registration_id: reg_id,
                payload: b"ping".to_vec(),
            }),
            SwReply::MessageQueued {
                request_id: 4,
                page_id: 1,
                registration_id: reg_id,
                delivered_sequence: 1,
            }
        );
        assert_eq!(broker.drain_sw_messages(reg_id)[0].payload, b"ping");

        // Fetch intercept defaults to FallbackToZenwaveNetwork.
        assert_eq!(
            broker.handle_sw_fetch_intercept(&SwFetchIntercept {
                request_id: 5,
                page_id: 1,
                origin: origin_a(),
                registration_id: reg_id,
                fetch_id: 42,
                method: "GET".into(),
                url: "https://alpha.example/app/data.json".into(),
                headers: vec![("accept".into(), "application/json".into())],
                body: Vec::new(),
            }),
            SwReply::FetchResult {
                request_id: 5,
                page_id: 1,
                fetch_id: 42,
                disposition: SwFetchDisposition::FallbackToZenwaveNetwork,
            }
        );

        // Persisted registration survives restart and unregisters cleanly.
        drop(broker);
        let reloaded = Phase2Broker::new(Phase2BrokerConfig::new(dir.path())).expect("reload");
        assert!(matches!(
            reloaded.handle_sw_lookup(&SwLookup {
                request_id: 6,
                page_id: 1,
                origin: origin_a(),
                document_url: "https://alpha.example/app/index.html".into(),
            }),
            SwReply::LookupResult {
                registration: Some(ref r),
                ..
            } if r.registration_id == reg_id
        ));
        assert_eq!(
            reloaded.handle_sw_unregister(&SwUnregister {
                request_id: 7,
                page_id: 1,
                origin: origin_a(),
                scope: "https://alpha.example/app/".into(),
            }),
            SwReply::Unregistered {
                request_id: 7,
                page_id: 1,
                removed: true,
            }
        );
    }

    #[test]
    fn gpu3d_isolation_counters_and_page_revocation() {
        let dir = TempDir::new().expect("temp dir");
        let mock_gpu = Arc::new(MockGpu3dExecutor::default());
        let broker = Phase2Broker::with_executors(
            Phase2BrokerConfig::new(dir.path()),
            Arc::clone(&mock_gpu) as Arc<dyn Gpu3dExecutor>,
            Arc::new(ZenwaveFallbackSwInterceptor),
            Arc::new(StateOnlyRtcPeerExecutor),
        )
        .expect("broker");

        assert!(matches!(
            broker.handle_gpu3d_create_context(&Gpu3dCreateContext {
                request_id: 1,
                page_id: 10,
                context_id: 500,
                api: Gpu3dApiKind::WebGpu,
                width: 4,
                height: 4,
                alpha: true,
                depth: false,
                stencil: false,
                antialias: false,
            }),
            Gpu3dReply::ContextCreated { .. }
        ));
        assert!(matches!(
            broker.handle_gpu3d_submit_commands(&Gpu3dSubmitCommands {
                request_id: 2,
                page_id: 10,
                context_id: 500,
                submission_id: 1,
                commands: vec![Gpu3dCommand::CreateBuffer {
                    buffer_id: 1,
                    size: 64,
                    usage_bits: 0x0080,
                    label: "verts".into(),
                }],
            }),
            Gpu3dReply::CommandsSubmitted {
                executed_commands: 1,
                ..
            }
        ));
        // Stale submission_id and cross-page present both fail.
        assert!(matches!(
            broker.handle_gpu3d_submit_commands(&Gpu3dSubmitCommands {
                request_id: 3,
                page_id: 10,
                context_id: 500,
                submission_id: 1,
                commands: vec![Gpu3dCommand::DestroyBuffer { buffer_id: 1 }],
            }),
            Gpu3dReply::Error {
                code: Gpu3dErrorCode::StaleCounter,
                ..
            }
        ));
        assert!(matches!(
            broker.handle_gpu3d_present_frame(&Gpu3dPresentFrame {
                request_id: 4,
                page_id: 20,
                context_id: 500,
                frame_generation: 1,
                target_image_id: 1,
            }),
            Gpu3dReply::Error {
                code: Gpu3dErrorCode::CrossPageDenied,
                ..
            }
        ));
        assert!(matches!(
            broker.handle_gpu3d_present_frame(&Gpu3dPresentFrame {
                request_id: 5,
                page_id: 10,
                context_id: 500,
                frame_generation: 1,
                target_image_id: 77,
            }),
            Gpu3dReply::FramePresented {
                width: 4,
                height: 4,
                ref rgba8,
                ..
            } if rgba8.len() == 64
        ));

        let report = broker.revoke_page(10);
        assert_eq!(report.revoked_gpu3d_contexts, vec![500]);
        assert_eq!(broker.active_gpu3d_context_count(), 0);
        assert_eq!(mock_gpu.revoked_calls.load(Ordering::Relaxed), 1);
        assert!(matches!(
            broker.handle_gpu3d_destroy_context(&Gpu3dDestroyContext {
                request_id: 6,
                page_id: 10,
                context_id: 500,
            }),
            Gpu3dReply::Error {
                code: Gpu3dErrorCode::UnknownContext,
                ..
            }
        ));
    }

    #[test]
    fn webrtc_negative_validation_and_signaling_transitions() {
        let dir = TempDir::new().expect("temp dir");
        let broker = Phase2Broker::new(Phase2BrokerConfig::new(dir.path())).expect("broker");

        assert!(matches!(
            broker.handle_rtc_create_peer(&RtcCreatePeer {
                request_id: 10,
                page_id: 10,
                peer_id: 900,
                origin: origin_a(),
                ice_servers: vec![RtcIceServerConfig {
                    urls: vec!["stun:stun.example.org:3478".into()],
                    username: None,
                    credential: None,
                }],
                ice_transport_policy: RtcIceTransportPolicy::All,
            }),
            RtcEvent::PeerCreated { .. }
        ));
        // Premature ICE candidate & oversized SDP fail.
        assert!(matches!(
            broker.handle_rtc_add_ice_candidate(&RtcAddIceCandidate {
                request_id: 11,
                page_id: 10,
                peer_id: 900,
                candidate: "candidate:1 1 udp 2122260223 192.0.2.1 54400 typ host".into(),
                sdp_mid: Some("0".into()),
                sdp_mline_index: Some(0),
            }),
            RtcEvent::Error {
                code: RtcErrorCode::InvalidSignalingState,
                ..
            }
        ));
        assert!(matches!(
            broker.handle_rtc_set_local_description(&RtcSetLocalDescription {
                request_id: 12,
                page_id: 10,
                peer_id: 900,
                sdp_type: RtcSdpType::Offer,
                sdp: format!("v=0\r\na={}", "z".repeat(MAX_RTC_SDP_BYTES)),
            }),
            RtcEvent::Error { .. }
        ));
        assert_eq!(
            broker.handle_rtc_set_local_description(&RtcSetLocalDescription {
                request_id: 13,
                page_id: 10,
                peer_id: 900,
                sdp_type: RtcSdpType::Offer,
                sdp: valid_sdp(),
            }),
            RtcEvent::SignalingStateChanged {
                request_id: 13,
                page_id: 10,
                peer_id: 900,
                state: RtcSignalingState::HaveLocalOffer,
            }
        );
        assert_eq!(
            broker.handle_rtc_set_remote_description(&RtcSetRemoteDescription {
                request_id: 14,
                page_id: 10,
                peer_id: 900,
                sdp_type: RtcSdpType::Answer,
                sdp: valid_sdp(),
            }),
            RtcEvent::SignalingStateChanged {
                request_id: 14,
                page_id: 10,
                peer_id: 900,
                state: RtcSignalingState::Stable,
            }
        );
    }

    #[test]
    fn webrtc_ice_datachannel_isolation_and_crash_revocation() {
        let dir = TempDir::new().expect("temp dir");
        let mock_rtc = Arc::new(RecordingRtcExecutor::default());
        let broker = Phase2Broker::with_executors(
            Phase2BrokerConfig::new(dir.path()),
            Arc::new(UnconfiguredGpu3dExecutor),
            Arc::new(ZenwaveFallbackSwInterceptor),
            Arc::clone(&mock_rtc) as Arc<dyn RtcPeerExecutor>,
        )
        .expect("broker");

        assert!(matches!(
            broker.handle_rtc_create_peer(&RtcCreatePeer {
                request_id: 1,
                page_id: 10,
                peer_id: 900,
                origin: origin_a(),
                ice_servers: vec![],
                ice_transport_policy: RtcIceTransportPolicy::All,
            }),
            RtcEvent::PeerCreated { .. }
        ));
        assert!(matches!(
            broker.handle_rtc_set_remote_description(&RtcSetRemoteDescription {
                request_id: 2,
                page_id: 10,
                peer_id: 900,
                sdp_type: RtcSdpType::Offer,
                sdp: valid_sdp(),
            }),
            RtcEvent::SignalingStateChanged {
                state: RtcSignalingState::HaveRemoteOffer,
                ..
            }
        ));
        assert!(matches!(
            broker.handle_rtc_add_ice_candidate(&RtcAddIceCandidate {
                request_id: 3,
                page_id: 10,
                peer_id: 900,
                candidate: "candidate:1 1 udp 2122260223 192.0.2.1 54400 typ host".into(),
                sdp_mid: Some("0".into()),
                sdp_mline_index: Some(0),
            }),
            RtcEvent::IceCandidateAccepted {
                end_of_candidates: false,
                ..
            }
        ));
        assert_eq!(
            broker.handle_rtc_send_data_channel(&RtcSendDataChannel {
                request_id: 4,
                page_id: 10,
                peer_id: 900,
                channel_id: 0,
                label: "chat".into(),
                ordered: true,
                payload: RtcDataChannelPayload::Text("hello".into()),
            }),
            RtcEvent::DataChannelSent {
                request_id: 4,
                page_id: 10,
                peer_id: 900,
                channel_id: 0,
                bytes: 5,
            }
        );
        assert!(matches!(
            broker.handle_rtc_close_peer(&RtcClosePeer {
                request_id: 5,
                page_id: 20,
                peer_id: 900,
            }),
            RtcEvent::Error {
                code: RtcErrorCode::CrossPageDenied,
                ..
            }
        ));

        let report = broker.revoke_page(10);
        assert_eq!(report.revoked_rtc_peers, vec![900]);
        assert_eq!(broker.active_rtc_peer_count(), 0);
        assert_eq!(*mock_rtc.revoked_pages.lock().expect("lock"), vec![10]);
    }

    #[test]
    fn default_unconfigured_gpu3d_executor_fails_fast() {
        let dir = TempDir::new().expect("temp dir");
        let broker = Phase2Broker::new(Phase2BrokerConfig::new(dir.path())).expect("broker");
        let reply = broker.handle_gpu3d_create_context(&Gpu3dCreateContext {
            request_id: 1,
            page_id: 1,
            context_id: 1,
            api: Gpu3dApiKind::WebGl2,
            width: 64,
            height: 64,
            alpha: true,
            depth: true,
            stencil: false,
            antialias: false,
        });
        assert!(matches!(
            reply,
            Gpu3dReply::Error {
                code: Gpu3dErrorCode::BackendUnavailable,
                ..
            }
        ));
    }
}
