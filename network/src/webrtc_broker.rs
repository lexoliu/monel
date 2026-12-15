//! Pure memory-safe Process-1 WebRTC signaling, ICE policy, and `DataChannel`
//! broker.
//!
//! Sandboxed `MonelWebCore` (Process 2) runs under `heel::DenyAll` with no
//! direct socket, DNS, or media-device authority. All SDP validation, ICE
//! candidate policy filtering (SSRF and private-range controls), peer-connection
//! lifecycle, and `DataChannel` state machines are enforced here in Process 1.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    fmt::{self, Display, Formatter},
    net::{IpAddr, Ipv4Addr, Ipv6Addr},
    num::NonZeroU64,
};

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::mpsc;

/// Hard upper bound on serialized SDP text size (256 KiB).
pub const MAX_SDP_BYTES: usize = 256 * 1024;

/// Maximum number of lines permitted in a single SDP description.
pub const MAX_SDP_LINES: usize = 4096;

/// Maximum byte length of a single SDP line.
pub const MAX_SDP_LINE_BYTES: usize = 8192;

/// Maximum number of `m=` media sections permitted in a single SDP description.
pub const MAX_SDP_MEDIA_SECTIONS: usize = 64;

/// Hard upper bound on a single ICE candidate attribute string (4 KiB).
pub const MAX_ICE_CANDIDATE_BYTES: usize = 4096;

/// Maximum number of ICE servers configured on one peer connection.
pub const MAX_ICE_SERVERS_PER_PEER: usize = 16;

/// Maximum number of URLs permitted on a single ICE server entry.
pub const MAX_ICE_URLS_PER_SERVER: usize = 8;

/// Maximum number of concurrent peer connections permitted per page.
pub const MAX_PEERS_PER_PAGE: usize = 64;

/// Maximum total concurrent peer connections across all pages in one broker.
pub const MAX_TOTAL_PEERS: usize = 1024;

/// Maximum number of buffered remote/local ICE candidates per peer connection.
pub const MAX_BUFFERED_CANDIDATES_PER_PEER: usize = 256;

/// Maximum number of concurrent `DataChannel`s per peer connection.
pub const MAX_DATA_CHANNELS_PER_PEER: usize = 256;

/// Maximum UTF-8 byte length of a `DataChannel` label.
pub const MAX_DATA_CHANNEL_LABEL_BYTES: usize = 1024;

/// Maximum UTF-8 byte length of a `DataChannel` subprotocol string.
pub const MAX_DATA_CHANNEL_PROTOCOL_BYTES: usize = 1024;

/// Default maximum payload size per `DataChannel` message (256 KiB).
pub const DEFAULT_MAX_DATA_CHANNEL_MESSAGE_BYTES: usize = 256 * 1024;

/// Absolute upper bound on `DataChannel` max-message-size configuration (1 MiB).
pub const HARD_MAX_DATA_CHANNEL_MESSAGE_BYTES: usize = 1024 * 1024;

/// Default bounded capacity for per-peer and per-channel async event queues.
pub const DEFAULT_EVENT_QUEUE_CAPACITY: usize = 256;

const MIN_ICE_UFRAG_LEN: usize = 4;
const MIN_ICE_PWD_LEN: usize = 22;
const MAX_ICE_FOUNDATION_LEN: usize = 32;
const RESERVED_SCTP_STREAM_ID: u16 = 65_535;

/// Non-zero Process-1 peer connection identifier scoped to an owning page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PeerConnectionId(NonZeroU64);

impl PeerConnectionId {
    /// Wraps a non-zero peer connection identifier.
    pub const fn new(id: NonZeroU64) -> Self {
        Self(id)
    }

    /// Converts a raw integer into a [`PeerConnectionId`], rejecting zero.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError::InvalidIdentifier`] when `raw` is `0`.
    pub fn from_raw(raw: u64) -> Result<Self, WebRtcError> {
        NonZeroU64::new(raw)
            .map(Self)
            .ok_or(WebRtcError::InvalidIdentifier {
                kind: "peer_connection_id",
            })
    }

    /// Returns the underlying non-zero integer.
    pub const fn get(self) -> NonZeroU64 {
        self.0
    }

    /// Returns the underlying integer as `u64`.
    pub const fn as_u64(self) -> u64 {
        self.0.get()
    }
}

impl Display for PeerConnectionId {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Non-zero Process-1 `DataChannel` identifier scoped to a peer connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DataChannelId(NonZeroU64);

impl DataChannelId {
    /// Wraps a non-zero `DataChannel` identifier.
    pub const fn new(id: NonZeroU64) -> Self {
        Self(id)
    }

    /// Converts a raw integer into a [`DataChannelId`], rejecting zero.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError::InvalidIdentifier`] when `raw` is `0`.
    pub fn from_raw(raw: u64) -> Result<Self, WebRtcError> {
        NonZeroU64::new(raw)
            .map(Self)
            .ok_or(WebRtcError::InvalidIdentifier {
                kind: "data_channel_id",
            })
    }

    /// Returns the underlying non-zero integer.
    pub const fn get(self) -> NonZeroU64 {
        self.0
    }

    /// Returns the underlying integer as `u64`.
    pub const fn as_u64(self) -> u64 {
        self.0.get()
    }
}

impl Display for DataChannelId {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Errors produced by WebRTC signaling validation, ICE policy, or `DataChannel`
/// state transitions.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum WebRtcError {
    /// Zero or reserved identifier supplied by the caller or IPC peer.
    #[error("invalid {kind}: zero is reserved")]
    InvalidIdentifier {
        /// Identifier field name.
        kind: &'static str,
    },
    /// Unknown peer connection identifier.
    #[error("unknown peer connection {0}")]
    UnknownPeer(PeerConnectionId),
    /// Caller attempted to operate on a peer connection owned by another page.
    #[error("peer connection {peer_id} does not belong to page {caller_page_id}")]
    CrossPageAccessDenied {
        /// Page attempting the operation.
        caller_page_id: u64,
        /// Target peer connection identifier.
        peer_id: PeerConnectionId,
    },
    /// Page or global peer connection limit was reached.
    #[error("peer connection capacity exceeded (max {limit})")]
    PeerCapacityExceeded {
        /// Configured capacity limit.
        limit: usize,
    },
    /// Too many ICE servers or URLs were configured on a peer connection.
    #[error("ICE server configuration limit exceeded: {reason}")]
    InvalidConfiguration {
        /// Validation failure detail.
        reason: String,
    },
    /// SDP exceeded byte/line/section limits or violated RFC 4566/8866 grammar.
    #[error("invalid SDP ({sdp_type:?}): {reason}")]
    InvalidSdp {
        /// Declared SDP type.
        sdp_type: SdpType,
        /// Specific syntax or security invariant violated.
        reason: String,
    },
    /// Signaling operation is illegal in the peer connection's current state.
    #[error("invalid signaling transition from {current:?} for {sdp_type:?} ({is_local})")]
    InvalidSignalingTransition {
        /// Current signaling state.
        current: SignalingState,
        /// Attempted SDP type.
        sdp_type: SdpType,
        /// Whether this was `setLocalDescription` (`true`) or `setRemoteDescription`.
        is_local: bool,
    },
    /// Peer connection has already been closed.
    #[error("peer connection {0} is closed")]
    PeerClosed(PeerConnectionId),
    /// ICE candidate was empty, oversized, malformed, or violated policy.
    #[error("invalid ICE candidate: {reason}")]
    InvalidIceCandidate {
        /// Validation or policy failure detail.
        reason: String,
    },
    /// ICE candidate was rejected by transport or SSRF/private-network policy.
    #[error("ICE candidate blocked by policy: {reason}")]
    IcePolicyRejected {
        /// Policy rejection reason.
        reason: String,
    },
    /// Too many ICE candidates were buffered for a peer connection.
    #[error("ICE candidate buffer exceeded for peer {peer_id} (max {limit})")]
    IceCandidateLimitExceeded {
        /// Peer connection identifier.
        peer_id: PeerConnectionId,
        /// Configured limit.
        limit: usize,
    },
    /// `DataChannel` configuration failed validation.
    #[error("invalid DataChannel configuration: {reason}")]
    InvalidDataChannelConfig {
        /// Validation detail.
        reason: String,
    },
    /// Maximum number of `DataChannel`s per peer connection was exceeded.
    #[error("DataChannel capacity exceeded for peer {peer_id} (max {limit})")]
    DataChannelCapacityExceeded {
        /// Peer connection identifier.
        peer_id: PeerConnectionId,
        /// Configured limit.
        limit: usize,
    },
    /// Requested `DataChannel` does not exist on the peer connection.
    #[error("unknown DataChannel {channel_id} on peer {peer_id}")]
    UnknownDataChannel {
        /// Peer connection identifier.
        peer_id: PeerConnectionId,
        /// `DataChannel` identifier.
        channel_id: DataChannelId,
    },
    /// `DataChannel` is not in the `Open` state.
    #[error("DataChannel {channel_id} is in state {state:?}, expected Open")]
    DataChannelNotOpen {
        /// `DataChannel` identifier.
        channel_id: DataChannelId,
        /// Current state.
        state: DataChannelState,
    },
    /// `DataChannel` payload exceeded its configured maximum message size.
    #[error("DataChannel payload of {size} bytes exceeds max message size {max}")]
    MessageTooLarge {
        /// Attempted payload byte length.
        size: usize,
        /// Configured maximum message size.
        max: usize,
    },
    /// Bounded async delivery queue is full.
    #[error("event queue full for peer {0}")]
    QueueFull(PeerConnectionId),
}

/// W3C `RTCSdpType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SdpType {
    /// Initial SDP offer.
    Offer,
    /// Final SDP answer.
    Answer,
    /// Provisional SDP answer.
    Pranswer,
    /// Rollback to previous stable signaling state.
    Rollback,
}

/// W3C `RTCSignalingState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SignalingState {
    /// No ongoing offer/answer exchange.
    Stable,
    /// Local offer has been applied.
    HaveLocalOffer,
    /// Remote offer has been applied.
    HaveRemoteOffer,
    /// Local provisional answer has been applied.
    HaveLocalPranswer,
    /// Remote provisional answer has been applied.
    HaveRemotePranswer,
    /// Peer connection is permanently closed.
    Closed,
}

/// W3C `RTCIceTransportPolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum IceTransportPolicy {
    /// Gather and accept host, server-reflexive, peer-reflexive, and relay candidates.
    #[default]
    All,
    /// Restrict ICE transport exclusively to TURN relay candidates.
    Relay,
}

/// W3C `RTCBundlePolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum BundlePolicy {
    /// Create one transport per media type if remote does not support bundle.
    #[default]
    Balanced,
    /// Bundle when compatible.
    MaxCompat,
    /// Always bundle all media onto a single transport.
    MaxBundle,
}

/// W3C `RTCIceGatheringState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum IceGatheringState {
    /// Gathering has not started.
    #[default]
    New,
    /// Gathering is in progress.
    Gathering,
    /// Gathering has finished.
    Complete,
}

/// W3C `RTCPeerConnectionState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum PeerConnectionState {
    /// Newly created.
    #[default]
    New,
    /// ICE/DTLS setup in progress.
    Connecting,
    /// Transport connected.
    Connected,
    /// Liveness check interrupted.
    Disconnected,
    /// Terminal transport failure.
    Failed,
    /// Closed by caller or page teardown.
    Closed,
}

/// Media direction attribute (`a=sendrecv` etc.) inside an SDP media section.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MediaDirection {
    /// Bidirectional media.
    SendRecv,
    /// Outbound only.
    SendOnly,
    /// Inbound only.
    RecvOnly,
    /// Inactive media line.
    Inactive,
}

/// Media kind declared by an SDP `m=` line.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SdpMediaKind {
    /// `m=audio ...`
    Audio,
    /// `m=video ...`
    Video,
    /// `m=application ...` (SCTP / `DataChannel`)
    Application,
    /// Any other RFC 4566 media token.
    Other(String),
}

/// Parsed and validated SDP `m=` section metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SdpMediaSection {
    /// Media kind (`audio`, `video`, `application`, etc.).
    pub kind: SdpMediaKind,
    /// Transport port (`0` means rejected/disabled media line).
    pub port: u16,
    /// Transport protocol token (for example `UDP/TLS/RTP/SAVPF` or `UDP/DTLS/SCTP`).
    pub protocol: String,
    /// Format list tokens following `<proto>`.
    pub formats: Vec<String>,
    /// `a=mid:<id>` identifier when present.
    pub mid: Option<String>,
    /// Media direction attribute when present.
    pub direction: Option<MediaDirection>,
    /// Media-level `a=ice-ufrag:` when present.
    pub ice_ufrag: Option<String>,
    /// Media-level `a=ice-pwd:` when present.
    pub ice_pwd: Option<String>,
    /// Media-level `a=fingerprint:<alg> <digest>` when present.
    pub fingerprint: Option<(String, String)>,
    /// `a=sctp-port:<port>` when present.
    pub sctp_port: Option<u16>,
    /// `a=max-message-size:<bytes>` when present.
    pub max_message_size: Option<u64>,
}

/// Validated SDP session description parsed according to RFC 4566 / RFC 8866.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedSdp {
    /// Declared JSEP SDP type.
    pub sdp_type: SdpType,
    /// SDP version (`0`).
    pub version: u8,
    /// `o=` username field.
    pub origin_username: String,
    /// `o=` session identifier token.
    pub session_id: String,
    /// `o=` numeric session version.
    pub session_version: u64,
    /// `o=` unicast address token.
    pub origin_address: String,
    /// `s=` session name.
    pub session_name: String,
    /// Session-level `a=ice-ufrag:` when present.
    pub ice_ufrag: Option<String>,
    /// Session-level `a=ice-pwd:` when present.
    pub ice_pwd: Option<String>,
    /// Session-level `a=fingerprint:<alg> <digest>` when present.
    pub fingerprint: Option<(String, String)>,
    /// Parsed `m=` sections.
    pub media_sections: Vec<SdpMediaSection>,
    /// Total SDP lines parsed.
    pub line_count: usize,
}

/// ICE candidate category per RFC 8445.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IceCandidateType {
    /// Local interface address (`typ host`).
    Host,
    /// Server-reflexive STUN address (`typ srflx`).
    Srflx,
    /// Peer-reflexive address (`typ prflx`).
    Prflx,
    /// TURN relay address (`typ relay`).
    Relay,
}

/// ICE transport protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IceProtocol {
    /// UDP transport.
    Udp,
    /// TCP transport (RFC 6544).
    Tcp,
}

/// ICE TCP candidate role per RFC 6544.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IceTcpType {
    /// Active outbound connection.
    Active,
    /// Passive listening connection.
    Passive,
    /// Simultaneous open.
    So,
}

/// Validated address carried inside an ICE candidate.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IceAddress {
    /// Explicit IPv4 or IPv6 literal.
    Ip(IpAddr),
    /// Obfuscated `.local` mDNS hostname (RFC 8828 / WebRTC IP privacy).
    Mdns(String),
}

/// Policy controlling which ICE candidate types and address ranges are permitted.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IcePolicy {
    /// High-level W3C transport policy (`All` vs `Relay`).
    pub transport_policy: IceTransportPolicy,
    /// Permit `typ host` candidates (ignored when `transport_policy == Relay`).
    pub allow_host_candidates: bool,
    /// Permit `typ srflx` candidates (ignored when `transport_policy == Relay`).
    pub allow_srflx_candidates: bool,
    /// Permit `typ prflx` candidates (ignored when `transport_policy == Relay`).
    pub allow_prflx_candidates: bool,
    /// Permit `typ relay` candidates.
    pub allow_relay_candidates: bool,
    /// Permit RFC 1918 / IPv6 ULA private addresses (disabled by default for SSRF protection).
    pub allow_private_ips: bool,
    /// Permit loopback addresses (`127.0.0.0/8`, `::1`, disabled by default).
    pub allow_loopback_ips: bool,
    /// Permit `.local` mDNS hostnames (RFC 8828 privacy placeholders).
    pub allow_mdns_hostnames: bool,
}

impl Default for IcePolicy {
    fn default() -> Self {
        Self {
            transport_policy: IceTransportPolicy::All,
            allow_host_candidates: true,
            allow_srflx_candidates: true,
            allow_prflx_candidates: true,
            allow_relay_candidates: true,
            allow_private_ips: false,
            allow_loopback_ips: false,
            allow_mdns_hostnames: true,
        }
    }
}

impl IcePolicy {
    /// Strict relay-only policy that reveals no local or reflexive IP addresses.
    pub fn relay_only() -> Self {
        Self {
            transport_policy: IceTransportPolicy::Relay,
            allow_host_candidates: false,
            allow_srflx_candidates: false,
            allow_prflx_candidates: false,
            allow_relay_candidates: true,
            allow_private_ips: false,
            allow_loopback_ips: false,
            allow_mdns_hostnames: false,
        }
    }
}

/// Validated and parsed RFC 8445 / RFC 8839 ICE candidate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedIceCandidate {
    /// Candidate foundation token.
    pub foundation: String,
    /// Component ID (`1` = RTP, `2` = RTCP).
    pub component: u16,
    /// Transport protocol (`udp` or `tcp`).
    pub protocol: IceProtocol,
    /// Candidate priority.
    pub priority: u32,
    /// Validated IP literal or `.local` mDNS hostname.
    pub address: IceAddress,
    /// Transport port.
    pub port: u16,
    /// Candidate type (`host`, `srflx`, `prflx`, `relay`).
    pub candidate_type: IceCandidateType,
    /// Optional `raddr` related address.
    pub related_address: Option<IpAddr>,
    /// Optional `rport` related port.
    pub related_port: Option<u16>,
    /// Optional `tcptype` when `protocol == IceProtocol::Tcp`.
    pub tcp_type: Option<IceTcpType>,
    /// Optional `sdpMid` association.
    pub sdp_mid: Option<String>,
    /// Optional `sdpMLineIndex` association.
    pub sdp_m_line_index: Option<u16>,
}

/// ICE server entry (`stun:`, `stuns:`, `turn:`, `turns:`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IceServerConfig {
    /// STUN/TURN URLs.
    pub urls: Vec<String>,
    /// Optional TURN username.
    pub username: Option<String>,
    /// Optional TURN credential.
    pub credential: Option<String>,
}

/// Configuration for creating a brokered peer connection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerConnectionConfig {
    /// STUN/TURN server list.
    pub ice_servers: Vec<IceServerConfig>,
    /// Transport policy override (combined with broker-wide policy).
    pub ice_transport_policy: IceTransportPolicy,
    /// Bundle policy.
    pub bundle_policy: BundlePolicy,
    /// Bounded event queue capacity per peer / data channel.
    pub event_queue_capacity: usize,
}

impl Default for PeerConnectionConfig {
    fn default() -> Self {
        Self {
            ice_servers: Vec::new(),
            ice_transport_policy: IceTransportPolicy::All,
            bundle_policy: BundlePolicy::Balanced,
            event_queue_capacity: DEFAULT_EVENT_QUEUE_CAPACITY,
        }
    }
}

/// Lifecycle states of a WebRTC `DataChannel` (W3C `RTCDataChannelState`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DataChannelState {
    /// Initial state while SCTP / peer association is negotiating.
    Connecting,
    /// Channel is open and ready to send and receive messages.
    Open,
    /// Channel is draining or closing.
    Closing,
    /// Channel is permanently closed.
    Closed,
}

/// Configuration for creating a `DataChannel` on a peer connection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataChannelConfig {
    /// Channel label.
    pub label: String,
    /// Whether message delivery preserves send order (`true` by default).
    pub ordered: bool,
    /// Maximum time in milliseconds during which transmissions are attempted.
    pub max_packet_life_time: Option<u16>,
    /// Maximum number of retransmissions in partial-reliability mode.
    pub max_retransmits: Option<u16>,
    /// Application-defined subprotocol name.
    pub protocol: String,
    /// Whether the channel is pre-negotiated out of band.
    pub negotiated: bool,
    /// Optional explicit SCTP stream ID (`0..=65534`).
    pub id: Option<u16>,
    /// Maximum single message size in bytes.
    pub max_message_size: usize,
}

impl Default for DataChannelConfig {
    fn default() -> Self {
        Self {
            label: String::new(),
            ordered: true,
            max_packet_life_time: None,
            max_retransmits: None,
            protocol: String::new(),
            negotiated: false,
            id: None,
            max_message_size: DEFAULT_MAX_DATA_CHANNEL_MESSAGE_BYTES,
        }
    }
}

impl DataChannelConfig {
    /// Validates `DataChannel` parameters per W3C WebRTC and RFC 8831.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError::InvalidDataChannelConfig`] when label/protocol
    /// bounds, SCTP stream ID, reliability parameters, or message-size limits
    /// are invalid.
    pub fn validate(&self) -> Result<(), WebRtcError> {
        if self.label.len() > MAX_DATA_CHANNEL_LABEL_BYTES {
            return Err(WebRtcError::InvalidDataChannelConfig {
                reason: format!(
                    "label length {} exceeds {MAX_DATA_CHANNEL_LABEL_BYTES} bytes",
                    self.label.len()
                ),
            });
        }
        if self.protocol.len() > MAX_DATA_CHANNEL_PROTOCOL_BYTES {
            return Err(WebRtcError::InvalidDataChannelConfig {
                reason: format!(
                    "protocol length {} exceeds {MAX_DATA_CHANNEL_PROTOCOL_BYTES} bytes",
                    self.protocol.len()
                ),
            });
        }
        if self.max_packet_life_time.is_some() && self.max_retransmits.is_some() {
            return Err(WebRtcError::InvalidDataChannelConfig {
                reason: "maxPacketLifeTime and maxRetransmits are mutually exclusive".to_owned(),
            });
        }
        if let Some(stream_id) = self.id
            && stream_id == RESERVED_SCTP_STREAM_ID
        {
            return Err(WebRtcError::InvalidDataChannelConfig {
                reason: "SCTP stream id 65535 is reserved".to_owned(),
            });
        }
        if self.negotiated && self.id.is_none() {
            return Err(WebRtcError::InvalidDataChannelConfig {
                reason: "negotiated DataChannel requires an explicit stream id".to_owned(),
            });
        }
        if self.max_message_size == 0 || self.max_message_size > HARD_MAX_DATA_CHANNEL_MESSAGE_BYTES
        {
            return Err(WebRtcError::InvalidDataChannelConfig {
                reason: format!(
                    "max_message_size {} must be within 1..={HARD_MAX_DATA_CHANNEL_MESSAGE_BYTES}",
                    self.max_message_size
                ),
            });
        }
        Ok(())
    }
}

/// Payload carried by a `DataChannel` message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataChannelPayload {
    /// UTF-8 text message.
    Text(String),
    /// Binary message.
    Binary(Bytes),
}

impl DataChannelPayload {
    /// Returns the payload byte length.
    pub fn len(&self) -> usize {
        match self {
            Self::Text(text) => text.len(),
            Self::Binary(bytes) => bytes.len(),
        }
    }

    /// Returns whether the payload is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Async event delivered for a `DataChannel`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataChannelEvent {
    /// Channel transitioned to `Open`.
    Opened {
        /// Owning peer connection.
        peer_id: PeerConnectionId,
        /// `DataChannel` identifier.
        channel_id: DataChannelId,
        /// Channel label.
        label: String,
    },
    /// Message arrived on the `DataChannel`.
    Message {
        /// Receiving peer connection.
        peer_id: PeerConnectionId,
        /// Receiving `DataChannel` identifier.
        channel_id: DataChannelId,
        /// Monotonic send sequence assigned by the sender.
        sequence: u64,
        /// Whether ordered delivery was requested on the channel.
        ordered: bool,
        /// Message payload.
        payload: DataChannelPayload,
    },
    /// Channel transitioned to `Closed`.
    Closed {
        /// Owning peer connection.
        peer_id: PeerConnectionId,
        /// `DataChannel` identifier.
        channel_id: DataChannelId,
    },
}

/// High-level async event emitted for a peer connection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WebRtcPeerEvent {
    /// Signaling state changed.
    SignalingStateChanged {
        /// Owning peer connection.
        peer_id: PeerConnectionId,
        /// New signaling state.
        state: SignalingState,
    },
    /// Connection state changed.
    ConnectionStateChanged {
        /// Owning peer connection.
        peer_id: PeerConnectionId,
        /// New peer connection state.
        state: PeerConnectionState,
    },
    /// Validated ICE candidate accepted for the peer connection.
    IceCandidateAccepted {
        /// Owning peer connection.
        peer_id: PeerConnectionId,
        /// Parsed ICE candidate.
        candidate: ParsedIceCandidate,
    },
    /// `DataChannel` event routed through the peer event stream.
    DataChannel(DataChannelEvent),
    /// Peer connection closed or revoked (for example due to page crash).
    Closed {
        /// Closed peer connection.
        peer_id: PeerConnectionId,
    },
}

/// Summary returned when a page is torn down or crashes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageRevocationReport {
    /// Revoked page identifier.
    pub page_id: u64,
    /// Peer connections closed and removed for `page_id`.
    pub closed_peers: Vec<PeerConnectionId>,
    /// Total `DataChannel`s closed across the revoked peers.
    pub closed_data_channels: usize,
}

/// Read-only snapshot of one brokered `DataChannel`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataChannelSnapshot {
    /// `DataChannel` identifier.
    pub id: DataChannelId,
    /// Assigned SCTP stream identifier.
    pub stream_id: u16,
    /// Channel configuration.
    pub config: DataChannelConfig,
    /// Current lifecycle state.
    pub state: DataChannelState,
    /// Next outbound sequence number.
    pub next_sequence: u64,
}

/// Read-only snapshot of one brokered peer connection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerConnectionSnapshot {
    /// Peer connection identifier.
    pub id: PeerConnectionId,
    /// Owning page identifier.
    pub page_id: u64,
    /// Current signaling state.
    pub signaling_state: SignalingState,
    /// Current ICE gathering state.
    pub ice_gathering_state: IceGatheringState,
    /// Current peer connection state.
    pub connection_state: PeerConnectionState,
    /// Effective transport policy.
    pub effective_transport_policy: IceTransportPolicy,
    /// Number of accepted ICE candidates.
    pub ice_candidate_count: usize,
    /// Number of active `DataChannel`s.
    pub data_channel_count: usize,
    /// Paired peer connection for in-broker delivery, if any.
    pub paired_peer: Option<PeerConnectionId>,
}

struct SdpParserState {
    sdp_type: SdpType,
    version_seen: bool,
    origin: Option<(String, String, u64, String)>,
    session_name: Option<String>,
    timing_seen: bool,
    session_ice_ufrag: Option<String>,
    session_ice_pwd: Option<String>,
    session_fingerprint: Option<(String, String)>,
    media_sections: Vec<SdpMediaSection>,
    line_count: usize,
}

impl SdpParserState {
    fn new(sdp_type: SdpType) -> Self {
        Self {
            sdp_type,
            version_seen: false,
            origin: None,
            session_name: None,
            timing_seen: false,
            session_ice_ufrag: None,
            session_ice_pwd: None,
            session_fingerprint: None,
            media_sections: Vec::new(),
            line_count: 0,
        }
    }

    fn process_line(&mut self, line: &str) -> Result<(), WebRtcError> {
        self.line_count += 1;
        let sdp_type = self.sdp_type;
        if self.line_count > MAX_SDP_LINES {
            return Err(WebRtcError::InvalidSdp {
                sdp_type,
                reason: format!("SDP exceeds {MAX_SDP_LINES} lines"),
            });
        }
        if line.len() > MAX_SDP_LINE_BYTES {
            return Err(WebRtcError::InvalidSdp {
                sdp_type,
                reason: format!(
                    "SDP line {} exceeds {MAX_SDP_LINE_BYTES} bytes",
                    self.line_count
                ),
            });
        }
        if line.len() < 2 || line.as_bytes()[1] != b'=' || !line.as_bytes()[0].is_ascii_alphabetic()
        {
            return Err(WebRtcError::InvalidSdp {
                sdp_type,
                reason: format!(
                    "malformed SDP line {}: expected `<type>=<value>`",
                    self.line_count
                ),
            });
        }

        let field = line.as_bytes()[0] as char;
        let value = &line[2..];
        if !matches!(
            field,
            'v' | 'o' | 's' | 'i' | 'u' | 'e' | 'p' | 'c' | 'b' | 't' | 'r' | 'z' | 'k' | 'a' | 'm'
        ) {
            return Err(WebRtcError::InvalidSdp {
                sdp_type,
                reason: format!(
                    "unsupported SDP field `{field}=` on line {}",
                    self.line_count
                ),
            });
        }
        if self.line_count == 1 && (field != 'v' || value != "0") {
            return Err(WebRtcError::InvalidSdp {
                sdp_type,
                reason: "first SDP line must be `v=0`".to_owned(),
            });
        }

        self.apply_field(field, value)
    }

    fn apply_field(&mut self, field: char, value: &str) -> Result<(), WebRtcError> {
        let sdp_type = self.sdp_type;
        match field {
            'v' => {
                if self.version_seen || !self.media_sections.is_empty() || value != "0" {
                    return Err(WebRtcError::InvalidSdp {
                        sdp_type,
                        reason: "duplicate or invalid `v=` line".to_owned(),
                    });
                }
                self.version_seen = true;
            }
            'o' => {
                if self.origin.is_some() || !self.media_sections.is_empty() {
                    return Err(WebRtcError::InvalidSdp {
                        sdp_type,
                        reason: "duplicate or misplaced `o=` line".to_owned(),
                    });
                }
                self.origin = Some(parse_sdp_origin(sdp_type, value)?);
            }
            's' => {
                if self.session_name.is_some()
                    || !self.media_sections.is_empty()
                    || value.is_empty()
                {
                    return Err(WebRtcError::InvalidSdp {
                        sdp_type,
                        reason: "duplicate, misplaced, or empty `s=` line".to_owned(),
                    });
                }
                self.session_name = Some(value.to_owned());
            }
            't' => {
                if !self.media_sections.is_empty() {
                    return Err(WebRtcError::InvalidSdp {
                        sdp_type,
                        reason: "misplaced `t=` line after media section".to_owned(),
                    });
                }
                parse_sdp_timing(sdp_type, value)?;
                self.timing_seen = true;
            }
            'c' => parse_sdp_connection(sdp_type, value)?,
            'm' => {
                if self.media_sections.len() >= MAX_SDP_MEDIA_SECTIONS {
                    return Err(WebRtcError::InvalidSdp {
                        sdp_type,
                        reason: format!("SDP exceeds {MAX_SDP_MEDIA_SECTIONS} media sections"),
                    });
                }
                self.media_sections
                    .push(parse_sdp_media_line(sdp_type, value)?);
            }
            'a' => apply_sdp_attribute(
                sdp_type,
                value,
                self.media_sections.last_mut(),
                &mut self.session_ice_ufrag,
                &mut self.session_ice_pwd,
                &mut self.session_fingerprint,
            )?,
            _ => {}
        }
        Ok(())
    }

    fn finalize(self) -> Result<ParsedSdp, WebRtcError> {
        let sdp_type = self.sdp_type;
        if !self.version_seen {
            return Err(WebRtcError::InvalidSdp {
                sdp_type,
                reason: "missing `v=0` line".to_owned(),
            });
        }
        let (origin_username, session_id, session_version, origin_address) =
            self.origin.ok_or_else(|| WebRtcError::InvalidSdp {
                sdp_type,
                reason: "missing `o=` origin line".to_owned(),
            })?;
        let session_name = self.session_name.ok_or_else(|| WebRtcError::InvalidSdp {
            sdp_type,
            reason: "missing `s=` session name line".to_owned(),
        })?;
        if !self.timing_seen {
            return Err(WebRtcError::InvalidSdp {
                sdp_type,
                reason: "missing `t=` timing line".to_owned(),
            });
        }
        if self.media_sections.is_empty() {
            return Err(WebRtcError::InvalidSdp {
                sdp_type,
                reason: "WebRTC SDP must contain at least one `m=` media section".to_owned(),
            });
        }

        validate_active_media_credentials(
            sdp_type,
            &self.media_sections,
            self.session_ice_ufrag.as_deref(),
            self.session_ice_pwd.as_deref(),
            self.session_fingerprint.as_ref(),
        )?;

        Ok(ParsedSdp {
            sdp_type,
            version: 0,
            origin_username,
            session_id,
            session_version,
            origin_address,
            session_name,
            ice_ufrag: self.session_ice_ufrag,
            ice_pwd: self.session_ice_pwd,
            fingerprint: self.session_fingerprint,
            media_sections: self.media_sections,
            line_count: self.line_count,
        })
    }
}

fn validate_active_media_credentials(
    sdp_type: SdpType,
    media_sections: &[SdpMediaSection],
    session_ufrag: Option<&str>,
    session_pwd: Option<&str>,
    session_fp: Option<&(String, String)>,
) -> Result<(), WebRtcError> {
    for (index, section) in media_sections.iter().enumerate() {
        if section.port == 0 {
            continue;
        }
        let has_ufrag = section.ice_ufrag.is_some() || session_ufrag.is_some();
        let has_pwd = section.ice_pwd.is_some() || session_pwd.is_some();
        let has_fp = section.fingerprint.is_some() || session_fp.is_some();
        if !has_ufrag || !has_pwd {
            return Err(WebRtcError::InvalidSdp {
                sdp_type,
                reason: format!("active media section {index} lacks `ice-ufrag` or `ice-pwd`"),
            });
        }
        if !has_fp {
            return Err(WebRtcError::InvalidSdp {
                sdp_type,
                reason: format!("active media section {index} lacks DTLS `fingerprint`"),
            });
        }
    }
    Ok(())
}

/// Validates and parses an SDP offer, answer, pranswer, or rollback according to
/// RFC 4566 / RFC 8866 and WebRTC JSEP constraints.
///
/// # Errors
///
/// Returns [`WebRtcError::InvalidSdp`] if the SDP exceeds size/line/section
/// limits, contains control characters or NUL bytes, lacks required session
/// lines (`v=0`, `o=`, `s=`, `t=`), has malformed `m=` / `a=fingerprint:` /
/// `a=ice-ufrag:` / `a=ice-pwd:` attributes, or has invalid rollback content.
pub fn validate_sdp(sdp_type: SdpType, raw_sdp: &str) -> Result<ParsedSdp, WebRtcError> {
    if sdp_type == SdpType::Rollback {
        if !raw_sdp.is_empty() {
            return Err(WebRtcError::InvalidSdp {
                sdp_type,
                reason: "rollback SDP must be empty".to_owned(),
            });
        }
        return Ok(ParsedSdp {
            sdp_type,
            version: 0,
            origin_username: String::new(),
            session_id: String::new(),
            session_version: 0,
            origin_address: String::new(),
            session_name: String::new(),
            ice_ufrag: None,
            ice_pwd: None,
            fingerprint: None,
            media_sections: Vec::new(),
            line_count: 0,
        });
    }

    if raw_sdp.is_empty() {
        return Err(WebRtcError::InvalidSdp {
            sdp_type,
            reason: "SDP must not be empty".to_owned(),
        });
    }
    if raw_sdp.len() > MAX_SDP_BYTES {
        return Err(WebRtcError::InvalidSdp {
            sdp_type,
            reason: format!("SDP length {} exceeds {MAX_SDP_BYTES} bytes", raw_sdp.len()),
        });
    }
    if raw_sdp
        .bytes()
        .any(|b| b == 0 || (b < 0x20 && b != b'\r' && b != b'\n') || b == 0x7F)
    {
        return Err(WebRtcError::InvalidSdp {
            sdp_type,
            reason: "SDP contains forbidden NUL or control characters".to_owned(),
        });
    }

    let mut state = SdpParserState::new(sdp_type);
    let normalized_end = raw_sdp.trim_end_matches(['\r', '\n']);
    for raw_line in normalized_end.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        state.process_line(line)?;
    }
    state.finalize()
}

fn parse_sdp_origin(
    sdp_type: SdpType,
    value: &str,
) -> Result<(String, String, u64, String), WebRtcError> {
    let parts: Vec<&str> = value.split(' ').collect();
    if parts.len() != 6 {
        return Err(WebRtcError::InvalidSdp {
            sdp_type,
            reason: "`o=` line must have exactly 6 space-separated fields".to_owned(),
        });
    }
    let [username, sess_id, sess_ver, nettype, addrtype, unicast_addr] =
        [parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]];

    if username.is_empty() || sess_id.is_empty() || !sess_id.bytes().all(|b| b.is_ascii_digit()) {
        return Err(WebRtcError::InvalidSdp {
            sdp_type,
            reason: "invalid `o=` username or numeric session id".to_owned(),
        });
    }
    let session_version = sess_ver
        .parse::<u64>()
        .map_err(|_| WebRtcError::InvalidSdp {
            sdp_type,
            reason: "invalid `o=` session version".to_owned(),
        })?;
    if nettype != "IN" || (addrtype != "IP4" && addrtype != "IP6") || unicast_addr.is_empty() {
        return Err(WebRtcError::InvalidSdp {
            sdp_type,
            reason: "invalid `o=` nettype/addrtype/address".to_owned(),
        });
    }
    Ok((
        username.to_owned(),
        sess_id.to_owned(),
        session_version,
        unicast_addr.to_owned(),
    ))
}

fn parse_sdp_timing(sdp_type: SdpType, value: &str) -> Result<(), WebRtcError> {
    let Some((start, stop)) = value.split_once(' ') else {
        return Err(WebRtcError::InvalidSdp {
            sdp_type,
            reason: "`t=` line must have `<start-time> <stop-time>`".to_owned(),
        });
    };
    if start.parse::<u64>().is_err() || stop.parse::<u64>().is_err() {
        return Err(WebRtcError::InvalidSdp {
            sdp_type,
            reason: "`t=` times must be non-negative integers".to_owned(),
        });
    }
    Ok(())
}

fn parse_sdp_connection(sdp_type: SdpType, value: &str) -> Result<(), WebRtcError> {
    let parts: Vec<&str> = value.split(' ').collect();
    if parts.len() != 3 || parts[0] != "IN" || (parts[1] != "IP4" && parts[1] != "IP6") {
        return Err(WebRtcError::InvalidSdp {
            sdp_type,
            reason: "invalid `c=` connection line".to_owned(),
        });
    }
    let addr_token = parts[2].split('/').next().unwrap_or("");
    if addr_token.parse::<IpAddr>().is_err() {
        return Err(WebRtcError::InvalidSdp {
            sdp_type,
            reason: "invalid IP address in `c=` connection line".to_owned(),
        });
    }
    Ok(())
}

fn parse_sdp_media_line(sdp_type: SdpType, value: &str) -> Result<SdpMediaSection, WebRtcError> {
    let parts: Vec<&str> = value.split(' ').collect();
    if parts.len() < 4 {
        return Err(WebRtcError::InvalidSdp {
            sdp_type,
            reason: "`m=` line must have `<media> <port> <proto> <fmt>...`".to_owned(),
        });
    }
    let kind = match parts[0] {
        "audio" => SdpMediaKind::Audio,
        "video" => SdpMediaKind::Video,
        "application" => SdpMediaKind::Application,
        other
            if !other.is_empty()
                && other
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-') =>
        {
            SdpMediaKind::Other(other.to_owned())
        }
        _ => {
            return Err(WebRtcError::InvalidSdp {
                sdp_type,
                reason: "invalid media type in `m=` line".to_owned(),
            });
        }
    };
    let port_token = parts[1].split('/').next().unwrap_or("");
    let port = port_token
        .parse::<u16>()
        .map_err(|_| WebRtcError::InvalidSdp {
            sdp_type,
            reason: "invalid port in `m=` line".to_owned(),
        })?;
    let protocol = parts[2];
    if protocol.is_empty() {
        return Err(WebRtcError::InvalidSdp {
            sdp_type,
            reason: "empty transport protocol in `m=` line".to_owned(),
        });
    }
    let formats: Vec<String> = parts[3..]
        .iter()
        .filter(|tok| !tok.is_empty())
        .map(|tok| (*tok).to_owned())
        .collect();
    if formats.is_empty() {
        return Err(WebRtcError::InvalidSdp {
            sdp_type,
            reason: "`m=` line must list at least one format".to_owned(),
        });
    }

    Ok(SdpMediaSection {
        kind,
        port,
        protocol: protocol.to_owned(),
        formats,
        mid: None,
        direction: None,
        ice_ufrag: None,
        ice_pwd: None,
        fingerprint: None,
        sctp_port: None,
        max_message_size: None,
    })
}

#[allow(clippy::too_many_lines)]
fn apply_sdp_attribute(
    sdp_type: SdpType,
    value: &str,
    current_media: Option<&mut SdpMediaSection>,
    session_ufrag: &mut Option<String>,
    session_pwd: &mut Option<String>,
    session_fp: &mut Option<(String, String)>,
) -> Result<(), WebRtcError> {
    match value {
        "sendrecv" => {
            if let Some(media) = current_media {
                media.direction = Some(MediaDirection::SendRecv);
            }
            return Ok(());
        }
        "sendonly" => {
            if let Some(media) = current_media {
                media.direction = Some(MediaDirection::SendOnly);
            }
            return Ok(());
        }
        "recvonly" => {
            if let Some(media) = current_media {
                media.direction = Some(MediaDirection::RecvOnly);
            }
            return Ok(());
        }
        "inactive" => {
            if let Some(media) = current_media {
                media.direction = Some(MediaDirection::Inactive);
            }
            return Ok(());
        }
        _ => {}
    }

    if let Some((attr, attr_val)) = value.split_once(':') {
        match attr {
            "ice-ufrag" => {
                validate_ice_token(sdp_type, "ice-ufrag", attr_val, MIN_ICE_UFRAG_LEN)?;
                if let Some(media) = current_media {
                    media.ice_ufrag = Some(attr_val.to_owned());
                } else {
                    *session_ufrag = Some(attr_val.to_owned());
                }
            }
            "ice-pwd" => {
                validate_ice_token(sdp_type, "ice-pwd", attr_val, MIN_ICE_PWD_LEN)?;
                if let Some(media) = current_media {
                    media.ice_pwd = Some(attr_val.to_owned());
                } else {
                    *session_pwd = Some(attr_val.to_owned());
                }
            }
            "fingerprint" => {
                let parsed = parse_sdp_fingerprint(sdp_type, attr_val)?;
                if let Some(media) = current_media {
                    media.fingerprint = Some(parsed);
                } else {
                    *session_fp = Some(parsed);
                }
            }
            "setup" => {
                if !matches!(attr_val, "actpass" | "active" | "passive" | "holdconn") {
                    return Err(WebRtcError::InvalidSdp {
                        sdp_type,
                        reason: format!("invalid `a=setup:` role `{attr_val}`"),
                    });
                }
            }
            "mid" => {
                if attr_val.is_empty() || attr_val.contains(' ') {
                    return Err(WebRtcError::InvalidSdp {
                        sdp_type,
                        reason: "invalid `a=mid:` value".to_owned(),
                    });
                }
                if let Some(media) = current_media {
                    media.mid = Some(attr_val.to_owned());
                }
            }
            "sctp-port" => {
                let port = attr_val
                    .parse::<u16>()
                    .map_err(|_| WebRtcError::InvalidSdp {
                        sdp_type,
                        reason: "invalid `a=sctp-port:` value".to_owned(),
                    })?;
                if port == 0 {
                    return Err(WebRtcError::InvalidSdp {
                        sdp_type,
                        reason: "`a=sctp-port:` must be non-zero".to_owned(),
                    });
                }
                if let Some(media) = current_media {
                    media.sctp_port = Some(port);
                }
            }
            "max-message-size" => {
                let size = attr_val
                    .parse::<u64>()
                    .map_err(|_| WebRtcError::InvalidSdp {
                        sdp_type,
                        reason: "invalid `a=max-message-size:` value".to_owned(),
                    })?;
                if let Some(media) = current_media {
                    media.max_message_size = Some(size);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn validate_ice_token(
    sdp_type: SdpType,
    name: &str,
    val: &str,
    min_len: usize,
) -> Result<(), WebRtcError> {
    if val.len() < min_len
        || val.len() > 256
        || !val
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/')
    {
        return Err(WebRtcError::InvalidSdp {
            sdp_type,
            reason: format!("invalid `a={name}:` token"),
        });
    }
    Ok(())
}

fn parse_sdp_fingerprint(sdp_type: SdpType, value: &str) -> Result<(String, String), WebRtcError> {
    let Some((alg, digest)) = value.split_once(' ') else {
        return Err(WebRtcError::InvalidSdp {
            sdp_type,
            reason: "`a=fingerprint:` must have `<hash-func> <fingerprint>`".to_owned(),
        });
    };
    let expected_octets = match alg.to_ascii_lowercase().as_str() {
        "sha-256" => 32usize,
        "sha-384" => 48usize,
        "sha-512" => 64usize,
        _ => {
            return Err(WebRtcError::InvalidSdp {
                sdp_type,
                reason: format!("unsupported DTLS fingerprint algorithm `{alg}`"),
            });
        }
    };
    let octets: Vec<&str> = digest.split(':').collect();
    if octets.len() != expected_octets
        || !octets
            .iter()
            .all(|hex| hex.len() == 2 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return Err(WebRtcError::InvalidSdp {
            sdp_type,
            reason: "malformed DTLS fingerprint hex digest".to_owned(),
        });
    }
    Ok((alg.to_ascii_lowercase(), digest.to_ascii_uppercase()))
}

/// Parses and validates an ICE candidate string against RFC 8445 and the
/// supplied [`IcePolicy`] (including SSRF and private-network filtering).
///
/// # Errors
///
/// Returns [`WebRtcError::InvalidIceCandidate`] when syntax, bounds, port,
/// protocol, or m-line references are invalid, or
/// [`WebRtcError::IcePolicyRejected`] when the candidate type or IP range is
/// disallowed by `policy`.
pub fn validate_ice_candidate(
    raw_candidate: &str,
    sdp_mid: Option<&str>,
    sdp_m_line_index: Option<u16>,
    policy: &IcePolicy,
) -> Result<ParsedIceCandidate, WebRtcError> {
    validate_ice_candidate_envelope(raw_candidate, sdp_mid)?;
    let body = raw_candidate
        .strip_prefix("a=")
        .unwrap_or(raw_candidate)
        .strip_prefix("candidate:")
        .ok_or_else(|| WebRtcError::InvalidIceCandidate {
            reason: "ICE candidate must begin with `candidate:`".to_owned(),
        })?;

    let tokens: Vec<&str> = body.split(' ').collect();
    let header = parse_ice_core_tokens(&tokens)?;
    let extensions = parse_ice_extensions(&tokens[8..])?;
    validate_ice_protocol_and_port(header.protocol, header.port, extensions.tcp_type)?;

    enforce_ice_candidate_type_policy(header.candidate_type, policy)?;
    let address = validate_ice_address(header.raw_addr, header.candidate_type, policy)?;
    if let Some(raddr) = extensions.related_address {
        check_ip_against_policy(raddr, policy)?;
    }

    Ok(ParsedIceCandidate {
        foundation: header.foundation.to_owned(),
        component: header.component,
        protocol: header.protocol,
        priority: header.priority,
        address,
        port: header.port,
        candidate_type: header.candidate_type,
        related_address: extensions.related_address,
        related_port: extensions.related_port,
        tcp_type: extensions.tcp_type,
        sdp_mid: sdp_mid.map(str::to_owned),
        sdp_m_line_index,
    })
}

struct IceCoreTokens<'a> {
    foundation: &'a str,
    component: u16,
    protocol: IceProtocol,
    priority: u32,
    raw_addr: &'a str,
    port: u16,
    candidate_type: IceCandidateType,
}

struct IceExtensions {
    related_address: Option<IpAddr>,
    related_port: Option<u16>,
    tcp_type: Option<IceTcpType>,
}

fn validate_ice_candidate_envelope(
    raw_candidate: &str,
    sdp_mid: Option<&str>,
) -> Result<(), WebRtcError> {
    if raw_candidate.is_empty() {
        return Err(WebRtcError::InvalidIceCandidate {
            reason: "ICE candidate string must not be empty".to_owned(),
        });
    }
    if raw_candidate.len() > MAX_ICE_CANDIDATE_BYTES {
        return Err(WebRtcError::InvalidIceCandidate {
            reason: format!(
                "ICE candidate length {} exceeds {MAX_ICE_CANDIDATE_BYTES} bytes",
                raw_candidate.len()
            ),
        });
    }
    if raw_candidate.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return Err(WebRtcError::InvalidIceCandidate {
            reason: "ICE candidate contains control characters".to_owned(),
        });
    }
    if let Some(mid) = sdp_mid
        && (mid.is_empty() || mid.len() > 256 || mid.bytes().any(|b| b < 0x20 || b == 0x7F))
    {
        return Err(WebRtcError::InvalidIceCandidate {
            reason: "invalid sdpMid on ICE candidate".to_owned(),
        });
    }
    Ok(())
}

fn parse_ice_core_tokens<'a>(tokens: &[&'a str]) -> Result<IceCoreTokens<'a>, WebRtcError> {
    if tokens.len() < 8 {
        return Err(WebRtcError::InvalidIceCandidate {
            reason: "ICE candidate must contain at least 8 space-separated fields".to_owned(),
        });
    }

    let foundation = tokens[0];
    if foundation.is_empty()
        || foundation.len() > MAX_ICE_FOUNDATION_LEN
        || !foundation
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/')
    {
        return Err(WebRtcError::InvalidIceCandidate {
            reason: "invalid ICE foundation token".to_owned(),
        });
    }

    let component = tokens[1]
        .parse::<u16>()
        .map_err(|_| WebRtcError::InvalidIceCandidate {
            reason: "invalid ICE component id".to_owned(),
        })?;
    if component == 0 || component > 256 {
        return Err(WebRtcError::InvalidIceCandidate {
            reason: "ICE component id must be within 1..=256".to_owned(),
        });
    }

    let protocol = match tokens[2].to_ascii_lowercase().as_str() {
        "udp" => IceProtocol::Udp,
        "tcp" => IceProtocol::Tcp,
        _ => {
            return Err(WebRtcError::InvalidIceCandidate {
                reason: format!("unsupported ICE transport `{}`", tokens[2]),
            });
        }
    };

    let priority = tokens[3]
        .parse::<u32>()
        .map_err(|_| WebRtcError::InvalidIceCandidate {
            reason: "invalid ICE candidate priority".to_owned(),
        })?;
    if priority == 0 {
        return Err(WebRtcError::InvalidIceCandidate {
            reason: "ICE candidate priority must be non-zero".to_owned(),
        });
    }

    let port = tokens[5]
        .parse::<u16>()
        .map_err(|_| WebRtcError::InvalidIceCandidate {
            reason: "invalid ICE candidate port".to_owned(),
        })?;
    if tokens[6] != "typ" {
        return Err(WebRtcError::InvalidIceCandidate {
            reason: "expected `typ` keyword at token 7".to_owned(),
        });
    }

    let candidate_type = match tokens[7] {
        "host" => IceCandidateType::Host,
        "srflx" => IceCandidateType::Srflx,
        "prflx" => IceCandidateType::Prflx,
        "relay" => IceCandidateType::Relay,
        other => {
            return Err(WebRtcError::InvalidIceCandidate {
                reason: format!("unknown ICE candidate type `{other}`"),
            });
        }
    };

    Ok(IceCoreTokens {
        foundation,
        component,
        protocol,
        priority,
        raw_addr: tokens[4],
        port,
        candidate_type,
    })
}

fn parse_ice_extensions(tail: &[&str]) -> Result<IceExtensions, WebRtcError> {
    let mut extensions = IceExtensions {
        related_address: None,
        related_port: None,
        tcp_type: None,
    };
    let mut idx = 0usize;
    while idx < tail.len() {
        if idx + 1 >= tail.len() {
            return Err(WebRtcError::InvalidIceCandidate {
                reason: format!("dangling ICE extension attribute `{}`", tail[idx]),
            });
        }
        let key = tail[idx];
        let val = tail[idx + 1];
        idx += 2;
        match key {
            "raddr" => {
                extensions.related_address =
                    Some(
                        val.parse::<IpAddr>()
                            .map_err(|_| WebRtcError::InvalidIceCandidate {
                                reason: "invalid `raddr` IP address".to_owned(),
                            })?,
                    );
            }
            "rport" => {
                extensions.related_port =
                    Some(
                        val.parse::<u16>()
                            .map_err(|_| WebRtcError::InvalidIceCandidate {
                                reason: "invalid `rport` port".to_owned(),
                            })?,
                    );
            }
            "tcptype" => {
                extensions.tcp_type = Some(match val {
                    "active" => IceTcpType::Active,
                    "passive" => IceTcpType::Passive,
                    "so" => IceTcpType::So,
                    _ => {
                        return Err(WebRtcError::InvalidIceCandidate {
                            reason: format!("invalid `tcptype` `{val}`"),
                        });
                    }
                });
            }
            _ => {}
        }
    }
    Ok(extensions)
}

fn validate_ice_protocol_and_port(
    protocol: IceProtocol,
    port: u16,
    tcp_type: Option<IceTcpType>,
) -> Result<(), WebRtcError> {
    match protocol {
        IceProtocol::Tcp => {
            if tcp_type.is_none() {
                return Err(WebRtcError::InvalidIceCandidate {
                    reason: "TCP ICE candidate requires `tcptype`".to_owned(),
                });
            }
            if port == 0 && tcp_type != Some(IceTcpType::Active) {
                return Err(WebRtcError::InvalidIceCandidate {
                    reason: "port 0 is only permitted for TCP active candidates".to_owned(),
                });
            }
        }
        IceProtocol::Udp => {
            if tcp_type.is_some() {
                return Err(WebRtcError::InvalidIceCandidate {
                    reason: "UDP ICE candidate must not specify `tcptype`".to_owned(),
                });
            }
            if port == 0 {
                return Err(WebRtcError::InvalidIceCandidate {
                    reason: "UDP ICE candidate port must be non-zero".to_owned(),
                });
            }
        }
    }
    Ok(())
}

fn enforce_ice_candidate_type_policy(
    candidate_type: IceCandidateType,
    policy: &IcePolicy,
) -> Result<(), WebRtcError> {
    if policy.transport_policy == IceTransportPolicy::Relay
        && candidate_type != IceCandidateType::Relay
    {
        return Err(WebRtcError::IcePolicyRejected {
            reason: format!(
                "candidate type {candidate_type:?} rejected under Relay-only ICE transport policy"
            ),
        });
    }

    let allowed = match candidate_type {
        IceCandidateType::Host => policy.allow_host_candidates,
        IceCandidateType::Srflx => policy.allow_srflx_candidates,
        IceCandidateType::Prflx => policy.allow_prflx_candidates,
        IceCandidateType::Relay => policy.allow_relay_candidates,
    };
    if !allowed {
        return Err(WebRtcError::IcePolicyRejected {
            reason: format!("candidate type {candidate_type:?} disallowed by policy"),
        });
    }
    Ok(())
}

fn validate_ice_address(
    raw_addr: &str,
    candidate_type: IceCandidateType,
    policy: &IcePolicy,
) -> Result<IceAddress, WebRtcError> {
    if let Ok(ip) = raw_addr.parse::<IpAddr>() {
        check_ip_against_policy(ip, policy)?;
        return Ok(IceAddress::Ip(ip));
    }

    // Only `.local` mDNS obfuscated host candidates (RFC 8828) are allowed as
    // non-IP addresses; arbitrary internal hostnames are blocked for SSRF safety.
    if is_valid_mdns_local_hostname(raw_addr) {
        if candidate_type != IceCandidateType::Host || !policy.allow_mdns_hostnames {
            return Err(WebRtcError::IcePolicyRejected {
                reason: "mDNS `.local` ICE hostname disallowed by policy".to_owned(),
            });
        }
        return Ok(IceAddress::Mdns(raw_addr.to_ascii_lowercase()));
    }

    Err(WebRtcError::IcePolicyRejected {
        reason: format!("non-IP ICE address `{raw_addr}` rejected by SSRF policy"),
    })
}

fn is_valid_mdns_local_hostname(host: &str) -> bool {
    let Some(prefix) = host.strip_suffix(".local") else {
        return false;
    };
    !prefix.is_empty()
        && prefix.len() <= 63
        && prefix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        && !prefix.starts_with('-')
        && !prefix.ends_with('-')
}

fn check_ip_against_policy(ip: IpAddr, policy: &IcePolicy) -> Result<(), WebRtcError> {
    match ip {
        IpAddr::V4(v4) => check_ipv4_against_policy(v4, policy),
        IpAddr::V6(v6) => {
            if let Some(mapped_v4) = v6.to_ipv4_mapped() {
                return check_ipv4_against_policy(mapped_v4, policy);
            }
            check_ipv6_against_policy(v6, policy)
        }
    }
}

fn check_ipv4_against_policy(v4: Ipv4Addr, policy: &IcePolicy) -> Result<(), WebRtcError> {
    if v4.is_unspecified() {
        return Err(WebRtcError::IcePolicyRejected {
            reason: "unspecified IPv4 address 0.0.0.0 is forbidden".to_owned(),
        });
    }
    if v4.is_multicast() || v4.is_broadcast() {
        return Err(WebRtcError::IcePolicyRejected {
            reason: format!("multicast/broadcast IPv4 address {v4} is forbidden"),
        });
    }
    if v4.is_link_local() {
        return Err(WebRtcError::IcePolicyRejected {
            reason: format!("link-local/metadata IPv4 address {v4} blocked by SSRF policy"),
        });
    }
    let octets = v4.octets();
    let is_cgnat = octets[0] == 100 && (octets[1] & 0xC0) == 64;
    let is_reserved_or_doc = (octets[0] == 192 && octets[1] == 0 && octets[2] == 2)
        || (octets[0] == 198 && octets[1] == 51 && octets[2] == 100)
        || (octets[0] == 203 && octets[1] == 0 && octets[2] == 113)
        || (octets[0] == 198 && (octets[1] & 0xFE) == 18)
        || octets[0] >= 240;
    if is_cgnat || is_reserved_or_doc {
        return Err(WebRtcError::IcePolicyRejected {
            reason: format!("non-routable/CGNAT IPv4 address {v4} blocked by SSRF policy"),
        });
    }
    if v4.is_loopback() && !policy.allow_loopback_ips {
        return Err(WebRtcError::IcePolicyRejected {
            reason: format!("loopback IPv4 address {v4} blocked by SSRF policy"),
        });
    }
    if v4.is_private() && !policy.allow_private_ips {
        return Err(WebRtcError::IcePolicyRejected {
            reason: format!("private IPv4 address {v4} blocked by SSRF policy"),
        });
    }
    Ok(())
}

fn check_ipv6_against_policy(v6: Ipv6Addr, policy: &IcePolicy) -> Result<(), WebRtcError> {
    if v6.is_unspecified() {
        return Err(WebRtcError::IcePolicyRejected {
            reason: "unspecified IPv6 address :: is forbidden".to_owned(),
        });
    }
    if v6.is_multicast() {
        return Err(WebRtcError::IcePolicyRejected {
            reason: format!("multicast IPv6 address {v6} is forbidden"),
        });
    }
    if v6.is_unicast_link_local() {
        return Err(WebRtcError::IcePolicyRejected {
            reason: format!("link-local IPv6 address {v6} blocked by SSRF policy"),
        });
    }
    if v6.is_loopback() && !policy.allow_loopback_ips {
        return Err(WebRtcError::IcePolicyRejected {
            reason: format!("loopback IPv6 address {v6} blocked by SSRF policy"),
        });
    }
    if v6.is_unique_local() && !policy.allow_private_ips {
        return Err(WebRtcError::IcePolicyRejected {
            reason: format!("unique-local IPv6 address {v6} blocked by SSRF policy"),
        });
    }
    Ok(())
}

fn validate_ice_server_config(
    servers: &[IceServerConfig],
    policy: &IcePolicy,
) -> Result<(), WebRtcError> {
    if servers.len() > MAX_ICE_SERVERS_PER_PEER {
        return Err(WebRtcError::InvalidConfiguration {
            reason: format!(
                "iceServers count {} exceeds {MAX_ICE_SERVERS_PER_PEER}",
                servers.len()
            ),
        });
    }
    for server in servers {
        if server.urls.is_empty() || server.urls.len() > MAX_ICE_URLS_PER_SERVER {
            return Err(WebRtcError::InvalidConfiguration {
                reason: format!(
                    "ICE server URL count {} must be within 1..={MAX_ICE_URLS_PER_SERVER}",
                    server.urls.len()
                ),
            });
        }
        for raw_url in &server.urls {
            if raw_url.len() > 2048 || raw_url.bytes().any(|b| b < 0x20 || b == 0x7F) {
                return Err(WebRtcError::InvalidConfiguration {
                    reason: "invalid ICE server URL length or characters".to_owned(),
                });
            }
            let Some((scheme, rest)) = raw_url.split_once(':') else {
                return Err(WebRtcError::InvalidConfiguration {
                    reason: format!("ICE server URL `{raw_url}` missing scheme"),
                });
            };
            if !matches!(
                scheme.to_ascii_lowercase().as_str(),
                "stun" | "stuns" | "turn" | "turns"
            ) {
                return Err(WebRtcError::InvalidConfiguration {
                    reason: format!("unsupported ICE server scheme `{scheme}`"),
                });
            }
            let host_port = rest.split('?').next().unwrap_or("");
            if host_port.is_empty() {
                return Err(WebRtcError::InvalidConfiguration {
                    reason: format!("ICE server URL `{raw_url}` missing host"),
                });
            }
            let host = extract_ice_url_host(host_port);
            if let Ok(ip) = host.parse::<IpAddr>() {
                check_ip_against_policy(ip, policy)?;
            }
        }
    }
    Ok(())
}

fn extract_ice_url_host(host_port: &str) -> &str {
    if let Some(bracketed) = host_port.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    }
}

struct DataChannelEntry {
    id: DataChannelId,
    stream_id: u16,
    config: DataChannelConfig,
    state: DataChannelState,
    next_sequence: u64,
    inbox: VecDeque<DataChannelEvent>,
    async_sender: Option<mpsc::Sender<DataChannelEvent>>,
}

struct PeerConnectionEntry {
    id: PeerConnectionId,
    page_id: u64,
    config: PeerConnectionConfig,
    effective_policy: IcePolicy,
    signaling_state: SignalingState,
    ice_gathering_state: IceGatheringState,
    connection_state: PeerConnectionState,
    local_sdp: Option<ParsedSdp>,
    remote_sdp: Option<ParsedSdp>,
    ice_candidates: Vec<ParsedIceCandidate>,
    data_channels: HashMap<DataChannelId, DataChannelEntry>,
    used_stream_ids: HashSet<u16>,
    next_channel_id: u64,
    next_auto_stream_id: u16,
    paired_peer: Option<PeerConnectionId>,
    loopback_enabled: bool,
    peer_sender: Option<mpsc::Sender<WebRtcPeerEvent>>,
}

impl PeerConnectionEntry {
    fn allocate_stream_id(&mut self, requested: Option<u16>) -> Result<u16, WebRtcError> {
        if let Some(id) = requested {
            if id == RESERVED_SCTP_STREAM_ID {
                return Err(WebRtcError::InvalidDataChannelConfig {
                    reason: "SCTP stream id 65535 is reserved".to_owned(),
                });
            }
            if !self.used_stream_ids.insert(id) {
                return Err(WebRtcError::InvalidDataChannelConfig {
                    reason: format!("SCTP stream id {id} already in use"),
                });
            }
            return Ok(id);
        }

        while self.used_stream_ids.contains(&self.next_auto_stream_id)
            && self.next_auto_stream_id < RESERVED_SCTP_STREAM_ID
        {
            self.next_auto_stream_id = self.next_auto_stream_id.saturating_add(2);
        }
        let candidate = self.next_auto_stream_id;
        if candidate == RESERVED_SCTP_STREAM_ID || !self.used_stream_ids.insert(candidate) {
            return Err(WebRtcError::DataChannelCapacityExceeded {
                peer_id: self.id,
                limit: MAX_DATA_CHANNELS_PER_PEER,
            });
        }
        self.next_auto_stream_id = candidate.saturating_add(2);
        Ok(candidate)
    }
}

/// Process-1 WebRTC broker managing page-isolated peer connections, SDP
/// validation, ICE policy enforcement, `DataChannel` state machines, and
/// crash/close revocation.
#[derive(Debug)]
pub struct WebRtcBroker {
    default_ice_policy: IcePolicy,
    peers: HashMap<PeerConnectionId, PeerConnectionEntry>,
    page_peers: HashMap<u64, HashSet<PeerConnectionId>>,
    next_peer_id: u64,
}

impl fmt::Debug for PeerConnectionEntry {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("PeerConnectionEntry")
            .field("id", &self.id)
            .field("page_id", &self.page_id)
            .field("signaling_state", &self.signaling_state)
            .field("connection_state", &self.connection_state)
            .field("data_channels", &self.data_channels.len())
            .finish_non_exhaustive()
    }
}

impl Default for WebRtcBroker {
    fn default() -> Self {
        Self::new()
    }
}

impl WebRtcBroker {
    /// Creates a new broker with the default SSRF-hardened [`IcePolicy`].
    pub fn new() -> Self {
        Self::with_ice_policy(IcePolicy::default())
    }

    /// Creates a new broker enforcing `default_ice_policy` across all peers.
    pub fn with_ice_policy(default_ice_policy: IcePolicy) -> Self {
        Self {
            default_ice_policy,
            peers: HashMap::new(),
            page_peers: HashMap::new(),
            next_peer_id: 1,
        }
    }

    /// Returns the number of active peer connections across all pages.
    pub fn active_peer_count(&self) -> usize {
        self.peers.len()
    }

    /// Returns the number of active peer connections owned by `page_id`.
    pub fn page_peer_count(&self, page_id: u64) -> usize {
        self.page_peers.get(&page_id).map_or(0, HashSet::len)
    }

    /// Creates a new peer connection scoped to `page_id`.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] if `page_id == 0`, per-page or global peer limits
    /// are exceeded, or `config` contains invalid ICE server URLs or queue sizes.
    pub fn create_peer_connection(
        &mut self,
        page_id: u64,
        config: PeerConnectionConfig,
    ) -> Result<PeerConnectionId, WebRtcError> {
        validate_page_id(page_id)?;

        if self.peers.len() >= MAX_TOTAL_PEERS {
            return Err(WebRtcError::PeerCapacityExceeded {
                limit: MAX_TOTAL_PEERS,
            });
        }
        let current_page_count = self.page_peer_count(page_id);
        if current_page_count >= MAX_PEERS_PER_PAGE {
            return Err(WebRtcError::PeerCapacityExceeded {
                limit: MAX_PEERS_PER_PAGE,
            });
        }
        if config.event_queue_capacity == 0 || config.event_queue_capacity > 4096 {
            return Err(WebRtcError::InvalidConfiguration {
                reason: "event_queue_capacity must be within 1..=4096".to_owned(),
            });
        }

        let effective_policy = effective_ice_policy(&self.default_ice_policy, &config);
        validate_ice_server_config(&config.ice_servers, &effective_policy)?;

        let peer_id = PeerConnectionId::from_raw(self.next_peer_id)?;
        self.next_peer_id = self.next_peer_id.saturating_add(1);

        let entry = PeerConnectionEntry {
            id: peer_id,
            page_id,
            config,
            effective_policy,
            signaling_state: SignalingState::Stable,
            ice_gathering_state: IceGatheringState::New,
            connection_state: PeerConnectionState::New,
            local_sdp: None,
            remote_sdp: None,
            ice_candidates: Vec::new(),
            data_channels: HashMap::new(),
            used_stream_ids: HashSet::new(),
            next_channel_id: 1,
            next_auto_stream_id: 0,
            paired_peer: None,
            loopback_enabled: false,
            peer_sender: None,
        };

        self.peers.insert(peer_id, entry);
        self.page_peers.entry(page_id).or_default().insert(peer_id);
        Ok(peer_id)
    }

    /// Attaches an async bounded [`mpsc::Receiver<WebRtcPeerEvent>`] to a peer
    /// connection, replacing any prior receiver.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] if `page_id` is invalid, `peer_id` does not
    /// exist, or `peer_id` belongs to another page.
    pub fn subscribe_peer_events(
        &mut self,
        page_id: u64,
        peer_id: PeerConnectionId,
    ) -> Result<mpsc::Receiver<WebRtcPeerEvent>, WebRtcError> {
        let entry = self.peer_mut_for_page(page_id, peer_id)?;
        let (tx, rx) = mpsc::channel(entry.config.event_queue_capacity);
        entry.peer_sender = Some(tx);
        Ok(rx)
    }

    /// Validates and applies a local SDP description to `peer_id`.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] on cross-page access, closed peer, invalid SDP,
    /// or illegal signaling state transition.
    pub fn set_local_description(
        &mut self,
        page_id: u64,
        peer_id: PeerConnectionId,
        sdp_type: SdpType,
        raw_sdp: &str,
    ) -> Result<ParsedSdp, WebRtcError> {
        let parsed = validate_sdp(sdp_type, raw_sdp)?;
        let entry = self.peer_mut_for_page(page_id, peer_id)?;
        if entry.signaling_state == SignalingState::Closed {
            return Err(WebRtcError::PeerClosed(peer_id));
        }

        let next_state = next_signaling_state(entry.signaling_state, sdp_type, true)?;
        entry.signaling_state = next_state;
        if sdp_type == SdpType::Rollback {
            entry.local_sdp = None;
        } else {
            entry.local_sdp = Some(parsed.clone());
            if entry.ice_gathering_state == IceGatheringState::New {
                entry.ice_gathering_state = IceGatheringState::Gathering;
            }
        }
        emit_peer_event(
            entry,
            WebRtcPeerEvent::SignalingStateChanged {
                peer_id,
                state: next_state,
            },
        );
        Ok(parsed)
    }

    /// Validates and applies a remote SDP description to `peer_id`.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] on cross-page access, closed peer, invalid SDP,
    /// or illegal signaling state transition.
    pub fn set_remote_description(
        &mut self,
        page_id: u64,
        peer_id: PeerConnectionId,
        sdp_type: SdpType,
        raw_sdp: &str,
    ) -> Result<ParsedSdp, WebRtcError> {
        let parsed = validate_sdp(sdp_type, raw_sdp)?;
        let entry = self.peer_mut_for_page(page_id, peer_id)?;
        if entry.signaling_state == SignalingState::Closed {
            return Err(WebRtcError::PeerClosed(peer_id));
        }

        let next_state = next_signaling_state(entry.signaling_state, sdp_type, false)?;
        entry.signaling_state = next_state;
        if sdp_type == SdpType::Rollback {
            entry.remote_sdp = None;
        } else {
            entry.remote_sdp = Some(parsed.clone());
        }
        emit_peer_event(
            entry,
            WebRtcPeerEvent::SignalingStateChanged {
                peer_id,
                state: next_state,
            },
        );
        Ok(parsed)
    }

    /// Validates and records an ICE candidate for `peer_id` under the peer's
    /// effective [`IcePolicy`].
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] on cross-page access, closed peer, invalid or
    /// policy-blocked candidate, or candidate buffer overflow.
    pub fn add_ice_candidate(
        &mut self,
        page_id: u64,
        peer_id: PeerConnectionId,
        raw_candidate: &str,
        sdp_mid: Option<&str>,
        sdp_m_line_index: Option<u16>,
    ) -> Result<ParsedIceCandidate, WebRtcError> {
        let entry = self.peer_mut_for_page(page_id, peer_id)?;
        if entry.signaling_state == SignalingState::Closed {
            return Err(WebRtcError::PeerClosed(peer_id));
        }
        if entry.ice_candidates.len() >= MAX_BUFFERED_CANDIDATES_PER_PEER {
            return Err(WebRtcError::IceCandidateLimitExceeded {
                peer_id,
                limit: MAX_BUFFERED_CANDIDATES_PER_PEER,
            });
        }
        let parsed = validate_ice_candidate(
            raw_candidate,
            sdp_mid,
            sdp_m_line_index,
            &entry.effective_policy,
        )?;
        entry.ice_candidates.push(parsed.clone());
        emit_peer_event(
            entry,
            WebRtcPeerEvent::IceCandidateAccepted {
                peer_id,
                candidate: parsed.clone(),
            },
        );
        Ok(parsed)
    }

    /// Marks ICE gathering complete for `peer_id`.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] on cross-page access or closed/unknown peer.
    pub fn complete_ice_gathering(
        &mut self,
        page_id: u64,
        peer_id: PeerConnectionId,
    ) -> Result<(), WebRtcError> {
        let entry = self.peer_mut_for_page(page_id, peer_id)?;
        if entry.signaling_state == SignalingState::Closed {
            return Err(WebRtcError::PeerClosed(peer_id));
        }
        entry.ice_gathering_state = IceGatheringState::Complete;
        Ok(())
    }

    /// Enables self-loopback delivery on `peer_id`, allowing `DataChannel`s on
    /// `peer_id` to deliver messages directly back to their own inbox/receiver.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] on cross-page access or closed/unknown peer.
    pub fn enable_loopback(
        &mut self,
        page_id: u64,
        peer_id: PeerConnectionId,
    ) -> Result<(), WebRtcError> {
        let entry = self.peer_mut_for_page(page_id, peer_id)?;
        if entry.signaling_state == SignalingState::Closed {
            return Err(WebRtcError::PeerClosed(peer_id));
        }
        entry.loopback_enabled = true;
        entry.connection_state = PeerConnectionState::Connected;
        emit_peer_event(
            entry,
            WebRtcPeerEvent::ConnectionStateChanged {
                peer_id,
                state: PeerConnectionState::Connected,
            },
        );
        Ok(())
    }

    /// Connects two peers within the broker for in-process async `DataChannel`
    /// delivery across brokered peers.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] if either peer is unknown, closed, or does not
    /// belong to its declared page.
    pub fn pair_peers(
        &mut self,
        page_a: u64,
        peer_a: PeerConnectionId,
        page_b: u64,
        peer_b: PeerConnectionId,
    ) -> Result<(), WebRtcError> {
        if peer_a == peer_b {
            return self.enable_loopback(page_a, peer_a);
        }
        {
            let a = self.peer_for_page(page_a, peer_a)?;
            if a.signaling_state == SignalingState::Closed {
                return Err(WebRtcError::PeerClosed(peer_a));
            }
            let b = self.peer_for_page(page_b, peer_b)?;
            if b.signaling_state == SignalingState::Closed {
                return Err(WebRtcError::PeerClosed(peer_b));
            }
        }

        if let Some(a) = self.peers.get_mut(&peer_a) {
            a.paired_peer = Some(peer_b);
            a.connection_state = PeerConnectionState::Connected;
            emit_peer_event(
                a,
                WebRtcPeerEvent::ConnectionStateChanged {
                    peer_id: peer_a,
                    state: PeerConnectionState::Connected,
                },
            );
        }
        if let Some(b) = self.peers.get_mut(&peer_b) {
            b.paired_peer = Some(peer_a);
            b.connection_state = PeerConnectionState::Connected;
            emit_peer_event(
                b,
                WebRtcPeerEvent::ConnectionStateChanged {
                    peer_id: peer_b,
                    state: PeerConnectionState::Connected,
                },
            );
        }
        Ok(())
    }

    /// Creates a `DataChannel` on `peer_id` in `Connecting` (or `Open` when
    /// `peer_id` is already `Connected`).
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] on cross-page access, closed peer, invalid
    /// configuration, or `DataChannel` capacity exhaustion.
    pub fn create_data_channel(
        &mut self,
        page_id: u64,
        peer_id: PeerConnectionId,
        config: DataChannelConfig,
    ) -> Result<DataChannelId, WebRtcError> {
        config.validate()?;
        let entry = self.peer_mut_for_page(page_id, peer_id)?;
        if entry.signaling_state == SignalingState::Closed {
            return Err(WebRtcError::PeerClosed(peer_id));
        }
        if entry.data_channels.len() >= MAX_DATA_CHANNELS_PER_PEER {
            return Err(WebRtcError::DataChannelCapacityExceeded {
                peer_id,
                limit: MAX_DATA_CHANNELS_PER_PEER,
            });
        }

        let stream_id = entry.allocate_stream_id(config.id)?;
        let channel_id = DataChannelId::from_raw(entry.next_channel_id)?;
        entry.next_channel_id = entry.next_channel_id.saturating_add(1);

        let initial_state = if entry.connection_state == PeerConnectionState::Connected {
            DataChannelState::Open
        } else {
            DataChannelState::Connecting
        };
        let label = config.label.clone();

        entry.data_channels.insert(
            channel_id,
            DataChannelEntry {
                id: channel_id,
                stream_id,
                config,
                state: initial_state,
                next_sequence: 0,
                inbox: VecDeque::new(),
                async_sender: None,
            },
        );

        if initial_state == DataChannelState::Open {
            emit_peer_event(
                entry,
                WebRtcPeerEvent::DataChannel(DataChannelEvent::Opened {
                    peer_id,
                    channel_id,
                    label,
                }),
            );
        }

        Ok(channel_id)
    }

    /// Attaches an async [`mpsc::Receiver<DataChannelEvent>`] to a specific
    /// `DataChannel`.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] on cross-page access, unknown peer, or unknown
    /// `DataChannel`.
    pub fn subscribe_data_channel(
        &mut self,
        page_id: u64,
        peer_id: PeerConnectionId,
        channel_id: DataChannelId,
    ) -> Result<mpsc::Receiver<DataChannelEvent>, WebRtcError> {
        let entry = self.peer_mut_for_page(page_id, peer_id)?;
        let capacity = entry.config.event_queue_capacity;
        let channel =
            entry
                .data_channels
                .get_mut(&channel_id)
                .ok_or(WebRtcError::UnknownDataChannel {
                    peer_id,
                    channel_id,
                })?;
        let (tx, rx) = mpsc::channel(capacity);
        channel.async_sender = Some(tx);
        Ok(rx)
    }

    /// Transitions a `Connecting` `DataChannel` to `Open`.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] if the peer or channel is unknown or closed.
    pub fn open_data_channel(
        &mut self,
        page_id: u64,
        peer_id: PeerConnectionId,
        channel_id: DataChannelId,
    ) -> Result<(), WebRtcError> {
        let entry = self.peer_mut_for_page(page_id, peer_id)?;
        if entry.signaling_state == SignalingState::Closed {
            return Err(WebRtcError::PeerClosed(peer_id));
        }
        let channel =
            entry
                .data_channels
                .get_mut(&channel_id)
                .ok_or(WebRtcError::UnknownDataChannel {
                    peer_id,
                    channel_id,
                })?;
        if matches!(
            channel.state,
            DataChannelState::Closing | DataChannelState::Closed
        ) {
            return Err(WebRtcError::DataChannelNotOpen {
                channel_id,
                state: channel.state,
            });
        }
        if channel.state == DataChannelState::Open {
            return Ok(());
        }
        channel.state = DataChannelState::Open;
        let event = DataChannelEvent::Opened {
            peer_id,
            channel_id,
            label: channel.config.label.clone(),
        };
        if let Some(sender) = &channel.async_sender {
            let _ = sender.try_send(event.clone());
        }
        emit_peer_event(entry, WebRtcPeerEvent::DataChannel(event));
        Ok(())
    }

    /// Sends one message over an open `DataChannel`, enforcing
    /// `max_message_size` and delivering to loopback or paired remote peer.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] on cross-page access, closed peer, non-open
    /// channel, oversized payload, or full bounded delivery queue.
    pub fn send_data_channel_message(
        &mut self,
        page_id: u64,
        peer_id: PeerConnectionId,
        channel_id: DataChannelId,
        payload: DataChannelPayload,
    ) -> Result<u64, WebRtcError> {
        let (sequence, ordered, label, paired_peer, loopback, capacity) = {
            let entry = self.peer_mut_for_page(page_id, peer_id)?;
            if entry.signaling_state == SignalingState::Closed {
                return Err(WebRtcError::PeerClosed(peer_id));
            }
            let capacity = entry.config.event_queue_capacity;
            let paired_peer = entry.paired_peer;
            let loopback = entry.loopback_enabled;

            let channel = entry.data_channels.get_mut(&channel_id).ok_or(
                WebRtcError::UnknownDataChannel {
                    peer_id,
                    channel_id,
                },
            )?;

            if channel.state != DataChannelState::Open {
                return Err(WebRtcError::DataChannelNotOpen {
                    channel_id,
                    state: channel.state,
                });
            }
            if payload.len() > channel.config.max_message_size {
                return Err(WebRtcError::MessageTooLarge {
                    size: payload.len(),
                    max: channel.config.max_message_size,
                });
            }
            let seq = channel.next_sequence;
            channel.next_sequence = channel.next_sequence.saturating_add(1);
            (
                seq,
                channel.config.ordered,
                channel.config.label.clone(),
                paired_peer,
                loopback,
                capacity,
            )
        };

        if loopback {
            let entry = self.peer_mut_for_page(page_id, peer_id)?;
            let event = DataChannelEvent::Message {
                peer_id,
                channel_id,
                sequence,
                ordered,
                payload,
            };
            if let Some(channel) = entry.data_channels.get_mut(&channel_id) {
                deliver_to_channel(peer_id, capacity, channel, event.clone())?;
            }
            emit_peer_event(entry, WebRtcPeerEvent::DataChannel(event));
            return Ok(sequence);
        }

        if let Some(remote_peer_id) = paired_peer
            && let Some(remote_entry) = self.peers.get_mut(&remote_peer_id)
        {
            let remote_capacity = remote_entry.config.event_queue_capacity;
            let remote_channel_id = remote_entry
                .data_channels
                .iter()
                .find(|(_, ch)| ch.config.label == label && ch.state == DataChannelState::Open)
                .map(|(id, _)| *id);
            if let Some(target_channel_id) = remote_channel_id {
                let event = DataChannelEvent::Message {
                    peer_id: remote_peer_id,
                    channel_id: target_channel_id,
                    sequence,
                    ordered,
                    payload,
                };
                if let Some(target_channel) = remote_entry.data_channels.get_mut(&target_channel_id)
                {
                    deliver_to_channel(
                        remote_peer_id,
                        remote_capacity,
                        target_channel,
                        event.clone(),
                    )?;
                }
                emit_peer_event(remote_entry, WebRtcPeerEvent::DataChannel(event));
            }
        }

        Ok(sequence)
    }

    /// Drains the synchronous inbox for `channel_id`.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] on cross-page access, unknown peer, or unknown
    /// `DataChannel`.
    pub fn drain_data_channel_inbox(
        &mut self,
        page_id: u64,
        peer_id: PeerConnectionId,
        channel_id: DataChannelId,
    ) -> Result<Vec<DataChannelEvent>, WebRtcError> {
        let entry = self.peer_mut_for_page(page_id, peer_id)?;
        let channel =
            entry
                .data_channels
                .get_mut(&channel_id)
                .ok_or(WebRtcError::UnknownDataChannel {
                    peer_id,
                    channel_id,
                })?;
        Ok(channel.inbox.drain(..).collect())
    }

    /// Transitions a `DataChannel` to `Closed` and notifies subscribers.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] on cross-page access, unknown peer, or unknown
    /// `DataChannel`.
    pub fn close_data_channel(
        &mut self,
        page_id: u64,
        peer_id: PeerConnectionId,
        channel_id: DataChannelId,
    ) -> Result<(), WebRtcError> {
        let entry = self.peer_mut_for_page(page_id, peer_id)?;
        let channel =
            entry
                .data_channels
                .get_mut(&channel_id)
                .ok_or(WebRtcError::UnknownDataChannel {
                    peer_id,
                    channel_id,
                })?;
        if channel.state == DataChannelState::Closed {
            return Ok(());
        }
        channel.state = DataChannelState::Closing;
        channel.state = DataChannelState::Closed;
        let event = DataChannelEvent::Closed {
            peer_id,
            channel_id,
        };
        if let Some(sender) = channel.async_sender.take() {
            let _ = sender.try_send(event.clone());
        }
        emit_peer_event(entry, WebRtcPeerEvent::DataChannel(event));
        Ok(())
    }

    /// Closes a peer connection and detaches any paired peer.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] on cross-page access or unknown peer.
    pub fn close_peer_connection(
        &mut self,
        page_id: u64,
        peer_id: PeerConnectionId,
    ) -> Result<(), WebRtcError> {
        let paired_peer = {
            let entry = self.peer_mut_for_page(page_id, peer_id)?;
            close_entry_in_place(entry);
            entry.paired_peer.take()
        };
        if let Some(remote_id) = paired_peer
            && let Some(remote) = self.peers.get_mut(&remote_id)
            && remote.paired_peer == Some(peer_id)
        {
            remote.paired_peer = None;
            if remote.connection_state == PeerConnectionState::Connected {
                remote.connection_state = PeerConnectionState::Disconnected;
                emit_peer_event(
                    remote,
                    WebRtcPeerEvent::ConnectionStateChanged {
                        peer_id: remote_id,
                        state: PeerConnectionState::Disconnected,
                    },
                );
            }
        }
        Ok(())
    }

    /// Returns a read-only snapshot of `peer_id` for its owning `page_id`.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] on cross-page access or unknown peer.
    pub fn peer_snapshot(
        &self,
        page_id: u64,
        peer_id: PeerConnectionId,
    ) -> Result<PeerConnectionSnapshot, WebRtcError> {
        let entry = self.peer_for_page(page_id, peer_id)?;
        Ok(PeerConnectionSnapshot {
            id: entry.id,
            page_id: entry.page_id,
            signaling_state: entry.signaling_state,
            ice_gathering_state: entry.ice_gathering_state,
            connection_state: entry.connection_state,
            effective_transport_policy: entry.effective_policy.transport_policy,
            ice_candidate_count: entry.ice_candidates.len(),
            data_channel_count: entry.data_channels.len(),
            paired_peer: entry.paired_peer,
        })
    }

    /// Returns a read-only snapshot of a `DataChannel` for its owning `page_id`.
    ///
    /// # Errors
    ///
    /// Returns [`WebRtcError`] on cross-page access, unknown peer, or unknown
    /// `DataChannel`.
    pub fn data_channel_snapshot(
        &self,
        page_id: u64,
        peer_id: PeerConnectionId,
        channel_id: DataChannelId,
    ) -> Result<DataChannelSnapshot, WebRtcError> {
        let entry = self.peer_for_page(page_id, peer_id)?;
        let channel =
            entry
                .data_channels
                .get(&channel_id)
                .ok_or(WebRtcError::UnknownDataChannel {
                    peer_id,
                    channel_id,
                })?;
        Ok(DataChannelSnapshot {
            id: channel.id,
            stream_id: channel.stream_id,
            config: channel.config.clone(),
            state: channel.state,
            next_sequence: channel.next_sequence,
        })
    }

    /// Revokes and tears down all peer connections and `DataChannel`s owned by
    /// `page_id` (used on page close or Process-2 sandbox crash).
    pub fn revoke_page(&mut self, page_id: u64) -> PageRevocationReport {
        let Some(peer_ids) = self.page_peers.remove(&page_id) else {
            return PageRevocationReport {
                page_id,
                closed_peers: Vec::new(),
                closed_data_channels: 0,
            };
        };

        let mut closed_peers: Vec<PeerConnectionId> = peer_ids.into_iter().collect();
        closed_peers.sort_unstable();
        let mut closed_data_channels = 0usize;

        for &peer_id in &closed_peers {
            if let Some(mut entry) = self.peers.remove(&peer_id) {
                closed_data_channels += entry.data_channels.len();
                let paired = entry.paired_peer.take();
                close_entry_in_place(&mut entry);
                if let Some(remote_id) = paired
                    && let Some(remote) = self.peers.get_mut(&remote_id)
                    && remote.paired_peer == Some(peer_id)
                {
                    remote.paired_peer = None;
                    if remote.connection_state == PeerConnectionState::Connected {
                        remote.connection_state = PeerConnectionState::Disconnected;
                        emit_peer_event(
                            remote,
                            WebRtcPeerEvent::ConnectionStateChanged {
                                peer_id: remote_id,
                                state: PeerConnectionState::Disconnected,
                            },
                        );
                    }
                }
            }
        }

        PageRevocationReport {
            page_id,
            closed_peers,
            closed_data_channels,
        }
    }

    fn peer_for_page(
        &self,
        page_id: u64,
        peer_id: PeerConnectionId,
    ) -> Result<&PeerConnectionEntry, WebRtcError> {
        validate_page_id(page_id)?;
        let entry = self
            .peers
            .get(&peer_id)
            .ok_or(WebRtcError::UnknownPeer(peer_id))?;
        if entry.page_id != page_id {
            return Err(WebRtcError::CrossPageAccessDenied {
                caller_page_id: page_id,
                peer_id,
            });
        }
        Ok(entry)
    }

    fn peer_mut_for_page(
        &mut self,
        page_id: u64,
        peer_id: PeerConnectionId,
    ) -> Result<&mut PeerConnectionEntry, WebRtcError> {
        validate_page_id(page_id)?;
        let entry = self
            .peers
            .get_mut(&peer_id)
            .ok_or(WebRtcError::UnknownPeer(peer_id))?;
        if entry.page_id != page_id {
            return Err(WebRtcError::CrossPageAccessDenied {
                caller_page_id: page_id,
                peer_id,
            });
        }
        Ok(entry)
    }
}

fn validate_page_id(page_id: u64) -> Result<(), WebRtcError> {
    if page_id == 0 {
        return Err(WebRtcError::InvalidIdentifier { kind: "page_id" });
    }
    Ok(())
}

fn effective_ice_policy(broker_policy: &IcePolicy, config: &PeerConnectionConfig) -> IcePolicy {
    let mut effective = broker_policy.clone();
    if config.ice_transport_policy == IceTransportPolicy::Relay {
        effective.transport_policy = IceTransportPolicy::Relay;
        effective.allow_host_candidates = false;
        effective.allow_srflx_candidates = false;
        effective.allow_prflx_candidates = false;
    }
    effective
}

fn next_signaling_state(
    current: SignalingState,
    sdp_type: SdpType,
    is_local: bool,
) -> Result<SignalingState, WebRtcError> {
    let next = match (current, sdp_type, is_local) {
        (SignalingState::Stable | SignalingState::HaveLocalOffer, SdpType::Offer, true) => {
            SignalingState::HaveLocalOffer
        }
        (SignalingState::Stable | SignalingState::HaveRemoteOffer, SdpType::Offer, false) => {
            SignalingState::HaveRemoteOffer
        }
        (
            SignalingState::HaveRemoteOffer | SignalingState::HaveLocalPranswer,
            SdpType::Answer,
            true,
        )
        | (
            SignalingState::HaveLocalOffer | SignalingState::HaveRemotePranswer,
            SdpType::Answer,
            false,
        )
        | (
            SignalingState::HaveLocalOffer
            | SignalingState::HaveRemoteOffer
            | SignalingState::HaveLocalPranswer
            | SignalingState::HaveRemotePranswer,
            SdpType::Rollback,
            _,
        ) => SignalingState::Stable,
        (
            SignalingState::HaveRemoteOffer | SignalingState::HaveLocalPranswer,
            SdpType::Pranswer,
            true,
        ) => SignalingState::HaveLocalPranswer,
        (
            SignalingState::HaveLocalOffer | SignalingState::HaveRemotePranswer,
            SdpType::Pranswer,
            false,
        ) => SignalingState::HaveRemotePranswer,
        _ => {
            return Err(WebRtcError::InvalidSignalingTransition {
                current,
                sdp_type,
                is_local,
            });
        }
    };
    Ok(next)
}

fn deliver_to_channel(
    peer_id: PeerConnectionId,
    capacity: usize,
    channel: &mut DataChannelEntry,
    event: DataChannelEvent,
) -> Result<(), WebRtcError> {
    if let Some(sender) = &channel.async_sender {
        sender
            .try_send(event.clone())
            .map_err(|_| WebRtcError::QueueFull(peer_id))?;
    }
    if channel.inbox.len() >= capacity {
        return Err(WebRtcError::QueueFull(peer_id));
    }
    channel.inbox.push_back(event);
    Ok(())
}

fn emit_peer_event(entry: &mut PeerConnectionEntry, event: WebRtcPeerEvent) {
    if let Some(sender) = &entry.peer_sender {
        let _ = sender.try_send(event);
    }
}

fn close_entry_in_place(entry: &mut PeerConnectionEntry) {
    let peer_id = entry.id;
    entry.signaling_state = SignalingState::Closed;
    entry.connection_state = PeerConnectionState::Closed;
    let channel_ids: Vec<DataChannelId> = entry.data_channels.keys().copied().collect();
    for channel_id in channel_ids {
        if let Some(channel) = entry.data_channels.get_mut(&channel_id)
            && channel.state != DataChannelState::Closed
        {
            channel.state = DataChannelState::Closed;
            let event = DataChannelEvent::Closed {
                peer_id,
                channel_id,
            };
            if let Some(sender) = channel.async_sender.take() {
                let _ = sender.try_send(event.clone());
            }
            emit_peer_event(entry, WebRtcPeerEvent::DataChannel(event));
        }
    }
    if let Some(sender) = entry.peer_sender.take() {
        let _ = sender.try_send(WebRtcPeerEvent::Closed { peer_id });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_valid_sdp() -> String {
        [
            "v=0",
            "o=- 4611731400430051336 2 IN IP4 127.0.0.1",
            "s=-",
            "t=0 0",
            "a=group:BUNDLE 0",
            "m=application 9 UDP/DTLS/SCTP webrtc-datachannel",
            "c=IN IP4 0.0.0.0",
            "a=ice-ufrag:abcd",
            "a=ice-pwd:abcdefghijklmnopqrstuvwx",
            "a=fingerprint:sha-256 00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF",
            "a=setup:actpass",
            "a=mid:0",
            "a=sctp-port:5000",
            "a=max-message-size:262144",
            "",
        ]
        .join("\r\n")
    }

    #[test]
    fn validates_rfc_4566_8866_sdp_offer_answer_and_rollback() {
        let parsed = validate_sdp(SdpType::Offer, &sample_valid_sdp()).expect("valid SDP");
        assert_eq!(parsed.version, 0);
        assert_eq!(parsed.session_version, 2);
        assert_eq!(parsed.media_sections.len(), 1);
        assert_eq!(parsed.media_sections[0].kind, SdpMediaKind::Application);
        assert_eq!(parsed.media_sections[0].sctp_port, Some(5000));
        assert_eq!(parsed.media_sections[0].max_message_size, Some(262_144));

        let rollback = validate_sdp(SdpType::Rollback, "").expect("empty rollback");
        assert_eq!(rollback.media_sections.len(), 0);
    }

    #[test]
    fn rejects_malformed_and_oversized_sdp() {
        assert!(matches!(
            validate_sdp(SdpType::Offer, ""),
            Err(WebRtcError::InvalidSdp { .. })
        ));
        assert!(matches!(
            validate_sdp(SdpType::Rollback, "v=0\r\n"),
            Err(WebRtcError::InvalidSdp { .. })
        ));

        let oversized = "a".repeat(MAX_SDP_BYTES + 1);
        assert!(matches!(
            validate_sdp(SdpType::Offer, &oversized),
            Err(WebRtcError::InvalidSdp { .. })
        ));

        // Missing v=0
        let no_version =
            "o=- 1 1 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n";
        assert!(matches!(
            validate_sdp(SdpType::Offer, no_version),
            Err(WebRtcError::InvalidSdp { .. })
        ));

        // NUL byte injection
        let with_nul = format!("{}a=mid:0\0\r\n", sample_valid_sdp());
        assert!(matches!(
            validate_sdp(SdpType::Offer, &with_nul),
            Err(WebRtcError::InvalidSdp { .. })
        ));

        // Bad DTLS fingerprint length
        let bad_fp = sample_valid_sdp().replace(
            "00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF",
            "00:11:22",
        );
        assert!(matches!(
            validate_sdp(SdpType::Answer, &bad_fp),
            Err(WebRtcError::InvalidSdp { .. })
        ));

        // Missing ICE credentials on active media line
        let no_ice = [
            "v=0",
            "o=- 1 1 IN IP4 127.0.0.1",
            "s=-",
            "t=0 0",
            "m=audio 9 UDP/TLS/RTP/SAVPF 111",
            "a=fingerprint:sha-256 00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF",
        ]
        .join("\r\n");
        assert!(matches!(
            validate_sdp(SdpType::Offer, &no_ice),
            Err(WebRtcError::InvalidSdp { .. })
        ));
    }

    #[test]
    fn validates_ice_candidates_and_enforces_ssrf_and_transport_policy() {
        let default_policy = IcePolicy::default();

        // Public srflx IPv4 candidate succeeds.
        let ok = validate_ice_candidate(
            "candidate:842163049 1 udp 1677729535 198.51.101.42 54321 typ srflx raddr 198.51.101.42 rport 54321",
            Some("0"),
            Some(0),
            &default_policy,
        )
        .expect("public srflx candidate allowed");
        assert_eq!(ok.candidate_type, IceCandidateType::Srflx);
        assert_eq!(ok.port, 54321);

        // mDNS `.local` host candidate succeeds under default policy.
        let mdns = validate_ice_candidate(
            "candidate:1 1 udp 2122260223 a1b2c3d4-e5f6.local 40000 typ host",
            Some("0"),
            Some(0),
            &default_policy,
        )
        .expect("mDNS host candidate allowed");
        assert!(matches!(mdns.address, IceAddress::Mdns(_)));

        // Relay-only policy blocks host and srflx candidates, allows relay.
        let relay_only = IcePolicy::relay_only();
        assert!(matches!(
            validate_ice_candidate(
                "candidate:1 1 udp 2122260223 198.51.101.42 40000 typ host",
                None,
                None,
                &relay_only,
            ),
            Err(WebRtcError::IcePolicyRejected { .. })
        ));
        assert!(
            validate_ice_candidate(
                "candidate:2 1 udp 16777215 203.0.114.9 3478 typ relay raddr 198.51.101.42 rport 50000",
                None,
                None,
                &relay_only,
            )
            .is_ok()
        );

        // SSRF blocks cloud metadata (169.254.169.254), RFC1918, loopback, IPv4-mapped IPv6, and internal hostnames.
        for blocked in [
            "candidate:1 1 udp 100 169.254.169.254 80 typ host",
            "candidate:1 1 udp 100 10.0.0.5 5000 typ host",
            "candidate:1 1 udp 100 192.168.1.10 5000 typ host",
            "candidate:1 1 udp 100 127.0.0.1 5000 typ host",
            "candidate:1 1 udp 100 ::ffff:169.254.169.254 80 typ host",
            "candidate:1 1 udp 100 ::1 5000 typ host",
            "candidate:1 1 udp 100 metadata.google.internal 80 typ host",
        ] {
            assert!(
                matches!(
                    validate_ice_candidate(blocked, None, None, &default_policy),
                    Err(WebRtcError::IcePolicyRejected { .. })
                ),
                "expected SSRF rejection for `{blocked}`"
            );
        }

        // Oversized & malformed ICE candidates are rejected.
        let oversized = format!(
            "candidate:1 1 udp 100 198.51.101.42 5000 typ host {}",
            "x".repeat(MAX_ICE_CANDIDATE_BYTES)
        );
        assert!(matches!(
            validate_ice_candidate(&oversized, None, None, &default_policy),
            Err(WebRtcError::InvalidIceCandidate { .. })
        ));
        assert!(matches!(
            validate_ice_candidate("not-a-candidate", None, None, &default_policy),
            Err(WebRtcError::InvalidIceCandidate { .. })
        ));
        assert!(matches!(
            validate_ice_candidate(
                "candidate:1 1 tcp 100 198.51.101.42 9 typ host",
                None,
                None,
                &default_policy,
            ),
            Err(WebRtcError::InvalidIceCandidate { .. })
        ));
    }

    #[test]
    fn enforces_signaling_transitions_and_cross_page_isolation() {
        let mut broker = WebRtcBroker::new();
        let peer = broker
            .create_peer_connection(1, PeerConnectionConfig::default())
            .expect("peer on page 1");

        // Cross-page operations from page 2 must be denied.
        assert!(matches!(
            broker.peer_snapshot(2, peer),
            Err(WebRtcError::CrossPageAccessDenied {
                caller_page_id: 2,
                peer_id,
            }) if peer_id == peer
        ));
        assert!(matches!(
            broker.set_local_description(2, peer, SdpType::Offer, &sample_valid_sdp()),
            Err(WebRtcError::CrossPageAccessDenied { .. })
        ));
        assert!(matches!(
            broker.close_peer_connection(2, peer),
            Err(WebRtcError::CrossPageAccessDenied { .. })
        ));

        // Answer before offer is illegal.
        assert!(matches!(
            broker.set_local_description(1, peer, SdpType::Answer, &sample_valid_sdp()),
            Err(WebRtcError::InvalidSignalingTransition { .. })
        ));

        // Offer -> Answer transitions cleanly.
        broker
            .set_local_description(1, peer, SdpType::Offer, &sample_valid_sdp())
            .expect("local offer");
        assert_eq!(
            broker.peer_snapshot(1, peer).expect("snap").signaling_state,
            SignalingState::HaveLocalOffer
        );
        broker
            .set_remote_description(1, peer, SdpType::Answer, &sample_valid_sdp())
            .expect("remote answer");
        assert_eq!(
            broker.peer_snapshot(1, peer).expect("snap").signaling_state,
            SignalingState::Stable
        );
    }

    #[tokio::test]
    async fn data_channel_async_paired_peers_and_size_bounds() {
        let mut broker = WebRtcBroker::new();
        let peer_a = broker
            .create_peer_connection(10, PeerConnectionConfig::default())
            .expect("peer A");
        let peer_b = broker
            .create_peer_connection(10, PeerConnectionConfig::default())
            .expect("peer B");

        broker.pair_peers(10, peer_a, 10, peer_b).expect("pair");

        // Invalid DataChannel config checks: mutually exclusive reliability options.
        assert!(matches!(
            broker.create_data_channel(
                10,
                peer_a,
                DataChannelConfig {
                    max_packet_life_time: Some(100),
                    max_retransmits: Some(2),
                    ..DataChannelConfig::default()
                }
            ),
            Err(WebRtcError::InvalidDataChannelConfig { .. })
        ));

        let ch_a = broker
            .create_data_channel(
                10,
                peer_a,
                DataChannelConfig {
                    label: "chat".to_owned(),
                    ordered: false,
                    max_retransmits: Some(0),
                    max_message_size: 64,
                    ..DataChannelConfig::default()
                },
            )
            .expect("channel A");
        let ch_b = broker
            .create_data_channel(
                10,
                peer_b,
                DataChannelConfig {
                    label: "chat".to_owned(),
                    ordered: false,
                    max_retransmits: Some(0),
                    max_message_size: 64,
                    ..DataChannelConfig::default()
                },
            )
            .expect("channel B");

        let mut rx_b = broker
            .subscribe_data_channel(10, peer_b, ch_b)
            .expect("subscribe B");

        // Oversized message rejected cleanly.
        assert!(matches!(
            broker.send_data_channel_message(
                10,
                peer_a,
                ch_a,
                DataChannelPayload::Binary(Bytes::from(vec![0xAB; 65])),
            ),
            Err(WebRtcError::MessageTooLarge { size: 65, max: 64 })
        ));

        // Valid text message delivered asynchronously to paired peer B.
        let seq = broker
            .send_data_channel_message(
                10,
                peer_a,
                ch_a,
                DataChannelPayload::Text("hello monel".to_owned()),
            )
            .expect("send message");
        assert_eq!(seq, 0);

        let delivered = rx_b.recv().await.expect("async delivery on B");
        assert_eq!(
            delivered,
            DataChannelEvent::Message {
                peer_id: peer_b,
                channel_id: ch_b,
                sequence: 0,
                ordered: false,
                payload: DataChannelPayload::Text("hello monel".to_owned()),
            }
        );
    }

    #[test]
    fn data_channel_ordered_loopback_round_trip() {
        let mut broker = WebRtcBroker::new();
        let peer_loop = broker
            .create_peer_connection(11, PeerConnectionConfig::default())
            .expect("loopback peer");
        let ch_loop = broker
            .create_data_channel(
                11,
                peer_loop,
                DataChannelConfig {
                    label: "loop".to_owned(),
                    ordered: true,
                    ..DataChannelConfig::default()
                },
            )
            .expect("loop channel");
        // Cannot send while still Connecting.
        assert!(matches!(
            broker.send_data_channel_message(
                11,
                peer_loop,
                ch_loop,
                DataChannelPayload::Text("early".to_owned()),
            ),
            Err(WebRtcError::DataChannelNotOpen {
                state: DataChannelState::Connecting,
                ..
            })
        ));

        broker
            .enable_loopback(11, peer_loop)
            .expect("enable loopback");
        broker
            .open_data_channel(11, peer_loop, ch_loop)
            .expect("open loop channel");
        broker
            .send_data_channel_message(
                11,
                peer_loop,
                ch_loop,
                DataChannelPayload::Binary(Bytes::from_static(b"ping")),
            )
            .expect("loop send");
        let inbox = broker
            .drain_data_channel_inbox(11, peer_loop, ch_loop)
            .expect("drain inbox");
        assert_eq!(inbox.len(), 1);
        assert!(matches!(
            &inbox[0],
            DataChannelEvent::Message {
                ordered: true,
                payload: DataChannelPayload::Binary(b),
                ..
            } if b.as_ref() == b"ping"
        ));
    }

    #[tokio::test]
    async fn page_crash_revocation_cleans_up_peers_and_notifies_channels() {
        let mut broker = WebRtcBroker::new();
        let peer1 = broker
            .create_peer_connection(42, PeerConnectionConfig::default())
            .expect("page 42 peer 1");
        let peer2 = broker
            .create_peer_connection(42, PeerConnectionConfig::default())
            .expect("page 42 peer 2");
        let sibling_peer = broker
            .create_peer_connection(99, PeerConnectionConfig::default())
            .expect("page 99 sibling");

        broker
            .pair_peers(42, peer1, 99, sibling_peer)
            .expect("pair across pages via broker");
        broker.enable_loopback(42, peer2).expect("enable loopback");

        let ch1 = broker
            .create_data_channel(42, peer1, DataChannelConfig::default())
            .expect("ch1");
        let _ch2 = broker
            .create_data_channel(42, peer2, DataChannelConfig::default())
            .expect("ch2");

        let mut peer1_rx = broker.subscribe_peer_events(42, peer1).expect("peer1 rx");
        let mut ch1_rx = broker
            .subscribe_data_channel(42, peer1, ch1)
            .expect("ch1 rx");
        let mut sibling_rx = broker
            .subscribe_peer_events(99, sibling_peer)
            .expect("sibling rx");

        let report = broker.revoke_page(42);
        assert_eq!(report.page_id, 42);
        assert_eq!(report.closed_peers, vec![peer1, peer2]);
        assert_eq!(report.closed_data_channels, 2);
        assert_eq!(broker.page_peer_count(42), 0);
        assert_eq!(broker.active_peer_count(), 1);

        // Revoked peer and channel receivers observe closure and terminate.
        assert_eq!(
            ch1_rx.recv().await,
            Some(DataChannelEvent::Closed {
                peer_id: peer1,
                channel_id: ch1,
            })
        );
        assert_eq!(ch1_rx.recv().await, None);

        let mut saw_peer_closed = false;
        while let Some(ev) = peer1_rx.recv().await {
            if matches!(ev, WebRtcPeerEvent::Closed { peer_id } if peer_id == peer1) {
                saw_peer_closed = true;
            }
        }
        assert!(saw_peer_closed);

        // Sibling page remains alive, cleanly transitioned to Disconnected.
        let sibling_snap = broker
            .peer_snapshot(99, sibling_peer)
            .expect("sibling alive");
        assert_eq!(
            sibling_snap.connection_state,
            PeerConnectionState::Disconnected
        );
        assert_eq!(sibling_snap.paired_peer, None);
        assert_eq!(
            sibling_rx.recv().await,
            Some(WebRtcPeerEvent::ConnectionStateChanged {
                peer_id: sibling_peer,
                state: PeerConnectionState::Disconnected,
            })
        );
    }
}
