//! Streaming media, MSE byte-stream ingestion, and `WaterKit`-to-`Cherenkov`
//! video playback pipeline owned by the Monel `GPUProcess`.
//!
//! Architectural invariants enforced by this module:
//! - No independent HTTP or TLS client exists here. Media initialization and
//!   segment bytes arrive strictly through bounded typed byte-stream channels
//!   ([`MediaByteSink`] / [`MediaByteSource`]) fed by `monel-network`
//!   (`Hyper` + `rustls`), preserving `WebKit` cookie, cache, credential, and
//!   origin policy.
//! - Codec backend selection is fixed at compile time via [`MediaFormat`] and
//!   [`MediaDecoder`]: H.264 and H.265 remain strictly platform-hardware-only
//!   with typed errors on missing hardware support, while AV1 uses the
//!   supported `WaterKit` desktop software decode path.
//! - Decoded frames upload through [`SharedDeviceFrameUploader`] directly onto
//!   the single shared `wgpu::Device` owned by [`PageCompositor`] and are
//!   presented zero-copy onto a retained [`CompositorLayerId`] with zero
//!   post-upload CPU readback.

use std::collections::{BTreeMap, VecDeque};
use std::io::Write as _;
use std::num::NonZeroU16;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use cherenkov::FrameRate;
use cherenkov_gpu::interop::{
    ChromaSiting, FrameColor, Primaries, RgbAlpha, Transfer, YuvMatrix, YuvRange,
};
use thiserror::Error;
use tracing::{debug, info, trace, warn};
use waterkit_audio::{
    AacDecoderConfig, AacPacketDecoder, DecodedAudioFrame, EncodedAudioPacket, PacketAudioDecoder,
    StreamingAudioControl, StreamingAudioPlayer,
};
use waterkit_codec::{
    CicpColor, CodecError, CodecType, DecodePacket, DecodedFrame, DecodedPixelLayout, GpuFrame,
};
use waterkit_video::container::{
    CmafChunkDemuxer, CmafInitialization, Codec, EncodedSample, MediaTime, ProgressiveTrackReader,
    TimedMetadata, TrackInfo, TrackKind, probe_mp4_color_info,
};
use waterkit_video::{
    ColorPrimaries, ColorRange, MatrixCoefficients, TransferFunction, VideoColorInfo, VideoError,
};

use crate::compositor::{
    CompositorError, CompositorLayerId, CompositorTransaction, PageCompositor, RevokeProcessReport,
    WebContentProcessId,
};
use crate::{
    Av1, H264, H265, MediaDecoder, MediaFormat, SharedDeviceFrameUploader, probe_codec_available,
};

/// Mandatory upper bound on audio/video presentation drift (`100 ms`).
pub const MAX_AV_SYNC_DRIFT: Duration = Duration::from_millis(100);

/// Maximum supported forward playback rate multiplier.
pub const MAX_PLAYBACK_RATE: f64 = 16.0;

/// Default bounded byte capacity for [`MseSourceBuffer`] (32 MiB).
pub const DEFAULT_MSE_MAX_BYTES: usize = 32 * 1024 * 1024;

/// Default maximum number of buffered coded frames in [`MseSourceBuffer`].
pub const DEFAULT_MSE_MAX_CODED_FRAMES: usize = 4096;

/// Default maximum number of retained timed metadata (`emsg`) entries in
/// [`MseSourceBuffer`].
pub const DEFAULT_MSE_MAX_TIMED_METADATA: usize = 256;

/// Default maximum number of uploaded GPU frames queued ahead of presentation.
pub const DEFAULT_MAX_DECODED_GPU_FRAMES: usize = 16;

/// Adjacency tolerance used when merging buffered [`TimeRange`] intervals.
const TIME_RANGE_MERGE_TOLERANCE: Duration = Duration::from_millis(2);

/// Errors returned by streaming ingestion, MSE buffering, synchronization,
/// decoding, and compositor presentation.
#[derive(Debug, Error)]
pub enum StreamingError {
    /// A configuration or method parameter violated its domain invariants.
    #[error("invalid streaming media parameter: {0}")]
    InvalidParameter(&'static str),
    /// A requested playback rate was non-finite, non-positive, or out of range.
    #[error("invalid playback rate {0}: must be finite and in (0.0, {MAX_PLAYBACK_RATE}]")]
    InvalidPlaybackRate(f64),
    /// The bounded byte-stream channel rejected a chunk due to backpressure.
    #[error(
        "media byte channel backpressure: queued {queued_bytes} + incoming {incoming_bytes} exceeds limit {max_bytes}"
    )]
    ChannelBackpressure {
        /// Bytes currently queued in the channel.
        queued_bytes: usize,
        /// Incoming chunk byte length.
        incoming_bytes: usize,
        /// Configured byte capacity of the channel.
        max_bytes: usize,
    },
    /// The peer end of a bounded byte-stream channel disconnected.
    #[error("media byte channel closed")]
    ChannelClosed,
    /// Appending bytes would exceed [`MseSourceBuffer`] memory or frame limits
    /// even after evicting already-played frames.
    #[error(
        "MSE source buffer quota exceeded: current {current_bytes} + incoming {incoming_bytes} > max {max_bytes}"
    )]
    QuotaExceeded {
        /// Bytes currently retained in the buffer.
        current_bytes: usize,
        /// Incoming payload byte length.
        incoming_bytes: usize,
        /// Configured maximum byte capacity.
        max_bytes: usize,
    },
    /// The bounded decoded GPU frame queue is full.
    #[error("decoded GPU frame queue full: {queued_frames}/{max_frames}")]
    FrameQueueFull {
        /// Frames currently queued.
        queued_frames: usize,
        /// Configured queue limit.
        max_frames: usize,
    },
    /// Media segment bytes arrived before an initialization segment (`ftyp`/`moov`).
    #[error("CMAF media segment arrived before initialization segment")]
    MissingInitializationSegment,
    /// A parsed initialization segment contained no video track.
    #[error("initialization segment contains no video track")]
    MissingVideoTrack,
    /// The container video track codec did not match the pipeline's compile-time
    /// [`MediaFormat`] policy.
    #[error("container video codec {found:?} does not match pipeline format {expected}")]
    CodecMismatch {
        /// Compile-time format name required by the pipeline.
        expected: &'static str,
        /// Codec declared by the container track.
        found: Codec,
    },
    /// Decoding was requested before a decoder was opened or initialized.
    #[error("video decoder is not initialized")]
    DecoderNotInitialized,
    /// The owning `WebContent` process was revoked due to a crash or teardown.
    #[error("streaming pipeline owner process {0} has been revoked")]
    ProcessRevoked(WebContentProcessId),
    /// `WaterKit` container inspection or demuxing failed.
    #[error("video container error: {0}")]
    Container(#[from] VideoError),
    /// `WaterKit` codec initialization or decoding failed.
    #[error("video codec error: {0}")]
    Codec(#[from] CodecError),
    /// `PageCompositor` transaction or layer update failed.
    #[error("compositor error: {0}")]
    Compositor(#[from] CompositorError),
}

/// One typed byte chunk delivered from `monel-network` into the `GPUProcess`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaByteChunk {
    /// Raw container or segment bytes.
    pub bytes: Vec<u8>,
    /// Marks a timeline discontinuity (for example, after a seek or splice).
    pub discontinuity: bool,
    /// Signals end-of-stream after `bytes` are processed.
    pub end_of_stream: bool,
}

impl MediaByteChunk {
    /// Creates a standard contiguous media byte chunk.
    pub const fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            discontinuity: false,
            end_of_stream: false,
        }
    }

    /// Creates a media byte chunk starting a timeline discontinuity.
    pub const fn with_discontinuity(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            discontinuity: true,
            end_of_stream: false,
        }
    }

    /// Creates an end-of-stream marker chunk carrying no payload bytes.
    pub const fn end_of_stream() -> Self {
        Self {
            bytes: Vec::new(),
            discontinuity: false,
            end_of_stream: true,
        }
    }
}

/// Capacity bounds for a [`MediaByteSink`] / [`MediaByteSource`] channel pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaByteChannelConfig {
    /// Maximum number of queued chunks in the channel.
    pub max_chunks: usize,
    /// Maximum total bytes queued across all pending chunks.
    pub max_buffered_bytes: usize,
}

impl MediaByteChannelConfig {
    /// Creates a validated channel capacity configuration.
    pub const fn new(max_chunks: usize, max_buffered_bytes: usize) -> Self {
        Self {
            max_chunks,
            max_buffered_bytes,
        }
    }

    const fn validate(self) -> Result<(), StreamingError> {
        if self.max_chunks == 0 {
            return Err(StreamingError::InvalidParameter(
                "max_chunks must be greater than zero",
            ));
        }
        if self.max_buffered_bytes == 0 {
            return Err(StreamingError::InvalidParameter(
                "max_buffered_bytes must be greater than zero",
            ));
        }
        Ok(())
    }
}

impl Default for MediaByteChannelConfig {
    fn default() -> Self {
        Self {
            max_chunks: 64,
            max_buffered_bytes: 8 * 1024 * 1024,
        }
    }
}

#[derive(Debug)]
struct MediaByteChannelState {
    queued_bytes: AtomicUsize,
    end_of_stream: AtomicBool,
    max_buffered_bytes: usize,
}

/// Producer end of a bounded media byte stream fed by `monel-network`.
#[derive(Debug, Clone)]
pub struct MediaByteSink {
    sender: SyncSender<MediaByteChunk>,
    state: Arc<MediaByteChannelState>,
}

/// Consumer end of a bounded media byte stream owned by `GPUProcess`.
#[derive(Debug)]
pub struct MediaByteSource {
    receiver: Receiver<MediaByteChunk>,
    state: Arc<MediaByteChannelState>,
}

/// Creates a bounded typed byte-stream channel between `monel-network` and the
/// `GPUProcess` media pipeline.
///
/// # Errors
///
/// Returns [`StreamingError::InvalidParameter`] if either capacity limit is
/// zero.
pub fn media_byte_channel(
    config: MediaByteChannelConfig,
) -> Result<(MediaByteSink, MediaByteSource), StreamingError> {
    config.validate()?;
    let (sender, receiver) = mpsc::sync_channel(config.max_chunks);
    let state = Arc::new(MediaByteChannelState {
        queued_bytes: AtomicUsize::new(0),
        end_of_stream: AtomicBool::new(false),
        max_buffered_bytes: config.max_buffered_bytes,
    });
    Ok((
        MediaByteSink {
            sender,
            state: Arc::clone(&state),
        },
        MediaByteSource { receiver, state },
    ))
}

impl MediaByteSink {
    /// Attempts to enqueue raw media bytes without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::ChannelBackpressure`] if either the chunk or
    /// byte limit would be exceeded, or [`StreamingError::ChannelClosed`] if
    /// the consumer was dropped.
    pub fn try_send_bytes(&self, bytes: Vec<u8>) -> Result<(), StreamingError> {
        self.try_send_chunk(MediaByteChunk::new(bytes))
    }

    /// Attempts to enqueue a typed [`MediaByteChunk`] without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::ChannelBackpressure`] if the channel is full
    /// or byte budget would be exceeded, or [`StreamingError::ChannelClosed`]
    /// if the consumer was dropped.
    pub fn try_send_chunk(&self, chunk: MediaByteChunk) -> Result<(), StreamingError> {
        let incoming = chunk.bytes.len();
        let mut current = self.state.queued_bytes.load(Ordering::Acquire);
        loop {
            let Some(next) = current.checked_add(incoming) else {
                return Err(StreamingError::ChannelBackpressure {
                    queued_bytes: current,
                    incoming_bytes: incoming,
                    max_bytes: self.state.max_buffered_bytes,
                });
            };
            if next > self.state.max_buffered_bytes {
                return Err(StreamingError::ChannelBackpressure {
                    queued_bytes: current,
                    incoming_bytes: incoming,
                    max_bytes: self.state.max_buffered_bytes,
                });
            }
            match self.state.queued_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }

        match self.sender.try_send(chunk) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => {
                self.state
                    .queued_bytes
                    .fetch_sub(incoming, Ordering::AcqRel);
                Err(StreamingError::ChannelBackpressure {
                    queued_bytes: self.state.queued_bytes.load(Ordering::Acquire),
                    incoming_bytes: incoming,
                    max_bytes: self.state.max_buffered_bytes,
                })
            }
            Err(TrySendError::Disconnected(_)) => {
                self.state
                    .queued_bytes
                    .fetch_sub(incoming, Ordering::AcqRel);
                Err(StreamingError::ChannelClosed)
            }
        }
    }

    /// Signals end-of-stream to the consumer.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::ChannelBackpressure`] or
    /// [`StreamingError::ChannelClosed`] if the end-of-stream marker cannot be
    /// delivered.
    pub fn finish(&self) -> Result<(), StreamingError> {
        self.try_send_chunk(MediaByteChunk::end_of_stream())
    }

    /// Returns the number of bytes currently queued in the channel.
    pub fn queued_bytes(&self) -> usize {
        self.state.queued_bytes.load(Ordering::Acquire)
    }

    /// Returns the configured byte budget of the channel.
    pub fn max_buffered_bytes(&self) -> usize {
        self.state.max_buffered_bytes
    }
}

impl MediaByteSource {
    /// Polls the next queued media byte chunk without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::ChannelClosed`] when the producer has
    /// disconnected and no further chunks remain.
    pub fn try_recv(&self) -> Result<Option<MediaByteChunk>, StreamingError> {
        match self.receiver.try_recv() {
            Ok(chunk) => {
                self.state
                    .queued_bytes
                    .fetch_sub(chunk.bytes.len(), Ordering::AcqRel);
                if chunk.end_of_stream {
                    self.state.end_of_stream.store(true, Ordering::Release);
                }
                Ok(Some(chunk))
            }
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(StreamingError::ChannelClosed),
        }
    }

    /// Returns the number of bytes currently queued in the channel.
    pub fn queued_bytes(&self) -> usize {
        self.state.queued_bytes.load(Ordering::Acquire)
    }

    /// Returns whether an end-of-stream marker has been observed.
    pub fn is_end_of_stream(&self) -> bool {
        self.state.end_of_stream.load(Ordering::Acquire)
    }
}

/// Half-open media timeline range `[start, end)` represented in buffered media
/// reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeRange {
    /// Inclusive start timestamp.
    pub start: Duration,
    /// Exclusive end timestamp.
    pub end: Duration,
}

impl TimeRange {
    /// Creates a validated time range with `start <= end`.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::InvalidParameter`] if `end < start`.
    pub const fn new(start: Duration, end: Duration) -> Result<Self, StreamingError> {
        if end.as_nanos() < start.as_nanos() {
            return Err(StreamingError::InvalidParameter(
                "time range end must be greater than or equal to start",
            ));
        }
        Ok(Self { start, end })
    }

    /// Returns the covered duration `end - start`.
    pub const fn duration(self) -> Duration {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` when `timestamp` lies within `[start, end]`.
    pub fn contains(self, timestamp: Duration) -> bool {
        timestamp >= self.start && timestamp <= self.end
    }
}

/// MSE append mode determining how incoming segment timestamps map onto the
/// presentation timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MseAppendMode {
    /// Segments carry explicit container timestamps (`tfdt` / `trun`).
    #[default]
    Segments,
    /// Segments are concatenated contiguously from the current sequence cursor.
    Sequence,
}

/// Configuration bounds for [`MseSourceBuffer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MseBufferConfig {
    /// Hard upper bound on total buffered bytes (pending container bytes plus
    /// demuxed sample payloads).
    pub max_bytes: usize,
    /// Hard upper bound on total retained coded frames across tracks.
    pub max_coded_frames: usize,
    /// Hard upper bound on retained timed metadata (`emsg`) entries; oldest
    /// entries are evicted FIFO to prevent unbounded live-stream growth.
    pub max_timed_metadata: usize,
    /// Target fill ratio in `(0.0, 1.0]` used during memory-pressure eviction.
    pub eviction_target_ratio: f64,
    /// MSE append mode.
    pub append_mode: MseAppendMode,
    /// Presentation timestamp offset added to demuxed sample timestamps.
    pub timestamp_offset: Duration,
}

impl MseBufferConfig {
    /// Creates a bounded MSE buffer configuration with explicit byte and coded
    /// frame ceilings.
    pub const fn with_limits(max_bytes: usize, max_coded_frames: usize) -> Self {
        Self {
            max_bytes,
            max_coded_frames,
            max_timed_metadata: DEFAULT_MSE_MAX_TIMED_METADATA,
            eviction_target_ratio: 0.75,
            append_mode: MseAppendMode::Segments,
            timestamp_offset: Duration::ZERO,
        }
    }

    fn validate(self) -> Result<(), StreamingError> {
        if self.max_bytes == 0 {
            return Err(StreamingError::InvalidParameter(
                "MSE max_bytes must be greater than zero",
            ));
        }
        if self.max_coded_frames == 0 {
            return Err(StreamingError::InvalidParameter(
                "MSE max_coded_frames must be greater than zero",
            ));
        }
        if self.max_timed_metadata == 0 {
            return Err(StreamingError::InvalidParameter(
                "MSE max_timed_metadata must be greater than zero",
            ));
        }
        if !self.eviction_target_ratio.is_finite()
            || self.eviction_target_ratio <= 0.0
            || self.eviction_target_ratio > 1.0
        {
            return Err(StreamingError::InvalidParameter(
                "MSE eviction_target_ratio must be finite and within (0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

impl Default for MseBufferConfig {
    fn default() -> Self {
        Self::with_limits(DEFAULT_MSE_MAX_BYTES, DEFAULT_MSE_MAX_CODED_FRAMES)
    }
}

/// Summary of coded frames evicted from [`MseSourceBuffer`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EvictionReport {
    /// Number of coded video frames evicted.
    pub removed_video_frames: usize,
    /// Number of coded audio frames evicted.
    pub removed_audio_frames: usize,
    /// Total payload bytes freed.
    pub freed_bytes: usize,
}

impl EvictionReport {
    fn accumulate(&mut self, other: Self) {
        self.removed_video_frames = self
            .removed_video_frames
            .saturating_add(other.removed_video_frames);
        self.removed_audio_frames = self
            .removed_audio_frames
            .saturating_add(other.removed_audio_frames);
        self.freed_bytes = self.freed_bytes.saturating_add(other.freed_bytes);
    }
}

/// Summary returned after appending container bytes to [`MseSourceBuffer`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AppendReport {
    /// Number of tracks discovered if an initialization segment was parsed.
    pub initialized_tracks: usize,
    /// Number of coded video samples demuxed from the appended bytes.
    pub demuxed_video_samples: usize,
    /// Number of coded audio samples demuxed from the appended bytes.
    pub demuxed_audio_samples: usize,
    /// Number of timed metadata messages (`emsg`) extracted.
    pub demuxed_metadata: usize,
    /// Eviction performed automatically to keep memory within configured limits.
    pub eviction: EvictionReport,
}

impl AppendReport {
    fn accumulate(&mut self, other: Self) {
        if other.initialized_tracks > 0 {
            self.initialized_tracks = other.initialized_tracks;
        }
        self.demuxed_video_samples = self
            .demuxed_video_samples
            .saturating_add(other.demuxed_video_samples);
        self.demuxed_audio_samples = self
            .demuxed_audio_samples
            .saturating_add(other.demuxed_audio_samples);
        self.demuxed_metadata = self.demuxed_metadata.saturating_add(other.demuxed_metadata);
        self.eviction.accumulate(other.eviction);
    }
}

#[derive(Debug, Clone)]
struct BufferedSample {
    pts: Duration,
    duration: Duration,
    is_keyframe: bool,
    sample: EncodedSample,
    // An adaptive stream can append its next initialization long before
    // the read cursor reaches it. Share the description across that run.
    video_description: Option<Arc<TrackInfo>>,
}

impl BufferedSample {
    fn end_time(&self) -> Duration {
        self.pts.saturating_add(self.duration)
    }

    fn payload_bytes(&self) -> usize {
        self.sample.data().len()
    }
}

/// Bounded-memory MSE-style media segment buffer backed by `WaterKit`'s
/// `CmafInitialization` and `CmafChunkDemuxer`.
#[derive(Debug)]
pub struct MseSourceBuffer {
    config: MseBufferConfig,
    initialization: Option<CmafInitialization>,
    video_description: Option<Arc<TrackInfo>>,
    chunk_demuxer: Option<CmafChunkDemuxer>,
    pending_stream: Vec<u8>,
    pending_discontinuity: bool,
    video_samples: Vec<BufferedSample>,
    audio_samples: Vec<BufferedSample>,
    video_cursor: usize,
    audio_cursor: usize,
    timed_metadata: Vec<TimedMetadata>,
    buffered_ranges: Vec<TimeRange>,
    buffered_bytes: usize,
    playback_position_hint: Duration,
    video_sequence_cursor: Duration,
    audio_sequence_cursor: Duration,
}

impl MseSourceBuffer {
    /// Creates an empty bounded [`MseSourceBuffer`].
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::InvalidParameter`] when `config` contains zero
    /// or non-finite bounds.
    pub fn new(config: MseBufferConfig) -> Result<Self, StreamingError> {
        config.validate()?;
        Ok(Self {
            config,
            initialization: None,
            video_description: None,
            chunk_demuxer: None,
            pending_stream: Vec::new(),
            pending_discontinuity: false,
            video_samples: Vec::new(),
            audio_samples: Vec::new(),
            video_cursor: 0,
            audio_cursor: 0,
            timed_metadata: Vec::new(),
            buffered_ranges: Vec::new(),
            buffered_bytes: 0,
            playback_position_hint: Duration::ZERO,
            video_sequence_cursor: Duration::ZERO,
            audio_sequence_cursor: Duration::ZERO,
        })
    }

    /// Parses and installs a CMAF/fMP4 initialization segment (`ftyp` + `moov`).
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::Container`] if the initialization segment is
    /// malformed or declares no supported tracks, or
    /// [`StreamingError::QuotaExceeded`] if the segment exceeds `max_bytes`.
    pub fn append_init_segment(&mut self, data: &[u8]) -> Result<Vec<TrackInfo>, StreamingError> {
        if data.len() > self.config.max_bytes {
            return Err(StreamingError::QuotaExceeded {
                current_bytes: self.buffered_bytes,
                incoming_bytes: data.len(),
                max_bytes: self.config.max_bytes,
            });
        }
        let initialization = CmafInitialization::parse(data)?;
        let tracks = initialization.tracks().to_vec();
        self.chunk_demuxer = Some(CmafChunkDemuxer::new(initialization.clone()));
        self.initialization = Some(initialization);
        self.video_description = self.video_track().cloned().map(Arc::new);
        debug!(
            track_count = tracks.len(),
            "parsed CMAF initialization segment in MseSourceBuffer"
        );
        Ok(tracks)
    }

    /// Appends arbitrary ISO BMFF initialization or chunked CMAF media bytes
    /// into the buffer, enforcing strict bounded-memory capacity before
    /// retaining bytes.
    ///
    /// Complete initialization segments (`ftyp` + `moov`) and complete media
    /// fragments (`moof` + `mdat`) are demuxed immediately via `WaterKit`'s
    /// container parser. Incomplete trailing bytes stay queued until the next
    /// chunk arrives or [`Self::abort`] is called.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::QuotaExceeded`] when memory limits cannot be
    /// satisfied even after evicting already-played frames,
    /// [`StreamingError::MissingInitializationSegment`] when media fragments
    /// precede initialization, or [`StreamingError::Container`] on malformed
    /// ISO BMFF data.
    pub fn append_buffer(
        &mut self,
        data: &[u8],
        discontinuity: bool,
    ) -> Result<AppendReport, StreamingError> {
        let mut report = AppendReport::default();
        if data.is_empty() {
            self.pending_discontinuity |= discontinuity;
            return Ok(report);
        }

        report
            .eviction
            .accumulate(self.ensure_byte_capacity(data.len())?);
        self.pending_discontinuity |= discontinuity;
        self.pending_stream.extend_from_slice(data);
        self.buffered_bytes = self.buffered_bytes.saturating_add(data.len());

        self.drain_pending_stream(&mut report)?;
        Ok(report)
    }

    /// Drains all currently available chunks from a [`MediaByteSource`] fed by
    /// `monel-network` into this MSE buffer.
    ///
    /// # Errors
    ///
    /// Propagates byte-channel closure, quota, or container errors.
    pub fn ingest_from_source(
        &mut self,
        source: &MediaByteSource,
    ) -> Result<AppendReport, StreamingError> {
        let mut total = AppendReport::default();
        while let Some(chunk) = source.try_recv()? {
            if !chunk.bytes.is_empty() || chunk.discontinuity {
                let step = self.append_buffer(&chunk.bytes, chunk.discontinuity)?;
                total.accumulate(step);
            }
            if chunk.end_of_stream {
                break;
            }
        }
        Ok(total)
    }

    /// Directly appends one demuxed video sample while enforcing buffer quotas
    /// and updating buffered time ranges.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::QuotaExceeded`] or [`StreamingError::Container`]
    /// if the sample cannot be represented or exceeds buffer limits.
    pub fn push_video_sample(
        &mut self,
        sample: EncodedSample,
    ) -> Result<EvictionReport, StreamingError> {
        let eviction = self.ensure_batch_sample_capacity(1, sample.data().len())?;
        let buffered = self.wrap_sample(sample, true)?;
        let bytes = buffered.payload_bytes();
        self.video_samples.push(buffered);
        self.buffered_bytes = self.buffered_bytes.saturating_add(bytes);
        self.rebuild_buffered_ranges();
        Ok(eviction)
    }

    /// Directly appends one demuxed audio sample while enforcing buffer quotas
    /// and updating buffered time ranges.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::QuotaExceeded`] or [`StreamingError::Container`]
    /// if the sample cannot be represented or exceeds buffer limits.
    pub fn push_audio_sample(
        &mut self,
        sample: EncodedSample,
    ) -> Result<EvictionReport, StreamingError> {
        let eviction = self.ensure_batch_sample_capacity(1, sample.data().len())?;
        let buffered = self.wrap_sample(sample, false)?;
        let bytes = buffered.payload_bytes();
        self.audio_samples.push(buffered);
        self.buffered_bytes = self.buffered_bytes.saturating_add(bytes);
        self.rebuild_buffered_ranges();
        Ok(eviction)
    }

    /// Updates the current playback position hint used to identify already-played
    /// frames eligible for automatic eviction under memory pressure.
    pub const fn set_playback_position_hint(&mut self, position: Duration) {
        self.playback_position_hint = position;
    }

    /// Updates the MSE presentation timestamp offset added to newly appended
    /// samples (`SourceBuffer.timestampOffset`).
    pub const fn set_timestamp_offset(&mut self, offset: Duration) {
        self.config.timestamp_offset = offset;
    }

    /// Evicts all coded frames whose presentation interval ends at or before
    /// `cutoff`.
    pub fn evict_before(&mut self, cutoff: Duration) -> EvictionReport {
        let mut report = EvictionReport::default();

        let (removed_video, freed_video) =
            evict_samples_before(&mut self.video_samples, &mut self.video_cursor, cutoff);
        report.removed_video_frames = removed_video;
        report.freed_bytes = report.freed_bytes.saturating_add(freed_video);

        let (removed_audio, freed_audio) =
            evict_samples_before(&mut self.audio_samples, &mut self.audio_cursor, cutoff);
        report.removed_audio_frames = removed_audio;
        report.freed_bytes = report.freed_bytes.saturating_add(freed_audio);

        self.timed_metadata
            .retain(|meta| meta.presentation_time().saturating_add(meta.duration()) > cutoff);

        self.buffered_bytes = self.buffered_bytes.saturating_sub(report.freed_bytes);
        if report.removed_video_frames > 0 || report.removed_audio_frames > 0 {
            self.rebuild_buffered_ranges();
            debug!(
                removed_video = report.removed_video_frames,
                removed_audio = report.removed_audio_frames,
                freed_bytes = report.freed_bytes,
                remaining_bytes = self.buffered_bytes,
                "evicted played frames from MseSourceBuffer"
            );
        }
        report
    }

    /// Evicts buffered frames under memory pressure until `buffered_bytes` drops
    /// to or below `target_bytes`, evicting already-played frames strictly
    /// before `protected_position` first before touching future unplayed frames.
    pub fn evict_for_memory_pressure(
        &mut self,
        protected_position: Duration,
        target_bytes: usize,
    ) -> EvictionReport {
        let mut report = EvictionReport::default();
        if self.buffered_bytes <= target_bytes {
            return report;
        }

        // Phase 1: evict already-played frames strictly before `protected_position`.
        let played_eviction = self.evict_before(protected_position);
        report.accumulate(played_eviction);
        if self.buffered_bytes <= target_bytes {
            return report;
        }

        // Phase 2: evict furthest-future frames from the tail so active playback
        // around `protected_position` stays intact.
        while self.buffered_bytes > target_bytes {
            let can_drop_video = self.video_samples.len() > self.video_cursor.saturating_add(1)
                && self
                    .video_samples
                    .last()
                    .is_some_and(|sample| sample.pts > protected_position);
            if can_drop_video && let Some(removed) = self.video_samples.pop() {
                let bytes = removed.payload_bytes();
                self.buffered_bytes = self.buffered_bytes.saturating_sub(bytes);
                report.removed_video_frames = report.removed_video_frames.saturating_add(1);
                report.freed_bytes = report.freed_bytes.saturating_add(bytes);
                continue;
            }
            let can_drop_audio = self.audio_samples.len() > self.audio_cursor.saturating_add(1)
                && self
                    .audio_samples
                    .last()
                    .is_some_and(|sample| sample.pts > protected_position);
            if can_drop_audio && let Some(removed) = self.audio_samples.pop() {
                let bytes = removed.payload_bytes();
                self.buffered_bytes = self.buffered_bytes.saturating_sub(bytes);
                report.removed_audio_frames = report.removed_audio_frames.saturating_add(1);
                report.freed_bytes = report.freed_bytes.saturating_add(bytes);
                continue;
            }
            break;
        }

        if report.removed_video_frames > 0 || report.removed_audio_frames > 0 {
            self.rebuild_buffered_ranges();
        }
        report
    }

    /// Removes buffered frames overlapping `[start, end)` (MSE `SourceBuffer.remove`).
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::InvalidParameter`] if `end < start`.
    pub fn remove_range(
        &mut self,
        start: Duration,
        end: Duration,
    ) -> Result<EvictionReport, StreamingError> {
        let _ = TimeRange::new(start, end)?;
        let mut report = EvictionReport::default();

        let (removed_video, freed_video) =
            remove_samples_in_range(&mut self.video_samples, &mut self.video_cursor, start, end);
        report.removed_video_frames = removed_video;
        report.freed_bytes = report.freed_bytes.saturating_add(freed_video);

        let (removed_audio, freed_audio) =
            remove_samples_in_range(&mut self.audio_samples, &mut self.audio_cursor, start, end);
        report.removed_audio_frames = removed_audio;
        report.freed_bytes = report.freed_bytes.saturating_add(freed_audio);

        self.buffered_bytes = self.buffered_bytes.saturating_sub(report.freed_bytes);
        if report.removed_video_frames > 0 || report.removed_audio_frames > 0 {
            self.rebuild_buffered_ranges();
        }
        Ok(report)
    }

    /// Discards any incomplete trailing parser bytes and resets the incremental
    /// chunk demuxer while preserving parsed initialization metadata and already
    /// buffered coded frames (MSE `SourceBuffer.abort`).
    pub fn abort(&mut self) {
        let discarded = self.pending_stream.len();
        self.pending_stream.clear();
        self.pending_discontinuity = false;
        self.buffered_bytes = self.buffered_bytes.saturating_sub(discarded);
        self.chunk_demuxer = self.initialization.clone().map(CmafChunkDemuxer::new);
        debug!(
            discarded_bytes = discarded,
            "aborted MseSourceBuffer append parser"
        );
    }

    /// Discards all buffered frames, timed metadata, and partial parser bytes.
    pub fn clear(&mut self) {
        self.pending_stream.clear();
        self.pending_discontinuity = false;
        self.video_samples.clear();
        self.audio_samples.clear();
        self.video_cursor = 0;
        self.audio_cursor = 0;
        self.timed_metadata.clear();
        self.buffered_ranges.clear();
        self.buffered_bytes = 0;
        self.video_sequence_cursor = Duration::ZERO;
        self.audio_sequence_cursor = Duration::ZERO;
        self.chunk_demuxer = self.initialization.clone().map(CmafChunkDemuxer::new);
    }

    /// Repositions the sample read cursors to the nearest keyframe at or before
    /// `target` so decoding can resume cleanly after a seek.
    ///
    /// Returns the presentation timestamp of the selected keyframe when buffered
    /// video covers `target`, or `None` when no buffered video samples exist.
    pub fn seek_to(&mut self, target: Duration) -> Option<Duration> {
        // Seeking moves the playback cursors. Only an explicit SourceBuffer
        // abort can discard a fragment split across append calls.
        self.playback_position_hint = target;

        self.seek_audio(target);
        self.seek_video(target)
    }

    fn seek_audio(&mut self, target: Duration) {
        self.audio_cursor = self
            .audio_samples
            .iter()
            .position(|sample| sample.end_time() > target)
            .unwrap_or(self.audio_samples.len());
    }

    fn seek_video(&mut self, target: Duration) -> Option<Duration> {
        if self.video_samples.is_empty() {
            self.video_cursor = 0;
            return None;
        }

        // A new rendition can repeat a keyframe before the rest of its
        // fragment arrives. Prefer a group that can actually decode the
        // target, then the nearest keyframe and the most recent append.
        let keyframe_index = self
            .video_samples
            .iter()
            .enumerate()
            .filter(|(_, sample)| sample.is_keyframe && sample.pts <= target)
            .max_by_key(|(index, sample)| {
                (self.covering_picture(*index, target).is_some(), sample.pts)
            })
            .map_or(0, |(index, _)| index);

        self.video_cursor = keyframe_index;
        Some(self.video_samples[keyframe_index].pts)
    }

    // Restrict the search to this decode group. Presentation timestamps
    // within the group can be reordered by B-frames.
    fn covering_picture(&self, start: usize, target: Duration) -> Option<Duration> {
        self.video_samples[start..]
            .chunk_by(|_, next| !next.is_keyframe)
            .next()?
            .iter()
            .filter(|sample| sample.pts <= target && target < sample.end_time())
            .map(|sample| sample.pts)
            .max()
    }

    fn seek_picture_start(&self, target: Duration) -> Option<Duration> {
        self.covering_picture(self.video_cursor, target)
            .or_else(|| {
                // A composition offset can delay the first picture even
                // when decoding starts at zero. Do not jump a missing run.
                let first = self.video_samples.first()?;
                (target < first.pts
                    && first.sample.decode_time().ticks() == 0
                    && first.sample.presentation_time().to_duration().ok() == Some(first.pts))
                .then_some(first.pts)
            })
    }

    /// Advances the video read cursor and returns the next coded video sample
    /// together with its effective MSE presentation timestamp (reflecting
    /// `timestamp_offset` and `MseAppendMode::Sequence` when configured).
    ///
    /// Cloning [`EncodedSample`] shares its underlying `Bytes` payload without
    /// copying compressed frame data, while retaining the sample in the MSE
    /// buffer for backwards seeking until evicted.
    pub fn next_video_sample_with_pts(&mut self) -> Option<(EncodedSample, Duration)> {
        let entry = self.video_samples.get(self.video_cursor)?;
        self.video_cursor = self.video_cursor.saturating_add(1);
        Some((entry.sample.clone(), entry.pts))
    }

    /// Advances the video read cursor and returns the next coded video sample.
    ///
    /// Cloning [`EncodedSample`] shares its underlying `Bytes` payload without
    /// copying compressed frame data, while retaining the sample in the MSE
    /// buffer for backwards seeking until evicted.
    pub fn next_video_sample(&mut self) -> Option<EncodedSample> {
        self.next_video_sample_with_pts().map(|(sample, _)| sample)
    }

    /// Peeks at the next unread coded video sample without advancing the cursor.
    pub fn peek_next_video_sample(&self) -> Option<&EncodedSample> {
        self.video_samples
            .get(self.video_cursor)
            .map(|entry| &entry.sample)
    }

    /// Advances the audio read cursor and returns the next coded audio sample
    /// together with its effective MSE presentation timestamp.
    pub fn next_audio_sample_with_pts(&mut self) -> Option<(EncodedSample, Duration)> {
        let entry = self.audio_samples.get(self.audio_cursor)?;
        self.audio_cursor = self.audio_cursor.saturating_add(1);
        Some((entry.sample.clone(), entry.pts))
    }

    /// Advances the audio read cursor and returns the next coded audio sample.
    pub fn next_audio_sample(&mut self) -> Option<EncodedSample> {
        self.next_audio_sample_with_pts().map(|(sample, _)| sample)
    }

    /// Returns the coalesced, sorted buffered media [`TimeRange`] intervals.
    pub fn buffered_ranges(&self) -> &[TimeRange] {
        &self.buffered_ranges
    }

    /// Returns total bytes currently held by pending parser data and buffered
    /// coded samples.
    pub const fn buffered_bytes(&self) -> usize {
        self.buffered_bytes
    }

    /// Returns the configured hard memory ceiling in bytes.
    pub const fn max_bytes(&self) -> usize {
        self.config.max_bytes
    }

    /// Returns the total number of retained coded video samples.
    pub const fn video_sample_count(&self) -> usize {
        self.video_samples.len()
    }

    /// Returns the total number of retained coded audio samples.
    pub const fn audio_sample_count(&self) -> usize {
        self.audio_samples.len()
    }

    /// Returns the number of unread coded video samples ahead of the read cursor.
    pub const fn remaining_video_samples(&self) -> usize {
        self.video_samples.len().saturating_sub(self.video_cursor)
    }

    /// Returns whether a CMAF initialization segment has been parsed.
    pub const fn is_initialized(&self) -> bool {
        self.initialization.is_some()
    }

    /// Returns all tracks declared by the latest parsed initialization segment.
    pub fn tracks(&self) -> &[TrackInfo] {
        self.initialization
            .as_ref()
            .map_or(&[], CmafInitialization::tracks)
    }

    /// Returns the primary video track from the parsed initialization segment.
    pub fn video_track(&self) -> Option<&TrackInfo> {
        self.tracks()
            .iter()
            .find(|track| track.kind() == TrackKind::Video)
    }

    /// Returns the primary audio track from the parsed initialization segment.
    pub fn audio_track(&self) -> Option<&TrackInfo> {
        self.tracks()
            .iter()
            .find(|track| track.kind() == TrackKind::Audio)
    }

    /// Returns timed metadata (`emsg`) extracted from appended CMAF segments.
    pub fn timed_metadata(&self) -> &[TimedMetadata] {
        &self.timed_metadata
    }

    fn ensure_byte_capacity(
        &mut self,
        incoming_bytes: usize,
    ) -> Result<EvictionReport, StreamingError> {
        let mut eviction = EvictionReport::default();
        if self.buffered_bytes.saturating_add(incoming_bytes) <= self.config.max_bytes {
            return Ok(eviction);
        }

        let target = self
            .eviction_target_bytes()
            .min(self.config.max_bytes.saturating_sub(incoming_bytes));
        eviction.accumulate(self.evict_before(self.playback_position_hint));
        if self.buffered_bytes.saturating_add(incoming_bytes) > self.config.max_bytes {
            // Also evict already-consumed video/audio samples strictly behind the cursor.
            eviction.accumulate(self.evict_consumed_samples(target));
        }

        if self.buffered_bytes.saturating_add(incoming_bytes) > self.config.max_bytes {
            return Err(StreamingError::QuotaExceeded {
                current_bytes: self.buffered_bytes,
                incoming_bytes,
                max_bytes: self.config.max_bytes,
            });
        }
        Ok(eviction)
    }

    fn ensure_batch_sample_capacity(
        &mut self,
        incoming_frames: usize,
        incoming_bytes: usize,
    ) -> Result<EvictionReport, StreamingError> {
        let mut eviction = self.ensure_byte_capacity(incoming_bytes)?;
        let total_frames = self
            .video_samples
            .len()
            .saturating_add(self.audio_samples.len());
        if total_frames.saturating_add(incoming_frames) > self.config.max_coded_frames {
            eviction.accumulate(self.evict_before(self.playback_position_hint));
            let after_evict = self
                .video_samples
                .len()
                .saturating_add(self.audio_samples.len());
            if after_evict.saturating_add(incoming_frames) > self.config.max_coded_frames {
                eviction.accumulate(self.evict_consumed_samples(0));
            }
            let final_frames = self
                .video_samples
                .len()
                .saturating_add(self.audio_samples.len());
            if final_frames.saturating_add(incoming_frames) > self.config.max_coded_frames {
                return Err(StreamingError::QuotaExceeded {
                    current_bytes: self.buffered_bytes,
                    incoming_bytes,
                    max_bytes: self.config.max_bytes,
                });
            }
        }
        Ok(eviction)
    }

    fn push_timed_metadata(&mut self, metadata: Vec<TimedMetadata>) {
        if metadata.is_empty() {
            return;
        }
        self.timed_metadata.extend(metadata);
        if self.timed_metadata.len() > self.config.max_timed_metadata {
            let excess = self
                .timed_metadata
                .len()
                .saturating_sub(self.config.max_timed_metadata);
            self.timed_metadata.drain(..excess);
        }
    }

    fn evict_consumed_samples(&mut self, target_bytes: usize) -> EvictionReport {
        let mut report = EvictionReport::default();
        if self.video_cursor > 0 && self.buffered_bytes > target_bytes {
            let drained: Vec<BufferedSample> =
                self.video_samples.drain(..self.video_cursor).collect();
            let freed: usize = drained.iter().map(BufferedSample::payload_bytes).sum();
            report.removed_video_frames = drained.len();
            report.freed_bytes = report.freed_bytes.saturating_add(freed);
            self.video_cursor = 0;
            self.buffered_bytes = self.buffered_bytes.saturating_sub(freed);
        }
        if self.audio_cursor > 0 && self.buffered_bytes > target_bytes {
            let drained: Vec<BufferedSample> =
                self.audio_samples.drain(..self.audio_cursor).collect();
            let freed: usize = drained.iter().map(BufferedSample::payload_bytes).sum();
            report.removed_audio_frames = drained.len();
            report.freed_bytes = report.freed_bytes.saturating_add(freed);
            self.audio_cursor = 0;
            self.buffered_bytes = self.buffered_bytes.saturating_sub(freed);
        }
        if report.removed_video_frames > 0 || report.removed_audio_frames > 0 {
            self.rebuild_buffered_ranges();
        }
        report
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn eviction_target_bytes(&self) -> usize {
        let target = (self.config.max_bytes as f64 * self.config.eviction_target_ratio).floor();
        (target as usize).min(self.config.max_bytes)
    }

    // A retry of an already buffered fragment must not replay its pictures
    // at the live tail. Sequence appends deliberately assign fresh timestamps.
    fn repeats_video_fragment(
        &self,
        staged: &[(TrackKind, EncodedSample)],
    ) -> Result<bool, StreamingError> {
        if self.config.append_mode != MseAppendMode::Segments {
            return Ok(false);
        }
        let video = staged
            .iter()
            .filter_map(|(kind, sample)| (*kind == TrackKind::Video).then_some(sample));
        let Some(first) = video.clone().next() else {
            return Ok(false);
        };
        let start = first
            .presentation_time()
            .to_duration()?
            .saturating_add(self.config.timestamp_offset);
        let Some(index) = self.video_samples.iter().position(|s| s.pts == start) else {
            return Ok(false);
        };
        let mut existing = self.video_samples[index..].iter();
        for sample in video {
            let Some(entry) = existing.next() else {
                return Ok(false);
            };
            if entry.sample != *sample || entry.video_description != self.video_description {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn drain_pending_stream(&mut self, report: &mut AppendReport) -> Result<(), StreamingError> {
        while let Some(action) = classify_next_isobmff_unit(&self.pending_stream)? {
            match action {
                IsobmffUnit::Skip(length) => {
                    self.consume_pending_prefix(length);
                }
                IsobmffUnit::Initialization(length) => {
                    let init_bytes: Vec<u8> = self.pending_stream.drain(..length).collect();
                    self.buffered_bytes = self.buffered_bytes.saturating_sub(length);
                    let tracks = self.append_init_segment(&init_bytes)?;
                    report.initialized_tracks = tracks.len();
                }
                IsobmffUnit::MediaChunk(length) => {
                    if self.chunk_demuxer.is_none() {
                        return Err(StreamingError::MissingInitializationSegment);
                    }
                    let chunk_bytes: Vec<u8> = self.pending_stream.drain(..length).collect();
                    self.buffered_bytes = self.buffered_bytes.saturating_sub(length);
                    let discontinuity = std::mem::take(&mut self.pending_discontinuity);
                    let demuxed = self
                        .chunk_demuxer
                        .as_mut()
                        .ok_or(StreamingError::MissingInitializationSegment)?
                        .feed(&chunk_bytes, discontinuity)?;
                    let (samples, metadata) = demuxed.into_parts();
                    let track_kinds: Vec<(u32, TrackKind)> = self
                        .tracks()
                        .iter()
                        .map(|track| (track.id().get(), track.kind()))
                        .collect();

                    // Classify all samples in the fragment and validate capacity
                    // for the entire fragment atomically before mutating state.
                    let mut staged: Vec<(TrackKind, EncodedSample)> =
                        Vec::with_capacity(samples.len());
                    for sample in samples {
                        let kind = track_kinds.iter().find_map(|&(id, kind)| {
                            (id == sample.track_id().get()).then_some(kind)
                        });
                        if let Some(kind @ (TrackKind::Video | TrackKind::Audio)) = kind {
                            staged.push((kind, sample));
                        }
                    }

                    if self.repeats_video_fragment(&staged)? {
                        let before = staged.len();
                        staged.retain(|(kind, _)| *kind != TrackKind::Video);
                        report.demuxed_video_samples += before - staged.len();
                    }
                    let total_payload_bytes =
                        staged.iter().map(|(_, sample)| sample.data().len()).sum();
                    let batch_eviction =
                        self.ensure_batch_sample_capacity(staged.len(), total_payload_bytes)?;
                    report.eviction.accumulate(batch_eviction);

                    report.demuxed_metadata =
                        report.demuxed_metadata.saturating_add(metadata.len());
                    self.push_timed_metadata(metadata);

                    let video_start = self.video_samples.len();
                    let mut inserted_any = false;
                    for (kind, sample) in staged {
                        match kind {
                            TrackKind::Video => {
                                let buffered = self.wrap_sample(sample, true)?;
                                let bytes = buffered.payload_bytes();
                                self.video_samples.push(buffered);
                                self.buffered_bytes = self.buffered_bytes.saturating_add(bytes);
                                report.demuxed_video_samples =
                                    report.demuxed_video_samples.saturating_add(1);
                                inserted_any = true;
                            }
                            TrackKind::Audio => {
                                let buffered = self.wrap_sample(sample, false)?;
                                let bytes = buffered.payload_bytes();
                                self.audio_samples.push(buffered);
                                self.buffered_bytes = self.buffered_bytes.saturating_add(bytes);
                                report.demuxed_audio_samples =
                                    report.demuxed_audio_samples.saturating_add(1);
                                inserted_any = true;
                            }
                            TrackKind::Subtitle | TrackKind::Metadata => {}
                        }
                    }
                    if inserted_any {
                        self.place_video_fragment(video_start);
                        self.rebuild_buffered_ranges();
                    }
                }
            }
        }
        Ok(())
    }

    // A seek can fill a hole before a buffered keyframe. Move the entire
    // fragment together so its internal decode order survives B-frames.
    fn place_video_fragment(&mut self, start: usize) {
        let Some(first) = self.video_samples.get(start) else {
            return;
        };
        let preceding = &self.video_samples[..start];
        if !first.is_keyframe || preceding.last().is_none_or(|last| last.pts <= first.pts) {
            return;
        }
        if let Some(index) = preceding
            .iter()
            .position(|s| s.is_keyframe && s.pts > first.pts)
        {
            let count = self.video_samples.len() - start;
            self.video_samples[index..].rotate_right(count);
            if index < self.video_cursor {
                self.video_cursor += count;
            }
        }
    }

    fn consume_pending_prefix(&mut self, length: usize) {
        self.pending_stream.drain(..length);
        self.buffered_bytes = self.buffered_bytes.saturating_sub(length);
    }

    fn assign_sample_pts(
        &mut self,
        raw_pts: Duration,
        duration: Duration,
        is_video: bool,
    ) -> Duration {
        match self.config.append_mode {
            MseAppendMode::Segments => raw_pts.saturating_add(self.config.timestamp_offset),
            MseAppendMode::Sequence => {
                let cursor = if is_video {
                    &mut self.video_sequence_cursor
                } else {
                    &mut self.audio_sequence_cursor
                };
                let assigned = cursor.saturating_add(self.config.timestamp_offset);
                *cursor = cursor.saturating_add(duration);
                assigned
            }
        }
    }

    fn wrap_sample(
        &mut self,
        sample: EncodedSample,
        is_video: bool,
    ) -> Result<BufferedSample, StreamingError> {
        let start = sample.presentation_time();
        let raw_pts = start.to_duration()?;
        let span = sample.duration();
        // In segment mode adjacent samples share a boundary. Converting the
        // start and duration separately can lose a nanosecond at 30 fps.
        let duration = if self.config.append_mode == MseAppendMode::Segments
            && start.timescale() == span.timescale()
        {
            let end = start
                .ticks()
                .checked_add(span.ticks())
                .ok_or(StreamingError::InvalidParameter("sample end time overflow"))?;
            MediaTime::new(end, start.timescale())
                .to_duration()?
                .checked_sub(raw_pts)
                .ok_or(StreamingError::InvalidParameter("negative sample duration"))?
        } else {
            span.to_duration()?
        };
        let is_keyframe = sample.is_keyframe();
        let pts = self.assign_sample_pts(raw_pts, duration, is_video);
        Ok(BufferedSample {
            pts,
            duration,
            is_keyframe,
            sample,
            video_description: if is_video {
                self.video_description.clone()
            } else {
                None
            },
        })
    }

    fn rebuild_buffered_ranges(&mut self) {
        let source = if self.video_samples.is_empty() {
            &self.audio_samples
        } else {
            &self.video_samples
        };
        if source.is_empty() {
            self.buffered_ranges.clear();
            return;
        }

        let mut intervals: Vec<TimeRange> = source
            .iter()
            .map(|sample| TimeRange {
                start: sample.pts,
                end: sample.end_time(),
            })
            .collect();
        intervals.sort_by_key(|range| (range.start, range.end));

        let mut merged: Vec<TimeRange> = Vec::with_capacity(intervals.len());
        for range in intervals {
            if let Some(last) = merged.last_mut()
                && range.start <= last.end.saturating_add(TIME_RANGE_MERGE_TOLERANCE)
            {
                if range.end > last.end {
                    last.end = range.end;
                }
                continue;
            }
            merged.push(range);
        }
        self.buffered_ranges = merged;
    }
}

enum IsobmffUnit {
    Skip(usize),
    Initialization(usize),
    MediaChunk(usize),
}

fn inspect_isobmff_box(data: &[u8]) -> Result<Option<(usize, [u8; 4])>, StreamingError> {
    if data.len() < 8 {
        return Ok(None);
    }
    let size32 = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
    let kind = [data[4], data[5], data[6], data[7]];
    let (header_len, box_len) = match size32 {
        0 => {
            return Err(StreamingError::Container(VideoError::Unsupported(
                String::from("streaming ISO BMFF top-level boxes require explicit sizes"),
            )));
        }
        1 => {
            if data.len() < 16 {
                return Ok(None);
            }
            let extended = u64::from_be_bytes([
                data[8], data[9], data[10], data[11], data[12], data[13], data[14], data[15],
            ]);
            let len = usize::try_from(extended).map_err(|_| {
                StreamingError::Container(VideoError::Container(String::from(
                    "ISO BMFF extended box size exceeds usize",
                )))
            })?;
            (16_usize, len)
        }
        compact => (8_usize, compact as usize),
    };
    if box_len < header_len {
        return Err(StreamingError::Container(VideoError::Container(format!(
            "ISO BMFF box {:?} has invalid size {box_len} smaller than header {header_len}",
            String::from_utf8_lossy(&kind)
        ))));
    }
    if data.len() < box_len {
        return Ok(None);
    }
    Ok(Some((box_len, kind)))
}

fn classify_next_isobmff_unit(data: &[u8]) -> Result<Option<IsobmffUnit>, StreamingError> {
    let Some((first_len, first_kind)) = inspect_isobmff_box(data)? else {
        return Ok(None);
    };

    match &first_kind {
        b"free" | b"skip" | b"mfra" | b"sidx" => Ok(Some(IsobmffUnit::Skip(first_len))),
        b"moov" => Ok(Some(IsobmffUnit::Initialization(first_len))),
        b"ftyp" => {
            let mut offset = first_len;
            while offset < data.len() {
                let Some((box_len, kind)) = inspect_isobmff_box(&data[offset..])? else {
                    return Ok(None);
                };
                offset = offset.checked_add(box_len).ok_or_else(|| {
                    StreamingError::Container(VideoError::Container(String::from(
                        "ISO BMFF initialization box offset overflow",
                    )))
                })?;
                if &kind == b"moov" {
                    return Ok(Some(IsobmffUnit::Initialization(offset)));
                }
                if !matches!(&kind, b"free" | b"skip" | b"pssh" | b"pdin" | b"meta") {
                    return Err(StreamingError::Container(VideoError::Container(format!(
                        "unexpected box {:?} between ftyp and moov",
                        String::from_utf8_lossy(&kind)
                    ))));
                }
            }
            Ok(None)
        }
        b"styp" | b"emsg" | b"prft" | b"moof" => {
            let mut offset = 0_usize;
            let mut saw_moof = false;
            while offset < data.len() {
                let Some((box_len, kind)) = inspect_isobmff_box(&data[offset..])? else {
                    return Ok(None);
                };
                offset = offset.checked_add(box_len).ok_or_else(|| {
                    StreamingError::Container(VideoError::Container(String::from(
                        "ISO BMFF media chunk offset overflow",
                    )))
                })?;
                if &kind == b"moof" {
                    saw_moof = true;
                } else if &kind == b"mdat" && saw_moof {
                    return Ok(Some(IsobmffUnit::MediaChunk(offset)));
                }
            }
            Ok(None)
        }
        other => Err(StreamingError::Container(VideoError::Container(format!(
            "unrecognized top-level ISO BMFF box {:?}",
            String::from_utf8_lossy(other)
        )))),
    }
}

fn evict_samples_before(
    samples: &mut Vec<BufferedSample>,
    cursor: &mut usize,
    cutoff: Duration,
) -> (usize, usize) {
    let mut removed = 0_usize;
    let mut freed = 0_usize;
    let mut index = 0_usize;
    let mut new_cursor = *cursor;

    samples.retain(|sample| {
        let should_evict = sample.end_time() <= cutoff;
        if should_evict {
            removed = removed.saturating_add(1);
            freed = freed.saturating_add(sample.payload_bytes());
            if index < *cursor {
                new_cursor = new_cursor.saturating_sub(1);
            }
        }
        index = index.saturating_add(1);
        !should_evict
    });

    *cursor = new_cursor.min(samples.len());
    (removed, freed)
}

fn remove_samples_in_range(
    samples: &mut Vec<BufferedSample>,
    cursor: &mut usize,
    start: Duration,
    end: Duration,
) -> (usize, usize) {
    let mut removed = 0_usize;
    let mut freed = 0_usize;
    let mut index = 0_usize;
    let mut new_cursor = *cursor;

    samples.retain(|sample| {
        let overlaps = sample.end_time() > start && sample.pts < end;
        if overlaps {
            removed = removed.saturating_add(1);
            freed = freed.saturating_add(sample.payload_bytes());
            if index < *cursor {
                new_cursor = new_cursor.saturating_sub(1);
            }
        }
        index = index.saturating_add(1);
        !overlaps
    });

    *cursor = new_cursor.min(samples.len());
    (removed, freed)
}

/// Playback lifecycle state of [`MediaClock`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaybackLifecycle {
    /// Clock is paused and retains its current media position.
    Paused,
    /// Clock is actively advancing at `playback_rate`.
    Playing,
    /// Clock is suspended (e.g. tab backgrounded or OS audio interruption) and
    /// remembers whether to resume playing upon [`MediaClock::resume`].
    Suspended {
        /// Whether playback was active before suspension.
        resume_playing: bool,
    },
    /// Clock has stopped and reset to zero.
    Stopped,
}

/// Time progression mode for [`MediaClock`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClockMode {
    /// Advances automatically against monotonic `Instant::now()` while playing.
    #[default]
    MonotonicWallClock,
    /// Advances strictly through explicit [`MediaClock::advance`] calls,
    /// isolating frame-stepped playback and deterministic tests from host
    /// wall-clock jitter.
    Manual,
}

/// Monotonic playback clock supporting play, pause, seek, validated playback
/// rate changes, suspension, and deterministic advancement.
#[derive(Debug, Clone)]
pub struct MediaClock {
    mode: ClockMode,
    lifecycle: PlaybackLifecycle,
    anchor_media_time: Duration,
    anchor_instant: Instant,
    playback_rate: f64,
    seek_generation: u64,
}

impl MediaClock {
    /// Creates a paused media clock in [`ClockMode::MonotonicWallClock`] mode
    /// anchored at `Duration::ZERO`.
    pub fn new() -> Self {
        Self::new_at(Instant::now())
    }

    /// Creates a paused media clock in [`ClockMode::Manual`] mode anchored at
    /// `Duration::ZERO`.
    pub fn manual() -> Self {
        Self {
            mode: ClockMode::Manual,
            ..Self::new_at(Instant::now())
        }
    }

    /// Creates a paused media clock anchored at an explicit monotonic `Instant`.
    pub const fn new_at(now: Instant) -> Self {
        Self {
            mode: ClockMode::MonotonicWallClock,
            lifecycle: PlaybackLifecycle::Paused,
            anchor_media_time: Duration::ZERO,
            anchor_instant: now,
            playback_rate: 1.0,
            seek_generation: 0,
        }
    }

    /// Returns the clock's [`ClockMode`].
    pub const fn mode(&self) -> ClockMode {
        self.mode
    }

    /// Starts or resumes playback at `Instant::now()`.
    pub fn play(&mut self) {
        self.play_at(Instant::now());
    }

    /// Starts or resumes playback at an explicit monotonic `Instant`.
    pub fn play_at(&mut self, now: Instant) {
        match self.lifecycle {
            PlaybackLifecycle::Playing => {}
            PlaybackLifecycle::Paused | PlaybackLifecycle::Stopped => {
                self.anchor_instant = now;
                self.lifecycle = PlaybackLifecycle::Playing;
            }
            PlaybackLifecycle::Suspended { .. } => {
                self.lifecycle = PlaybackLifecycle::Suspended {
                    resume_playing: true,
                };
            }
        }
    }

    /// Pauses playback at `Instant::now()`, freezing the media position.
    pub fn pause(&mut self) {
        self.pause_at(Instant::now());
    }

    /// Pauses playback at an explicit monotonic `Instant`.
    pub fn pause_at(&mut self, now: Instant) {
        match self.lifecycle {
            PlaybackLifecycle::Playing => {
                self.anchor_media_time = self.position_at(now);
                self.anchor_instant = now;
                self.lifecycle = PlaybackLifecycle::Paused;
            }
            PlaybackLifecycle::Suspended { .. } => {
                self.lifecycle = PlaybackLifecycle::Suspended {
                    resume_playing: false,
                };
            }
            PlaybackLifecycle::Paused | PlaybackLifecycle::Stopped => {}
        }
    }

    /// Suspends playback (e.g. during backgrounding or interruption), freezing
    /// media time and remembering whether playback was active.
    pub fn suspend(&mut self) {
        self.suspend_at(Instant::now());
    }

    /// Suspends playback at an explicit monotonic `Instant`.
    pub fn suspend_at(&mut self, now: Instant) {
        match self.lifecycle {
            PlaybackLifecycle::Playing => {
                self.anchor_media_time = self.position_at(now);
                self.anchor_instant = now;
                self.lifecycle = PlaybackLifecycle::Suspended {
                    resume_playing: true,
                };
            }
            PlaybackLifecycle::Paused => {
                self.anchor_instant = now;
                self.lifecycle = PlaybackLifecycle::Suspended {
                    resume_playing: false,
                };
            }
            PlaybackLifecycle::Suspended { .. } | PlaybackLifecycle::Stopped => {}
        }
    }

    /// Resumes playback from a suspended state without jumping over the
    /// suspended wall-clock interval.
    pub fn resume(&mut self) {
        self.resume_at(Instant::now());
    }

    /// Resumes playback from a suspended state at an explicit monotonic `Instant`.
    pub const fn resume_at(&mut self, now: Instant) {
        if let PlaybackLifecycle::Suspended { resume_playing } = self.lifecycle {
            self.anchor_instant = now;
            self.lifecycle = if resume_playing {
                PlaybackLifecycle::Playing
            } else {
                PlaybackLifecycle::Paused
            };
        }
    }

    /// Jumps the media timeline immediately to `target` without altering
    /// playing vs. paused state.
    pub fn seek(&mut self, target: Duration) {
        self.seek_at(target, Instant::now());
    }

    /// Jumps the media timeline immediately to `target` at an explicit `Instant`.
    pub const fn seek_at(&mut self, target: Duration, now: Instant) {
        self.anchor_media_time = target;
        self.anchor_instant = now;
        self.seek_generation = self.seek_generation.wrapping_add(1);
        if matches!(self.lifecycle, PlaybackLifecycle::Stopped) {
            self.lifecycle = PlaybackLifecycle::Paused;
        }
    }

    /// Updates the playback rate multiplier, rejecting non-finite, non-positive,
    /// or excessive rates.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::InvalidPlaybackRate`] if `rate` is `NaN`,
    /// infinite, `<= 0.0`, or `> MAX_PLAYBACK_RATE`.
    pub fn set_playback_rate(&mut self, rate: f64) -> Result<(), StreamingError> {
        self.set_playback_rate_at(rate, Instant::now())
    }

    /// Updates the playback rate multiplier at an explicit monotonic `Instant`.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::InvalidPlaybackRate`] if `rate` is invalid.
    pub fn set_playback_rate_at(&mut self, rate: f64, now: Instant) -> Result<(), StreamingError> {
        if !rate.is_finite() || rate <= 0.0 || rate > MAX_PLAYBACK_RATE {
            return Err(StreamingError::InvalidPlaybackRate(rate));
        }
        if matches!(self.lifecycle, PlaybackLifecycle::Playing) {
            self.anchor_media_time = self.position_at(now);
            self.anchor_instant = now;
        }
        self.playback_rate = rate;
        Ok(())
    }

    /// Stops playback and resets the media clock to zero.
    pub fn stop(&mut self) {
        self.lifecycle = PlaybackLifecycle::Stopped;
        self.anchor_media_time = Duration::ZERO;
        self.anchor_instant = Instant::now();
    }

    /// Deterministically advances the clock by `wall_delta` scaled by
    /// `playback_rate` when playing, returning the updated media position.
    ///
    /// When paused, suspended, or stopped, the media position remains frozen.
    pub fn advance(&mut self, wall_delta: Duration) -> Duration {
        let now = Instant::now();
        if matches!(self.lifecycle, PlaybackLifecycle::Playing) {
            let scaled = scale_duration_f64(wall_delta, self.playback_rate);
            self.anchor_media_time = self.anchor_media_time.saturating_add(scaled);
        }
        self.anchor_instant = now;
        self.anchor_media_time
    }

    /// Reanchors the media clock position to an authoritative audio clock
    /// position without incrementing `seek_generation`.
    pub const fn reanchor_to_audio(&mut self, audio_pts: Duration, now: Instant) {
        self.anchor_media_time = audio_pts;
        self.anchor_instant = now;
    }

    /// Returns the current media playback position at `Instant::now()`.
    pub fn position(&self) -> Duration {
        self.position_at(Instant::now())
    }

    /// Returns the media playback position at an explicit monotonic `Instant`.
    pub fn position_at(&self, now: Instant) -> Duration {
        if self.mode == ClockMode::Manual || !matches!(self.lifecycle, PlaybackLifecycle::Playing) {
            return self.anchor_media_time;
        }
        let elapsed = now.saturating_duration_since(self.anchor_instant);
        self.anchor_media_time
            .saturating_add(scale_duration_f64(elapsed, self.playback_rate))
    }

    /// Returns the active playback rate multiplier.
    pub const fn playback_rate(&self) -> f64 {
        self.playback_rate
    }

    /// Returns the current [`PlaybackLifecycle`] state.
    pub const fn lifecycle(&self) -> PlaybackLifecycle {
        self.lifecycle
    }

    /// Returns `true` when the clock is actively advancing.
    pub const fn is_playing(&self) -> bool {
        matches!(self.lifecycle, PlaybackLifecycle::Playing)
    }

    /// Returns `true` when the clock is suspended.
    pub const fn is_suspended(&self) -> bool {
        matches!(self.lifecycle, PlaybackLifecycle::Suspended { .. })
    }

    /// Returns the monotonically wrapping seek generation counter.
    pub const fn seek_generation(&self) -> u64 {
        self.seek_generation
    }
}

impl Default for MediaClock {
    fn default() -> Self {
        Self::new()
    }
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn scale_duration_f64(duration: Duration, rate: f64) -> Duration {
    if duration.is_zero() || !rate.is_finite() || rate <= 0.0 {
        return Duration::ZERO;
    }
    let scaled_nanos = (duration.as_nanos() as f64) * rate;
    if !scaled_nanos.is_finite() || scaled_nanos <= 0.0 {
        return Duration::ZERO;
    }
    if scaled_nanos >= u64::MAX as f64 {
        return Duration::from_nanos(u64::MAX);
    }
    Duration::from_nanos(scaled_nanos.round() as u64)
}

/// Signed audio/video synchronization drift (`video_pts - reference_pts`).
///
/// Positive values mean video is ahead of the audio/media clock; negative
/// values mean video is late behind the audio/media clock.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SignedDrift {
    delta_nanos: i128,
}

impl SignedDrift {
    /// Zero drift.
    pub const ZERO: Self = Self { delta_nanos: 0 };

    /// Computes signed drift `video_pts - reference_pts`.
    pub fn from_pts(video_pts: Duration, reference_pts: Duration) -> Self {
        let video = i128::try_from(video_pts.as_nanos()).unwrap_or(i128::MAX);
        let reference = i128::try_from(reference_pts.as_nanos()).unwrap_or(i128::MAX);
        Self {
            delta_nanos: video.saturating_sub(reference),
        }
    }

    /// Returns signed drift in nanoseconds (`video_pts - reference_pts`).
    pub const fn delta_nanos(self) -> i128 {
        self.delta_nanos
    }

    /// Returns the unsigned magnitude `|video_pts - reference_pts|`.
    pub fn abs_duration(self) -> Duration {
        let magnitude = self.delta_nanos.unsigned_abs();
        let nanos = u64::try_from(magnitude).unwrap_or(u64::MAX);
        Duration::from_nanos(nanos)
    }

    /// Returns signed drift in milliseconds for structured tracing and metrics.
    #[allow(clippy::cast_precision_loss)]
    pub fn as_millis_f64(self) -> f64 {
        (self.delta_nanos as f64) / 1_000_000.0
    }

    /// Returns `true` when video is behind the reference clock.
    pub const fn is_late(self) -> bool {
        self.delta_nanos < 0
    }

    /// Returns `true` when video is ahead of the reference clock.
    pub const fn is_early(self) -> bool {
        self.delta_nanos > 0
    }

    /// Returns `true` when `|drift| < budget`.
    pub fn within_budget(self, budget: Duration) -> bool {
        self.abs_duration() < budget
    }
}

/// Threshold configuration for [`AudioVideoSync`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AvSyncConfig {
    /// Strict upper bound on acceptable `|video_pts - audio_pts|` (must be
    /// `<= MAX_AV_SYNC_DRIFT`, i.e., `100 ms`).
    pub max_drift: Duration,
    /// Lateness threshold beyond which stale video frames are dropped to
    /// recover A/V sync before approaching `max_drift`.
    pub drop_threshold: Duration,
    /// Earliness threshold beyond which a frame is held until the clock catches
    /// up.
    pub hold_threshold: Duration,
    /// Drift threshold at which the video media clock reanchors to the audio
    /// master clock.
    pub resync_threshold: Duration,
}

impl AvSyncConfig {
    fn validate(self) -> Result<(), StreamingError> {
        if self.max_drift.is_zero() || self.max_drift > MAX_AV_SYNC_DRIFT {
            return Err(StreamingError::InvalidParameter(
                "AV sync max_drift must be non-zero and <= 100ms",
            ));
        }
        if self.drop_threshold.is_zero() || self.drop_threshold >= self.max_drift {
            return Err(StreamingError::InvalidParameter(
                "AV sync drop_threshold must be non-zero and < max_drift",
            ));
        }
        if self.hold_threshold.is_zero() || self.hold_threshold >= self.max_drift {
            return Err(StreamingError::InvalidParameter(
                "AV sync hold_threshold must be non-zero and < max_drift",
            ));
        }
        if self.resync_threshold.is_zero() || self.resync_threshold >= self.max_drift {
            return Err(StreamingError::InvalidParameter(
                "AV sync resync_threshold must be non-zero and < max_drift",
            ));
        }
        Ok(())
    }
}

impl Default for AvSyncConfig {
    fn default() -> Self {
        Self {
            max_drift: MAX_AV_SYNC_DRIFT,
            drop_threshold: Duration::from_millis(40),
            hold_threshold: Duration::from_millis(15),
            resync_threshold: Duration::from_millis(50),
        }
    }
}

/// Scheduling decision emitted by [`AudioVideoSync::evaluate_frame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FramePresentationDecision {
    /// Frame is within the active presentation window and should be presented.
    Present {
        /// Signed drift at presentation time.
        drift: SignedDrift,
    },
    /// Frame is too early; keep the previous frame on screen for `wait`.
    Hold {
        /// Recommended delay until the frame enters the presentation window.
        wait: Duration,
        /// Signed positive drift (`video_pts - reference_pts`).
        drift: SignedDrift,
    },
    /// Frame is too late behind the audio/media clock and should be dropped.
    Drop {
        /// Signed negative drift (`video_pts - reference_pts`).
        drift: SignedDrift,
    },
}

/// Cumulative audio/video synchronization telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AvSyncMetrics {
    /// Last presented video frame PTS.
    pub last_video_pts: Option<Duration>,
    /// Last observed audio master clock PTS.
    pub last_audio_pts: Option<Duration>,
    /// Signed drift measured on the most recent presented frame.
    pub last_drift: SignedDrift,
    /// Maximum absolute drift observed on any presented frame.
    pub max_observed_abs_drift: Duration,
    /// Total frames presented through the synchronizer.
    pub presented_frames: u64,
    /// Total late video frames dropped to preserve A/V sync.
    pub dropped_frames: u64,
    /// Total hold decisions returned for early frames.
    pub held_decisions: u64,
    /// Total times the video clock reanchored to the audio master clock.
    pub resync_count: u64,
}

/// Audio/video clock drift tracker and frame-presentation scheduler maintaining
/// `|video_pts - audio_pts| < 100 ms`.
#[derive(Debug)]
pub struct AudioVideoSync {
    config: AvSyncConfig,
    audio_control: Option<StreamingAudioControl>,
    audio_clock_pts: Option<Duration>,
    metrics: AvSyncMetrics,
}

impl AudioVideoSync {
    /// Creates an [`AudioVideoSync`] scheduler with validated thresholds.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::InvalidParameter`] if any threshold violates
    /// the `< 100 ms` drift budget.
    pub fn new(config: AvSyncConfig) -> Result<Self, StreamingError> {
        config.validate()?;
        Ok(Self {
            config,
            audio_control: None,
            audio_clock_pts: None,
            metrics: AvSyncMetrics::default(),
        })
    }

    /// Binds a live `WaterKit` [`StreamingAudioControl`] handle so audio
    /// hardware playback position acts as the master clock.
    pub fn attach_audio_control(&mut self, control: StreamingAudioControl) {
        self.audio_clock_pts = Some(control.position());
        self.audio_control = Some(control);
    }

    /// Detaches any live `WaterKit` [`StreamingAudioControl`] handle.
    pub fn detach_audio_control(&mut self) {
        self.audio_control = None;
    }

    /// Updates the tracked audio master clock position and reanchors `clock`
    /// whenever drift exceeds `resync_threshold`, keeping video tightly locked
    /// within `max_drift` (`< 100 ms`).
    pub fn update_audio_clock(&mut self, audio_pts: Duration, clock: &mut MediaClock) {
        self.update_audio_clock_at(audio_pts, clock, Instant::now());
    }

    /// Updates the audio master clock at an explicit monotonic `Instant`.
    pub fn update_audio_clock_at(
        &mut self,
        audio_pts: Duration,
        clock: &mut MediaClock,
        now: Instant,
    ) {
        self.audio_clock_pts = Some(audio_pts);
        self.metrics.last_audio_pts = Some(audio_pts);

        let video_clock_pts = clock.position_at(now);
        let clock_drift = SignedDrift::from_pts(video_clock_pts, audio_pts);
        if clock_drift.abs_duration() >= self.config.resync_threshold {
            clock.reanchor_to_audio(audio_pts, now);
            self.metrics.resync_count = self.metrics.resync_count.saturating_add(1);
            debug!(
                audio_pts_ms = audio_pts.as_secs_f64() * 1000.0,
                previous_clock_ms = video_clock_pts.as_secs_f64() * 1000.0,
                drift_ms = clock_drift.as_millis_f64(),
                resync_count = self.metrics.resync_count,
                "reanchored media clock to audio master clock"
            );
        }
    }

    /// Resets transient audio tracking state after a seek to `target`.
    pub fn on_seek(&mut self, target: Duration) {
        if self.audio_clock_pts.is_some() {
            self.audio_clock_pts = Some(target);
            self.metrics.last_audio_pts = Some(target);
        }
        if let Some(control) = &self.audio_control
            && let Err(error) = control.reset_to(target)
        {
            warn!(error = %error, "failed to reset attached WaterKit audio clock on seek");
        }
    }

    /// Clears any tracked external audio clock observation (for example, when
    /// the audio track reaches end-of-stream ahead of video).
    pub const fn clear_audio_clock(&mut self) {
        self.audio_clock_pts = None;
    }

    /// Returns the authoritative reference media time (preferring an actively
    /// advancing attached `WaterKit` audio output clock, falling back to
    /// `clock.position()` which is kept synced via [`Self::update_audio_clock`]).
    pub fn reference_time(&self, clock: &MediaClock) -> Duration {
        self.reference_time_at(clock, Instant::now())
    }

    /// Returns the authoritative reference media time at an explicit `Instant`.
    ///
    /// When no live [`StreamingAudioControl`] is attached, [`Self::update_audio_clock_at`]
    /// reanchors `clock` whenever audio drift exceeds `resync_threshold`. Reading
    /// `clock.position_at(now)` here ensures that if audio stops arriving (e.g.,
    /// the audio track ends before video), playback continues monotonically rather
    /// than snapping backward to a stale `audio_clock_pts`.
    pub fn reference_time_at(&self, clock: &MediaClock, now: Instant) -> Duration {
        if let Some(control) = &self.audio_control
            && !control.is_paused()
            && !control.buffered_duration().is_zero()
        {
            return control.position();
        }
        clock.position_at(now)
    }

    /// Decides whether a video frame at `video_pts` should be presented, held,
    /// or dropped relative to `reference_pts`.
    pub fn evaluate_frame(
        &mut self,
        video_pts: Duration,
        reference_pts: Duration,
    ) -> FramePresentationDecision {
        let drift = SignedDrift::from_pts(video_pts, reference_pts);
        if drift.is_early() && drift.abs_duration() > self.config.hold_threshold {
            self.metrics.held_decisions = self.metrics.held_decisions.saturating_add(1);
            return FramePresentationDecision::Hold {
                wait: drift.abs_duration(),
                drift,
            };
        }
        if drift.is_late() && drift.abs_duration() > self.config.drop_threshold {
            self.metrics.dropped_frames = self.metrics.dropped_frames.saturating_add(1);
            return FramePresentationDecision::Drop { drift };
        }
        FramePresentationDecision::Present { drift }
    }

    /// Records a presented frame against `reference_pts` and updates drift
    /// metrics.
    pub fn record_presented(
        &mut self,
        video_pts: Duration,
        reference_pts: Duration,
    ) -> SignedDrift {
        let drift = SignedDrift::from_pts(video_pts, reference_pts);
        let abs_drift = drift.abs_duration();
        self.metrics.last_video_pts = Some(video_pts);
        self.metrics.last_drift = drift;
        if abs_drift > self.metrics.max_observed_abs_drift {
            self.metrics.max_observed_abs_drift = abs_drift;
        }
        self.metrics.presented_frames = self.metrics.presented_frames.saturating_add(1);
        drift
    }

    /// Returns accumulated synchronization metrics.
    pub const fn metrics(&self) -> &AvSyncMetrics {
        &self.metrics
    }

    /// Returns the active synchronization threshold configuration.
    pub const fn config(&self) -> AvSyncConfig {
        self.config
    }
}

impl Default for AudioVideoSync {
    fn default() -> Self {
        Self::new(AvSyncConfig::default()).expect("default AvSyncConfig is always valid")
    }
}

/// Converts `WaterKit` container [`VideoColorInfo`] into `Cherenkov`'s
/// [`FrameColor`] descriptor.
pub const fn frame_color_from_video_info(info: VideoColorInfo) -> FrameColor {
    let matrix = match info.matrix {
        MatrixCoefficients::Bt601 => YuvMatrix::Bt601,
        MatrixCoefficients::Bt709 => YuvMatrix::Bt709,
        MatrixCoefficients::Bt2020NonConstantLuminance
        | MatrixCoefficients::Bt2020ConstantLuminance => YuvMatrix::Bt2020,
    };
    let range = match info.range {
        ColorRange::Limited => YuvRange::Video,
        ColorRange::Full => YuvRange::Full,
    };
    let primaries = match info.primaries {
        ColorPrimaries::Bt601 | ColorPrimaries::Bt709 => Primaries::Bt709,
        ColorPrimaries::DisplayP3 => Primaries::DisplayP3,
        ColorPrimaries::Bt2020 => Primaries::Bt2020,
    };
    let transfer = match info.transfer {
        TransferFunction::Sdr => Transfer::Bt709,
        TransferFunction::Pq => Transfer::Pq,
        TransferFunction::Hlg => Transfer::Hlg,
    };
    let hlg_peak = match transfer {
        Transfer::Hlg => 1000.0,
        _ => 0.0,
    };
    FrameColor {
        matrix,
        range,
        chroma_siting: ChromaSiting::LEFT,
        primaries,
        transfer,
        reference_white: 203.0,
        hlg_peak,
    }
}

/// Converts bitstream [`CicpColor`] metadata into `Cherenkov`'s [`FrameColor`].
pub const fn frame_color_from_cicp(cicp: CicpColor) -> FrameColor {
    let primaries = match cicp.primaries {
        9 => Primaries::Bt2020,
        12 => Primaries::DisplayP3,
        _ => Primaries::Bt709,
    };
    let transfer = match cicp.transfer {
        8 => Transfer::Linear,
        13 => Transfer::Srgb,
        16 => Transfer::Pq,
        18 => Transfer::Hlg,
        _ => Transfer::Bt709,
    };
    let matrix = match cicp.matrix {
        5 | 6 => YuvMatrix::Bt601,
        9 | 10 => YuvMatrix::Bt2020,
        _ => YuvMatrix::Bt709,
    };
    let range = if cicp.full_range {
        YuvRange::Full
    } else {
        YuvRange::Video
    };
    let hlg_peak = match transfer {
        Transfer::Hlg => 1000.0,
        _ => 0.0,
    };
    FrameColor {
        matrix,
        range,
        chroma_siting: ChromaSiting::LEFT,
        primaries,
        transfer,
        reference_white: 203.0,
        hlg_peak,
    }
}

/// Configuration for [`StreamingVideoPipeline`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamingVideoConfig {
    /// Owning `WebContent` process for crash-isolation revocation.
    pub owner_process: WebContentProcessId,
    /// Retained `PageCompositor` layer receiving zero-copy video frames.
    pub video_layer_id: CompositorLayerId,
    /// Optional parent layer (`None` attaches directly to the root surface).
    pub parent_layer_id: Option<CompositorLayerId>,
    /// Bounded-memory configuration for [`MseSourceBuffer`].
    pub buffer_config: MseBufferConfig,
    /// Audio/video clock synchronization policy.
    pub av_sync_config: AvSyncConfig,
    /// Maximum uploaded GPU frames queued ahead of presentation.
    pub max_decoded_frames: usize,
    /// Optional source cadence hint forwarded to `Cherenkov`'s frame producer.
    pub source_rate: Option<FrameRate>,
    /// Default color description used when container and bitstream omit CICP.
    pub default_color: FrameColor,
    /// Playback clock progression mode (`MonotonicWallClock` by default).
    pub clock_mode: ClockMode,
}

impl StreamingVideoConfig {
    /// Creates a streaming video pipeline configuration with sensible bounded
    /// defaults for `owner_process` and `video_layer_id`.
    pub fn new(owner_process: WebContentProcessId, video_layer_id: CompositorLayerId) -> Self {
        Self {
            owner_process,
            video_layer_id,
            parent_layer_id: None,
            buffer_config: MseBufferConfig::default(),
            av_sync_config: AvSyncConfig::default(),
            max_decoded_frames: DEFAULT_MAX_DECODED_GPU_FRAMES,
            source_rate: Some(FrameRate::fixed(30.0)),
            default_color: FrameColor::BT709_VIDEO,
            clock_mode: ClockMode::MonotonicWallClock,
        }
    }

    /// Overrides the playback [`ClockMode`].
    #[must_use]
    pub const fn with_clock_mode(mut self, clock_mode: ClockMode) -> Self {
        self.clock_mode = clock_mode;
        self
    }

    fn validate(&self) -> Result<(), StreamingError> {
        self.buffer_config.validate()?;
        self.av_sync_config.validate()?;
        if self.max_decoded_frames == 0 {
            return Err(StreamingError::InvalidParameter(
                "max_decoded_frames must be greater than zero",
            ));
        }
        Ok(())
    }
}

/// Outcome of one [`StreamingVideoPipeline::present_due_frame`] step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresentOutcome {
    /// A new GPU frame was committed zero-copy to `PageCompositor`.
    Presented {
        /// Presentation timestamp of the frame committed to the video layer.
        pts: Duration,
        /// Signed drift (`video_pts - reference_pts`) recorded at presentation.
        drift: SignedDrift,
    },
    /// The next queued frame is ahead of the clock and was held for later.
    Held {
        /// Presentation timestamp of the held frame.
        next_pts: Duration,
        /// Time remaining before the frame enters the presentation window.
        wait: Duration,
        /// Signed positive drift.
        drift: SignedDrift,
    },
    /// Playback is paused, suspended, or stopped, so the current frame remains
    /// frozen on screen.
    Frozen {
        /// Presentation timestamp of the currently displayed frozen frame.
        pts: Option<Duration>,
    },
    /// No decoded GPU frame is currently queued.
    Idle,
}

/// Structured runtime metrics emitted and tracked by [`StreamingVideoPipeline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingMetrics {
    /// Compile-time codec name (`h264`, `h265`, or `av1`).
    pub codec_name: &'static str,
    /// Compile-time backend policy (`platform-hardware-only` or
    /// `waterkit-desktop-software`).
    pub backend_policy: &'static str,
    /// Total frames yielded by the `WaterKit` decoder.
    pub decoded_frames: u64,
    /// Total frames uploaded via [`SharedDeviceFrameUploader`] into the shared
    /// `wgpu::Device`.
    pub uploaded_gpu_frames: u64,
    /// Total frames committed zero-copy to `PageCompositor`.
    pub presented_frames: u64,
    /// Total late video frames dropped to maintain A/V sync.
    pub dropped_frames: u64,
    /// Total presentation polls where the next frame was held as early.
    pub held_frames: u64,
    /// Total seek operations executed.
    pub seek_count: u64,
    /// Presentation timestamp of the last frame committed to `PageCompositor`.
    pub last_presented_pts: Option<Duration>,
    /// Signed drift of the last presented frame.
    pub last_drift: SignedDrift,
    /// Maximum absolute A/V drift observed across all presented frames.
    pub max_observed_abs_drift: Duration,
}

impl StreamingMetrics {
    const fn new(codec_name: &'static str, backend_policy: &'static str) -> Self {
        Self {
            codec_name,
            backend_policy,
            decoded_frames: 0,
            uploaded_gpu_frames: 0,
            presented_frames: 0,
            dropped_frames: 0,
            held_frames: 0,
            seek_count: 0,
            last_presented_pts: None,
            last_drift: SignedDrift::ZERO,
            max_observed_abs_drift: Duration::ZERO,
        }
    }
}

enum QueuedGpuPayload {
    Yuv(GpuFrame),
    Rgb {
        texture: wgpu::Texture,
        alpha: RgbAlpha,
    },
}

struct QueuedGpuFrame {
    pts: Duration,
    color: FrameColor,
    payload: QueuedGpuPayload,
}

/// End-to-end streaming video playback pipeline combining [`MseSourceBuffer`],
/// `WaterKit` container demuxing, [`MediaDecoder<Format>`],
/// [`SharedDeviceFrameUploader`], [`MediaClock`], [`AudioVideoSync`], and
/// zero-copy [`PageCompositor`] presentation on the single shared `wgpu::Device`.
pub struct StreamingVideoPipeline<Format: MediaFormat> {
    owner_process: WebContentProcessId,
    video_layer_id: CompositorLayerId,
    layer_attached: bool,
    revoked: bool,
    decoder: Option<MediaDecoder<Format>>,
    uploader: SharedDeviceFrameUploader,
    source_buffer: MseSourceBuffer,
    clock: MediaClock,
    av_sync: AudioVideoSync,
    frame_color: FrameColor,
    source_rate: Option<FrameRate>,
    max_decoded_frames: usize,
    decoded_queue: VecDeque<QueuedGpuFrame>,
    overflow_decoded_frames: VecDeque<DecodedFrame>,
    force_present_after_seek: bool,
    metrics: StreamingMetrics,
}

impl<Format: MediaFormat> std::fmt::Debug for StreamingVideoPipeline<Format> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamingVideoPipeline")
            .field("codec", &Format::NAME)
            .field("backend_policy", &Format::BACKEND_POLICY)
            .field("owner_process", &self.owner_process)
            .field("video_layer_id", &self.video_layer_id)
            .field("revoked", &self.revoked)
            .field("queued_frames", &self.decoded_queue.len())
            .field("metrics", &self.metrics)
            .finish_non_exhaustive()
    }
}

impl<Format: MediaFormat> StreamingVideoPipeline<Format> {
    /// Creates a new [`StreamingVideoPipeline`] and creates its retained video
    /// layer in `compositor`.
    ///
    /// The `WaterKit` decoder opens either when an initialization segment is
    /// appended or when [`Self::open_decoder`] is called.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::InvalidParameter`] or
    /// [`StreamingError::Compositor`] if configuration or layer creation fails.
    pub fn new(
        config: StreamingVideoConfig,
        compositor: &PageCompositor,
    ) -> Result<Self, StreamingError> {
        config.validate()?;
        let source_buffer = MseSourceBuffer::new(config.buffer_config)?;
        let av_sync = AudioVideoSync::new(config.av_sync_config)?;

        let mut tx = CompositorTransaction::new();
        tx.create_layer(
            config.video_layer_id,
            config.owner_process,
            config.parent_layer_id,
        );
        compositor.commit(tx)?;

        info!(
            codec = Format::NAME,
            backend_policy = Format::BACKEND_POLICY,
            owner_process = %config.owner_process,
            video_layer = %config.video_layer_id,
            max_mse_bytes = config.buffer_config.max_bytes,
            "created StreamingVideoPipeline on shared PageCompositor device"
        );

        let clock = match config.clock_mode {
            ClockMode::MonotonicWallClock => MediaClock::new(),
            ClockMode::Manual => MediaClock::manual(),
        };

        Ok(Self {
            owner_process: config.owner_process,
            video_layer_id: config.video_layer_id,
            layer_attached: true,
            revoked: false,
            decoder: None,
            uploader: SharedDeviceFrameUploader::new(),
            source_buffer,
            clock,
            av_sync,
            frame_color: config.default_color,
            source_rate: config.source_rate,
            max_decoded_frames: config.max_decoded_frames,
            decoded_queue: VecDeque::with_capacity(config.max_decoded_frames.min(32)),
            overflow_decoded_frames: VecDeque::new(),
            force_present_after_seek: false,
            metrics: StreamingMetrics::new(Format::NAME, Format::BACKEND_POLICY),
        })
    }

    /// Creates a [`StreamingVideoPipeline`] and eagerly opens
    /// [`MediaDecoder<Format>`].
    ///
    /// For [`crate::H264`] and [`crate::H265`], missing hardware decoder
    /// support fails immediately with [`StreamingError::Codec`] without ever
    /// substituting a software decoder or leaking a compositor layer.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::Codec`] if the exact `WaterKit` backend for
    /// `Format` cannot be initialized, or [`StreamingError::Compositor`] /
    /// [`StreamingError::InvalidParameter`] on setup failure.
    pub fn with_decoder(
        config: StreamingVideoConfig,
        compositor: &PageCompositor,
        codec_config: Option<&[u8]>,
        width: u32,
        height: u32,
    ) -> Result<Self, StreamingError> {
        config.validate()?;
        if width == 0 || height == 0 {
            return Err(StreamingError::InvalidParameter(
                "video decoder width and height must be non-zero",
            ));
        }
        // Open decoder BEFORE creating the compositor layer so a hardware
        // codec initialization failure leaves the compositor untouched.
        let decoder = MediaDecoder::<Format>::new(codec_config, width, height)?;
        let mut pipeline = Self::new(config, compositor)?;
        pipeline.decoder = Some(decoder);
        Ok(pipeline)
    }

    /// Opens or replaces the `WaterKit` [`MediaDecoder<Format>`] for this
    /// pipeline using the compile-time backend policy of `Format`.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::ProcessRevoked`],
    /// [`StreamingError::InvalidParameter`], or [`StreamingError::Codec`].
    pub fn open_decoder(
        &mut self,
        codec_config: Option<&[u8]>,
        width: u32,
        height: u32,
    ) -> Result<(), StreamingError> {
        self.ensure_live()?;
        if width == 0 || height == 0 {
            return Err(StreamingError::InvalidParameter(
                "video decoder width and height must be non-zero",
            ));
        }
        let decoder = MediaDecoder::<Format>::new(codec_config, width, height)?;
        self.decoder = Some(decoder);
        Ok(())
    }

    /// Attaches a live `WaterKit` [`StreamingAudioControl`] handle to drive
    /// master audio clock synchronization.
    pub fn attach_audio_control(&mut self, control: StreamingAudioControl) {
        self.av_sync.attach_audio_control(control);
    }

    /// Parses a CMAF/fMP4 initialization segment, validates its video track
    /// codec against `Format::CODEC`, updates color metadata, and opens
    /// [`MediaDecoder<Format>`].
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::ProcessRevoked`],
    /// [`StreamingError::MissingVideoTrack`], [`StreamingError::CodecMismatch`],
    /// [`StreamingError::Container`], or [`StreamingError::Codec`].
    pub fn append_init_segment(&mut self, bytes: &[u8]) -> Result<Vec<TrackInfo>, StreamingError> {
        self.ensure_live()?;
        let tracks = self.source_buffer.append_init_segment(bytes)?;
        self.configure_decoder_from_tracks()?;
        Ok(tracks)
    }

    /// Appends ISO BMFF initialization or chunked CMAF media bytes into the
    /// bounded [`MseSourceBuffer`].
    ///
    /// If an initialization segment is parsed during this append, the video
    /// track codec is validated against `Format` and [`MediaDecoder<Format>`]
    /// is initialized automatically.
    ///
    /// # Errors
    ///
    /// Propagates quota, container, codec mismatch, codec init, or revocation
    /// errors.
    pub fn append_media_bytes(
        &mut self,
        bytes: &[u8],
        discontinuity: bool,
    ) -> Result<AppendReport, StreamingError> {
        self.ensure_live()?;
        let report = self.source_buffer.append_buffer(bytes, discontinuity)?;
        if report.initialized_tracks > 0 {
            self.configure_decoder_from_tracks()?;
        }
        Ok(report)
    }

    /// Drains pending typed byte chunks from a [`MediaByteSource`] fed by
    /// `monel-network` into this pipeline's [`MseSourceBuffer`].
    ///
    /// # Errors
    ///
    /// Propagates channel, quota, container, codec mismatch, or revocation
    /// errors.
    pub fn ingest_byte_source(
        &mut self,
        source: &MediaByteSource,
    ) -> Result<AppendReport, StreamingError> {
        self.ensure_live()?;
        let report = self.source_buffer.ingest_from_source(source)?;
        if report.initialized_tracks > 0 {
            self.configure_decoder_from_tracks()?;
        }
        Ok(report)
    }

    /// Decodes up to `max_samples` buffered video samples from
    /// [`MseSourceBuffer`] via [`MediaDecoder<Format>`] and uploads each
    /// decoded frame directly onto `compositor`'s shared `wgpu::Device`.
    ///
    /// Any previously burst-decoded frames held in `overflow_decoded_frames`
    /// are uploaded first before advancing [`MseSourceBuffer`]'s read cursor.
    ///
    /// Returns the number of decoded GPU frames newly enqueued.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::ProcessRevoked`],
    /// [`StreamingError::DecoderNotInitialized`], [`StreamingError::Codec`],
    /// [`StreamingError::Container`], or [`StreamingError::FrameQueueFull`].
    pub fn decode_buffered_samples(
        &mut self,
        compositor: &PageCompositor,
        max_samples: usize,
    ) -> Result<usize, StreamingError> {
        self.ensure_live()?;
        if self.decoder.is_none() {
            return Err(StreamingError::DecoderNotInitialized);
        }

        let mut decoded_count = self.flush_overflow_frames(compositor)?;
        for _ in 0..max_samples {
            if self.decoded_queue.len() >= self.max_decoded_frames
                || !self.overflow_decoded_frames.is_empty()
            {
                break;
            }
            let Some((sample, effective_pts)) = self.source_buffer.next_video_sample_with_pts()
            else {
                break;
            };
            let packet = DecodePacket::new(sample.data().as_ref(), effective_pts);
            decoded_count = decoded_count.saturating_add(self.decode_packet(packet, compositor)?);
        }
        Ok(decoded_count)
    }

    /// Uploads any burst-decoded frames that exceeded `max_decoded_frames` on a
    /// previous [`Self::decode_packet`] call as queue capacity frees up.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::ProcessRevoked`] or
    /// [`StreamingError::FrameQueueFull`].
    pub fn flush_overflow_frames(
        &mut self,
        compositor: &PageCompositor,
    ) -> Result<usize, StreamingError> {
        self.ensure_live()?;
        let mut uploaded = 0_usize;
        while self.decoded_queue.len() < self.max_decoded_frames {
            let Some(frame) = self.overflow_decoded_frames.pop_front() else {
                break;
            };
            let _ = self.upload_and_enqueue_frame(frame, compositor)?;
            uploaded = uploaded.saturating_add(1);
        }
        Ok(uploaded)
    }

    /// Returns the number of burst-decoded CPU frames awaiting GPU queue room.
    pub fn overflow_frame_count(&self) -> usize {
        self.overflow_decoded_frames.len()
    }

    /// Decodes one compressed access unit through [`MediaDecoder<Format>`] and
    /// uploads yielded frames directly onto `compositor`'s shared
    /// `wgpu::Device` via [`SharedDeviceFrameUploader`].
    ///
    /// If a single packet yields a multi-frame burst (for example, reordered
    /// B-frames) exceeding the remaining GPU queue capacity, excess decoded
    /// frames are retained in order and uploaded on subsequent
    /// [`Self::flush_overflow_frames`] / [`Self::decode_buffered_samples`]
    /// calls rather than being dropped.
    ///
    /// Returns the number of decoded GPU frames newly enqueued.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::ProcessRevoked`],
    /// [`StreamingError::DecoderNotInitialized`], [`StreamingError::Codec`], or
    /// [`StreamingError::FrameQueueFull`].
    pub fn decode_packet(
        &mut self,
        packet: DecodePacket<'_>,
        compositor: &PageCompositor,
    ) -> Result<usize, StreamingError> {
        self.ensure_live()?;
        if self.decoded_queue.len() >= self.max_decoded_frames {
            return Err(StreamingError::FrameQueueFull {
                queued_frames: self.decoded_queue.len(),
                max_frames: self.max_decoded_frames,
            });
        }
        let decoder = self
            .decoder
            .as_mut()
            .ok_or(StreamingError::DecoderNotInitialized)?;

        let mut frames = Vec::new();
        for item in decoder.decode(packet) {
            frames.push(item?);
        }

        let mut uploaded = 0_usize;
        for frame in frames {
            self.metrics.decoded_frames = self.metrics.decoded_frames.saturating_add(1);
            if self.decoded_queue.len() < self.max_decoded_frames {
                let _ = self.upload_and_enqueue_frame(frame, compositor)?;
                uploaded = uploaded.saturating_add(1);
            } else {
                self.overflow_decoded_frames.push_back(frame);
            }
        }
        Ok(uploaded)
    }

    /// Uploads a single `WaterKit` [`DecodedFrame`] onto `compositor`'s shared
    /// `wgpu::Device` via [`SharedDeviceFrameUploader`] and enqueues it for
    /// clock-synchronized presentation.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::ProcessRevoked`] or
    /// [`StreamingError::FrameQueueFull`].
    pub fn upload_and_enqueue_frame(
        &mut self,
        frame: DecodedFrame,
        compositor: &PageCompositor,
    ) -> Result<Duration, StreamingError> {
        self.ensure_live()?;
        if self.decoded_queue.len() >= self.max_decoded_frames {
            return Err(StreamingError::FrameQueueFull {
                queued_frames: self.decoded_queue.len(),
                max_frames: self.max_decoded_frames,
            });
        }

        let color = frame
            .color()
            .map_or(self.frame_color, frame_color_from_cicp);
        let pts = frame.timestamp();
        let gpu_frame = self
            .uploader
            .upload(frame, compositor.device(), compositor.queue());
        self.metrics.uploaded_gpu_frames = self.metrics.uploaded_gpu_frames.saturating_add(1);
        self.enqueue_gpu_frame(gpu_frame, Some(color))?;
        Ok(pts)
    }

    /// Enqueues a `WaterKit` [`GpuFrame`] already resident on the shared
    /// `wgpu::Device` for zero-copy YUV presentation.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::ProcessRevoked`] or
    /// [`StreamingError::FrameQueueFull`].
    pub fn enqueue_gpu_frame(
        &mut self,
        frame: GpuFrame,
        color: Option<FrameColor>,
    ) -> Result<(), StreamingError> {
        self.ensure_live()?;
        if self.decoded_queue.len() >= self.max_decoded_frames {
            return Err(StreamingError::FrameQueueFull {
                queued_frames: self.decoded_queue.len(),
                max_frames: self.max_decoded_frames,
            });
        }

        let pts = frame.timestamp();
        let resolved_color = color.unwrap_or(self.frame_color);
        self.decoded_queue.push_back(QueuedGpuFrame {
            pts,
            color: resolved_color,
            payload: QueuedGpuPayload::Yuv(frame),
        });
        Ok(())
    }

    /// Enqueues an externally produced RGB(A) `wgpu::Texture` resident on the
    /// shared `wgpu::Device` for zero-copy RGB presentation.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::ProcessRevoked`] or
    /// [`StreamingError::FrameQueueFull`].
    pub fn enqueue_rgb_frame(
        &mut self,
        pts: Duration,
        texture: wgpu::Texture,
        alpha: RgbAlpha,
        color: FrameColor,
    ) -> Result<(), StreamingError> {
        self.ensure_live()?;
        if self.decoded_queue.len() >= self.max_decoded_frames {
            return Err(StreamingError::FrameQueueFull {
                queued_frames: self.decoded_queue.len(),
                max_frames: self.max_decoded_frames,
            });
        }

        self.decoded_queue.push_back(QueuedGpuFrame {
            pts,
            color,
            payload: QueuedGpuPayload::Rgb { texture, alpha },
        });
        Ok(())
    }

    /// Starts or resumes playback.
    pub fn play(&mut self) {
        self.clock.play();
    }

    /// Pauses playback, freezing the currently presented video frame.
    pub fn pause(&mut self) {
        self.clock.pause();
    }

    /// Suspends playback (preserving whether playback should resume on
    /// [`Self::resume`]).
    pub fn suspend(&mut self) {
        self.clock.suspend();
    }

    /// Resumes playback from a suspended state without skipping over suspended
    /// wall-clock time.
    pub fn resume(&mut self) {
        self.clock.resume();
    }

    /// Seeks playback to `target`, reanchoring [`MediaClock`], updating
    /// [`AudioVideoSync`], and repositioning [`MseSourceBuffer`] to the nearest
    /// keyframe at or before `target`.
    pub fn seek(&mut self, target: Duration) {
        self.clock.seek(target);
        self.av_sync.on_seek(target);
        self.metrics.seek_count = self.metrics.seek_count.saturating_add(1);
        self.force_present_after_seek = true;

        self.overflow_decoded_frames.clear();
        if self.source_buffer.video_sample_count() > 0 {
            let _ = self.source_buffer.seek_to(target);
            self.decoded_queue.clear();
        } else {
            // Direct-frame mode: retain frames at or covering `target`.
            while self.decoded_queue.len() > 1
                && self
                    .decoded_queue
                    .get(1)
                    .is_some_and(|next| next.pts <= target)
            {
                let _ = self.decoded_queue.pop_front();
            }
        }

        debug!(
            codec = Format::NAME,
            target_ms = target.as_secs_f64() * 1000.0,
            seek_count = self.metrics.seek_count,
            "seeked StreamingVideoPipeline"
        );
    }

    /// Sets the playback rate multiplier, rejecting non-finite or non-positive
    /// rates cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::InvalidPlaybackRate`] if `rate` is invalid.
    pub fn set_playback_rate(&mut self, rate: f64) -> Result<(), StreamingError> {
        self.clock.set_playback_rate(rate)
    }

    /// Feeds an observed audio-clock timestamp into [`AudioVideoSync`] and
    /// synchronizes [`MediaClock`] when needed.
    pub fn update_audio_clock(&mut self, audio_pts: Duration) {
        self.av_sync.update_audio_clock(audio_pts, &mut self.clock);
    }

    /// Deterministically advances [`MediaClock`] by `wall_delta` scaled by the
    /// active playback rate (no-op when paused, suspended, or stopped).
    pub fn advance_clock(&mut self, wall_delta: Duration) -> Duration {
        let position = self.clock.advance(wall_delta);
        self.source_buffer.set_playback_position_hint(position);
        position
    }

    /// Evaluates queued GPU frames against the active playback / audio clock
    /// and commits the due frame zero-copy onto [`PageCompositor`].
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::ProcessRevoked`] or
    /// [`StreamingError::Compositor`].
    pub fn present_due_frame(
        &mut self,
        compositor: &PageCompositor,
    ) -> Result<PresentOutcome, StreamingError> {
        self.ensure_live()?;
        let reference_pts = self.av_sync.reference_time(&self.clock);
        self.source_buffer.set_playback_position_hint(reference_pts);

        if self.force_present_after_seek {
            return self.present_seek_target_frame(compositor, reference_pts);
        }

        if !self.clock.is_playing() {
            return Ok(PresentOutcome::Frozen {
                pts: self.metrics.last_presented_pts,
            });
        }

        loop {
            let Some(head_pts) = self.decoded_queue.front().map(|frame| frame.pts) else {
                return Ok(PresentOutcome::Idle);
            };

            // If multiple frames are already due (e.g. high playback rate or
            // burst catch-up), skip superseded older frames so presentation
            // tracks the active clock cleanly.
            let next_is_already_due = self
                .decoded_queue
                .get(1)
                .is_some_and(|next| next.pts <= reference_pts);
            if next_is_already_due && head_pts < reference_pts {
                let _ = self.decoded_queue.pop_front();
                self.metrics.dropped_frames = self.metrics.dropped_frames.saturating_add(1);
                trace!(
                    codec = Format::NAME,
                    dropped_pts_ms = head_pts.as_secs_f64() * 1000.0,
                    reference_pts_ms = reference_pts.as_secs_f64() * 1000.0,
                    "dropped superseded video frame to track playback clock"
                );
                continue;
            }

            match self.av_sync.evaluate_frame(head_pts, reference_pts) {
                FramePresentationDecision::Hold { wait, drift } => {
                    self.metrics.held_frames = self.metrics.held_frames.saturating_add(1);
                    return Ok(PresentOutcome::Held {
                        next_pts: head_pts,
                        wait,
                        drift,
                    });
                }
                FramePresentationDecision::Drop { drift } => {
                    // Only drop the very last frame if another frame exists to
                    // replace it; otherwise present it once rather than leaving
                    // the video layer stale forever.
                    if self.decoded_queue.len() > 1 {
                        let _ = self.decoded_queue.pop_front();
                        self.metrics.dropped_frames = self.metrics.dropped_frames.saturating_add(1);
                        debug!(
                            codec = Format::NAME,
                            dropped_pts_ms = head_pts.as_secs_f64() * 1000.0,
                            drift_ms = drift.as_millis_f64(),
                            "dropped late video frame to maintain <100ms AV sync"
                        );
                        continue;
                    }
                    let Some(frame) = self.decoded_queue.pop_front() else {
                        return Ok(PresentOutcome::Idle);
                    };
                    return self.commit_gpu_frame(compositor, frame, reference_pts);
                }
                FramePresentationDecision::Present { .. } => {
                    let Some(frame) = self.decoded_queue.pop_front() else {
                        return Ok(PresentOutcome::Idle);
                    };
                    return self.commit_gpu_frame(compositor, frame, reference_pts);
                }
            }
        }
    }

    /// Advances the media clock deterministically by `wall_delta` and presents
    /// any due GPU frame to `compositor`.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::ProcessRevoked`] or
    /// [`StreamingError::Compositor`].
    pub fn step_and_present(
        &mut self,
        compositor: &PageCompositor,
        wall_delta: Duration,
    ) -> Result<PresentOutcome, StreamingError> {
        self.ensure_live()?;
        let _ = self.advance_clock(wall_delta);
        self.present_due_frame(compositor)
    }

    /// Handles a crashed `WebContent` process by revoking this pipeline's
    /// decoder, buffers, GPU frames, and `PageCompositor` layers when
    /// `crashed_process` matches `self.owner_process`.
    ///
    /// Processes owned by a different [`WebContentProcessId`] are untouched and
    /// return `Ok(None)`.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::Compositor`] if `PageCompositor::revoke_process`
    /// fails.
    pub fn revoke_process(
        &mut self,
        compositor: &PageCompositor,
        crashed_process: WebContentProcessId,
    ) -> Result<Option<RevokeProcessReport>, StreamingError> {
        if crashed_process != self.owner_process {
            return Ok(None);
        }

        self.revoked = true;
        self.clock.stop();
        self.decoder = None;
        self.decoded_queue.clear();
        self.overflow_decoded_frames.clear();
        self.source_buffer.clear();
        self.av_sync.detach_audio_control();

        let report = compositor.revoke_process(crashed_process)?;
        self.layer_attached = false;

        warn!(
            codec = Format::NAME,
            backend_policy = Format::BACKEND_POLICY,
            process = %crashed_process,
            removed_layers = report.removed_layers,
            retired_frame_producers = report.retired_frame_producers,
            "revoked StreamingVideoPipeline after WebContent process crash"
        );
        Ok(Some(report))
    }

    /// Cleanly shuts down the pipeline, releasing its decoder, MSE buffers,
    /// queued GPU frames, and retained `PageCompositor` video layer.
    ///
    /// # Errors
    ///
    /// Returns [`StreamingError::Compositor`] if removing the retained video
    /// layer fails.
    pub fn shutdown(mut self, compositor: &PageCompositor) -> Result<(), StreamingError> {
        self.clock.stop();
        self.decoder = None;
        self.decoded_queue.clear();
        self.overflow_decoded_frames.clear();
        self.source_buffer.clear();
        self.av_sync.detach_audio_control();
        self.revoked = true;

        if self.layer_attached {
            let mut tx = CompositorTransaction::new();
            tx.remove_layer(self.video_layer_id);
            compositor.commit(tx)?;
            self.layer_attached = false;
        }

        info!(
            codec = Format::NAME,
            backend_policy = Format::BACKEND_POLICY,
            presented_frames = self.metrics.presented_frames,
            dropped_frames = self.metrics.dropped_frames,
            max_abs_drift_ms = self.metrics.max_observed_abs_drift.as_secs_f64() * 1000.0,
            "shut down StreamingVideoPipeline"
        );
        Ok(())
    }

    /// Returns the owning `WebContent` process ID.
    pub const fn owner_process(&self) -> WebContentProcessId {
        self.owner_process
    }

    /// Returns the retained `PageCompositor` video layer ID.
    pub const fn video_layer_id(&self) -> CompositorLayerId {
        self.video_layer_id
    }

    /// Returns `true` after [`Self::revoke_process`] or [`Self::shutdown`].
    pub const fn is_revoked(&self) -> bool {
        self.revoked
    }

    /// Returns the compile-time codec name (`h264`, `h265`, or `av1`).
    pub const fn codec_name(&self) -> &'static str {
        Format::NAME
    }

    /// Returns the compile-time codec backend policy.
    pub const fn backend_policy(&self) -> &'static str {
        Format::BACKEND_POLICY
    }

    /// Returns an immutable reference to the pipeline's [`MediaClock`].
    pub const fn clock(&self) -> &MediaClock {
        &self.clock
    }

    /// Returns an immutable reference to the pipeline's [`AudioVideoSync`].
    pub const fn av_sync(&self) -> &AudioVideoSync {
        &self.av_sync
    }

    /// Returns an immutable reference to the pipeline's [`MseSourceBuffer`].
    pub const fn source_buffer(&self) -> &MseSourceBuffer {
        &self.source_buffer
    }

    /// Returns a mutable reference to the pipeline's [`MseSourceBuffer`].
    pub const fn source_buffer_mut(&mut self) -> &mut MseSourceBuffer {
        &mut self.source_buffer
    }

    /// Returns the number of uploaded GPU frames awaiting presentation.
    pub fn queued_frame_count(&self) -> usize {
        self.decoded_queue.len()
    }

    /// Returns current structured playback and A/V sync metrics.
    pub const fn metrics(&self) -> &StreamingMetrics {
        &self.metrics
    }

    fn ensure_live(&self) -> Result<(), StreamingError> {
        if self.revoked {
            return Err(StreamingError::ProcessRevoked(self.owner_process));
        }
        Ok(())
    }

    fn configure_decoder_from_tracks(&mut self) -> Result<(), StreamingError> {
        let track = self
            .source_buffer
            .video_track()
            .ok_or(StreamingError::MissingVideoTrack)?
            .clone();

        if !codec_matches_format(track.codec(), Format::CODEC) {
            return Err(StreamingError::CodecMismatch {
                expected: Format::NAME,
                found: track.codec(),
            });
        }

        if let Some(color_info) = track.video_color_info() {
            self.frame_color = frame_color_from_video_info(color_info);
        }

        let dimensions = track.video_dimensions().ok_or_else(|| {
            StreamingError::Container(VideoError::Container(String::from(
                "video track in initialization segment has no coded dimensions",
            )))
        })?;
        let config_bytes = track.decoder_configuration();
        let codec_config = if config_bytes.is_empty() {
            None
        } else {
            Some(config_bytes)
        };
        let decoder = MediaDecoder::<Format>::new(
            codec_config,
            dimensions.width.get(),
            dimensions.height.get(),
        )?;
        self.decoder = Some(decoder);

        info!(
            codec = Format::NAME,
            backend_policy = Format::BACKEND_POLICY,
            width = dimensions.width.get(),
            height = dimensions.height.get(),
            timescale = track.timescale().get(),
            "initialized StreamingVideoPipeline decoder from CMAF track"
        );
        Ok(())
    }

    fn present_seek_target_frame(
        &mut self,
        compositor: &PageCompositor,
        target: Duration,
    ) -> Result<PresentOutcome, StreamingError> {
        if self.decoded_queue.is_empty() {
            return Ok(PresentOutcome::Idle);
        }

        // Drop pre-roll frames strictly older than a newer frame that is still
        // at or before `target`.
        while self.decoded_queue.len() > 1
            && self
                .decoded_queue
                .get(1)
                .is_some_and(|next| next.pts <= target)
        {
            let _ = self.decoded_queue.pop_front();
        }

        // If the head frame is still strictly before `target` and a frame at
        // `target` hasn't been decoded yet, wait for more decoded frames if
        // unread samples remain in the MSE buffer.
        if self
            .decoded_queue
            .front()
            .is_some_and(|head| head.pts < target)
            && self.decoded_queue.len() == 1
            && self.source_buffer.remaining_video_samples() > 0
        {
            return Ok(PresentOutcome::Idle);
        }

        let Some(frame) = self.decoded_queue.pop_front() else {
            return Ok(PresentOutcome::Idle);
        };
        self.force_present_after_seek = false;
        self.commit_gpu_frame(compositor, frame, target)
    }

    fn commit_gpu_frame(
        &mut self,
        compositor: &PageCompositor,
        frame: QueuedGpuFrame,
        reference_pts: Duration,
    ) -> Result<PresentOutcome, StreamingError> {
        let pts = frame.pts;
        let mut tx = CompositorTransaction::new();
        match frame.payload {
            QueuedGpuPayload::Yuv(gpu_frame) => {
                tx.attach_external_yuv_frame(
                    self.video_layer_id,
                    gpu_frame.y_texture().clone(),
                    gpu_frame.uv_texture().clone(),
                    frame.color,
                    self.source_rate,
                );
            }
            QueuedGpuPayload::Rgb { texture, alpha } => {
                tx.attach_external_rgb_frame(self.video_layer_id, texture, alpha, frame.color);
            }
        }
        compositor.commit(tx)?;

        let drift = self.av_sync.record_presented(pts, reference_pts);
        self.metrics.presented_frames = self.metrics.presented_frames.saturating_add(1);
        self.metrics.last_presented_pts = Some(pts);
        self.metrics.last_drift = drift;
        if drift.abs_duration() > self.metrics.max_observed_abs_drift {
            self.metrics.max_observed_abs_drift = drift.abs_duration();
        }

        trace!(
            codec = Format::NAME,
            backend_policy = Format::BACKEND_POLICY,
            layer = %self.video_layer_id,
            pts_ms = pts.as_secs_f64() * 1000.0,
            drift_ms = drift.as_millis_f64(),
            presented_frames = self.metrics.presented_frames,
            dropped_frames = self.metrics.dropped_frames,
            "presented zero-copy video frame to PageCompositor"
        );

        Ok(PresentOutcome::Presented { pts, drift })
    }
}

const fn codec_matches_format(container_codec: Codec, format_codec: CodecType) -> bool {
    matches!(
        (container_codec, format_codec),
        (Codec::H264, CodecType::H264)
            | (Codec::H265, CodecType::H265)
            | (Codec::Av1, CodecType::Av1)
    )
}

/// `WebCore` `MediaPlayerEnums::SupportsType` ABI values.
pub const MEDIA_SUPPORTS_NOT: u8 = 0;
/// `WebCore` `MediaPlayerEnums::SupportsType::MayBeSupported`.
pub const MEDIA_SUPPORTS_MAYBE: u8 = 1;
/// `WebCore` `MediaPlayerEnums::SupportsType::IsSupported` (`probably`).
pub const MEDIA_SUPPORTS_PROBABLY: u8 = 2;

/// `WebCore` `MediaPlayerEnums::ReadyState` ABI values.
pub const READY_STATE_HAVE_NOTHING: u8 = 0;
/// `WebCore` `MediaPlayerEnums::ReadyState::HaveMetadata`.
pub const READY_STATE_HAVE_METADATA: u8 = 1;
/// `WebCore` `MediaPlayerEnums::ReadyState::HaveCurrentData`.
pub const READY_STATE_HAVE_CURRENT_DATA: u8 = 2;
/// `WebCore` `MediaPlayerEnums::ReadyState::HaveFutureData`.
pub const READY_STATE_HAVE_FUTURE_DATA: u8 = 3;
/// `WebCore` `MediaPlayerEnums::ReadyState::HaveEnoughData`.
pub const READY_STATE_HAVE_ENOUGH_DATA: u8 = 4;

const SESSION_DECODE_AHEAD_FRAMES: usize = 6;
// Streaming readiness requires two future pictures until end-of-stream.
const SESSION_ENOUGH_DATA_FRAMES: usize = 2;
const SESSION_BFRAME_REORDER_DEPTH: usize = 4;
const SESSION_MAX_DECODE_SAMPLES_PER_TICK: usize = 2;
const SESSION_MAX_DECODED_BGRA_FRAMES: usize = 16;
const SESSION_MAX_PROGRESSIVE_BYTES: usize = 64 * 1024 * 1024;

fn av1_available() -> bool {
    static AV1: OnceLock<bool> = OnceLock::new();
    *AV1.get_or_init(probe_codec_available::<Av1>)
}

fn h264_hw_available() -> bool {
    static H264_HW: OnceLock<bool> = OnceLock::new();
    *H264_HW.get_or_init(probe_codec_available::<H264>)
}

fn h265_hw_available() -> bool {
    static H265_HW: OnceLock<bool> = OnceLock::new();
    *H265_HW.get_or_init(probe_codec_available::<H265>)
}

/// Probes whether Monel's `WaterKit` media engine supports a MIME container and
/// optional RFC 6381 codec list.
///
/// Returns `0` (`NotSupported`), `1` (`MayBeSupported`), or `2`
/// (`ProbablySupported`). H.264 (`avc1`/`avc3`) and H.265 (`hvc1`/`hev1`) are
/// reported supported strictly when `WaterKit`'s platform hardware decoder is
/// available; software H.264/H.265 decoding is never offered.
pub fn probe_media_type_support(mime: &str, codecs: &str) -> u8 {
    let trimmed_mime = mime.trim();
    if trimmed_mime.is_empty() {
        return MEDIA_SUPPORTS_NOT;
    }

    let (base_mime, embedded_codecs) = split_mime_and_codecs(trimmed_mime);
    let normalized_mime = base_mime.to_ascii_lowercase();
    let is_video_mp4 = matches!(
        normalized_mime.as_str(),
        "video/mp4" | "video/quicktime" | "application/mp4"
    );
    let is_audio_mp4 = normalized_mime == "audio/mp4";
    if !is_video_mp4 && !is_audio_mp4 {
        return MEDIA_SUPPORTS_NOT;
    }

    let codec_list_raw = if codecs.trim().is_empty() {
        embedded_codecs.unwrap_or("")
    } else {
        codecs.trim()
    };

    if codec_list_raw.is_empty() {
        let any_supported = if is_video_mp4 {
            av1_available() || h264_hw_available() || h265_hw_available()
        } else {
            true
        };
        return if any_supported {
            MEDIA_SUPPORTS_MAYBE
        } else {
            MEDIA_SUPPORTS_NOT
        };
    }

    let mut saw_any_codec = false;
    for raw_token in codec_list_raw.split(',') {
        let token = raw_token
            .trim()
            .trim_matches(|ch| ch == '"' || ch == '\'')
            .to_ascii_lowercase();
        if token.is_empty() {
            continue;
        }
        saw_any_codec = true;
        let supported = if token == "av1" || token.starts_with("av01") {
            is_video_mp4 && av1_available()
        } else if token == "h264" || token.starts_with("avc1") || token.starts_with("avc3") {
            is_video_mp4 && h264_hw_available()
        } else if token == "h265"
            || token == "hevc"
            || token.starts_with("hvc1")
            || token.starts_with("hev1")
        {
            is_video_mp4 && h265_hw_available()
        } else {
            token == "aac" || token == "mp4a" || token.starts_with("mp4a.40")
        };
        if !supported {
            return MEDIA_SUPPORTS_NOT;
        }
    }

    if saw_any_codec {
        MEDIA_SUPPORTS_PROBABLY
    } else {
        MEDIA_SUPPORTS_MAYBE
    }
}

fn split_mime_and_codecs(mime: &str) -> (&str, Option<&str>) {
    let mut parts = mime.split(';');
    let base = parts.next().map_or("", str::trim);
    for param in parts {
        let param = param.trim();
        if let Some((key, value)) = param.split_once('=')
            && key.trim().eq_ignore_ascii_case("codecs")
        {
            let unquoted = value.trim().trim_matches(|ch| ch == '"' || ch == '\'');
            return (base, Some(unquoted));
        }
    }
    (base, None)
}

/// Decoded video frame converted to tightly packed opaque `BGRA8` pixels for
/// `WebCore` `GraphicsContext` painting.
#[derive(Debug, Clone)]
pub struct DecodedBgraFrame {
    /// Coded width in pixels.
    pub width: u32,
    /// Coded height in pixels.
    pub height: u32,
    /// Presentation timestamp on the media timeline.
    pub pts: Duration,
    /// Tightly packed `width * height * 4` bytes in `[B, G, R, A]` order (`A = 255`).
    pub bgra: Vec<u8>,
}

const YUV_FIXED_SHIFT: i32 = 14;
const YUV_FIXED_HALF: i32 = 1 << (YUV_FIXED_SHIFT - 1);

#[derive(Debug, Clone, Copy)]
struct YuvFixedCoeffs {
    y_offset: i32,
    c_offset: i32,
    cy: i32,
    crv: i32,
    cgu: i32,
    cgv: i32,
    cbu: i32,
}

impl YuvFixedCoeffs {
    const fn new(
        y_offset: i32,
        c_offset: i32,
        cy: i32,
        crv: i32,
        cgu: i32,
        cgv: i32,
        cbu: i32,
    ) -> Self {
        Self {
            y_offset,
            c_offset,
            cy,
            crv,
            cgu,
            cgv,
            cbu,
        }
    }

    #[inline]
    const fn chroma_offsets(self, raw_u: i32, raw_v: i32) -> (i32, i32, i32) {
        let chroma_u = raw_u - self.c_offset;
        let chroma_v = raw_v - self.c_offset;
        (
            self.cbu * chroma_u + YUV_FIXED_HALF,
            self.cgu * chroma_u + self.cgv * chroma_v + YUV_FIXED_HALF,
            self.crv * chroma_v + YUV_FIXED_HALF,
        )
    }
}

const fn yuv_fixed_coeffs(
    matrix: MatrixCoefficients,
    full_range: bool,
    layout: DecodedPixelLayout,
) -> YuvFixedCoeffs {
    use DecodedPixelLayout::{Nv12, P010};
    use MatrixCoefficients::{Bt601, Bt709, Bt2020ConstantLuminance, Bt2020NonConstantLuminance};
    match (layout, matrix, full_range) {
        (Nv12, Bt601, false) => {
            YuvFixedCoeffs::new(16, 128, 19_077, 26_149, -6_419, -13_320, 33_050)
        }
        (Nv12, Bt601, true) => YuvFixedCoeffs::new(0, 128, 16_384, 22_970, -5_638, -11_700, 29_032),
        (Nv12, Bt709, false) => {
            YuvFixedCoeffs::new(16, 128, 19_077, 29_372, -3_494, -8_731, 34_610)
        }
        (Nv12, Bt709, true) => YuvFixedCoeffs::new(0, 128, 16_384, 25_802, -3_069, -7_670, 30_402),
        (Nv12, Bt2020NonConstantLuminance | Bt2020ConstantLuminance, false) => {
            YuvFixedCoeffs::new(16, 128, 19_077, 27_503, -3_069, -10_657, 35_091)
        }
        (Nv12, Bt2020NonConstantLuminance | Bt2020ConstantLuminance, true) => {
            YuvFixedCoeffs::new(0, 128, 16_384, 24_160, -2_696, -9_361, 30_825)
        }
        (P010, Bt601, false) => YuvFixedCoeffs::new(64, 512, 4_769, 6_537, -1_605, -3_330, 8_263),
        (P010, Bt601, true) => YuvFixedCoeffs::new(0, 512, 4_084, 5_726, -1_405, -2_917, 7_237),
        (P010, Bt709, false) => YuvFixedCoeffs::new(64, 512, 4_769, 7_343, -873, -2_183, 8_652),
        (P010, Bt709, true) => YuvFixedCoeffs::new(0, 512, 4_084, 6_431, -765, -1_912, 7_578),
        (P010, Bt2020NonConstantLuminance | Bt2020ConstantLuminance, false) => {
            YuvFixedCoeffs::new(64, 512, 4_769, 6_876, -767, -2_664, 8_773)
        }
        (P010, Bt2020NonConstantLuminance | Bt2020ConstantLuminance, true) => {
            YuvFixedCoeffs::new(0, 512, 4_084, 6_022, -672, -2_333, 7_684)
        }
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
const fn clamp_u8(value: i32) -> u8 {
    if value <= 0 {
        0
    } else if value >= 255 {
        255
    } else {
        value as u8
    }
}

#[inline]
fn write_bgra_pixel(dst: &mut [u8], y_scaled: i32, b_chroma: i32, g_chroma: i32, r_chroma: i32) {
    dst[0] = clamp_u8((y_scaled + b_chroma) >> YUV_FIXED_SHIFT);
    dst[1] = clamp_u8((y_scaled + g_chroma) >> YUV_FIXED_SHIFT);
    dst[2] = clamp_u8((y_scaled + r_chroma) >> YUV_FIXED_SHIFT);
    dst[3] = 255;
}

fn convert_nv12_single_row(
    y_row: &[u8],
    uv_row: &[u8],
    out_row: &mut [u8],
    pairs: usize,
    has_odd_col: bool,
    coeffs: YuvFixedCoeffs,
) {
    for ((y_pair, uv), dst) in y_row[..pairs * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .zip(uv_row[..pairs * 2].as_chunks::<2>().0.iter())
        .zip(out_row[..pairs * 8].as_chunks_mut::<8>().0.iter_mut())
    {
        let (b_ch, g_ch, r_ch) = coeffs.chroma_offsets(i32::from(uv[0]), i32::from(uv[1]));
        let y0 = (i32::from(y_pair[0]) - coeffs.y_offset) * coeffs.cy;
        let y1 = (i32::from(y_pair[1]) - coeffs.y_offset) * coeffs.cy;
        write_bgra_pixel(&mut dst[0..4], y0, b_ch, g_ch, r_ch);
        write_bgra_pixel(&mut dst[4..8], y1, b_ch, g_ch, r_ch);
    }

    if has_odd_col {
        let last_col = pairs * 2;
        let (b_ch, g_ch, r_ch) =
            coeffs.chroma_offsets(i32::from(uv_row[last_col]), i32::from(uv_row[last_col + 1]));
        let y0 = (i32::from(y_row[last_col]) - coeffs.y_offset) * coeffs.cy;
        write_bgra_pixel(
            &mut out_row[last_col * 4..last_col * 4 + 4],
            y0,
            b_ch,
            g_ch,
            r_ch,
        );
    }
}

fn convert_nv12_planes_to_bgra(
    biplanar: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
    coeffs: YuvFixedCoeffs,
    bgra: &mut [u8],
) {
    let uv_stride = width.div_ceil(2) * 2;
    let y_plane_len = y_stride * height;
    let required_len = y_plane_len + uv_stride * height.div_ceil(2);
    let out_stride = width * 4;
    if width == 0
        || height == 0
        || biplanar.len() < required_len
        || bgra.len() < out_stride * height
    {
        return;
    }

    let (y_plane, uv_plane) = biplanar.split_at(y_plane_len);
    let pairs = width / 2;
    let has_odd_col = (width & 1) != 0;

    let mut row = 0;
    while row + 1 < height {
        let uv_row = row >> 1;
        let y0_row = &y_plane[row * y_stride..row * y_stride + width];
        let y1_row = &y_plane[(row + 1) * y_stride..(row + 1) * y_stride + width];
        let uv_row_slice = &uv_plane[uv_row * uv_stride..uv_row * uv_stride + uv_stride];
        let (out0_row, out1_row) =
            bgra[row * out_stride..(row + 2) * out_stride].split_at_mut(out_stride);

        let y0_pairs = y0_row[..pairs * 2].as_chunks::<2>().0.iter();
        let y1_pairs = y1_row[..pairs * 2].as_chunks::<2>().0.iter();
        let uv_pairs = uv_row_slice[..pairs * 2].as_chunks::<2>().0.iter();
        let out0_pairs = out0_row[..pairs * 8].as_chunks_mut::<8>().0.iter_mut();
        let out1_pairs = out1_row[..pairs * 8].as_chunks_mut::<8>().0.iter_mut();

        for ((((y0, y1), uv), dst0), dst1) in y0_pairs
            .zip(y1_pairs)
            .zip(uv_pairs)
            .zip(out0_pairs)
            .zip(out1_pairs)
        {
            let (b_ch, g_ch, r_ch) = coeffs.chroma_offsets(i32::from(uv[0]), i32::from(uv[1]));
            let y00 = (i32::from(y0[0]) - coeffs.y_offset) * coeffs.cy;
            let y01 = (i32::from(y0[1]) - coeffs.y_offset) * coeffs.cy;
            write_bgra_pixel(&mut dst0[0..4], y00, b_ch, g_ch, r_ch);
            write_bgra_pixel(&mut dst0[4..8], y01, b_ch, g_ch, r_ch);
            let y10 = (i32::from(y1[0]) - coeffs.y_offset) * coeffs.cy;
            let y11 = (i32::from(y1[1]) - coeffs.y_offset) * coeffs.cy;
            write_bgra_pixel(&mut dst1[0..4], y10, b_ch, g_ch, r_ch);
            write_bgra_pixel(&mut dst1[4..8], y11, b_ch, g_ch, r_ch);
        }

        if has_odd_col {
            let last_col = pairs * 2;
            let (b_ch, g_ch, r_ch) = coeffs.chroma_offsets(
                i32::from(uv_row_slice[last_col]),
                i32::from(uv_row_slice[last_col + 1]),
            );
            let y0 = (i32::from(y0_row[last_col]) - coeffs.y_offset) * coeffs.cy;
            let y1 = (i32::from(y1_row[last_col]) - coeffs.y_offset) * coeffs.cy;
            write_bgra_pixel(
                &mut out0_row[last_col * 4..last_col * 4 + 4],
                y0,
                b_ch,
                g_ch,
                r_ch,
            );
            write_bgra_pixel(
                &mut out1_row[last_col * 4..last_col * 4 + 4],
                y1,
                b_ch,
                g_ch,
                r_ch,
            );
        }

        row += 2;
    }

    if row < height {
        let uv_row = row >> 1;
        convert_nv12_single_row(
            &y_plane[row * y_stride..row * y_stride + width],
            &uv_plane[uv_row * uv_stride..uv_row * uv_stride + uv_stride],
            &mut bgra[row * out_stride..(row + 1) * out_stride],
            pairs,
            has_odd_col,
            coeffs,
        );
    }
}

#[inline]
fn p010_sample(lo: u8, hi: u8) -> i32 {
    i32::from(u16::from_le_bytes([lo, hi]) >> 6)
}

fn convert_p010_single_row(
    y_row: &[u8],
    uv_row: &[u8],
    out_row: &mut [u8],
    pairs: usize,
    has_odd_col: bool,
    coeffs: YuvFixedCoeffs,
) {
    for ((y_pair, uv), dst) in y_row[..pairs * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(uv_row[..pairs * 4].as_chunks::<4>().0.iter())
        .zip(out_row[..pairs * 8].as_chunks_mut::<8>().0.iter_mut())
    {
        let (b_ch, g_ch, r_ch) =
            coeffs.chroma_offsets(p010_sample(uv[0], uv[1]), p010_sample(uv[2], uv[3]));
        let y0 = (p010_sample(y_pair[0], y_pair[1]) - coeffs.y_offset) * coeffs.cy;
        let y1 = (p010_sample(y_pair[2], y_pair[3]) - coeffs.y_offset) * coeffs.cy;
        write_bgra_pixel(&mut dst[0..4], y0, b_ch, g_ch, r_ch);
        write_bgra_pixel(&mut dst[4..8], y1, b_ch, g_ch, r_ch);
    }

    if has_odd_col {
        let last_col = pairs * 2;
        let uv_off = pairs * 4;
        let (b_ch, g_ch, r_ch) = coeffs.chroma_offsets(
            p010_sample(uv_row[uv_off], uv_row[uv_off + 1]),
            p010_sample(uv_row[uv_off + 2], uv_row[uv_off + 3]),
        );
        let y0 = (p010_sample(y_row[last_col * 2], y_row[last_col * 2 + 1]) - coeffs.y_offset)
            * coeffs.cy;
        write_bgra_pixel(
            &mut out_row[last_col * 4..last_col * 4 + 4],
            y0,
            b_ch,
            g_ch,
            r_ch,
        );
    }
}

fn convert_p010_planes_to_bgra(
    biplanar: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
    coeffs: YuvFixedCoeffs,
    bgra: &mut [u8],
) {
    let uv_stride = width.div_ceil(2) * 4;
    let y_plane_len = y_stride * height;
    let required_len = y_plane_len + uv_stride * height.div_ceil(2);
    let out_stride = width * 4;
    if width == 0
        || height == 0
        || biplanar.len() < required_len
        || bgra.len() < out_stride * height
    {
        return;
    }

    let (y_plane, uv_plane) = biplanar.split_at(y_plane_len);
    let pairs = width / 2;
    let has_odd_col = (width & 1) != 0;

    let mut row = 0;
    while row + 1 < height {
        let uv_row = row >> 1;
        let y0_row = &y_plane[row * y_stride..row * y_stride + width * 2];
        let y1_row = &y_plane[(row + 1) * y_stride..(row + 1) * y_stride + width * 2];
        let uv_row_slice = &uv_plane[uv_row * uv_stride..uv_row * uv_stride + uv_stride];
        let (out0_row, out1_row) =
            bgra[row * out_stride..(row + 2) * out_stride].split_at_mut(out_stride);

        let y0_pairs = y0_row[..pairs * 4].as_chunks::<4>().0.iter();
        let y1_pairs = y1_row[..pairs * 4].as_chunks::<4>().0.iter();
        let uv_pairs = uv_row_slice[..pairs * 4].as_chunks::<4>().0.iter();
        let out0_pairs = out0_row[..pairs * 8].as_chunks_mut::<8>().0.iter_mut();
        let out1_pairs = out1_row[..pairs * 8].as_chunks_mut::<8>().0.iter_mut();

        for ((((y0, y1), uv), dst0), dst1) in y0_pairs
            .zip(y1_pairs)
            .zip(uv_pairs)
            .zip(out0_pairs)
            .zip(out1_pairs)
        {
            let (b_ch, g_ch, r_ch) =
                coeffs.chroma_offsets(p010_sample(uv[0], uv[1]), p010_sample(uv[2], uv[3]));
            let y00 = (p010_sample(y0[0], y0[1]) - coeffs.y_offset) * coeffs.cy;
            let y01 = (p010_sample(y0[2], y0[3]) - coeffs.y_offset) * coeffs.cy;
            write_bgra_pixel(&mut dst0[0..4], y00, b_ch, g_ch, r_ch);
            write_bgra_pixel(&mut dst0[4..8], y01, b_ch, g_ch, r_ch);
            let y10 = (p010_sample(y1[0], y1[1]) - coeffs.y_offset) * coeffs.cy;
            let y11 = (p010_sample(y1[2], y1[3]) - coeffs.y_offset) * coeffs.cy;
            write_bgra_pixel(&mut dst1[0..4], y10, b_ch, g_ch, r_ch);
            write_bgra_pixel(&mut dst1[4..8], y11, b_ch, g_ch, r_ch);
        }

        if has_odd_col {
            let last_col = pairs * 2;
            let uv_off = pairs * 4;
            let (b_ch, g_ch, r_ch) = coeffs.chroma_offsets(
                p010_sample(uv_row_slice[uv_off], uv_row_slice[uv_off + 1]),
                p010_sample(uv_row_slice[uv_off + 2], uv_row_slice[uv_off + 3]),
            );
            let y0 = (p010_sample(y0_row[last_col * 2], y0_row[last_col * 2 + 1])
                - coeffs.y_offset)
                * coeffs.cy;
            let y1 = (p010_sample(y1_row[last_col * 2], y1_row[last_col * 2 + 1])
                - coeffs.y_offset)
                * coeffs.cy;
            write_bgra_pixel(
                &mut out0_row[last_col * 4..last_col * 4 + 4],
                y0,
                b_ch,
                g_ch,
                r_ch,
            );
            write_bgra_pixel(
                &mut out1_row[last_col * 4..last_col * 4 + 4],
                y1,
                b_ch,
                g_ch,
                r_ch,
            );
        }

        row += 2;
    }

    if row < height {
        let uv_row = row >> 1;
        convert_p010_single_row(
            &y_plane[row * y_stride..row * y_stride + width * 2],
            &uv_plane[uv_row * uv_stride..uv_row * uv_stride + uv_stride],
            &mut bgra[row * out_stride..(row + 1) * out_stride],
            pairs,
            has_odd_col,
            coeffs,
        );
    }
}

fn convert_biplanar_to_bgra(
    biplanar: &[u8],
    width: u32,
    height: u32,
    layout: DecodedPixelLayout,
    y_row_bytes: usize,
    matrix: MatrixCoefficients,
    full_range: bool,
) -> Vec<u8> {
    let frame_width = width as usize;
    let frame_height = height as usize;
    let mut bgra = vec![0_u8; frame_width.saturating_mul(frame_height).saturating_mul(4)];
    let coeffs = yuv_fixed_coeffs(matrix, full_range, layout);
    match layout {
        DecodedPixelLayout::Nv12 => {
            convert_nv12_planes_to_bgra(
                biplanar,
                frame_width,
                frame_height,
                y_row_bytes,
                coeffs,
                &mut bgra,
            );
        }
        DecodedPixelLayout::P010 => {
            convert_p010_planes_to_bgra(
                biplanar,
                frame_width,
                frame_height,
                y_row_bytes,
                coeffs,
                &mut bgra,
            );
        }
    }
    bgra
}

fn convert_decoded_frame_to_bgra_with_scratch(
    frame: &DecodedFrame,
    fallback_color: VideoColorInfo,
    scratch: &mut Vec<u8>,
) -> DecodedBgraFrame {
    let width = frame.width();
    let height = frame.height();
    let layout = frame.pixel_layout();
    let pts = frame.timestamp();

    let packed_len = layout.packed_len(width, height);
    scratch.resize(packed_len, 0);
    let _ = frame.copy_to_buffer(&mut scratch[..packed_len]);

    let (matrix, full_range) = frame.color().map_or(
        (
            fallback_color.matrix,
            matches!(fallback_color.range, ColorRange::Full),
        ),
        |cicp| {
            let m = MatrixCoefficients::from_cicp(cicp.matrix).unwrap_or(fallback_color.matrix);
            (m, cicp.full_range)
        },
    );

    let y_row_bytes = layout.bytes_per_row(width);
    let bgra = convert_biplanar_to_bgra(
        &scratch[..packed_len],
        width,
        height,
        layout,
        y_row_bytes,
        matrix,
        full_range,
    );

    DecodedBgraFrame {
        width,
        height,
        pts,
        bgra,
    }
}

/// Converts a `WaterKit` bi-planar `NV12` or `P010` [`DecodedFrame`] into a
/// tightly packed `BGRA8` frame honoring bitstream CICP or container
/// [`VideoColorInfo`].
pub fn convert_decoded_frame_to_bgra(
    frame: &DecodedFrame,
    fallback_color: VideoColorInfo,
) -> DecodedBgraFrame {
    let mut scratch = Vec::new();
    convert_decoded_frame_to_bgra_with_scratch(frame, fallback_color, &mut scratch)
}

/// Summary returned by [`MediaPlayerSession::append_bytes`].
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct MediaSessionAppendOutcome {
    /// `true` when the append completed without fatal container/codec errors.
    pub ok: bool,
    /// `true` when the append was rejected due to bounded-memory quota limits.
    pub quota_exceeded: bool,
    /// `true` once container metadata (`moov`) has been parsed.
    pub initialized: bool,
    /// Whether a video track is present.
    pub has_video: bool,
    /// Whether an audio track is present.
    pub has_audio: bool,
    /// Natural video width in pixels (`0` until metadata is known).
    pub width: u32,
    /// Natural video height in pixels (`0` until metadata is known).
    pub height: u32,
    /// Known duration in seconds (`f64::NAN` if not yet known).
    pub duration_s: f64,
    /// Current `WebCore` `ReadyState` (`0..=4`).
    pub ready_state: u8,
    /// Diagnostic error string when `!ok`, empty on success.
    pub error_message: String,
}

/// Instantaneous snapshot returned by [`MediaPlayerSession::tick_and_state`].
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct MediaSessionSnapshot {
    /// Current playback time in seconds.
    pub current_time_s: f64,
    /// Known duration in seconds (`f64::NAN` when unknown).
    pub duration_s: f64,
    /// Natural video width in pixels.
    pub width: u32,
    /// Natural video height in pixels.
    pub height: u32,
    /// Current `WebCore` `ReadyState` (`0..=4`).
    pub ready_state: u8,
    /// Whether playback is currently paused.
    pub paused: bool,
    /// Whether playback has reached the end of stream.
    pub ended: bool,
    /// Whether a video track is active.
    pub has_video: bool,
    /// Whether an audio track is active.
    pub has_audio: bool,
    /// Monotonic counter incremented every time a new video frame becomes active.
    pub frame_sequence: u64,
    /// Sticky diagnostic error message if a fatal media error occurred.
    pub error_message: String,
}

/// Result returned by [`MediaPlayerSession::copy_current_frame_bgra`].
#[derive(Debug, Clone, Copy)]
pub struct MediaSessionFrameCopy {
    /// Width of the current video frame in pixels (`0` if none).
    pub width: u32,
    /// Height of the current video frame in pixels (`0` if none).
    pub height: u32,
    /// Presentation timestamp of the current frame in seconds.
    pub pts_seconds: f64,
    /// Monotonic frame sequence number.
    pub frame_sequence: u64,
    /// `true` when `out_bgra` was populated with `width * height * 4` BGRA8 bytes.
    pub copied: bool,
}

// WaterKit serializes the track's decoder record in an avcC box.
fn avc_length_size(config: &[u8]) -> Option<usize> {
    let (record, consumed) = transmux::parse_box(config).ok()?;
    if consumed != config.len() || record.header.box_type.0 != *b"avcC" {
        return None;
    }
    let avc = transmux::AVCConfigurationBox::parse_body(record.body).ok()?;
    Some(usize::from(avc.config.length_size_minus_one) + 1)
}

// H.264 sections 7.3.1 and 7.4.1: header 0x01 is a non-IDR slice with
// nal_ref_idc == 0. Only discard complete access units made of these slices.
// In particular, never discard an in-band parameter set or SEI message.
fn disposable_avc(sample: &EncodedSample, length_size: usize) -> bool {
    if sample.is_keyframe() || sample.is_discontinuity() || sample.encryption().is_some() {
        return false;
    }
    transmux::iter_length_prefixed_nals_with(sample.data(), length_size)
        .is_ok_and(|nals| !nals.is_empty() && nals.iter().all(|nal| matches!(*nal, [0x01, _, ..])))
}

enum ActiveVideoDecoder {
    Av1(MediaDecoder<Av1>),
    H264 {
        decoder: MediaDecoder<H264>,
        length_size: Option<usize>,
    },
    H265(MediaDecoder<H265>),
}

impl std::fmt::Debug for ActiveVideoDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Av1(_) => f.write_str("ActiveVideoDecoder::Av1"),
            Self::H264 { .. } => f.write_str("ActiveVideoDecoder::H264"),
            Self::H265(_) => f.write_str("ActiveVideoDecoder::H265"),
        }
    }
}

impl ActiveVideoDecoder {
    fn open(
        codec: Codec,
        codec_config: Option<&[u8]>,
        width: u32,
        height: u32,
    ) -> Result<Self, StreamingError> {
        match codec {
            Codec::Av1 => Ok(Self::Av1(MediaDecoder::<Av1>::new(
                codec_config,
                width,
                height,
            )?)),
            Codec::H264 => Ok(Self::H264 {
                length_size: codec_config.and_then(avc_length_size),
                decoder: MediaDecoder::<H264>::new(codec_config, width, height)?,
            }),
            Codec::H265 => Ok(Self::H265(MediaDecoder::<H265>::new(
                codec_config,
                width,
                height,
            )?)),
            other => Err(StreamingError::Codec(CodecError::Unsupported(format!(
                "unsupported video codec {other:?}"
            )))),
        }
    }

    fn decode(&mut self, packet: DecodePacket<'_>) -> waterkit_codec::DecodeStream {
        match self {
            Self::Av1(dec) => dec.decode(packet),
            Self::H264 { decoder, .. } => decoder.decode(packet),
            Self::H265(dec) => dec.decode(packet),
        }
    }

    fn drain(&mut self) -> waterkit_codec::DecodeStream {
        match self {
            Self::Av1(dec) => dec.drain(),
            Self::H264 { decoder, .. } => decoder.drain(),
            Self::H265(dec) => dec.drain(),
        }
    }
}

enum VideoDecodeCommand {
    Decode {
        sample: EncodedSample,
        pts: Duration,
        following_references: Vec<(EncodedSample, Duration)>,
        picture_start: Option<Duration>,
        fallback_color: VideoColorInfo,
    },
    Drain {
        fallback_color: VideoColorInfo,
    },
}

enum VideoDecodeOutput {
    Frame(DecodedBgraFrame),
    Error(String),
    Drained,
}

/// Dedicated per-session background video decode + YUV->BGRA worker thread.
///
/// Offloads software decode (e.g. AV1 `rav1d`) and color conversion off the
/// `MediaBroker` control/audio/clock loop while guaranteeing clean, deadlock-free
/// shutdown and thread join on `Drop`.
struct VideoDecodeWorker {
    cmd_tx: Option<SyncSender<VideoDecodeCommand>>,
    output_rx: Option<Receiver<VideoDecodeOutput>>,
    in_flight_batches: Arc<AtomicUsize>,
    drain_pending: bool,
    cancel: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl std::fmt::Debug for VideoDecodeWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoDecodeWorker")
            .field(
                "in_flight_batches",
                &self.in_flight_batches.load(Ordering::Relaxed),
            )
            .field("drain_pending", &self.drain_pending)
            .finish_non_exhaustive()
    }
}

impl Drop for VideoDecodeWorker {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        // Close both channels BEFORE joining so a worker blocked on either
        // `cmd_rx.recv()` or bounded `output_tx.send()` wakes and exits cleanly.
        drop(self.cmd_tx.take());
        drop(self.output_rx.take());
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn run_video_decode_loop(
    decoder: &mut ActiveVideoDecoder,
    cmd_rx: &Receiver<VideoDecodeCommand>,
    output_tx: &SyncSender<VideoDecodeOutput>,
    in_flight_worker: &AtomicUsize,
    cancel_worker: &AtomicBool,
) {
    let mut picture_start = Duration::ZERO;
    let mut biplanar_scratch = Vec::new();
    while let Ok(cmd) = cmd_rx.recv() {
        let (first, following, fallback_color) = match cmd {
            VideoDecodeCommand::Decode {
                sample,
                pts,
                following_references,
                picture_start: target,
                fallback_color,
            } => {
                // Move the output window only after earlier packets have run.
                if let Some(target) = target {
                    picture_start = target;
                }
                (Some((sample, pts)), following_references, fallback_color)
            }
            VideoDecodeCommand::Drain { fallback_color } => (None, Vec::new(), fallback_color),
        };
        let draining = first.is_none();
        for input in std::iter::once(first).chain(following.into_iter().map(Some)) {
            if cancel_worker.load(Ordering::Acquire) {
                return;
            }
            let (frames, packet_pts) = match input {
                Some((sample, pts)) => {
                    if pts < picture_start
                        && let ActiveVideoDecoder::H264 {
                            length_size: Some(size),
                            ..
                        } = decoder
                        && disposable_avc(&sample, *size)
                    {
                        continue;
                    }
                    let packet = DecodePacket::new(sample.data().as_ref(), pts);
                    (decoder.decode(packet), Some(pts))
                }
                None => (decoder.drain(), None),
            };
            // Reordered output can contain the target even when the input
            // timestamp belongs to the pre-roll.
            for item in frames {
                if cancel_worker.load(Ordering::Acquire) {
                    return;
                }
                match item {
                    Ok(frame) if frame.timestamp() >= picture_start => {
                        let bgra = convert_decoded_frame_to_bgra_with_scratch(
                            &frame,
                            fallback_color,
                            &mut biplanar_scratch,
                        );
                        if output_tx.send(VideoDecodeOutput::Frame(bgra)).is_err() {
                            return;
                        }
                    }
                    // The decoder still needs pre-roll packets for references.
                    Ok(_) => {}
                    Err(err) => {
                        warn!(?packet_pts, error = %err, "WaterKit background video decode failed");
                        let _ = output_tx.send(VideoDecodeOutput::Error(err.to_string()));
                        break;
                    }
                }
            }
        }
        if !draining {
            in_flight_worker.fetch_sub(1, Ordering::AcqRel);
        } else if output_tx.send(VideoDecodeOutput::Drained).is_err() {
            return;
        }
    }
}

impl VideoDecodeWorker {
    fn spawn(
        codec: Codec,
        codec_config: Vec<u8>,
        width: u32,
        height: u32,
    ) -> Result<Self, StreamingError> {
        // Reserve one slot for Drain after the last bounded decode batch.
        let (cmd_tx, cmd_rx) =
            mpsc::sync_channel::<VideoDecodeCommand>(SESSION_MAX_DECODED_BGRA_FRAMES + 1);
        let (output_tx, output_rx) =
            mpsc::sync_channel::<VideoDecodeOutput>(SESSION_MAX_DECODED_BGRA_FRAMES);
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), StreamingError>>(1);
        let in_flight_batches = Arc::new(AtomicUsize::new(0));
        let cancel = Arc::new(AtomicBool::new(false));

        let in_flight_worker = Arc::clone(&in_flight_batches);
        let cancel_worker = Arc::clone(&cancel);
        let handle = std::thread::Builder::new()
            .name("monel-video-decode".to_owned())
            .spawn(move || {
                let cfg = if codec_config.is_empty() {
                    None
                } else {
                    Some(codec_config.as_slice())
                };
                let mut decoder = match ActiveVideoDecoder::open(codec, cfg, width, height) {
                    Ok(dec) => {
                        let _ = init_tx.send(Ok(()));
                        dec
                    }
                    Err(err) => {
                        let _ = init_tx.send(Err(err));
                        return;
                    }
                };
                run_video_decode_loop(
                    &mut decoder,
                    &cmd_rx,
                    &output_tx,
                    &in_flight_worker,
                    &cancel_worker,
                );
            })
            .map_err(|_| {
                StreamingError::InvalidParameter("failed to spawn background video decode thread")
            })?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                cmd_tx: Some(cmd_tx),
                output_rx: Some(output_rx),
                in_flight_batches,
                drain_pending: false,
                cancel,
                worker: Some(handle),
            }),
            Ok(Err(err)) => {
                let _ = handle.join();
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                Err(StreamingError::DecoderNotInitialized)
            }
        }
    }

    fn in_flight(&self) -> usize {
        self.in_flight_batches.load(Ordering::Acquire)
    }

    fn try_submit(
        &self,
        sample: &BufferedSample,
        following_references: &[BufferedSample],
        fallback_color: VideoColorInfo,
        picture_start: Option<Duration>,
    ) -> Result<bool, StreamingError> {
        let tx = self
            .cmd_tx
            .as_ref()
            .ok_or(StreamingError::DecoderNotInitialized)?;
        self.in_flight_batches.fetch_add(1, Ordering::AcqRel);
        if let Err(error) = tx.try_send(VideoDecodeCommand::Decode {
            sample: sample.sample.clone(),
            pts: sample.pts,
            following_references: following_references
                .iter()
                .map(|s| (s.sample.clone(), s.pts))
                .collect(),
            picture_start,
            fallback_color,
        }) {
            self.in_flight_batches.fetch_sub(1, Ordering::AcqRel);
            return match error {
                TrySendError::Full(_) => Ok(false),
                TrySendError::Disconnected(_) => Err(StreamingError::DecoderNotInitialized),
            };
        }
        Ok(true)
    }

    fn submit_drain(&mut self, fallback_color: VideoColorInfo) -> bool {
        let Some(tx) = &self.cmd_tx else {
            return false;
        };
        if tx
            .try_send(VideoDecodeCommand::Drain { fallback_color })
            .is_ok()
        {
            self.drain_pending = true;
            true
        } else {
            false
        }
    }

    fn try_recv(&mut self) -> Option<VideoDecodeOutput> {
        let rx = self.output_rx.as_ref()?;
        match rx.try_recv() {
            Ok(VideoDecodeOutput::Drained) => {
                self.drain_pending = false;
                Some(VideoDecodeOutput::Drained)
            }
            Ok(other) => Some(other),
            Err(_) => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrackIngestMode {
    Detecting,
    Cmaf,
    Progressive,
}

#[derive(Debug)]
struct SessionTrackBuffer {
    mode: TrackIngestMode,
    mse: MseSourceBuffer,
    raw_bytes: Vec<u8>,
    progressive_extracted: bool,
    audio_track: Option<TrackInfo>,
    progressive_duration: Option<Duration>,
    progressive_color: Option<VideoColorInfo>,
}

impl SessionTrackBuffer {
    fn new() -> Self {
        let mse = MseSourceBuffer::new(MseBufferConfig::default())
            .expect("default MseBufferConfig is valid");
        Self {
            mode: TrackIngestMode::Detecting,
            mse,
            raw_bytes: Vec::new(),
            progressive_extracted: false,
            audio_track: None,
            progressive_duration: None,
            progressive_color: None,
        }
    }

    fn append(&mut self, data: &[u8]) -> Result<(), StreamingError> {
        if data.is_empty() {
            return Ok(());
        }
        match self.mode {
            TrackIngestMode::Cmaf => {
                let _ = self.mse.append_buffer(data, false)?;
                self.sync_cmaf_tracks();
                Ok(())
            }
            TrackIngestMode::Progressive => {
                self.push_progressive_bytes(data)?;
                self.try_extract_progressive(false)
            }
            TrackIngestMode::Detecting => {
                self.push_progressive_bytes(data)?;
                match detect_mp4_ingest_mode(&self.raw_bytes)? {
                    None | Some(TrackIngestMode::Detecting) => Ok(()),
                    Some(TrackIngestMode::Cmaf) => {
                        let buffered = std::mem::take(&mut self.raw_bytes);
                        self.mode = TrackIngestMode::Cmaf;
                        let _ = self.mse.append_buffer(&buffered, false)?;
                        self.sync_cmaf_tracks();
                        Ok(())
                    }
                    Some(TrackIngestMode::Progressive) => {
                        self.mode = TrackIngestMode::Progressive;
                        self.try_extract_progressive(false)
                    }
                }
            }
        }
    }

    fn on_end_of_stream(&mut self) -> Result<(), StreamingError> {
        if matches!(
            self.mode,
            TrackIngestMode::Progressive | TrackIngestMode::Detecting
        ) && !self.raw_bytes.is_empty()
            && !self.progressive_extracted
        {
            self.mode = TrackIngestMode::Progressive;
            self.try_extract_progressive(true)?;
        }
        Ok(())
    }

    fn push_progressive_bytes(&mut self, data: &[u8]) -> Result<(), StreamingError> {
        let next_len = self.raw_bytes.len().saturating_add(data.len());
        if next_len > SESSION_MAX_PROGRESSIVE_BYTES {
            return Err(StreamingError::QuotaExceeded {
                current_bytes: self.raw_bytes.len(),
                incoming_bytes: data.len(),
                max_bytes: SESSION_MAX_PROGRESSIVE_BYTES,
            });
        }
        self.raw_bytes.extend_from_slice(data);
        Ok(())
    }

    fn next_video_description(&self) -> Option<&Arc<TrackInfo>> {
        self.mse
            .video_samples
            .get(self.mse.video_cursor)
            .and_then(|sample| sample.video_description.as_ref())
            .or(self.mse.video_description.as_ref())
    }

    // A progressive track has one immutable sample table after extraction.
    // An MSE append can replace a group at the same timestamps.
    fn can_continue_group(&self, cursor: usize, current: Duration, target: Duration) -> bool {
        if !self.progressive_extracted || current >= target {
            return false;
        }
        let Some(submitted) = self.mse.video_samples.get(self.mse.video_cursor..cursor) else {
            return false;
        };
        let Some((first, rest)) = submitted.split_first() else {
            return false;
        };
        first.is_keyframe
            && !rest.iter().any(|sample| sample.is_keyframe)
            && submitted.iter().any(|sample| sample.pts == current)
    }

    fn sync_cmaf_tracks(&mut self) {
        if let Some(track) = self.mse.audio_track() {
            self.audio_track = Some(track.clone());
        }
    }

    fn try_extract_progressive(&mut self, force: bool) -> Result<(), StreamingError> {
        if self.progressive_extracted {
            return Ok(());
        }
        if !force && !has_complete_moov_and_mdat(&self.raw_bytes) {
            return Ok(());
        }

        let temp_path = TempMediaFile::create(&self.raw_bytes)?;
        let mut max_duration = Duration::ZERO;
        let mut found_any = false;

        if let Ok(mut video_reader) =
            ProgressiveTrackReader::open(temp_path.path(), TrackKind::Video)
            && let Some(track) = video_reader.selected_track().cloned()
        {
            found_any = true;
            max_duration = max_duration.max(track.duration());
            let height_hint = track
                .info()
                .video_dimensions()
                .map(|dims| dims.height.get());
            if let Ok(color) = probe_mp4_color_info(temp_path.path(), height_hint) {
                self.progressive_color = Some(color);
            }
            self.mse.video_description = Some(Arc::new(track.info().clone()));
            while let Some(sample) = video_reader.read_sample()? {
                let _ = self.mse.push_video_sample(sample)?;
            }
        }

        if let Ok(mut audio_reader) =
            ProgressiveTrackReader::open(temp_path.path(), TrackKind::Audio)
            && let Some(track) = audio_reader.selected_track().cloned()
        {
            found_any = true;
            max_duration = max_duration.max(track.duration());
            self.audio_track = Some(track.info().clone());
            while let Some(sample) = audio_reader.read_sample()? {
                let _ = self.mse.push_audio_sample(sample)?;
            }
        }

        if !found_any {
            return Err(StreamingError::Container(VideoError::Container(
                String::from("progressive MP4 contains no supported video or audio tracks"),
            )));
        }
        self.progressive_duration = Some(max_duration);
        self.progressive_extracted = true;
        self.raw_bytes.clear();
        self.raw_bytes.shrink_to_fit();
        Ok(())
    }
}

struct TempMediaFile {
    path: PathBuf,
}

impl TempMediaFile {
    fn create(bytes: &[u8]) -> Result<Self, StreamingError> {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("monel-progressive-{pid}-{seq}.mp4"));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(VideoError::from)?;
        file.write_all(bytes).map_err(VideoError::from)?;
        file.flush().map_err(VideoError::from)?;
        Ok(Self { path })
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempMediaFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn detect_mp4_ingest_mode(data: &[u8]) -> Result<Option<TrackIngestMode>, StreamingError> {
    let mut offset = 0_usize;
    while offset < data.len() {
        let Some((box_len, kind)) = inspect_isobmff_box(&data[offset..])? else {
            return Ok(None);
        };
        if &kind == b"mdat" {
            // `mdat` before any `moov` is a classic tail-moov progressive MP4.
            return Ok(Some(TrackIngestMode::Progressive));
        }
        if &kind == b"moov" {
            let moov_end = offset.saturating_add(box_len);
            if moov_contains_mvex(&data[offset..moov_end]) {
                return Ok(Some(TrackIngestMode::Cmaf));
            }
            return Ok(Some(TrackIngestMode::Progressive));
        }
        offset = offset.saturating_add(box_len);
    }
    Ok(None)
}

fn moov_contains_mvex(moov_box: &[u8]) -> bool {
    if moov_box.len() < 8 {
        return false;
    }
    let size32 = u32::from_be_bytes([moov_box[0], moov_box[1], moov_box[2], moov_box[3]]);
    let header_len = if size32 == 1 { 16_usize } else { 8_usize };
    if moov_box.len() < header_len {
        return false;
    }
    let mut offset = header_len;
    while let Ok(Some((child_len, kind))) = inspect_isobmff_box(&moov_box[offset..]) {
        if &kind == b"mvex" {
            return true;
        }
        offset = offset.saturating_add(child_len);
        if offset >= moov_box.len() {
            break;
        }
    }
    false
}

fn has_complete_moov_and_mdat(data: &[u8]) -> bool {
    let mut offset = 0_usize;
    let mut saw_moov = false;
    let mut saw_mdat = false;
    while let Ok(Some((box_len, kind))) = inspect_isobmff_box(&data[offset..]) {
        if &kind == b"moov" {
            saw_moov = true;
        } else if &kind == b"mdat" {
            saw_mdat = true;
        }
        offset = offset.saturating_add(box_len);
        if saw_moov && saw_mdat {
            return true;
        }
    }
    false
}

struct VideoSeek {
    position: Duration,
    // Unknown until an append supplies the sample covering the target.
    picture_start: Option<Duration>,
}

impl VideoSeek {
    fn select_picture(&mut self, buffer: &mut MseSourceBuffer) {
        buffer.seek_video(self.position);
        self.picture_start = buffer.seek_picture_start(self.position);
    }
}

/// Complete panic-free `WaterKit` playback session backing `WebCore`'s
/// `MediaPlayerPrivateMonel` and MSE `SourceBufferPrivateMonel` across the CXX
/// bridge.
#[allow(clippy::struct_excessive_bools)]
pub struct MediaPlayerSession {
    tracks: BTreeMap<u32, SessionTrackBuffer>,
    video_track_key: Option<u32>,
    audio_track_key: Option<u32>,
    video_codec: Option<Codec>,
    active_video_track: Option<Arc<TrackInfo>>,
    video_width: u32,
    video_height: u32,
    video_color: VideoColorInfo,
    video_decoder: Option<ActiveVideoDecoder>,
    video_worker: Option<VideoDecodeWorker>,
    #[cfg(test)]
    video_decoder_open_count: usize,
    video_drain_submitted: bool,
    biplanar_scratch: Vec<u8>,
    decoded_frames: VecDeque<DecodedBgraFrame>,
    current_frame: Option<DecodedBgraFrame>,
    frame_sequence: u64,
    audio_decoder: Option<AacPacketDecoder>,
    audio_player: Option<Box<StreamingAudioPlayer>>,
    audio_output_attempted: bool,
    clock: MediaClock,
    volume: f64,
    muted: bool,
    explicit_duration_s: Option<f64>,
    end_of_stream_signaled: bool,
    ended: bool,
    pending_seek: Option<VideoSeek>,
    seek_target: Duration,
    error_message: String,
}

impl std::fmt::Debug for MediaPlayerSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MediaPlayerSession")
            .field("video_width", &self.video_width)
            .field("video_height", &self.video_height)
            .field("video_codec", &self.video_codec)
            .field("frame_sequence", &self.frame_sequence)
            .field("ended", &self.ended)
            .finish_non_exhaustive()
    }
}

// The first AAC packet after a seek or unmute can straddle the new
// output clock. Trim whole interleaved sample frames, never a channel.
fn pcm_from_position(frame: DecodedAudioFrame, position: Duration) -> Option<DecodedAudioFrame> {
    let start = frame.presentation_time();
    if start >= position {
        return Some(frame);
    }
    let rate = frame.sample_rate();
    let channels = frame.channels();
    let skip = (position.checked_sub(start).unwrap().as_nanos() * u128::from(rate.get()))
        .div_ceil(1_000_000_000);
    if skip >= frame.sample_frames() as u128 {
        return None;
    }
    let first = usize::try_from(skip).expect("bounded by the sample count");
    let pts = start
        + Duration::from_nanos(
            u64::try_from(skip * 1_000_000_000 / u128::from(rate.get())).expect("one AAC packet"),
        );
    let mut samples = frame.into_samples().into_vec();
    samples.drain(..first * usize::from(channels.get()));
    Some(
        DecodedAudioFrame::from_interleaved_pcm(pts, channels, rate, samples)
            .expect("trimming whole sample frames preserves channel alignment"),
    )
}

impl MediaPlayerSession {
    /// Creates an idle [`MediaPlayerSession`] anchored in wall-clock mode.
    pub fn new() -> Self {
        Self::with_clock_mode(ClockMode::MonotonicWallClock)
    }

    /// Creates an idle [`MediaPlayerSession`] with an explicit [`ClockMode`].
    pub fn with_clock_mode(clock_mode: ClockMode) -> Self {
        let clock = match clock_mode {
            ClockMode::MonotonicWallClock => MediaClock::new(),
            ClockMode::Manual => MediaClock::manual(),
        };
        Self {
            tracks: BTreeMap::new(),
            video_track_key: None,
            audio_track_key: None,
            video_codec: None,
            active_video_track: None,
            video_width: 0,
            video_height: 0,
            video_color: VideoColorInfo::default(),
            video_decoder: None,
            video_worker: None,
            #[cfg(test)]
            video_decoder_open_count: 0,
            video_drain_submitted: false,
            biplanar_scratch: Vec::new(),
            decoded_frames: VecDeque::with_capacity(SESSION_MAX_DECODED_BGRA_FRAMES),
            current_frame: None,
            frame_sequence: 0,
            audio_decoder: None,
            audio_player: None,
            audio_output_attempted: false,
            clock,
            volume: 1.0,
            muted: false,
            explicit_duration_s: None,
            end_of_stream_signaled: false,
            ended: false,
            pending_seek: None,
            seek_target: Duration::ZERO,
            error_message: String::new(),
        }
    }

    /// Appends container or media-segment bytes into `track_id` (`0` for
    /// progressive `<video src>`, or a per-`SourceBuffer` ID for MSE).
    pub fn append_bytes(&mut self, track_id: u32, data: &[u8]) -> MediaSessionAppendOutcome {
        let append_result = self
            .tracks
            .entry(track_id)
            .or_insert_with(SessionTrackBuffer::new)
            .append(data);

        match append_result {
            Ok(()) => {
                // A new MSE append reopens an ended stream. A later EOS
                // must drain the newly submitted packets as well.
                if self.end_of_stream_signaled && !data.is_empty() {
                    self.end_of_stream_signaled = false;
                    self.video_drain_submitted = false;
                    self.ended = false;
                }
                if let Some(seek) = &mut self.pending_seek
                    && self.video_track_key == Some(track_id)
                    && seek.picture_start.is_none()
                    && let Some(buffer) = self.tracks.get_mut(&track_id)
                {
                    seek.select_picture(&mut buffer.mse);
                }
                if let Err(err) = self.setup_tracks_from_buffer(track_id) {
                    return self.append_error_outcome(track_id, &err);
                }
                // Decode at most one initial frame synchronously so MSE appends
                // never stall on multi-frame decoding; steady-state decoding is
                // paced by `tick_and_state`.
                if self.current_frame.is_none()
                    && self.decoded_frames.is_empty()
                    && let Err(err) = self.decode_ahead(1, 1)
                {
                    return self.append_error_outcome(track_id, &err);
                }
                self.pump_audio_ahead();
                self.ensure_initial_frame();
                self.append_ok_outcome(track_id)
            }
            Err(err) => self.append_error_outcome(track_id, &err),
        }
    }

    /// Updates `SourceBuffer.timestampOffset` for `track_id`.
    pub fn set_timestamp_offset(&mut self, track_id: u32, offset_s: f64) {
        if !offset_s.is_finite() || offset_s < 0.0 {
            return;
        }
        let offset = Duration::from_secs_f64(offset_s);
        self.tracks
            .entry(track_id)
            .or_insert_with(SessionTrackBuffer::new)
            .mse
            .set_timestamp_offset(offset);
    }

    /// Sets an explicit MSE presentation duration in seconds.
    pub fn set_duration(&mut self, duration_s: f64) {
        if duration_s.is_finite() && duration_s >= 0.0 {
            self.explicit_duration_s = Some(duration_s);
        } else {
            self.explicit_duration_s = None;
        }
    }

    /// Removes buffered media in `[start_s, end_s)` from `track_id`.
    pub fn remove_range(&mut self, track_id: u32, start_s: f64, end_s: f64) {
        let (Some(buffer), Ok(start), Ok(end)) = (
            self.tracks.get_mut(&track_id),
            Duration::try_from_secs_f64(start_s),
            Duration::try_from_secs_f64(end_s),
        ) else {
            return;
        };
        if start >= end {
            return;
        }
        // Removal can clip the end of the selected sample without touching
        // the seek position itself. A replacement can have a different PTS.
        if let Ok(removed) = buffer.mse.remove_range(start, end)
            && removed.removed_video_frames > 0
            && self.video_track_key == Some(track_id)
            && let Some(seek) = &mut self.pending_seek
            && let Some(pts) = seek.picture_start
            && !buffer
                .mse
                .video_samples
                .iter()
                .any(|sample| sample.pts == pts && sample.end_time() > seek.position)
        {
            seek.select_picture(&mut buffer.mse);
            if let Err(error) = self.restart_video_decoder() {
                self.error_message = error.to_string();
            }
        }
    }

    /// Aborts any partial container append on `track_id` (`SourceBuffer.abort`).
    pub fn abort_buffer(&mut self, track_id: u32) {
        if let Some(buffer) = self.tracks.get_mut(&track_id) {
            buffer.mse.abort();
        }
    }

    /// Signals end-of-stream across all tracks, flushing any pending progressive
    /// MP4 or delayed decoder frames.
    pub fn end_of_stream(&mut self) {
        self.end_of_stream_signaled = true;
        let track_ids: Vec<u32> = self.tracks.keys().copied().collect();
        for track_id in track_ids {
            if let Some(buffer) = self.tracks.get_mut(&track_id)
                && let Err(err) = buffer.on_end_of_stream()
            {
                self.error_message = err.to_string();
                return;
            }
            if let Err(err) = self.setup_tracks_from_buffer(track_id) {
                self.error_message = err.to_string();
                return;
            }
        }
        if let Err(err) =
            self.decode_ahead(self.playback_queue_target(), SESSION_DECODE_AHEAD_FRAMES)
        {
            self.error_message = err.to_string();
            return;
        }
        self.pump_audio_ahead();
        self.ensure_initial_frame();
    }

    /// Drops the old resource. Mute and volume belong to the media element.
    pub fn reset(&mut self) {
        *self = Self {
            muted: self.muted,
            volume: self.volume,
            ..Self::with_clock_mode(self.clock.mode())
        };
    }

    /// Starts or resumes playback.
    pub fn play(&mut self) {
        if self.ended {
            self.seek(0.0);
        }
        self.ended = false;
        self.clock.play();
        self.start_audio();
    }

    /// Opens the output player lazily and starts it at the requested rate.
    #[allow(clippy::cast_possible_truncation)]
    fn start_audio(&mut self) {
        if self.pending_seek.is_some() {
            return;
        }
        self.ensure_audio_player();
        if let Some(player) = &self.audio_player {
            if let Err(err) = player.set_playback_rate(self.clock.playback_rate() as f32) {
                self.error_message = err.to_string();
            }
            if let Err(err) = player.play() {
                self.error_message = err.to_string();
            }
        }
    }

    /// Pauses playback, freezing the current frame and audio output.
    pub fn pause(&mut self) {
        // Sample the audio output at the same instant the clock freezes so the
        // paused anchor is the exact consumed position, never an estimate.
        let now = Instant::now();
        if self.clock.is_playing()
            && let Some(pts) = self.active_audio_position()
        {
            self.clock.reanchor_to_audio(pts, now);
        }
        self.clock.pause_at(now);
        if let Some(player) = &self.audio_player
            && let Err(err) = player.pause()
        {
            self.error_message = err.to_string();
        }
    }

    /// Sets the playback rate multiplier (ignoring invalid rates cleanly).
    #[allow(clippy::cast_possible_truncation)]
    pub fn set_rate(&mut self, rate: f64) {
        if self.clock.set_playback_rate(rate).is_ok()
            && let Some(player) = &self.audio_player
        {
            let _ = player.set_playback_rate(rate as f32);
        }
    }

    /// Whether the decoder still owes the picture for the current seek.
    pub const fn is_seeking(&self) -> bool {
        self.pending_seek.is_some()
    }

    /// Seeks to `seconds`, retaining decoder references for a forward
    /// seek inside the active progressive group of pictures.
    pub fn seek(&mut self, seconds: f64) {
        if !seconds.is_finite() {
            return;
        }
        let mut clamped = seconds.max(0.0);
        // A growing MSE buffer's current end is not the end of the movie.
        let duration = self.explicit_duration_s.or_else(|| {
            (self.end_of_stream_signaled
                || self
                    .tracks
                    .values()
                    .any(|b| b.progressive_duration.is_some()))
            .then(|| self.computed_duration_s())
        });
        if let Some(end) = duration.filter(|end| end.is_finite() && *end > 0.0) {
            clamped = clamped.min(end);
        }
        let Ok(target) = Duration::try_from_secs_f64(clamped) else {
            return;
        };

        // A pending seek may already have submitted its picture. Its
        // output floor supersedes the displayed frame, which can belong
        // to a different group or precede discarded decoder output.
        let reference_picture = if self.video_worker.is_some()
            && !self.video_drain_submitted
            && self.error_message.is_empty()
        {
            match &self.pending_seek {
                Some(seek) => seek.picture_start,
                None => self.current_frame.as_ref().map(|frame| frame.pts),
            }
        } else {
            None
        };
        self.ended = false;
        // Sample intervals are half-open. At the movie end, select the
        // final picture while anchoring the clock at the requested time.
        self.pending_seek = self.video_track_key.map(|_| VideoSeek {
            position: if duration == Some(clamped) {
                target.saturating_sub(Duration::from_nanos(1))
            } else {
                target
            },
            picture_start: None,
        });
        self.seek_target = target;
        self.clock.seek(target);

        // Stop and re-anchor live audio output before any video work:
        // `reset_to` rewinds the player's consumed-position queue to target.
        if let Some(player) = &self.audio_player
            && let Err(error) = player.pause().and_then(|()| player.reset_to(target))
        {
            self.error_message = error.to_string();
            return;
        }

        if let Err(error) = self.seek_tracks(target, reference_picture) {
            self.error_message = error.to_string();
            return;
        }

        if let Some(audio_decoder) = &mut self.audio_decoder {
            audio_decoder.reset();
        }

        if let Err(error) = self.decode_ahead(
            SESSION_MAX_DECODED_BGRA_FRAMES,
            SESSION_MAX_DECODED_BGRA_FRAMES,
        ) {
            self.error_message = error.to_string();
            return;
        }
        self.pump_audio_ahead();
        if self.pending_seek.is_some() {
            self.apply_seek_frame();
        } else if self.clock.is_playing() {
            // No video to gate on (audio-only): resume output immediately.
            self.start_audio();
        }
    }

    fn seek_tracks(
        &mut self,
        target: Duration,
        current: Option<Duration>,
    ) -> Result<(), StreamingError> {
        let mut continue_from = None;
        for (&track, buffer) in &mut self.tracks {
            let cursor = buffer.mse.video_cursor;
            buffer.mse.seek_to(target);
            if let Some(seek) = &mut self.pending_seek
                && self.video_track_key == Some(track)
            {
                seek.picture_start = buffer.mse.seek_picture_start(seek.position);
                if let (Some(current), Some(start)) = (current, seek.picture_start)
                    && buffer.can_continue_group(cursor, current, start)
                {
                    buffer.mse.video_cursor = cursor;
                    continue_from = Some(start);
                }
            }
        }
        if let Some(start) = continue_from {
            self.decoded_frames.retain(|frame| frame.pts >= start);
            return Ok(());
        }

        self.restart_video_decoder()
    }

    fn restart_video_decoder(&mut self) -> Result<(), StreamingError> {
        self.decoded_frames.clear();
        self.video_drain_submitted = false;
        self.video_worker = None;
        self.video_decoder = None;
        if let Some(key) = self.video_track_key
            && let Some(buffer) = self.tracks.get(&key)
            && let Some(track) = buffer.next_video_description().cloned()
        {
            self.activate_video_track(&track, buffer.progressive_color)?;
        }
        Ok(())
    }

    /// Updates output audio volume in `[0.0, 1.0]`.
    pub fn set_volume(&mut self, volume: f64) {
        if !volume.is_finite() {
            return;
        }
        self.volume = volume.clamp(0.0, 1.0);
        self.sync_audio_gain();
    }

    /// Updates output mute state.
    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        self.sync_audio_gain();
    }

    /// Deterministically advances the clock when in [`ClockMode::Manual`] mode.
    pub fn advance_manual_clock(&mut self, delta: Duration) -> Duration {
        self.clock.advance(delta)
    }

    /// Advances decoding and frame selection against the active playback clock
    /// and returns an instantaneous [`MediaSessionSnapshot`].
    pub fn tick_and_state(&mut self) -> MediaSessionSnapshot {
        let decode_result = if self.pending_seek.is_some() {
            self.decode_ahead(
                SESSION_MAX_DECODED_BGRA_FRAMES,
                SESSION_MAX_DECODED_BGRA_FRAMES,
            )
        } else {
            self.decode_ahead(
                self.playback_queue_target(),
                SESSION_MAX_DECODE_SAMPLES_PER_TICK,
            )
        };
        if let Err(err) = decode_result {
            self.error_message = err.to_string();
        }
        self.pump_audio_ahead();

        if self.pending_seek.is_some() {
            self.apply_seek_frame();
        } else {
            self.ensure_initial_frame();
        }

        self.present_at(self.active_audio_position(), Instant::now())
    }

    /// The live audio-output PTS, or `None` once the player has fully drained
    /// at end-of-stream so the wall clock continues from its last anchor for
    /// trailing silent video.
    fn active_audio_position(&self) -> Option<Duration> {
        self.audio_player.as_ref().and_then(|player| {
            let drained = self.end_of_stream_signaled && player.buffered_duration().is_zero();
            (!drained).then(|| player.position())
        })
    }

    /// Selects the frame due at `now` against the presentation clock and
    /// snapshots session state. When audio output is live, the clock
    /// interpolates between `pts` reports and only reanchors once audio jumps
    /// backwards or drifts beyond the resync threshold, so chunky ~42ms PCM
    /// batches don't skip every fourth picture.
    fn present_at(&mut self, audio_pts: Option<Duration>, now: Instant) -> MediaSessionSnapshot {
        if self.clock.is_playing() && self.pending_seek.is_none() {
            if let Some(pts) = audio_pts {
                let estimate = self.clock.position_at(now);
                if estimate > pts
                    || pts.saturating_sub(estimate) >= AvSyncConfig::default().resync_threshold
                {
                    self.clock.reanchor_to_audio(pts, now);
                }
            }
            let now_pts = self.clock.position_at(now);
            let remaining_video_samples = self.remaining_video_samples();
            let pending_video_work = self.video_has_pending_work();
            // Hold popping until the B-frame reorder window is filled (or no
            // further undecoded/in-flight video samples remain / EOS / seek),
            // then pop all due frames keeping only the latest `pts <= now_pts`.
            // AV1 from WaterKit's rav1d already arrives in display order, so it
            // never waits on the reorder depth.
            let mut latest_due: Option<DecodedBgraFrame> = None;
            while (self.end_of_stream_signaled
                || (remaining_video_samples == 0 && !pending_video_work)
                || self.video_codec == Some(Codec::Av1)
                || self.decoded_frames.len() >= SESSION_BFRAME_REORDER_DEPTH)
                && self
                    .decoded_frames
                    .front()
                    .is_some_and(|frame| frame.pts <= now_pts)
            {
                latest_due = self.decoded_frames.pop_front();
            }
            if let Some(next_frame) = latest_due {
                self.set_current_frame(next_frame);
            }

            let duration_s = self.computed_duration_s();
            let video_exhausted = remaining_video_samples == 0 && !pending_video_work;
            if self.end_of_stream_signaled
                && self.decoded_frames.is_empty()
                && video_exhausted
                && duration_s.is_finite()
                && duration_s > 0.0
                && now_pts.as_secs_f64() >= duration_s
            {
                self.clock.seek(Duration::from_secs_f64(duration_s));
                self.clock.pause();
                self.ended = true;
            }

            self.sync_audio_buffering(audio_pts, video_exhausted);
        }

        MediaSessionSnapshot {
            current_time_s: if self.pending_seek.is_some() {
                self.seek_target
            } else {
                self.clock.position_at(now)
            }
            .as_secs_f64(),
            duration_s: self.computed_duration_s(),
            width: self.video_width,
            height: self.video_height,
            ready_state: self.computed_ready_state(),
            paused: !self.clock.is_playing(),
            ended: self.ended,
            has_video: self.video_track_key.is_some(),
            has_audio: self.audio_track_key.is_some(),
            frame_sequence: self.frame_sequence,
            error_message: self.error_message.clone(),
        }
    }

    /// Whether playback is starved for a picture: audio has run ahead of the
    /// current frame's PTS while no newer image is decoded. Future decoded
    /// images cover long-duration frames, so only an empty decode queue waits;
    /// a silent EOS tail and audio-only sessions never hold. Zero remaining
    /// samples during MSE init or an append gap is not video exhaustion.
    /// More segments can still arrive, so only signaled EOS drains on clock.
    fn waiting_for_picture(&self, audio_pts: Duration, video_exhausted: bool) -> bool {
        if self.video_track_key.is_none() || (self.end_of_stream_signaled && video_exhausted) {
            return false;
        }
        let Some(frame) = &self.current_frame else {
            return true;
        };
        self.decoded_frames.is_empty()
            && audio_pts.saturating_sub(frame.pts) >= AvSyncConfig::default().resync_threshold
    }

    /// Pauses audio output while the picture is starved past the resync
    /// threshold and resumes it as soon as a newer frame is decoded.
    fn sync_audio_buffering(&mut self, audio_pts: Option<Duration>, video_exhausted: bool) {
        let Some(pts) = audio_pts else {
            return;
        };
        let waiting = self.waiting_for_picture(pts, video_exhausted);
        if let Some(player) = self.audio_player.as_ref()
            && waiting != player.is_paused()
        {
            let result = if waiting {
                player.pause()
            } else {
                player.play()
            };
            if let Err(err) = result {
                self.error_message = err.to_string();
            }
        }
    }

    /// Returns player-level buffered [`TimeRange`] intervals.
    pub fn buffered_ranges(&self) -> Vec<TimeRange> {
        let non_empty: Vec<&[TimeRange]> = self
            .tracks
            .values()
            .map(|buf| buf.mse.buffered_ranges())
            .filter(|ranges| !ranges.is_empty())
            .collect();
        match non_empty.as_slice() {
            [] => Vec::new(),
            [single] => (*single).to_vec(),
            [first, rest @ ..] => {
                let mut acc = (*first).to_vec();
                for other in rest {
                    acc = intersect_time_ranges(&acc, other);
                }
                acc
            }
        }
    }

    /// Returns buffered [`TimeRange`] intervals for a specific `track_id`.
    pub fn buffered_ranges_for_track(&self, track_id: u32) -> Vec<TimeRange> {
        self.tracks
            .get(&track_id)
            .map_or_else(Vec::new, |buf| buf.mse.buffered_ranges().to_vec())
    }

    /// Copies the currently active decoded video frame into `out_bgra` as
    /// tightly packed `width * height * 4` `BGRA8` pixels (`A = 255`).
    ///
    /// Returns `copied = false` cleanly without panicking if no frame has been
    /// decoded yet or if `out_bgra` is smaller than `width * height * 4`.
    pub fn copy_current_frame_bgra(&mut self, out_bgra: &mut [u8]) -> MediaSessionFrameCopy {
        let Some(frame) = &self.current_frame else {
            return MediaSessionFrameCopy {
                width: self.video_width,
                height: self.video_height,
                pts_seconds: 0.0,
                frame_sequence: self.frame_sequence,
                copied: false,
            };
        };

        let required = frame.bgra.len();
        if out_bgra.len() < required || required == 0 {
            return MediaSessionFrameCopy {
                width: frame.width,
                height: frame.height,
                pts_seconds: frame.pts.as_secs_f64(),
                frame_sequence: self.frame_sequence,
                copied: false,
            };
        }

        out_bgra[..required].copy_from_slice(&frame.bgra);
        MediaSessionFrameCopy {
            width: frame.width,
            height: frame.height,
            pts_seconds: frame.pts.as_secs_f64(),
            frame_sequence: self.frame_sequence,
            copied: true,
        }
    }

    /// Moves the currently active `BGRA8` frame buffer out for zero-copy GPU
    /// upload when `frame_sequence` has advanced past `last_uploaded_seq`.
    ///
    /// Retains frame dimensions and timestamp on `current_frame` so readiness
    /// and metadata queries remain accurate without allocating or copying a
    /// full-resolution pixel buffer on every presented frame.
    pub fn take_frame_for_upload(
        &mut self,
        last_uploaded_seq: u64,
    ) -> Option<(u64, u32, u32, Vec<u8>)> {
        if self.frame_sequence == 0 || self.frame_sequence == last_uploaded_seq {
            return None;
        }
        let frame = self.current_frame.as_mut()?;
        if frame.width == 0 || frame.height == 0 || frame.bgra.is_empty() {
            return None;
        }
        let bgra = std::mem::take(&mut frame.bgra);
        Some((self.frame_sequence, frame.width, frame.height, bgra))
    }

    fn setup_tracks_from_buffer(&mut self, track_id: u32) -> Result<(), StreamingError> {
        let Some(buffer) = self.tracks.get(&track_id) else {
            return Ok(());
        };
        let video_track = buffer.next_video_description().cloned();
        let audio_track = buffer.audio_track.clone();
        let progressive_color = buffer.progressive_color;

        if let Some(track) = video_track {
            self.video_track_key = Some(track_id);
            // A new initialization only describes subsequent appends. Once
            // samples exist, switch at the decode cursor, never at append time.
            if buffer.mse.video_samples.is_empty() || self.video_codec.is_none() {
                self.activate_video_track(&track, progressive_color)?;
            }
        }

        if let Some(track) = audio_track {
            self.audio_track_key = Some(track_id);
            if self.audio_decoder.is_none()
                && track.codec() == Codec::Aac
                && let Some(layout) = track.audio_layout()
                && let Ok(channels) = u16::try_from(layout.channels.get())
                && let Some(channels_nz) = NonZeroU16::new(channels)
                && !track.decoder_configuration().is_empty()
            {
                let aac_cfg = AacDecoderConfig::new(
                    track.decoder_configuration().to_vec(),
                    channels_nz,
                    layout.sample_rate,
                );
                match AacPacketDecoder::new(aac_cfg) {
                    Ok(dec) => self.audio_decoder = Some(dec),
                    Err(err) => {
                        debug!(error = %err, "failed to open WaterKit AAC packet decoder");
                    }
                }
            }
        }

        // AAC track metadata can arrive after playback started; begin output
        // the moment a decoder exists instead of waiting for the next play().
        if self.clock.is_playing() && self.audio_decoder.is_some() && !self.audio_output_attempted {
            self.start_audio();
        }

        Ok(())
    }

    fn uses_video_track(&self, track: &Arc<TrackInfo>) -> bool {
        self.active_video_track.as_ref().is_some_and(|active| {
            Arc::ptr_eq(active, track)
                || (active.codec() == track.codec()
                    && active.video_dimensions() == track.video_dimensions()
                    && active.decoder_configuration() == track.decoder_configuration())
        })
    }

    fn activate_video_track(
        &mut self,
        track: &Arc<TrackInfo>,
        color: Option<VideoColorInfo>,
    ) -> Result<(), StreamingError> {
        let Some(dims) = track.video_dimensions() else {
            return Ok(());
        };
        let (width, height) = (dims.width.get(), dims.height.get());
        if (self.video_decoder.is_none() && self.video_worker.is_none())
            || !self.uses_video_track(track)
        {
            self.open_video_decoder(track.codec(), track.decoder_configuration(), width, height)?;
            self.video_codec = Some(track.codec());
            self.active_video_track = Some(Arc::clone(track));
            self.video_width = width;
            self.video_height = height;
            self.video_drain_submitted = false;
        }
        self.video_color = color
            .or_else(|| track.video_color_info())
            .unwrap_or_default();
        Ok(())
    }

    fn open_video_decoder(
        &mut self,
        codec: Codec,
        codec_config: &[u8],
        width: u32,
        height: u32,
    ) -> Result<(), StreamingError> {
        // Drop any prior worker first so its thread joins cleanly before opening a new one.
        self.video_worker = None;
        self.video_decoder = None;
        if self.clock.mode() == ClockMode::MonotonicWallClock {
            self.video_worker = Some(VideoDecodeWorker::spawn(
                codec,
                codec_config.to_vec(),
                width,
                height,
            )?);
        } else {
            let cfg = if codec_config.is_empty() {
                None
            } else {
                Some(codec_config)
            };
            self.video_decoder = Some(ActiveVideoDecoder::open(codec, cfg, width, height)?);
        }
        #[cfg(test)]
        {
            self.video_decoder_open_count = self.video_decoder_open_count.saturating_add(1);
        }
        Ok(())
    }

    fn video_has_pending_work(&self) -> bool {
        self.video_worker
            .as_ref()
            .is_some_and(|w| w.in_flight() > 0 || w.drain_pending)
    }

    fn drain_video_worker_outputs(&mut self) {
        let mut drained_frames = Vec::new();
        let mut last_error: Option<String> = None;
        if let Some(worker) = self.video_worker.as_mut() {
            while let Some(output) = worker.try_recv() {
                match output {
                    VideoDecodeOutput::Frame(bgra) => drained_frames.push(bgra),
                    VideoDecodeOutput::Error(msg) => last_error = Some(msg),
                    VideoDecodeOutput::Drained => {}
                }
            }
        }
        if let Some(msg) = last_error {
            self.error_message = msg;
        }
        for bgra in drained_frames {
            if self.video_width == 0 || self.video_height == 0 {
                self.video_width = bgra.width;
                self.video_height = bgra.height;
            }
            self.insert_decoded_frame(bgra);
        }
    }

    fn insert_decoded_frame(&mut self, frame: DecodedBgraFrame) {
        let insert_idx = self
            .decoded_frames
            .partition_point(|existing| existing.pts <= frame.pts);
        self.decoded_frames.insert(insert_idx, frame);
    }

    fn remaining_video_samples(&self) -> usize {
        self.video_track_key.map_or(0, |key| {
            self.tracks
                .get(&key)
                .map_or(0, |buf| buf.mse.remaining_video_samples())
        })
    }

    fn playback_queue_target(&self) -> usize {
        if self.clock.is_playing() || self.pending_seek.is_some() {
            return SESSION_DECODE_AHEAD_FRAMES;
        }
        // A complete resource is ready as soon as its first picture arrives.
        // Keep feeding a delayed decoder until then, without consuming the
        // samples that will be needed on resume.
        if self.end_of_stream_signaled {
            usize::from(self.current_frame.is_none())
        } else {
            SESSION_ENOUGH_DATA_FRAMES
        }
    }

    fn decode_ahead_worker(
        &mut self,
        video_key: u32,
        target_queue: usize,
        max_samples: usize,
    ) -> Result<(), StreamingError> {
        let worker = self
            .video_worker
            .as_ref()
            .ok_or(StreamingError::DecoderNotInitialized)?;
        let buffer = &mut self
            .tracks
            .get_mut(&video_key)
            .ok_or(StreamingError::DecoderNotInitialized)?
            .mse;
        let picture_start = self
            .pending_seek
            .as_ref()
            .and_then(|seek| seek.picture_start);
        let available = target_queue.saturating_sub(self.decoded_frames.len() + worker.in_flight());
        let mut samples = &buffer.video_samples[buffer.video_cursor..];
        samples = &samples[..samples.len().min(max_samples)];
        for _ in 0..available {
            let Some((sample, rest)) = samples.split_first() else {
                break;
            };
            // Coalesce only consecutive references. A reordered picture
            // at or beyond the target always reserves its own output slot.
            let following = if let Some(start) = picture_start
                && sample.pts < start
            {
                rest.iter()
                    .take(SESSION_MAX_DECODED_BGRA_FRAMES - 1)
                    .take_while(|s| s.pts < start)
                    .count()
            } else {
                0
            };
            if !worker.try_submit(sample, &rest[..following], self.video_color, picture_start)? {
                break;
            }
            buffer.video_cursor += 1 + following;
            samples = &rest[following..];
        }
        self.drain_video_worker_outputs();
        Ok(())
    }

    fn decode_ahead(
        &mut self,
        target_queue: usize,
        max_samples: usize,
    ) -> Result<(), StreamingError> {
        let Some(video_key) = self.video_track_key else {
            return Ok(());
        };
        if self.video_worker.is_none() && self.video_decoder.is_none() {
            return Ok(());
        }
        self.drain_video_worker_outputs();
        let buffer = self
            .tracks
            .get(&video_key)
            .ok_or(StreamingError::DecoderNotInitialized)?;
        // Leave the queue free for a missing run. EOS permits draining a
        // silent video tail, but never turns an interior gap into a picture.
        if let Some(seek) = &self.pending_seek
            && seek.picture_start.is_none()
            && (!self.end_of_stream_signaled
                || buffer
                    .mse
                    .buffered_ranges()
                    .last()
                    .is_some_and(|range| range.end > seek.position))
        {
            return Ok(());
        }
        let samples = &buffer.mse.video_samples[buffer.mse.video_cursor..];
        // Each worker command can carry up to one seek tick of references.
        // A normal playback command still consumes just one sample.
        let mut batch = if self.video_worker.is_some()
            && self
                .pending_seek
                .as_ref()
                .is_some_and(|s| s.picture_start.is_some())
        {
            max_samples * SESSION_MAX_DECODED_BGRA_FRAMES
        } else {
            max_samples
        };
        if let Some(description) = samples.first().and_then(|s| s.video_description.as_ref()) {
            // Keep each submission batch within a single initialization,
            // including when a seek has rewound into an earlier rendition.
            batch = samples
                .iter()
                .take(batch)
                .take_while(|s| {
                    s.video_description
                        .as_ref()
                        .is_some_and(|other| Arc::ptr_eq(description, other))
                })
                .count();
            if !self.uses_video_track(description) {
                let track = Arc::clone(description);
                self.drain_video_decoder()?;
                if self.video_has_pending_work() || !self.video_drain_submitted {
                    return Ok(());
                }
                self.activate_video_track(&track, None)?;
            }
        }
        if self.video_worker.is_some() {
            self.decode_ahead_worker(video_key, target_queue, batch)?;
        } else {
            self.decode_ahead_inline(video_key, target_queue, batch)?;
        }
        if self.end_of_stream_signaled && self.remaining_video_samples() == 0 {
            self.drain_video_decoder()?;
        }
        Ok(())
    }

    fn decode_ahead_inline(
        &mut self,
        video_key: u32,
        target_queue: usize,
        max_samples: usize,
    ) -> Result<(), StreamingError> {
        let mut submitted_samples = 0_usize;
        while submitted_samples < max_samples && self.decoded_frames.len() < target_queue {
            let next_sample = self
                .tracks
                .get_mut(&video_key)
                .and_then(|buf| buf.mse.next_video_sample_with_pts());
            let Some((sample, effective_pts)) = next_sample else {
                break;
            };
            submitted_samples = submitted_samples.saturating_add(1);
            let packet = DecodePacket::new(sample.data().as_ref(), effective_pts);
            let mut yielded = Vec::new();
            if let Some(decoder) = self.video_decoder.as_mut() {
                for item in decoder.decode(packet) {
                    match item {
                        Ok(frame) => yielded.push(frame),
                        Err(err) => {
                            warn!(
                                codec = ?self.video_codec,
                                pts_ms = effective_pts.as_millis(),
                                error = %err,
                                "WaterKit video packet decode failed"
                            );
                            return Err(StreamingError::Codec(err));
                        }
                    }
                }
            }
            for frame in yielded {
                let bgra = convert_decoded_frame_to_bgra_with_scratch(
                    &frame,
                    self.video_color,
                    &mut self.biplanar_scratch,
                );
                if self.video_width == 0 || self.video_height == 0 {
                    self.video_width = bgra.width;
                    self.video_height = bgra.height;
                }
                self.insert_decoded_frame(bgra);
            }
        }

        Ok(())
    }

    fn drain_video_decoder(&mut self) -> Result<(), StreamingError> {
        if self.video_drain_submitted {
            return Ok(());
        }
        if let Some(worker) = self.video_worker.as_mut() {
            self.video_drain_submitted = worker.submit_drain(self.video_color);
            return Ok(());
        }
        self.video_drain_submitted = true;
        let mut yielded = Vec::new();
        if let Some(decoder) = self.video_decoder.as_mut() {
            for item in decoder.drain() {
                match item {
                    Ok(frame) => yielded.push(frame),
                    Err(err) => {
                        warn!(
                            codec = ?self.video_codec,
                            error = %err,
                            "WaterKit video decoder drain failed"
                        );
                        return Err(StreamingError::Codec(err));
                    }
                }
            }
        }
        for frame in yielded {
            let bgra = convert_decoded_frame_to_bgra_with_scratch(
                &frame,
                self.video_color,
                &mut self.biplanar_scratch,
            );
            self.insert_decoded_frame(bgra);
        }

        Ok(())
    }

    fn pump_audio_ahead(&mut self) {
        let Some(audio_key) = self.audio_track_key else {
            return;
        };
        let (Some(decoder), Some(player)) = (&mut self.audio_decoder, &self.audio_player) else {
            return;
        };
        let Some(buffer) = self.tracks.get_mut(&audio_key) else {
            return;
        };
        let position = player.position();
        while player.buffered_duration() < Duration::from_millis(500) {
            let Some((sample, pts)) = buffer.mse.next_audio_sample_with_pts() else {
                break;
            };
            let duration = sample.duration().to_duration().unwrap_or(Duration::ZERO);
            let packet = EncodedAudioPacket::new(pts, duration, sample.data().to_vec());
            match decoder.decode(packet) {
                Ok(frames) => {
                    for pcm in frames {
                        let Some(pcm) = pcm_from_position(pcm, position) else {
                            continue;
                        };
                        if let Err(err) = player.enqueue(pcm) {
                            self.error_message =
                                format!("WaterKit audio output enqueue failed: {err}");
                            return;
                        }
                    }
                }
                Err(err) => {
                    self.error_message = format!("WaterKit AAC audio packet decode failed: {err}");
                    return;
                }
            }
        }
    }

    fn ensure_audio_player(&mut self) {
        if self.audio_decoder.is_none()
            || self.audio_output_attempted
            || self.muted
            || self.volume == 0.0
        {
            return;
        }
        self.audio_output_attempted = true;
        match StreamingAudioPlayer::new() {
            Ok(player) => {
                // Playback may have advanced while muted or before AAC
                // metadata arrived. Never rewind the video cursor here.
                let position = self.clock.position();
                if let Some(buffer) = self
                    .audio_track_key
                    .and_then(|key| self.tracks.get_mut(&key))
                {
                    buffer.mse.seek_audio(position);
                }
                if let Err(error) = player.reset_to(position) {
                    self.error_message = error.to_string();
                    return;
                }
                self.apply_audio_gain(&player);
                self.audio_player = Some(Box::new(player));
                self.pump_audio_ahead();
            }
            Err(err) => {
                self.error_message = format!("WaterKit audio output failed: {err}");
                self.clock.pause();
            }
        }
    }

    fn sync_audio_gain(&mut self) {
        if let Some(player) = &self.audio_player {
            self.apply_audio_gain(player);
        } else if self.clock.is_playing() {
            self.start_audio();
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn apply_audio_gain(&self, player: &StreamingAudioPlayer) {
        let gain = if self.muted { 0.0 } else { self.volume as f32 };
        if let Err(error) = player.set_volume(gain) {
            warn!(%error, "could not set audio gain");
        }
    }

    fn ensure_initial_frame(&mut self) {
        if self.pending_seek.is_some() {
            return;
        }
        if self.current_frame.is_none()
            && let Some(first) = self.decoded_frames.pop_front()
        {
            self.set_current_frame(first);
        }
    }

    fn apply_seek_frame(&mut self) {
        // A reference frame can arrive before the B-frame we need. Conversely,
        // the target can be the last buffered frame, with no successor yet.
        let Some(seek) = &self.pending_seek else {
            return;
        };
        let expected = seek.picture_start.unwrap_or(self.seek_target);
        let drained = self.end_of_stream_signaled
            && self.remaining_video_samples() == 0
            && !self.video_has_pending_work();
        // At the end of the movie the target is just past the last picture.
        // Retain the closest preceding frame until the decoder has drained.
        while self
            .decoded_frames
            .get(1)
            .is_some_and(|next| next.pts <= expected)
        {
            self.decoded_frames.pop_front();
        }
        if let Some(frame) = self
            .decoded_frames
            .pop_front_if(|frame| frame.pts == expected || (drained && frame.pts < expected))
        {
            self.set_current_frame(frame);
            self.finish_seek();
        } else if drained {
            self.pending_seek = None;
            self.clock.pause();
            if self.error_message.is_empty() {
                self.error_message = "Video ended without a picture for the seek target".into();
            }
        }
    }

    /// Resolves an armed seek: clears the pending flag, re-anchors the clock
    /// at the seek target and resumes audio when playback is live.
    fn finish_seek(&mut self) {
        self.pending_seek = None;
        self.clock
            .reanchor_to_audio(self.seek_target, Instant::now());
        if self.clock.is_playing() {
            self.start_audio();
        }
    }

    fn set_current_frame(&mut self, frame: DecodedBgraFrame) {
        if frame.width > 0 && frame.height > 0 {
            self.video_width = frame.width;
            self.video_height = frame.height;
        }
        self.current_frame = Some(frame);
        self.frame_sequence = self.frame_sequence.saturating_add(1);
    }

    fn computed_duration_s(&self) -> f64 {
        if let Some(explicit) = self.explicit_duration_s {
            return explicit;
        }
        let mut max_duration = Duration::ZERO;
        let mut found = false;
        for buf in self.tracks.values() {
            if let Some(prog) = buf.progressive_duration {
                max_duration = max_duration.max(prog);
                found = true;
            }
            if let Some(last) = buf.mse.buffered_ranges().last() {
                max_duration = max_duration.max(last.end);
                found = true;
            }
        }
        if found {
            max_duration.as_secs_f64()
        } else {
            f64::NAN
        }
    }

    fn computed_ready_state(&self) -> u8 {
        let initialized = self.video_track_key.is_some() || self.audio_track_key.is_some();
        if !initialized {
            return READY_STATE_HAVE_NOTHING;
        }
        if self.video_track_key.is_some() {
            if self.current_frame.is_none() || self.pending_seek.is_some() {
                return READY_STATE_HAVE_METADATA;
            }
            if self.end_of_stream_signaled
                || self.decoded_frames.len() >= SESSION_ENOUGH_DATA_FRAMES
            {
                return READY_STATE_HAVE_ENOUGH_DATA;
            }
            if !self.decoded_frames.is_empty() {
                return READY_STATE_HAVE_FUTURE_DATA;
            }
            return READY_STATE_HAVE_CURRENT_DATA;
        }
        if self.end_of_stream_signaled {
            READY_STATE_HAVE_ENOUGH_DATA
        } else {
            READY_STATE_HAVE_FUTURE_DATA
        }
    }

    fn track_metadata_flags(&self, track_id: u32) -> (bool, bool, bool, u32, u32) {
        let Some(buffer) = self.tracks.get(&track_id) else {
            return (false, false, false, 0, 0);
        };
        let has_video = buffer.mse.video_description.is_some();
        let has_audio = buffer.audio_track.is_some();
        let initialized = has_video || has_audio;
        let (width, height) = buffer
            .mse
            .video_description
            .as_deref()
            .and_then(TrackInfo::video_dimensions)
            .map_or((0, 0), |dims| (dims.width.get(), dims.height.get()));
        let (width, height) = if has_video && width == 0 && height == 0 {
            (self.video_width, self.video_height)
        } else {
            (width, height)
        };
        (initialized, has_video, has_audio, width, height)
    }

    fn append_ok_outcome(&self, track_id: u32) -> MediaSessionAppendOutcome {
        let (initialized, has_video, has_audio, width, height) =
            self.track_metadata_flags(track_id);
        MediaSessionAppendOutcome {
            ok: true,
            quota_exceeded: false,
            initialized,
            has_video,
            has_audio,
            width,
            height,
            duration_s: self.computed_duration_s(),
            ready_state: self.computed_ready_state(),
            error_message: String::new(),
        }
    }

    fn append_error_outcome(
        &mut self,
        track_id: u32,
        err: &StreamingError,
    ) -> MediaSessionAppendOutcome {
        let quota_exceeded = matches!(err, StreamingError::QuotaExceeded { .. });
        let msg = err.to_string();
        if !quota_exceeded {
            self.error_message.clone_from(&msg);
        }
        let (initialized, has_video, has_audio, width, height) =
            self.track_metadata_flags(track_id);
        MediaSessionAppendOutcome {
            ok: false,
            quota_exceeded,
            initialized,
            has_video,
            has_audio,
            width,
            height,
            duration_s: self.computed_duration_s(),
            ready_state: self.computed_ready_state(),
            error_message: msg,
        }
    }
}

impl Default for MediaPlayerSession {
    fn default() -> Self {
        Self::new()
    }
}

fn intersect_time_ranges(lhs: &[TimeRange], rhs: &[TimeRange]) -> Vec<TimeRange> {
    let mut out = Vec::new();
    for a in lhs {
        for b in rhs {
            let start = a.start.max(b.start);
            let end = a.end.min(b.end);
            if start < end {
                out.push(TimeRange { start, end });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_clock_rejects_invalid_playback_rates() {
        let mut clock = MediaClock::new();
        assert!(matches!(
            clock.set_playback_rate(0.0),
            Err(StreamingError::InvalidPlaybackRate(_))
        ));
        assert!(matches!(
            clock.set_playback_rate(-1.0),
            Err(StreamingError::InvalidPlaybackRate(_))
        ));
        assert!(matches!(
            clock.set_playback_rate(f64::NAN),
            Err(StreamingError::InvalidPlaybackRate(_))
        ));
        assert!(matches!(
            clock.set_playback_rate(f64::INFINITY),
            Err(StreamingError::InvalidPlaybackRate(_))
        ));
        assert!(matches!(
            clock.set_playback_rate(MAX_PLAYBACK_RATE + 1.0),
            Err(StreamingError::InvalidPlaybackRate(_))
        ));
        assert!(clock.set_playback_rate(2.0).is_ok());
    }

    #[test]
    fn media_clock_play_pause_seek_rate_and_suspend_resume() {
        let mut clock = MediaClock::manual();
        assert_eq!(clock.position(), Duration::ZERO);

        // Paused does not advance.
        assert_eq!(clock.advance(Duration::from_millis(50)), Duration::ZERO);

        // Playing at 1.0x advances linearly.
        clock.play();
        assert_eq!(
            clock.advance(Duration::from_millis(100)),
            Duration::from_millis(100)
        );

        // Playing at 2.0x advances 2x.
        clock.set_playback_rate(2.0).expect("2.0x rate is valid");
        assert_eq!(
            clock.advance(Duration::from_millis(100)),
            Duration::from_millis(300)
        );

        // Pause freezes position.
        clock.pause();
        assert_eq!(
            clock.advance(Duration::from_millis(200)),
            Duration::from_millis(300)
        );

        // Seek jumps cleanly.
        clock.seek(Duration::from_millis(1250));
        assert_eq!(clock.position(), Duration::from_millis(1250));
        assert!(!clock.is_playing());

        // Suspend while playing freezes and restores playing on resume.
        clock.play();
        clock.suspend();
        assert!(clock.is_suspended());
        assert_eq!(
            clock.advance(Duration::from_millis(500)),
            Duration::from_millis(1250)
        );
        clock.resume();
        assert!(clock.is_playing());
        assert_eq!(
            clock.advance(Duration::from_millis(50)),
            Duration::from_millis(1350)
        );

        // Wall-clock mode advances monotonically against explicit Instants.
        let t0 = Instant::now();
        let mut wall = MediaClock::new_at(t0);
        wall.play_at(t0);
        wall.set_playback_rate_at(2.0, t0).expect("2x rate");
        assert_eq!(
            wall.position_at(t0 + Duration::from_millis(100)),
            Duration::from_millis(200)
        );
        wall.suspend_at(t0 + Duration::from_millis(100));
        assert_eq!(
            wall.position_at(t0 + Duration::from_millis(500)),
            Duration::from_millis(200)
        );
        wall.resume_at(t0 + Duration::from_millis(500));
        assert_eq!(
            wall.position_at(t0 + Duration::from_millis(550)),
            Duration::from_millis(300)
        );
    }

    #[test]
    fn av_sync_decisions_and_drift_metrics() {
        let mut sync = AudioVideoSync::default();
        let audio = Duration::from_millis(500);

        // On-time frame -> Present
        assert!(matches!(
            sync.evaluate_frame(Duration::from_millis(505), audio),
            FramePresentationDecision::Present { drift } if drift.within_budget(MAX_AV_SYNC_DRIFT)
        ));

        // Early frame (> 15ms ahead) -> Hold
        assert!(matches!(
            sync.evaluate_frame(Duration::from_millis(540), audio),
            FramePresentationDecision::Hold { wait, .. } if wait == Duration::from_millis(40)
        ));

        // Late frame (> 40ms behind) -> Drop
        assert!(matches!(
            sync.evaluate_frame(Duration::from_millis(430), audio),
            FramePresentationDecision::Drop { drift } if drift.is_late()
        ));

        assert_eq!(sync.metrics().held_decisions, 1);
        assert_eq!(sync.metrics().dropped_frames, 1);
    }

    #[test]
    fn bounded_media_byte_channel_enforces_backpressure() {
        let (sink, source) =
            media_byte_channel(MediaByteChannelConfig::new(2, 16)).expect("valid channel config");
        sink.try_send_bytes(vec![1; 10]).expect("first chunk fits");
        assert_eq!(sink.queued_bytes(), 10);

        // Exceeds byte budget (10 + 10 > 16)
        assert!(matches!(
            sink.try_send_bytes(vec![2; 10]),
            Err(StreamingError::ChannelBackpressure { .. })
        ));
        assert_eq!(sink.queued_bytes(), 10);

        // Draining frees byte budget
        let chunk = source
            .try_recv()
            .expect("channel open")
            .expect("chunk queued");
        assert_eq!(chunk.bytes.len(), 10);
        assert_eq!(sink.queued_bytes(), 0);
        sink.try_send_bytes(vec![3; 16]).expect("full budget fits");
        sink.finish().expect("eos fits within chunk limit");
        let _ = source.try_recv().expect("second chunk");
        let eos = source.try_recv().expect("eos").expect("eos present");
        assert!(eos.end_of_stream);
        assert!(source.is_end_of_stream());
    }

    #[test]
    fn mse_sequence_mode_uses_independent_video_and_audio_cursors() {
        let mut config = MseBufferConfig::with_limits(4096, 32);
        config.append_mode = MseAppendMode::Sequence;
        config.timestamp_offset = Duration::from_millis(500);
        let mut buffer = MseSourceBuffer::new(config).expect("valid config");

        // Interleaved video (33ms) and audio (20ms) samples advance independent
        // per-track cursors instead of sharing one cursor and doubling timeline length.
        let v0 = buffer.assign_sample_pts(Duration::ZERO, Duration::from_millis(33), true);
        let a0 = buffer.assign_sample_pts(Duration::ZERO, Duration::from_millis(20), false);
        let v1 = buffer.assign_sample_pts(Duration::ZERO, Duration::from_millis(33), true);
        let a1 = buffer.assign_sample_pts(Duration::ZERO, Duration::from_millis(20), false);

        assert_eq!(v0, Duration::from_millis(500));
        assert_eq!(v1, Duration::from_millis(533));
        assert_eq!(a0, Duration::from_millis(500));
        assert_eq!(a1, Duration::from_millis(520));
    }

    #[test]
    fn mse_timed_metadata_is_bounded_and_evicts_with_cutoff() {
        let mut config = MseBufferConfig::with_limits(4096, 32);
        config.max_timed_metadata = 3;
        let mut buffer = MseSourceBuffer::new(config).expect("valid config");

        let make_meta = |id: u32, pts_ms: u64| {
            TimedMetadata::new(
                "urn:monel:test",
                "cue",
                id,
                Duration::from_millis(pts_ms),
                Duration::from_millis(50),
                vec![u8::try_from(id).unwrap_or(0); 4],
            )
        };

        buffer.push_timed_metadata(vec![
            make_meta(1, 0),
            make_meta(2, 100),
            make_meta(3, 200),
            make_meta(4, 300),
            make_meta(5, 400),
        ]);
        // Bound retains only the 3 newest entries (IDs 3, 4, 5).
        assert_eq!(buffer.timed_metadata().len(), 3);
        assert_eq!(buffer.timed_metadata()[0].id(), 3);
        assert_eq!(buffer.timed_metadata()[2].id(), 5);

        // Evicting before 360ms removes entries ending at <= 360ms (IDs 3 and 4).
        let _ = buffer.evict_before(Duration::from_millis(360));
        assert_eq!(buffer.timed_metadata().len(), 1);
        assert_eq!(buffer.timed_metadata()[0].id(), 5);
    }

    #[test]
    fn av_sync_does_not_snap_backward_when_audio_stops_arriving() {
        let mut clock = MediaClock::manual();
        let mut sync = AudioVideoSync::default();
        clock.play();

        // Audio clock arrives up to 200ms and reanchors clock cleanly.
        sync.update_audio_clock(Duration::from_millis(200), &mut clock);
        assert_eq!(sync.reference_time(&clock), Duration::from_millis(200));

        // Audio ends at 200ms and stops sending updates while video continues
        // advancing well past `resync_threshold` (50ms). Reference time must keep
        // advancing monotonically instead of snapping backward to stale 200ms.
        let _ = clock.advance(Duration::from_millis(120));
        assert_eq!(sync.reference_time(&clock), Duration::from_millis(320));
        let _ = clock.advance(Duration::from_millis(100));
        assert_eq!(sync.reference_time(&clock), Duration::from_millis(420));
    }

    fn mp4_box(fourcc: [u8; 4], payload: &[u8]) -> Vec<u8> {
        let size = u32::try_from(payload.len() + 8).expect("test box fits in u32");
        let mut out = Vec::with_capacity(payload.len() + 8);
        out.extend_from_slice(&size.to_be_bytes());
        out.extend_from_slice(&fourcc);
        out.extend_from_slice(payload);
        out
    }

    fn mp4_full_box(fourcc: [u8; 4], version: u8, flags: [u8; 3], payload: &[u8]) -> Vec<u8> {
        let mut body = Vec::with_capacity(4 + payload.len());
        body.push(version);
        body.extend_from_slice(&flags);
        body.extend_from_slice(payload);
        mp4_box(fourcc, &body)
    }

    #[allow(clippy::similar_names)]
    fn build_cmaf_av1_init(width: u16, height: u16, av1c_body: &[u8]) -> Vec<u8> {
        let ftyp = mp4_box(*b"ftyp", b"iso6\0\0\0\x01iso6av01mp41");

        let mut mvhd_body = vec![0_u8; 96];
        mvhd_body[8..12].copy_from_slice(&1000_u32.to_be_bytes());
        mvhd_body[16..20].copy_from_slice(&0x0001_0000_u32.to_be_bytes());
        mvhd_body[20..22].copy_from_slice(&0x0100_u16.to_be_bytes());
        mvhd_body[32..36].copy_from_slice(&0x0001_0000_u32.to_be_bytes());
        mvhd_body[48..52].copy_from_slice(&0x0001_0000_u32.to_be_bytes());
        mvhd_body[64..68].copy_from_slice(&0x4000_0000_u32.to_be_bytes());
        mvhd_body[92..96].copy_from_slice(&2_u32.to_be_bytes());
        let mvhd = mp4_full_box(*b"mvhd", 0, [0, 0, 0], &mvhd_body);

        let mut tkhd_body = vec![0_u8; 80];
        tkhd_body[8..12].copy_from_slice(&1_u32.to_be_bytes());
        tkhd_body[36..40].copy_from_slice(&0x0001_0000_u32.to_be_bytes());
        tkhd_body[52..56].copy_from_slice(&0x0001_0000_u32.to_be_bytes());
        tkhd_body[68..72].copy_from_slice(&0x4000_0000_u32.to_be_bytes());
        tkhd_body[72..76].copy_from_slice(&(u32::from(width) << 16).to_be_bytes());
        tkhd_body[76..80].copy_from_slice(&(u32::from(height) << 16).to_be_bytes());
        let tkhd = mp4_full_box(*b"tkhd", 0, [0, 0, 3], &tkhd_body);

        let mut mdhd_body = vec![0_u8; 20];
        mdhd_body[8..12].copy_from_slice(&15360_u32.to_be_bytes());
        let mdhd = mp4_full_box(*b"mdhd", 0, [0, 0, 0], &mdhd_body);

        let mut hdlr_body = vec![0_u8; 20];
        hdlr_body[4..8].copy_from_slice(b"vide");
        hdlr_body.extend_from_slice(b"VideoHandler\0");
        let hdlr = mp4_full_box(*b"hdlr", 0, [0, 0, 0], &hdlr_body);

        let vmhd = mp4_full_box(*b"vmhd", 0, [0, 0, 1], &[0_u8; 8]);
        let mut av01_body = vec![0_u8; 78];
        av01_body[6..8].copy_from_slice(&1_u16.to_be_bytes());
        av01_body[24..26].copy_from_slice(&width.to_be_bytes());
        av01_body[26..28].copy_from_slice(&height.to_be_bytes());
        av01_body[28..32].copy_from_slice(&0x0048_0000_u32.to_be_bytes());
        av01_body[32..36].copy_from_slice(&0x0048_0000_u32.to_be_bytes());
        av01_body[40..42].copy_from_slice(&1_u16.to_be_bytes());
        av01_body[74..76].copy_from_slice(&0x0018_u16.to_be_bytes());
        av01_body[76..78].copy_from_slice(&0xFFFF_u16.to_be_bytes());
        av01_body.extend_from_slice(&mp4_box(*b"av1C", av1c_body));
        let av01 = mp4_box(*b"av01", &av01_body);

        let mut stsd_body = Vec::new();
        stsd_body.extend_from_slice(&1_u32.to_be_bytes());
        stsd_body.extend_from_slice(&av01);
        let stsd = mp4_full_box(*b"stsd", 0, [0, 0, 0], &stsd_body);

        let stts = mp4_full_box(*b"stts", 0, [0, 0, 0], &0_u32.to_be_bytes());
        let stsc = mp4_full_box(*b"stsc", 0, [0, 0, 0], &0_u32.to_be_bytes());
        let stsz = mp4_full_box(*b"stsz", 0, [0, 0, 0], &[0_u8; 8]);
        let stco = mp4_full_box(*b"stco", 0, [0, 0, 0], &0_u32.to_be_bytes());

        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&stsd);
        stbl_body.extend_from_slice(&stts);
        stbl_body.extend_from_slice(&stsc);
        stbl_body.extend_from_slice(&stsz);
        stbl_body.extend_from_slice(&stco);
        let stbl = mp4_box(*b"stbl", &stbl_body);

        let mut minf_body = Vec::new();
        minf_body.extend_from_slice(&vmhd);
        minf_body.extend_from_slice(&stbl);
        let minf = mp4_box(*b"minf", &minf_body);

        let mut mdia_body = Vec::new();
        mdia_body.extend_from_slice(&mdhd);
        mdia_body.extend_from_slice(&hdlr);
        mdia_body.extend_from_slice(&minf);
        let mdia = mp4_box(*b"mdia", &mdia_body);

        let mut trak_body = Vec::new();
        trak_body.extend_from_slice(&tkhd);
        trak_body.extend_from_slice(&mdia);
        let trak = mp4_box(*b"trak", &trak_body);

        let mut trex_body = vec![0_u8; 20];
        trex_body[0..4].copy_from_slice(&1_u32.to_be_bytes());
        trex_body[4..8].copy_from_slice(&1_u32.to_be_bytes());
        let trex = mp4_full_box(*b"trex", 0, [0, 0, 0], &trex_body);
        let mvex = mp4_box(*b"mvex", &trex);

        let mut moov_body = Vec::new();
        moov_body.extend_from_slice(&mvhd);
        moov_body.extend_from_slice(&trak);
        moov_body.extend_from_slice(&mvex);
        let moov = mp4_box(*b"moov", &moov_body);

        let mut init = Vec::new();
        init.extend_from_slice(&ftyp);
        init.extend_from_slice(&moov);
        init
    }

    #[allow(clippy::similar_names)]
    fn build_cmaf_aac_init(sample_rate: u32, channels: u16) -> Vec<u8> {
        let ftyp = mp4_box(*b"ftyp", b"iso6\0\0\0\x01iso6mp41");

        let mut mvhd_body = vec![0_u8; 96];
        mvhd_body[8..12].copy_from_slice(&1000_u32.to_be_bytes());
        mvhd_body[16..20].copy_from_slice(&0x0001_0000_u32.to_be_bytes());
        mvhd_body[20..22].copy_from_slice(&0x0100_u16.to_be_bytes());
        mvhd_body[32..36].copy_from_slice(&0x0001_0000_u32.to_be_bytes());
        mvhd_body[48..52].copy_from_slice(&0x0001_0000_u32.to_be_bytes());
        mvhd_body[64..68].copy_from_slice(&0x4000_0000_u32.to_be_bytes());
        mvhd_body[92..96].copy_from_slice(&2_u32.to_be_bytes());
        let mvhd = mp4_full_box(*b"mvhd", 0, [0, 0, 0], &mvhd_body);

        let mut tkhd_body = vec![0_u8; 80];
        tkhd_body[8..12].copy_from_slice(&1_u32.to_be_bytes());
        tkhd_body[32..34].copy_from_slice(&0x0100_u16.to_be_bytes());
        tkhd_body[36..40].copy_from_slice(&0x0001_0000_u32.to_be_bytes());
        tkhd_body[52..56].copy_from_slice(&0x0001_0000_u32.to_be_bytes());
        tkhd_body[68..72].copy_from_slice(&0x4000_0000_u32.to_be_bytes());
        let tkhd = mp4_full_box(*b"tkhd", 0, [0, 0, 3], &tkhd_body);

        let mut mdhd_body = vec![0_u8; 20];
        mdhd_body[8..12].copy_from_slice(&sample_rate.to_be_bytes());
        let mdhd = mp4_full_box(*b"mdhd", 0, [0, 0, 0], &mdhd_body);

        let mut hdlr_body = vec![0_u8; 20];
        hdlr_body[4..8].copy_from_slice(b"soun");
        hdlr_body.extend_from_slice(b"SoundHandler\0");
        let hdlr = mp4_full_box(*b"hdlr", 0, [0, 0, 0], &hdlr_body);

        let smhd = mp4_full_box(*b"smhd", 0, [0, 0, 0], &[0_u8; 4]);

        // Minimal ESDS with AudioSpecificConfig = [0x11, 0x90] (AAC-LC, 48kHz, stereo).
        let esds_payload: [u8; 27] = [
            0x03, 0x19, 0x00, 0x01, 0x00, // ES_Descriptor
            0x04, 0x11, 0x40, 0x15, 0x00, 0x00, 0x00, 0x00, 0x01, 0xF4, 0x00, 0x00, 0x01, 0xF4,
            0x00, // DecoderConfigDescriptor
            0x05, 0x02, 0x11, 0x90, // DecoderSpecificInfo (AudioSpecificConfig)
            0x06, 0x01, 0x02, // SLConfigDescriptor
        ];
        let esds = mp4_full_box(*b"esds", 0, [0, 0, 0], &esds_payload);

        let mut mp4a_body = vec![0_u8; 28];
        mp4a_body[6..8].copy_from_slice(&1_u16.to_be_bytes());
        mp4a_body[16..18].copy_from_slice(&channels.to_be_bytes());
        mp4a_body[18..20].copy_from_slice(&16_u16.to_be_bytes());
        mp4a_body[24..28].copy_from_slice(&(sample_rate << 16).to_be_bytes());
        mp4a_body.extend_from_slice(&esds);
        let mp4a = mp4_box(*b"mp4a", &mp4a_body);

        let mut stsd_body = Vec::new();
        stsd_body.extend_from_slice(&1_u32.to_be_bytes());
        stsd_body.extend_from_slice(&mp4a);
        let stsd = mp4_full_box(*b"stsd", 0, [0, 0, 0], &stsd_body);

        let stts = mp4_full_box(*b"stts", 0, [0, 0, 0], &0_u32.to_be_bytes());
        let stsc = mp4_full_box(*b"stsc", 0, [0, 0, 0], &0_u32.to_be_bytes());
        let stsz = mp4_full_box(*b"stsz", 0, [0, 0, 0], &[0_u8; 8]);
        let stco = mp4_full_box(*b"stco", 0, [0, 0, 0], &0_u32.to_be_bytes());

        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&stsd);
        stbl_body.extend_from_slice(&stts);
        stbl_body.extend_from_slice(&stsc);
        stbl_body.extend_from_slice(&stsz);
        stbl_body.extend_from_slice(&stco);
        let stbl = mp4_box(*b"stbl", &stbl_body);

        let mut minf_body = Vec::new();
        minf_body.extend_from_slice(&smhd);
        minf_body.extend_from_slice(&stbl);
        let minf = mp4_box(*b"minf", &minf_body);

        let mut mdia_body = Vec::new();
        mdia_body.extend_from_slice(&mdhd);
        mdia_body.extend_from_slice(&hdlr);
        mdia_body.extend_from_slice(&minf);
        let mdia = mp4_box(*b"mdia", &mdia_body);

        let mut trak_body = Vec::new();
        trak_body.extend_from_slice(&tkhd);
        trak_body.extend_from_slice(&mdia);
        let trak = mp4_box(*b"trak", &trak_body);

        let mut trex_body = vec![0_u8; 20];
        trex_body[0..4].copy_from_slice(&1_u32.to_be_bytes());
        trex_body[4..8].copy_from_slice(&1_u32.to_be_bytes());
        let trex = mp4_full_box(*b"trex", 0, [0, 0, 0], &trex_body);
        let mvex = mp4_box(*b"mvex", &trex);

        let mut moov_body = Vec::new();
        moov_body.extend_from_slice(&mvhd);
        moov_body.extend_from_slice(&trak);
        moov_body.extend_from_slice(&mvex);
        let moov = mp4_box(*b"moov", &moov_body);

        let mut init = Vec::new();
        init.extend_from_slice(&ftyp);
        init.extend_from_slice(&moov);
        init
    }

    #[test]
    fn unmute_keeps_complete_stereo_samples_at_or_after_the_playhead() {
        let packet = || {
            DecodedAudioFrame::from_interleaved_pcm(
                Duration::from_secs(1),
                NonZeroU16::new(2).unwrap(),
                std::num::NonZeroU32::new(48_000).unwrap(),
                vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            )
            .unwrap()
        };
        let start = Duration::from_secs(1);
        let cut = pcm_from_position(packet(), start + Duration::from_micros(21)).unwrap();
        assert_eq!(cut.samples(), &[0.4, 0.5]);
        assert_eq!(
            cut.presentation_time(),
            start + Duration::from_nanos(41_666)
        );
        assert!(pcm_from_position(packet(), start + Duration::from_micros(63)).is_none());
        assert_eq!(
            pcm_from_position(packet(), start).unwrap().sample_frames(),
            3
        );
    }

    #[test]
    fn muted_load_keeps_element_gain_across_resource_reset() {
        let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
        session.set_volume(0.25);
        session.set_muted(true);
        session.reset();
        assert!(session.muted);
        assert_eq!(session.volume, 0.25);
    }

    #[test]
    fn muted_playback_defers_audio_output_when_metadata_arrives_late() {
        let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
        session.set_muted(true);
        session.play();
        let init = build_cmaf_aac_init(48_000, 2);
        assert!(session.append_bytes(1, &init).has_audio);
        assert!(session.audio_decoder.is_some());
        assert!(!session.audio_output_attempted);
        session.advance_manual_clock(Duration::from_secs(1));
        session.pause();
        session.seek(2.3);
        session.play();
        session.advance_manual_clock(Duration::from_secs(1));
        let state = session.tick_and_state();
        assert_eq!(state.error_message, "");
        assert!(!state.paused);
        assert!(state.has_audio);
        assert!((state.current_time_s - 3.3).abs() < 0.001);
        assert!(!session.audio_output_attempted);
        session.pause();
        session.set_muted(false);
        assert!(!session.audio_output_attempted);
    }

    #[test]
    fn per_track_mse_append_outcome_isolates_audio_and_video() {
        let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);

        // Track 1 (audio) initializes first.
        let audio_init = build_cmaf_aac_init(48_000, 2);
        let audio_out = session.append_bytes(1, &audio_init);
        assert!(
            audio_out.ok,
            "audio init append failed: {}",
            audio_out.error_message
        );
        assert!(audio_out.initialized);
        assert!(audio_out.has_audio);
        assert!(!audio_out.has_video);

        // Track 2 (video) receives only a partial prefix before `moov` completes.
        // Outcome must report THAT track as uninitialized (must not inherit
        // track 1's `has_audio = true` / `initialized = true`).
        let video_init = build_cmaf_av1_init(128, 72, &[0x81, 0x04, 0x0C, 0x00]);
        let split_point = 24;
        let partial_video = session.append_bytes(2, &video_init[..split_point]);
        assert!(
            partial_video.ok,
            "partial video append failed: {}",
            partial_video.error_message
        );
        assert!(!partial_video.initialized);
        assert!(!partial_video.has_video);
        assert!(!partial_video.has_audio);
        assert_eq!(partial_video.width, 0);
        assert_eq!(partial_video.height, 0);

        // Completing track 2's `moov` initializes track 2 with video only.
        let final_video = session.append_bytes(2, &video_init[split_point..]);
        assert!(
            final_video.ok,
            "final video append failed: {}",
            final_video.error_message
        );
        assert!(final_video.initialized);
        assert!(final_video.has_video);
        assert!(!final_video.has_audio);
        assert_eq!(final_video.width, 128);
        assert_eq!(final_video.height, 72);

        // Player-wide `tick_and_state()` still reports both video and audio.
        let snap = session.tick_and_state();
        assert!(snap.has_video);
        assert!(snap.has_audio);
        assert_eq!(snap.width, 128);
        assert_eq!(snap.height, 72);
    }

    #[test]
    fn adaptive_switch_keeps_the_decoder_for_unread_samples() {
        let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
        let a = build_cmaf_av1_init(64, 64, &[0x81, 0x00, 0x0C, 0x00]);
        let b = build_cmaf_av1_init(128, 72, &[0x81, 0x04, 0x0C, 0x00]);
        assert!(session.append_bytes(1, &a).ok);
        session.current_frame = Some(synthetic_bgra_frame(0, 1));
        session
            .tracks
            .get_mut(&1)
            .expect("video track")
            .mse
            .push_video_sample(pending_video_sample())
            .expect("sample A");
        assert!(session.append_bytes(1, &b).ok);
        assert_eq!(session.video_decoder_open_count, 1);
        assert_eq!((session.video_width, session.video_height), (64, 64));

        let buffer = session.tracks.get_mut(&1).expect("video track");
        buffer
            .mse
            .push_video_sample(pending_video_sample())
            .expect("sample B");
        buffer.mse.next_video_sample().expect("sample A");
        // A full output queue lets us exercise the boundary without sending
        // the synthetic packet to a codec.
        session.decode_ahead(0, 1).expect("activate B");
        assert_eq!(session.video_decoder_open_count, 2);
        assert_eq!((session.video_width, session.video_height), (128, 72));
        let buffer = session.tracks.get_mut(&1).expect("video track");
        buffer.mse.seek_to(Duration::ZERO);
        session.decode_ahead(0, 1).expect("return to A");
        assert_eq!(session.video_decoder_open_count, 3);
        assert_eq!((session.video_width, session.video_height), (64, 64));
    }

    #[test]
    fn same_codec_decoder_configuration_switch_reopens_decoder() {
        let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
        let init_a = build_cmaf_av1_init(64, 64, &[0x81, 0x00, 0x0C, 0x00]);
        let out_a = session.append_bytes(1, &init_a);
        assert!(out_a.ok, "init A failed: {}", out_a.error_message);
        assert_eq!(session.video_decoder_open_count, 1);

        // Re-appending identical decoder configuration must not reopen.
        let out_a_dup = session.append_bytes(1, &init_a);
        assert!(out_a_dup.ok);
        assert_eq!(session.video_decoder_open_count, 1);

        // Switching to a new same-codec AV1 configuration (e.g. ABR quality/level
        // switch) must reopen the decoder and update stored config bytes.
        let init_b = build_cmaf_av1_init(128, 72, &[0x81, 0x04, 0x0C, 0x00]);
        let out_b = session.append_bytes(1, &init_b);
        assert!(out_b.ok, "init B failed: {}", out_b.error_message);
        assert_eq!(session.video_decoder_open_count, 2);
        assert_eq!(session.video_width, 128);
        assert_eq!(session.video_height, 72);
        assert!(
            session
                .active_video_track
                .as_ref()
                .expect("active video track")
                .decoder_configuration()
                .ends_with(&[0x81, 0x04, 0x0C, 0x00])
        );
    }

    fn synthetic_bgra_frame(pts_ms: u64, tag: u8) -> DecodedBgraFrame {
        DecodedBgraFrame {
            width: 2,
            height: 2,
            pts: Duration::from_millis(pts_ms),
            bgra: [tag, 0, 0, 255].repeat(4),
        }
    }

    /// An AV1-init session with the decoder detached and one undecoded sample
    /// still queued in track 1, so tests can drive `decoded_frames` directly
    /// while `remaining_video_samples() > 0`.
    fn session_with_pending_video(codec: Codec) -> MediaPlayerSession {
        let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
        let init = build_cmaf_av1_init(2, 2, &[0x81, 0x00, 0x0C, 0x00]);
        let out = session.append_bytes(1, &init);
        assert!(out.ok, "init failed: {}", out.error_message);
        session.video_decoder = None;
        // The AV1 init only seeds a decoder configuration; callers declare the
        // codec the scenario models so AV1 does not take the display-order
        // fast path when H264 reordering is under test.
        session.video_codec = Some(codec);
        session
            .tracks
            .get_mut(&1)
            .expect("track 1 present")
            .mse
            .push_video_sample(pending_video_sample())
            .expect("pending sample fits");
        session
    }

    /// One undecoded video access unit for track 1's MSE queue.
    fn pending_video_sample() -> EncodedSample {
        EncodedSample::new(
            waterkit_video::container::TrackId::new(1).expect("non-zero track id"),
            waterkit_video::container::MediaTime::new(
                0,
                std::num::NonZeroU32::new(1000).expect("non-zero timescale"),
            ),
            waterkit_video::container::MediaTime::new(
                200,
                std::num::NonZeroU32::new(1000).expect("non-zero timescale"),
            ),
            waterkit_video::container::MediaTime::new(
                33,
                std::num::NonZeroU32::new(1000).expect("non-zero timescale"),
            ),
            false,
            vec![0_u8; 4].into(),
        )
    }

    #[test]
    fn avc_preroll_requires_a_complete_track_configuration() {
        // Baseline configuration with in-band parameter sets (avc3).
        let mut config = [
            0, 0, 0, 15, b'a', b'v', b'c', b'C', 1, 66, 0, 30, 0xff, 0xe0, 0,
        ];
        for size in [1, 2, 4] {
            config[12] = 0xfc | (size - 1);
            assert_eq!(avc_length_size(&config), Some(usize::from(size)));
        }
        config[12] = 0xfe;
        assert_eq!(avc_length_size(&config), None);
        config[12] = 0xff;
        assert_eq!(avc_length_size(&config[..14]), None);
        config[4] = b'h';
        assert_eq!(avc_length_size(&config), None);
    }

    #[test]
    fn avc_preroll_never_skips_a_reference_or_a_state_change() {
        let timing = pending_video_sample();
        let sample = |bytes: &[u8], sync| {
            EncodedSample::new(
                timing.track_id(),
                timing.decode_time(),
                timing.presentation_time(),
                timing.duration(),
                sync,
                bytes.to_vec().into(),
            )
        };
        // AVC sample lengths are big endian and can be one, two or four bytes.
        for size in [1, 2, 4] {
            let slice = [0, 0, 0, 3, 0x01, 0x9e, 0x20];
            let unit = &slice[4 - size..];
            let packet = sample(unit, false);
            assert!(disposable_avc(&packet, size));
            assert!(disposable_avc(&sample(&unit.repeat(2), false), size));
            assert!(!disposable_avc(&sample(unit, true), size));
            assert!(!disposable_avc(
                &packet.clone().with_discontinuity(true),
                size
            ));
            let protected = packet.with_encryption(waterkit_video::SampleEncryption::new(
                vec![0; 8],
                Vec::new(),
            ));
            assert!(!disposable_avc(&protected, size));
            for header in [0x41, 0x65, 0x06, 0x67, 0x68, 0x81] {
                let mut mixed = unit.repeat(2);
                mixed[unit.len() + size] = header;
                assert!(!disposable_avc(&sample(&mixed, false), size));
            }
        }
        // Leave malformed framing to the decoder, including incomplete final units.
        for bytes in [
            &[][..],
            &[0],
            &[0, 0],
            &[0, 1, 1],
            &[0, 4, 1, 0x9e],
            &[0, 2, 1, 0x9e, 0],
        ] {
            assert!(!disposable_avc(&sample(bytes, false), 2));
        }
    }

    #[test]
    fn bframe_out_of_order_pts_reordering_and_bounded_hold() {
        let mut session = session_with_pending_video(Codec::H264);

        // Initial IDR frame displays immediately even with only 1 decoded frame.
        session.insert_decoded_frame(synthetic_bgra_frame(0, 10));
        let snap0 = session.tick_and_state();
        assert_eq!(snap0.frame_sequence, 1);
        assert_eq!(session.current_frame.as_ref().expect("frame 0").bgra[0], 10);

        // Out-of-order P(133ms) arrives before B(33ms), B(67ms), B(100ms).
        // With remaining_video_samples > 0 and decoded_frames.len() < 4, it
        // must be held rather than jumping forward and later snapping backward.
        session.play();
        session.insert_decoded_frame(synthetic_bgra_frame(133, 40));
        let _ = session.advance_manual_clock(Duration::from_millis(140));
        let held = session.tick_and_state();
        assert_eq!(
            held.frame_sequence, 1,
            "P(133ms) must wait for reorder depth"
        );

        // Now B-frames arrive out of presentation order and get sorted ascending.
        session.insert_decoded_frame(synthetic_bgra_frame(67, 20));
        session.insert_decoded_frame(synthetic_bgra_frame(33, 15));
        session.insert_decoded_frame(synthetic_bgra_frame(100, 30));
        let queued_pts: Vec<u64> = session
            .decoded_frames
            .iter()
            .map(|f| u64::try_from(f.pts.as_millis()).expect("ms fits"))
            .collect();
        assert_eq!(queued_pts, vec![33, 67, 100, 133]);

        // Reset clock to 0 and step through each frame in exact PTS order.
        session.clock.seek(Duration::ZERO);
        session.clock.play();
        session.end_of_stream_signaled = true;
        let expected = [(35, 15_u8), (70, 20), (105, 30), (140, 40)];
        let mut prev_pts_ms = 0_u64;
        for (clock_ms, expected_tag) in expected {
            let delta = Duration::from_millis(clock_ms - prev_pts_ms);
            prev_pts_ms = clock_ms;
            let _ = session.advance_manual_clock(delta);
            let _ = session.tick_and_state();
            let frame = session.current_frame.as_ref().expect("presented frame");
            assert_eq!(frame.bgra[0], expected_tag);
        }
    }

    #[test]
    fn av1_display_order_does_not_wait_for_reorder_depth() {
        // Same synthetic fixture, but the init declares AV1: rav1d emits
        // display-order pictures, so a due frame pops immediately instead of
        // stalling behind the H264 reorder window.
        let mut session = session_with_pending_video(Codec::Av1);

        session.insert_decoded_frame(synthetic_bgra_frame(0, 10));
        let snap0 = session.tick_and_state();
        assert_eq!(snap0.frame_sequence, 1);

        session.play();
        session.insert_decoded_frame(synthetic_bgra_frame(133, 40));
        let _ = session.advance_manual_clock(Duration::from_millis(140));
        let snap = session.tick_and_state();
        assert_eq!(
            snap.frame_sequence, 2,
            "AV1 presents the due frame without filling the reorder window"
        );
        assert_eq!(
            session
                .current_frame
                .as_ref()
                .expect("presented frame")
                .bgra[0],
            40
        );
    }

    #[test]
    fn present_at_reanchors_to_audio_and_selects_due_frame() {
        let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
        for (pts_ms, tag) in [(0_u64, 10_u8), (33, 20), (66, 30), (99, 40)] {
            session.insert_decoded_frame(synthetic_bgra_frame(pts_ms, tag));
        }
        session.play();
        // ~4s of wall passed while the first PCM batch was still decoding.
        let _ = session.advance_manual_clock(Duration::from_secs(4));
        let now = Instant::now();

        // Audio reporting position 0 rewinds the runaway clock instead of
        // skipping four seconds of pictures.
        let snap = session.present_at(Some(Duration::ZERO), now);
        assert_eq!(snap.current_time_s, 0.0);
        assert_eq!(
            session
                .current_frame
                .as_ref()
                .expect("presented frame")
                .bgra[0],
            10
        );

        // A 70ms audio report selects the 66ms picture and reports .070.
        let snap = session.present_at(Some(Duration::from_millis(70)), now);
        assert_eq!(
            session
                .current_frame
                .as_ref()
                .expect("presented frame")
                .bgra[0],
            30
        );
        assert!((snap.current_time_s - 0.07).abs() < 1e-9);

        // A paused clock never reanchors: its position freezes exactly.
        session.clock.pause();
        let paused_pts = session.clock.position();
        let snap = session.present_at(Some(Duration::from_millis(800)), now);
        assert_eq!(snap.current_time_s, paused_pts.as_secs_f64());

        // Playing again with no audio report keeps interpolating on the wall
        // clock and advances past the paused anchor.
        session.clock.play();
        let _ = session.advance_manual_clock(Duration::from_millis(200));
        let snap = session.present_at(None, now);
        assert!(snap.current_time_s > paused_pts.as_secs_f64());
    }

    #[test]
    fn present_at_interpolates_under_chunky_audio_reports() {
        // WaterKit reports consumed audio position in ~42-43ms chunks; inside a
        // batch the clock interpolates rather than snapping ahead to 43ms.
        let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
        session.play();
        let reported = Duration::from_millis(43);
        let now = Instant::now();

        // Ticks land at +10, +34, +60 and +400ms on a single 43ms report:
        // interpolation inside the batch, then a pinned position once the
        // report is stale.
        for (advance_ms, expected_ms) in [(10_u64, 10_u64), (24, 34), (26, 43), (340, 43)] {
            let _ = session.advance_manual_clock(Duration::from_millis(advance_ms));
            let snap = session.present_at(Some(reported), now);
            assert_eq!(
                snap.current_time_s,
                Duration::from_millis(expected_ms).as_secs_f64(),
                "advanced +{advance_ms}ms"
            );
        }
    }

    #[test]
    fn repeated_video_requires_the_same_timeline_and_complete_payload() {
        let mut buffer = MseSourceBuffer::new(MseBufferConfig::default()).expect("buffer");
        buffer
            .push_video_sample(pending_video_sample())
            .expect("sample");
        let fragment = [
            (TrackKind::Video, pending_video_sample()),
            (TrackKind::Video, pending_video_sample()),
        ];
        assert!(
            buffer
                .repeats_video_fragment(&fragment[..1])
                .expect("retry")
        );
        assert!(
            !buffer
                .repeats_video_fragment(&fragment)
                .expect("partial match")
        );
        buffer.set_timestamp_offset(Duration::from_secs(1));
        assert!(
            !buffer
                .repeats_video_fragment(&fragment[..1])
                .expect("shifted")
        );
        buffer.set_timestamp_offset(Duration::ZERO);
        buffer.config.append_mode = MseAppendMode::Sequence;
        assert!(
            !buffer
                .repeats_video_fragment(&fragment[..1])
                .expect("sequence")
        );
    }

    // A stalled consumer makes queue depth and backpressure deterministic.
    fn stalled_video_worker(capacity: usize) -> (MediaPlayerSession, Receiver<VideoDecodeCommand>) {
        let mut session = session_with_pending_video(Codec::H264);
        let (tx, rx) = mpsc::sync_channel(capacity);
        let (_output, replies) = mpsc::sync_channel(capacity);
        session.video_worker = Some(VideoDecodeWorker {
            cmd_tx: Some(tx),
            output_rx: Some(replies),
            in_flight_batches: Arc::new(AtomicUsize::new(0)),
            drain_pending: false,
            cancel: Arc::new(AtomicBool::new(false)),
            worker: None,
        });
        (session, rx)
    }

    fn progressive_seek_session() -> (MediaPlayerSession, Receiver<VideoDecodeCommand>) {
        let (mut session, commands) = stalled_video_worker(SESSION_MAX_DECODED_BGRA_FRAMES);
        let track = session.tracks.get_mut(&1).expect("track");
        track.mode = TrackIngestMode::Progressive;
        track.progressive_extracted = true;
        track.mse.video_samples.clear();
        // Reference pictures precede their B-frames in decode order.
        for pts in [0, 99, 33, 66, 198, 132, 165, 231] {
            track
                .mse
                .push_video_sample(pending_video_sample())
                .expect("sample");
            let sample = track.mse.video_samples.last_mut().expect("sample");
            sample.pts = Duration::from_millis(pts);
            sample.is_keyframe = matches!(pts, 0 | 231);
        }
        track.mse.video_cursor = 4;
        session.set_current_frame(synthetic_bgra_frame(33, 1));
        session.insert_decoded_frame(synthetic_bgra_frame(66, 2));
        session.insert_decoded_frame(synthetic_bgra_frame(99, 3));
        (session, commands)
    }

    #[test]
    fn paused_preview_waits_for_a_picture_then_stops_until_playback() {
        let (mut session, commands) = progressive_seek_session();
        session.current_frame = None;
        session.decoded_frames.clear();
        session.tracks.get_mut(&1).unwrap().mse.video_cursor = 0;
        session.end_of_stream();
        assert_eq!(
            session.tick_and_state().ready_state,
            READY_STATE_HAVE_METADATA
        );
        assert_eq!(commands.try_iter().count(), 1);

        // A decoder can consume a packet without returning a picture.
        let pending = Arc::clone(&session.video_worker.as_ref().unwrap().in_flight_packets);
        assert_eq!(pending.fetch_sub(1, Ordering::AcqRel), 1);
        session.tick_and_state();
        assert_eq!(commands.try_iter().count(), 1);
        session.insert_decoded_frame(synthetic_bgra_frame(0, 7));
        assert_eq!(pending.fetch_sub(1, Ordering::AcqRel), 1);
        let state = session.tick_and_state();
        assert!(state.paused);
        assert_eq!(state.ready_state, READY_STATE_HAVE_ENOUGH_DATA);
        let (_, _, _, pixels) = session.take_frame_for_upload(0).unwrap();
        assert_eq!(pixels[0], 7);
        session.tick_and_state();
        assert_eq!(commands.try_iter().count(), 0);
        assert_eq!(session.tracks[&1].mse.video_cursor, 2);

        session.play();
        let resumed = session.tick_and_state();
        assert!(!resumed.paused);
        assert_eq!(
            commands.try_iter().count(),
            SESSION_MAX_DECODE_SAMPLES_PER_TICK
        );
    }

    #[test]
    fn paused_preview_keeps_buffered_pictures_for_streaming_readiness() {
        let (mut session, commands) = progressive_seek_session();
        let ready = session.tick_and_state();
        assert!(ready.paused);
        assert_eq!(ready.ready_state, READY_STATE_HAVE_ENOUGH_DATA);
        assert_eq!(commands.try_iter().count(), 0);

        session.decoded_frames.pop_back();
        assert_eq!(
            session.tick_and_state().ready_state,
            READY_STATE_HAVE_FUTURE_DATA
        );
        assert_eq!(commands.try_iter().count(), 1);
        session.play();
        session.tick_and_state();
        assert_eq!(
            commands.try_iter().count(),
            SESSION_MAX_DECODE_SAMPLES_PER_TICK
        );
        session.pause();
        session.tick_and_state();
        assert_eq!(commands.try_iter().count(), 0);
        assert_eq!(session.decoded_frames[0].pts, Duration::from_millis(66));
    }

    #[test]
    fn forward_seek_in_a_progressive_group_keeps_unread_packets_in_decode_order() {
        let (mut session, commands) = progressive_seek_session();
        let opens = session.video_decoder_open_count;
        session.seek(0.150);
        assert_eq!(session.video_decoder_open_count, opens);
        assert!(session.is_seeking());
        assert!(session.decoded_frames.is_empty());
        let submitted: Vec<_> = commands
            .try_iter()
            .map(|cmd| match cmd {
                VideoDecodeCommand::Decode { pts, .. } => pts.as_millis(),
                VideoDecodeCommand::Drain { .. } => panic!("early drain"),
            })
            .collect();
        assert_eq!(submitted, [198, 132, 165, 231]);
        session.insert_decoded_frame(synthetic_bgra_frame(198, 6));
        session.apply_seek_frame();
        assert!(session.is_seeking());
        session.insert_decoded_frame(synthetic_bgra_frame(132, 4));
        session.apply_seek_frame();
        assert!(!session.is_seeking());
        assert_eq!(session.current_frame.as_ref().expect("picture").bgra[0], 4);
        assert_eq!(session.decoded_frames[0].pts, Duration::from_millis(198));
    }

    #[test]
    fn forward_seek_presents_an_already_queued_picture_once() {
        let (mut session, _commands) = progressive_seek_session();
        let sequence = session.frame_sequence;
        session.seek(0.080);
        assert!(!session.is_seeking());
        assert_eq!(session.frame_sequence, sequence + 1);
        assert_eq!(session.current_frame.as_ref().expect("picture").bgra[0], 2);
        assert_eq!(session.decoded_frames[0].pts, Duration::from_millis(99));
    }

    #[test]
    fn consecutive_forward_seeks_keep_the_worker_and_present_only_the_last_target() {
        let (mut session, commands) = progressive_seek_session();
        // Keep the whole submitted window within the first group.
        session
            .tracks
            .get_mut(&1)
            .expect("track")
            .mse
            .video_samples
            .pop();
        let opens = session.video_decoder_open_count;
        let sequence = session.frame_sequence;
        session.seek(0.150);
        assert!(session.is_seeking());
        assert_eq!(commands.try_iter().count(), 3);

        session.seek(0.175);
        assert_eq!(session.video_decoder_open_count, opens);
        assert_eq!(commands.try_iter().count(), 0);
        session.insert_decoded_frame(synthetic_bgra_frame(198, 6));
        session.insert_decoded_frame(synthetic_bgra_frame(132, 4));
        session.apply_seek_frame();
        assert!(session.is_seeking());
        assert_eq!(session.frame_sequence, sequence);
        session.insert_decoded_frame(synthetic_bgra_frame(165, 5));
        session.apply_seek_frame();
        assert!(!session.is_seeking());
        assert_eq!(session.frame_sequence, sequence + 1);
        assert_eq!(session.current_frame.as_ref().expect("picture").bgra[0], 5);
        assert_eq!(session.decoded_frames[0].pts, Duration::from_millis(198));
    }

    #[test]
    fn backward_cross_group_and_superseded_seeks_restart_the_decoder() {
        for target in [0.0, 0.235, 1.0] {
            let (mut session, _commands) = progressive_seek_session();
            let opens = session.video_decoder_open_count;
            session.seek(target);
            assert_eq!(session.video_decoder_open_count, opens + 1);
            assert!(session.decoded_frames.is_empty());
        }
        let (mut session, _commands) = progressive_seek_session();
        session.seek(0.150);
        assert!(session.is_seeking());
        let opens = session.video_decoder_open_count;
        session.seek(0.08);
        assert_eq!(session.video_decoder_open_count, opens + 1);
        assert!(session.decoded_frames.is_empty());
    }

    #[test]
    fn seek_feeds_references_and_the_requested_picture_in_one_tick() {
        let budget = SESSION_MAX_DECODED_BGRA_FRAMES;
        let (mut session, rx) = stalled_video_worker(budget);
        let mse = &mut session.tracks.get_mut(&1).expect("track").mse;
        let sample = mse.video_samples.pop().expect("packet");
        let target = 3 * budget;
        for index in 0..target + budget {
            let mut packet = sample.clone();
            packet.pts = sample.duration * u32::try_from(index).unwrap();
            mse.video_samples.push(packet);
        }
        let position = mse.video_samples[target].pts;
        session.pending_seek = Some(VideoSeek {
            position,
            picture_start: Some(position),
        });
        session.tick_and_state();
        let cursor = session.tracks[&1].mse.video_cursor;
        assert!(cursor > target, "only {cursor} packets reached the worker");
        assert!(cursor <= target + budget);
        let commands = rx.try_iter().collect::<Vec<_>>();
        assert!(commands.len() <= budget);
        assert_eq!(
            session.video_worker.as_ref().unwrap().in_flight(),
            commands.len()
        );
        let mut submitted = Vec::new();
        for command in commands {
            let VideoDecodeCommand::Decode {
                pts,
                following_references,
                picture_start,
                ..
            } = command
            else {
                panic!("early drain")
            };
            assert_eq!(picture_start, Some(position));
            assert!(following_references.len() < budget);
            assert!(following_references.is_empty() || pts < position);
            submitted.push(pts);
            for (_, reference) in following_references {
                assert!(reference < position);
                submitted.push(reference);
            }
        }
        let samples = &session.tracks[&1].mse.video_samples[..cursor];
        assert!(submitted.iter().copied().eq(samples.iter().map(|s| s.pts)));
    }

    #[test]
    fn seek_reference_batches_stop_at_reordered_output_and_backpressure() {
        let (mut session, rx) = stalled_video_worker(1);
        let mse = &mut session.tracks.get_mut(&1).expect("track").mse;
        let sample = mse.video_samples.pop().expect("packet");
        for pts in [0, 33, 165, 66, 99, 132] {
            mse.video_samples.push(BufferedSample {
                pts: Duration::from_millis(pts),
                ..sample.clone()
            });
        }
        let position = Duration::from_millis(132);
        session.pending_seek = Some(VideoSeek {
            position,
            picture_start: Some(position),
        });
        for cursor in [2, 3, 5, 6] {
            session.tick_and_state();
            assert_eq!(session.tracks[&1].mse.video_cursor, cursor);
            assert!(matches!(
                rx.try_recv(),
                Ok(VideoDecodeCommand::Decode { .. })
            ));
        }
    }

    #[test]
    fn seek_reference_batches_do_not_cross_a_rendition_change() {
        let (mut session, rx) = stalled_video_worker(2);
        // Keep the initial append from consuming the first rendition.
        session.set_current_frame(synthetic_bgra_frame(0, 1));
        let next = build_cmaf_av1_init(128, 72, &[0x81, 0x04, 0x0C, 0x00]);
        assert!(session.append_bytes(1, &next).ok);
        let mse = &mut session.tracks.get_mut(&1).expect("track").mse;
        mse.push_video_sample(pending_video_sample())
            .expect("new rendition");
        assert_eq!(mse.video_cursor, 0);
        let position = Duration::from_secs(1);
        session.pending_seek = Some(VideoSeek {
            position,
            picture_start: Some(position),
        });
        session.tick_and_state();
        assert_eq!(session.tracks[&1].mse.video_cursor, 1);
        assert_eq!(rx.try_iter().count(), 1);
    }

    #[test]
    fn seek_preroll_uses_the_available_picture_budget_without_losing_samples() {
        let budget = SESSION_MAX_DECODED_BGRA_FRAMES;
        let (mut session, rx) = stalled_video_worker(budget);
        for _ in 0..budget {
            session
                .tracks
                .get_mut(&1)
                .expect("track")
                .mse
                .push_video_sample(pending_video_sample())
                .expect("sample");
        }
        session
            .decode_ahead_worker(1, SESSION_DECODE_AHEAD_FRAMES, budget)
            .expect("play");
        assert_eq!(
            session.tracks[&1].mse.video_cursor,
            SESSION_DECODE_AHEAD_FRAMES
        );
        session
            .decode_ahead_worker(1, budget, budget)
            .expect("seek");
        assert_eq!(session.tracks[&1].mse.video_cursor, budget);
        session
            .decode_ahead_worker(1, budget, budget)
            .expect("full");
        assert_eq!(session.remaining_video_samples(), 1);
        assert_eq!(rx.try_iter().count(), budget);
    }

    #[test]
    fn seek_preroll_keeps_the_sample_when_the_worker_disconnects() {
        let (mut session, rx) = stalled_video_worker(0);
        session.decode_ahead_worker(1, 1, 1).expect("backpressure");
        assert_eq!(session.remaining_video_samples(), 1);
        drop(rx);
        assert!(matches!(
            session.decode_ahead_worker(1, 1, 1),
            Err(StreamingError::DecoderNotInitialized)
        ));
        assert_eq!(session.remaining_video_samples(), 1);
        assert!(!session.video_has_pending_work());
    }

    #[test]
    fn seek_uses_presentation_time_when_the_first_fragment_is_appended_again() {
        let mut buffer = MseSourceBuffer::new(MseBufferConfig::default()).expect("buffer");
        // Keyframes from a 30 fps stream followed by a repeat of its opening
        // fragment and a switch to 60 fps.
        for pts in [33, 4066, 8400, 13266, 33, 20150] {
            buffer
                .push_video_sample(pending_video_sample())
                .expect("sample");
            let sample = buffer.video_samples.last_mut().expect("inserted");
            sample.pts = Duration::from_millis(pts);
            sample.is_keyframe = true;
        }
        assert_eq!(
            buffer.seek_to(Duration::from_millis(14506)),
            Some(Duration::from_millis(13266))
        );
        assert_eq!(buffer.video_cursor, 3);
    }

    #[test]
    fn seek_keeps_the_covering_picture_when_a_new_rendition_only_repeats_the_keyframe() {
        let mut buffer = MseSourceBuffer::new(MseBufferConfig::default()).expect("buffer");
        for (width, height, times) in [(64, 64, &[0, 33, 66][..]), (128, 72, &[0][..])] {
            let init = build_cmaf_av1_init(width, height, &[0x81, 0x00, 0x0C, 0x00]);
            buffer.append_init_segment(&init).expect("video track");
            for &pts in times {
                buffer
                    .push_video_sample(pending_video_sample())
                    .expect("sample");
                let sample = buffer.video_samples.last_mut().expect("inserted");
                sample.pts = Duration::from_millis(pts);
                sample.is_keyframe = pts == 0;
            }
        }

        let target = Duration::from_millis(72);
        buffer.seek_to(target);
        assert_eq!(
            buffer.seek_picture_start(target),
            Some(Duration::from_millis(66))
        );
        assert_eq!(buffer.video_cursor, 0);

        // The new rendition wins when it actually contains the target.
        buffer.seek_to(Duration::ZERO);
        assert_eq!(buffer.video_cursor, 3);
    }

    #[test]
    fn seek_picture_includes_the_target_in_presentation_order() {
        let mut buffer = MseSourceBuffer::new(MseBufferConfig::default()).expect("buffer");
        for pts in [0, 66, 33] {
            buffer
                .push_video_sample(pending_video_sample())
                .expect("sample");
            buffer.video_samples.last_mut().expect("inserted").pts = Duration::from_millis(pts);
        }
        for (target, start) in [(42, 33), (66, 66)] {
            assert_eq!(
                buffer.seek_picture_start(Duration::from_millis(target)),
                Some(Duration::from_millis(start))
            );
        }
        assert_eq!(buffer.seek_picture_start(Duration::from_millis(99)), None);
    }

    #[test]
    fn opening_composition_offset_is_not_a_missing_fragment() {
        let mut buffer = MseSourceBuffer::new(MseBufferConfig::default()).expect("buffer");
        buffer
            .push_video_sample(pending_video_sample())
            .expect("sample");
        assert_eq!(
            buffer.seek_picture_start(Duration::ZERO),
            Some(Duration::from_millis(200))
        );
        buffer.clear();
        buffer.set_timestamp_offset(Duration::from_secs(2));
        buffer
            .push_video_sample(pending_video_sample())
            .expect("later run");
        assert_eq!(buffer.seek_picture_start(Duration::ZERO), None);
    }

    #[test]
    fn seek_waits_for_the_covering_picture_in_decode_order() {
        let mut session = session_with_pending_video(Codec::H264);
        // Present the later reference picture to the queue before its B-frame.
        let buffer = session.tracks.get_mut(&1).expect("video track");
        buffer.mse.video_samples[0].pts = Duration::from_millis(7567);
        session.seek_target = Duration::from_millis(7599);
        session.pending_seek = Some(VideoSeek {
            position: session.seek_target,
            picture_start: buffer.mse.seek_picture_start(session.seek_target),
        });
        session.insert_decoded_frame(synthetic_bgra_frame(7600, 20));
        session.apply_seek_frame();
        assert_eq!(session.frame_sequence, 0);
        session.insert_decoded_frame(synthetic_bgra_frame(7567, 10));
        session.apply_seek_frame();
        assert_eq!(session.current_frame.as_ref().expect("target").bgra[0], 10);
        assert_eq!(session.decoded_frames.front().expect("next").bgra[0], 20);
    }

    #[test]
    fn removing_a_pending_seek_picture_waits_for_the_replacement_timestamp() {
        let (mut session, commands) = stalled_video_worker(1);
        let previous = Duration::from_millis(200);
        let buffer = &mut session.tracks.get_mut(&1).expect("video").mse;
        buffer.video_samples[0].pts = previous;
        buffer
            .push_video_sample(pending_video_sample())
            .expect("later sample");
        buffer.video_samples[1].pts = Duration::from_millis(400);
        session.seek_target = Duration::from_millis(215);
        buffer.seek_video(session.seek_target);
        session.pending_seek = Some(VideoSeek {
            position: session.seek_target,
            picture_start: buffer.seek_picture_start(session.seek_target),
        });
        session.set_current_frame(synthetic_bgra_frame(0, 1));
        session.insert_decoded_frame(synthetic_bgra_frame(200, 2));

        session.remove_range(1, 0.4, 0.5);
        assert!(session.video_worker.is_some());
        assert_eq!(session.decoded_frames.len(), 1);
        session.remove_range(1, 0.22, 0.25);
        session.apply_seek_frame();
        assert!(session.is_seeking());
        assert_eq!(session.frame_sequence, 1);
        assert!(matches!(
            commands.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Disconnected)
        ));

        let buffer = &mut session.tracks.get_mut(&1).expect("video").mse;
        buffer
            .push_video_sample(pending_video_sample())
            .expect("replacement");
        buffer.video_samples[0].pts = Duration::from_millis(205);
        assert!(session.append_bytes(1, &[]).ok);
        session.insert_decoded_frame(synthetic_bgra_frame(205, 3));
        session.apply_seek_frame();
        assert!(!session.is_seeking());
        assert_eq!(
            session.current_frame.as_ref().expect("replacement").bgra[0],
            3
        );
        assert_eq!(session.frame_sequence, 2);
        assert!(!session.clock.is_playing());
    }

    #[test]
    fn exhausted_seek_does_not_claim_the_old_picture() {
        let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
        session.set_current_frame(synthetic_bgra_frame(0, 10));
        session.end_of_stream_signaled = true;
        session.pending_seek = Some(VideoSeek {
            position: Duration::from_secs(1),
            picture_start: None,
        });
        session.apply_seek_frame();
        assert!(!session.is_seeking());
        assert_ne!(session.error_message, "");
        assert_eq!(session.frame_sequence, 1);
    }

    #[test]
    fn seek_preroll_is_not_presented() {
        let mut session = session_with_pending_video(Codec::Av1);
        session.insert_decoded_frame(synthetic_bgra_frame(0, 10));
        let snap0 = session.tick_and_state();
        assert_eq!(snap0.frame_sequence, 1);
        session.play();

        // Seeking to 12s while only a 10s frame is buffered keeps the
        // pre-roll picture up but unpresented: the snapshot reports the
        // pending target, not a stale timestamp.
        session.set_duration(60.0);
        session.seek(12.0);
        assert!(session.pending_seek.is_some());
        assert_eq!(session.seek_target, Duration::from_secs(12));
        // The undecoded sample stays queued while the target is missing.
        assert_eq!(session.remaining_video_samples(), 1);
        session.insert_decoded_frame(synthetic_bgra_frame(10_000, 20));
        session.apply_seek_frame();
        assert_eq!(session.frame_sequence, 1, "pre-roll frame must not present");
        assert_eq!(
            session.current_frame.as_ref().expect("current frame").bgra[0],
            10
        );
        assert!(session.pending_seek.is_some());
        let snap = session.present_at(None, Instant::now());
        assert_eq!(snap.current_time_s, 12.0);

        // A partial MSE buffer can hold zero readable samples mid-gap while
        // more segments are still coming: without signaled EOS the seek must
        // not settle for pre-roll just because nothing is left to decode.
        let _ = session
            .tracks
            .get_mut(&1)
            .expect("track 1 present")
            .mse
            .next_video_sample();
        assert_eq!(
            session
                .tracks
                .get(&1)
                .expect("track 1 present")
                .mse
                .remaining_video_samples(),
            0
        );
        session.apply_seek_frame();
        assert_eq!(session.frame_sequence, 1, "MSE gap still holds pre-roll");
        assert!(session.pending_seek.is_some());

        // Once frames straddling the target arrive, the seek resolves on the
        // last frame at-or-before 12s and playback continues.
        session.insert_decoded_frame(synthetic_bgra_frame(11_966, 30));
        session.insert_decoded_frame(synthetic_bgra_frame(12_000, 40));
        session.insert_decoded_frame(synthetic_bgra_frame(12_033, 50));
        session.apply_seek_frame();
        let frame = session.current_frame.as_ref().expect("presented frame");
        assert_eq!(frame.pts, Duration::from_secs(12));
        assert_eq!(frame.bgra[0], 40);
        assert!(session.pending_seek.is_none());
        assert!(session.clock.is_playing());

        // A seek issued while paused resolves without restarting output.
        session.pause();
        session.seek(12.0);
        assert!(session.pending_seek.is_some());
        assert_eq!(session.seek_target, Duration::from_secs(12));
        session.insert_decoded_frame(synthetic_bgra_frame(12_000, 60));
        session.apply_seek_frame();
        assert!(session.pending_seek.is_none());
        assert!(!session.clock.is_playing(), "paused seek stays paused");
    }

    #[test]
    fn audio_buffering_waits_only_while_starved_for_a_picture() {
        let mut session = session_with_pending_video(Codec::Av1);
        let audio_pts = Duration::from_millis(33);
        // No picture yet: hold audio for a picture. MSE track metadata can
        // precede the first video segment, so this is not exhaustion.
        assert!(
            session.waiting_for_picture(audio_pts, true),
            "MSE metadata can precede the first video segment"
        );

        session.set_current_frame(synthetic_bgra_frame(0, 10));
        // 33ms behind the picture stays under the resync threshold.
        assert!(!session.waiting_for_picture(audio_pts, false));
        // 100ms behind an exhausted decode queue exceeds the 50ms threshold.
        assert!(session.waiting_for_picture(Duration::from_millis(100), false));

        // A newer frame already decoded means the picture is not starved.
        session.insert_decoded_frame(synthetic_bgra_frame(200, 20));
        assert!(!session.waiting_for_picture(Duration::from_millis(100), false));
        let _ = session.decoded_frames.pop_front();

        // An MSE append gap with no buffered samples is not EOS. The session
        // keeps holding for the next picture instead of draining on clock.
        assert!(session.waiting_for_picture(Duration::from_millis(100), true));
        // Video truly exhausted at signaled EOS drains on the clock.
        session.end_of_stream_signaled = true;
        assert!(!session.waiting_for_picture(Duration::from_millis(100), true));

        // Audio-only sessions have no picture to wait on.
        let audio_only = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
        assert!(!audio_only.waiting_for_picture(Duration::from_secs(30), false));
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        clippy::suboptimal_flops
    )]
    fn reference_float_yuv_to_bgra(
        luma: f32,
        chroma_u: f32,
        chroma_v: f32,
        matrix: MatrixCoefficients,
        full_range: bool,
        bits: u8,
    ) -> [u8; 4] {
        let (kr, kb): (f32, f32) = match matrix {
            MatrixCoefficients::Bt601 => (0.299, 0.114),
            MatrixCoefficients::Bt709 => (0.2126, 0.0722),
            MatrixCoefficients::Bt2020NonConstantLuminance
            | MatrixCoefficients::Bt2020ConstantLuminance => (0.2627, 0.0593),
        };
        let kg = 1.0 - kr - kb;
        let (yn, un, vn) = match (bits, full_range) {
            (8, true) => (
                luma / 255.0,
                (chroma_u - 128.0) / 255.0,
                (chroma_v - 128.0) / 255.0,
            ),
            (8, false) => (
                (luma - 16.0) / 219.0,
                (chroma_u - 128.0) / 224.0,
                (chroma_v - 128.0) / 224.0,
            ),
            (_, true) => (
                luma / 1023.0,
                (chroma_u - 512.0) / 1023.0,
                (chroma_v - 512.0) / 1023.0,
            ),
            (_, false) => (
                (luma - 64.0) / 876.0,
                (chroma_u - 512.0) / 896.0,
                (chroma_v - 512.0) / 896.0,
            ),
        };
        let red = (yn + 2.0 * (1.0 - kr) * vn).clamp(0.0, 1.0);
        let blue = (yn + 2.0 * (1.0 - kb) * un).clamp(0.0, 1.0);
        let green = ((yn - kr * red - kb * blue) / kg).clamp(0.0, 1.0);
        [
            (blue * 255.0).round() as u8,
            (green * 255.0).round() as u8,
            (red * 255.0).round() as u8,
            255,
        ]
    }

    #[test]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    fn fast_fixed_point_yuv_to_bgra_matches_float_reference_nv12_and_p010() {
        // Odd dimensions exercise both the 2x2 inner fast path and odd-column /
        // odd-row boundary handling.
        let width: u32 = 17;
        let height: u32 = 11;
        let w = width as usize;
        let h = height as usize;
        let uv_w = w.div_ceil(2);
        let uv_h = h.div_ceil(2);

        let matrices = [
            MatrixCoefficients::Bt601,
            MatrixCoefficients::Bt709,
            MatrixCoefficients::Bt2020NonConstantLuminance,
        ];

        for matrix in matrices {
            let (kr, kb): (f32, f32) = match matrix {
                MatrixCoefficients::Bt601 => (0.299, 0.114),
                MatrixCoefficients::Bt709 => (0.2126, 0.0722),
                MatrixCoefficients::Bt2020NonConstantLuminance
                | MatrixCoefficients::Bt2020ConstantLuminance => (0.2627, 0.0593),
            };
            let kg = 1.0 - kr - kb;

            for full_range in [false, true] {
                // Build valid in-gamut NV12 and P010 test planes from varied RGB colors.
                let mut nv12 = vec![0_u8; w * h + uv_w * 2 * uv_h];
                let mut p010 = vec![0_u8; w * 2 * h + uv_w * 4 * uv_h];

                for row in 0..h {
                    for col in 0..w {
                        // Vary color per 2x2 chroma cell so chroma matches all 4 pixels.
                        let cell_r = u8::try_from(((row / 2) * 43 + (col / 2) * 29) % 256)
                            .expect("mod 256 fits in u8");
                        let cell_g = u8::try_from(((row / 2) * 61 + (col / 2) * 19 + 40) % 256)
                            .expect("mod 256 fits in u8");
                        let cell_b = u8::try_from(((row / 2) * 37 + (col / 2) * 53 + 90) % 256)
                            .expect("mod 256 fits in u8");
                        let rn = f32::from(cell_r) / 255.0;
                        let gn = f32::from(cell_g) / 255.0;
                        let bn = f32::from(cell_b) / 255.0;
                        let yn = kr * rn + kg * gn + kb * bn;
                        let cb = (bn - yn) / (2.0 * (1.0 - kb));
                        let cr = (rn - yn) / (2.0 * (1.0 - kr));

                        let (y8, u8v, v8v) = if full_range {
                            (
                                (yn * 255.0).round().clamp(0.0, 255.0) as u8,
                                (cb * 255.0 + 128.0).round().clamp(0.0, 255.0) as u8,
                                (cr * 255.0 + 128.0).round().clamp(0.0, 255.0) as u8,
                            )
                        } else {
                            (
                                (yn * 219.0 + 16.0).round().clamp(16.0, 235.0) as u8,
                                (cb * 224.0 + 128.0).round().clamp(16.0, 240.0) as u8,
                                (cr * 224.0 + 128.0).round().clamp(16.0, 240.0) as u8,
                            )
                        };
                        nv12[row * w + col] = y8;
                        let uv8_off = w * h + ((row / 2) * uv_w + (col / 2)) * 2;
                        nv12[uv8_off] = u8v;
                        nv12[uv8_off + 1] = v8v;

                        let (y10, u10, v10) = if full_range {
                            (
                                (yn * 1023.0).round().clamp(0.0, 1023.0) as u16,
                                (cb * 1023.0 + 512.0).round().clamp(0.0, 1023.0) as u16,
                                (cr * 1023.0 + 512.0).round().clamp(0.0, 1023.0) as u16,
                            )
                        } else {
                            (
                                (yn * 876.0 + 64.0).round().clamp(64.0, 940.0) as u16,
                                (cb * 896.0 + 512.0).round().clamp(64.0, 960.0) as u16,
                                (cr * 896.0 + 512.0).round().clamp(64.0, 960.0) as u16,
                            )
                        };
                        let y10_off = (row * w + col) * 2;
                        p010[y10_off..y10_off + 2].copy_from_slice(&(y10 << 6).to_le_bytes());
                        let uv10_off = w * 2 * h + ((row / 2) * uv_w + (col / 2)) * 4;
                        p010[uv10_off..uv10_off + 2].copy_from_slice(&(u10 << 6).to_le_bytes());
                        p010[uv10_off + 2..uv10_off + 4].copy_from_slice(&(v10 << 6).to_le_bytes());
                    }
                }

                let nv12_bgra = convert_biplanar_to_bgra(
                    &nv12,
                    width,
                    height,
                    DecodedPixelLayout::Nv12,
                    w,
                    matrix,
                    full_range,
                );
                let p010_bgra = convert_biplanar_to_bgra(
                    &p010,
                    width,
                    height,
                    DecodedPixelLayout::P010,
                    w * 2,
                    matrix,
                    full_range,
                );

                for row in 0..h {
                    for col in 0..w {
                        let px = (row * w + col) * 4;
                        let uv8_off = w * h + ((row / 2) * uv_w + (col / 2)) * 2;
                        let ref8 = reference_float_yuv_to_bgra(
                            f32::from(nv12[row * w + col]),
                            f32::from(nv12[uv8_off]),
                            f32::from(nv12[uv8_off + 1]),
                            matrix,
                            full_range,
                            8,
                        );
                        for ch in 0..4 {
                            let diff = nv12_bgra[px + ch].abs_diff(ref8[ch]);
                            assert!(
                                diff <= 1,
                                "NV12 mismatch ({matrix:?}, full={full_range}) at ({col},{row}) ch={ch}: got {}, ref {}",
                                nv12_bgra[px + ch],
                                ref8[ch]
                            );
                        }

                        let y10_off = (row * w + col) * 2;
                        let uv10_off = w * 2 * h + ((row / 2) * uv_w + (col / 2)) * 4;
                        let ref10 = reference_float_yuv_to_bgra(
                            f32::from(u16::from_le_bytes([p010[y10_off], p010[y10_off + 1]]) >> 6),
                            f32::from(
                                u16::from_le_bytes([p010[uv10_off], p010[uv10_off + 1]]) >> 6,
                            ),
                            f32::from(
                                u16::from_le_bytes([p010[uv10_off + 2], p010[uv10_off + 3]]) >> 6,
                            ),
                            matrix,
                            full_range,
                            10,
                        );
                        for ch in 0..4 {
                            let diff = p010_bgra[px + ch].abs_diff(ref10[ch]);
                            assert!(
                                diff <= 1,
                                "P010 mismatch ({matrix:?}, full={full_range}) at ({col},{row}) ch={ch}: got {}, ref {}",
                                p010_bgra[px + ch],
                                ref10[ch]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn take_frame_for_upload_moves_pixels_once_and_preserves_session_metadata() {
        let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
        session.video_track_key = Some(1);
        session.set_current_frame(synthetic_bgra_frame(0, 77));
        assert_eq!(session.frame_sequence, 1);

        let taken = session
            .take_frame_for_upload(0)
            .expect("first upload moves BGRA pixels");
        assert_eq!(taken.0, 1);
        assert_eq!(taken.1, 2);
        assert_eq!(taken.2, 2);
        assert_eq!(taken.3.len(), 16);
        assert_eq!(taken.3[0], 77);

        // Same sequence is not re-uploaded and metadata stays intact.
        assert!(session.take_frame_for_upload(1).is_none());
        assert!(session.take_frame_for_upload(0).is_none());
        assert!(session.current_frame.is_some());
        assert!(session.computed_ready_state() >= READY_STATE_HAVE_CURRENT_DATA);

        // Advancing to a new frame makes it uploadable again.
        session.set_current_frame(synthetic_bgra_frame(33, 99));
        let taken2 = session
            .take_frame_for_upload(1)
            .expect("second frame moves cleanly");
        assert_eq!(taken2.0, 2);
        assert_eq!(taken2.3[0], 99);
    }

    #[test]
    fn background_video_decode_worker_spawns_and_joins_cleanly() {
        let mut session = MediaPlayerSession::new();
        assert_eq!(session.clock.mode(), ClockMode::MonotonicWallClock);
        assert!(session.video_worker.is_none());

        let init_a = build_cmaf_av1_init(64, 64, &[0x81, 0x00, 0x0C, 0x00]);
        let out_a = session.append_bytes(1, &init_a);
        assert!(out_a.ok, "init A failed: {}", out_a.error_message);
        assert!(
            session.video_worker.is_some(),
            "real-time session must offload video decode to background thread"
        );
        assert!(session.video_decoder.is_none());
        assert_eq!(session.video_decoder_open_count, 1);

        // Switching decoder config cleanly joins the old worker and spawns a new one.
        let init_b = build_cmaf_av1_init(128, 72, &[0x81, 0x04, 0x0C, 0x00]);
        let out_b = session.append_bytes(1, &init_b);
        assert!(out_b.ok, "init B failed: {}", out_b.error_message);
        assert!(session.video_worker.is_some());
        assert_eq!(session.video_decoder_open_count, 2);

        // Seek and end_of_stream must remain non-blocking and leave worker healthy.
        session.seek(0.0);
        assert!(session.video_worker.is_some());
        session.end_of_stream();
        let _ = session.tick_and_state();

        // Reset and Drop must join cleanly without deadlocking.
        session.reset();
        assert!(session.video_worker.is_none());
        drop(session);
    }
}
