//! Process-1 `WaterKit` media broker for dual-process `MonelWebCore` video/audio playback.
//!
//! Owns [`MediaPlayerSession`] instances (wrapping `waterkit-codec` hardware-only
//! H.264/H.265 + software AV1 and `waterkit-audio` AAC streaming output) on a
//! dedicated OS worker thread completely inside Process 1 so:
//! - Sandboxed Process 2 (`MonelWebCore`) never touches `CoreMedia`,
//!   `VideoToolbox`, or `AudioHAL` inside `heel::Sandbox`.
//! - Video/audio decoding and MP4/CMAF demuxing never block the async Tokio
//!   executor or IPC dispatch loop.
//! - Decoded video frames are uploaded directly into Process 1's Cherenkov image
//!   cache under deterministic IDs (`VIDEO_IMAGE_ID_BASE | player_id`), eliminating
//!   video pixel round-trips over IPC.

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::mpsc as std_mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use monel_gpu_process::streaming::{
    MediaPlayerSession, MediaSessionSnapshot, TimeRange, probe_media_type_support,
};
use monel_ipc::{HostToEngine, MAX_ERROR_BYTES, MediaControlAction};
use tokio::sync::mpsc as tokio_mpsc;

/// Reserved high-bit namespace for Process-1 video frame images uploaded directly
/// into Cherenkov's image table (never collides with Process-2 image IDs).
pub const VIDEO_IMAGE_ID_BASE: u64 = 0x8000_0000_0000_0000;

/// Minimum interval between time-only `MediaStateUpdate` messages (milliseconds).
const TIME_UPDATE_THROTTLE_MS: u64 = 250;

/// Tick cadence on the dedicated media decode/presentation thread when players exist.
const MEDIA_TICK_INTERVAL: Duration = Duration::from_millis(8);

/// Maximum BGRA byte size allowed for a single uploaded video frame (64 MiB, covering 4K+).
const MAX_VIDEO_FRAME_UPLOAD_BYTES: usize = 64 * 1024 * 1024;

/// Maximum buffered ranges forwarded per IPC update.
const MAX_IPC_BUFFERED_RANGES: usize = 64;

/// Platform media codec capabilities probed once in Process 1.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaCapabilities {
    /// Hardware H.264 decode support (`VideoToolbox` / `MediaFoundation` / `MediaCodec`).
    pub h264_hw: bool,
    /// Hardware H.265 decode support (`VideoToolbox` / `MediaFoundation` / `MediaCodec`).
    pub h265_hw: bool,
    /// AV1 decode support (`waterkit-codec` desktop software / hardware).
    pub av1: bool,
    /// AAC audio decode and playback support (`waterkit-audio`).
    pub aac: bool,
}

impl MediaCapabilities {
    /// Probes real `WaterKit` codec capabilities for the current host platform.
    pub fn probe() -> Self {
        Self {
            h264_hw: probe_media_type_support("video/mp4", "avc1.64001f") > 0,
            h265_hw: probe_media_type_support("video/mp4", "hvc1.1.6.L93.B0") > 0,
            av1: probe_media_type_support("video/mp4", "av01.0.04M.08") > 0,
            aac: probe_media_type_support("audio/mp4", "mp4a.40.2") > 0,
        }
    }

    /// Converts these capabilities into the wire `HostToEngine::MediaCapabilities` message.
    pub const fn into_ipc(self) -> HostToEngine {
        HostToEngine::MediaCapabilities {
            h264_hw: self.h264_hw,
            h265_hw: self.h265_hw,
            av1: self.av1,
            aac: self.aac,
        }
    }
}

/// Decoded video frame ready to register directly into Process 1's Cherenkov image cache.
#[derive(Debug, Clone)]
pub struct MediaFrameUpload {
    /// Deterministic Cherenkov image ID (`VIDEO_IMAGE_ID_BASE | player_id`).
    pub image_id: u64,
    /// Video frame width in pixels.
    pub width: u32,
    /// Video frame height in pixels.
    pub height: u32,
    /// Tightly packed opaque `BGRA8` pixels (`width * height * 4` bytes).
    pub bgra: Vec<u8>,
}

/// Event delivered asynchronously from the dedicated media thread back to `HostActor`.
#[derive(Debug)]
pub enum MediaBrokerEvent {
    /// One or more decoded frames and/or IPC replies ready for immediate submission.
    Output(MediaBrokerOutput),
    /// One or more previously uploaded video image IDs should be unregistered from Cherenkov.
    UnregisterImages(Vec<u64>),
}

/// Batch of GPU frame uploads and IPC notifications emitted by a broker operation or tick.
#[derive(Debug, Default)]
pub struct MediaBrokerOutput {
    /// Decoded BGRA video frames that changed since the previous upload.
    pub frame_uploads: Vec<MediaFrameUpload>,
    /// IPC messages to deliver back to Process 2.
    pub messages: Vec<HostToEngine>,
}

impl MediaBrokerOutput {
    /// Returns `true` when there are neither frames to upload nor IPC messages to send.
    pub const fn is_empty(&self) -> bool {
        self.frame_uploads.is_empty() && self.messages.is_empty()
    }
}

/// Deterministic Cherenkov image ID for `player_id`.
pub const fn video_image_id_for_player(player_id: u64) -> u64 {
    VIDEO_IMAGE_ID_BASE | (player_id & 0x7FFF_FFFF_FFFF_FFFF)
}

enum MediaWorkerCommand {
    CreatePlayer {
        player_id: u64,
        page_id: u64,
    },
    DestroyPlayer {
        player_id: u64,
    },
    AppendBytes {
        player_id: u64,
        track_id: u32,
        request_id: u64,
        data: Vec<u8>,
    },
    SetTimestampOffset {
        player_id: u64,
        track_id: u32,
        offset_s: f64,
    },
    SetDuration {
        player_id: u64,
        duration_s: f64,
    },
    RemoveRange {
        player_id: u64,
        track_id: u32,
        start_s: f64,
        end_s: f64,
    },
    AbortBuffer {
        player_id: u64,
        track_id: u32,
    },
    EndOfStream {
        player_id: u64,
    },
    Control {
        player_id: u64,
        action: MediaControlAction,
    },
    RevokeAll,
    Shutdown,
}

/// Non-blocking `Send + Sync` handle to the dedicated Process-1 `WaterKit` media thread.
pub struct MediaBroker {
    cmd_tx: std_mpsc::Sender<MediaWorkerCommand>,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for MediaBroker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MediaBroker")
            .field("running", &self.worker.is_some())
            .finish_non_exhaustive()
    }
}

impl Drop for MediaBroker {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(MediaWorkerCommand::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl MediaBroker {
    /// Spawns the dedicated media decode/playback worker thread and returns its handle
    /// plus the async event receiver consumed by `HostActor`.
    pub fn spawn() -> (Self, tokio_mpsc::UnboundedReceiver<MediaBrokerEvent>) {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<MediaWorkerCommand>();
        let (event_tx, event_rx) = tokio_mpsc::unbounded_channel::<MediaBrokerEvent>();
        let worker = std::thread::Builder::new()
            .name("monel-media-broker".to_owned())
            .spawn(move || run_media_worker(&cmd_rx, &event_tx))
            .ok();
        (Self { cmd_tx, worker }, event_rx)
    }

    /// Creates a new player bound to `page_id`.
    pub fn create_player(&self, player_id: u64, page_id: u64) {
        let _ = self
            .cmd_tx
            .send(MediaWorkerCommand::CreatePlayer { player_id, page_id });
    }

    /// Destroys `player_id` and schedules cleanup of its uploaded video frame image.
    pub fn destroy_player(&self, player_id: u64) {
        let _ = self
            .cmd_tx
            .send(MediaWorkerCommand::DestroyPlayer { player_id });
    }

    /// Appends raw MP4/CMAF bytes to `track_id`.
    pub fn append_bytes(&self, player_id: u64, track_id: u32, request_id: u64, data: Vec<u8>) {
        let _ = self.cmd_tx.send(MediaWorkerCommand::AppendBytes {
            player_id,
            track_id,
            request_id,
            data,
        });
    }

    /// Applies `SourceBuffer.timestampOffset`.
    pub fn set_timestamp_offset(&self, player_id: u64, track_id: u32, offset_s: f64) {
        let _ = self.cmd_tx.send(MediaWorkerCommand::SetTimestampOffset {
            player_id,
            track_id,
            offset_s,
        });
    }

    /// Applies `MediaSource.duration`.
    pub fn set_duration(&self, player_id: u64, duration_s: f64) {
        let _ = self.cmd_tx.send(MediaWorkerCommand::SetDuration {
            player_id,
            duration_s,
        });
    }

    /// Removes coded frames in `[start_s, end_s)` from `track_id`.
    pub fn remove_range(&self, player_id: u64, track_id: u32, start_s: f64, end_s: f64) {
        let _ = self.cmd_tx.send(MediaWorkerCommand::RemoveRange {
            player_id,
            track_id,
            start_s,
            end_s,
        });
    }

    /// Aborts any partial MSE segment append on `track_id`.
    pub fn abort_buffer(&self, player_id: u64, track_id: u32) {
        let _ = self.cmd_tx.send(MediaWorkerCommand::AbortBuffer {
            player_id,
            track_id,
        });
    }

    /// Signals end-of-stream on `player_id`.
    pub fn end_of_stream(&self, player_id: u64) {
        let _ = self
            .cmd_tx
            .send(MediaWorkerCommand::EndOfStream { player_id });
    }

    /// Dispatches a playback control action.
    pub fn control(&self, player_id: u64, action: MediaControlAction) {
        let _ = self
            .cmd_tx
            .send(MediaWorkerCommand::Control { player_id, action });
    }

    /// Destroys all players across all pages (e.g. engine crash or restart).
    pub fn revoke_all(&self) {
        let _ = self.cmd_tx.send(MediaWorkerCommand::RevokeAll);
    }
}

#[allow(clippy::struct_excessive_bools)]
struct TrackedPlayer {
    _page_id: u64,
    session: MediaPlayerSession,
    pending_seek: Option<NonZeroU64>,
    last_uploaded_frame_seq: u64,
    last_reported_video_image_id: u64,
    last_reported_ready_state: u8,
    last_reported_paused: bool,
    last_reported_ended: bool,
    last_reported_width: u32,
    last_reported_height: u32,
    last_reported_has_video: bool,
    last_reported_has_audio: bool,
    last_reported_duration_ms: i64,
    last_reported_time_ms: i64,
    last_reported_error_message: String,
    last_update_sent_at: Instant,
    has_sent_initial_update: bool,
}

impl TrackedPlayer {
    fn new(page_id: u64) -> Self {
        Self::with_session(page_id, MediaPlayerSession::new())
    }

    fn with_session(page_id: u64, session: MediaPlayerSession) -> Self {
        Self {
            _page_id: page_id,
            session,
            pending_seek: None,
            last_uploaded_frame_seq: 0,
            last_reported_video_image_id: 0,
            last_reported_ready_state: 0,
            last_reported_paused: true,
            last_reported_ended: false,
            last_reported_width: 0,
            last_reported_height: 0,
            last_reported_has_video: false,
            last_reported_has_audio: false,
            last_reported_duration_ms: -1,
            last_reported_time_ms: -1,
            last_reported_error_message: String::new(),
            last_update_sent_at: Instant::now()
                .checked_sub(Duration::from_secs(1))
                .unwrap_or_else(Instant::now),
            has_sent_initial_update: false,
        }
    }

    fn take_completed_seek(&mut self, snap: &mut MediaSessionSnapshot, previous_frame: u64) -> u64 {
        // HostActor registers this batch's frames before sending its state messages.
        // A video seek must never acknowledge the image left by the previous seek.
        if self.pending_seek.is_some()
            && (!self.session.is_seeking() || !snap.error_message.is_empty())
        {
            if snap.error_message.is_empty()
                && snap.has_video
                && (previous_frame == self.last_uploaded_frame_seq
                    || self.last_uploaded_frame_seq != snap.frame_sequence)
            {
                snap.error_message = "Cannot upload the requested video frame".into();
            }
            self.pending_seek.take().map_or(0, NonZeroU64::get)
        } else {
            0
        }
    }

    fn should_report_time(&self, time_ms: i64, previous_frame: u64) -> bool {
        // WebCore reads currentTime from the last snapshot. The clock can
        // start while the first picture is still on screen. Report that
        // transition once, then follow the cadence of uploaded pictures.
        let started = self.last_reported_video_image_id != 0
            && !self.last_reported_paused
            && self.last_reported_time_ms == 0
            && time_ms > 0;
        let video_progress = self.pending_seek.is_none()
            && (started || self.last_uploaded_frame_seq != previous_frame);
        time_ms != self.last_reported_time_ms
            && (video_progress
                || self.last_update_sent_at.elapsed()
                    >= Duration::from_millis(TIME_UPDATE_THROTTLE_MS))
    }

    fn tick_and_collect(&mut self, player_id: u64, force_emit: bool, out: &mut MediaBrokerOutput) {
        let mut snap = self.session.tick_and_state();
        let previous_frame = self.last_uploaded_frame_seq;
        let video_image_id =
            if snap.has_video && snap.width > 0 && snap.height > 0 && snap.frame_sequence > 0 {
                let image_id = video_image_id_for_player(player_id);
                if snap.frame_sequence != self.last_uploaded_frame_seq
                    && let Some((seq, width, height, bgra)) = self
                        .session
                        .take_frame_for_upload(self.last_uploaded_frame_seq)
                {
                    let expected = (width as usize)
                        .saturating_mul(height as usize)
                        .saturating_mul(4);
                    if expected > 0
                        && expected <= MAX_VIDEO_FRAME_UPLOAD_BYTES
                        && bgra.len() == expected
                    {
                        self.last_uploaded_frame_seq = seq;
                        out.frame_uploads.push(MediaFrameUpload {
                            image_id,
                            width,
                            height,
                            bgra,
                        });
                    }
                }
                if self.last_uploaded_frame_seq > 0 {
                    image_id
                } else {
                    0
                }
            } else {
                0
            };

        let completed_seek_id = self.take_completed_seek(&mut snap, previous_frame);
        let time_ms = finite_ms(snap.current_time_s);
        let duration_ms = finite_ms(snap.duration_s);
        let structural_change = !self.has_sent_initial_update
            || video_image_id != self.last_reported_video_image_id
            || snap.ready_state != self.last_reported_ready_state
            || snap.paused != self.last_reported_paused
            || snap.ended != self.last_reported_ended
            || snap.width != self.last_reported_width
            || snap.height != self.last_reported_height
            || snap.has_video != self.last_reported_has_video
            || snap.has_audio != self.last_reported_has_audio
            || duration_ms != self.last_reported_duration_ms
            || snap.error_message != self.last_reported_error_message;

        let time_changed = self.should_report_time(time_ms, previous_frame);

        if force_emit || completed_seek_id != 0 || structural_change || time_changed {
            self.has_sent_initial_update = true;
            self.last_reported_video_image_id = video_image_id;
            self.last_reported_ready_state = snap.ready_state;
            self.last_reported_paused = snap.paused;
            self.last_reported_ended = snap.ended;
            self.last_reported_width = snap.width;
            self.last_reported_height = snap.height;
            self.last_reported_has_video = snap.has_video;
            self.last_reported_has_audio = snap.has_audio;
            self.last_reported_duration_ms = duration_ms;
            self.last_reported_time_ms = time_ms;
            self.last_reported_error_message
                .clone_from(&snap.error_message);
            self.last_update_sent_at = Instant::now();

            let buffered = collect_time_ranges(&self.session.buffered_ranges());
            out.messages.push(HostToEngine::MediaStateUpdate {
                player_id,
                current_time_s: sanitize_non_negative_f64(snap.current_time_s),
                duration_s: sanitize_duration_f64(snap.duration_s),
                width: snap.width,
                height: snap.height,
                ready_state: snap.ready_state.min(4),
                paused: snap.paused,
                ended: snap.ended,
                has_video: snap.has_video,
                has_audio: snap.has_audio,
                completed_seek_id,
                frame_sequence: snap.frame_sequence,
                video_image_id,
                buffered,
                error_message: clamp_error(&snap.error_message),
            });
        }
    }
}

fn run_media_worker(
    cmd_rx: &std_mpsc::Receiver<MediaWorkerCommand>,
    event_tx: &tokio_mpsc::UnboundedSender<MediaBrokerEvent>,
) {
    let mut players: BTreeMap<u64, TrackedPlayer> = BTreeMap::new();

    loop {
        let next_cmd = if players.is_empty() {
            match cmd_rx.recv() {
                Ok(cmd) => Some(cmd),
                Err(_) => break,
            }
        } else {
            match cmd_rx.recv_timeout(MEDIA_TICK_INTERVAL) {
                Ok(cmd) => Some(cmd),
                Err(std_mpsc::RecvTimeoutError::Timeout) => None,
                Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
            }
        };

        if let Some(cmd) = next_cmd {
            if !handle_worker_command(cmd, &mut players, event_tx) {
                break;
            }
            while let Ok(queued) = cmd_rx.try_recv() {
                if !handle_worker_command(queued, &mut players, event_tx) {
                    return;
                }
            }
        }

        if !players.is_empty() {
            let mut out = MediaBrokerOutput::default();
            for (&player_id, player) in &mut players {
                player.tick_and_collect(player_id, false, &mut out);
            }
            if !out.is_empty() {
                let _ = event_tx.send(MediaBrokerEvent::Output(out));
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn handle_worker_command(
    cmd: MediaWorkerCommand,
    players: &mut BTreeMap<u64, TrackedPlayer>,
    event_tx: &tokio_mpsc::UnboundedSender<MediaBrokerEvent>,
) -> bool {
    let mut out = MediaBrokerOutput::default();
    match cmd {
        MediaWorkerCommand::Shutdown => {
            players.clear();
            return false;
        }
        MediaWorkerCommand::CreatePlayer { player_id, page_id } => {
            players.insert(player_id, TrackedPlayer::new(page_id));
        }
        MediaWorkerCommand::DestroyPlayer { player_id } => {
            if let Some(player) = players.remove(&player_id)
                && player.last_uploaded_frame_seq > 0
            {
                let _ = event_tx.send(MediaBrokerEvent::UnregisterImages(vec![
                    video_image_id_for_player(player_id),
                ]));
            }
        }
        MediaWorkerCommand::RevokeAll => {
            let mut revoked = Vec::new();
            for (id, player) in std::mem::take(players) {
                if player.last_uploaded_frame_seq > 0 {
                    revoked.push(video_image_id_for_player(id));
                }
            }
            if !revoked.is_empty() {
                let _ = event_tx.send(MediaBrokerEvent::UnregisterImages(revoked));
            }
        }
        MediaWorkerCommand::AppendBytes {
            player_id,
            track_id,
            request_id,
            data,
        } => {
            let Some(player) = players.get_mut(&player_id) else {
                if request_id > 0 {
                    out.messages.push(HostToEngine::MediaAppendAck {
                        player_id,
                        track_id,
                        request_id,
                        ok: false,
                        quota_exceeded: false,
                        initialized: false,
                        has_video: false,
                        has_audio: false,
                        width: 0,
                        height: 0,
                        duration_s: 0.0,
                        ready_state: 0,
                        buffered: Vec::new(),
                        error_message: "unknown media player_id".to_owned(),
                    });
                }
                if !out.is_empty() {
                    let _ = event_tx.send(MediaBrokerEvent::Output(out));
                }
                return true;
            };
            let result = player.session.append_bytes(track_id, &data);
            if request_id > 0 {
                let track_buffered =
                    collect_time_ranges(&player.session.buffered_ranges_for_track(track_id));
                out.messages.push(HostToEngine::MediaAppendAck {
                    player_id,
                    track_id,
                    request_id,
                    ok: result.ok,
                    quota_exceeded: result.quota_exceeded,
                    initialized: result.initialized,
                    has_video: result.has_video,
                    has_audio: result.has_audio,
                    width: result.width,
                    height: result.height,
                    duration_s: sanitize_duration_f64(result.duration_s),
                    ready_state: result.ready_state.min(4),
                    buffered: track_buffered,
                    error_message: clamp_error(&result.error_message),
                });
            }
            player.tick_and_collect(player_id, false, &mut out);
        }
        MediaWorkerCommand::SetTimestampOffset {
            player_id,
            track_id,
            offset_s,
        } => {
            if let Some(player) = players.get_mut(&player_id) {
                player.session.set_timestamp_offset(track_id, offset_s);
            }
        }
        MediaWorkerCommand::SetDuration {
            player_id,
            duration_s,
        } => {
            if let Some(player) = players.get_mut(&player_id) {
                player.session.set_duration(duration_s);
                player.tick_and_collect(player_id, false, &mut out);
            }
        }
        MediaWorkerCommand::RemoveRange {
            player_id,
            track_id,
            start_s,
            end_s,
        } => {
            if let Some(player) = players.get_mut(&player_id) {
                player.session.remove_range(track_id, start_s, end_s);
                player.tick_and_collect(player_id, true, &mut out);
            }
        }
        MediaWorkerCommand::AbortBuffer {
            player_id,
            track_id,
        } => {
            if let Some(player) = players.get_mut(&player_id) {
                player.session.abort_buffer(track_id);
            }
        }
        MediaWorkerCommand::EndOfStream { player_id } => {
            if let Some(player) = players.get_mut(&player_id) {
                player.session.end_of_stream();
                player.tick_and_collect(player_id, true, &mut out);
            }
        }
        MediaWorkerCommand::Control { player_id, action } => {
            if let Some(player) = players.get_mut(&player_id) {
                let mut force_emit = false;
                match action {
                    MediaControlAction::Play => {
                        player.session.play();
                        force_emit = true;
                    }
                    MediaControlAction::Pause => {
                        player.session.pause();
                        force_emit = true;
                    }
                    MediaControlAction::Reset => {
                        player.pending_seek = None;
                        player.session.reset();
                        player.last_uploaded_frame_seq = 0;
                        player.last_reported_video_image_id = 0;
                        force_emit = true;
                    }
                    MediaControlAction::Seek {
                        request_id,
                        seconds,
                    } => {
                        player.pending_seek = Some(request_id);
                        player.session.seek(seconds);
                        force_emit = true;
                    }
                    MediaControlAction::SetRate { rate } => {
                        player.session.set_rate(rate);
                    }
                    MediaControlAction::SetVolume { volume } => {
                        player.session.set_volume(volume);
                    }
                    MediaControlAction::SetMuted { muted } => {
                        player.session.set_muted(muted);
                    }
                }
                player.tick_and_collect(player_id, force_emit, &mut out);
            }
        }
    }

    if !out.is_empty() {
        let _ = event_tx.send(MediaBrokerEvent::Output(out));
    }
    true
}

fn collect_time_ranges(ranges: &[TimeRange]) -> Vec<(f64, f64)> {
    ranges
        .iter()
        .take(MAX_IPC_BUFFERED_RANGES)
        .filter_map(|r| {
            let start = r.start.as_secs_f64();
            let end = r.end.as_secs_f64();
            (start.is_finite() && end.is_finite() && end >= start && start >= 0.0)
                .then_some((start, end))
        })
        .collect()
}

fn sanitize_non_negative_f64(value: f64) -> f64 {
    if value.is_finite() && value >= 0.0 {
        value
    } else {
        0.0
    }
}

fn sanitize_duration_f64(value: f64) -> f64 {
    if value.is_finite() && value >= 0.0 {
        value
    } else {
        0.0
    }
}

#[allow(clippy::cast_possible_truncation)]
fn finite_ms(value: f64) -> i64 {
    if value.is_finite() && value >= 0.0 {
        (value * 1000.0).round() as i64
    } else {
        -1
    }
}

fn clamp_error(msg: &str) -> String {
    if msg.len() <= MAX_ERROR_BYTES {
        return msg.to_owned();
    }
    let mut end = MAX_ERROR_BYTES;
    while end > 0 && !msg.is_char_boundary(end) {
        end -= 1;
    }
    msg[..end].to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use monel_gpu_process::streaming::ClockMode;

    #[test]
    fn broker_timing_constants_match_high_fps_and_ipc_throttle_contract() {
        assert_eq!(MEDIA_TICK_INTERVAL, Duration::from_millis(8));
        assert_eq!(TIME_UPDATE_THROTTLE_MS, 250);
    }

    #[test]
    fn seek_reply_is_once_only_and_reset_cancels_pending_work() {
        let mut player = TrackedPlayer::new(1);
        let mut output = MediaBrokerOutput::default();
        player.tick_and_collect(1, true, &mut output);
        player.pending_seek = NonZeroU64::new(11);
        output.messages.clear();
        player.tick_and_collect(1, false, &mut output);
        player.tick_and_collect(1, true, &mut output);
        assert!(matches!(
            output.messages.as_slice(),
            [
                HostToEngine::MediaStateUpdate {
                    completed_seek_id: 11,
                    ..
                },
                HostToEngine::MediaStateUpdate {
                    completed_seek_id: 0,
                    ..
                },
            ]
        ));

        player.pending_seek = NonZeroU64::new(12);
        let mut players = BTreeMap::from([(1, player)]);
        let (tx, mut rx) = tokio_mpsc::unbounded_channel();
        assert!(handle_worker_command(
            MediaWorkerCommand::Control {
                player_id: 1,
                action: MediaControlAction::Reset,
            },
            &mut players,
            &tx
        ));
        let MediaBrokerEvent::Output(batch) = rx.try_recv().expect("reset reply") else {
            panic!("expected state update");
        };
        assert!(matches!(
            batch.messages.as_slice(),
            [HostToEngine::MediaStateUpdate {
                completed_seek_id: 0,
                ..
            }]
        ));
        assert!(players[&1].pending_seek.is_none());
    }

    #[test]
    fn uploaded_frames_report_progress_without_repeating_ticks_or_pending_seeks() {
        let mut player = TrackedPlayer::new(1);
        player.last_reported_time_ms = 0;
        player.last_uploaded_frame_seq = 2;
        player.last_update_sent_at = Instant::now();
        assert!(player.should_report_time(33, 1));
        assert!(!player.should_report_time(33, 2));
        player.last_reported_video_image_id = video_image_id_for_player(1);
        assert!(!player.should_report_time(8, 2), "still paused");
        player.last_reported_paused = false;
        assert!(!player.should_report_time(0, 2));
        assert!(
            player.should_report_time(8, 2),
            "the first picture is still on screen"
        );
        player.pending_seek = NonZeroU64::new(8);
        assert!(!player.should_report_time(8, 2));
        player.pending_seek = None;
        player.last_reported_time_ms = 8;
        assert!(
            !player.should_report_time(16, 2),
            "steady time-only ticks stay throttled"
        );
        player.last_reported_time_ms = 33;
        assert!(!player.should_report_time(33, 1));
        assert!(player.should_report_time(66, 1));
        player.pending_seek = NonZeroU64::new(9);
        assert!(!player.should_report_time(66, 1));
    }

    #[test]
    fn tracked_player_throttles_time_only_updates_and_emits_structural_changes() {
        let mut player =
            TrackedPlayer::with_session(1, MediaPlayerSession::with_clock_mode(ClockMode::Manual));
        let player_id = 7_u64;

        // First tick emits initial state update.
        let mut out0 = MediaBrokerOutput::default();
        player.tick_and_collect(player_id, false, &mut out0);
        assert_eq!(out0.messages.len(), 1);
        assert!(out0.frame_uploads.is_empty());

        // Advancing manual clock within the 250ms throttle window with no structural
        // change must NOT spam Process 2 with MediaStateUpdate messages.
        player.session.play();
        let mut out_play = MediaBrokerOutput::default();
        player.tick_and_collect(player_id, false, &mut out_play);
        assert_eq!(
            out_play.messages.len(),
            1,
            "paused -> playing is a structural change"
        );

        let _ = player
            .session
            .advance_manual_clock(Duration::from_millis(33));
        let mut out_mid = MediaBrokerOutput::default();
        player.tick_and_collect(player_id, false, &mut out_mid);
        assert!(
            out_mid.messages.is_empty(),
            "time-only tick within 250ms throttle must not send MediaStateUpdate"
        );

        // Once 250ms has elapsed since the previous update, time_changed fires cleanly.
        player.last_update_sent_at = Instant::now()
            .checked_sub(Duration::from_millis(TIME_UPDATE_THROTTLE_MS + 10))
            .unwrap_or_else(Instant::now);
        let _ = player
            .session
            .advance_manual_clock(Duration::from_millis(33));
        let mut out_throttled = MediaBrokerOutput::default();
        player.tick_and_collect(player_id, false, &mut out_throttled);
        assert_eq!(
            out_throttled.messages.len(),
            1,
            "time update must emit once 250ms throttle window elapses"
        );
    }
}
