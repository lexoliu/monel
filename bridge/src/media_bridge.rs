//! Panic-free CXX bridge adapter for `WebCore` HTML media and MSE playback
//! backed by `monel-gpu-process`'s `WaterKit` media engine.

use monel_gpu_process::streaming::{MediaPlayerSession, TimeRange, probe_media_type_support};

use crate::ffi;

/// Opaque Rust-owned media player session crossing the CXX ABI into `WebCore`.
#[derive(Debug, Default)]
pub struct MediaPlayerBridge {
    session: MediaPlayerSession,
}

/// Probes MIME + codec support using `WaterKit`'s real backend policy.
///
/// Returns `0` (`NotSupported`), `1` (`MayBeSupported`), or `2`
/// (`ProbablySupported`).
pub fn media_supports_type(mime: &str, codecs: &str) -> u8 {
    probe_media_type_support(mime, codecs)
}

#[allow(
    clippy::unnecessary_box_returns,
    reason = "CXX opaque Rust types must cross the ABI in rust::Box"
)]
pub fn new_media_player_bridge() -> Box<MediaPlayerBridge> {
    Box::new(MediaPlayerBridge {
        session: MediaPlayerSession::new(),
    })
}

impl MediaPlayerBridge {
    pub fn append_bytes(&mut self, track_id: u32, data: &[u8]) -> ffi::MediaAppendResult {
        let outcome = self.session.append_bytes(track_id, data);
        ffi::MediaAppendResult {
            ok: outcome.ok,
            quota_exceeded: outcome.quota_exceeded,
            initialized: outcome.initialized,
            has_video: outcome.has_video,
            has_audio: outcome.has_audio,
            width: outcome.width,
            height: outcome.height,
            duration_s: outcome.duration_s,
            ready_state: outcome.ready_state,
            error_message: outcome.error_message,
        }
    }

    pub fn set_timestamp_offset(&mut self, track_id: u32, offset_s: f64) {
        self.session.set_timestamp_offset(track_id, offset_s);
    }

    pub fn set_duration(&mut self, duration_s: f64) {
        self.session.set_duration(duration_s);
    }

    pub fn remove_range(&mut self, track_id: u32, start_s: f64, end_s: f64) {
        self.session.remove_range(track_id, start_s, end_s);
    }

    pub fn abort_buffer(&mut self, track_id: u32) {
        self.session.abort_buffer(track_id);
    }

    pub fn end_of_stream(&mut self) {
        self.session.end_of_stream();
    }

    pub fn reset(&mut self) {
        self.session.reset();
    }

    pub fn play(&mut self) {
        self.session.play();
    }

    pub fn pause(&mut self) {
        self.session.pause();
    }

    pub fn set_rate(&mut self, rate: f64) {
        self.session.set_rate(rate);
    }

    pub fn seek(&mut self, seconds: f64) {
        self.session.seek(seconds);
    }

    pub fn set_volume(&mut self, volume: f64) {
        self.session.set_volume(volume);
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.session.set_muted(muted);
    }

    pub fn tick_and_state(&mut self) -> ffi::MediaPlayerSnapshot {
        let snap = self.session.tick_and_state();
        ffi::MediaPlayerSnapshot {
            current_time_s: snap.current_time_s,
            duration_s: snap.duration_s,
            width: snap.width,
            height: snap.height,
            ready_state: snap.ready_state,
            paused: snap.paused,
            ended: snap.ended,
            has_video: snap.has_video,
            has_audio: snap.has_audio,
            frame_sequence: snap.frame_sequence,
            error_message: snap.error_message,
        }
    }

    pub fn buffered_ranges(&self) -> Vec<ffi::MediaTimeRange> {
        self.session
            .buffered_ranges()
            .into_iter()
            .map(time_range_to_ffi)
            .collect()
    }

    pub fn buffered_ranges_for_track(&self, track_id: u32) -> Vec<ffi::MediaTimeRange> {
        self.session
            .buffered_ranges_for_track(track_id)
            .into_iter()
            .map(time_range_to_ffi)
            .collect()
    }

    pub fn copy_current_frame_bgra(&mut self, out_bgra: &mut [u8]) -> ffi::MediaFrameCopyResult {
        let result = self.session.copy_current_frame_bgra(out_bgra);
        ffi::MediaFrameCopyResult {
            width: result.width,
            height: result.height,
            pts_seconds: result.pts_seconds,
            frame_sequence: result.frame_sequence,
            copied: result.copied,
        }
    }
}

fn time_range_to_ffi(range: TimeRange) -> ffi::MediaTimeRange {
    ffi::MediaTimeRange {
        start_s: range.start.as_secs_f64(),
        end_s: range.end.as_secs_f64(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_supports_type_respects_waterkit_codec_policy() {
        // AV1 is supported via WaterKit desktop software decoder.
        assert_eq!(media_supports_type("video/mp4", "av01.0.04M.08"), 2);
        assert_eq!(
            media_supports_type("video/mp4; codecs=\"av01.0.04M.08\"", ""),
            2
        );
        assert_eq!(media_supports_type("video/mp4", ""), 1);
        assert_eq!(media_supports_type("audio/mp4", "mp4a.40.2"), 2);

        // Unsupported containers and codecs always report NotSupported (0).
        assert_eq!(media_supports_type("video/webm", "vp9"), 0);
        assert_eq!(media_supports_type("video/mp4", "vp09.00.10.08"), 0);
        assert_eq!(media_supports_type("", ""), 0);

        // On Linux without platform hardware decode, H.264/H.265 must report NotSupported (0).
        #[cfg(target_os = "linux")]
        {
            assert_eq!(media_supports_type("video/mp4", "avc1.64001f"), 0);
            assert_eq!(media_supports_type("video/mp4", "hvc1.1.6.L93.B0"), 0);
            assert_eq!(media_supports_type("video/mp4", "hev1.1.6.L93.B0"), 0);
        }
    }

    #[test]
    fn media_player_bridge_initial_state_and_panic_free_copy() {
        let mut bridge = new_media_player_bridge();
        let snap = bridge.tick_and_state();
        assert_eq!(snap.ready_state, 0);
        assert!(snap.paused);
        assert!(!snap.ended);
        assert!(!snap.has_video);
        assert_eq!(snap.frame_sequence, 0);
        assert_eq!(bridge.buffered_ranges().len(), 0);

        let mut buf = [0_u8; 16];
        let copy = bridge.copy_current_frame_bgra(&mut buf);
        assert!(!copy.copied);
        assert_eq!(copy.width, 0);
        assert_eq!(copy.height, 0);

        // Invalid controls are ignored cleanly without panicking.
        bridge.set_rate(f64::NAN);
        bridge.set_rate(-1.0);
        bridge.seek(f64::NAN);
        bridge.set_volume(f64::INFINITY);
        bridge.remove_range(0, 10.0, 5.0);
        bridge.reset();
    }
}
