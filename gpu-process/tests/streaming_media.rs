//! End-to-end streaming media, MSE byte-stream ingestion, and
//! `WaterKit`-to-`Cherenkov` video playback tests executed on the shared
//! Vulkan `wgpu::Device`.

#![cfg(all(feature = "media", feature = "rendering"))]

use std::num::NonZeroU64;
use std::ops::Deref;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use cherenkov::kurbo::Rect;
use cherenkov::{Draw, FrameRate, Picture, Readback, WorkingColor};
use cherenkov_gpu::interop::{FrameColor, RgbAlpha, SharedDevice};
#[cfg(target_os = "linux")]
use monel_gpu_process::H265;
use monel_gpu_process::compositor::{
    CompositorConfig, CompositorLayerId, CompositorTransaction, PageCompositor, WebContentProcessId,
};
#[cfg(target_os = "linux")]
use monel_gpu_process::streaming::MEDIA_SUPPORTS_NOT;
use monel_gpu_process::streaming::{
    AvSyncConfig, ClockMode, FramePresentationDecision, MAX_AV_SYNC_DRIFT, MEDIA_SUPPORTS_MAYBE,
    MEDIA_SUPPORTS_PROBABLY, MediaByteChannelConfig, MediaPlayerSession, MseAppendMode,
    MseBufferConfig, MseSourceBuffer, PresentOutcome, READY_STATE_HAVE_CURRENT_DATA,
    READY_STATE_HAVE_ENOUGH_DATA, StreamingError, StreamingVideoConfig, StreamingVideoPipeline,
    media_byte_channel, probe_media_type_support,
};
use monel_gpu_process::{Av1, H264};
#[cfg(target_os = "linux")]
use waterkit_codec::CodecError;
use waterkit_codec::DecodePacket;
use waterkit_video::container::Codec;

/// Self-contained 6-frame 64x64 30fps BT.709 AV1 CMAF/fMP4 byte stream
/// (`ftyp` + `moov` + 6 `moof`/`mdat` keyframes + `mfra`):
/// - Frame 0 (0.000s): Red background + white bar at `x = 4..12, y = 24..40`
/// - Frame 1 (0.033s): Green background + white bar at `x = 14..22, y = 24..40`
/// - Frame 2 (0.067s): Blue background + white bar at `x = 24..32, y = 24..40`
/// - Frame 3 (0.100s): Yellow background + white bar at `x = 34..42, y = 24..40`
/// - Frame 4 (0.133s): Cyan background + white bar at `x = 44..52, y = 24..40`
/// - Frame 5 (0.167s): Magenta background + white bar at `x = 52..60, y = 24..40`
const AV1_CMAF_6_FRAMES: &[u8; 1975] = &[
    0x00, 0x00, 0x00, 0x20, 0x66, 0x74, 0x79, 0x70, 0x69, 0x73, 0x6f, 0x35, 0x00, 0x00, 0x02, 0x00,
    0x69, 0x73, 0x6f, 0x35, 0x69, 0x73, 0x6f, 0x36, 0x61, 0x76, 0x30, 0x31, 0x6d, 0x70, 0x34, 0x31,
    0x00, 0x00, 0x03, 0x05, 0x6d, 0x6f, 0x6f, 0x76, 0x00, 0x00, 0x00, 0x6c, 0x6d, 0x76, 0x68, 0x64,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0xe8,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x02, 0x07, 0x74, 0x72, 0x61, 0x6b, 0x00, 0x00, 0x00, 0x5c,
    0x74, 0x6b, 0x68, 0x64, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,
    0x00, 0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x24, 0x65, 0x64, 0x74, 0x73,
    0x00, 0x00, 0x00, 0x1c, 0x65, 0x6c, 0x73, 0x74, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x01, 0x7f,
    0x6d, 0x64, 0x69, 0x61, 0x00, 0x00, 0x00, 0x20, 0x6d, 0x64, 0x68, 0x64, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3c, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x55, 0xc4, 0x00, 0x00, 0x00, 0x00, 0x00, 0x2d, 0x68, 0x64, 0x6c, 0x72, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x76, 0x69, 0x64, 0x65, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x56, 0x69, 0x64, 0x65, 0x6f, 0x48, 0x61, 0x6e, 0x64, 0x6c, 0x65, 0x72,
    0x00, 0x00, 0x00, 0x01, 0x2a, 0x6d, 0x69, 0x6e, 0x66, 0x00, 0x00, 0x00, 0x14, 0x76, 0x6d, 0x68,
    0x64, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x24, 0x64, 0x69, 0x6e, 0x66, 0x00, 0x00, 0x00, 0x1c, 0x64, 0x72, 0x65, 0x66, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x0c, 0x75, 0x72, 0x6c, 0x20, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0xea, 0x73, 0x74, 0x62, 0x6c, 0x00, 0x00, 0x00, 0x9e, 0x73, 0x74, 0x73,
    0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x8e, 0x61, 0x76, 0x30,
    0x31, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x40, 0x00, 0x48, 0x00,
    0x00, 0x00, 0x48, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0xff, 0xff, 0x00,
    0x00, 0x00, 0x1b, 0x61, 0x76, 0x31, 0x43, 0x81, 0x00, 0x0c, 0x00, 0x0a, 0x0d, 0x00, 0x00, 0x00,
    0x02, 0xaf, 0xff, 0x9b, 0x5f, 0x22, 0x02, 0x02, 0x02, 0x08, 0x00, 0x00, 0x00, 0x0a, 0x66, 0x69,
    0x65, 0x6c, 0x01, 0x00, 0x00, 0x00, 0x00, 0x13, 0x63, 0x6f, 0x6c, 0x72, 0x6e, 0x63, 0x6c, 0x78,
    0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x10, 0x73, 0x74, 0x74, 0x73, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x73, 0x74, 0x73, 0x63, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x14, 0x73, 0x74, 0x73, 0x7a, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x73,
    0x74, 0x63, 0x6f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x28, 0x6d,
    0x76, 0x65, 0x78, 0x00, 0x00, 0x00, 0x20, 0x74, 0x72, 0x65, 0x78, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x62, 0x75, 0x64, 0x74, 0x61, 0x00, 0x00, 0x00, 0x5a, 0x6d,
    0x65, 0x74, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x68, 0x64, 0x6c, 0x72, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x6d, 0x64, 0x69, 0x72, 0x61, 0x70, 0x70, 0x6c, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x2d, 0x69, 0x6c, 0x73, 0x74,
    0x00, 0x00, 0x00, 0x25, 0xa9, 0x74, 0x6f, 0x6f, 0x00, 0x00, 0x00, 0x1d, 0x64, 0x61, 0x74, 0x61,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x4c, 0x61, 0x76, 0x66, 0x35, 0x38, 0x2e, 0x37,
    0x36, 0x2e, 0x31, 0x30, 0x30, 0x00, 0x00, 0x00, 0x68, 0x6d, 0x6f, 0x6f, 0x66, 0x00, 0x00, 0x00,
    0x10, 0x6d, 0x66, 0x68, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x50, 0x74, 0x72, 0x61, 0x66, 0x00, 0x00, 0x00, 0x1c, 0x74, 0x66, 0x68, 0x64, 0x00, 0x02, 0x00,
    0x38, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x32, 0x01, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x14, 0x74, 0x66, 0x64, 0x74, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x74, 0x72, 0x75, 0x6e, 0x00, 0x00, 0x00,
    0x05, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x70, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x3a, 0x6d, 0x64, 0x61, 0x74, 0x0a, 0x0d, 0x00, 0x00, 0x00, 0x02, 0xaf, 0xff, 0x9b, 0x5f, 0x22,
    0x02, 0x02, 0x02, 0x08, 0x32, 0x21, 0x14, 0x00, 0x2c, 0x00, 0x00, 0x00, 0x90, 0x00, 0x20, 0xb8,
    0x67, 0xb7, 0x07, 0x6a, 0xcd, 0xbf, 0xf5, 0xd8, 0x84, 0xb2, 0x9d, 0x18, 0x3e, 0x59, 0x34, 0x43,
    0x20, 0xcc, 0x09, 0x66, 0xbc, 0x5c, 0xc8, 0x00, 0x00, 0x00, 0x68, 0x6d, 0x6f, 0x6f, 0x66, 0x00,
    0x00, 0x00, 0x10, 0x6d, 0x66, 0x68, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00,
    0x00, 0x00, 0x50, 0x74, 0x72, 0x61, 0x66, 0x00, 0x00, 0x00, 0x1c, 0x74, 0x66, 0x68, 0x64, 0x00,
    0x02, 0x00, 0x38, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x33, 0x01,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x14, 0x74, 0x66, 0x64, 0x74, 0x01, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x18, 0x74, 0x72, 0x75, 0x6e, 0x00,
    0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x70, 0x02, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x3b, 0x6d, 0x64, 0x61, 0x74, 0x0a, 0x0d, 0x00, 0x00, 0x00, 0x02, 0xaf, 0xff, 0x9b,
    0x5f, 0x22, 0x02, 0x02, 0x02, 0x08, 0x32, 0x22, 0x14, 0x00, 0x2c, 0x00, 0x00, 0x00, 0x90, 0x00,
    0x20, 0xb8, 0x6a, 0x28, 0x56, 0x14, 0x97, 0x14, 0xd6, 0x4d, 0x7a, 0x8d, 0xde, 0x2c, 0x32, 0x5d,
    0x41, 0x3d, 0x5d, 0xa9, 0x03, 0x09, 0x8e, 0x48, 0x95, 0x80, 0x00, 0x00, 0x00, 0x68, 0x6d, 0x6f,
    0x6f, 0x66, 0x00, 0x00, 0x00, 0x10, 0x6d, 0x66, 0x68, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x03, 0x00, 0x00, 0x00, 0x50, 0x74, 0x72, 0x61, 0x66, 0x00, 0x00, 0x00, 0x1c, 0x74, 0x66,
    0x68, 0x64, 0x00, 0x02, 0x00, 0x38, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0x00, 0x38, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x14, 0x74, 0x66, 0x64, 0x74, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x18, 0x74, 0x72,
    0x75, 0x6e, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x70, 0x02, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x6d, 0x64, 0x61, 0x74, 0x0a, 0x0d, 0x00, 0x00, 0x00, 0x02,
    0xaf, 0xff, 0x9b, 0x5f, 0x22, 0x02, 0x02, 0x02, 0x08, 0x32, 0x27, 0x14, 0x00, 0x2c, 0x00, 0x00,
    0x00, 0x90, 0x00, 0x20, 0xb8, 0x67, 0x05, 0xe4, 0x00, 0x44, 0xde, 0x82, 0xbf, 0x02, 0xba, 0x7d,
    0xb0, 0x31, 0xc1, 0x88, 0xd6, 0x87, 0xb8, 0x3c, 0x59, 0x28, 0x35, 0x69, 0xa8, 0x57, 0x27, 0x87,
    0x03, 0xc0, 0x00, 0x00, 0x00, 0x68, 0x6d, 0x6f, 0x6f, 0x66, 0x00, 0x00, 0x00, 0x10, 0x6d, 0x66,
    0x68, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x50, 0x74, 0x72,
    0x61, 0x66, 0x00, 0x00, 0x00, 0x1c, 0x74, 0x66, 0x68, 0x64, 0x00, 0x02, 0x00, 0x38, 0x00, 0x00,
    0x00, 0x01, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x3b, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x14, 0x74, 0x66, 0x64, 0x74, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x06, 0x00, 0x00, 0x00, 0x00, 0x18, 0x74, 0x72, 0x75, 0x6e, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00,
    0x00, 0x01, 0x00, 0x00, 0x00, 0x70, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x43, 0x6d, 0x64,
    0x61, 0x74, 0x0a, 0x0d, 0x00, 0x00, 0x00, 0x02, 0xaf, 0xff, 0x9b, 0x5f, 0x22, 0x02, 0x02, 0x02,
    0x08, 0x32, 0x2a, 0x14, 0x00, 0x2c, 0x00, 0x00, 0x00, 0x90, 0x00, 0x20, 0xb4, 0x5e, 0xe0, 0x27,
    0xa9, 0x5b, 0x49, 0x34, 0x68, 0xf0, 0x68, 0x03, 0x1c, 0x7d, 0xbc, 0x07, 0x6d, 0xb4, 0xbb, 0x5a,
    0xd2, 0xf1, 0xa8, 0x94, 0x2b, 0x46, 0xbb, 0x53, 0x19, 0x1d, 0x05, 0x99, 0x8c, 0x00, 0x00, 0x00,
    0x68, 0x6d, 0x6f, 0x6f, 0x66, 0x00, 0x00, 0x00, 0x10, 0x6d, 0x66, 0x68, 0x64, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x50, 0x74, 0x72, 0x61, 0x66, 0x00, 0x00, 0x00,
    0x1c, 0x74, 0x66, 0x68, 0x64, 0x00, 0x02, 0x00, 0x38, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x02,
    0x00, 0x00, 0x00, 0x00, 0x3b, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x14, 0x74, 0x66, 0x64,
    0x74, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00,
    0x18, 0x74, 0x72, 0x75, 0x6e, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x70, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x43, 0x6d, 0x64, 0x61, 0x74, 0x0a, 0x0d, 0x00,
    0x00, 0x00, 0x02, 0xaf, 0xff, 0x9b, 0x5f, 0x22, 0x02, 0x02, 0x02, 0x08, 0x32, 0x2a, 0x14, 0x00,
    0x2c, 0x00, 0x00, 0x00, 0x90, 0x00, 0x20, 0xb4, 0x5e, 0xdf, 0xff, 0x95, 0xea, 0xe5, 0xa8, 0x78,
    0xb3, 0xa0, 0x1b, 0x5d, 0xc1, 0xf6, 0x88, 0x3c, 0x4a, 0xc4, 0x8f, 0x52, 0xb6, 0x7d, 0x87, 0x1f,
    0xa3, 0xad, 0xca, 0x23, 0x1a, 0x7d, 0x10, 0xc6, 0x00, 0x00, 0x00, 0x68, 0x6d, 0x6f, 0x6f, 0x66,
    0x00, 0x00, 0x00, 0x10, 0x6d, 0x66, 0x68, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06,
    0x00, 0x00, 0x00, 0x50, 0x74, 0x72, 0x61, 0x66, 0x00, 0x00, 0x00, 0x1c, 0x74, 0x66, 0x68, 0x64,
    0x00, 0x02, 0x00, 0x38, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x3d,
    0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x14, 0x74, 0x66, 0x64, 0x74, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x18, 0x74, 0x72, 0x75, 0x6e,
    0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x70, 0x02, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x45, 0x6d, 0x64, 0x61, 0x74, 0x0a, 0x0d, 0x00, 0x00, 0x00, 0x02, 0xaf, 0xff,
    0x9b, 0x5f, 0x22, 0x02, 0x02, 0x02, 0x08, 0x32, 0x2c, 0x14, 0x00, 0x2c, 0x00, 0x00, 0x00, 0x90,
    0x00, 0x20, 0xb4, 0x5f, 0x16, 0xe9, 0xc5, 0x9c, 0x1c, 0x7e, 0x43, 0xf8, 0xe3, 0xcd, 0x9a, 0x2f,
    0x2c, 0xd1, 0x7e, 0xf2, 0x85, 0xc2, 0xfc, 0xf8, 0xcc, 0xdd, 0x3d, 0x38, 0x6f, 0xe3, 0xe1, 0xea,
    0x98, 0xb4, 0xe8, 0x92, 0x80, 0x00, 0x00, 0x00, 0xa2, 0x6d, 0x66, 0x72, 0x61, 0x00, 0x00, 0x00,
    0x8a, 0x74, 0x66, 0x72, 0x61, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x03, 0x25, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0xc7, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x6a, 0x01, 0x01, 0x01, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x12, 0x01, 0x01,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05,
    0xbd, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x06, 0x68, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x10, 0x6d, 0x66, 0x72, 0x6f, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xa2,
];

fn shared_device() -> SharedDevice {
    static DEVICE: OnceLock<SharedDevice> = OnceLock::new();
    DEVICE
        .get_or_init(|| {
            PageCompositor::create_shared_device().expect("open shared Vulkan device on Tesla T4")
        })
        .clone()
}

struct GpuTestCompositor {
    // Dropped first so `PageCompositor`'s `Engine<Gpu>` finishes all Vulkan
    // queue submissions before the shared-device lock is released.
    compositor: PageCompositor,
    _guard: MutexGuard<'static, ()>,
}

impl Deref for GpuTestCompositor {
    type Target = PageCompositor;

    fn deref(&self) -> &Self::Target {
        &self.compositor
    }
}

fn gpu_queue_lock() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn new_compositor(width: u32, height: u32) -> GpuTestCompositor {
    let guard = gpu_queue_lock();
    let compositor = PageCompositor::new(
        CompositorConfig::hdr_linear_f16(width, height, 1.0)
            .with_clear_color(WorkingColor::TRANSPARENT),
        shared_device(),
    )
    .expect("create PageCompositor on SharedDevice");
    GpuTestCompositor {
        compositor,
        _guard: guard,
    }
}

fn layer_id(raw: u64) -> CompositorLayerId {
    CompositorLayerId::new(NonZeroU64::new(raw).expect("non-zero test layer id"))
}

fn process_id(raw: u64) -> WebContentProcessId {
    WebContentProcessId::new(NonZeroU64::new(raw).expect("non-zero test process id"))
}

fn pixel_at(readback: &Readback, x: u32, y: u32) -> [f32; 4] {
    let index = usize::try_from(y * readback.width + x).expect("pixel index fits usize");
    readback.pixels[index]
}

fn feed_av1_stream_via_bounded_channel(
    pipeline: &mut StreamingVideoPipeline<Av1>,
    chunk_size: usize,
) {
    let (sink, source) = media_byte_channel(MediaByteChannelConfig::new(8, 512))
        .expect("create bounded media byte channel");

    let mut offset = 0_usize;
    while offset < AV1_CMAF_6_FRAMES.len() {
        let end = (offset + chunk_size).min(AV1_CMAF_6_FRAMES.len());
        let chunk = AV1_CMAF_6_FRAMES[offset..end].to_vec();
        sink.try_send_bytes(chunk)
            .expect("chunk fits in bounded media byte channel");
        let _ = pipeline
            .ingest_byte_source(&source)
            .expect("ingest chunked AV1 CMAF bytes");
        offset = end;
    }
    sink.finish().expect("send end-of-stream marker");
    let _ = pipeline
        .ingest_byte_source(&source)
        .expect("consume end-of-stream marker");
    assert!(source.is_end_of_stream());
}

fn assert_expected_frame_pixels(readback: &Readback, frame_index: usize) {
    // Background sample at (2, 2) is outside all moving white bars (y=24..40).
    let bg = pixel_at(readback, 2, 2);
    assert!(
        (bg[3] - 1.0).abs() < 0.05,
        "frame {frame_index} background alpha should be opaque, got {bg:?}"
    );
    match frame_index {
        0 => assert!(
            bg[0] > 0.65 && bg[1] < 0.15 && bg[2] < 0.15,
            "frame 0 should have red background, got {bg:?}"
        ),
        1 => assert!(
            bg[1] > 0.65 && bg[0] < 0.30 && bg[2] < 0.15,
            "frame 1 should have green background, got {bg:?}"
        ),
        2 => assert!(
            bg[2] > 0.65 && bg[0] < 0.15 && bg[1] < 0.15,
            "frame 2 should have blue background, got {bg:?}"
        ),
        3 => assert!(
            bg[0] > 0.70 && bg[1] > 0.70 && bg[2] < 0.20,
            "frame 3 should have yellow background, got {bg:?}"
        ),
        4 => assert!(
            bg[1] > 0.70 && bg[2] > 0.70 && bg[0] < 0.25,
            "frame 4 should have cyan background, got {bg:?}"
        ),
        5 => assert!(
            bg[0] > 0.65 && bg[2] > 0.65 && bg[1] < 0.20,
            "frame 5 should have magenta background, got {bg:?}"
        ),
        other => panic!("unexpected frame index {other}"),
    }

    // Moving white bar centers: x = 8, 18, 28, 38, 48, 56 at y = 32.
    let white_centers = [8_u32, 18, 28, 38, 48, 56];
    let white = pixel_at(readback, white_centers[frame_index], 32);
    assert!(
        white[0] > 0.80 && white[1] > 0.80 && white[2] > 0.80 && white[3] > 0.95,
        "frame {frame_index} moving white bar at x={} should be bright white, got {white:?}",
        white_centers[frame_index]
    );
}

#[test]
fn av1_cmaf_streaming_moving_intermediate_frames_on_tesla_t4() {
    let compositor = new_compositor(64, 64);
    let config =
        StreamingVideoConfig::new(process_id(10), layer_id(101)).with_clock_mode(ClockMode::Manual);
    let mut pipeline =
        StreamingVideoPipeline::<Av1>::new(config, &compositor).expect("create AV1 pipeline");

    // Stream CMAF bytes in arbitrary 73-byte chunks splitting box boundaries.
    feed_av1_stream_via_bounded_channel(&mut pipeline, 73);

    assert!(pipeline.source_buffer().is_initialized());
    assert_eq!(pipeline.source_buffer().video_sample_count(), 6);
    let video_track = pipeline
        .source_buffer()
        .video_track()
        .expect("CMAF video track present");
    assert_eq!(video_track.codec(), Codec::Av1);
    assert_eq!(pipeline.source_buffer().buffered_ranges().len(), 1);

    // Decode all 6 real AV1 keyframes and upload them via SharedDeviceFrameUploader
    // onto the exact Tesla T4 wgpu::Device shared with PageCompositor.
    let decoded = pipeline
        .decode_buffered_samples(&compositor, 6)
        .expect("decode 6 AV1 frames onto shared device");
    assert_eq!(
        decoded, 6,
        "all 6 AV1 keyframes should decode and upload onto SharedDevice"
    );
    assert_eq!(pipeline.metrics().uploaded_gpu_frames, 6);

    pipeline.play();

    // Step across all 6 moving intermediate frames (33.33ms cadence) and verify
    // EVERY intermediate frame changes GPU pixels cleanly.
    let mut previous_pixels: Option<Vec<[f32; 4]>> = None;
    for frame_index in 0..6 {
        let step = if frame_index == 0 {
            Duration::ZERO
        } else {
            Duration::from_millis(34)
        };
        let outcome = pipeline
            .step_and_present(&compositor, step)
            .expect("present moving intermediate frame");
        assert!(
            matches!(
                outcome,
                PresentOutcome::Presented { drift, .. } if drift.within_budget(MAX_AV_SYNC_DRIFT)
            ),
            "frame {frame_index} should present within 100ms drift, got {outcome:?}"
        );

        let readback = compositor
            .readback_working_pixels()
            .expect("readback compositor pixels for intermediate frame");
        assert_expected_frame_pixels(&readback, frame_index);

        if let Some(prev) = &previous_pixels {
            assert_ne!(
                prev.as_slice(),
                readback.pixels.as_slice(),
                "intermediate frame {frame_index} must change rendered GPU pixels"
            );
        }
        previous_pixels = Some(readback.pixels);
    }

    assert_eq!(pipeline.metrics().codec_name, "av1");
    assert_eq!(
        pipeline.metrics().backend_policy,
        "waterkit-desktop-software"
    );
    assert_eq!(pipeline.metrics().presented_frames, 6);
    assert!(pipeline.metrics().max_observed_abs_drift < MAX_AV_SYNC_DRIFT);

    pipeline
        .shutdown(&compositor)
        .expect("shut down AV1 streaming pipeline cleanly");
    assert_eq!(compositor.live_layer_count().expect("live layer count"), 0);
}

#[test]
fn playback_controls_play_pause_rate_2x_and_suspend_resume() {
    let compositor = new_compositor(64, 64);
    let mut config =
        StreamingVideoConfig::new(process_id(11), layer_id(111)).with_clock_mode(ClockMode::Manual);
    config.av_sync_config = AvSyncConfig::default();
    let mut pipeline =
        StreamingVideoPipeline::<Av1>::new(config, &compositor).expect("create AV1 pipeline");

    feed_av1_stream_via_bounded_channel(&mut pipeline, 128);
    assert_eq!(
        pipeline
            .decode_buffered_samples(&compositor, 6)
            .expect("decode all 6 frames"),
        6
    );

    // Reject non-finite and non-positive playback rates cleanly.
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -2.0, 0.0] {
        assert!(
            matches!(
                pipeline.set_playback_rate(invalid),
                Err(StreamingError::InvalidPlaybackRate(_))
            ),
            "invalid playback rate {invalid} must be rejected"
        );
    }

    // 1. Present frame 0 (Red) and verify pause freezes the frame.
    pipeline.play();
    assert!(matches!(
        pipeline
            .step_and_present(&compositor, Duration::ZERO)
            .expect("present frame 0"),
        PresentOutcome::Presented { .. }
    ));
    let frame0_rb = compositor
        .readback_working_pixels()
        .expect("readback frame 0");
    assert_expected_frame_pixels(&frame0_rb, 0);

    pipeline.pause();
    let frozen = pipeline
        .step_and_present(&compositor, Duration::from_millis(80))
        .expect("step while paused");
    assert!(matches!(frozen, PresentOutcome::Frozen { .. }));
    let frozen_rb = compositor
        .readback_working_pixels()
        .expect("readback frozen frame");
    assert_eq!(
        frame0_rb.pixels, frozen_rb.pixels,
        "paused video layer must remain frozen"
    );

    // 2. 2.0x playback rate: advancing wall clock by 34ms advances media time
    // by 68ms -> reaches frame 2 (Blue at 66.7ms), skipping frame 1 (Green).
    pipeline.set_playback_rate(2.0).expect("set 2.0x rate");
    pipeline.play();
    let rate2_outcome = pipeline
        .step_and_present(&compositor, Duration::from_millis(34))
        .expect("step at 2.0x rate");
    assert!(matches!(rate2_outcome, PresentOutcome::Presented { .. }));
    assert_eq!(pipeline.clock().position(), Duration::from_millis(68));
    let frame2_rb = compositor
        .readback_working_pixels()
        .expect("readback frame 2 at 2x");
    assert_expected_frame_pixels(&frame2_rb, 2);

    // 3. Suspend while playing freezes clock and pixels; resume restores playing
    // without jumping over suspended time.
    pipeline.suspend();
    assert!(pipeline.clock().is_suspended());
    let suspended = pipeline
        .step_and_present(&compositor, Duration::from_millis(200))
        .expect("step while suspended");
    assert!(matches!(suspended, PresentOutcome::Frozen { .. }));
    assert_eq!(pipeline.clock().position(), Duration::from_millis(68));

    pipeline.resume();
    assert!(pipeline.clock().is_playing());
    pipeline.shutdown(&compositor).expect("clean shutdown");
}

#[test]
fn playback_seek_and_av_sync_within_100ms_budget() {
    let compositor = new_compositor(64, 64);
    let mut config =
        StreamingVideoConfig::new(process_id(13), layer_id(113)).with_clock_mode(ClockMode::Manual);
    config.av_sync_config = AvSyncConfig::default();
    let mut pipeline =
        StreamingVideoPipeline::<Av1>::new(config, &compositor).expect("create AV1 pipeline");

    feed_av1_stream_via_bounded_channel(&mut pipeline, 128);

    // Seek forward to Frame 4 (Cyan at ~133ms) while paused -> jumps cleanly.
    pipeline.pause();
    pipeline.seek(Duration::from_millis(134));
    let redecoded = pipeline
        .decode_buffered_samples(&compositor, 6)
        .expect("re-decode after seek");
    assert!(redecoded >= 1);
    let seek_fwd = pipeline
        .present_due_frame(&compositor)
        .expect("present seeked frame 4");
    assert!(matches!(seek_fwd, PresentOutcome::Presented { .. }));
    let frame4_rb = compositor
        .readback_working_pixels()
        .expect("readback seeked frame 4");
    assert_expected_frame_pixels(&frame4_rb, 4);

    // Seek backward to 0ms (Frame 0, Red) -> jumps cleanly back to Red.
    pipeline.seek(Duration::ZERO);
    let redecoded_back = pipeline
        .decode_buffered_samples(&compositor, 6)
        .expect("re-decode after backward seek");
    assert_eq!(redecoded_back, 6);
    let seek_back = pipeline
        .present_due_frame(&compositor)
        .expect("present seeked frame 0");
    assert!(matches!(seek_back, PresentOutcome::Presented { .. }));
    let seek_back_rb = compositor
        .readback_working_pixels()
        .expect("readback backward-seeked frame 0");
    assert_expected_frame_pixels(&seek_back_rb, 0);

    // Audio-clock synchronization across frames stays strictly within 100ms.
    pipeline.play();
    for (idx, audio_ms) in [33_u64, 67, 100, 134, 167].into_iter().enumerate() {
        let audio_pts = Duration::from_millis(audio_ms);
        pipeline.update_audio_clock(audio_pts);
        let outcome = pipeline
            .step_and_present(&compositor, Duration::from_millis(34))
            .expect("present audio-synced frame");
        match outcome {
            PresentOutcome::Presented { drift, .. } => {
                assert!(
                    drift.within_budget(MAX_AV_SYNC_DRIFT),
                    "audio-synced frame {} exceeded 100ms drift: {:?}",
                    idx + 1,
                    drift
                );
            }
            other => panic!("expected Presented frame under AV sync, got {other:?}"),
        }
    }
    assert!(pipeline.av_sync().metrics().max_observed_abs_drift < MAX_AV_SYNC_DRIFT);

    // Explicitly verify AudioVideoSync reports Hold and Drop decisions accurately.
    let mut sync = monel_gpu_process::streaming::AudioVideoSync::default();
    assert!(matches!(
        sync.evaluate_frame(Duration::from_millis(250), Duration::from_millis(200)),
        FramePresentationDecision::Hold { .. }
    ));
    assert!(matches!(
        sync.evaluate_frame(Duration::from_millis(120), Duration::from_millis(200)),
        FramePresentationDecision::Drop { .. }
    ));

    pipeline.shutdown(&compositor).expect("clean shutdown");
}

#[test]
fn zero_copy_rgb_external_frame_streaming_on_tesla_t4() {
    let compositor = new_compositor(64, 64);
    let mut config =
        StreamingVideoConfig::new(process_id(12), layer_id(121)).with_clock_mode(ClockMode::Manual);
    config.source_rate = Some(FrameRate::FAST);
    let mut pipeline =
        StreamingVideoPipeline::<Av1>::new(config, &compositor).expect("create RGB pipeline");

    let make_rgb_tex = |label: &str, rgba: [u8; 4]| {
        let data: Vec<u8> = rgba.repeat(64 * 64);
        let tex = compositor
            .device()
            .create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        compositor.queue().write_texture(
            tex.as_image_copy(),
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(64 * 4),
                rows_per_image: Some(64),
            },
            tex.size(),
        );
        tex
    };

    pipeline
        .enqueue_rgb_frame(
            Duration::ZERO,
            make_rgb_tex("stream-rgb-0", [0, 255, 0, 255]),
            RgbAlpha::Opaque,
            FrameColor::SRGB,
        )
        .expect("enqueue green RGB frame");
    pipeline
        .enqueue_rgb_frame(
            Duration::from_millis(33),
            make_rgb_tex("stream-rgb-1", [0, 0, 255, 255]),
            RgbAlpha::Opaque,
            FrameColor::SRGB,
        )
        .expect("enqueue blue RGB frame");

    pipeline.play();
    assert!(matches!(
        pipeline
            .step_and_present(&compositor, Duration::ZERO)
            .expect("present RGB 0"),
        PresentOutcome::Presented { .. }
    ));
    let px0 = pixel_at(&compositor.readback_working_pixels().expect("rb0"), 32, 32);
    assert!(
        px0[1] > 0.80 && px0[0] < 0.25 && px0[2] < 0.20,
        "got {px0:?}"
    );

    assert!(matches!(
        pipeline
            .step_and_present(&compositor, Duration::from_millis(33))
            .expect("present RGB 1"),
        PresentOutcome::Presented { .. }
    ));
    let px1 = pixel_at(&compositor.readback_working_pixels().expect("rb1"), 32, 32);
    assert!(
        px1[2] > 0.80 && px1[0] < 0.15 && px1[1] < 0.15,
        "got {px1:?}"
    );

    pipeline.shutdown(&compositor).expect("clean shutdown");
}

#[test]
fn h264_and_h265_hardware_only_policy_never_falls_back_to_software() {
    let compositor = new_compositor(64, 64);

    #[cfg(target_os = "linux")]
    {
        let h264 = StreamingVideoPipeline::<H264>::with_decoder(
            StreamingVideoConfig::new(process_id(20), layer_id(201)),
            &compositor,
            Some(&[1, 2, 3, 4]),
            1920,
            1080,
        );
        assert!(
            matches!(h264, Err(StreamingError::Codec(CodecError::Unsupported(_)))),
            "H.264 must fail with typed CodecError::Unsupported on Linux without HW decoder, got {h264:?}"
        );

        let h265 = StreamingVideoPipeline::<H265>::with_decoder(
            StreamingVideoConfig::new(process_id(20), layer_id(202)),
            &compositor,
            Some(&[1, 2, 3, 4]),
            1920,
            1080,
        );
        assert!(
            matches!(h265, Err(StreamingError::Codec(CodecError::Unsupported(_)))),
            "H.265 must fail with typed CodecError::Unsupported on Linux without HW decoder, got {h265:?}"
        );

        // Failed hardware codec init must not leak any compositor layer.
        assert_eq!(compositor.live_layer_count().expect("live layer count"), 0);
    }

    // Feeding an AV1 initialization segment into an H.264 pipeline must fail
    // fast with CodecMismatch instead of substituting a different codec.
    let mut h264_lazy = StreamingVideoPipeline::<H264>::new(
        StreamingVideoConfig::new(process_id(21), layer_id(203)),
        &compositor,
    )
    .expect("create lazy H264 pipeline");
    assert_eq!(h264_lazy.backend_policy(), "platform-hardware-only");
    let mismatch = h264_lazy.append_init_segment(&AV1_CMAF_6_FRAMES[..805]);
    assert!(
        matches!(
            mismatch,
            Err(StreamingError::CodecMismatch {
                expected: "h264",
                found: Codec::Av1
            })
        ),
        "expected typed CodecMismatch for AV1 stream in H.264 pipeline, got {mismatch:?}"
    );
    h264_lazy.shutdown(&compositor).expect("clean shutdown");
}

#[test]
fn mse_source_buffer_bounded_memory_eviction_and_abort() {
    // Tight 1200-byte ceiling: init segment is 805 bytes, media segments are
    // ~165 bytes each (~320 bytes of coded AV1 payloads total across 6 frames).
    let mut buffer = MseSourceBuffer::new(MseBufferConfig::with_limits(1200, 64))
        .expect("create bounded MseSourceBuffer");

    let init_tracks = buffer
        .append_init_segment(&AV1_CMAF_6_FRAMES[..805])
        .expect("parse init segment within limit");
    assert_eq!(init_tracks.len(), 1);
    assert_eq!(init_tracks[0].codec(), Codec::Av1);

    // Append all 6 media segments incrementally; total stays strictly <= 1200 bytes.
    let mut offset = 805_usize;
    while offset < AV1_CMAF_6_FRAMES.len() {
        let end = (offset + 120).min(AV1_CMAF_6_FRAMES.len());
        let _ = buffer
            .append_buffer(&AV1_CMAF_6_FRAMES[offset..end], false)
            .expect("media chunk fits within bounded capacity");
        assert!(
            buffer.buffered_bytes() <= buffer.max_bytes(),
            "buffered bytes {} must never exceed max {}",
            buffer.buffered_bytes(),
            buffer.max_bytes()
        );
        offset = end;
    }
    assert_eq!(buffer.video_sample_count(), 6);
    assert_eq!(buffer.buffered_ranges().len(), 1);
    let range = buffer.buffered_ranges()[0];
    assert_eq!(range.start, Duration::ZERO);
    assert!(range.end >= Duration::from_millis(166));

    // Attempting to append an oversized payload fails fast with QuotaExceeded
    // without growing memory.
    let before = buffer.buffered_bytes();
    let oversized = vec![0_u8; 1500];
    assert!(matches!(
        buffer.append_buffer(&oversized, false),
        Err(StreamingError::QuotaExceeded { .. })
    ));
    assert_eq!(buffer.buffered_bytes(), before);

    // Evicting played frames strictly before 100ms reclaims memory and updates
    // buffered_ranges cleanly.
    let evicted = buffer.evict_before(Duration::from_millis(100));
    assert!(evicted.removed_video_frames >= 2);
    assert!(evicted.freed_bytes > 0);
    assert!(buffer.buffered_bytes() < before);

    // Partial incomplete box bytes are cleanly discarded by abort() without
    // losing initialization metadata or retained frames.
    let truncated_header = [0x00, 0x00, 0x00, 0x40, b'm', b'o', b'o', b'f', 0x01, 0x02];
    let _ = buffer
        .append_buffer(&truncated_header, false)
        .expect("queue partial header");
    let with_partial = buffer.buffered_bytes();
    buffer.abort();
    assert_eq!(
        buffer.buffered_bytes(),
        with_partial - truncated_header.len()
    );
    assert!(buffer.is_initialized());
    assert!(buffer.video_sample_count() > 0);

    // Eviction under memory pressure shrinks down to target bytes.
    let pressure = buffer.evict_for_memory_pressure(Duration::from_millis(133), 64);
    assert!(pressure.freed_bytes > 0);
}

#[test]
fn process_crash_revocation_tears_down_video_layer_preserving_sibling() {
    let compositor = new_compositor(128, 64);
    let sibling_process = process_id(30);
    let crashed_video_process = process_id(31);
    let sibling_layer = layer_id(301);
    let video_layer = layer_id(302);

    // Create a sibling layer owned by another WebContent process on the right half.
    let mut tx_sibling = CompositorTransaction::new();
    let blue_picture = Picture::record(|r| {
        r.fill(
            Rect::new(64.0, 0.0, 128.0, 64.0),
            WorkingColor::new([0.0, 0.0, 1.0, 1.0]),
        );
    });
    tx_sibling
        .create_layer(sibling_layer, sibling_process, None)
        .set_picture(sibling_layer, blue_picture);
    compositor
        .commit(tx_sibling)
        .expect("create sibling content layer");

    // Create a streaming AV1 video pipeline owned by `crashed_video_process` on
    // the left half (64x64 at origin 0,0).
    let mut pipeline = StreamingVideoPipeline::<Av1>::new(
        StreamingVideoConfig::new(crashed_video_process, video_layer)
            .with_clock_mode(ClockMode::Manual),
        &compositor,
    )
    .expect("create crash-isolated video pipeline");
    feed_av1_stream_via_bounded_channel(&mut pipeline, 256);
    assert_eq!(
        pipeline
            .decode_buffered_samples(&compositor, 2)
            .expect("decode initial frames"),
        2
    );
    pipeline.play();
    assert!(matches!(
        pipeline
            .step_and_present(&compositor, Duration::ZERO)
            .expect("present frame 0"),
        PresentOutcome::Presented { .. }
    ));

    // Before crash: left half shows Red video frame, right half shows Blue sibling.
    let before = compositor
        .readback_working_pixels()
        .expect("readback before crash");
    let left_before = pixel_at(&before, 2, 2);
    let right_before = pixel_at(&before, 96, 32);
    assert!(
        left_before[0] > 0.65 && left_before[3] > 0.95,
        "left video region should show red frame before crash, got {left_before:?}"
    );
    assert!(
        right_before[2] > 0.95 && right_before[3] > 0.95,
        "right sibling region should show blue before crash, got {right_before:?}"
    );

    // Revoking an unrelated process is a clean no-op for this pipeline.
    assert!(
        pipeline
            .revoke_process(&compositor, process_id(999))
            .expect("unrelated revocation")
            .is_none()
    );
    assert!(!pipeline.is_revoked());

    // Revoking the video owner process tears down its layer and frame producer.
    let report = pipeline
        .revoke_process(&compositor, crashed_video_process)
        .expect("revoke crashed video process")
        .expect("report returned for owning process");
    assert_eq!(report.process, crashed_video_process);
    assert_eq!(report.removed_layers, 1);
    assert_eq!(report.retired_frame_producers, 1);
    assert!(pipeline.is_revoked());
    assert_eq!(pipeline.queued_frame_count(), 0);
    assert_eq!(pipeline.source_buffer().buffered_bytes(), 0);

    // Subsequent operations on the revoked pipeline fail fast cleanly.
    assert!(matches!(
        pipeline.present_due_frame(&compositor),
        Err(StreamingError::ProcessRevoked(id)) if id == crashed_video_process
    ));

    // After crash: video region clears to transparent while sibling keeps rendering!
    let after = compositor
        .readback_working_pixels()
        .expect("readback after crash revocation");
    let left_after = pixel_at(&after, 2, 2);
    let right_after = pixel_at(&after, 96, 32);
    assert!(
        left_after[3] < 0.01,
        "revoked video layer must disappear cleanly, got {left_after:?}"
    );
    assert!(
        right_after[2] > 0.95 && right_after[3] > 0.95,
        "surviving sibling process layer must keep rendering, got {right_after:?}"
    );
    assert_eq!(
        compositor
            .process_layer_count(sibling_process)
            .expect("sibling layer count"),
        1
    );
    assert_eq!(
        compositor
            .process_layer_count(crashed_video_process)
            .expect("crashed process layer count"),
        0
    );
}

#[test]
fn mse_sequence_offset_and_tight_gpu_queue_regression_on_tesla_t4() {
    let compositor = new_compositor(64, 64);

    // 1. Verify MseAppendMode::Sequence + timestamp_offset propagate into decoded
    // GPU frame PTS and clock-scheduled presentation on Tesla T4.
    let mut buffer_cfg = MseBufferConfig::with_limits(8192, 64);
    buffer_cfg.append_mode = MseAppendMode::Sequence;
    buffer_cfg.timestamp_offset = Duration::from_millis(500);

    let mut config =
        StreamingVideoConfig::new(process_id(40), layer_id(401)).with_clock_mode(ClockMode::Manual);
    config.buffer_config = buffer_cfg;
    config.max_decoded_frames = 1;

    let mut pipeline =
        StreamingVideoPipeline::<Av1>::new(config, &compositor).expect("create offset pipeline");
    feed_av1_stream_via_bounded_channel(&mut pipeline, 256);

    // With max_decoded_frames = 1, decode_buffered_samples decodes one frame
    // without losing remaining samples; a direct decode_packet while full fails
    // fast with FrameQueueFull.
    assert_eq!(
        pipeline
            .decode_buffered_samples(&compositor, 6)
            .expect("decode first frame into 1-slot GPU queue"),
        1
    );
    assert_eq!(pipeline.queued_frame_count(), 1);
    assert!(matches!(
        pipeline.decode_packet(DecodePacket::new(&[], Duration::ZERO), &compositor),
        Err(StreamingError::FrameQueueFull {
            queued_frames: 1,
            max_frames: 1
        })
    ));

    // Before 500ms offset, frame 0 is held; at 500ms it presents with PTS = 500ms!
    pipeline.play();
    assert!(matches!(
        pipeline
            .step_and_present(&compositor, Duration::from_millis(100))
            .expect("frame before 500ms offset should hold"),
        PresentOutcome::Held { next_pts, .. } if next_pts == Duration::from_millis(500)
    ));
    let presented0 = pipeline
        .step_and_present(&compositor, Duration::from_millis(400))
        .expect("present offset frame 0 at 500ms");
    assert!(
        matches!(presented0, PresentOutcome::Presented { pts, .. } if pts == Duration::from_millis(500)),
        "expected frame 0 PTS at 500ms offset, got {presented0:?}"
    );
    let rb0 = compositor
        .readback_working_pixels()
        .expect("readback offset frame 0");
    assert_expected_frame_pixels(&rb0, 0);

    // Decode & present frame 1 from the remaining MSE buffer; its PTS follows
    // frame 0 by ~33.33ms (533ms) and renders Green!
    assert_eq!(
        pipeline
            .decode_buffered_samples(&compositor, 1)
            .expect("decode frame 1"),
        1
    );
    let presented1 = pipeline
        .step_and_present(&compositor, Duration::from_millis(34))
        .expect("present offset frame 1");
    assert!(
        matches!(
            presented1,
            PresentOutcome::Presented { pts, .. }
                if pts >= Duration::from_millis(533) && pts <= Duration::from_millis(534)
        ),
        "expected frame 1 PTS near 533ms, got {presented1:?}"
    );
    let rb1 = compositor
        .readback_working_pixels()
        .expect("readback offset frame 1");
    assert_expected_frame_pixels(&rb1, 1);

    // 2. Verify atomic fragment capacity enforcement when max_coded_frames is hit.
    let mut tiny_buf = MseSourceBuffer::new(MseBufferConfig::with_limits(8192, 2))
        .expect("create 2-frame MSE buffer");
    let _ = tiny_buf
        .append_init_segment(&AV1_CMAF_6_FRAMES[..805])
        .expect("init segment");
    // Fragments 0 and 1 fit (offsets 805..1130).
    let _ = tiny_buf
        .append_buffer(&AV1_CMAF_6_FRAMES[805..1130], false)
        .expect("first two fragments fit");
    assert_eq!(tiny_buf.video_sample_count(), 2);
    // Fragment 2 (1130..1298) exceeds max_coded_frames = 2 and fails cleanly.
    assert!(matches!(
        tiny_buf.append_buffer(&AV1_CMAF_6_FRAMES[1130..1298], false),
        Err(StreamingError::QuotaExceeded { .. })
    ));
    assert_eq!(tiny_buf.video_sample_count(), 2);

    pipeline.shutdown(&compositor).expect("clean shutdown");
}

fn bgra_pixel(bgra: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let offset = usize::try_from((y * width + x) * 4).expect("bgra offset fits usize");
    [
        bgra[offset],
        bgra[offset + 1],
        bgra[offset + 2],
        bgra[offset + 3],
    ]
}

fn assert_expected_bgra_frame(bgra: &[u8], frame_index: usize) {
    let bg = bgra_pixel(bgra, 64, 2, 2);
    assert_eq!(bg[3], 255, "frame {frame_index} alpha must be opaque");
    match frame_index {
        0 => assert!(
            bg[2] > 200 && bg[1] < 40 && bg[0] < 40,
            "frame 0 BGRA should be red, got {bg:?}"
        ),
        1 => assert!(
            bg[1] > 200 && bg[2] < 80 && bg[0] < 40,
            "frame 1 BGRA should be green, got {bg:?}"
        ),
        2 => assert!(
            bg[0] > 200 && bg[2] < 40 && bg[1] < 40,
            "frame 2 BGRA should be blue, got {bg:?}"
        ),
        3 => assert!(
            bg[2] > 200 && bg[1] > 200 && bg[0] < 60,
            "frame 3 BGRA should be yellow, got {bg:?}"
        ),
        4 => assert!(
            bg[1] > 200 && bg[0] > 200 && bg[2] < 60,
            "frame 4 BGRA should be cyan, got {bg:?}"
        ),
        5 => assert!(
            bg[2] > 200 && bg[0] > 200 && bg[1] < 60,
            "frame 5 BGRA should be magenta, got {bg:?}"
        ),
        other => panic!("unexpected frame index {other}"),
    }
    let white_centers = [8_u32, 18, 28, 38, 48, 56];
    let white = bgra_pixel(bgra, 64, white_centers[frame_index], 32);
    assert!(
        white[0] > 220 && white[1] > 220 && white[2] > 220 && white[3] == 255,
        "frame {frame_index} moving white bar at x={} should be bright white, got {white:?}",
        white_centers[frame_index]
    );
}

#[test]
fn seek_resolves_on_the_last_buffered_picture_without_waiting_for_its_successor() {
    let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
    // No declared duration yet. The buffered end must not clamp a seek.
    // First two complete fragments, shifted to the opening playback position.
    let (opening, tail) = AV1_CMAF_6_FRAMES.split_at(1130);
    session.set_timestamp_offset(1, 2.18);
    let appended = session.append_bytes(1, opening);
    assert!(appended.ok, "{}", appended.error_message);
    session.seek(2.19);
    let initial = session.tick_and_state();
    session.seek(7.19);
    session.play();
    let _ = session.advance_manual_clock(Duration::from_secs(10));
    let waiting = session.tick_and_state();
    assert_eq!(
        Duration::from_secs_f64(waiting.current_time_s),
        Duration::from_millis(7190)
    );
    assert!(waiting.ready_state < READY_STATE_HAVE_CURRENT_DATA);
    assert_eq!(waiting.frame_sequence, initial.frame_sequence);

    // The third fragment spans [7.166..., 7.2). No later picture or EOS
    // is available to signal that the target picture has arrived.
    session.set_timestamp_offset(1, 7.1);
    let (target, rest) = tail.split_at(1298 - 1130);
    let appended = session.append_bytes(1, target);
    assert!(appended.ok, "{}", appended.error_message);
    let sought = session.tick_and_state();
    assert!(sought.frame_sequence > waiting.frame_sequence, "{sought:?}");
    let mut bgra = vec![0; 64 * 64 * 4];
    assert!(session.copy_current_frame_bgra(&mut bgra).copied);
    assert_expected_bgra_frame(&bgra, 2);

    let appended = session.append_bytes(1, rest);
    assert!(appended.ok, "{}", appended.error_message);
    let _ = session.advance_manual_clock(Duration::from_millis(20));
    let resumed = session.tick_and_state();
    assert!(resumed.current_time_s > sought.current_time_s);
    assert!(session.copy_current_frame_bgra(&mut bgra).copied);
    assert_expected_bgra_frame(&bgra, 3);
}

#[test]
fn seek_waits_for_a_missing_fragment_between_buffered_ranges() {
    let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
    session.set_duration(60.0);
    // Leave the third picture out, then append the rest of the stream.
    let (opening, tail) = AV1_CMAF_6_FRAMES.split_at(1130);
    let (missing, future) = tail.split_at(1298 - 1130);
    for bytes in [opening, future] {
        let appended = session.append_bytes(1, bytes);
        assert!(appended.ok, "{}", appended.error_message);
    }
    assert_eq!(session.buffered_ranges().len(), 2);
    let initial = session.tick_and_state();
    session.seek(0.08);
    session.play();
    let _ = session.advance_manual_clock(Duration::from_secs(10));
    let waiting = session.tick_and_state();
    assert_eq!(
        Duration::from_secs_f64(waiting.current_time_s),
        Duration::from_millis(80)
    );
    assert_eq!(waiting.frame_sequence, initial.frame_sequence);
    // Reaching the stream end does not fill an internal gap. MSE can
    // reopen on a subsequent append of the missing fragment.
    session.end_of_stream();
    let gap = session.tick_and_state();
    assert_eq!(gap.frame_sequence, initial.frame_sequence);
    assert!(gap.ready_state < READY_STATE_HAVE_CURRENT_DATA);
    let appended = session.append_bytes(1, missing);
    assert!(appended.ok, "{}", appended.error_message);
    let sought = session.tick_and_state();
    assert!(sought.frame_sequence > initial.frame_sequence);
    let mut bgra = vec![0; 64 * 64 * 4];
    assert!(session.copy_current_frame_bgra(&mut bgra).copied);
    assert_expected_bgra_frame(&bgra, 2);
    let _ = session.advance_manual_clock(Duration::from_millis(34));
    session.tick_and_state();
    assert!(session.copy_current_frame_bgra(&mut bgra).copied);
    assert_expected_bgra_frame(&bgra, 3);

    session.pause();
    session.seek(0.18);
    assert_eq!(
        session.tick_and_state().ready_state,
        READY_STATE_HAVE_CURRENT_DATA
    );
    assert!(session.copy_current_frame_bgra(&mut bgra).copied);
    assert_expected_bgra_frame(&bgra, 5);
}

#[test]
fn paused_seek_reselects_a_removed_fragment_after_the_stream_reopens() {
    let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
    session.set_duration(1.0);
    // First two pictures, the third picture, and the rest of the stream.
    let (opening, tail) = AV1_CMAF_6_FRAMES.split_at(1130);
    let (target, future) = tail.split_at(1298 - 1130);
    assert!(session.append_bytes(1, opening).ok);
    let initial = session.tick_and_state();
    session.seek(0.08);
    assert!(session.append_bytes(1, target).ok);
    // Removing even the last part of the coded frame discards the picture.
    session.remove_range(1, 0.085, 0.09);
    assert!(session.append_bytes(1, future).ok);
    session.end_of_stream();
    let waiting = session.tick_and_state();
    assert!(session.is_seeking() && waiting.paused);
    assert_eq!(waiting.frame_sequence, initial.frame_sequence);
    assert_eq!(waiting.error_message, "");

    session.set_timestamp_offset(1, 0.005);
    assert!(session.append_bytes(1, target).ok);
    let sought = session.tick_and_state();
    assert!(!session.is_seeking() && sought.paused, "{sought:?}");
    assert_eq!(sought.frame_sequence, initial.frame_sequence + 1);
    let mut bgra = vec![0; 64 * 64 * 4];
    assert!(session.copy_current_frame_bgra(&mut bgra).copied);
    assert_expected_bgra_frame(&bgra, 2);
    session.play();
    let _ = session.advance_manual_clock(Duration::from_millis(34));
    session.tick_and_state();
    assert!(session.copy_current_frame_bgra(&mut bgra).copied);
    assert_expected_bgra_frame(&bgra, 3);
}

#[test]
fn paused_seek_respects_adjacent_sample_boundaries_and_movie_end() {
    let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
    session.set_duration(0.2);
    let appended = session.append_bytes(1, AV1_CMAF_6_FRAMES);
    assert!(appended.ok, "{}", appended.error_message);
    let mut bgra = vec![0; 64 * 64 * 4];
    for (target, picture) in [(0.099_999_999, 2), (0.1, 3), (0.2, 5)] {
        session.seek(target);
        let snap = session.tick_and_state();
        assert!(
            snap.paused && snap.ready_state >= READY_STATE_HAVE_CURRENT_DATA,
            "{snap:?}"
        );
        assert!(session.copy_current_frame_bgra(&mut bgra).copied);
        assert_expected_bgra_frame(&bgra, picture);
    }
}

#[test]
fn seek_preserves_partial_cmaf_fragment() {
    let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
    session.set_duration(0.2);
    // Two complete frames and all but the last byte of the third fragment.
    let (prefix, suffix) = AV1_CMAF_6_FRAMES.split_at(1298 - 1);
    let first = session.append_bytes(1, prefix);
    assert!(first.ok, "{}", first.error_message);
    let initial = session.tick_and_state();

    // Frame 3 starts at 100 ms and has not arrived yet.
    session.seek(0.101);
    assert_eq!(
        session.tick_and_state().frame_sequence,
        initial.frame_sequence
    );
    let rest = session.append_bytes(1, suffix);
    assert!(rest.ok, "{}", rest.error_message);
    let sought = session.tick_and_state();
    assert!(sought.frame_sequence > initial.frame_sequence);
    let mut bgra = vec![0; 64 * 64 * 4];
    assert!(session.copy_current_frame_bgra(&mut bgra).copied);
    assert_expected_bgra_frame(&bgra, 3);

    session.play();
    let _ = session.advance_manual_clock(Duration::from_millis(34));
    assert!(session.tick_and_state().frame_sequence > sought.frame_sequence);
    assert!(session.copy_current_frame_bgra(&mut bgra).copied);
    assert_expected_bgra_frame(&bgra, 4);
}

#[test]
fn media_player_session_cmaf_mse_moving_bgra_frames_and_controls() {
    assert_eq!(
        probe_media_type_support("video/mp4", "av01.0.04M.08"),
        MEDIA_SUPPORTS_PROBABLY
    );
    assert_eq!(
        probe_media_type_support("video/mp4", ""),
        MEDIA_SUPPORTS_MAYBE
    );
    #[cfg(target_os = "linux")]
    {
        assert_eq!(
            probe_media_type_support("video/mp4", "avc1.64001f"),
            MEDIA_SUPPORTS_NOT
        );
        assert_eq!(
            probe_media_type_support("video/mp4", "hvc1.1.6.L93.B0"),
            MEDIA_SUPPORTS_NOT
        );
    }

    let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
    for chunk in AV1_CMAF_6_FRAMES.chunks(73) {
        let outcome = session.append_bytes(1, chunk);
        assert!(outcome.ok, "chunk append failed: {}", outcome.error_message);
    }
    session.end_of_stream();

    let snap0 = session.tick_and_state();
    assert!(snap0.has_video);
    assert_eq!(snap0.width, 64);
    assert_eq!(snap0.height, 64);
    assert!(snap0.ready_state >= READY_STATE_HAVE_CURRENT_DATA);
    assert_eq!(session.buffered_ranges().len(), 1);
    assert_eq!(session.buffered_ranges_for_track(1).len(), 1);

    // Verify all 6 moving intermediate BGRA frames advance cleanly.
    let mut bgra = vec![0_u8; 64 * 64 * 4];
    let mut last_seq = 0_u64;
    session.play();
    for frame_index in 0..6 {
        if frame_index > 0 {
            let _ = session.advance_manual_clock(Duration::from_millis(34));
        }
        let snap = session.tick_and_state();
        assert!(
            snap.frame_sequence > last_seq,
            "frame {frame_index} must advance frame_sequence ({} -> {})",
            last_seq,
            snap.frame_sequence
        );
        last_seq = snap.frame_sequence;
        let copy = session.copy_current_frame_bgra(&mut bgra);
        assert!(copy.copied);
        assert_eq!(copy.width, 64);
        assert_eq!(copy.height, 64);
        assert_expected_bgra_frame(&bgra, frame_index);
    }

    // Advancing past duration triggers ended state.
    let _ = session.advance_manual_clock(Duration::from_millis(200));
    let ended_snap = session.tick_and_state();
    assert!(ended_snap.ended);
    assert!(ended_snap.paused);
    assert_eq!(ended_snap.ready_state, READY_STATE_HAVE_ENOUGH_DATA);

    // Seeking back to frame 3 (Yellow at 100ms) updates BGRA frame immediately.
    session.seek(0.101);
    let seek_snap = session.tick_and_state();
    assert!(!seek_snap.ended);
    assert!(seek_snap.frame_sequence > last_seq);
    let copy = session.copy_current_frame_bgra(&mut bgra);
    assert!(copy.copied);
    assert_expected_bgra_frame(&bgra, 3);
}

#[test]
fn media_player_session_progressive_mp4_demux_and_bgra_frames() {
    // Repackage the 6 real AV1 keyframes into a progressive (non-fragmented)
    // MP4 using WaterKit's VideoWriter so we exercise the ProgressiveTrackReader
    // path end-to-end without any external binaries.
    let mut source_buf =
        MseSourceBuffer::new(MseBufferConfig::default()).expect("create MSE buffer");
    let _ = source_buf
        .append_buffer(AV1_CMAF_6_FRAMES, false)
        .expect("parse AV1 CMAF");
    let track = source_buf
        .video_track()
        .expect("video track present")
        .clone();
    let config_bytes = track.decoder_configuration();
    // Strip 8-byte `av1C` box header if present (VideoWriter emits its own `av1C` header).
    let raw_av1c = if config_bytes.len() >= 8 && &config_bytes[4..8] == b"av1C" {
        config_bytes[8..].to_vec()
    } else {
        config_bytes.to_vec()
    };

    let temp_path = std::env::temp_dir().join(format!(
        "monel-test-progressive-av1-{}.mp4",
        std::process::id()
    ));
    let mut writer = waterkit_video::VideoWriter::new(
        &temp_path,
        64,
        64,
        30,
        waterkit_video::MuxerCodecType::Av1,
        waterkit_video::VideoColorInfo::default(),
    )
    .expect("create progressive MP4 VideoWriter");
    writer.set_codec_config(raw_av1c);
    while let Some(sample) = source_buf.next_video_sample() {
        writer
            .write_sample(sample.data().as_ref(), sample.is_keyframe())
            .expect("write AV1 sample");
    }
    writer.finish().expect("finish progressive MP4");
    let progressive_bytes = std::fs::read(&temp_path).expect("read progressive MP4");
    let _ = std::fs::remove_file(&temp_path);

    // Feed progressive MP4 bytes in chunks into MediaPlayerSession (track 0).
    let mut session = MediaPlayerSession::with_clock_mode(ClockMode::Manual);
    for chunk in progressive_bytes.chunks(256) {
        let outcome = session.append_bytes(0, chunk);
        assert!(
            outcome.ok,
            "progressive append failed: {}",
            outcome.error_message
        );
    }
    session.end_of_stream();

    let snap = session.tick_and_state();
    assert!(snap.has_video);
    assert_eq!(snap.width, 64);
    assert_eq!(snap.height, 64);
    assert!(snap.duration_s >= 0.19 && snap.duration_s <= 0.25);

    let mut bgra = vec![0_u8; 64 * 64 * 4];
    session.play();
    for frame_index in 0..6 {
        if frame_index > 0 {
            let _ = session.advance_manual_clock(Duration::from_millis(34));
        }
        let _ = session.tick_and_state();
        let copy = session.copy_current_frame_bgra(&mut bgra);
        assert!(copy.copied);
        assert_expected_bgra_frame(&bgra, frame_index);
    }
}
