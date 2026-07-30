//! `WaterKit` media services owned by the Monel `GPUProcess`.

use std::marker::PhantomData;

use waterkit_codec::{
    CodecError, CodecType, DecodePacket, DecodeStream, DecodedFrame, DecodedFrameUploader, Decoder,
    GpuFrame,
};

mod format {
    pub trait Sealed {}
}

/// A codec format with a fixed `WaterKit` backend policy.
pub trait MediaFormat: format::Sealed + Send + 'static {
    /// Concrete `WaterKit` codec selector.
    const CODEC: CodecType;
    /// Stable codec name for tracing.
    const NAME: &'static str;
    /// Backend policy, never a runtime fallback chain.
    const BACKEND_POLICY: &'static str;
}

/// H.264 decoded only by the platform hardware backend.
#[derive(Debug)]
pub struct H264;

/// H.265 decoded only by the platform hardware backend.
#[derive(Debug)]
pub struct H265;

/// AV1 decoded by `WaterKit`'s desktop software implementation where enabled.
#[derive(Debug)]
pub struct Av1;

impl format::Sealed for H264 {}
impl format::Sealed for H265 {}
impl format::Sealed for Av1 {}

impl MediaFormat for H264 {
    const CODEC: CodecType = CodecType::H264;
    const NAME: &'static str = "h264";
    const BACKEND_POLICY: &'static str = "platform-hardware-only";
}

impl MediaFormat for H265 {
    const CODEC: CodecType = CodecType::H265;
    const NAME: &'static str = "h265";
    const BACKEND_POLICY: &'static str = "platform-hardware-only";
}

impl MediaFormat for Av1 {
    const CODEC: CodecType = CodecType::Av1;
    const NAME: &'static str = "av1";
    const BACKEND_POLICY: &'static str = "waterkit-desktop-software";
}

/// A decoder whose codec and backend policy are fixed by its Rust type.
pub struct MediaDecoder<Format: MediaFormat> {
    decoder: Decoder,
    format: PhantomData<fn() -> Format>,
}

impl<Format: MediaFormat> MediaDecoder<Format> {
    /// Creates the exact `WaterKit` decoder selected by `Format`.
    ///
    /// H.264 and H.265 never attempt a software path. A missing hardware
    /// decoder is returned as `WaterKit`'s typed error.
    ///
    /// # Errors
    ///
    /// Returns the exact codec initialization or unsupported error produced by
    /// `WaterKit`.
    pub fn new(configuration: Option<&[u8]>, width: u32, height: u32) -> Result<Self, CodecError> {
        tracing::info!(
            codec = Format::NAME,
            backend_policy = Format::BACKEND_POLICY,
            width,
            height,
            "creating WaterKit decoder"
        );
        let decoder = Decoder::new(Format::CODEC, configuration, width, height)?;
        Ok(Self {
            decoder,
            format: PhantomData,
        })
    }

    /// Decodes one timestamped access unit.
    pub fn decode(&mut self, packet: DecodePacket<'_>) -> DecodeStream {
        self.decoder.decode(packet)
    }
}

/// Uploads `WaterKit` decoded frames into the caller-owned Monel wgpu device.
///
/// This type cannot create a second device, so Vello and media necessarily use
/// the same `wgpu` type and device contract.
#[derive(Default)]
pub struct SharedDeviceFrameUploader {
    uploader: DecodedFrameUploader,
}

impl SharedDeviceFrameUploader {
    /// Creates an uploader without allocating GPU resources.
    pub fn new() -> Self {
        Self {
            uploader: DecodedFrameUploader::new(),
        }
    }

    /// Uploads or imports one frame using the shared Monel device and queue.
    pub fn upload(
        &mut self,
        frame: DecodedFrame,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> GpuFrame {
        self.uploader.upload(frame, device, queue)
    }
}
