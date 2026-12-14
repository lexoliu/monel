//! Streaming HTTP `Content-Encoding` decompression (`gzip`, `x-gzip`,
//! `deflate`, `br`, `zstd`, and chained encodings).
//!
//! All codecs are 100% pure Rust (`flate2` with `miniz_oxide`, `brotli`, and
//! `ruzstd`) and decode incrementally without buffering whole response bodies.

use std::{
    fmt::{self, Debug, Formatter},
    io::Write,
};

use bytes::{Buf, Bytes, BytesMut};
use flate2::write::{DeflateDecoder, GzDecoder, ZlibDecoder};
use hyper::{HeaderMap, Method, StatusCode, header};
use ruzstd::decoding::{
    FrameDecoder,
    errors::{FrameDecoderError, ReadFrameHeaderError},
};
use thiserror::Error;

/// Default `Accept-Encoding` header value advertised when the caller did not
/// specify one.
pub const DEFAULT_ACCEPT_ENCODING: &str = "gzip, deflate, br, zstd";

/// Maximum chained `Content-Encoding` layers accepted on a single response.
const MAX_CONTENT_ENCODING_LAYERS: usize = 8;

/// Maximum Zstandard window size accepted during decoding (128 MiB).
const MAX_ZSTD_WINDOW_SIZE: u64 = 128 * 1024 * 1024;

/// Scratch output chunk size for incremental Zstandard decoding.
const ZSTD_DECODE_CHUNK_SIZE: usize = 32 * 1024;

/// Supported HTTP content codings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentEncoding {
    /// RFC 1952 gzip (`gzip` or `x-gzip`).
    Gzip,
    /// RFC 1950 zlib-wrapped deflate or RFC 1951 raw deflate (`deflate`).
    Deflate,
    /// RFC 7932 Brotli (`br`).
    Brotli,
    /// RFC 8878 Zstandard (`zstd`).
    Zstd,
}

impl ContentEncoding {
    /// Returns the canonical token name for diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gzip => "gzip",
            Self::Deflate => "deflate",
            Self::Brotli => "br",
            Self::Zstd => "zstd",
        }
    }
}

/// Fail-fast errors produced while parsing or decoding `Content-Encoding`.
#[derive(Debug, Error)]
pub enum ContentEncodingError {
    /// `Content-Encoding` header contains non-ASCII bytes.
    #[error("Content-Encoding header is not valid ASCII")]
    InvalidHeader,
    /// Response declares an unsupported content coding.
    #[error("unsupported Content-Encoding `{0}`")]
    UnsupportedEncoding(String),
    /// Response chains more content codings than the safety limit allows.
    #[error("Content-Encoding chain depth {found} exceeds maximum {max}")]
    TooManyLayers {
        /// Number of non-identity codings declared.
        found: usize,
        /// Configured upper bound.
        max: usize,
    },
    /// Compressed payload is malformed, corrupt, or truncated.
    #[error("failed to decode {encoding} response body: {detail}")]
    Decode {
        /// Coding whose decoder failed.
        encoding: &'static str,
        /// Human-readable decoder diagnostic.
        detail: String,
    },
}

/// Inserts the default `Accept-Encoding` header on a request when none is set.
pub fn apply_default_accept_encoding(headers: &mut HeaderMap) {
    if !headers.contains_key(header::ACCEPT_ENCODING) {
        headers.insert(
            header::ACCEPT_ENCODING,
            header::HeaderValue::from_static(DEFAULT_ACCEPT_ENCODING),
        );
    }
}

/// Parses all `Content-Encoding` response headers in application order.
///
/// `identity` and empty tokens are skipped. Unknown tokens fail fast with
/// [`ContentEncodingError::UnsupportedEncoding`].
///
/// # Errors
///
/// Returns [`ContentEncodingError`] for non-ASCII headers, unsupported codings,
/// or excessive chaining depth.
pub fn parse_content_encodings(
    headers: &HeaderMap,
) -> Result<Vec<ContentEncoding>, ContentEncodingError> {
    let mut encodings = Vec::new();
    for value in headers.get_all(header::CONTENT_ENCODING) {
        let text = value
            .to_str()
            .map_err(|_| ContentEncodingError::InvalidHeader)?;
        for token in text.split(',') {
            let normalized = token.trim();
            if normalized.is_empty() || normalized.eq_ignore_ascii_case("identity") {
                continue;
            }
            let coding = if normalized.eq_ignore_ascii_case("gzip")
                || normalized.eq_ignore_ascii_case("x-gzip")
            {
                ContentEncoding::Gzip
            } else if normalized.eq_ignore_ascii_case("deflate") {
                ContentEncoding::Deflate
            } else if normalized.eq_ignore_ascii_case("br") {
                ContentEncoding::Brotli
            } else if normalized.eq_ignore_ascii_case("zstd") {
                ContentEncoding::Zstd
            } else {
                return Err(ContentEncodingError::UnsupportedEncoding(
                    normalized.to_owned(),
                ));
            };
            encodings.push(coding);
            if encodings.len() > MAX_CONTENT_ENCODING_LAYERS {
                return Err(ContentEncodingError::TooManyLayers {
                    found: encodings.len(),
                    max: MAX_CONTENT_ENCODING_LAYERS,
                });
            }
        }
    }
    Ok(encodings)
}

/// Returns whether a response for `request_method` and `status` carries a body
/// eligible for `Content-Encoding` decoding.
pub fn response_may_have_body(request_method: &Method, status: StatusCode) -> bool {
    request_method != Method::HEAD
        && !status.is_informational()
        && status != StatusCode::NO_CONTENT
        && status != StatusCode::NOT_MODIFIED
}

/// Prepares response headers and constructs a streaming [`ContentDecoder`] when
/// the response has a non-identity `Content-Encoding` and may carry a body.
///
/// When decoding is active, `Content-Encoding` and `Content-Length` are removed
/// from `headers` because their values describe the compressed wire payload.
///
/// # Errors
///
/// Returns [`ContentEncodingError`] when the `Content-Encoding` header is
/// malformed or names an unsupported coding.
pub fn prepare_response_decoder(
    request_method: &Method,
    status: StatusCode,
    headers: &mut HeaderMap,
) -> Result<Option<ContentDecoder>, ContentEncodingError> {
    if !response_may_have_body(request_method, status) {
        return Ok(None);
    }
    let encodings = parse_content_encodings(headers)?;
    if encodings.is_empty() {
        return Ok(None);
    }
    headers.remove(header::CONTENT_ENCODING);
    headers.remove(header::CONTENT_LENGTH);
    Ok(Some(ContentDecoder::new(&encodings)))
}

/// Incremental multi-stage streaming content decoder.
///
/// Decodes chained codings in reverse order of application per RFC 9110
/// Section 8.4 (e.g., `Content-Encoding: gzip, br` decodes `br` first, then
/// pipes its output into `gzip`).
pub struct ContentDecoder {
    stages: Vec<DecoderStage>,
    received_any_bytes: bool,
    finished: bool,
}

impl Debug for ContentDecoder {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ContentDecoder")
            .field("stages", &self.stages.len())
            .field("received_any_bytes", &self.received_any_bytes)
            .field("finished", &self.finished)
            .finish()
    }
}

impl ContentDecoder {
    /// Builds a streaming decoder for `encodings` (in header application order).
    pub fn new(encodings: &[ContentEncoding]) -> Self {
        let stages = encodings
            .iter()
            .rev()
            .copied()
            .map(DecoderStage::new)
            .collect();
        Self {
            stages,
            received_any_bytes: false,
            finished: false,
        }
    }

    /// Feeds one compressed chunk through every stage and returns any
    /// decompressed bytes produced immediately.
    ///
    /// # Errors
    ///
    /// Returns [`ContentEncodingError::Decode`] if any stage encounters corrupt
    /// compressed data.
    pub fn push(&mut self, chunk: &[u8]) -> Result<Bytes, ContentEncodingError> {
        if chunk.is_empty() {
            return Ok(Bytes::new());
        }
        self.received_any_bytes = true;
        let mut current = chunk.to_vec();
        let mut next = Vec::new();
        for stage in &mut self.stages {
            if current.is_empty() {
                break;
            }
            next.clear();
            stage.push(&current, &mut next)?;
            std::mem::swap(&mut current, &mut next);
        }
        Ok(Bytes::from(current))
    }

    /// Finalizes every stage at wire EOF, validating framing/checksums and
    /// flushing any remaining decompressed bytes.
    ///
    /// # Errors
    ///
    /// Returns [`ContentEncodingError::Decode`] if any non-empty stream ended
    /// mid-frame or failed checksum verification.
    pub fn finish(&mut self) -> Result<Bytes, ContentEncodingError> {
        if self.finished {
            return Ok(Bytes::new());
        }
        self.finished = true;
        if !self.received_any_bytes {
            return Ok(Bytes::new());
        }
        let mut current = Vec::new();
        let mut next = Vec::new();
        for stage in &mut self.stages {
            next.clear();
            if !current.is_empty() {
                stage.push(&current, &mut next)?;
            }
            stage.finish(&mut next)?;
            std::mem::swap(&mut current, &mut next);
        }
        Ok(Bytes::from(current))
    }
}

/// Stateful frame-stream adapter applying an optional [`ContentDecoder`] across
/// incremental data frames, trailers, and EOF.
#[derive(Debug)]
pub(crate) struct DecodedFrameState {
    decoder: Option<ContentDecoder>,
    pending_trailers: Option<HeaderMap>,
    wire_eof: bool,
}

/// Result of advancing [`DecodedFrameState`] with one wire event.
pub(crate) enum DecodedStep {
    /// Emit this decoded frame to the caller.
    Emit(crate::NetworkResponseFrame),
    /// Buffered input produced no output yet; read the next wire frame.
    NeedMore,
    /// Response stream reached clean terminal EOF.
    Completed,
}

impl DecodedFrameState {
    pub(crate) const fn new(decoder: Option<ContentDecoder>) -> Self {
        Self {
            decoder,
            pending_trailers: None,
            wire_eof: false,
        }
    }

    /// Checks whether a buffered trailing frame or terminal EOF is ready before
    /// polling the underlying transport again.
    pub(crate) fn take_post_eof(&mut self) -> Option<DecodedStep> {
        if !self.wire_eof {
            return None;
        }
        if let Some(trailers) = self.pending_trailers.take() {
            return Some(DecodedStep::Emit(crate::NetworkResponseFrame::Trailers(
                trailers,
            )));
        }
        Some(DecodedStep::Completed)
    }

    /// Feeds one raw transport frame through the active decoder.
    ///
    /// # Errors
    ///
    /// Returns [`ContentEncodingError`] on corrupt or truncated compressed data.
    pub(crate) fn on_frame(
        &mut self,
        frame: crate::NetworkResponseFrame,
    ) -> Result<DecodedStep, ContentEncodingError> {
        match frame {
            crate::NetworkResponseFrame::Data(chunk) => {
                if let Some(decoder) = self.decoder.as_mut() {
                    let decoded = decoder.push(&chunk)?;
                    if decoded.is_empty() {
                        Ok(DecodedStep::NeedMore)
                    } else {
                        Ok(DecodedStep::Emit(crate::NetworkResponseFrame::Data(
                            decoded,
                        )))
                    }
                } else {
                    Ok(DecodedStep::Emit(crate::NetworkResponseFrame::Data(chunk)))
                }
            }
            crate::NetworkResponseFrame::Trailers(trailers) => {
                if let Some(decoder) = self.decoder.as_mut() {
                    let final_bytes = decoder.finish()?;
                    if !final_bytes.is_empty() {
                        self.pending_trailers = Some(trailers);
                        self.wire_eof = true;
                        return Ok(DecodedStep::Emit(crate::NetworkResponseFrame::Data(
                            final_bytes,
                        )));
                    }
                }
                Ok(DecodedStep::Emit(crate::NetworkResponseFrame::Trailers(
                    trailers,
                )))
            }
        }
    }

    /// Finalizes decoding at wire EOF.
    ///
    /// # Errors
    ///
    /// Returns [`ContentEncodingError`] if the compressed stream ended mid-frame
    /// or failed checksum verification.
    pub(crate) fn on_eof(&mut self) -> Result<DecodedStep, ContentEncodingError> {
        if let Some(decoder) = self.decoder.as_mut() {
            let final_bytes = decoder.finish()?;
            if !final_bytes.is_empty() {
                self.wire_eof = true;
                return Ok(DecodedStep::Emit(crate::NetworkResponseFrame::Data(
                    final_bytes,
                )));
            }
        }
        Ok(DecodedStep::Completed)
    }
}

enum DecoderStage {
    Gzip(GzipStage),
    Deflate(DeflateStage),
    Brotli(Box<BrotliStage>),
    Zstd(Box<ZstdStage>),
}

impl DecoderStage {
    fn new(encoding: ContentEncoding) -> Self {
        match encoding {
            ContentEncoding::Gzip => Self::Gzip(GzipStage::new()),
            ContentEncoding::Deflate => Self::Deflate(DeflateStage::new()),
            ContentEncoding::Brotli => Self::Brotli(Box::new(BrotliStage::new())),
            ContentEncoding::Zstd => Self::Zstd(Box::new(ZstdStage::new())),
        }
    }

    fn push(&mut self, input: &[u8], out: &mut Vec<u8>) -> Result<(), ContentEncodingError> {
        match self {
            Self::Gzip(stage) => stage.push(input, out),
            Self::Deflate(stage) => stage.push(input, out),
            Self::Brotli(stage) => stage.push(input, out),
            Self::Zstd(stage) => stage.push(input, out),
        }
    }

    fn finish(&mut self, out: &mut Vec<u8>) -> Result<(), ContentEncodingError> {
        match self {
            Self::Gzip(stage) => stage.finish(out),
            Self::Deflate(stage) => stage.finish(out),
            Self::Brotli(stage) => stage.finish(out),
            Self::Zstd(stage) => stage.finish(out),
        }
    }
}

struct GzipStage {
    decoder: Option<GzDecoder<Vec<u8>>>,
}

impl GzipStage {
    fn new() -> Self {
        Self {
            decoder: Some(GzDecoder::new(Vec::new())),
        }
    }

    fn push(&mut self, input: &[u8], out: &mut Vec<u8>) -> Result<(), ContentEncodingError> {
        let mut remaining = input;
        while !remaining.is_empty() {
            let decoder = self
                .decoder
                .get_or_insert_with(|| GzDecoder::new(Vec::new()));
            let written = decoder
                .write(remaining)
                .map_err(|error| decode_error("gzip", error))?;
            if written == 0 {
                // Current gzip member completed; finalize it and begin the next
                // concatenated member (RFC 1952 Section 2.2).
                let finished = self
                    .decoder
                    .take()
                    .expect("gzip decoder present while finalizing member");
                let tail = finished
                    .finish()
                    .map_err(|error| decode_error("gzip", error))?;
                out.extend_from_slice(&tail);

                let fresh = self
                    .decoder
                    .get_or_insert_with(|| GzDecoder::new(Vec::new()));
                let next_written = fresh
                    .write(remaining)
                    .map_err(|error| decode_error("gzip", error))?;
                if next_written == 0 {
                    return Err(decode_error("gzip", "decoder stalled on trailing bytes"));
                }
                remaining = &remaining[next_written..];
            } else {
                remaining = &remaining[written..];
            }
            if let Some(decoder) = self.decoder.as_mut() {
                drain_vec(decoder.get_mut(), out);
            }
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<u8>) -> Result<(), ContentEncodingError> {
        if let Some(decoder) = self.decoder.take() {
            let tail = decoder
                .finish()
                .map_err(|error| decode_error("gzip", error))?;
            out.extend_from_slice(&tail);
        }
        Ok(())
    }
}

enum DeflateStage {
    Sniff(Vec<u8>),
    Zlib(Option<ZlibDecoder<Vec<u8>>>),
    Raw(Option<DeflateDecoder<Vec<u8>>>),
}

impl DeflateStage {
    const fn new() -> Self {
        Self::Sniff(Vec::new())
    }

    fn push(&mut self, input: &[u8], out: &mut Vec<u8>) -> Result<(), ContentEncodingError> {
        if let Self::Sniff(sniff) = self {
            sniff.extend_from_slice(input);
            if sniff.len() < 2 {
                return Ok(());
            }
            let buffered = std::mem::take(sniff);
            *self = if is_valid_zlib_header(buffered[0], buffered[1]) {
                Self::Zlib(Some(ZlibDecoder::new(Vec::new())))
            } else {
                Self::Raw(Some(DeflateDecoder::new(Vec::new())))
            };
            return self.push_active(&buffered, out);
        }
        self.push_active(input, out)
    }

    fn push_active(&mut self, input: &[u8], out: &mut Vec<u8>) -> Result<(), ContentEncodingError> {
        match self {
            Self::Zlib(Some(decoder)) => {
                decoder
                    .write_all(input)
                    .map_err(|error| decode_error("deflate", error))?;
                drain_vec(decoder.get_mut(), out);
                Ok(())
            }
            Self::Raw(Some(decoder)) => {
                decoder
                    .write_all(input)
                    .map_err(|error| decode_error("deflate", error))?;
                drain_vec(decoder.get_mut(), out);
                Ok(())
            }
            Self::Sniff(_) | Self::Zlib(None) | Self::Raw(None) => Ok(()),
        }
    }

    fn finish(&mut self, out: &mut Vec<u8>) -> Result<(), ContentEncodingError> {
        if let Self::Sniff(sniff) = self {
            if sniff.is_empty() {
                return Ok(());
            }
            let buffered = std::mem::take(sniff);
            let mut decoder = DeflateDecoder::new(Vec::new());
            decoder
                .write_all(&buffered)
                .map_err(|error| decode_error("deflate", error))?;
            let tail = decoder
                .finish()
                .map_err(|error| decode_error("deflate", error))?;
            out.extend_from_slice(&tail);
            return Ok(());
        }
        match self {
            Self::Zlib(slot) => {
                if let Some(decoder) = slot.take() {
                    let tail = decoder
                        .finish()
                        .map_err(|error| decode_error("deflate", error))?;
                    out.extend_from_slice(&tail);
                }
            }
            Self::Raw(slot) => {
                if let Some(decoder) = slot.take() {
                    let tail = decoder
                        .finish()
                        .map_err(|error| decode_error("deflate", error))?;
                    out.extend_from_slice(&tail);
                }
            }
            Self::Sniff(_) => {}
        }
        Ok(())
    }
}

const fn is_valid_zlib_header(cmf: u8, flg: u8) -> bool {
    let method = cmf & 0x0f;
    let cinfo = cmf >> 4;
    let check = u16::from_be_bytes([cmf, flg]);
    method == 8 && cinfo <= 7 && check.is_multiple_of(31)
}

struct BrotliStage {
    decoder: Option<brotli::DecompressorWriter<Vec<u8>>>,
}

impl BrotliStage {
    fn new() -> Self {
        Self {
            decoder: Some(brotli::DecompressorWriter::new(Vec::new(), 16 * 1024)),
        }
    }

    fn push(&mut self, input: &[u8], out: &mut Vec<u8>) -> Result<(), ContentEncodingError> {
        let Some(decoder) = self.decoder.as_mut() else {
            return Ok(());
        };
        decoder
            .write_all(input)
            .map_err(|error| decode_error("br", error))?;
        decoder.flush().map_err(|error| decode_error("br", error))?;
        drain_vec(decoder.get_mut(), out);
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<u8>) -> Result<(), ContentEncodingError> {
        let Some(decoder) = self.decoder.take() else {
            return Ok(());
        };
        let tail = decoder
            .into_inner()
            .map_err(|_| decode_error("br", "truncated or corrupt Brotli stream"))?;
        out.extend_from_slice(&tail);
        Ok(())
    }
}

struct ZstdStage {
    decoder: FrameDecoder,
    initialized: bool,
    pending: BytesMut,
    scratch: Vec<u8>,
}

impl ZstdStage {
    fn new() -> Self {
        let mut decoder = FrameDecoder::new();
        decoder.set_max_window_size(MAX_ZSTD_WINDOW_SIZE);
        Self {
            decoder,
            initialized: false,
            pending: BytesMut::new(),
            scratch: vec![0_u8; ZSTD_DECODE_CHUNK_SIZE],
        }
    }

    fn push(&mut self, input: &[u8], out: &mut Vec<u8>) -> Result<(), ContentEncodingError> {
        self.pending.extend_from_slice(input);
        self.drive(false, out)
    }

    fn finish(&mut self, out: &mut Vec<u8>) -> Result<(), ContentEncodingError> {
        self.drive(true, out)?;
        if !self.pending.is_empty() || (self.initialized && !self.decoder.is_finished()) {
            return Err(decode_error(
                "zstd",
                "truncated or trailing Zstandard frame",
            ));
        }
        Ok(())
    }

    fn drive(&mut self, eof: bool, out: &mut Vec<u8>) -> Result<(), ContentEncodingError> {
        loop {
            if !self.initialized {
                if self.pending.is_empty() {
                    return Ok(());
                }
                if !self.try_init_frame(eof)? {
                    return Ok(());
                }
            }

            let (consumed, produced) = self
                .decoder
                .decode_from_to(&self.pending, &mut self.scratch)
                .map_err(|error| decode_error("zstd", error))?;
            // Work around ruzstd returning `consumed == 4` without mutating
            // state when fewer than 4 trailing checksum bytes are buffered.
            if consumed > self.pending.len() {
                if produced > 0 {
                    out.extend_from_slice(&self.scratch[..produced]);
                }
                return Ok(());
            }
            if consumed > 0 {
                self.pending.advance(consumed);
            }
            if produced > 0 {
                out.extend_from_slice(&self.scratch[..produced]);
            }

            if self.decoder.is_finished() {
                self.drain_finished_frame(out)?;
                self.initialized = false;
                if self.pending.is_empty() {
                    return Ok(());
                }
                continue;
            }

            if consumed == 0 && produced == 0 {
                return Ok(());
            }
        }
    }

    fn try_init_frame(&mut self, eof: bool) -> Result<bool, ContentEncodingError> {
        let mut cursor: &[u8] = &self.pending;
        match self.decoder.reset(&mut cursor) {
            Ok(()) => {
                let consumed = self.pending.len() - cursor.len();
                self.pending.advance(consumed);
                self.initialized = true;
                Ok(true)
            }
            Err(FrameDecoderError::ReadFrameHeaderError(ReadFrameHeaderError::SkipFrame {
                length,
                ..
            })) => {
                let skip_total = usize::try_from(length)
                    .ok()
                    .and_then(|len| len.checked_add(8))
                    .ok_or_else(|| decode_error("zstd", "skippable frame length overflow"))?;
                if self.pending.len() < skip_total {
                    if eof {
                        return Err(decode_error("zstd", "truncated skippable Zstandard frame"));
                    }
                    return Ok(false);
                }
                self.pending.advance(skip_total);
                Ok(false)
            }
            Err(FrameDecoderError::ReadFrameHeaderError(
                ReadFrameHeaderError::MagicNumberReadError(_)
                | ReadFrameHeaderError::FrameDescriptorReadError(_)
                | ReadFrameHeaderError::WindowDescriptorReadError(_)
                | ReadFrameHeaderError::DictionaryIdReadError(_)
                | ReadFrameHeaderError::FrameContentSizeReadError(_),
            )) if !eof => Ok(false),
            Err(error) => Err(decode_error("zstd", error)),
        }
    }

    fn drain_finished_frame(&mut self, out: &mut Vec<u8>) -> Result<(), ContentEncodingError> {
        loop {
            let (_, produced) = self
                .decoder
                .decode_from_to(&[], &mut self.scratch)
                .map_err(|error| decode_error("zstd", error))?;
            if produced == 0 {
                break;
            }
            out.extend_from_slice(&self.scratch[..produced]);
        }
        if let (Some(expected), Some(actual)) = (
            self.decoder.get_checksum_from_data(),
            self.decoder.get_calculated_checksum(),
        ) && expected != actual
        {
            return Err(decode_error(
                "zstd",
                format!("checksum mismatch: expected {expected:#010x}, computed {actual:#010x}"),
            ));
        }
        Ok(())
    }
}

fn drain_vec(source: &mut Vec<u8>, target: &mut Vec<u8>) {
    if !source.is_empty() {
        target.extend_from_slice(source);
        source.clear();
    }
}

fn decode_error(encoding: &'static str, detail: impl fmt::Display) -> ContentEncodingError {
    ContentEncodingError::Decode {
        encoding,
        detail: detail.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use flate2::{
        Compression,
        write::{DeflateEncoder, GzEncoder, ZlibEncoder},
    };
    use hyper::{HeaderMap, Method, StatusCode, header};

    use super::{
        ContentDecoder, ContentEncoding, ContentEncodingError, DEFAULT_ACCEPT_ENCODING,
        apply_default_accept_encoding, parse_content_encodings, prepare_response_decoder,
    };

    fn gzip_compress(data: &[u8]) -> Vec<u8> {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(data).expect("gzip write");
        encoder.finish().expect("gzip finish")
    }

    fn zlib_compress(data: &[u8]) -> Vec<u8> {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(data).expect("zlib write");
        encoder.finish().expect("zlib finish")
    }

    fn raw_deflate_compress(data: &[u8]) -> Vec<u8> {
        let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(data).expect("deflate write");
        encoder.finish().expect("deflate finish")
    }

    fn brotli_compress(data: &[u8]) -> Vec<u8> {
        let mut output = Vec::new();
        {
            let mut encoder = brotli::CompressorWriter::new(&mut output, 4096, 4, 22);
            encoder.write_all(data).expect("brotli write");
        }
        output
    }

    fn zstd_compress(data: &[u8]) -> Vec<u8> {
        ruzstd::encoding::compress_to_vec(
            std::io::Cursor::new(data),
            ruzstd::encoding::CompressionLevel::Fastest,
        )
    }

    fn decode_in_small_chunks(
        encodings: &[ContentEncoding],
        compressed: &[u8],
        chunk_size: usize,
    ) -> Result<Vec<u8>, ContentEncodingError> {
        let mut decoder = ContentDecoder::new(encodings);
        let mut out = Vec::new();
        for chunk in compressed.chunks(chunk_size) {
            out.extend_from_slice(&decoder.push(chunk)?);
        }
        out.extend_from_slice(&decoder.finish()?);
        Ok(out)
    }

    #[test]
    fn default_accept_encoding_is_added_only_when_absent() {
        let mut headers = HeaderMap::new();
        apply_default_accept_encoding(&mut headers);
        assert_eq!(
            headers
                .get(header::ACCEPT_ENCODING)
                .and_then(|value| value.to_str().ok()),
            Some(DEFAULT_ACCEPT_ENCODING)
        );

        let mut custom = HeaderMap::new();
        custom.insert(header::ACCEPT_ENCODING, "identity".parse().expect("header"));
        apply_default_accept_encoding(&mut custom);
        assert_eq!(
            custom
                .get(header::ACCEPT_ENCODING)
                .and_then(|value| value.to_str().ok()),
            Some("identity")
        );
    }

    #[test]
    fn parses_single_multiple_and_unsupported_content_encodings() {
        let mut headers = HeaderMap::new();
        headers.append(
            header::CONTENT_ENCODING,
            "gzip, br".parse().expect("header"),
        );
        headers.append(
            header::CONTENT_ENCODING,
            "identity, X-GZIP, zstd, deflate".parse().expect("header"),
        );
        let parsed = parse_content_encodings(&headers).expect("parse encodings");
        assert_eq!(
            parsed,
            vec![
                ContentEncoding::Gzip,
                ContentEncoding::Brotli,
                ContentEncoding::Gzip,
                ContentEncoding::Zstd,
                ContentEncoding::Deflate,
            ]
        );

        let mut bad = HeaderMap::new();
        bad.insert(header::CONTENT_ENCODING, "lzma".parse().expect("header"));
        assert!(matches!(
            parse_content_encodings(&bad),
            Err(ContentEncodingError::UnsupportedEncoding(ref token)) if token == "lzma"
        ));
    }

    #[test]
    fn streaming_decodes_gzip_multimember_deflate_brotli_zstd_and_chained() {
        let payload = b"<!DOCTYPE html><html><body>Monel streaming content decoding test payload 0123456789!</body></html>"
            .repeat(64);

        // Single-member and multi-member gzip.
        let gz = gzip_compress(&payload);
        assert_eq!(
            decode_in_small_chunks(&[ContentEncoding::Gzip], &gz, 7).expect("gzip"),
            payload
        );
        let mut multi_gz = gzip_compress(b"first-member-");
        multi_gz.extend_from_slice(&gzip_compress(b"second-member"));
        assert_eq!(
            decode_in_small_chunks(&[ContentEncoding::Gzip], &multi_gz, 5).expect("multi gzip"),
            b"first-member-second-member"
        );

        // RFC 1950 zlib-wrapped deflate and RFC 1951 raw deflate.
        let zlib = zlib_compress(&payload);
        assert_eq!(
            decode_in_small_chunks(&[ContentEncoding::Deflate], &zlib, 11).expect("zlib deflate"),
            payload
        );
        let raw = raw_deflate_compress(&payload);
        assert_eq!(
            decode_in_small_chunks(&[ContentEncoding::Deflate], &raw, 11).expect("raw deflate"),
            payload
        );

        // Brotli.
        let br = brotli_compress(&payload);
        assert_eq!(
            decode_in_small_chunks(&[ContentEncoding::Brotli], &br, 13).expect("brotli"),
            payload
        );

        // Zstandard (single and concatenated frames).
        let zst = zstd_compress(&payload);
        assert_eq!(
            decode_in_small_chunks(&[ContentEncoding::Zstd], &zst, 17).expect("zstd"),
            payload
        );
        let mut multi_zst = zstd_compress(b"frame-one-");
        multi_zst.extend_from_slice(&zstd_compress(b"frame-two"));
        assert_eq!(
            decode_in_small_chunks(&[ContentEncoding::Zstd], &multi_zst, 3).expect("multi zstd"),
            b"frame-one-frame-two"
        );

        // Chained encodings: server applies gzip then br -> Content-Encoding: gzip, br.
        let chained = brotli_compress(&gzip_compress(&payload));
        assert_eq!(
            decode_in_small_chunks(
                &[ContentEncoding::Gzip, ContentEncoding::Brotli],
                &chained,
                9
            )
            .expect("chained gzip+br"),
            payload
        );
    }

    #[test]
    fn corrupt_or_truncated_compressed_payloads_fail_with_typed_error() {
        let garbage = b"this is definitely not compressed bytes at all";
        for coding in [
            ContentEncoding::Gzip,
            ContentEncoding::Deflate,
            ContentEncoding::Brotli,
            ContentEncoding::Zstd,
        ] {
            let err = decode_in_small_chunks(&[coding], garbage, 8)
                .expect_err("corrupt payload must fail");
            assert!(matches!(err, ContentEncodingError::Decode { .. }));
        }

        // Truncated gzip stream must fail at finish().
        let full_gz = gzip_compress(b"hello world from monel");
        let truncated_gz = &full_gz[..full_gz.len() - 4];
        assert!(matches!(
            decode_in_small_chunks(&[ContentEncoding::Gzip], truncated_gz, 4),
            Err(ContentEncodingError::Decode {
                encoding: "gzip",
                ..
            })
        ));

        // Truncated zstd stream must fail at finish().
        let full_zst = zstd_compress(b"hello zstd from monel");
        let truncated_zst = &full_zst[..full_zst.len() - 2];
        assert!(matches!(
            decode_in_small_chunks(&[ContentEncoding::Zstd], truncated_zst, 4),
            Err(ContentEncodingError::Decode {
                encoding: "zstd",
                ..
            })
        ));
    }

    #[test]
    fn prepare_response_decoder_strips_headers_and_skips_bodyless_responses() {
        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_ENCODING, "gzip".parse().expect("ce"));
        headers.insert(header::CONTENT_LENGTH, "123".parse().expect("cl"));
        let decoder = prepare_response_decoder(&Method::GET, StatusCode::OK, &mut headers)
            .expect("decoder")
            .expect("active decoder");
        assert!(!headers.contains_key(header::CONTENT_ENCODING));
        assert!(!headers.contains_key(header::CONTENT_LENGTH));
        drop(decoder);

        // HEAD / 204 / 304 must not install a decoder or strip headers.
        for (method, status) in [
            (Method::HEAD, StatusCode::OK),
            (Method::GET, StatusCode::NO_CONTENT),
            (Method::GET, StatusCode::NOT_MODIFIED),
        ] {
            let mut h = HeaderMap::new();
            h.insert(header::CONTENT_ENCODING, "gzip".parse().expect("ce"));
            assert!(
                prepare_response_decoder(&method, status, &mut h)
                    .expect("ok")
                    .is_none()
            );
            assert!(h.contains_key(header::CONTENT_ENCODING));
        }
    }
}
