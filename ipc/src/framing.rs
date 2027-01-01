//! Length-prefixed `MessagePack` transport framing (`IpcEnvelope<T>`) with
//! synchronous and asynchronous readers/writers.
//!
//! Wire format:
//! - 4-byte little-endian unsigned `u32` byte length (`1..=max_message_bytes`)
//! - `MessagePack` named-map payload (`{"version": u32, "seq": u64, "payload": ...}`)

use std::io::{Read, Write};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::error::IpcError;
use crate::{MAX_MESSAGE_BYTES, PROTOCOL_VERSION, Validate};

/// Versioned, sequenced wire envelope wrapping every IPC message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IpcEnvelope<T> {
    /// Wire protocol version (must equal [`PROTOCOL_VERSION`]).
    pub version: u32,
    /// Monotonic sequence number within one stream direction.
    pub seq: u64,
    /// Typed message payload.
    pub payload: T,
}

impl<T> IpcEnvelope<T> {
    /// Wraps `payload` in a [`PROTOCOL_VERSION`] envelope with sequence number `seq`.
    pub const fn new(seq: u64, payload: T) -> Self {
        Self {
            version: PROTOCOL_VERSION,
            seq,
            payload,
        }
    }
}

/// Lightweight header peeked before full payload deserialization so protocol
/// version mismatches are reported accurately even if a future version changes
/// payload schemas.
#[derive(Debug, Deserialize)]
struct EnvelopeVersionHeader {
    version: u32,
}

fn validate_limit(max_bytes: usize) -> Result<usize, IpcError> {
    if max_bytes == 0 || max_bytes > MAX_MESSAGE_BYTES {
        return Err(IpcError::InvalidFrameLimit {
            limit: max_bytes,
            max: MAX_MESSAGE_BYTES,
        });
    }
    Ok(max_bytes)
}

fn validate_frame_len(raw_len: u32, max_bytes: usize) -> Result<usize, IpcError> {
    let len = raw_len as usize;
    if len == 0 {
        return Err(IpcError::EmptyFrame);
    }
    if len > max_bytes {
        return Err(IpcError::FrameTooLarge {
            len,
            max: max_bytes,
        });
    }
    Ok(len)
}

/// Encodes and validates an [`IpcEnvelope`] into a named-map `MessagePack` payload
/// (without the 4-byte length prefix).
///
/// # Errors
///
/// Returns [`IpcError`] on version mismatch, payload validation failure,
/// serialization failure, or when the encoded payload exceeds `max_bytes`.
pub fn encode_envelope_with_limit<T>(
    envelope: &IpcEnvelope<T>,
    max_bytes: usize,
) -> Result<Vec<u8>, IpcError>
where
    T: Serialize + Validate,
{
    let mut buffer = EncodeBuffer(Vec::new());
    encode_payload(&mut buffer, envelope, max_bytes)?;
    Ok(buffer.0)
}

// Keep allocation failures fallible as in rmp_serde::to_vec_named while
// allowing the serializer to append directly after a frame header.
struct EncodeBuffer(Vec<u8>);

impl Write for EncodeBuffer {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0
            .try_reserve(bytes.len())
            .map_err(|_| std::io::ErrorKind::OutOfMemory)?;
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn encode_payload<T>(
    buffer: &mut EncodeBuffer,
    envelope: &IpcEnvelope<T>,
    max_bytes: usize,
) -> Result<u32, IpcError>
where
    T: Serialize + Validate,
{
    let max_bytes = validate_limit(max_bytes)?;
    if envelope.version != PROTOCOL_VERSION {
        return Err(IpcError::UnsupportedVersion {
            expected: PROTOCOL_VERSION,
            actual: envelope.version,
        });
    }
    envelope.payload.validate()?;
    let start = buffer.0.len();
    rmp_serde::encode::write_named(buffer, envelope)?;
    let len = buffer.0.len() - start;
    let raw_len = u32::try_from(len).map_err(|_| IpcError::FrameTooLarge {
        len,
        max: max_bytes,
    })?;
    validate_frame_len(raw_len, max_bytes)?;
    Ok(raw_len)
}

fn encode_frame<T>(envelope: &IpcEnvelope<T>, max_bytes: usize) -> Result<Vec<u8>, IpcError>
where
    T: Serialize + Validate,
{
    let mut buffer = EncodeBuffer(Vec::new());
    buffer.write_all(&0_u32.to_le_bytes())?;
    let len = encode_payload(&mut buffer, envelope, max_bytes)?;
    buffer.0[..size_of::<u32>()].copy_from_slice(&len.to_le_bytes());
    Ok(buffer.0)
}

/// Decodes and validates a `MessagePack` payload slice into an [`IpcEnvelope`].
///
/// Enforces length bounds, protocol version check before full schema decode,
/// `MessagePack` well-formedness, and payload semantic validation.
///
/// # Errors
///
/// Returns [`IpcError`] if the frame is empty, oversized, malformed, has an
/// unsupported version, or fails payload validation.
pub fn decode_envelope_with_limit<T>(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<IpcEnvelope<T>, IpcError>
where
    T: DeserializeOwned + Validate,
{
    let max_bytes = validate_limit(max_bytes)?;
    if bytes.is_empty() {
        return Err(IpcError::EmptyFrame);
    }
    if bytes.len() > max_bytes {
        return Err(IpcError::FrameTooLarge {
            len: bytes.len(),
            max: max_bytes,
        });
    }
    let header: EnvelopeVersionHeader = rmp_serde::from_slice(bytes)?;
    if header.version != PROTOCOL_VERSION {
        return Err(IpcError::UnsupportedVersion {
            expected: PROTOCOL_VERSION,
            actual: header.version,
        });
    }
    let envelope: IpcEnvelope<T> = rmp_serde::from_slice(bytes)?;
    if envelope.version != PROTOCOL_VERSION {
        return Err(IpcError::UnsupportedVersion {
            expected: PROTOCOL_VERSION,
            actual: envelope.version,
        });
    }
    envelope.payload.validate()?;
    Ok(envelope)
}

/// Writes one length-prefixed frame synchronously using [`MAX_MESSAGE_BYTES`].
///
/// # Errors
///
/// Returns [`IpcError`] on validation, encoding, size-limit, or I/O errors.
pub fn write_frame<W, T>(writer: &mut W, envelope: &IpcEnvelope<T>) -> Result<(), IpcError>
where
    W: Write,
    T: Serialize + Validate,
{
    write_frame_with_limit(writer, envelope, MAX_MESSAGE_BYTES)
}

/// Writes one length-prefixed frame synchronously with an explicit maximum payload size.
///
/// # Errors
///
/// Returns [`IpcError`] on invalid limit, validation, encoding, size-limit, or I/O errors.
pub fn write_frame_with_limit<W, T>(
    writer: &mut W,
    envelope: &IpcEnvelope<T>,
    max_bytes: usize,
) -> Result<(), IpcError>
where
    W: Write,
    T: Serialize + Validate,
{
    let frame = encode_frame(envelope, max_bytes)?;
    writer.write_all(&frame)?;
    writer.flush()?;
    Ok(())
}

/// Reads and validates one length-prefixed frame synchronously using [`MAX_MESSAGE_BYTES`].
///
/// # Errors
///
/// Returns [`IpcError`] on clean EOF ([`IpcError::ConnectionClosed`]), truncated
/// input, zero/oversized length (rejected before buffer allocation), wrong protocol
/// version, malformed `MessagePack`, or payload validation failure.
pub fn read_frame<R, T>(reader: &mut R) -> Result<IpcEnvelope<T>, IpcError>
where
    R: Read,
    T: DeserializeOwned + Validate,
{
    read_frame_with_limit(reader, MAX_MESSAGE_BYTES)
}

/// Reads and validates one length-prefixed frame synchronously with an explicit
/// maximum payload size (`1..=MAX_MESSAGE_BYTES`).
///
/// # Errors
///
/// Returns [`IpcError`] on invalid limit, EOF, truncation, oversized frame,
/// wrong version, decode error, or payload validation error.
pub fn read_frame_with_limit<R, T>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<IpcEnvelope<T>, IpcError>
where
    R: Read,
    T: DeserializeOwned + Validate,
{
    let max_bytes = validate_limit(max_bytes)?;
    let mut len_buf = [0_u8; 4];
    let mut read_so_far = 0;
    while read_so_far < 4 {
        match reader.read(&mut len_buf[read_so_far..]) {
            Ok(0) => {
                return if read_so_far == 0 {
                    Err(IpcError::ConnectionClosed)
                } else {
                    Err(IpcError::TruncatedFrame)
                };
            }
            Ok(n) => read_so_far += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => return Err(IpcError::Io(err)),
        }
    }

    let raw_len = u32::from_le_bytes(len_buf);
    let len = validate_frame_len(raw_len, max_bytes)?;

    let mut payload = vec![0_u8; len];
    if let Err(err) = reader.read_exact(&mut payload) {
        return if err.kind() == std::io::ErrorKind::UnexpectedEof {
            Err(IpcError::TruncatedFrame)
        } else {
            Err(IpcError::Io(err))
        };
    }

    decode_envelope_with_limit(&payload, max_bytes)
}

/// Writes one length-prefixed frame asynchronously using [`MAX_MESSAGE_BYTES`].
///
/// # Errors
///
/// Returns [`IpcError`] on validation, encoding, size-limit, or I/O errors.
pub async fn write_frame_async<W, T>(
    writer: &mut W,
    envelope: &IpcEnvelope<T>,
) -> Result<(), IpcError>
where
    W: AsyncWrite + Unpin,
    T: Serialize + Validate,
{
    write_frame_async_with_limit(writer, envelope, MAX_MESSAGE_BYTES).await
}

/// Writes one length-prefixed frame asynchronously with an explicit maximum payload size.
///
/// # Errors
///
/// Returns [`IpcError`] on invalid limit, validation, encoding, size-limit, or I/O errors.
pub async fn write_frame_async_with_limit<W, T>(
    writer: &mut W,
    envelope: &IpcEnvelope<T>,
    max_bytes: usize,
) -> Result<(), IpcError>
where
    W: AsyncWrite + Unpin,
    T: Serialize + Validate,
{
    let frame = encode_frame(envelope, max_bytes)?;
    writer.write_all(&frame).await?;
    writer.flush().await?;
    Ok(())
}

/// Reads and validates one length-prefixed frame asynchronously using [`MAX_MESSAGE_BYTES`].
///
/// # Errors
///
/// Returns [`IpcError`] on EOF, truncation, zero/oversized length (rejected before
/// buffer allocation), wrong protocol version, malformed `MessagePack`, or payload
/// validation failure.
pub async fn read_frame_async<R, T>(reader: &mut R) -> Result<IpcEnvelope<T>, IpcError>
where
    R: AsyncRead + Unpin,
    T: DeserializeOwned + Validate,
{
    read_frame_async_with_limit(reader, MAX_MESSAGE_BYTES).await
}

/// Reads and validates one length-prefixed frame asynchronously with an explicit
/// maximum payload size (`1..=MAX_MESSAGE_BYTES`).
///
/// # Errors
///
/// Returns [`IpcError`] on invalid limit, EOF, truncation, oversized frame,
/// wrong version, decode error, or payload validation error.
pub async fn read_frame_async_with_limit<R, T>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<IpcEnvelope<T>, IpcError>
where
    R: AsyncRead + Unpin,
    T: DeserializeOwned + Validate,
{
    let max_bytes = validate_limit(max_bytes)?;
    let mut len_buf = [0_u8; 4];
    let mut read_so_far = 0;
    while read_so_far < 4 {
        let n = reader.read(&mut len_buf[read_so_far..]).await?;
        if n == 0 {
            return if read_so_far == 0 {
                Err(IpcError::ConnectionClosed)
            } else {
                Err(IpcError::TruncatedFrame)
            };
        }
        read_so_far += n;
    }

    let raw_len = u32::from_le_bytes(len_buf);
    let len = validate_frame_len(raw_len, max_bytes)?;

    let mut payload = vec![0_u8; len];
    if let Err(err) = reader.read_exact(&mut payload).await {
        return if err.kind() == std::io::ErrorKind::UnexpectedEof {
            Err(IpcError::TruncatedFrame)
        } else {
            Err(IpcError::Io(err))
        };
    }

    decode_envelope_with_limit(&payload, max_bytes)
}

/// Stateful synchronous framed reader enforcing a negotiated frame budget.
#[derive(Debug)]
pub struct FrameReader<R> {
    inner: R,
    max_message_bytes: usize,
}

impl<R: Read> FrameReader<R> {
    /// Creates a new [`FrameReader`] bounded by [`MAX_MESSAGE_BYTES`].
    pub const fn new(inner: R) -> Self {
        Self {
            inner,
            max_message_bytes: MAX_MESSAGE_BYTES,
        }
    }

    /// Creates a new [`FrameReader`] with a custom frame ceiling (`1..=MAX_MESSAGE_BYTES`).
    ///
    /// # Errors
    ///
    /// Returns [`IpcError::InvalidFrameLimit`] if `max_message_bytes` is zero or
    /// exceeds [`MAX_MESSAGE_BYTES`].
    pub fn with_limit(inner: R, max_message_bytes: usize) -> Result<Self, IpcError> {
        let max_message_bytes = validate_limit(max_message_bytes)?;
        Ok(Self {
            inner,
            max_message_bytes,
        })
    }

    /// Reads the next validated [`IpcEnvelope`].
    ///
    /// # Errors
    ///
    /// Returns [`IpcError`] on framing, version, decode, or validation failure.
    pub fn read_frame<T>(&mut self) -> Result<IpcEnvelope<T>, IpcError>
    where
        T: DeserializeOwned + Validate,
    {
        read_frame_with_limit(&mut self.inner, self.max_message_bytes)
    }

    /// Consumes this reader and returns the underlying stream.
    pub fn into_inner(self) -> R {
        self.inner
    }
}

/// Stateful synchronous framed writer assigning monotonic sequence numbers.
#[derive(Debug)]
pub struct FrameWriter<W> {
    inner: W,
    max_message_bytes: usize,
    next_seq: u64,
}

impl<W: Write> FrameWriter<W> {
    /// Creates a new [`FrameWriter`] bounded by [`MAX_MESSAGE_BYTES`].
    pub const fn new(inner: W) -> Self {
        Self {
            inner,
            max_message_bytes: MAX_MESSAGE_BYTES,
            next_seq: 1,
        }
    }

    /// Creates a new [`FrameWriter`] with a custom frame ceiling (`1..=MAX_MESSAGE_BYTES`).
    ///
    /// # Errors
    ///
    /// Returns [`IpcError::InvalidFrameLimit`] if `max_message_bytes` is out of bounds.
    pub fn with_limit(inner: W, max_message_bytes: usize) -> Result<Self, IpcError> {
        let max_message_bytes = validate_limit(max_message_bytes)?;
        Ok(Self {
            inner,
            max_message_bytes,
            next_seq: 1,
        })
    }

    /// Wraps `payload` in the next sequential envelope, writes it, and returns the assigned `seq`.
    ///
    /// # Errors
    ///
    /// Returns [`IpcError`] on validation, size-limit, encoding, or I/O failure.
    pub fn send<T>(&mut self, payload: T) -> Result<u64, IpcError>
    where
        T: Serialize + Validate,
    {
        let seq = self.next_seq;
        let envelope = IpcEnvelope::new(seq, payload);
        write_frame_with_limit(&mut self.inner, &envelope, self.max_message_bytes)?;
        self.next_seq = seq.saturating_add(1);
        Ok(seq)
    }

    /// Consumes this writer and returns the underlying stream.
    pub fn into_inner(self) -> W {
        self.inner
    }
}

/// Stateful asynchronous framed reader enforcing a negotiated frame budget.
#[derive(Debug)]
pub struct AsyncFrameReader<R> {
    inner: R,
    max_message_bytes: usize,
}

impl<R: AsyncRead + Unpin> AsyncFrameReader<R> {
    /// Creates a new [`AsyncFrameReader`] bounded by [`MAX_MESSAGE_BYTES`].
    pub const fn new(inner: R) -> Self {
        Self {
            inner,
            max_message_bytes: MAX_MESSAGE_BYTES,
        }
    }

    /// Creates a new [`AsyncFrameReader`] with a custom frame ceiling (`1..=MAX_MESSAGE_BYTES`).
    ///
    /// # Errors
    ///
    /// Returns [`IpcError::InvalidFrameLimit`] if `max_message_bytes` is out of bounds.
    pub fn with_limit(inner: R, max_message_bytes: usize) -> Result<Self, IpcError> {
        let max_message_bytes = validate_limit(max_message_bytes)?;
        Ok(Self {
            inner,
            max_message_bytes,
        })
    }

    /// Reads the next validated [`IpcEnvelope`] asynchronously.
    ///
    /// # Errors
    ///
    /// Returns [`IpcError`] on framing, version, decode, or validation failure.
    pub async fn read_frame<T>(&mut self) -> Result<IpcEnvelope<T>, IpcError>
    where
        T: DeserializeOwned + Validate,
    {
        read_frame_async_with_limit(&mut self.inner, self.max_message_bytes).await
    }

    /// Consumes this reader and returns the underlying async stream.
    pub fn into_inner(self) -> R {
        self.inner
    }
}

/// Stateful asynchronous framed writer assigning monotonic sequence numbers.
#[derive(Debug)]
pub struct AsyncFrameWriter<W> {
    inner: W,
    max_message_bytes: usize,
    next_seq: u64,
}

impl<W: AsyncWrite + Unpin> AsyncFrameWriter<W> {
    /// Creates a new [`AsyncFrameWriter`] bounded by [`MAX_MESSAGE_BYTES`].
    pub const fn new(inner: W) -> Self {
        Self {
            inner,
            max_message_bytes: MAX_MESSAGE_BYTES,
            next_seq: 1,
        }
    }

    /// Creates a new [`AsyncFrameWriter`] with a custom frame ceiling (`1..=MAX_MESSAGE_BYTES`).
    ///
    /// # Errors
    ///
    /// Returns [`IpcError::InvalidFrameLimit`] if `max_message_bytes` is out of bounds.
    pub fn with_limit(inner: W, max_message_bytes: usize) -> Result<Self, IpcError> {
        let max_message_bytes = validate_limit(max_message_bytes)?;
        Ok(Self {
            inner,
            max_message_bytes,
            next_seq: 1,
        })
    }

    /// Wraps `payload` in the next sequential envelope, writes it asynchronously,
    /// and returns the assigned `seq`.
    ///
    /// # Errors
    ///
    /// Returns [`IpcError`] on validation, size-limit, encoding, or I/O failure.
    pub async fn send<T>(&mut self, payload: T) -> Result<u64, IpcError>
    where
        T: Serialize + Validate,
    {
        let seq = self.next_seq;
        let envelope = IpcEnvelope::new(seq, payload);
        write_frame_async_with_limit(&mut self.inner, &envelope, self.max_message_bytes).await?;
        self.next_seq = seq.saturating_add(1);
        Ok(seq)
    }

    /// Consumes this writer and returns the underlying async stream.
    pub fn into_inner(self) -> W {
        self.inner
    }
}
