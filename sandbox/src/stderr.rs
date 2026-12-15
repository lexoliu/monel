//! Background stderr draining for sandboxed engine processes.
//!
//! Draining child stderr continuously prevents a verbose C++ engine from deadlocking on a full
//! OS pipe buffer, emits every line to structured `tracing::warn!`, and retains a strictly
//! bounded trailing byte window for [`EngineExitReport`](crate::EngineExitReport).

use std::collections::VecDeque;
use std::fs::File;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_channel::{Receiver, Sender};

use crate::error::Result;
use crate::process::EngineId;

/// Maximum bytes accumulated for a single log line before flushing to `tracing::warn!`.
const MAX_LOG_LINE_BYTES: usize = 4096;

/// Read chunk size for draining the stderr pipe.
const DRAIN_CHUNK_BYTES: usize = 4096;

/// Bounded ring buffer holding the trailing bytes of a child process's stderr stream.
#[derive(Debug)]
pub(crate) struct StderrTailBuffer {
    max_bytes: usize,
    bytes: VecDeque<u8>,
    truncated: bool,
}

impl StderrTailBuffer {
    /// Creates a bounded buffer retaining at most `max_bytes` trailing bytes.
    pub(crate) fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            bytes: VecDeque::with_capacity(max_bytes.min(DRAIN_CHUNK_BYTES)),
            truncated: false,
        }
    }

    /// Appends `chunk`, evicting the oldest bytes if the bounded capacity would be exceeded.
    pub(crate) fn push_bytes(&mut self, chunk: &[u8]) {
        if self.max_bytes == 0 || chunk.is_empty() {
            return;
        }
        if chunk.len() >= self.max_bytes {
            self.bytes.clear();
            let start = chunk.len() - self.max_bytes;
            self.bytes.extend(&chunk[start..]);
            self.truncated = true;
            return;
        }
        let overflow = (self.bytes.len() + chunk.len()).saturating_sub(self.max_bytes);
        if overflow > 0 {
            self.bytes.drain(..overflow);
            self.truncated = true;
        }
        self.bytes.extend(chunk);
    }

    /// Returns a clean UTF-8 snapshot of the buffered trailing bytes.
    pub(crate) fn snapshot(&self) -> String {
        let mut raw = Vec::with_capacity(self.bytes.len());
        let (first, second) = self.bytes.as_slices();
        raw.extend_from_slice(first);
        raw.extend_from_slice(second);

        let mut slice = raw.as_slice();
        if self.truncated {
            // Skip any orphaned UTF-8 continuation bytes left at the front after truncation.
            while let Some(&first_byte) = slice.first() {
                if (first_byte & 0b1100_0000) == 0b1000_0000 {
                    slice = &slice[1..];
                } else {
                    break;
                }
            }
        }
        String::from_utf8_lossy(slice).into_owned()
    }
}

/// Processes incremental chunks from stderr, updating the bounded tail buffer and emitting
/// structured `tracing::warn!` records for each complete line.
struct StderrChunkProcessor {
    engine_id: EngineId,
    pid: u32,
    tail: Arc<Mutex<StderrTailBuffer>>,
    pending_line: Vec<u8>,
}

impl StderrChunkProcessor {
    fn new(engine_id: EngineId, pid: u32, tail: Arc<Mutex<StderrTailBuffer>>) -> Self {
        Self {
            engine_id,
            pid,
            tail,
            pending_line: Vec::new(),
        }
    }

    fn process_chunk(&mut self, chunk: &[u8]) {
        {
            let mut guard = self
                .tail
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.push_bytes(chunk);
        }

        for &byte in chunk {
            if byte == b'\n' {
                self.flush_line();
            } else {
                self.pending_line.push(byte);
                if self.pending_line.len() >= MAX_LOG_LINE_BYTES {
                    self.flush_line();
                }
            }
        }
    }

    fn flush_line(&mut self) {
        if self.pending_line.is_empty() {
            return;
        }
        if self.pending_line.last() == Some(&b'\r') {
            self.pending_line.pop();
        }
        let line = String::from_utf8_lossy(&self.pending_line);
        tracing::warn!(
            engine_id = %self.engine_id,
            pid = self.pid,
            stderr = %line,
            "sandboxed webcore stderr"
        );
        self.pending_line.clear();
    }

    fn finish(mut self) -> String {
        self.flush_line();
        let guard = self
            .tail
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.snapshot()
    }
}

/// Handle to the background task draining one sandboxed engine process's stderr pipe.
#[derive(Debug)]
pub(crate) struct StderrDrain {
    tail: Arc<Mutex<StderrTailBuffer>>,
    done_rx: Receiver<String>,
}

impl StderrDrain {
    /// Starts draining `stderr` in the background without blocking the caller's executor.
    ///
    /// On Unix, uses Tokio's non-blocking pipe reactor when running inside a Tokio runtime,
    /// and `smol::Async` otherwise, so no dedicated OS thread is held per tab. On non-Unix
    /// targets, uses a lightweight named background thread.
    pub(crate) fn start(
        engine_id: EngineId,
        pid: u32,
        stderr: File,
        tail_limit_bytes: usize,
    ) -> Result<Self> {
        let tail = Arc::new(Mutex::new(StderrTailBuffer::new(tail_limit_bytes)));
        let (done_tx, done_rx) = async_channel::bounded(1);
        let processor = StderrChunkProcessor::new(engine_id, pid, Arc::clone(&tail));

        #[cfg(unix)]
        {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                let receiver = tokio::net::unix::pipe::Receiver::from_file(stderr)?;
                handle.spawn(drain_tokio(receiver, processor, done_tx));
            } else {
                let async_file = smol::Async::new(stderr)?;
                smol::spawn(drain_async_io(async_file, processor, done_tx)).detach();
            }
        }

        #[cfg(not(unix))]
        {
            std::thread::Builder::new()
                .name(format!("monel-stderr-{engine_id}"))
                .stack_size(64 * 1024)
                .spawn(move || drain_blocking(stderr, processor, &done_tx))?;
        }

        Ok(Self { tail, done_rx })
    }

    /// Returns a snapshot of stderr collected so far without waiting for EOF.
    pub(crate) fn snapshot(&self) -> String {
        let guard = self
            .tail
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.snapshot()
    }

    /// Waits up to `timeout` for the stderr drain to reach EOF, then returns the bounded tail.
    pub(crate) async fn collect_with_timeout(&self, timeout: Duration) -> String {
        let recv_fut = async { self.done_rx.recv().await.ok() };
        let timeout_fut = async {
            smol::Timer::after(timeout).await;
            None
        };
        match futures_lite::future::or(recv_fut, timeout_fut).await {
            Some(final_tail) => final_tail,
            None => self.snapshot(),
        }
    }
}

#[cfg(unix)]
async fn drain_tokio(
    mut receiver: tokio::net::unix::pipe::Receiver,
    mut processor: StderrChunkProcessor,
    done_tx: Sender<String>,
) {
    use tokio::io::AsyncReadExt;

    let mut buffer = [0u8; DRAIN_CHUNK_BYTES];
    loop {
        match receiver.read(&mut buffer).await {
            Ok(0) => break,
            Ok(bytes_read) => processor.process_chunk(&buffer[..bytes_read]),
            Err(error) => {
                tracing::debug!(
                    engine_id = %processor.engine_id,
                    pid = processor.pid,
                    %error,
                    "stderr drain stopped on read error"
                );
                break;
            }
        }
    }
    let final_tail = processor.finish();
    let _ = done_tx.try_send(final_tail);
}

#[cfg(unix)]
async fn drain_async_io(
    mut reader: smol::Async<File>,
    mut processor: StderrChunkProcessor,
    done_tx: Sender<String>,
) {
    use futures_lite::io::AsyncReadExt;

    let mut buffer = [0u8; DRAIN_CHUNK_BYTES];
    loop {
        match reader.read(&mut buffer).await {
            Ok(0) => break,
            Ok(bytes_read) => processor.process_chunk(&buffer[..bytes_read]),
            Err(error) => {
                tracing::debug!(
                    engine_id = %processor.engine_id,
                    pid = processor.pid,
                    %error,
                    "stderr drain stopped on read error"
                );
                break;
            }
        }
    }
    let final_tail = processor.finish();
    let _ = done_tx.try_send(final_tail);
}

#[cfg(not(unix))]
fn drain_blocking(mut reader: File, mut processor: StderrChunkProcessor, done_tx: &Sender<String>) {
    use std::io::Read;

    let mut buffer = [0u8; DRAIN_CHUNK_BYTES];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(bytes_read) => processor.process_chunk(&buffer[..bytes_read]),
            Err(error) => {
                tracing::debug!(
                    engine_id = %processor.engine_id,
                    pid = processor.pid,
                    %error,
                    "stderr drain stopped on read error"
                );
                break;
            }
        }
    }
    let final_tail = processor.finish();
    let _ = done_tx.try_send(final_tail);
}

#[cfg(test)]
mod tests {
    use super::StderrTailBuffer;

    #[test]
    fn tail_buffer_retains_latest_bytes_within_bound() {
        let mut buffer = StderrTailBuffer::new(8);
        buffer.push_bytes(b"hello ");
        buffer.push_bytes(b"world!");
        assert_eq!(buffer.snapshot(), "o world!");
    }

    #[test]
    fn tail_buffer_handles_single_chunk_larger_than_capacity() {
        let mut buffer = StderrTailBuffer::new(5);
        buffer.push_bytes(b"0123456789");
        assert_eq!(buffer.snapshot(), "56789");
    }

    #[test]
    fn tail_buffer_skips_orphaned_utf8_continuation_bytes() {
        let mut buffer = StderrTailBuffer::new(4);
        // 3-byte UTF-8 character followed by ASCII "xyz" (6 bytes total).
        // Keeping the last 4 bytes starts on the third byte of the UTF-8 sequence.
        buffer.push_bytes("\u{2603}xyz".as_bytes());
        assert_eq!(buffer.snapshot(), "xyz");
    }
}
