//! Typed, move-only IPC pipe handles connecting the embedder to a sandboxed engine process.

use std::fs::File;
use std::io::{self, Read, Write};
use std::pin::Pin;
use std::task::{Context, Poll};

/// Move-only pair of standard-I/O pipes connecting the host embedder to a sandboxed engine.
///
/// The embedder writes framed IPC requests to [`EngineStdin`] and reads framed IPC responses
/// from [`EngineStdout`].
#[derive(Debug)]
pub struct EngineIpcChannels {
    stdin: EngineStdin,
    stdout: EngineStdout,
}

impl EngineIpcChannels {
    /// Creates a new pipe pair from the child process's stdin and stdout handles.
    pub(crate) fn new(stdin: File, stdout: File) -> Self {
        Self {
            stdin: EngineStdin(stdin),
            stdout: EngineStdout(stdout),
        }
    }

    /// Splits the channel pair into independent owned stdin writer and stdout reader handles.
    pub fn into_split(self) -> (EngineStdin, EngineStdout) {
        (self.stdin, self.stdout)
    }

    /// Borrows the stdin writer half.
    pub fn stdin(&self) -> &EngineStdin {
        &self.stdin
    }

    /// Mutably borrows the stdin writer half.
    pub fn stdin_mut(&mut self) -> &mut EngineStdin {
        &mut self.stdin
    }

    /// Borrows the stdout reader half.
    pub fn stdout(&self) -> &EngineStdout {
        &self.stdout
    }

    /// Mutably borrows the stdout reader half.
    pub fn stdout_mut(&mut self) -> &mut EngineStdout {
        &mut self.stdout
    }

    /// Converts both pipe ends into non-blocking Tokio async handles.
    ///
    /// On Unix this registers the anonymous pipes directly with Tokio's reactor via
    /// `tokio::net::unix::pipe`; on non-Unix platforms it uses `tokio::fs::File`.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if setting non-blocking mode or registering the pipe with Tokio fails.
    pub fn into_tokio(self) -> io::Result<(TokioEngineStdin, TokioEngineStdout)> {
        Ok((self.stdin.into_tokio()?, self.stdout.into_tokio()?))
    }

    /// Converts both pipe ends into non-blocking `futures-lite` / `smol` async handles on Unix.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if registering the pipe with `async-io` fails.
    #[cfg(unix)]
    pub fn into_async_io(self) -> io::Result<(AsyncIoEngineStdin, AsyncIoEngineStdout)> {
        Ok((self.stdin.into_async_io()?, self.stdout.into_async_io()?))
    }
}

/// Move-only write end of a sandboxed engine process's stdin IPC pipe.
#[derive(Debug)]
pub struct EngineStdin(File);

impl EngineStdin {
    /// Extracts the underlying owned standard [`File`] pipe handle.
    pub fn into_std_file(self) -> File {
        self.0
    }

    /// Converts this handle into a Tokio [`AsyncWrite`](tokio::io::AsyncWrite) pipe.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if converting the pipe to non-blocking mode or registering it with
    /// Tokio fails.
    pub fn into_tokio(self) -> io::Result<TokioEngineStdin> {
        TokioEngineStdin::from_std_file(self.0)
    }

    /// Converts this handle into a `futures_lite::io::AsyncWrite` handle backed by `smol::Async`.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if registering the file descriptor with `async-io` fails.
    #[cfg(unix)]
    pub fn into_async_io(self) -> io::Result<AsyncIoEngineStdin> {
        Ok(AsyncIoEngineStdin(smol::Async::new(self.0)?))
    }
}

impl Write for EngineStdin {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

/// Move-only read end of a sandboxed engine process's stdout IPC pipe.
#[derive(Debug)]
pub struct EngineStdout(File);

impl EngineStdout {
    /// Extracts the underlying owned standard [`File`] pipe handle.
    pub fn into_std_file(self) -> File {
        self.0
    }

    /// Converts this handle into a Tokio [`AsyncRead`](tokio::io::AsyncRead) pipe.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if converting the pipe to non-blocking mode or registering it with
    /// Tokio fails.
    pub fn into_tokio(self) -> io::Result<TokioEngineStdout> {
        TokioEngineStdout::from_std_file(self.0)
    }

    /// Converts this handle into a `futures_lite::io::AsyncRead` handle backed by `smol::Async`.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if registering the file descriptor with `async-io` fails.
    #[cfg(unix)]
    pub fn into_async_io(self) -> io::Result<AsyncIoEngineStdout> {
        Ok(AsyncIoEngineStdout(smol::Async::new(self.0)?))
    }
}

impl Read for EngineStdout {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.read(buf)
    }
}

#[cfg(unix)]
type TokioStdinInner = tokio::net::unix::pipe::Sender;

#[cfg(not(unix))]
type TokioStdinInner = tokio::fs::File;

#[cfg(unix)]
type TokioStdoutInner = tokio::net::unix::pipe::Receiver;

#[cfg(not(unix))]
type TokioStdoutInner = tokio::fs::File;

/// Non-blocking Tokio async writer for a sandboxed engine's stdin IPC pipe.
#[derive(Debug)]
pub struct TokioEngineStdin {
    inner: TokioStdinInner,
}

impl TokioEngineStdin {
    #[cfg_attr(not(unix), allow(clippy::unnecessary_wraps))]
    fn from_std_file(file: File) -> io::Result<Self> {
        #[cfg(unix)]
        {
            Ok(Self {
                inner: tokio::net::unix::pipe::Sender::from_file(file)?,
            })
        }
        #[cfg(not(unix))]
        {
            Ok(Self {
                inner: tokio::fs::File::from_std(file),
            })
        }
    }
}

impl tokio::io::AsyncWrite for TokioEngineStdin {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

/// Non-blocking Tokio async reader for a sandboxed engine's stdout IPC pipe.
#[derive(Debug)]
pub struct TokioEngineStdout {
    inner: TokioStdoutInner,
}

impl TokioEngineStdout {
    #[cfg_attr(not(unix), allow(clippy::unnecessary_wraps))]
    fn from_std_file(file: File) -> io::Result<Self> {
        #[cfg(unix)]
        {
            Ok(Self {
                inner: tokio::net::unix::pipe::Receiver::from_file(file)?,
            })
        }
        #[cfg(not(unix))]
        {
            Ok(Self {
                inner: tokio::fs::File::from_std(file),
            })
        }
    }
}

impl tokio::io::AsyncRead for TokioEngineStdout {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

/// Non-blocking `futures-lite` / `smol` async writer for a sandboxed engine's stdin IPC pipe.
#[cfg(unix)]
#[derive(Debug)]
pub struct AsyncIoEngineStdin(smol::Async<File>);

#[cfg(unix)]
impl futures_lite::io::AsyncWrite for AsyncIoEngineStdin {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.0).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_flush(cx)
    }

    fn poll_close(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_close(cx)
    }
}

/// Non-blocking `futures-lite` / `smol` async reader for a sandboxed engine's stdout IPC pipe.
#[cfg(unix)]
#[derive(Debug)]
pub struct AsyncIoEngineStdout(smol::Async<File>);

#[cfg(unix)]
impl futures_lite::io::AsyncRead for AsyncIoEngineStdout {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.0).poll_read(cx, buf)
    }
}
