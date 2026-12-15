use std::{
    io::SeekFrom,
    ops::RangeInclusive,
    path::{Path, PathBuf},
};

use hyper::{
    HeaderMap, Method,
    header::{ACCEPT_RANGES, CONTENT_LENGTH, CONTENT_RANGE, CONTENT_TYPE, IF_RANGE, RANGE},
};
use tokio::{
    fs::File,
    io::{AsyncReadExt, AsyncSeekExt},
    sync::oneshot,
};
use url::Url;

use super::{
    NetworkTaskIdentifier, TaskEvent, TaskEventSender, ffi, send_terminal, sniff_content_type,
};

const FILE_READ_CHUNK_SIZE: usize = 64 * 1024;
const MIME_SNIFF_LIMIT: usize = 512;

#[derive(Debug)]
pub(super) struct LocalFileTaskCancellation {
    identifier: NetworkTaskIdentifier,
    sender: oneshot::Sender<()>,
}

impl LocalFileTaskCancellation {
    pub(super) fn cancel(self) {
        tracing::debug!(task = %self.identifier.get(), "cancelling local file request");
        let _result = self.sender.send(());
    }
}

/// What a file URL retrieval has to produce.
///
/// The loader reads a file URL itself, so no origin server exists to interpret
/// a request method. HEAD asks for metadata alone. Every other method
/// retrieves the file, including the POST that HTML form submission produces
/// when a form action is not an HTTP or HTTPS URL and the entity body is
/// dropped.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LocalFileRetrieval {
    MetadataOnly,
    Body,
}

impl LocalFileRetrieval {
    fn for_method(method: &Method) -> Self {
        if method == Method::HEAD {
            Self::MetadataOnly
        } else {
            Self::Body
        }
    }
}

pub(super) struct LocalFileTask {
    retrieval: LocalFileRetrieval,
    url: Url,
    headers: HeaderMap,
    allow_content_sniffing: bool,
    cancellation: oneshot::Receiver<()>,
}

impl LocalFileTask {
    pub(super) fn new(
        identifier: NetworkTaskIdentifier,
        method: &Method,
        url: Url,
        headers: HeaderMap,
        allow_content_sniffing: bool,
    ) -> (Self, LocalFileTaskCancellation) {
        let (sender, cancellation) = oneshot::channel();
        (
            Self {
                retrieval: LocalFileRetrieval::for_method(method),
                url,
                headers,
                allow_content_sniffing,
                cancellation,
            },
            LocalFileTaskCancellation { identifier, sender },
        )
    }

    pub(super) async fn drive(mut self, sender: TaskEventSender) {
        let result = self.drive_inner(&sender).await;
        match result {
            Ok(LocalFileTerminal::Completed) => {
                send_terminal(&sender, TaskEvent::Complete).await;
            }
            Ok(LocalFileTerminal::Cancelled) => {
                send_terminal(&sender, TaskEvent::Cancelled).await;
            }
            Err(error) => {
                send_terminal(&sender, TaskEvent::Failed(error)).await;
            }
        }
    }

    async fn drive_inner(&mut self, sender: &TaskEventSender) -> Result<LocalFileTerminal, String> {
        let path = self.local_path()?;
        let mut file = match self.wait_for(File::open(&path)).await {
            Some(result) => result.map_err(|error| file_error("open", &path, &error))?,
            None => return Ok(LocalFileTerminal::Cancelled),
        };
        let metadata = match self.wait_for(file.metadata()).await {
            Some(result) => result.map_err(|error| file_error("inspect", &path, &error))?,
            None => return Ok(LocalFileTerminal::Cancelled),
        };
        self.ensure_regular_file(&metadata)?;

        let file_length = metadata.len();
        let requested_range = self.requested_range(file_length)?;
        let (status, range_start, response_length, content_range) =
            response_range(file_length, requested_range.as_ref());
        if range_start != 0 {
            match self.wait_for(file.seek(SeekFrom::Start(range_start))).await {
                Some(result) => {
                    result.map_err(|error| file_error("seek", &path, &error))?;
                }
                None => return Ok(LocalFileTerminal::Cancelled),
            }
        }

        let mut prefix = Vec::new();
        let content_type = if let Some(content_type) = mime_guess::from_path(&path).first_raw() {
            content_type.to_owned()
        } else if self.retrieval == LocalFileRetrieval::Body
            && self.allow_content_sniffing
            && range_start == 0
            && response_length != 0
        {
            let prefix_length = usize::try_from(
                response_length.min(u64::try_from(MIME_SNIFF_LIMIT).expect("MIME limit fits u64")),
            )
            .expect("bounded MIME prefix fits usize");
            prefix.resize(prefix_length, 0);
            let read = match self.wait_for(file.read(&mut prefix)).await {
                Some(result) => result.map_err(|error| file_error("read", &path, &error))?,
                None => return Ok(LocalFileTerminal::Cancelled),
            };
            prefix.truncate(read);
            sniff_content_type(
                &prefix,
                &self.url,
                "",
                u64::try_from(read).expect("MIME prefix length fits u64") == response_length
                    || read == MIME_SNIFF_LIMIT,
            )
            .unwrap_or_else(|| "application/octet-stream".to_owned())
        } else {
            "application/octet-stream".to_owned()
        };

        let head = response_head(
            status,
            response_length,
            &content_type,
            content_range.as_deref(),
        );
        if !self.send(sender, TaskEvent::Response(head)).await {
            return Ok(LocalFileTerminal::Cancelled);
        }
        if self.retrieval == LocalFileRetrieval::MetadataOnly {
            return Ok(LocalFileTerminal::Completed);
        }
        if !prefix.is_empty() && !self.send(sender, TaskEvent::Data(prefix.clone())).await {
            return Ok(LocalFileTerminal::Cancelled);
        }

        let mut remaining = response_length
            .checked_sub(u64::try_from(prefix.len()).expect("MIME prefix length fits u64"))
            .expect("MIME prefix exceeded response range");
        let mut buffer = vec![0; FILE_READ_CHUNK_SIZE];
        while remaining != 0 {
            let capacity = usize::try_from(
                remaining.min(u64::try_from(FILE_READ_CHUNK_SIZE).expect("chunk size fits u64")),
            )
            .expect("bounded file read length fits usize");
            let read = match self.wait_for(file.read(&mut buffer[..capacity])).await {
                Some(result) => result.map_err(|error| file_error("read", &path, &error))?,
                None => return Ok(LocalFileTerminal::Cancelled),
            };
            if read == 0 {
                return Err(format!(
                    "file ended before its declared response range: {}",
                    self.url
                ));
            }
            remaining -= u64::try_from(read).expect("file read length fits u64");
            if !self
                .send(sender, TaskEvent::Data(buffer[..read].to_vec()))
                .await
            {
                return Ok(LocalFileTerminal::Cancelled);
            }
        }
        Ok(LocalFileTerminal::Completed)
    }

    fn local_path(&self) -> Result<PathBuf, String> {
        self.url.to_file_path().map_err(|()| {
            format!(
                "file URL cannot be represented on this platform: {}",
                self.url
            )
        })
    }

    fn ensure_regular_file(&self, metadata: &std::fs::Metadata) -> Result<(), String> {
        if metadata.is_file() {
            Ok(())
        } else {
            Err(format!(
                "file URL does not identify a regular file: {}",
                self.url
            ))
        }
    }

    fn requested_range(&self, file_length: u64) -> Result<Option<RangeInclusive<u64>>, String> {
        if self.headers.contains_key(IF_RANGE) {
            return Ok(None);
        }
        let Some(value) = self.headers.get(RANGE) else {
            return Ok(None);
        };
        let value = value
            .to_str()
            .map_err(|error| format!("file URL Range header is not ASCII: {error}"))?;
        let ranges = http_range_header::parse_range_header(value)
            .and_then(|ranges| ranges.validate(file_length))
            .map_err(|error| format!("file URL Range header is unsatisfiable: {error}"))?;
        if ranges.len() != 1 {
            return Ok(None);
        }
        Ok(ranges.into_iter().next())
    }

    async fn wait_for<FutureType: Future>(
        &mut self,
        future: FutureType,
    ) -> Option<FutureType::Output> {
        tokio::select! {
            biased;
            _ = &mut self.cancellation => None,
            output = future => Some(output),
        }
    }

    async fn send(&mut self, sender: &TaskEventSender, event: TaskEvent) -> bool {
        matches!(self.wait_for(sender.send(event)).await, Some(Ok(())))
    }
}

enum LocalFileTerminal {
    Completed,
    Cancelled,
}

fn response_range(
    file_length: u64,
    requested_range: Option<&RangeInclusive<u64>>,
) -> (u16, u64, u64, Option<String>) {
    let Some(requested_range) = requested_range else {
        return (200, 0, file_length, None);
    };
    let start = *requested_range.start();
    let end = *requested_range.end();
    let length = end
        .checked_sub(start)
        .and_then(|length| length.checked_add(1))
        .expect("validated byte range has an invalid length");
    (
        206,
        start,
        length,
        Some(format!("bytes {start}-{end}/{file_length}")),
    )
}

fn response_head(
    status: u16,
    content_length: u64,
    content_type: &str,
    content_range: Option<&str>,
) -> ffi::NetworkResponseHead {
    let mut headers = vec![
        ffi::NetworkHeader {
            name: CONTENT_TYPE.as_str().to_owned(),
            value: content_type.as_bytes().to_vec(),
        },
        ffi::NetworkHeader {
            name: CONTENT_LENGTH.as_str().to_owned(),
            value: content_length.to_string().into_bytes(),
        },
        ffi::NetworkHeader {
            name: ACCEPT_RANGES.as_str().to_owned(),
            value: b"bytes".to_vec(),
        },
    ];
    if let Some(content_range) = content_range {
        headers.push(ffi::NetworkHeader {
            name: CONTENT_RANGE.as_str().to_owned(),
            value: content_range.as_bytes().to_vec(),
        });
    }
    ffi::NetworkResponseHead {
        status,
        version: 11,
        expected_content_length: i64::try_from(content_length)
            .expect("file response length exceeds WebCore's range"),
        headers,
    }
}

fn file_error(operation: &str, path: &Path, error: &std::io::Error) -> String {
    format!(
        "failed to {operation} local resource `{}`: {error}",
        path.display()
    )
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use async_channel::Receiver;
    use hyper::{HeaderMap, Method, header::HeaderValue, header::RANGE};
    use tempfile::tempdir;
    use tokio::fs;
    use url::Url;

    use super::{LocalFileTask, NetworkTaskIdentifier, TaskEvent};

    async fn run_task(method: &Method, range: Option<&str>) -> Vec<TaskEvent> {
        let directory = tempdir().expect("temporary directory");
        let path = directory.path().join("resource.html");
        fs::write(&path, b"<p>Monel local resource</p>")
            .await
            .expect("write local resource");
        let mut headers = HeaderMap::new();
        if let Some(range) = range {
            headers.insert(
                RANGE,
                HeaderValue::from_str(range).expect("test Range header"),
            );
        }
        let identifier = NetworkTaskIdentifier::new(NonZeroU64::new(7).expect("test task ID"));
        let (task, _cancellation) = LocalFileTask::new(
            identifier,
            method,
            Url::from_file_path(path).expect("file URL"),
            headers,
            true,
        );
        let (sender, receiver) = async_channel::bounded(8);
        task.drive(crate::TaskEventSender::for_test(sender)).await;
        collect(receiver).await
    }

    async fn collect(receiver: Receiver<TaskEvent>) -> Vec<TaskEvent> {
        let mut events = Vec::new();
        while let Ok(event) = receiver.recv().await {
            let terminal = event.is_terminal();
            events.push(event);
            if terminal {
                break;
            }
        }
        events
    }

    #[tokio::test]
    async fn form_submission_method_still_retrieves_the_file() {
        let events = run_task(&Method::POST, None).await;
        let TaskEvent::Response(head) = &events[0] else {
            panic!("first local file event was not a response");
        };
        assert_eq!(head.status, 200);
        assert!(matches!(events.last(), Some(TaskEvent::Complete)));
        let body = events
            .iter()
            .filter_map(|event| match event {
                TaskEvent::Data(data) => Some(data.as_slice()),
                _ => None,
            })
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        assert_eq!(body, b"<p>Monel local resource</p>");
    }

    #[tokio::test]
    async fn streams_a_complete_file_with_mime_and_length() {
        let events = run_task(&Method::GET, None).await;
        let TaskEvent::Response(head) = &events[0] else {
            panic!("first local file event was not a response");
        };
        assert_eq!(head.status, 200);
        assert_eq!(head.expected_content_length, 27);
        assert!(matches!(events.last(), Some(TaskEvent::Complete)));
        let body = events
            .iter()
            .filter_map(|event| match event {
                TaskEvent::Data(data) => Some(data.as_slice()),
                _ => None,
            })
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        assert_eq!(body, b"<p>Monel local resource</p>");
    }

    #[tokio::test]
    async fn serves_a_valid_single_byte_range() {
        let events = run_task(&Method::GET, Some("bytes=3-7")).await;
        let TaskEvent::Response(head) = &events[0] else {
            panic!("first ranged file event was not a response");
        };
        assert_eq!(head.status, 206);
        assert_eq!(head.expected_content_length, 5);
        let body = events
            .iter()
            .filter_map(|event| match event {
                TaskEvent::Data(data) => Some(data.as_slice()),
                _ => None,
            })
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        assert_eq!(body, b"Monel");
    }

    #[tokio::test]
    async fn head_sends_metadata_without_body_data() {
        let events = run_task(&Method::HEAD, None).await;
        assert!(matches!(events[0], TaskEvent::Response(_)));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, TaskEvent::Data(_)))
        );
        assert!(matches!(events.last(), Some(TaskEvent::Complete)));
    }
}
