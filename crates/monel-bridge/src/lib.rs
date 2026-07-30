//! CXX boundary shared by `WebKit` C++ and Monel Rust services.

use std::{num::NonZeroU64, path::PathBuf};

use async_channel::{Receiver, Sender, TryRecvError};
use bytes::Bytes;
use hyper::{
    HeaderMap, Method, Uri, Version,
    header::{HeaderName, HeaderValue},
};
use monel_network::{
    NetworkDataTaskHyper, NetworkPreconnectResult, NetworkPreconnectTask, NetworkResponseFrame,
    NetworkResponseMetadata, NetworkSessionHyper, NetworkTaskCancellation, NetworkTaskIdentifier,
    NetworkTaskProgress, NetworkTaskStart, NetworkUploadElement, NetworkUploadFile,
    upload_request_body,
};
use tokio::{runtime::Runtime, sync::mpsc};
use tracing::Instrument;

#[cxx::bridge(namespace = "monel")]
mod ffi {
    /// Exact source pins compiled into the Monel bridge.
    struct SourcePins {
        webkit: String,
        waterkit: String,
    }

    /// HTTP header preserving raw field bytes.
    #[derive(Debug)]
    struct NetworkHeader {
        name: String,
        value: Vec<u8>,
    }

    /// ABI tag for one ordered upload element.
    #[derive(Debug)]
    #[repr(u8)]
    enum NetworkUploadElementKind {
        Data = 0,
        File = 1,
        Pending = 2,
    }

    /// Current bounded-upload sink state.
    #[derive(Debug)]
    #[repr(u8)]
    enum NetworkUploadSinkState {
        Ready = 0,
        Full = 1,
        Closed = 2,
    }

    /// One ordered byte or file-range segment in an HTTP upload.
    #[derive(Debug)]
    struct NetworkUploadElement {
        kind: NetworkUploadElementKind,
        data: Vec<u8>,
        path: String,
        offset: u64,
        length: u64,
        has_length: bool,
    }

    /// Response metadata observed when Hyper receives headers.
    #[derive(Debug)]
    struct NetworkResponseHead {
        status: u16,
        version: u8,
        expected_content_length: i64,
        headers: Vec<NetworkHeader>,
    }

    /// Poll result crossing the CXX ABI.
    #[derive(Debug)]
    struct NetworkTaskEvent {
        kind: NetworkEventKind,
        response: NetworkResponseHead,
        data: Vec<u8>,
        trailers: Vec<NetworkHeader>,
        error: String,
    }

    /// ABI event tag. Rust's internal task remains typestate-driven.
    #[derive(Debug)]
    #[repr(u8)]
    enum NetworkEventKind {
        Pending = 0,
        Response = 1,
        Data = 2,
        Trailers = 3,
        Complete = 4,
        Failed = 5,
        Cancelled = 6,
    }

    extern "Rust" {
        type NetworkSessionBridge;
        type NetworkTaskBridge;

        fn rust_abi_version() -> u32;
        fn source_pins() -> SourcePins;
        fn new_network_session_bridge() -> Box<NetworkSessionBridge>;
        #[allow(clippy::unnecessary_box_returns)]
        fn start_request(
            self: &NetworkSessionBridge,
            identifier: u64,
            method: &str,
            url: &str,
            headers: Vec<NetworkHeader>,
            upload: Vec<NetworkUploadElement>,
        ) -> Box<NetworkTaskBridge>;
        #[allow(clippy::unnecessary_box_returns)]
        fn start_preconnect(
            self: &NetworkSessionBridge,
            identifier: u64,
            url: &str,
        ) -> Box<NetworkTaskBridge>;
        fn poll(self: &mut NetworkTaskBridge) -> NetworkTaskEvent;
        fn cancel(self: &mut NetworkTaskBridge);
        fn upload_sink_state(self: &NetworkTaskBridge) -> NetworkUploadSinkState;
        fn push_upload_data(self: &mut NetworkTaskBridge, data: Vec<u8>) -> bool;
        fn finish_upload(self: &mut NetworkTaskBridge);
    }
}

const WEBKIT_PIN: &str = include_str!("../../../pins/WebKit.lock");
const WATERKIT_PIN: &str = include_str!("../../../pins/WaterKit.lock");
const EVENT_CHANNEL_CAPACITY: usize = 8;

fn rust_abi_version() -> u32 {
    1
}

fn source_pins() -> ffi::SourcePins {
    ffi::SourcePins {
        webkit: WEBKIT_PIN.to_owned(),
        waterkit: WATERKIT_PIN.to_owned(),
    }
}

/// Rust-owned runtime and Hyper session scoped to one `WebKit`
/// `NetworkSession`.
pub struct NetworkSessionBridge {
    runtime: Runtime,
    session: NetworkSessionHyper,
}

/// CXX-owned handle for one asynchronously driven Hyper data task.
pub struct NetworkTaskBridge {
    receiver: Box<Receiver<TaskEvent>>,
    cancellation: Option<NetworkTaskCancellation>,
    upload_sender: Option<mpsc::Sender<Bytes>>,
    terminal_delivered: bool,
}

impl Drop for NetworkTaskBridge {
    fn drop(&mut self) {
        if let Some(cancellation) = self.cancellation.take() {
            cancellation.cancel();
        }
        self.receiver.close();
    }
}

#[derive(Debug)]
enum TaskEvent {
    Response(ffi::NetworkResponseHead),
    Data(Vec<u8>),
    Trailers(Vec<ffi::NetworkHeader>),
    Complete,
    Failed(String),
    Cancelled,
}

impl TaskEvent {
    const fn is_terminal(&self) -> bool {
        matches!(self, Self::Complete | Self::Failed(_) | Self::Cancelled)
    }
}

fn new_network_session_bridge() -> Box<NetworkSessionBridge> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to create Monel network runtime");
    let session = NetworkSessionHyper::new().expect("failed to create Monel Hyper session");
    Box::new(NetworkSessionBridge { runtime, session })
}

impl NetworkSessionBridge {
    #[allow(
        clippy::unnecessary_box_returns,
        reason = "CXX opaque Rust types must cross the ABI in rust::Box"
    )]
    fn start_request(
        &self,
        identifier: u64,
        method: &str,
        url: &str,
        headers: Vec<ffi::NetworkHeader>,
        upload: Vec<ffi::NetworkUploadElement>,
    ) -> Box<NetworkTaskBridge> {
        let (identifier, uri) = task_identity_and_uri(identifier, url);
        let method = Method::from_bytes(method.as_bytes())
            .expect("WebKit supplied an invalid HTTP request method");
        let headers = request_headers(headers);
        let (upload, upload_sender) = upload_elements(upload);
        let body = upload_request_body(upload);
        let (task, cancellation) = self
            .session
            .request_data_task(identifier, method, uri, headers, body)
            .expect("WebKit supplied an invalid Hyper request");
        let (sender, receiver) = async_channel::bounded(EVENT_CHANNEL_CAPACITY);
        let span = tracing::info_span!("network_data_task", task = %identifier.get());
        let _driver = self
            .runtime
            .spawn(drive_network_task(task, sender).instrument(span));
        Box::new(NetworkTaskBridge {
            receiver: Box::new(receiver),
            cancellation: Some(cancellation),
            upload_sender,
            terminal_delivered: false,
        })
    }

    #[allow(
        clippy::unnecessary_box_returns,
        reason = "CXX opaque Rust types must cross the ABI in rust::Box"
    )]
    fn start_preconnect(&self, identifier: u64, url: &str) -> Box<NetworkTaskBridge> {
        let (identifier, uri) = task_identity_and_uri(identifier, url);
        let (task, cancellation) = self.session.preconnect_task(identifier, uri);
        let (sender, receiver) = async_channel::bounded(EVENT_CHANNEL_CAPACITY);
        let span = tracing::info_span!("network_preconnect", task = %identifier.get());
        let _driver = self
            .runtime
            .spawn(drive_preconnect(task, sender).instrument(span));
        Box::new(NetworkTaskBridge {
            receiver: Box::new(receiver),
            cancellation: Some(cancellation),
            upload_sender: None,
            terminal_delivered: false,
        })
    }
}

impl NetworkTaskBridge {
    fn poll(&mut self) -> ffi::NetworkTaskEvent {
        assert!(
            !self.terminal_delivered,
            "network task was polled after its terminal event"
        );
        match self.receiver.try_recv() {
            Ok(event) => {
                self.terminal_delivered = event.is_terminal();
                if self.terminal_delivered {
                    self.cancellation = None;
                }
                ffi_event(event)
            }
            Err(TryRecvError::Empty) => empty_ffi_event(ffi::NetworkEventKind::Pending),
            Err(TryRecvError::Closed) => {
                panic!("network task event channel closed before a terminal event")
            }
        }
    }

    fn cancel(&mut self) {
        self.upload_sender = None;
        self.cancellation
            .take()
            .expect("network task cancellation decision was already consumed")
            .cancel();
    }

    fn upload_sink_state(&self) -> ffi::NetworkUploadSinkState {
        let Some(sender) = &self.upload_sender else {
            return ffi::NetworkUploadSinkState::Closed;
        };
        if sender.is_closed() {
            ffi::NetworkUploadSinkState::Closed
        } else if sender.capacity() == 0 {
            ffi::NetworkUploadSinkState::Full
        } else {
            ffi::NetworkUploadSinkState::Ready
        }
    }

    fn push_upload_data(&mut self, data: Vec<u8>) -> bool {
        let sender = self
            .upload_sender
            .as_ref()
            .expect("upload data was supplied to a request without a pending stream");
        match sender.try_send(Bytes::from(data)) {
            Ok(()) => true,
            Err(mpsc::error::TrySendError::Closed(_)) => false,
            Err(mpsc::error::TrySendError::Full(_)) => {
                panic!("upload data was pushed while the bounded sink was full")
            }
        }
    }

    fn finish_upload(&mut self) {
        self.upload_sender
            .take()
            .expect("pending upload stream was already finished");
    }
}

async fn drive_network_task(
    task: NetworkDataTaskHyper<monel_network::Created>,
    sender: Sender<TaskEvent>,
) {
    let mut task = match task.start().await {
        Ok(NetworkTaskStart::Receiving(task)) => task,
        Ok(NetworkTaskStart::Cancelled(_)) => {
            send_terminal(&sender, TaskEvent::Cancelled).await;
            return;
        }
        Err(failure) => {
            send_terminal(&sender, TaskEvent::Failed(failure.to_string())).await;
            return;
        }
    };

    if sender
        .send(TaskEvent::Response(response_head(task.metadata())))
        .await
        .is_err()
    {
        return;
    }

    loop {
        match task.next().await {
            Ok(NetworkTaskProgress::Frame(frame, receiving)) => {
                let event = match frame {
                    NetworkResponseFrame::Data(data) => TaskEvent::Data(data.to_vec()),
                    NetworkResponseFrame::Trailers(headers) => {
                        TaskEvent::Trailers(headers_to_ffi(&headers))
                    }
                };
                if sender.send(event).await.is_err() {
                    return;
                }
                task = receiving;
            }
            Ok(NetworkTaskProgress::Completed(_)) => {
                send_terminal(&sender, TaskEvent::Complete).await;
                return;
            }
            Ok(NetworkTaskProgress::Cancelled(_)) => {
                send_terminal(&sender, TaskEvent::Cancelled).await;
                return;
            }
            Err(failure) => {
                send_terminal(&sender, TaskEvent::Failed(failure.to_string())).await;
                return;
            }
        }
    }
}

async fn drive_preconnect(task: NetworkPreconnectTask, sender: Sender<TaskEvent>) {
    match task.start().await {
        Ok(NetworkPreconnectResult::Completed) => {
            send_terminal(&sender, TaskEvent::Complete).await;
        }
        Ok(NetworkPreconnectResult::Cancelled) => {
            send_terminal(&sender, TaskEvent::Cancelled).await;
        }
        Err(error) => {
            send_terminal(&sender, TaskEvent::Failed(error.to_string())).await;
        }
    }
}

async fn send_terminal(sender: &Sender<TaskEvent>, event: TaskEvent) {
    let _result = sender.send(event).await;
}

fn task_identity_and_uri(identifier: u64, url: &str) -> (NetworkTaskIdentifier, Uri) {
    let identifier = NonZeroU64::new(identifier).expect("network task identifier must be nonzero");
    let identifier = NetworkTaskIdentifier::new(identifier);
    let uri = url
        .parse()
        .expect("WebKit supplied an invalid network task URL");
    (identifier, uri)
}

fn request_headers(headers: Vec<ffi::NetworkHeader>) -> HeaderMap {
    let mut result = HeaderMap::with_capacity(headers.len());
    for header in headers {
        let name = HeaderName::from_bytes(header.name.as_bytes())
            .expect("WebKit supplied an invalid HTTP header name");
        let value = HeaderValue::from_bytes(&header.value)
            .expect("WebKit supplied an invalid HTTP header value");
        result.append(name, value);
    }
    result
}

fn upload_elements(
    elements: Vec<ffi::NetworkUploadElement>,
) -> (Vec<NetworkUploadElement>, Option<mpsc::Sender<Bytes>>) {
    let mut upload = Vec::with_capacity(elements.len());
    let mut upload_sender = None;
    for element in elements {
        let element = match element.kind {
            ffi::NetworkUploadElementKind::Data => {
                assert!(
                    element.path.is_empty() && !element.has_length,
                    "data upload element carried file metadata"
                );
                NetworkUploadElement::Data(Bytes::from(element.data))
            }
            ffi::NetworkUploadElementKind::File => {
                assert!(
                    element.data.is_empty(),
                    "file upload element carried inline data"
                );
                let length = element.has_length.then_some(element.length);
                NetworkUploadElement::File(NetworkUploadFile::new(
                    PathBuf::from(element.path),
                    element.offset,
                    length,
                ))
            }
            ffi::NetworkUploadElementKind::Pending => {
                assert!(
                    element.data.is_empty() && element.path.is_empty() && !element.has_length,
                    "pending upload element carried fixed-segment metadata"
                );
                assert!(
                    upload_sender.is_none(),
                    "WebKit supplied more than one pending upload stream"
                );
                let (sender, receiver) = mpsc::channel(8);
                upload_sender = Some(sender);
                NetworkUploadElement::Pending(receiver)
            }
            _ => panic!("WebKit supplied an unknown upload element kind"),
        };
        upload.push(element);
    }
    (upload, upload_sender)
}

fn response_head(metadata: &NetworkResponseMetadata) -> ffi::NetworkResponseHead {
    ffi::NetworkResponseHead {
        status: metadata.status().as_u16(),
        version: version_code(metadata.version()),
        expected_content_length: metadata.expected_content_length().map_or(-1, |length| {
            i64::try_from(length).expect("HTTP response length exceeds WebCore's range")
        }),
        headers: headers_to_ffi(metadata.headers()),
    }
}

fn version_code(version: Version) -> u8 {
    if version == Version::HTTP_09 {
        9
    } else if version == Version::HTTP_10 {
        10
    } else if version == Version::HTTP_11 {
        11
    } else if version == Version::HTTP_2 {
        20
    } else if version == Version::HTTP_3 {
        30
    } else {
        panic!("Hyper returned an unknown HTTP version");
    }
}

fn headers_to_ffi(headers: &HeaderMap) -> Vec<ffi::NetworkHeader> {
    headers
        .iter()
        .map(|(name, value)| ffi::NetworkHeader {
            name: name.as_str().to_owned(),
            value: value.as_bytes().to_vec(),
        })
        .collect()
}

fn ffi_event(event: TaskEvent) -> ffi::NetworkTaskEvent {
    match event {
        TaskEvent::Response(response) => ffi::NetworkTaskEvent {
            kind: ffi::NetworkEventKind::Response,
            response,
            data: Vec::new(),
            trailers: Vec::new(),
            error: String::new(),
        },
        TaskEvent::Data(data) => ffi::NetworkTaskEvent {
            kind: ffi::NetworkEventKind::Data,
            response: empty_response_head(),
            data,
            trailers: Vec::new(),
            error: String::new(),
        },
        TaskEvent::Trailers(trailers) => ffi::NetworkTaskEvent {
            kind: ffi::NetworkEventKind::Trailers,
            response: empty_response_head(),
            data: Vec::new(),
            trailers,
            error: String::new(),
        },
        TaskEvent::Complete => empty_ffi_event(ffi::NetworkEventKind::Complete),
        TaskEvent::Failed(error) => ffi::NetworkTaskEvent {
            kind: ffi::NetworkEventKind::Failed,
            response: empty_response_head(),
            data: Vec::new(),
            trailers: Vec::new(),
            error,
        },
        TaskEvent::Cancelled => empty_ffi_event(ffi::NetworkEventKind::Cancelled),
    }
}

fn empty_ffi_event(kind: ffi::NetworkEventKind) -> ffi::NetworkTaskEvent {
    ffi::NetworkTaskEvent {
        kind,
        response: empty_response_head(),
        data: Vec::new(),
        trailers: Vec::new(),
        error: String::new(),
    }
}

const fn empty_response_head() -> ffi::NetworkResponseHead {
    ffi::NetworkResponseHead {
        status: 0,
        version: 0,
        expected_content_length: -1,
        headers: Vec::new(),
    }
}
