//! Hyper and rustls network-session foundation for `WebKit` `NetworkProcess`.

use bytes::Bytes;
use http_body_util::Empty;
use hyper::{Request, Response, Uri, body::Incoming};
use hyper_rustls::{HttpsConnector, HttpsConnectorBuilder};
use hyper_util::{
    client::legacy::{Client, connect::HttpConnector},
    rt::TokioExecutor,
};
use thiserror::Error;

type HttpsClient = Client<HttpsConnector<HttpConnector>, Empty<Bytes>>;

/// Errors produced while constructing or executing the production transport.
#[derive(Debug, Error)]
pub enum NetworkError {
    /// Native trust roots could not be loaded.
    #[error("failed to load native trust roots: {0}")]
    NativeTrust(#[from] std::io::Error),
    /// Hyper rejected or failed the request.
    #[error("Hyper request failed: {0}")]
    Hyper(#[from] hyper_util::client::legacy::Error),
    /// Hyper rejected the HTTP request structure.
    #[error("invalid HTTP request: {0}")]
    Http(#[from] hyper::http::Error),
}

/// The single production HTTP and TLS session used by `NetworkProcess`.
#[derive(Clone)]
pub struct NetworkSessionHyper {
    client: HttpsClient,
}

impl NetworkSessionHyper {
    /// Constructs a session using rustls, native trust roots, HTTP/1.1, and
    /// HTTP/2. No alternative HTTP or TLS backend is installed.
    ///
    /// # Errors
    ///
    /// Returns [`NetworkError::NativeTrust`] when system trust roots cannot be
    /// loaded.
    pub fn new() -> Result<Self, NetworkError> {
        let provider = rustls::crypto::aws_lc_rs::default_provider();
        let connector = HttpsConnectorBuilder::new()
            .with_provider_and_native_roots(provider)?
            .https_or_http()
            .enable_http1()
            .enable_http2()
            .build();
        let client = Client::builder(TokioExecutor::new()).build(connector);
        Ok(Self { client })
    }

    /// Executes a streaming GET. Dropping the returned future cancels interest
    /// in the task; explicit `WebKit` cancellation wiring is added in Phase 1.
    ///
    /// # Errors
    ///
    /// Returns a typed request-construction or Hyper transport error.
    pub async fn get(&self, uri: Uri) -> Result<Response<Incoming>, NetworkError> {
        tracing::debug!(scheme = ?uri.scheme_str(), authority = ?uri.authority(), "starting request");
        let request = Request::get(uri).body(Empty::new())?;
        Ok(self.client.request(request).await?)
    }
}
