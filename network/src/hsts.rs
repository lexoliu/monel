//! RFC 6797 state and the pinned Chromium HSTS preload database.

use std::{
    collections::BTreeMap,
    io::Write,
    path::PathBuf,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use headers::{HeaderMapExt, StrictTransportSecurity};
use hyper::{HeaderMap, Uri};
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;
use thiserror::Error;
use tokio::{
    runtime::Handle,
    sync::{mpsc, oneshot},
};
use url::{Host, Url};

const DATABASE: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../third_party/hstspreload/hstspreload/hstspreload.bin"
));
const JUMP_TABLE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hsts-jump-table.bin"));
const GTLDS: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/hsts-include-subdomains-gtlds.bin"
));
const LAYERS: usize = 5;
const BUCKETS_PER_LAYER: usize = 256;
const JUMP_ENTRY_BYTES: usize = 8;
const ABSENT: u32 = u32::MAX;
const IS_LEAF: u8 = 0x80;
const INCLUDE_SUBDOMAINS: u8 = 0x40;
const STORE_VERSION: u32 = 1;
const COMMAND_CAPACITY: usize = 64;
const STORE_FILE_NAME: &str = "monel-hsts.json";
const HSTS_PERSIST_EXPIRY_SLACK_SECS: u64 = 60;
const HSTS_PERSIST_COALESCE_WINDOW: Duration = Duration::from_millis(2);

/// Request-specific permissions derived from `WebKit` privacy policy.
#[derive(Debug, Clone, Copy)]
pub struct HstsRequestPolicy {
    allow_upgrade: bool,
    allow_storage: bool,
}

impl HstsRequestPolicy {
    /// Creates policy after `WebKit` applies its top-level and cookie-blocking rules.
    pub const fn new(allow_upgrade: bool, allow_storage: bool) -> Self {
        Self {
            allow_upgrade,
            allow_storage,
        }
    }

    pub(crate) const fn allows_upgrade(self) -> bool {
        self.allow_upgrade
    }

    pub(crate) const fn allows_storage(self) -> bool {
        self.allow_storage
    }
}

/// Fail-fast errors from persistent or dynamic HSTS processing.
#[derive(Debug, Error)]
pub enum HstsError {
    /// The HSTS service owner stopped before completing a command.
    #[error("HSTS state owner stopped before completing the operation")]
    OwnerStopped,
    /// The persistent store could not be read or atomically replaced.
    #[error("HSTS persistent store could not {operation} at {path}: {source}")]
    Storage {
        /// Operation that failed.
        operation: &'static str,
        /// Exact persistent-store path.
        path: PathBuf,
        /// Operating-system error.
        #[source]
        source: std::io::Error,
    },
    /// The persistent store contains malformed or unsupported data.
    #[error("HSTS persistent store is invalid: {0}")]
    InvalidStore(#[from] serde_json::Error),
    /// The persistent store uses a schema newer or older than this binary.
    #[error(
        "HSTS persistent store at {path} has unsupported version {found}; expected {supported}"
    )]
    UnsupportedStoreVersion {
        /// Exact persistent-store path.
        path: PathBuf,
        /// Version found in the file.
        found: u32,
        /// Only version accepted by this binary.
        supported: u32,
    },
    /// Actor initialization failed before it could accept requests.
    #[error("HSTS state initialization failed: {0}")]
    Initialization(String),
    /// A blocking persistence operation failed to join.
    #[error("HSTS persistence worker failed: {0}")]
    PersistenceWorker(#[from] tokio::task::JoinError),
    /// The request URI cannot be represented as an RFC 6797 URL.
    #[error("HSTS request URL is invalid: {0}")]
    InvalidUrl(#[from] url::ParseError),
    /// URL mutation rejected a known HTTP-family scheme.
    #[error("HSTS could not replace the request URL scheme")]
    SchemeMutation,
    /// The received max-age cannot be represented as an absolute timestamp.
    #[error("HSTS max-age overflows the supported absolute timestamp")]
    MaxAgeOverflow,
}

/// A session-scoped handle whose state is owned by one asynchronous task.
#[derive(Clone)]
pub struct HstsService {
    commands: mpsc::Sender<Command>,
}

enum Command {
    ShouldUpgrade {
        host: String,
        response: oneshot::Sender<Result<bool, HstsError>>,
    },
    Observe {
        host: String,
        policy: DynamicPolicy,
        response: oneshot::Sender<Result<(), HstsError>>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DynamicPolicy {
    expires_at_unix_seconds: u64,
    include_subdomains: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct PersistentStore {
    version: u32,
    entries: BTreeMap<String, DynamicPolicy>,
}

impl HstsService {
    /// Creates an actor backed by `storage_directory`, or an ephemeral actor
    /// when no directory was supplied.
    pub fn new(runtime: &Handle, storage_directory: Option<PathBuf>) -> Self {
        Self::spawn(runtime, storage_directory).0
    }

    fn spawn(
        runtime: &Handle,
        storage_directory: Option<PathBuf>,
    ) -> (Self, tokio::task::JoinHandle<()>) {
        let (commands, receiver) = mpsc::channel(COMMAND_CAPACITY);
        let owner = runtime.spawn(run_owner(receiver, storage_directory));
        (Self { commands }, owner)
    }

    /// Returns an HTTPS target before transport starts when policy requires it.
    ///
    /// # Errors
    ///
    /// Returns a storage, state-owner, or URL error without sending the request.
    pub async fn upgraded_uri(
        &self,
        uri: &Uri,
        policy: HstsRequestPolicy,
    ) -> Result<Option<Uri>, HstsError> {
        if !policy.allows_upgrade() || uri.scheme_str() != Some("http") {
            return Ok(None);
        }
        let Some(host) = normalized_domain(uri) else {
            return Ok(None);
        };
        let should_upgrade = if preloaded(&host) {
            true
        } else {
            let (response, answer) = oneshot::channel();
            self.commands
                .send(Command::ShouldUpgrade { host, response })
                .await
                .map_err(|_| HstsError::OwnerStopped)?;
            answer.await.map_err(|_| HstsError::OwnerStopped)??
        };
        should_upgrade.then(|| upgrade_http_uri(uri)).transpose()
    }

    /// Applies a valid HTTPS Strict-Transport-Security response before its
    /// headers are exposed to `WebKit`.
    ///
    /// # Errors
    ///
    /// Returns persistent-store failures rather than silently losing policy.
    pub async fn observe_secure_response(
        &self,
        uri: &Uri,
        headers: &HeaderMap,
        policy: HstsRequestPolicy,
    ) -> Result<(), HstsError> {
        if !policy.allows_storage() || uri.scheme_str() != Some("https") {
            return Ok(());
        }
        let Some(header) = headers.typed_get::<StrictTransportSecurity>() else {
            return Ok(());
        };
        let Some(host) = normalized_domain(uri) else {
            return Ok(());
        };
        let now = unix_seconds();
        let dynamic_policy = DynamicPolicy {
            expires_at_unix_seconds: now
                .checked_add(header.max_age().as_secs())
                .ok_or(HstsError::MaxAgeOverflow)?,
            include_subdomains: header.include_subdomains(),
        };
        let (response, answer) = oneshot::channel();
        self.commands
            .send(Command::Observe {
                host,
                policy: dynamic_policy,
                response,
            })
            .await
            .map_err(|_| HstsError::OwnerStopped)?;
        answer.await.map_err(|_| HstsError::OwnerStopped)?
    }
}

async fn run_owner(mut receiver: mpsc::Receiver<Command>, storage_directory: Option<PathBuf>) {
    let storage_path = storage_directory.map(|directory| directory.join(STORE_FILE_NAME));
    let state = load_store(storage_path.as_ref()).await;
    let mut entries = match state {
        Ok(entries) => entries,
        Err(error) => {
            while let Some(command) = receiver.recv().await {
                reject_command(command, error.to_string());
            }
            return;
        }
    };

    let mut dirty = false;
    let mut flush_deadline: Option<tokio::time::Instant> = None;

    loop {
        let command = if let Some(deadline) = flush_deadline {
            tokio::select! {
                biased;
                maybe_command = receiver.recv() => maybe_command,
                () = tokio::time::sleep_until(deadline) => {
                    flush_deadline = None;
                    if dirty {
                        dirty = false;
                        if let Err(error) = persist_store(storage_path.as_ref(), &entries).await {
                            tracing::warn!(%error, "failed to persist HSTS store");
                        }
                    }
                    continue;
                }
            }
        } else {
            receiver.recv().await
        };

        let Some(command) = command else {
            break;
        };

        match command {
            Command::ShouldUpgrade { host, response } => {
                let result = Ok(dynamic_match(&entries, &host, unix_seconds()));
                let _ignored = response.send(result);
            }
            Command::Observe {
                host,
                policy,
                response,
            } => {
                let now = unix_seconds();
                let before_len = entries.len();
                entries.retain(|_, existing| existing.expires_at_unix_seconds > now);
                let mut changed = entries.len() != before_len;
                if policy.expires_at_unix_seconds <= now {
                    if entries.remove(&host).is_some() {
                        changed = true;
                    }
                } else {
                    let unchanged = entries.get(&host).is_some_and(|existing| {
                        existing.include_subdomains == policy.include_subdomains
                            && existing
                                .expires_at_unix_seconds
                                .abs_diff(policy.expires_at_unix_seconds)
                                < HSTS_PERSIST_EXPIRY_SLACK_SECS
                    });
                    entries.insert(host, policy);
                    if !unchanged {
                        changed = true;
                    }
                }
                // Reply immediately after updating in-memory state so response
                // headers never block on serialized filesystem writes.
                let _ignored = response.send(Ok(()));
                if changed && storage_path.is_some() {
                    dirty = true;
                    if flush_deadline.is_none() {
                        flush_deadline =
                            Some(tokio::time::Instant::now() + HSTS_PERSIST_COALESCE_WINDOW);
                    }
                }
            }
        }
    }

    if dirty && let Err(error) = persist_store(storage_path.as_ref(), &entries).await {
        tracing::warn!(%error, "failed to flush HSTS store on shutdown");
    }
}

fn reject_command(command: Command, message: String) {
    let error = HstsError::Initialization(message);
    match command {
        Command::ShouldUpgrade { response, .. } => {
            let _ignored = response.send(Err(error));
        }
        Command::Observe { response, .. } => {
            let _ignored = response.send(Err(error));
        }
    }
}

async fn load_store(path: Option<&PathBuf>) -> Result<BTreeMap<String, DynamicPolicy>, HstsError> {
    let Some(path) = path else {
        return Ok(BTreeMap::new());
    };
    let Some(directory) = path.parent() else {
        unreachable!("HSTS store path always has a directory");
    };
    tokio::fs::create_dir_all(directory)
        .await
        .map_err(|source| HstsError::Storage {
            operation: "create directory",
            path: directory.to_path_buf(),
            source,
        })?;
    let bytes = match tokio::fs::read(path).await {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(BTreeMap::new());
        }
        Err(source) => {
            return Err(HstsError::Storage {
                operation: "read",
                path: path.clone(),
                source,
            });
        }
    };
    let mut store: PersistentStore = serde_json::from_slice(&bytes)?;
    if store.version != STORE_VERSION {
        return Err(HstsError::UnsupportedStoreVersion {
            path: path.clone(),
            found: store.version,
            supported: STORE_VERSION,
        });
    }
    let now = unix_seconds();
    store
        .entries
        .retain(|_, policy| policy.expires_at_unix_seconds > now);
    Ok(store.entries)
}

async fn persist_store(
    path: Option<&PathBuf>,
    entries: &BTreeMap<String, DynamicPolicy>,
) -> Result<(), HstsError> {
    let Some(path) = path else {
        return Ok(());
    };
    let bytes = serde_json::to_vec(&PersistentStore {
        version: STORE_VERSION,
        entries: entries.clone(),
    })?;
    let path = path.clone();
    let error_path = path.clone();
    let result =
        tokio::task::spawn_blocking(move || -> Result<(), (&'static str, std::io::Error)> {
            let directory = path
                .parent()
                .expect("HSTS store path always has a directory");
            let mut file = NamedTempFile::new_in(directory)
                .map_err(|source| ("create atomic temporary file", source))?;
            file.write_all(&bytes)
                .map_err(|source| ("write atomic temporary file", source))?;
            file.flush()
                .map_err(|source| ("flush atomic temporary file", source))?;
            file.persist(path)
                .map_err(|error| ("commit atomic temporary file", error.error))?;
            Ok(())
        })
        .await?;
    result.map_err(|(operation, source)| HstsError::Storage {
        operation,
        path: error_path,
        source,
    })?;
    Ok(())
}

fn normalized_domain(uri: &Uri) -> Option<String> {
    let host = uri.host()?.trim_end_matches('.').to_ascii_lowercase();
    match Host::parse(&host).ok()? {
        Host::Domain(domain) => Some(domain),
        Host::Ipv4(_) | Host::Ipv6(_) => None,
    }
}

fn upgrade_http_uri(uri: &Uri) -> Result<Uri, HstsError> {
    let mut url = Url::parse(&uri.to_string())?;
    let explicit_http_port = url.port() == Some(80);
    url.set_scheme("https")
        .map_err(|()| HstsError::SchemeMutation)?;
    if explicit_http_port {
        url.set_port(Some(443))
            .map_err(|()| HstsError::SchemeMutation)?;
    }
    Ok(url
        .as_str()
        .parse()
        .expect("URL crate produced a valid HTTPS URI"))
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock precedes the Unix epoch")
        .as_secs()
}

fn dynamic_match(entries: &BTreeMap<String, DynamicPolicy>, host: &str, now: u64) -> bool {
    if entries
        .get(host)
        .is_some_and(|policy| policy.expires_at_unix_seconds > now)
    {
        return true;
    }
    host.match_indices('.').any(|(index, _)| {
        entries
            .get(&host[index + 1..])
            .is_some_and(|policy| policy.expires_at_unix_seconds > now && policy.include_subdomains)
    })
}

fn preloaded(host: &str) -> bool {
    let labels: Vec<&[u8]> = host.as_bytes().rsplit(|byte| *byte == b'.').collect();
    if gtld_includes_subdomains(labels[0]) {
        return true;
    }
    for (layer, label) in labels.iter().enumerate() {
        if layer >= LAYERS {
            return false;
        }
        let Some(entries) = jump_entries(layer, crc8(label)) else {
            return false;
        };
        let mut continued = false;
        for entry in (EntryIterator { remaining: entries }) {
            if entry.is_leaf {
                if entry.label == host.as_bytes()
                    || (entry.include_subdomains
                        && host.as_bytes().ends_with(entry.label)
                        && host.as_bytes()[host.len() - entry.label.len() - 1] == b'.')
                {
                    return true;
                }
            } else if entry.label == *label {
                continued = true;
                break;
            }
        }
        if !continued {
            return false;
        }
    }
    false
}

fn gtld_includes_subdomains(label: &[u8]) -> bool {
    GTLDS
        .split(|byte| *byte == 0)
        .any(|candidate| candidate == label)
}

fn jump_entries(layer: usize, checksum: u8) -> Option<&'static [u8]> {
    let index = (layer * BUCKETS_PER_LAYER + usize::from(checksum)) * JUMP_ENTRY_BYTES;
    let offset = u32::from_le_bytes(
        JUMP_TABLE[index..index + 4]
            .try_into()
            .expect("compiled HSTS jump offset"),
    );
    if offset == ABSENT {
        return None;
    }
    let length = u32::from_le_bytes(
        JUMP_TABLE[index + 4..index + 8]
            .try_into()
            .expect("compiled HSTS jump length"),
    );
    let start = usize::try_from(offset).expect("HSTS offset fits usize");
    let end = start + usize::try_from(length).expect("HSTS length fits usize");
    Some(&DATABASE[start..end])
}

struct Entry<'a> {
    is_leaf: bool,
    include_subdomains: bool,
    label: &'a [u8],
}

struct EntryIterator<'a> {
    remaining: &'a [u8],
}

impl<'a> Iterator for EntryIterator<'a> {
    type Item = Entry<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining.is_empty() {
            return None;
        }
        let flags = self.remaining[0];
        let length = usize::from(self.remaining[1]);
        let label = &self.remaining[2..2 + length];
        self.remaining = &self.remaining[2 + length..];
        Some(Entry {
            is_leaf: flags & IS_LEAF != 0,
            include_subdomains: flags & INCLUDE_SUBDOMAINS != 0,
            label,
        })
    }
}

fn crc8(bytes: &[u8]) -> u8 {
    bytes.iter().fold(0, |checksum, byte| {
        let mut value = checksum ^ byte;
        for _ in 0..8 {
            value = if value & 0x80 == 0 {
                value << 1
            } else {
                (value << 1) ^ 0x07
            };
        }
        value
    })
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, time::Duration};

    use hyper::{HeaderMap, Uri};
    use tempfile::tempdir;

    use super::{
        DynamicPolicy, HstsError, HstsRequestPolicy, HstsService, PersistentStore, STORE_FILE_NAME,
        dynamic_match, preloaded, unix_seconds,
    };

    #[test]
    fn pinned_database_matches_exact_and_inherited_hosts() {
        assert!(preloaded("github.com"));
        assert!(preloaded("www.github.com"));
        assert!(preloaded("www.youtube.com"));
        assert!(preloaded("project.app"));
        assert!(!preloaded("example.com"));
    }

    #[test]
    fn dynamic_policy_requires_include_subdomains_for_children() {
        let now = unix_seconds();
        let mut entries = BTreeMap::new();
        entries.insert(
            "webkit.org".to_owned(),
            DynamicPolicy {
                expires_at_unix_seconds: now + 60,
                include_subdomains: false,
            },
        );
        assert!(dynamic_match(&entries, "webkit.org", now));
        assert!(!dynamic_match(&entries, "bugs.webkit.org", now));
        entries
            .get_mut("webkit.org")
            .expect("policy")
            .include_subdomains = true;
        assert!(dynamic_match(&entries, "bugs.webkit.org", now));
    }

    #[tokio::test]
    async fn preload_upgrade_preserves_target_and_maps_explicit_port() {
        let service = HstsService::new(&tokio::runtime::Handle::current(), None);
        let upgraded = service
            .upgraded_uri(
                &"http://www.youtube.com:80/results?search_query=webkit"
                    .parse::<Uri>()
                    .expect("URI"),
                HstsRequestPolicy::new(true, true),
            )
            .await
            .expect("HSTS lookup")
            .expect("preloaded host");
        assert_eq!(
            upgraded,
            "https://www.youtube.com/results?search_query=webkit"
                .parse::<Uri>()
                .expect("URI")
        );
    }

    #[tokio::test]
    async fn observed_policy_is_persistent_and_removable() {
        let directory = tempdir().expect("temporary directory");
        let policy = HstsRequestPolicy::new(true, true);
        let start = || {
            HstsService::spawn(
                &tokio::runtime::Handle::current(),
                Some(directory.path().to_path_buf()),
            )
        };
        let (mut service, mut owner) = start();
        let uri = "https://webkit.org/".parse::<Uri>().expect("URI");
        let child = "http://bugs.webkit.org/".parse::<Uri>().expect("URI");
        for (header, upgrade) in [
            ("max-age=60; includeSubDomains", true),
            ("max-age=0", false),
        ] {
            let mut headers = HeaderMap::new();
            headers.insert(
                hyper::header::STRICT_TRANSPORT_SECURITY,
                header.parse().expect("header"),
            );
            service
                .observe_secure_response(&uri, &headers, policy)
                .await
                .expect("observe policy");
            assert_eq!(
                service
                    .upgraded_uri(&child, policy)
                    .await
                    .expect("lookup")
                    .is_some(),
                upgrade
            );

            // Observation only acknowledges the in-memory change. Closing
            // the command channel lets the owner finish its pending write.
            drop(service);
            tokio::time::timeout(Duration::from_secs(1), owner)
                .await
                .expect("HSTS owner did not finish flushing")
                .expect("HSTS owner panicked");
            (service, owner) = start();
            assert_eq!(
                service
                    .upgraded_uri(&child, policy)
                    .await
                    .expect("restart lookup")
                    .is_some(),
                upgrade
            );
        }
    }

    #[tokio::test]
    async fn unsupported_store_version_is_rejected_without_stopping_the_actor() {
        let directory = tempdir().expect("temporary directory");
        let store = PersistentStore {
            version: 2,
            entries: BTreeMap::new(),
        };
        tokio::fs::write(
            directory.path().join(STORE_FILE_NAME),
            serde_json::to_vec(&store).expect("serialize store"),
        )
        .await
        .expect("write store");
        let service = HstsService::new(
            &tokio::runtime::Handle::current(),
            Some(directory.path().to_path_buf()),
        );
        let uri = "http://http.badssl.com/".parse::<Uri>().expect("URI");

        for _ in 0..2 {
            let error = service
                .upgraded_uri(&uri, HstsRequestPolicy::new(true, true))
                .await
                .expect_err("unsupported store version");
            assert!(matches!(error, HstsError::Initialization(_)));
            assert!(error.to_string().contains("unsupported version 2"));
        }
    }

    #[tokio::test]
    async fn max_age_overflow_is_rejected() {
        let service = HstsService::new(&tokio::runtime::Handle::current(), None);
        let uri = "https://webkit.org/".parse::<Uri>().expect("URI");
        let mut headers = HeaderMap::new();
        headers.insert(
            hyper::header::STRICT_TRANSPORT_SECURITY,
            format!("max-age={}", u64::MAX).parse().expect("header"),
        );
        let error = service
            .observe_secure_response(&uri, &headers, HstsRequestPolicy::new(true, true))
            .await
            .expect_err("overflowing max-age");
        assert!(matches!(error, HstsError::MaxAgeOverflow));
    }
}
