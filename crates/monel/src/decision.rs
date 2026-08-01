//! Consuming embedder decisions for asynchronous `WebKit` policy callbacks.

use std::{error::Error, num::NonZeroU64, path::PathBuf};

use url::Url;

/// Stable identity for one pending policy decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DecisionIdentifier(NonZeroU64);

impl DecisionIdentifier {
    /// Creates an identifier allocated by the owning UI process.
    pub const fn new(value: NonZeroU64) -> Self {
        Self(value)
    }

    /// Returns the value serialized through `WebKit` IPC.
    pub const fn get(self) -> NonZeroU64 {
        self.0
    }
}

/// Immutable information for one requested navigation.
#[derive(Debug, Clone)]
pub struct NavigationRequest {
    /// Destination after `WebCore` URL resolution.
    pub url: Url,
    /// HTTP method selected by `WebCore`.
    pub method: String,
    /// Whether this navigation targets the main frame.
    pub is_main_frame: bool,
    /// Whether user activation initiated the navigation.
    pub has_user_gesture: bool,
}

/// Implements the terminal outcomes of one navigation policy callback.
///
/// Every method consumes the resolver. A concrete resolver therefore cannot
/// complete its `WebKit` callback more than once without unsafe duplication.
pub trait NavigationResolver: Send + 'static {
    /// Resolution failure reported by the UI-process bridge.
    type Error: Error + Send + Sync + 'static;

    /// Continues the navigation.
    ///
    /// # Errors
    ///
    /// Returns the concrete UI-process bridge failure.
    fn allow(self) -> Result<(), Self::Error>;
    /// Cancels the navigation.
    ///
    /// # Errors
    ///
    /// Returns the concrete UI-process bridge failure.
    fn cancel(self) -> Result<(), Self::Error>;
    /// Converts the response into a download.
    ///
    /// # Errors
    ///
    /// Returns the concrete UI-process bridge failure.
    fn download(self) -> Result<(), Self::Error>;
}

/// A move-only navigation decision that must resolve through one terminal path.
#[derive(Debug)]
pub struct NavigationDecision<Resolver: NavigationResolver> {
    identifier: DecisionIdentifier,
    request: NavigationRequest,
    resolver: Resolver,
}

impl<Resolver: NavigationResolver> NavigationDecision<Resolver> {
    /// Creates a decision from the owning UI-process resolver.
    pub fn new(
        identifier: DecisionIdentifier,
        request: NavigationRequest,
        resolver: Resolver,
    ) -> Self {
        Self {
            identifier,
            request,
            resolver,
        }
    }

    /// Returns the stable callback identifier.
    pub const fn identifier(&self) -> DecisionIdentifier {
        self.identifier
    }

    /// Returns the immutable navigation request.
    pub const fn request(&self) -> &NavigationRequest {
        &self.request
    }

    /// Continues the navigation and consumes this decision.
    ///
    /// # Errors
    ///
    /// Returns the concrete resolver failure.
    pub fn allow(self) -> Result<(), Resolver::Error> {
        self.resolver.allow()
    }

    /// Cancels the navigation and consumes this decision.
    ///
    /// # Errors
    ///
    /// Returns the concrete resolver failure.
    pub fn cancel(self) -> Result<(), Resolver::Error> {
        self.resolver.cancel()
    }

    /// Converts the navigation into a download and consumes this decision.
    ///
    /// # Errors
    ///
    /// Returns the concrete resolver failure.
    pub fn download(self) -> Result<(), Resolver::Error> {
        self.resolver.download()
    }
}

/// Immutable information for one origin permission request.
#[derive(Debug, Clone)]
pub struct PermissionRequest<Kind> {
    /// Requesting security origin.
    pub origin: Url,
    /// Permission kind supplied by the embedder's typed policy layer.
    pub kind: Kind,
}

/// Implements the terminal outcomes of one permission callback.
pub trait PermissionResolver: Send + 'static {
    /// Resolution failure reported by the UI-process bridge.
    type Error: Error + Send + Sync + 'static;

    /// Grants the requested permission.
    ///
    /// # Errors
    ///
    /// Returns the concrete UI-process bridge failure.
    fn grant(self) -> Result<(), Self::Error>;
    /// Denies the requested permission.
    ///
    /// # Errors
    ///
    /// Returns the concrete UI-process bridge failure.
    fn deny(self) -> Result<(), Self::Error>;
}

/// A move-only permission decision with an application-selected request kind.
#[derive(Debug)]
pub struct PermissionDecision<Kind, Resolver: PermissionResolver> {
    identifier: DecisionIdentifier,
    request: PermissionRequest<Kind>,
    resolver: Resolver,
}

impl<Kind, Resolver: PermissionResolver> PermissionDecision<Kind, Resolver> {
    /// Creates a decision from the owning UI-process resolver.
    pub fn new(
        identifier: DecisionIdentifier,
        request: PermissionRequest<Kind>,
        resolver: Resolver,
    ) -> Self {
        Self {
            identifier,
            request,
            resolver,
        }
    }

    /// Returns the stable callback identifier.
    pub const fn identifier(&self) -> DecisionIdentifier {
        self.identifier
    }

    /// Returns the immutable permission request.
    pub const fn request(&self) -> &PermissionRequest<Kind> {
        &self.request
    }

    /// Grants the request and consumes this decision.
    ///
    /// # Errors
    ///
    /// Returns the concrete resolver failure.
    pub fn grant(self) -> Result<(), Resolver::Error> {
        self.resolver.grant()
    }

    /// Denies the request and consumes this decision.
    ///
    /// # Errors
    ///
    /// Returns the concrete resolver failure.
    pub fn deny(self) -> Result<(), Resolver::Error> {
        self.resolver.deny()
    }
}

/// Authentication credentials supplied to `WebKit`.
#[derive(Debug, Clone, zeroize::Zeroize, zeroize::ZeroizeOnDrop)]
pub struct Credential {
    /// User name sent to the authenticated endpoint.
    pub username: String,
    /// Secret erased when the credential is dropped.
    pub password: String,
}

/// Immutable information for one HTTP authentication challenge.
#[derive(Debug, Clone)]
pub struct AuthenticationChallenge {
    /// Challenging origin.
    pub origin: Url,
    /// Authentication scheme as normalized by `WebKit`.
    pub scheme: String,
    /// Server-provided protection-space realm.
    pub realm: Option<String>,
    /// Number of preceding failures for this challenge.
    pub previous_failure_count: u32,
}

/// Implements the terminal outcomes of one authentication challenge.
pub trait AuthenticationResolver: Send + 'static {
    /// Resolution failure reported by the UI-process bridge.
    type Error: Error + Send + Sync + 'static;

    /// Uses the supplied credential.
    ///
    /// # Errors
    ///
    /// Returns the concrete UI-process bridge failure.
    fn authenticate(self, credential: Credential) -> Result<(), Self::Error>;
    /// Continues with `WebKit`'s default handling.
    ///
    /// # Errors
    ///
    /// Returns the concrete UI-process bridge failure.
    fn perform_default_handling(self) -> Result<(), Self::Error>;
    /// Cancels the authentication challenge.
    ///
    /// # Errors
    ///
    /// Returns the concrete UI-process bridge failure.
    fn cancel(self) -> Result<(), Self::Error>;
}

/// A move-only authentication decision.
#[derive(Debug)]
pub struct AuthenticationDecision<Resolver: AuthenticationResolver> {
    identifier: DecisionIdentifier,
    challenge: AuthenticationChallenge,
    resolver: Resolver,
}

impl<Resolver: AuthenticationResolver> AuthenticationDecision<Resolver> {
    /// Creates a decision from the owning UI-process resolver.
    pub fn new(
        identifier: DecisionIdentifier,
        challenge: AuthenticationChallenge,
        resolver: Resolver,
    ) -> Self {
        Self {
            identifier,
            challenge,
            resolver,
        }
    }

    /// Returns the stable callback identifier.
    pub const fn identifier(&self) -> DecisionIdentifier {
        self.identifier
    }

    /// Returns the immutable challenge.
    pub const fn challenge(&self) -> &AuthenticationChallenge {
        &self.challenge
    }

    /// Supplies a credential and consumes this decision.
    ///
    /// # Errors
    ///
    /// Returns the concrete resolver failure.
    pub fn authenticate(self, credential: Credential) -> Result<(), Resolver::Error> {
        self.resolver.authenticate(credential)
    }

    /// Uses `WebKit`'s default handling and consumes this decision.
    ///
    /// # Errors
    ///
    /// Returns the concrete resolver failure.
    pub fn perform_default_handling(self) -> Result<(), Resolver::Error> {
        self.resolver.perform_default_handling()
    }

    /// Cancels the challenge and consumes this decision.
    ///
    /// # Errors
    ///
    /// Returns the concrete resolver failure.
    pub fn cancel(self) -> Result<(), Resolver::Error> {
        self.resolver.cancel()
    }
}

/// Immutable information for one proposed download.
#[derive(Debug, Clone)]
pub struct DownloadRequest {
    /// Final response URL.
    pub url: Url,
    /// Server-proposed filename after `WebKit` sanitization.
    pub suggested_filename: String,
    /// Observed response size, when the server supplied one.
    pub expected_content_length: Option<u64>,
}

/// Implements the terminal outcomes of one download destination callback.
pub trait DownloadResolver: Send + 'static {
    /// Resolution failure reported by the UI-process bridge.
    type Error: Error + Send + Sync + 'static;

    /// Starts the download at an absolute destination path.
    ///
    /// # Errors
    ///
    /// Returns the concrete UI-process bridge failure.
    fn start(self, destination: PathBuf) -> Result<(), Self::Error>;
    /// Cancels the download.
    ///
    /// # Errors
    ///
    /// Returns the concrete UI-process bridge failure.
    fn cancel(self) -> Result<(), Self::Error>;
}

/// A move-only download destination decision.
#[derive(Debug)]
pub struct DownloadDecision<Resolver: DownloadResolver> {
    identifier: DecisionIdentifier,
    request: DownloadRequest,
    resolver: Resolver,
}

impl<Resolver: DownloadResolver> DownloadDecision<Resolver> {
    /// Creates a decision from the owning UI-process resolver.
    pub fn new(
        identifier: DecisionIdentifier,
        request: DownloadRequest,
        resolver: Resolver,
    ) -> Self {
        Self {
            identifier,
            request,
            resolver,
        }
    }

    /// Returns the stable callback identifier.
    pub const fn identifier(&self) -> DecisionIdentifier {
        self.identifier
    }

    /// Returns the immutable download request.
    pub const fn request(&self) -> &DownloadRequest {
        &self.request
    }

    /// Starts the download and consumes this decision.
    ///
    /// # Panics
    ///
    /// Panics before invoking the resolver when `destination` is relative.
    ///
    /// # Errors
    ///
    /// Returns the concrete resolver failure.
    pub fn start(self, destination: PathBuf) -> Result<(), Resolver::Error> {
        assert!(
            destination.is_absolute(),
            "Monel download destinations must be absolute"
        );
        self.resolver.start(destination)
    }

    /// Cancels the download and consumes this decision.
    ///
    /// # Errors
    ///
    /// Returns the concrete resolver failure.
    pub fn cancel(self) -> Result<(), Resolver::Error> {
        self.resolver.cancel()
    }
}

#[cfg(test)]
mod tests {
    use std::{convert::Infallible, num::NonZeroU64, sync::mpsc};

    use super::{DecisionIdentifier, NavigationDecision, NavigationRequest, NavigationResolver};

    struct NavigationProbe(mpsc::Sender<&'static str>);

    impl NavigationResolver for NavigationProbe {
        type Error = Infallible;

        fn allow(self) -> Result<(), Self::Error> {
            self.0.send("allow").expect("test receiver remains alive");
            Ok(())
        }

        fn cancel(self) -> Result<(), Self::Error> {
            self.0.send("cancel").expect("test receiver remains alive");
            Ok(())
        }

        fn download(self) -> Result<(), Self::Error> {
            self.0
                .send("download")
                .expect("test receiver remains alive");
            Ok(())
        }
    }

    #[test]
    fn navigation_resolution_consumes_the_only_resolver() {
        let (sender, receiver) = mpsc::channel();
        let request = NavigationRequest {
            url: "https://github.com/WebKit/WebKit"
                .parse()
                .expect("acceptance URL"),
            method: "GET".into(),
            is_main_frame: true,
            has_user_gesture: true,
        };
        NavigationDecision::new(
            DecisionIdentifier::new(NonZeroU64::MIN),
            request,
            NavigationProbe(sender),
        )
        .allow()
        .expect("infallible resolver");

        assert_eq!(receiver.recv().expect("one resolution"), "allow");
        assert!(receiver.try_recv().is_err());
    }
}
