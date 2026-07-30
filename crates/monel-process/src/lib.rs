//! Strongly typed process identities and launch descriptions.

use std::{
    fmt::{self, Display, Formatter},
    marker::PhantomData,
    num::NonZeroU64,
    path::PathBuf,
};

use thiserror::Error;

/// Identifies one kind of Monel process at compile time.
pub trait ProcessRole: Send + Sync + 'static {
    /// Stable process name used by tracing and executable discovery.
    const NAME: &'static str;
}

/// The `UIProcess` role.
#[derive(Debug)]
pub struct UiProcess;

/// The `WebContent` process role.
#[derive(Debug)]
pub struct WebContentProcess;

/// The `NetworkProcess` role.
#[derive(Debug)]
pub struct NetworkProcess;

/// The `GPUProcess` role.
#[derive(Debug)]
pub struct GpuProcess;

impl ProcessRole for UiProcess {
    const NAME: &'static str = "UIProcess";
}

impl ProcessRole for WebContentProcess {
    const NAME: &'static str = "WebContent";
}

impl ProcessRole for NetworkProcess {
    const NAME: &'static str = "NetworkProcess";
}

impl ProcessRole for GpuProcess {
    const NAME: &'static str = "GPUProcess";
}

/// A nonzero identifier whose domain is selected by `Domain`.
#[derive(PartialEq, Eq, Hash)]
pub struct Identifier<Domain> {
    value: NonZeroU64,
    domain: PhantomData<fn() -> Domain>,
}

impl<Domain> Identifier<Domain> {
    /// Returns the underlying nonzero integer for IPC serialization.
    pub const fn get(self) -> NonZeroU64 {
        self.value
    }
}

impl<Domain> Clone for Identifier<Domain> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Domain> Copy for Identifier<Domain> {}

impl<Domain> fmt::Debug for Identifier<Domain> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("Identifier")
            .field(&self.value)
            .finish()
    }
}

impl<Domain> Display for Identifier<Domain> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.value, formatter)
    }
}

/// Error returned when an identifier domain is exhausted.
#[derive(Debug, Error)]
#[error("the {domain} identifier domain is exhausted")]
pub struct IdentifierExhausted {
    domain: &'static str,
}

/// An explicitly owned identifier source.
///
/// Monel passes this value through the owning process instead of using global
/// counters. Moving it transfers allocation authority.
#[derive(Debug)]
pub struct IdentifierSource<Domain> {
    next: NonZeroU64,
    domain_name: &'static str,
    domain: PhantomData<fn() -> Domain>,
}

impl<Domain> IdentifierSource<Domain> {
    /// Creates an identifier source whose first allocation is `first`.
    pub const fn new(first: NonZeroU64, domain_name: &'static str) -> Self {
        Self {
            next: first,
            domain_name,
            domain: PhantomData,
        }
    }

    /// Allocates the next identifier or fails before wrapping the domain.
    ///
    /// # Errors
    ///
    /// Returns [`IdentifierExhausted`] when allocating another value would
    /// wrap the nonzero identifier domain.
    pub fn allocate(&mut self) -> Result<Identifier<Domain>, IdentifierExhausted> {
        let allocated = self.next;
        self.next = NonZeroU64::new(allocated.get().checked_add(1).ok_or(IdentifierExhausted {
            domain: self.domain_name,
        })?)
        .ok_or(IdentifierExhausted {
            domain: self.domain_name,
        })?;
        Ok(Identifier {
            value: allocated,
            domain: PhantomData,
        })
    }
}

/// A fully resolved launch request for one process role.
#[derive(Debug)]
pub struct ProcessLaunch<R: ProcessRole> {
    /// The process identifier.
    pub identifier: Identifier<R>,
    /// The exact auxiliary-process executable.
    pub executable: PathBuf,
    /// Command-line arguments owned by the child.
    pub arguments: Vec<String>,
    role: PhantomData<fn() -> R>,
}

impl<R: ProcessRole> ProcessLaunch<R> {
    /// Creates a typed process launch request.
    pub fn new(identifier: Identifier<R>, executable: PathBuf, arguments: Vec<String>) -> Self {
        Self {
            identifier,
            executable,
            arguments,
            role: PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{IdentifierSource, NetworkProcess};
    use std::num::NonZeroU64;

    #[test]
    fn identifiers_are_monotonic_and_nonzero() {
        let mut source =
            IdentifierSource::<NetworkProcess>::new(NonZeroU64::MIN, "network-process");
        assert_eq!(source.allocate().expect("first identifier").get().get(), 1);
        assert_eq!(source.allocate().expect("second identifier").get().get(), 2);
    }

    #[test]
    fn exhaustion_fails_before_wraparound() {
        let mut source = IdentifierSource::<NetworkProcess>::new(
            NonZeroU64::new(u64::MAX).expect("u64::MAX is nonzero"),
            "network-process",
        );
        let error = source.allocate().expect_err("allocation must fail");
        assert_eq!(
            error.to_string(),
            "the network-process identifier domain is exhausted"
        );
    }
}
