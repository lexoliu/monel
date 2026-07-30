//! Compile-time external-frame ownership and synchronization states.

use std::marker::PhantomData;

/// Native frame transport selected by the compile-time platform.
pub trait FrameTransport: Send + 'static {
    /// Shareable native image resource.
    type Resource: Send;
    /// Proof that rendering has completed and acquisition may begin.
    type AcquireSync: Send;
    /// Proof supplied when the consumer submits the frame.
    type SubmissionSync: Send;
    /// Proof that the consumer has released all access.
    type ReleaseSync: Send;
}

mod state {
    pub trait Sealed {}
}

/// A valid external-frame lifecycle state.
pub trait FrameState: state::Sealed {}

/// Rendering has completed in the producer.
#[derive(Debug)]
pub struct Rendered;

/// The consumer has acquired the native resource.
#[derive(Debug)]
pub struct Acquired<Sync>(Sync);

/// The consumer has submitted work that reads the resource.
#[derive(Debug)]
pub struct Submitted<Sync>(Sync);

/// The consumer has released the resource back to the producer.
#[derive(Debug)]
pub struct Released<Sync>(Sync);

impl state::Sealed for Rendered {}
impl<Sync> state::Sealed for Acquired<Sync> {}
impl<Sync> state::Sealed for Submitted<Sync> {}
impl<Sync> state::Sealed for Released<Sync> {}

impl FrameState for Rendered {}
impl<Sync> FrameState for Acquired<Sync> {}
impl<Sync> FrameState for Submitted<Sync> {}
impl<Sync> FrameState for Released<Sync> {}

/// A move-only external frame whose legal transitions are encoded by `State`.
#[derive(Debug)]
pub struct ExternalFrame<Transport: FrameTransport, State: FrameState> {
    resource: Transport::Resource,
    state: State,
    transport: PhantomData<fn() -> Transport>,
}

impl<Transport: FrameTransport> ExternalFrame<Transport, Rendered> {
    /// Begins the lifecycle for a resource whose rendering has completed.
    pub fn rendered(resource: Transport::Resource) -> Self {
        Self {
            resource,
            state: Rendered,
            transport: PhantomData,
        }
    }

    /// Transfers ownership to the consumer after waiting on the acquire sync.
    pub fn acquire(
        self,
        sync: Transport::AcquireSync,
    ) -> ExternalFrame<Transport, Acquired<Transport::AcquireSync>> {
        ExternalFrame {
            resource: self.resource,
            state: Acquired(sync),
            transport: PhantomData,
        }
    }
}

impl<Transport: FrameTransport> ExternalFrame<Transport, Acquired<Transport::AcquireSync>> {
    /// Records the synchronization object attached to consumer submission.
    pub fn submit(
        self,
        sync: Transport::SubmissionSync,
    ) -> ExternalFrame<Transport, Submitted<Transport::SubmissionSync>> {
        ExternalFrame {
            resource: self.resource,
            state: Submitted(sync),
            transport: PhantomData,
        }
    }
}

impl<Transport: FrameTransport> ExternalFrame<Transport, Submitted<Transport::SubmissionSync>> {
    /// Completes consumer access with an explicit release proof.
    pub fn release(
        self,
        sync: Transport::ReleaseSync,
    ) -> ExternalFrame<Transport, Released<Transport::ReleaseSync>> {
        ExternalFrame {
            resource: self.resource,
            state: Released(sync),
            transport: PhantomData,
        }
    }
}

impl<Transport: FrameTransport> ExternalFrame<Transport, Released<Transport::ReleaseSync>> {
    /// Returns the released resource and synchronization proof to the producer.
    pub fn into_released_parts(self) -> (Transport::Resource, Transport::ReleaseSync) {
        (self.resource, self.state.0)
    }
}

#[cfg(test)]
mod tests {
    use super::{ExternalFrame, FrameTransport};

    struct TestTransport;

    impl FrameTransport for TestTransport {
        type Resource = u32;
        type AcquireSync = u64;
        type SubmissionSync = u64;
        type ReleaseSync = u64;
    }

    #[test]
    fn complete_lifecycle_returns_the_resource() {
        let released = ExternalFrame::<TestTransport, _>::rendered(7)
            .acquire(11)
            .submit(13)
            .release(17);
        assert_eq!(released.into_released_parts(), (7, 17));
    }
}
