//! Move-only resource leases (`LeaseToken`) and single-release tracking (`LeaseTable`).
//!
//! Enforces the `AGENTS.md` resource-transfer contract:
//! - Move-only [`LeaseToken`] (neither `Clone` nor `Copy`) so ownership transfer
//!   revokes sender authority at compile time.
//! - Every lease is released at most once; unknown, double-release, and post-crash
//!   revoked releases fail fast with typed [`LeaseError`] diagnostics.
//! - [`LeaseTable::revoke_all`] atomically revokes every outstanding lease on
//!   engine crash.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::LeaseError;
use crate::messages::ShmSliceRef;
use crate::{MAX_ACTIVE_LEASES, MAX_SHM_LEASE_BYTES};

/// Resource category governed by a lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LeaseKind {
    /// Shared-memory bulk payload buffer (fonts, images, large blobs).
    ShmBuffer,
    /// Frame-scoped render/readback buffer attached to `CommitFrame`.
    FrameBuffer,
    /// Decoded video plane buffer referenced by `DrawOp::DrawVideoPlane`.
    VideoPlane,
}

/// Metadata recorded for an issued lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LeaseMetadata {
    /// Unique non-zero lease identifier.
    pub lease_id: u64,
    /// Resource category.
    pub kind: LeaseKind,
    /// Backing size in bytes (`1..=MAX_SHM_LEASE_BYTES`).
    pub byte_len: usize,
    /// Optional owning page identifier for page-scoped revocation on `ClosePage`.
    pub page_id: Option<u64>,
}

/// Move-only capability token representing authority over one active IPC lease.
///
/// Intentionally does not implement `Clone` or `Copy`: passing a `LeaseToken`
/// into [`LeaseTable::release_token`] or across a channel consumes it, revoking
/// the sender's authority at compile time.
#[derive(Debug, PartialEq, Eq)]
pub struct LeaseToken {
    metadata: LeaseMetadata,
    epoch: u64,
}

impl LeaseToken {
    /// Returns the non-zero lease identifier.
    pub const fn id(&self) -> u64 {
        self.metadata.lease_id
    }

    /// Returns the lease category.
    pub const fn kind(&self) -> LeaseKind {
        self.metadata.kind
    }

    /// Returns the backing byte length of the leased resource.
    pub const fn byte_len(&self) -> usize {
        self.metadata.byte_len
    }

    /// Returns the optional owning page identifier.
    pub const fn page_id(&self) -> Option<u64> {
        self.metadata.page_id
    }

    /// Returns the table epoch under which this token was issued.
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns the full [`LeaseMetadata`] snapshot.
    pub const fn metadata(&self) -> LeaseMetadata {
        self.metadata
    }
}

/// Tracks active, released, and revoked IPC resource leases with explicit bounds.
#[derive(Debug)]
pub struct LeaseTable {
    epoch: u64,
    next_id: u64,
    active: BTreeMap<u64, LeaseMetadata>,
    released: BTreeSet<u64>,
    revoked: BTreeSet<u64>,
}

impl Default for LeaseTable {
    fn default() -> Self {
        Self::new()
    }
}

impl LeaseTable {
    /// Creates an empty [`LeaseTable`].
    pub fn new() -> Self {
        Self {
            epoch: 1,
            next_id: 1,
            active: BTreeMap::new(),
            released: BTreeSet::new(),
            revoked: BTreeSet::new(),
        }
    }

    /// Returns the current table epoch (incremented on every [`Self::revoke_all`]).
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns the number of currently active leases.
    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    /// Returns metadata for an active lease, if present.
    pub fn get(&self, lease_id: u64) -> Option<LeaseMetadata> {
        self.active.get(&lease_id).copied()
    }

    /// Returns `true` if `lease_id` is currently active.
    pub fn is_active(&self, lease_id: u64) -> bool {
        self.active.contains_key(&lease_id)
    }

    /// Allocates a new monotonic lease ID and returns its move-only [`LeaseToken`].
    ///
    /// # Errors
    ///
    /// Returns [`LeaseError::InvalidByteLength`] if `byte_len` is zero or exceeds
    /// [`MAX_SHM_LEASE_BYTES`], or [`LeaseError::TooManyActiveLeases`] if the table
    /// already holds [`MAX_ACTIVE_LEASES`] active entries.
    pub fn acquire(
        &mut self,
        kind: LeaseKind,
        byte_len: usize,
        page_id: Option<u64>,
    ) -> Result<LeaseToken, LeaseError> {
        self.check_capacity_and_size(byte_len)?;
        while self.next_id == 0
            || self.active.contains_key(&self.next_id)
            || self.released.contains(&self.next_id)
            || self.revoked.contains(&self.next_id)
        {
            self.next_id = self.next_id.wrapping_add(1);
        }
        let lease_id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let metadata = LeaseMetadata {
            lease_id,
            kind,
            byte_len,
            page_id,
        };
        self.active.insert(lease_id, metadata);
        Ok(LeaseToken {
            metadata,
            epoch: self.epoch,
        })
    }

    /// Registers an externally assigned `lease_id` (e.g. received from the engine)
    /// and returns its move-only [`LeaseToken`].
    ///
    /// Rejects zero IDs, duplicate active IDs, previously released IDs, and revoked IDs.
    ///
    /// # Errors
    ///
    /// Returns [`LeaseError`] when bounds or uniqueness invariants fail.
    pub fn register(
        &mut self,
        lease_id: u64,
        kind: LeaseKind,
        byte_len: usize,
        page_id: Option<u64>,
    ) -> Result<LeaseToken, LeaseError> {
        if lease_id == 0 {
            return Err(LeaseError::ZeroLeaseId);
        }
        if self.active.contains_key(&lease_id) {
            return Err(LeaseError::DuplicateLeaseId { lease_id });
        }
        if self.revoked.contains(&lease_id) {
            return Err(LeaseError::LeaseRevoked { lease_id });
        }
        if self.released.contains(&lease_id) {
            return Err(LeaseError::DoubleRelease { lease_id });
        }
        self.check_capacity_and_size(byte_len)?;
        let metadata = LeaseMetadata {
            lease_id,
            kind,
            byte_len,
            page_id,
        };
        self.active.insert(lease_id, metadata);
        if lease_id >= self.next_id {
            self.next_id = lease_id.saturating_add(1);
        }
        Ok(LeaseToken {
            metadata,
            epoch: self.epoch,
        })
    }

    /// Releases a lease by consuming its move-only [`LeaseToken`].
    ///
    /// # Errors
    ///
    /// Returns [`LeaseError::LeaseRevoked`] if the token belongs to a revoked epoch
    /// or was revoked by page close, or [`LeaseError::DoubleRelease`] if already released.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "consumes move-only LeaseToken to revoke caller authority at compile time"
    )]
    pub fn release_token(&mut self, token: LeaseToken) -> Result<LeaseMetadata, LeaseError> {
        let LeaseToken { metadata, epoch } = token;
        let lease_id = metadata.lease_id;
        if epoch != self.epoch || self.revoked.contains(&lease_id) {
            return Err(LeaseError::LeaseRevoked { lease_id });
        }
        self.release_by_id(lease_id)
    }

    /// Releases an active lease by wire `lease_id` exactly once.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`LeaseError::ZeroLeaseId`] for `0`
    /// - [`LeaseError::LeaseRevoked`] if the lease was previously revoked
    /// - [`LeaseError::DoubleRelease`] if the lease was already released
    /// - [`LeaseError::UnknownLease`] if the lease was never registered
    pub fn release_by_id(&mut self, lease_id: u64) -> Result<LeaseMetadata, LeaseError> {
        if lease_id == 0 {
            return Err(LeaseError::ZeroLeaseId);
        }
        if let Some(metadata) = self.active.remove(&lease_id) {
            self.released.insert(lease_id);
            return Ok(metadata);
        }
        if self.revoked.contains(&lease_id) {
            return Err(LeaseError::LeaseRevoked { lease_id });
        }
        if self.released.contains(&lease_id) {
            return Err(LeaseError::DoubleRelease { lease_id });
        }
        Err(LeaseError::UnknownLease { lease_id })
    }

    /// Validates that an [`ShmSliceRef`] references an active lease and stays within its byte bounds.
    ///
    /// # Errors
    ///
    /// Returns [`LeaseError`] if the lease is unknown, released, revoked, or smaller than the slice.
    pub fn validate_active_slice(&self, slice: ShmSliceRef) -> Result<LeaseMetadata, LeaseError> {
        if slice.lease_id == 0 {
            return Err(LeaseError::ZeroLeaseId);
        }
        if let Some(&metadata) = self.active.get(&slice.lease_id) {
            let end = slice
                .checked_end()
                .ok_or(LeaseError::SliceOutOfBounds {
                    lease_id: slice.lease_id,
                    offset: slice.offset,
                    len: slice.len,
                    lease_len: metadata.byte_len,
                })?;
            if end > metadata.byte_len as u64 {
                return Err(LeaseError::SliceOutOfBounds {
                    lease_id: slice.lease_id,
                    offset: slice.offset,
                    len: slice.len,
                    lease_len: metadata.byte_len,
                });
            }
            return Ok(metadata);
        }
        if self.revoked.contains(&slice.lease_id) {
            return Err(LeaseError::LeaseRevoked {
                lease_id: slice.lease_id,
            });
        }
        if self.released.contains(&slice.lease_id) {
            return Err(LeaseError::DoubleRelease {
                lease_id: slice.lease_id,
            });
        }
        Err(LeaseError::UnknownLease {
            lease_id: slice.lease_id,
        })
    }

    /// Ensures a lease referenced by an engine-side shared-memory slice is active and large enough,
    /// registering it on first sight if it has never been released or revoked.
    ///
    /// # Errors
    ///
    /// Returns [`LeaseError`] if the lease was previously released/revoked, exceeds bounds,
    /// or cannot accommodate the slice.
    pub fn ensure_engine_shm_slice(
        &mut self,
        slice: ShmSliceRef,
        page_id: Option<u64>,
    ) -> Result<LeaseMetadata, LeaseError> {
        if slice.lease_id == 0 {
            return Err(LeaseError::ZeroLeaseId);
        }
        if self.active.contains_key(&slice.lease_id) {
            return self.validate_active_slice(slice);
        }
        let required_end = slice
            .checked_end()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(LeaseError::InvalidByteLength {
                byte_len: usize::MAX,
                max: MAX_SHM_LEASE_BYTES,
            })?;
        let token = self.register(slice.lease_id, LeaseKind::ShmBuffer, required_end, page_id)?;
        Ok(token.metadata())
    }

    /// Revokes all active leases associated with `page_id` (e.g. on `ClosePage`).
    pub fn revoke_page(&mut self, page_id: u64) -> Vec<LeaseMetadata> {
        let to_revoke: Vec<u64> = self
            .active
            .iter()
            .filter_map(|(&id, meta)| (meta.page_id == Some(page_id)).then_some(id))
            .collect();
        let mut revoked_meta = Vec::with_capacity(to_revoke.len());
        for id in to_revoke {
            if let Some(meta) = self.active.remove(&id) {
                self.revoked.insert(id);
                revoked_meta.push(meta);
            }
        }
        revoked_meta
    }

    /// Atomically revokes every active lease and advances the table epoch.
    ///
    /// Call this immediately when the auxiliary engine process crashes or disconnects
    /// unexpectedly so no stale lease or frame token can ever be reused.
    pub fn revoke_all(&mut self) -> Vec<LeaseMetadata> {
        self.epoch = self.epoch.saturating_add(1);
        let drained = std::mem::take(&mut self.active);
        let mut revoked_meta = Vec::with_capacity(drained.len());
        for (id, meta) in drained {
            self.revoked.insert(id);
            revoked_meta.push(meta);
        }
        revoked_meta
    }

    fn check_capacity_and_size(&self, byte_len: usize) -> Result<(), LeaseError> {
        if byte_len == 0 || byte_len > MAX_SHM_LEASE_BYTES {
            return Err(LeaseError::InvalidByteLength {
                byte_len,
                max: MAX_SHM_LEASE_BYTES,
            });
        }
        if self.active.len() >= MAX_ACTIVE_LEASES {
            return Err(LeaseError::TooManyActiveLeases {
                max: MAX_ACTIVE_LEASES,
            });
        }
        Ok(())
    }
}
