//! Crash-containment supervisor managing sandboxed `WebCore` engine instances.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Display, Formatter};
use std::num::NonZeroU64;

use crate::config::{SandboxMode, WebCoreSandboxConfig};
use crate::error::{Result, SandboxError};
use crate::ipc::EngineIpcChannels;
use crate::process::{EngineExitReport, EngineId, SandboxedEngineProcess};

/// Nonzero identifier of a browser tab or site-instance managed by [`EngineSupervisor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TabId(NonZeroU64);

impl TabId {
    /// Creates a [`TabId`] from a nonzero integer.
    pub const fn new(value: NonZeroU64) -> Self {
        Self(value)
    }

    /// Returns the underlying nonzero integer.
    pub const fn get(self) -> NonZeroU64 {
        self.0
    }
}

impl Display for TabId {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.0, formatter)
    }
}

/// Supervises one or more [`SandboxedEngineProcess`] instances according to [`SandboxMode`].
///
/// - In [`SandboxMode::PerTab`], each tab owns a dedicated `heel::Sandbox` and engine process so
///   a crash in one tab is contained and cannot disrupt sibling tabs or the embedder.
/// - In [`SandboxMode::SharedEngine`], all attached tabs share one sandboxed engine process to
///   minimize memory footprint while preserving the process boundary and supporting full respawn
///   on crash.
#[derive(Debug)]
pub struct EngineSupervisor {
    config: WebCoreSandboxConfig,
    next_engine_id: NonZeroU64,
    state: SupervisorState,
}

#[derive(Debug)]
enum SupervisorState {
    PerTab {
        engines: BTreeMap<TabId, SandboxedEngineProcess>,
    },
    SharedEngine {
        attached_tabs: BTreeSet<TabId>,
        engine: Option<Box<SandboxedEngineProcess>>,
    },
}

impl EngineSupervisor {
    /// Creates a new supervisor using `config` and its configured [`SandboxMode`].
    pub fn new(config: WebCoreSandboxConfig) -> Self {
        let state = match config.mode() {
            SandboxMode::PerTab => SupervisorState::PerTab {
                engines: BTreeMap::new(),
            },
            SandboxMode::SharedEngine => SupervisorState::SharedEngine {
                attached_tabs: BTreeSet::new(),
                engine: None,
            },
        };
        Self {
            config,
            next_engine_id: NonZeroU64::MIN,
            state,
        }
    }

    /// Returns the configured [`SandboxMode`].
    pub fn mode(&self) -> SandboxMode {
        self.config.mode()
    }

    /// Returns the immutable sandbox configuration used to launch engines.
    pub fn config(&self) -> &WebCoreSandboxConfig {
        &self.config
    }

    /// Returns the number of currently active sandboxed engine processes.
    pub fn active_engine_count(&self) -> usize {
        match &self.state {
            SupervisorState::PerTab { engines } => engines.len(),
            SupervisorState::SharedEngine { engine, .. } => usize::from(engine.is_some()),
        }
    }

    /// Spawns (or attaches to, in [`SandboxMode::SharedEngine`]) a sandboxed engine for `tab_id`.
    ///
    /// # Errors
    ///
    /// - Returns [`SandboxError::TabAlreadyHasEngine`] in `PerTab` mode if `tab_id` already has
    ///   an active engine.
    /// - Returns a typed [`SandboxError`] if sandbox creation or spawning fails.
    pub async fn spawn_for_tab(&mut self, tab_id: TabId) -> Result<EngineId> {
        match &mut self.state {
            SupervisorState::PerTab { engines } => {
                if let Some(existing) = engines.get(&tab_id) {
                    return Err(SandboxError::TabAlreadyHasEngine {
                        tab_id,
                        engine_id: existing.id(),
                    });
                }
                let engine_id = allocate_engine_id(&mut self.next_engine_id)?;
                let process = SandboxedEngineProcess::spawn(engine_id, &self.config).await?;
                engines.insert(tab_id, process);
                Ok(engine_id)
            }
            SupervisorState::SharedEngine {
                attached_tabs,
                engine,
            } => {
                if let Some(existing) = engine.as_ref() {
                    attached_tabs.insert(tab_id);
                    return Ok(existing.id());
                }
                let engine_id = allocate_engine_id(&mut self.next_engine_id)?;
                let process = SandboxedEngineProcess::spawn(engine_id, &self.config).await?;
                *engine = Some(Box::new(process));
                attached_tabs.insert(tab_id);
                Ok(engine_id)
            }
        }
    }

    /// Returns a shared reference to the engine serving `tab_id`, if active.
    pub fn engine(&self, tab_id: TabId) -> Option<&SandboxedEngineProcess> {
        match &self.state {
            SupervisorState::PerTab { engines } => engines.get(&tab_id),
            SupervisorState::SharedEngine {
                attached_tabs,
                engine,
            } => attached_tabs
                .contains(&tab_id)
                .then_some(engine.as_deref())
                .flatten(),
        }
    }

    /// Returns a mutable reference to the engine serving `tab_id`, if active.
    pub fn engine_mut(&mut self, tab_id: TabId) -> Option<&mut SandboxedEngineProcess> {
        match &mut self.state {
            SupervisorState::PerTab { engines } => engines.get_mut(&tab_id),
            SupervisorState::SharedEngine {
                attached_tabs,
                engine,
            } => attached_tabs
                .contains(&tab_id)
                .then_some(engine.as_deref_mut())
                .flatten(),
        }
    }

    /// Moves the stdin/stdout IPC channels out of the engine serving `tab_id`.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::NoEngineForTab`] if `tab_id` has no active engine, or
    /// [`SandboxError::IpcChannelsAlreadyTaken`] if the channels were already moved out.
    pub fn take_ipc_channels(&mut self, tab_id: TabId) -> Result<EngineIpcChannels> {
        let engine = self
            .engine_mut(tab_id)
            .ok_or(SandboxError::NoEngineForTab { tab_id })?;
        engine.take_ipc_channels()
    }

    /// Waits for the engine serving `tab_id` to exit, immediately tears down its `heel::Sandbox`
    /// and working directory, and returns the typed [`EngineExitReport`].
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::NoEngineForTab`] if `tab_id` has no active engine, or
    /// [`SandboxError::ProcessControl`] if awaiting the child fails.
    pub async fn wait_exit(&mut self, tab_id: TabId) -> Result<EngineExitReport> {
        let mut process = self.remove_engine_for_tab(tab_id)?;
        let report = process.wait_exit().await?;
        process.teardown_sandbox().await;
        Ok(report)
    }

    /// Non-blocking crash check across all managed engines.
    ///
    /// Any engine that has exited is removed, its `heel::Sandbox` and working directory are torn
    /// down immediately, and its [`EngineExitReport`] is returned.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::ProcessControl`] if polling any child process fails.
    pub async fn reap_exited(&mut self) -> Result<Vec<EngineExitReport>> {
        let mut reports = Vec::new();
        match &mut self.state {
            SupervisorState::PerTab { engines } => {
                let mut exited_tabs = Vec::new();
                for (&tab_id, process) in engines.iter_mut() {
                    if let Some(report) = process.try_wait()? {
                        exited_tabs.push((tab_id, report));
                    }
                }
                for (tab_id, report) in exited_tabs {
                    if let Some(mut dead) = engines.remove(&tab_id) {
                        dead.teardown_sandbox().await;
                    }
                    reports.push(report);
                }
            }
            SupervisorState::SharedEngine { engine, .. } => {
                if let Some(process) = engine.as_mut()
                    && let Some(report) = process.try_wait()?
                {
                    if let Some(mut dead) = engine.take() {
                        dead.teardown_sandbox().await;
                    }
                    reports.push(report);
                }
            }
        }
        Ok(reports)
    }

    /// Tears down any existing engine for `tab_id` (capturing its exit report) and spawns a clean
    /// replacement inside a fresh `heel::Sandbox`.
    ///
    /// Returns `(previous_exit_report, new_engine_id)`.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SandboxError`] if terminating the old engine or spawning the replacement
    /// fails.
    pub async fn respawn_for_tab(
        &mut self,
        tab_id: TabId,
    ) -> Result<(Option<EngineExitReport>, EngineId)> {
        let previous_report = match &mut self.state {
            SupervisorState::PerTab { engines } => {
                if let Some(mut old) = engines.remove(&tab_id) {
                    Some(old.terminate().await?)
                } else {
                    None
                }
            }
            SupervisorState::SharedEngine { engine, .. } => {
                if let Some(mut old) = engine.take() {
                    Some(old.terminate().await?)
                } else {
                    None
                }
            }
        };

        let new_id = self.spawn_for_tab(tab_id).await?;
        tracing::info!(
            tab_id = %tab_id,
            new_engine_id = %new_id,
            had_previous = previous_report.is_some(),
            "respawned sandboxed webcore engine"
        );
        Ok((previous_report, new_id))
    }

    /// Terminates and tears down the engine serving `tab_id`.
    ///
    /// In [`SandboxMode::PerTab`], this immediately kills and cleans up `tab_id`'s dedicated
    /// sandbox. In [`SandboxMode::SharedEngine`], this detaches `tab_id` and terminates the shared
    /// sandbox once the last tab detaches.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::ProcessControl`] if terminating the engine fails.
    pub async fn terminate_tab(&mut self, tab_id: TabId) -> Result<Option<EngineExitReport>> {
        match &mut self.state {
            SupervisorState::PerTab { engines } => {
                let Some(mut process) = engines.remove(&tab_id) else {
                    return Ok(None);
                };
                Ok(Some(process.terminate().await?))
            }
            SupervisorState::SharedEngine {
                attached_tabs,
                engine,
            } => {
                attached_tabs.remove(&tab_id);
                if attached_tabs.is_empty()
                    && let Some(mut process) = engine.take()
                {
                    return Ok(Some(process.terminate().await?));
                }
                Ok(None)
            }
        }
    }

    /// Terminates every active engine managed by this supervisor and tears down all sandboxes.
    ///
    /// # Errors
    ///
    /// Returns the first [`SandboxError::ProcessControl`] encountered while terminating engines.
    pub async fn terminate_all(&mut self) -> Result<Vec<EngineExitReport>> {
        let mut reports = Vec::new();
        match &mut self.state {
            SupervisorState::PerTab { engines } => {
                let owned = std::mem::take(engines);
                for (_, mut process) in owned {
                    reports.push(process.terminate().await?);
                }
            }
            SupervisorState::SharedEngine {
                attached_tabs,
                engine,
            } => {
                attached_tabs.clear();
                if let Some(mut process) = engine.take() {
                    reports.push(process.terminate().await?);
                }
            }
        }
        Ok(reports)
    }

    fn remove_engine_for_tab(&mut self, tab_id: TabId) -> Result<SandboxedEngineProcess> {
        match &mut self.state {
            SupervisorState::PerTab { engines } => engines
                .remove(&tab_id)
                .ok_or(SandboxError::NoEngineForTab { tab_id }),
            SupervisorState::SharedEngine {
                attached_tabs,
                engine,
            } => {
                if !attached_tabs.contains(&tab_id) {
                    return Err(SandboxError::NoEngineForTab { tab_id });
                }
                engine
                    .take()
                    .map(|boxed| *boxed)
                    .ok_or(SandboxError::NoEngineForTab { tab_id })
            }
        }
    }
}

fn allocate_engine_id(next: &mut NonZeroU64) -> Result<EngineId> {
    let allocated = *next;
    *next = allocated
        .get()
        .checked_add(1)
        .and_then(NonZeroU64::new)
        .ok_or(SandboxError::EngineIdExhausted)?;
    Ok(EngineId::new(allocated))
}
