//! macOS-specific Monel platform implementation.

#![cfg(target_os = "macos")]

/// Selects the macOS Monel implementation at compile time.
#[derive(Debug)]
pub struct MacOs;
