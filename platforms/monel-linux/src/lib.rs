//! Linux-specific Monel platform implementation.

#![cfg(target_os = "linux")]

/// Selects the Linux Monel implementation at compile time.
#[derive(Debug)]
pub struct Linux;
