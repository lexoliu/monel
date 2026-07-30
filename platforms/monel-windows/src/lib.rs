//! Windows-specific Monel platform implementation.

#![cfg(target_os = "windows")]

/// Selects the Windows Monel implementation at compile time.
#[derive(Debug)]
pub struct Windows;
