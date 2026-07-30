//! Android-specific Monel platform implementation.

#![cfg(target_os = "android")]

/// Selects the Android Monel implementation at compile time.
#[derive(Debug)]
pub struct Android;
