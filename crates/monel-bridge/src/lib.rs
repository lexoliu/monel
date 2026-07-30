//! Generated CXX boundary shared by `WebKit` C++ and Monel Rust services.

#[cxx::bridge(namespace = "monel")]
mod ffi {
    /// Exact source pins compiled into the Monel bridge.
    struct SourcePins {
        webkit: String,
        waterkit: String,
    }

    extern "Rust" {
        fn rust_abi_version() -> u32;
        fn source_pins() -> SourcePins;
    }
}

const WEBKIT_PIN: &str = include_str!("../../../pins/WebKit.lock");
const WATERKIT_PIN: &str = include_str!("../../../pins/WaterKit.lock");

fn rust_abi_version() -> u32 {
    1
}

fn source_pins() -> ffi::SourcePins {
    ffi::SourcePins {
        webkit: WEBKIT_PIN.to_owned(),
        waterkit: WATERKIT_PIN.to_owned(),
    }
}
