if(TARGET MonelRustBridge)
    return()
endif()

get_filename_component(
    MONEL_SUPERPROJECT_ROOT
    "${CMAKE_CURRENT_LIST_DIR}/.."
    ABSOLUTE
)

set(MONEL_RUST_TOOLCHAIN_FILE "${MONEL_SUPERPROJECT_ROOT}/rust-toolchain.toml")
if(NOT EXISTS "${MONEL_RUST_TOOLCHAIN_FILE}")
    message(FATAL_ERROR "Missing Rust toolchain pin at ${MONEL_RUST_TOOLCHAIN_FILE}")
endif()
file(READ "${MONEL_RUST_TOOLCHAIN_FILE}" MONEL_RUST_TOOLCHAIN_CONTENT)
if(MONEL_RUST_TOOLCHAIN_CONTENT MATCHES "channel[ \t]*=[ \t]*\"([^\"]+)\"")
    set(MONEL_RUST_TOOLCHAIN_CHANNEL "${CMAKE_MATCH_1}")
else()
    message(FATAL_ERROR "Could not parse channel from ${MONEL_RUST_TOOLCHAIN_FILE}")
endif()

set(MONEL_CARGO_MANIFEST_FILE "${MONEL_SUPERPROJECT_ROOT}/Cargo.toml")
file(READ "${MONEL_CARGO_MANIFEST_FILE}" MONEL_CARGO_MANIFEST_CONTENT)
if(MONEL_CARGO_MANIFEST_CONTENT MATCHES "rust-version[ \t]*=[ \t]*\"([0-9]+\\.[0-9]+(\\.[0-9]+)?)\"")
    set(MONEL_MIN_RUST_VERSION "${CMAKE_MATCH_1}")
else()
    message(FATAL_ERROR "Could not parse workspace rust-version from ${MONEL_CARGO_MANIFEST_FILE}")
endif()

if(NOT DEFINED Rust_TOOLCHAIN OR Rust_TOOLCHAIN STREQUAL "")
    set(
        Rust_TOOLCHAIN
        "${MONEL_RUST_TOOLCHAIN_CHANNEL}"
        CACHE STRING
        "Rustup toolchain matching rust-toolchain.toml"
        FORCE
    )
endif()

# Clear stale Corrosion cached rustc/cargo paths whenever Rust_TOOLCHAIN changes
# or disagrees with a previously configured build directory.
set(_MONEL_RESET_RUST_CACHE FALSE)
if(DEFINED MONEL_LAST_RUST_TOOLCHAIN AND NOT MONEL_LAST_RUST_TOOLCHAIN STREQUAL Rust_TOOLCHAIN)
    set(_MONEL_RESET_RUST_CACHE TRUE)
elseif(DEFINED Rust_COMPILER_CACHED AND Rust_COMPILER_CACHED AND NOT Rust_COMPILER_CACHED MATCHES "/${Rust_TOOLCHAIN}([-/]|$)")
    set(_MONEL_RESET_RUST_CACHE TRUE)
endif()
if(_MONEL_RESET_RUST_CACHE)
    unset(Rust_COMPILER_CACHED CACHE)
    unset(Rust_CARGO_CACHED CACHE)
    unset(CORROSION_TOOLS_RUSTC CACHE)
    unset(CORROSION_TOOLS_CARGO CACHE)
endif()
unset(_MONEL_RESET_RUST_CACHE)
set(
    MONEL_LAST_RUST_TOOLCHAIN
    "${Rust_TOOLCHAIN}"
    CACHE INTERNAL
    "Last Rust_TOOLCHAIN configured by MonelRust.cmake"
    FORCE
)

include(FetchContent)

FetchContent_Declare(
    Corrosion
    GIT_REPOSITORY https://github.com/corrosion-rs/corrosion.git
    GIT_TAG 1499b14e4906a2890f5cee1547c8848db261753d
    GIT_SHALLOW FALSE
)
FetchContent_MakeAvailable(Corrosion)

if(Rust_VERSION VERSION_LESS "${MONEL_MIN_RUST_VERSION}")
    message(
        FATAL_ERROR
        "Monel requires Rust >= ${MONEL_MIN_RUST_VERSION} (channel '${MONEL_RUST_TOOLCHAIN_CHANNEL}' in rust-toolchain.toml), "
        "but Corrosion selected '${Rust_TOOLCHAIN}' (${Rust_VERSION}). "
        "Reconfigure with -DRust_TOOLCHAIN=${MONEL_RUST_TOOLCHAIN_CHANNEL} or delete the stale CMakeCache.txt."
    )
endif()

include("${CMAKE_CURRENT_LIST_DIR}/MonelCxxBridge.cmake")

corrosion_import_crate(
    MANIFEST_PATH "${MONEL_SUPERPROJECT_ROOT}/Cargo.toml"
    CRATES monel-bridge
    CRATE_TYPES staticlib
    PROFILE profiling
)
corrosion_add_target_rustflags(
    monel_bridge
    "-Cpanic=abort"
    "-Cforce-frame-pointers=yes"
)

if(CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND TARGET monel_bridge-static)
    get_target_property(
        MONEL_RUST_NATIVE_LIBRARIES
        monel_bridge-static
        INTERFACE_LINK_LIBRARIES
    )
    list(REMOVE_ITEM MONEL_RUST_NATIVE_LIBRARIES System c m)
    # Corrosion hard-codes the Command Line Tools SDK library path, which can
    # be newer than the selected Xcode toolchain and unreadable by its linker.
    # The Xcode linker already searches the active macOS SDK.
    set_target_properties(
        monel_bridge-static
        PROPERTIES
            INTERFACE_LINK_LIBRARIES "${MONEL_RUST_NATIVE_LIBRARIES}"
            INTERFACE_LINK_DIRECTORIES ""
    )
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    set(MONEL_CXX_TARGET_OS macos)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Windows")
    set(MONEL_CXX_TARGET_OS windows)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Android")
    set(MONEL_CXX_TARGET_OS android)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(MONEL_CXX_TARGET_OS linux)
else()
    message(FATAL_ERROR "Monel CXX bindings do not support ${CMAKE_SYSTEM_NAME}")
endif()

monel_add_cxxbridge(
    MonelCxxBridge
    CRATE monel_bridge
    FILE lib.rs
    TARGET_OS "${MONEL_CXX_TARGET_OS}"
    REGEN_TARGET regenerate-monel-cxx-bridge
)
unset(MONEL_CXX_TARGET_OS)
get_target_property(MONEL_CXX_BRIDGE_SOURCES MonelCxxBridge SOURCES)
set_property(
    SOURCE ${MONEL_CXX_BRIDGE_SOURCES}
    APPEND
    PROPERTY COMPILE_OPTIONS
        "$<$<COMPILE_LANG_AND_ID:CXX,AppleClang,Clang,GNU>:-fvisibility=default>"
)

if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    corrosion_set_env_vars(
        monel_bridge
        "MACOSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}"
    )
endif()

add_library(
    MonelRustRuntime
    SHARED
    "${MONEL_SUPERPROJECT_ROOT}/cpp/MonelRustRuntime.cpp"
)
target_link_libraries(
    MonelRustRuntime
    PRIVATE
        monel_bridge-static
        MonelCxxBridge
)
target_compile_options(
    MonelRustRuntime
    PRIVATE
        "$<$<COMPILE_LANG_AND_ID:CXX,AppleClang,Clang,GNU>:-fvisibility=default>"
)
set_target_properties(
    MonelRustRuntime
    PROPERTIES
        CXX_VISIBILITY_PRESET default
        VISIBILITY_INLINES_HIDDEN OFF
)

get_target_property(
    MONEL_CXX_BRIDGE_INCLUDE_DIRECTORIES
    MonelCxxBridge
    INTERFACE_INCLUDE_DIRECTORIES
)

add_library(MonelRustBridge INTERFACE)
target_include_directories(
    MonelRustBridge
    INTERFACE
        "${MONEL_CXX_BRIDGE_INCLUDE_DIRECTORIES}"
)
target_link_libraries(MonelRustBridge INTERFACE MonelRustRuntime)

if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    foreach(monel_darwin_framework
        Accelerate
        AppKit
        AudioToolbox
        AVFoundation
        CoreAudio
        CoreFoundation
        CoreGraphics
        CoreMedia
        CoreVideo
        Foundation
        IOSurface
        MediaPlayer
        Metal
        Network
        QuartzCore
        Security
        SystemConfiguration
        VideoToolbox
    )
        find_library(
            "MONEL_DARWIN_FRAMEWORK_${monel_darwin_framework}"
            "${monel_darwin_framework}"
            REQUIRED
        )
        target_link_libraries(
            MonelRustRuntime
            PRIVATE
                "${MONEL_DARWIN_FRAMEWORK_${monel_darwin_framework}}"
        )
    endforeach()
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_library(MONEL_ASOUND_LIBRARY asound REQUIRED)
    target_link_libraries(
        MonelRustRuntime
        PRIVATE
            "${MONEL_ASOUND_LIBRARY}"
            dl
            pthread
            m
    )
endif()
