if(TARGET MonelRustBridge)
    return()
endif()

get_filename_component(
    MONEL_SUPERPROJECT_ROOT
    "${CMAKE_CURRENT_LIST_DIR}/.."
    ABSOLUTE
)

include(FetchContent)

FetchContent_Declare(
    Corrosion
    GIT_REPOSITORY https://github.com/corrosion-rs/corrosion.git
    GIT_TAG 1499b14e4906a2890f5cee1547c8848db261753d
    GIT_SHALLOW FALSE
)
FetchContent_MakeAvailable(Corrosion)

corrosion_import_crate(
    MANIFEST_PATH "${MONEL_SUPERPROJECT_ROOT}/Cargo.toml"
    CRATES monel-bridge
    CRATE_TYPES staticlib
)
corrosion_add_target_rustflags(monel_bridge "-Cpanic=abort")

if(CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND TARGET monel_bridge-static)
    get_target_property(
        MONEL_RUST_NATIVE_LIBRARIES
        monel_bridge-static
        INTERFACE_LINK_LIBRARIES
    )
    list(REMOVE_ITEM MONEL_RUST_NATIVE_LIBRARIES System c m)
    set_target_properties(
        monel_bridge-static
        PROPERTIES INTERFACE_LINK_LIBRARIES "${MONEL_RUST_NATIVE_LIBRARIES}"
    )
endif()

corrosion_add_cxxbridge(
    MonelCxxBridge
    CRATE monel_bridge
    FILES lib.rs
    REGEN_TARGET regenerate-monel-cxx-bridge
)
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
    find_library(MONEL_APP_KIT_FRAMEWORK AppKit REQUIRED)
    find_library(MONEL_CORE_FOUNDATION_FRAMEWORK CoreFoundation REQUIRED)
    find_library(MONEL_FOUNDATION_FRAMEWORK Foundation REQUIRED)
    find_library(MONEL_METAL_FRAMEWORK Metal REQUIRED)
    find_library(MONEL_QUARTZ_CORE_FRAMEWORK QuartzCore REQUIRED)
    find_library(MONEL_SECURITY_FRAMEWORK Security REQUIRED)
    target_link_libraries(
        MonelRustRuntime
        PRIVATE
            "${MONEL_APP_KIT_FRAMEWORK}"
            "${MONEL_CORE_FOUNDATION_FRAMEWORK}"
            "${MONEL_FOUNDATION_FRAMEWORK}"
            "${MONEL_METAL_FRAMEWORK}"
            "${MONEL_QUARTZ_CORE_FRAMEWORK}"
            "${MONEL_SECURITY_FRAMEWORK}"
    )
endif()
