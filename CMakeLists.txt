cmake_minimum_required(VERSION 3.30)

project(Monel LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(PORT Monel CACHE STRING "WebKit port" FORCE)

if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    set(MONEL_TARGET_PLATFORM macOS)
    if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
        set(CMAKE_OSX_DEPLOYMENT_TARGET 14.0 CACHE STRING "Minimum macOS version" FORCE)
    endif()
elseif(CMAKE_SYSTEM_NAME STREQUAL "Windows")
    set(MONEL_TARGET_PLATFORM Windows)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Android")
    set(MONEL_TARGET_PLATFORM Android)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(MONEL_TARGET_PLATFORM Linux)
else()
    message(FATAL_ERROR "Monel supports only Linux, Windows, macOS, and Android")
endif()

include(FetchContent)

FetchContent_Declare(
    Corrosion
    GIT_REPOSITORY https://github.com/corrosion-rs/corrosion.git
    GIT_TAG 1499b14e4906a2890f5cee1547c8848db261753d
    GIT_SHALLOW FALSE
)
FetchContent_MakeAvailable(Corrosion)

corrosion_import_crate(
    MANIFEST_PATH ${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml
    CRATES monel-bridge
)

if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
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

if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    corrosion_set_env_vars(
        monel_bridge
        "MACOSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}"
    )
endif()

add_library(MonelRustBridge INTERFACE)
target_link_libraries(
    MonelRustBridge
    INTERFACE
        monel_bridge
        MonelCxxBridge
)

add_library(MonelPortContract INTERFACE)
target_compile_definitions(
    MonelPortContract
    INTERFACE
        WTF_PLATFORM_MONEL=1
        USE_HYPER=1
        USE_VELLO=1
)
target_link_libraries(MonelPortContract INTERFACE MonelRustBridge)

enable_testing()

add_executable(MonelBridgeSmoke tests/cxx/bridge_smoke.cpp)
target_link_libraries(MonelBridgeSmoke PRIVATE MonelPortContract)

add_test(NAME MonelBridgeSmoke COMMAND MonelBridgeSmoke)
