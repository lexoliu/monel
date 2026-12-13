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

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/MonelRust.cmake")

add_library(MonelPortContract INTERFACE)
target_compile_definitions(
    MonelPortContract
    INTERFACE
        WTF_PLATFORM_MONEL=1
        USE_HYPER=1
        USE_CHERENKOV=1
)
target_link_libraries(MonelPortContract INTERFACE MonelRustBridge)

enable_testing()

add_executable(MonelBridgeSmoke tests/cxx/bridge_smoke.cpp)
target_link_libraries(MonelBridgeSmoke PRIVATE MonelPortContract)

add_test(NAME MonelBridgeSmoke COMMAND MonelBridgeSmoke)
