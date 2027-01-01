set(MonelWebCore_SOURCES
    IpcProtocol.cpp
    MonelCookieJar.cpp
    MonelGpu3dBridge.cpp
    MonelGraphicsLayer.cpp
    MonelIpcGraphicsContext.cpp
    MonelMediaPlayer.cpp
    MonelNetworkProxy.cpp
    MonelRemoteCanvasBackend.cpp
    MonelServiceWorkerProvider.cpp
    MonelSocketProvider.cpp
    MonelStorageProvider.cpp
    MonelWebCoreHost.cpp
    MonelWebRTCProvider.cpp
    MsgPack.cpp
    main.cpp
)

# The header-only gradient sampler calls a private hue interpolation function.
# Use its upstream implementation when the framework hides it from the host.
if (WebCore_LIBRARY_TYPE STREQUAL "SHARED")
    list(APPEND MonelWebCore_SOURCES "${WEBCORE_DIR}/platform/graphics/ColorInterpolation.cpp")
endif ()

set(MonelWebCore_PRIVATE_INCLUDE_DIRECTORIES
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${THIRDPARTY_DIR}/ANGLE/src/common/third_party/xxhash/src"
    "${WEBCORE_DIR}"
    "${WEBCORE_DIR}/bindings/js"
    "${WEBCORE_DIR}/dom"
    "${WEBCORE_DIR}/editing"
    "${WEBCORE_DIR}/history"
    "${WEBCORE_DIR}/html"
    "${WEBCORE_DIR}/loader"
    "${WEBCORE_DIR}/page"
    "${WEBCORE_DIR}/platform"
    "${WEBCORE_DIR}/platform/graphics"
    "${WEBCORE_DIR}/platform/graphics/displaylists"
    "${WEBCORE_DIR}/platform/network"
    "${WEBCORE_DIR}/rendering"
    "${CMAKE_BINARY_DIR}"
    "${CMAKE_BINARY_DIR}/WebCore/PrivateHeaders"
    "${CMAKE_BINARY_DIR}/DerivedSources/WebCore"
    "${CMAKE_BINARY_DIR}/PAL/Headers"
    "${CMAKE_BINARY_DIR}/WTF/Headers"
    "${CMAKE_BINARY_DIR}/JavaScriptCore/Headers"
    "${CMAKE_BINARY_DIR}/JavaScriptCore/PrivateHeaders"
    "${CMAKE_BINARY_DIR}/bmalloc/Headers"
    "$<TARGET_PROPERTY:WebCore,INCLUDE_DIRECTORIES>"
)

# Linux Monel port uses platform/graphics/monel and platform/network/monel.
# macOS Cocoa uses platform/network/cf + platform/graphics/cg and Windows uses
# platform/network/curl + platform/graphics/skia; adding the Linux monel
# directories on macOS/Windows would shadow platform network/graphics headers.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND MonelWebCore_PRIVATE_INCLUDE_DIRECTORIES
        "${WEBCORE_DIR}/platform/graphics/monel"
        "${WEBCORE_DIR}/platform/network/monel"
    )
endif ()

# Direct WebCore + JavaScriptCore + PAL + WTF + bmalloc engine daemon.
# Intentionally ZERO dependency on WebKit (WK2).
set(MonelWebCore_FRAMEWORKS
    WebCore
    PAL
    JavaScriptCore
    WTF
)
if (NOT USE_SYSTEM_MALLOC AND TARGET bmalloc)
    list(APPEND MonelWebCore_FRAMEWORKS bmalloc)
endif ()

set(MonelWebCore_LIBRARIES)
if (TARGET Threads::Threads)
    list(APPEND MonelWebCore_LIBRARIES Threads::Threads)
endif ()
if (NOT WIN32 AND CMAKE_DL_LIBS)
    list(APPEND MonelWebCore_LIBRARIES ${CMAKE_DL_LIBS})
endif ()
if (USE_GLIB)
    list(APPEND MonelWebCore_LIBRARIES GLib::GLib)
endif ()
if (APPLE)
    find_library(MONEL_COREGRAPHICS_FRAMEWORK CoreGraphics REQUIRED)
    find_library(MONEL_CORETEXT_FRAMEWORK CoreText REQUIRED)
    find_library(MONEL_COREFOUNDATION_FRAMEWORK CoreFoundation REQUIRED)
    list(APPEND MonelWebCore_LIBRARIES
        ${MONEL_COREGRAPHICS_FRAMEWORK}
        ${MONEL_CORETEXT_FRAMEWORK}
        ${MONEL_COREFOUNDATION_FRAMEWORK}
    )
endif ()

WEBKIT_EXECUTABLE_DECLARE(MonelWebCore)
WEBKIT_EXECUTABLE(MonelWebCore)

set_target_properties(MonelWebCore PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
)
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_target_properties(MonelWebCore PROPERTIES
        BUILD_RPATH "$ORIGIN/../lib;${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
        INSTALL_RPATH "$ORIGIN/../lib"
    )
endif ()
