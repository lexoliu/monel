list(APPEND WebCore_PRIVATE_FRAMEWORK_HEADERS platform/graphics/monel/FontMonel.h)
list(APPEND WebCore_SOURCES platform/graphics/monel/FontMonel.cpp)

if (APPLE)
    include(PlatformCocoa.cmake)
    # Both targets set their own system install names independently of OptionsCocoa.
    foreach (dependency IN ITEMS ANGLE-shared webrtc)
        if (TARGET ${dependency})
            set_target_properties(${dependency} PROPERTIES MACOSX_RPATH ON BUILD_WITH_INSTALL_NAME_DIR OFF)
        endif ()
    endforeach ()
    list(APPEND WebCore_UNIFIED_SOURCE_EXCLUDES "(^|/)ios/")
    list(FILTER WebCore_SOURCES EXCLUDE REGEX "(^|/)ios/")
    list(APPEND WebCore_SOURCES platform/ios/wak/FloatingPointEnvironment.cpp)
    list(APPEND WebCore_EXTRA_LINK_OPTIONS "LINKER:-allowable_client,MonelWebCore")
    if (SWIFT_REQUIRED AND TARGET WebGPU)
        # Resolve the interop symbols from the toolchain before Swift module
        # autolinking can bind them to the system WebGPU framework.
        target_link_libraries(WebGPU PRIVATE swiftCxx swiftCxxStdlib)
    endif ()
elseif (WIN32)
    include(PlatformWin.cmake)
elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    include(platform/Adwaita.cmake)
    include(platform/GCrypt.cmake)
    include(platform/ImageDecoders.cmake)
    include("${CMAKE_SOURCE_DIR}/../cmake/MonelRust.cmake")

    list(APPEND WebCore_DEPENDENCIES
        regenerate-monel-cxx-bridge
    )

    list(APPEND WebCore_UNIFIED_SOURCE_LIST_FILES
        "platform/SourcesGLib.txt"
    )

    list(APPEND WebCore_PRIVATE_INCLUDE_DIRECTORIES
        "${WEBCORE_DIR}/platform/audio/glib"
        "${WEBCORE_DIR}/platform/glib"
        "${WEBCORE_DIR}/platform/graphics/freetype"
        "${WEBCORE_DIR}/platform/graphics/gbm"
        "${WEBCORE_DIR}/platform/graphics/harfbuzz"
        "${WEBCORE_DIR}/platform/graphics/harfbuzz/ng"
        "${WEBCORE_DIR}/platform/graphics/monel"
        "${WEBCORE_DIR}/platform/graphics/opentype"
        "${WEBCORE_DIR}/platform/mediacapabilities"
        "${WEBCORE_DIR}/platform/network/glib"
        "${WEBCORE_DIR}/platform/network/monel"
        "${WEBCORE_DIR}/platform/text/icu"
        "${WEBCORE_DIR}/platform/video-codecs"
    )

    list(APPEND WebCore_PRIVATE_FRAMEWORK_HEADERS
        platform/glib/ApplicationGLib.h
        platform/glib/SelectionData.h
        platform/glib/SystemSettings.h

        platform/graphics/DMABufBufferAttributes.h

        platform/graphics/freetype/FcUniquePtr.h
        platform/graphics/freetype/FontSetCache.h
        platform/graphics/freetype/RefPtrFontconfig.h

        platform/graphics/gbm/DRMDevice.h
        platform/graphics/gbm/DRMDeviceManager.h
        platform/graphics/gbm/GBMDevice.h
        platform/graphics/gbm/GBMVersioning.h

        platform/graphics/harfbuzz/HbUniquePtr.h

        platform/graphics/monel/FontPlatformDataMonel.h
        platform/graphics/monel/GraphicsContextMonel.h
        platform/graphics/monel/ImageBufferMonelBackend.h
        platform/graphics/monel/PathMonel.h
        platform/graphics/monel/PlatformImageMonel.h

        platform/network/monel/AuthenticationChallenge.h
        platform/network/monel/CertificateInfo.h
        platform/network/monel/CookieJarDB.h
        platform/network/monel/CookieUtil.h
        platform/network/monel/NetworkStorageSessionMonel.h
        platform/network/monel/ResourceError.h
        platform/network/monel/ResourceRequest.h
        platform/network/monel/ResourceResponse.h
    )

    list(APPEND WebCore_SOURCES
        page/linux/ResourceUsageThreadLinux.cpp

        platform/generic/ScrollbarsControllerGeneric.cpp

        platform/glib/RunLoopObserverGLib.cpp

        platform/graphics/freetype/RefPtrFontconfig.cpp

        platform/graphics/gbm/DRMDeviceManager.cpp
        platform/graphics/gbm/GBMDevice.cpp


        platform/graphics/monel/TextShaperMonel.cpp
        platform/graphics/monel/FontCacheMonel.cpp
        platform/graphics/monel/FontCustomPlatformDataMonel.cpp
        platform/graphics/monel/FontPlatformDataMonel.cpp
        platform/graphics/monel/GlyphPageMonel.cpp
        platform/graphics/monel/GradientMonel.cpp
        platform/graphics/monel/GraphicsContextMonel.cpp
        platform/graphics/monel/ImageBackingStoreMonel.cpp
        platform/graphics/monel/ImageBufferMonelBackend.cpp
        platform/graphics/monel/ImageUtilitiesMonel.cpp
        platform/graphics/monel/NativeImageMonel.cpp
        platform/graphics/monel/PathMonel.cpp
        platform/graphics/monel/PlatformMonelLinux.cpp
        platform/graphics/monel/ShareableBitmapMonel.cpp

        platform/graphics/opentype/OpenTypeMathData.cpp
        platform/graphics/opentype/OpenTypeVerticalData.cpp

        platform/network/monel/AuthenticationChallengeMonel.cpp
        platform/network/monel/CertificateInfoMonel.cpp
        platform/network/monel/CookieJarDB.cpp
        platform/network/monel/CookieStorageMonel.cpp
        platform/network/monel/CookieUtil.cpp
        platform/network/monel/DNSMonel.cpp
        platform/network/monel/NetworkStateNotifierMonel.cpp
        platform/network/monel/NetworkStorageSessionMonel.cpp
        platform/network/monel/PublicSuffixStoreMonel.cpp
        platform/network/monel/ResourceErrorMonel.cpp
        platform/network/monel/ResourceRequestMonel.cpp
        platform/network/monel/ResourceResponseMonel.cpp

        platform/text/Hyphenation.cpp
        platform/text/LocaleICU.cpp
        platform/text/hyphen/HyphenationLibHyphen.cpp

        platform/unix/LoggingUnix.cpp
        platform/unix/SharedMemoryUnix.cpp
    )

    list(APPEND WebCore_PRIVATE_LIBRARIES
        MonelRustBridge
        Tasn1::Tasn1
    )

    if (ENABLE_VIDEO)
        list(APPEND WebCore_PRIVATE_FRAMEWORK_HEADERS
            platform/graphics/monel/MediaPlayerPrivateMonel.h
        )
        list(APPEND WebCore_SOURCES
            platform/graphics/monel/MediaPlayerPrivateMonel.cpp
        )
    endif ()

    if (ENABLE_MEDIA_SOURCE)
        list(APPEND WebCore_PRIVATE_FRAMEWORK_HEADERS
            platform/graphics/monel/MediaSourcePrivateMonel.h
            platform/graphics/monel/SourceBufferPrivateMonel.h
        )
        list(APPEND WebCore_SOURCES
            platform/graphics/monel/MediaSourcePrivateMonel.cpp
            platform/graphics/monel/SourceBufferPrivateMonel.cpp
        )
    endif ()

    list(APPEND WebCore_LIBRARIES
        Fontconfig::Fontconfig
        Freetype::Freetype
        GLib::Module
        HarfBuzz::HarfBuzz
        HarfBuzz::ICU
    )

    if (USE_GBM)
        list(APPEND WebCore_LIBRARIES GBM::GBM)
    endif ()

    if (USE_LIBDRM)
        list(APPEND WebCore_LIBRARIES LibDRM::LibDRM)
    endif ()

    if (USE_LIBHYPHEN)
        list(APPEND WebCore_PRIVATE_LIBRARIES Hyphen::Hyphen)
    endif ()
else ()
    message(FATAL_ERROR "Monel WebCore platform sources are not configured for ${CMAKE_SYSTEM_NAME}")
endif ()
