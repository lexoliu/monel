if (APPLE)
    include(PlatformCocoa.cmake)
elseif (WIN32)
    include(PlatformWin.cmake)
elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND PAL_PUBLIC_HEADERS
        crypto/gcrypt/Handle.h
        crypto/gcrypt/Initialization.h
        crypto/gcrypt/Utilities.h

        crypto/tasn1/Utilities.h

        system/glib/SleepDisablerGLib.h
    )

    list(APPEND PAL_SOURCES
        crypto/gcrypt/CryptoDigestGCrypt.cpp

        crypto/tasn1/Utilities.cpp

        system/ClockGeneric.cpp
        system/Sound.cpp

        system/glib/SleepDisablerGLib.cpp

        text/KillRing.cpp
    )

    list(APPEND PAL_LIBRARIES
        GLib::GLib
        LibGcrypt::LibGcrypt
        Tasn1::Tasn1
    )
else ()
    message(FATAL_ERROR "Monel PAL platform is not configured for ${CMAKE_SYSTEM_NAME}")
endif ()
