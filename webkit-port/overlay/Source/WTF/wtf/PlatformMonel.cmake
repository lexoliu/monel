if (APPLE)
    include(PlatformCocoa.cmake)
elseif (WIN32)
    include(PlatformWin.cmake)
elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    include(PlatformJSCOnly.cmake)
    list(APPEND WTF_PUBLIC_HEADERS
        PlatformEnableGlib.h

        glib/ActivityObserver.h
        glib/Application.h
        glib/ChassisType.h
        glib/FilePathWatcher.h
        glib/GMallocString.h
        glib/GRefPtr.h
        glib/GResources.h
        glib/GSocketMonitor.h
        glib/GSpanExtras.h
        glib/GThreadSafeWeakPtr.h
        glib/GTypedefs.h
        glib/GUniquePtr.h
        glib/GWeakPtr.h
        glib/RunLoopSourcePriority.h
        glib/Sandbox.h
        glib/SocketConnection.h
        glib/SysprofAnnotator.h
        glib/WTFGType.h

        linux/CurrentProcessMemoryStatus.h
        linux/ProcessMemoryFootprint.h
        linux/RealTimeThreads.h

        posix/SocketPOSIX.h

        unix/UnixFileDescriptor.h
    )
    list(APPEND WTF_SOURCES
        glib/Application.cpp
        glib/ChassisType.cpp
        glib/FilePathWatcher.cpp
        glib/FileSystemGlib.cpp
        glib/GMallocString.cpp
        glib/GRefPtr.cpp
        glib/GResources.cpp
        glib/GSocketMonitor.cpp
        glib/GSpanExtras.cpp
        glib/RunLoopGLib.cpp
        glib/Sandbox.cpp
        glib/SocketConnection.cpp
        glib/TimeZoneGLib.cpp
        glib/URLGLib.cpp
    )
    list(REMOVE_DUPLICATES WTF_PUBLIC_HEADERS)
    list(REMOVE_DUPLICATES WTF_SOURCES)
    list(APPEND WTF_LIBRARIES
        GLib::Gio
        ZLIB::ZLIB
    )
else ()
    include(PlatformJSCOnly.cmake)
endif ()
