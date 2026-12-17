if (APPLE)
    include(PlatformCocoa.cmake)
elseif (WIN32)
    include(PlatformWin.cmake)
elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Linux uses bmalloc, WTF, JavaScriptCore, PAL, WebCore, and MonelWebCore directly.
else ()
    message(FATAL_ERROR "Monel source platform is not configured for ${CMAKE_SYSTEM_NAME}")
endif ()
