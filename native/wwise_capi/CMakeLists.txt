cmake_minimum_required(VERSION 3.20)
project(codeclaw_wwise LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ENV{WWISESDK})
    message(FATAL_ERROR "Environment variable WWISESDK is not set. Point it to your Audiokinetic Wwise SDK root.")
endif()

set(WWISESDK "$ENV{WWISESDK}")
set(WWISE_CONFIG "Profile" CACHE STRING "Wwise SDK build configuration (Debug, Profile, Release)")

if(WIN32)
    set(WWISE_PLATFORM_DIR "x64_vc170" CACHE STRING "Wwise Windows toolchain folder under WWISESDK")
    set(WWISE_IO_SRC
        "${WWISESDK}/samples/SoundEngine/Common/AkFilePackage.cpp"
        "${WWISESDK}/samples/SoundEngine/Common/AkFilePackageLUT.cpp"
        "${WWISESDK}/samples/SoundEngine/Common/AkDefaultIOHookDeferred.cpp"
        "${WWISESDK}/samples/SoundEngine/Win32/AkFileHelpers.cpp"
    )
    set(WWISE_IO_INC
        "${WWISESDK}/samples/SoundEngine/Common"
        "${WWISESDK}/samples/SoundEngine/Win32"
    )
else()
    set(WWISE_PLATFORM_DIR "Linux_x64" CACHE STRING "Wwise POSIX platform folder under WWISESDK")
    set(WWISE_IO_SRC
        "${WWISESDK}/samples/SoundEngine/Common/AkFilePackage.cpp"
        "${WWISESDK}/samples/SoundEngine/Common/AkFilePackageLUT.cpp"
        "${WWISESDK}/samples/SoundEngine/Common/AkDefaultIOHookDeferred.cpp"
        "${WWISESDK}/samples/SoundEngine/POSIX/AkFileHelpers.cpp"
    )
    set(WWISE_IO_INC
        "${WWISESDK}/samples/SoundEngine/Common"
        "${WWISESDK}/samples/SoundEngine/POSIX"
    )
endif()

add_library(codeclaw_wwise SHARED
    codeclaw_wwise_capi.cpp
    ${WWISE_IO_SRC}
)

target_include_directories(codeclaw_wwise PRIVATE
    "${WWISESDK}/include"
    ${WWISE_IO_INC}
)

target_link_directories(codeclaw_wwise PRIVATE
    "${WWISESDK}/${WWISE_PLATFORM_DIR}/${WWISE_CONFIG}/lib"
)

set(WWISE_CORE_LIBS
    AkSoundEngine
    AkMemoryMgr
    AkStreamMgr
    AkMusicEngine
    AkSpatialAudio
)

if(NOT WWISE_CONFIG STREQUAL "Release")
    list(APPEND WWISE_CORE_LIBS CommunicationCentral)
else()
    target_compile_definitions(codeclaw_wwise PRIVATE AK_OPTIMIZED)
endif()

target_link_libraries(codeclaw_wwise PRIVATE ${WWISE_CORE_LIBS})
if(WIN32)
    target_link_libraries(codeclaw_wwise PRIVATE ws2_32 dxguid dsound mmdevapi ole32)
endif()
