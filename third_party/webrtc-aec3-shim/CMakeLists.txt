cmake_minimum_required(VERSION 3.18)
project(simulox_aec3_shim LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optional: point -DWEBRTC_APM_DIR=... to a built webrtc-audio-processing tree to link full WebRTC AEC3.
# When omitted, builds a lightweight real-time NLMS + double-talk detector fallback implementing the exact same C ABI.
set(WEBRTC_APM_DIR "" CACHE PATH "Optional path to webrtc-audio-processing headers/libs")

add_library(webrtc_aec3_shim SHARED
    src/aec3_shim.cpp
)

if(MSVC)
    target_compile_options(webrtc_aec3_shim PRIVATE /utf-8 /O2)
endif()
