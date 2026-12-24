cmake_minimum_required(VERSION 3.20)
project(june_audio LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(PkgConfig REQUIRED)
pkg_check_modules(PIPEWIRE REQUIRED IMPORTED_TARGET libpipewire-0.3)
pkg_check_modules(WEBRTC_APM REQUIRED IMPORTED_TARGET webrtc-audio-processing-1)
find_package(Threads REQUIRED)

add_compile_options(-O3 -march=native -flto=auto -Wall -Wextra -Wno-unused-parameter)
add_link_options(-flto=auto)

add_executable(june-audio src/main.cpp)
target_include_directories(june-audio PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(june-audio PRIVATE
    PkgConfig::PIPEWIRE
    PkgConfig::WEBRTC_APM
    Threads::Threads
    dl
)

add_executable(june-audio-bench src/bench.cpp)
target_include_directories(june-audio-bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(june-audio-bench PRIVATE
    PkgConfig::WEBRTC_APM
    Threads::Threads
    dl
)
