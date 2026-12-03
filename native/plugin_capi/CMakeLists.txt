cmake_minimum_required(VERSION 3.18)
project(codeclaw_native_extension LANGUAGES C)

add_library(sample_extension SHARED sample_extension.c)
target_include_directories(sample_extension PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(sample_extension PROPERTIES C_STANDARD 11)
