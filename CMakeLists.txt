cmake_minimum_required(VERSION 3.5)

project(sventt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)

add_compile_options(-W -Wall -Wextra)
set(CMAKE_CXX_FLAGS_DEBUG "-g -fno-omit-frame-pointer -fsanitize=address")

set(SVENTT_TARGET_CPU "neoverse-512tvb" CACHE STRING "Target microarchitecture")
set(SVENTT_SVE_VECTOR_BITS "" CACHE STRING "SVE vector bit length")

if(SVENTT_TARGET_CPU)
  add_compile_options(-mcpu=${SVENTT_TARGET_CPU} -mtune=${SVENTT_TARGET_CPU})
endif()

if(NOT SVENTT_SVE_VECTOR_BITS)
  message(FATAL_ERROR "SVENTT_SVE_VECTOR_BITS must be specified")
endif()
add_compile_options(-msve-vector-bits=${SVENTT_SVE_VECTOR_BITS})

include(CTest)
include(GNUInstallDirs)

find_package(Boost REQUIRED)

add_subdirectory(include)
add_subdirectory(tests)
add_subdirectory(examples)
