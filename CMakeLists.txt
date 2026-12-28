cmake_minimum_required(VERSION 3.5)

project(sventt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)

add_compile_options(-W -Wall -Wextra)
set(CMAKE_CXX_FLAGS_DEBUG "-g -fno-omit-frame-pointer -fsanitize=address")

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  set(SVENTT_DEFAULT_TARGET_CPU "sapphirerapids")
  set(SVENTT_X86_64 ON)
else()
  set(SVENTT_DEFAULT_TARGET_CPU "neoverse-512tvb")
  set(SVENTT_X86_64 OFF)
endif()

set(SVENTT_TARGET_CPU "${SVENTT_DEFAULT_TARGET_CPU}" CACHE STRING "Target microarchitecture")
set(SVENTT_SVE_VECTOR_BITS "" CACHE STRING "SVE vector bit length")

if(SVENTT_TARGET_CPU)
  if(SVENTT_X86_64)
    add_compile_options(-march=${SVENTT_TARGET_CPU} -mtune=${SVENTT_TARGET_CPU})
  else()
    add_compile_options(-mcpu=${SVENTT_TARGET_CPU} -mtune=${SVENTT_TARGET_CPU})
  endif()
endif()

if(SVENTT_X86_64)
  set(SVENTT_SVE_BUILD OFF)
  include(CheckCXXSourceCompiles)
  unset(SVENTT_HAS_AVX2 CACHE)
  unset(SVENTT_HAS_AVX512 CACHE)
  if(SVENTT_TARGET_CPU)
    set(CMAKE_REQUIRED_FLAGS
        "-march=${SVENTT_TARGET_CPU} -mtune=${SVENTT_TARGET_CPU}")
  endif()
  check_cxx_source_compiles("
#ifndef __AVX2__
#error AVX2 is not enabled
#endif
int main(void) { return 0; }" SVENTT_HAS_AVX2)
  check_cxx_source_compiles("
#ifndef __AVX512F__
#error AVX-512F is not enabled
#endif
int main(void) { return 0; }" SVENTT_HAS_AVX512)
  unset(CMAKE_REQUIRED_FLAGS)
  set(SVENTT_AVX2_BUILD ${SVENTT_HAS_AVX2})
  set(SVENTT_AVX512_BUILD ${SVENTT_HAS_AVX512})
else()
  set(SVENTT_SVE_BUILD ON)
  set(SVENTT_AVX2_BUILD OFF)
  set(SVENTT_AVX512_BUILD OFF)
  if(NOT SVENTT_SVE_VECTOR_BITS)
    message(FATAL_ERROR "SVENTT_SVE_VECTOR_BITS must be specified")
  endif()
  add_compile_options(-msve-vector-bits=${SVENTT_SVE_VECTOR_BITS})
endif()

include(CTest)
include(GNUInstallDirs)

find_package(Boost REQUIRED)

add_subdirectory(include)
add_subdirectory(tests)
add_subdirectory(examples)
