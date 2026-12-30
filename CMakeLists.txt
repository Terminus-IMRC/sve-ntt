# For try_compile(... NO_CACHE)
cmake_minimum_required(VERSION 3.25)

project(sventt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)

add_compile_options(-W -Wall -Wextra)
set(CMAKE_CXX_FLAGS_DEBUG "-g -fno-omit-frame-pointer -fsanitize=address")

function(sventt_check_source var source)
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
  try_compile(${var} SOURCE_FROM_CONTENT check.cpp "${source}" NO_CACHE)
  set(${var}
      "${${var}}"
      PARENT_SCOPE)
endfunction()

sventt_check_source(SVENTT_AVX2_BUILD "static_assert(__AVX2__);")
sventt_check_source(SVENTT_AVX512_BUILD "static_assert(__AVX512F__);")
sventt_check_source(SVENTT_AVX512IFMA_BUILD
                    "static_assert(__AVX512IFMA__ && __AVX512DQ__);")
sventt_check_source(
  SVENTT_AVX512PACKING_BUILD
  "static_assert(__AVX512F__ && __AVX512BW__ && __AVX512VBMI__ && __AVX512VL__);"
)
sventt_check_source(SVENTT_ASIMD_BUILD "static_assert(__ARM_NEON);")
sventt_check_source(SVENTT_HAS_SVE "static_assert(__ARM_FEATURE_SVE);")
sventt_check_source(
  SVENTT_SVE_BUILD
  "static_assert(__ARM_FEATURE_SVE && __ARM_FEATURE_SVE_BITS != 0);")

message(STATUS "SVENTT_AVX2_BUILD: ${SVENTT_AVX2_BUILD}")
message(STATUS "SVENTT_AVX512_BUILD: ${SVENTT_AVX512_BUILD}")
message(STATUS "SVENTT_AVX512IFMA_BUILD: ${SVENTT_AVX512IFMA_BUILD}")
message(STATUS "SVENTT_AVX512PACKING_BUILD: ${SVENTT_AVX512PACKING_BUILD}")
message(STATUS "SVENTT_ASIMD_BUILD: ${SVENTT_ASIMD_BUILD}")
message(STATUS "SVENTT_SVE_BUILD: ${SVENTT_SVE_BUILD}")

if(SVENTT_HAS_SVE AND NOT SVENTT_SVE_BUILD)
  message(
    WARNING "SVE backend is disabled because the vector length is not fixed at "
            "compile time")
endif()

include(CTest)
include(GNUInstallDirs)

find_package(Boost REQUIRED)

add_subdirectory(include)
add_subdirectory(tests)
add_subdirectory(examples)
