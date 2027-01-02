if(NOT BUILD_TESTING)
  return()
endif()

find_package(GTest REQUIRED)
find_package(benchmark REQUIRED)

# Discover GoogleTest cases when running tests rather than at build time so that
# cross-target/emulated binaries are not executed during the build.
set(CMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE PRE_TEST)

# Not using FindOpenMP.cmake to support static linking.
set(SVENTT_CXX_FLAGS -fopenmp)
set(SVENTT_LINK_LIBRARIES Boost::boost -fopenmp)

include_directories(../include .)

add_executable(test-ntt-reference test-ntt-reference.cpp)
target_compile_options(test-ntt-reference PRIVATE -fopenmp)
target_link_libraries(test-ntt-reference Boost::boost GTest::gtest_main)
gtest_discover_tests(test-ntt-reference)

add_executable(test-modulus test-modulus.cpp)
target_compile_options(test-modulus PRIVATE -fopenmp)
target_link_libraries(test-modulus Boost::boost GTest::gtest_main)
gtest_discover_tests(test-modulus)

add_executable(test-modmul-scalar test-modmul-scalar.cpp)
target_compile_options(test-modmul-scalar PRIVATE ${SVENTT_CXX_FLAGS})
target_link_libraries(test-modmul-scalar ${SVENTT_LINK_LIBRARIES}
                      GTest::gtest_main)
gtest_discover_tests(test-modmul-scalar)

add_executable(test-twiddle test-twiddle.cpp)
target_compile_options(test-twiddle PRIVATE ${SVENTT_CXX_FLAGS})
target_link_libraries(test-twiddle ${SVENTT_LINK_LIBRARIES} GTest::gtest_main)
gtest_discover_tests(test-twiddle)

add_executable(test-twiddle-isa test-twiddle-isa.cpp)
target_compile_options(test-twiddle-isa PRIVATE ${SVENTT_CXX_FLAGS})
target_link_libraries(test-twiddle-isa ${SVENTT_LINK_LIBRARIES}
                      GTest::gtest_main)
gtest_discover_tests(test-twiddle-isa)

add_executable(test-fusion test-fusion.cpp)
target_compile_options(test-fusion PRIVATE ${SVENTT_CXX_FLAGS})
target_link_libraries(test-fusion ${SVENTT_LINK_LIBRARIES} GTest::gtest_main)
gtest_discover_tests(test-fusion)

add_executable(test-inverse-fusion test-inverse-fusion.cpp)
target_compile_options(test-inverse-fusion PRIVATE ${SVENTT_CXX_FLAGS})
target_link_libraries(test-inverse-fusion ${SVENTT_LINK_LIBRARIES}
                      GTest::gtest_main)
add_test(NAME test-inverse-fusion COMMAND test-inverse-fusion)

add_executable(test-lazy-ntt test-lazy-ntt.cpp)
target_compile_options(test-lazy-ntt PRIVATE ${SVENTT_CXX_FLAGS})
target_link_libraries(test-lazy-ntt ${SVENTT_LINK_LIBRARIES} GTest::gtest_main)
add_test(NAME test-lazy-ntt COMMAND test-lazy-ntt)

add_executable(test-lazy-cross-isa test-lazy-cross-isa.cpp)
target_compile_options(test-lazy-cross-isa PRIVATE ${SVENTT_CXX_FLAGS})
target_link_libraries(test-lazy-cross-isa ${SVENTT_LINK_LIBRARIES}
                      GTest::gtest_main)
add_test(NAME test-lazy-cross-isa COMMAND test-lazy-cross-isa)

add_executable(bench-modmul-scalar bench-modmul-scalar.cpp)
target_compile_options(bench-modmul-scalar PRIVATE ${SVENTT_CXX_FLAGS})
target_link_libraries(bench-modmul-scalar ${SVENTT_LINK_LIBRARIES}
                      benchmark::benchmark)

add_executable(test-extended-harvey test-extended-harvey.cpp)
target_compile_options(test-extended-harvey PRIVATE -fopenmp)
target_link_libraries(test-extended-harvey Boost::boost GTest::gtest_main)
gtest_discover_tests(test-extended-harvey)

if(SVENTT_SVE_BUILD)
  add_executable(test-modmul-sve test-modmul-sve.cpp)
  target_compile_options(test-modmul-sve PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(test-modmul-sve ${SVENTT_LINK_LIBRARIES}
                        GTest::gtest_main)
  add_test(NAME test-modmul-sve COMMAND test-modmul-sve)

  add_executable(bench-stream-cmg bench-stream-cmg.cpp)
  target_compile_options(bench-stream-cmg PRIVATE -fopenmp)
  target_link_libraries(bench-stream-cmg benchmark::benchmark_main -fopenmp)
  add_test(NAME bench-stream-cmg COMMAND bench-stream-cmg)

  add_executable(bench-transpose bench-transpose.cpp)
  target_compile_options(bench-transpose PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(bench-transpose ${SVENTT_LINK_LIBRARIES}
                        benchmark::benchmark_main)
  add_test(NAME bench-transpose COMMAND bench-transpose)

  add_executable(bench-modmul-sve bench-modmul-sve.cpp)
  target_compile_options(bench-modmul-sve PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(bench-modmul-sve ${SVENTT_LINK_LIBRARIES}
                        benchmark::benchmark)
endif()

if(SVENTT_ASIMD_BUILD)
  add_executable(test-modmul-asimd test-modmul-asimd.cpp)
  target_compile_options(test-modmul-asimd PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(test-modmul-asimd ${SVENTT_LINK_LIBRARIES}
                        GTest::gtest_main)
  add_test(NAME test-modmul-asimd COMMAND test-modmul-asimd)

  add_executable(test-transpose-asimd test-transpose-asimd.cpp)
  target_compile_options(test-transpose-asimd PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(test-transpose-asimd ${SVENTT_LINK_LIBRARIES}
                        GTest::gtest_main)
  add_test(NAME test-transpose-asimd COMMAND test-transpose-asimd)

  add_executable(bench-modmul-asimd bench-modmul-asimd.cpp)
  target_compile_options(bench-modmul-asimd PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(bench-modmul-asimd ${SVENTT_LINK_LIBRARIES}
                        benchmark::benchmark)
endif()

add_executable(bench-lazy-ntt bench-lazy-ntt.cpp)
target_compile_options(bench-lazy-ntt PRIVATE ${SVENTT_CXX_FLAGS})
target_link_libraries(bench-lazy-ntt ${SVENTT_LINK_LIBRARIES})

if(SVENTT_ASIMD_BUILD)
  add_executable(bench-twiddle-asimd bench-twiddle.cpp)
  target_compile_definitions(bench-twiddle-asimd PRIVATE BENCH_TWIDDLE_ASIMD)
  target_compile_options(bench-twiddle-asimd PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(bench-twiddle-asimd ${SVENTT_LINK_LIBRARIES})
endif()

if(SVENTT_SVE_BUILD)
  add_executable(bench-twiddle-sve bench-twiddle.cpp)
  target_compile_definitions(bench-twiddle-sve PRIVATE BENCH_TWIDDLE_SVE)
  target_compile_options(bench-twiddle-sve PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(bench-twiddle-sve ${SVENTT_LINK_LIBRARIES})
endif()

if(SVENTT_AVX512_BUILD)
  add_executable(bench-twiddle-avx512 bench-twiddle.cpp)
  target_compile_definitions(bench-twiddle-avx512 PRIVATE BENCH_TWIDDLE_AVX512)
  target_compile_options(bench-twiddle-avx512 PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(bench-twiddle-avx512 ${SVENTT_LINK_LIBRARIES})
endif()

add_executable(bench-inverse-fusion bench-inverse-fusion.cpp)
target_compile_options(bench-inverse-fusion PRIVATE ${SVENTT_CXX_FLAGS})
target_link_libraries(bench-inverse-fusion ${SVENTT_LINK_LIBRARIES})

if(SVENTT_AVX2_BUILD)
  add_executable(test-modmul-avx2 test-modmul-avx2.cpp)
  target_compile_options(test-modmul-avx2 PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(test-modmul-avx2 ${SVENTT_LINK_LIBRARIES}
                        GTest::gtest_main)
  add_test(NAME test-modmul-avx2 COMMAND test-modmul-avx2)

  add_executable(test-transpose-avx2 test-transpose-avx2.cpp)
  target_compile_options(test-transpose-avx2 PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(test-transpose-avx2 ${SVENTT_LINK_LIBRARIES}
                        GTest::gtest_main)
  add_test(NAME test-transpose-avx2 COMMAND test-transpose-avx2)

  add_executable(bench-modmul-avx2 bench-modmul-avx2.cpp)
  target_compile_options(bench-modmul-avx2 PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(bench-modmul-avx2 ${SVENTT_LINK_LIBRARIES}
                        benchmark::benchmark)
endif()

if(SVENTT_AVX512_BUILD)
  add_executable(test-modmul-avx512 test-modmul-avx512.cpp)
  target_compile_options(test-modmul-avx512 PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(test-modmul-avx512 ${SVENTT_LINK_LIBRARIES}
                        GTest::gtest_main)
  add_test(NAME test-modmul-avx512 COMMAND test-modmul-avx512)

  add_executable(test-transpose-avx512 test-transpose-avx512.cpp)
  target_compile_options(test-transpose-avx512 PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(test-transpose-avx512 ${SVENTT_LINK_LIBRARIES}
                        GTest::gtest_main)
  add_test(NAME test-transpose-avx512 COMMAND test-transpose-avx512)

  add_executable(bench-modmul-avx512 bench-modmul-avx512.cpp)
  target_compile_options(bench-modmul-avx512 PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(bench-modmul-avx512 ${SVENTT_LINK_LIBRARIES}
                        benchmark::benchmark)
endif()

if(SVENTT_AVX512IFMA_BUILD)
  add_executable(test-modmul-avx512-ifma test-modmul-avx512-ifma.cpp)
  target_compile_options(test-modmul-avx512-ifma PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(test-modmul-avx512-ifma ${SVENTT_LINK_LIBRARIES}
                        GTest::gtest_main)
  add_test(NAME test-modmul-avx512-ifma COMMAND test-modmul-avx512-ifma)

  add_executable(bench-modmul-avx512-ifma bench-modmul-avx512-ifma.cpp)
  target_compile_options(bench-modmul-avx512-ifma PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(bench-modmul-avx512-ifma ${SVENTT_LINK_LIBRARIES}
                        benchmark::benchmark)
endif()

set(ntt_test_list
    iterative-scalar-radix2-two5
    iterative-scalar-radix2-two10
    iterative-scalar-radix4-two10
    iterative-scalar-radix24-two11
    iterative-scalar-radix8-two12
    iterative-scalar-radix248-two13
    iterative-scalar-extended-harvey-radix4-two10
    iterative-scalar-extended-harvey-radix48-two13
    iterative-scalar-extended-harvey-radix8-two12
    recursive-scalar-radix2-two5
    recursive-scalar-radix24-two11
    recursive-scalar-radix248-two13
    recursive-scalar-fourstep-two13
    recursive-scalar-fused-fourstep-two13
    recursive-scalar-fourstep-nonfriendly-two12
    recursive-scalar-fused-fourstep-nonfriendly-two12)
if(SVENTT_SVE_BUILD)
  list(
    APPEND
    ntt_test_list
    iterative-sve-radix2-two10
    iterative-sve-radix4-two12
    iterative-sve-radix4-p63-two12
    iterative-sve-radix4-p64-two12
    iterative-sve-radix8-two12
    iterative-sve-radix8-p63-two12
    iterative-sve-radix8-p64-two12
    iterative-sve-extended-harvey-radix4-two12
    iterative-sve-extended-harvey-radix8-two12
    recursive-sve-radix248-two13
    recursive-sve-fourstep-two13
    recursive-sve-fused-fourstep-two13
    recursive-sve-blocked-two13
    recursive-sve-fused-blocked-two13)
endif()
if(SVENTT_ASIMD_BUILD)
  list(
    APPEND
    ntt_test_list
    iterative-asimd-radix2-two10
    iterative-asimd-radix4-two12
    iterative-asimd-radix4-p63-two12
    iterative-asimd-radix4-p64-two12
    iterative-asimd-radix8-two12
    iterative-asimd-radix8-p63-two12
    iterative-asimd-radix8-p64-two12
    iterative-asimd-extended-harvey-radix4-two12
    iterative-asimd-extended-harvey-radix8-two12
    recursive-asimd-radix248-two13
    recursive-asimd-fourstep-two13
    recursive-asimd-blocked-two13
    recursive-asimd-fused-fourstep-two13
    recursive-asimd-fused-blocked-two13)
endif()
if(SVENTT_AVX2_BUILD)
  list(
    APPEND
    ntt_test_list
    iterative-avx2-radix2-two10
    iterative-avx2-radix2-non-friendly-two10
    iterative-avx2-radix4-two12
    iterative-avx2-radix4-mf63-two12
    iterative-avx2-radix4-p64-two12
    iterative-avx2-radix8-two12
    iterative-avx2-radix8-mf63-two12
    iterative-avx2-radix8-p64-two12
    iterative-avx2-extended-harvey-radix4-two10
    iterative-avx2-extended-harvey-radix4-two12
    iterative-avx2-extended-harvey-radix48-two13
    iterative-avx2-extended-harvey-radix8-two12
    recursive-avx2-radix248-two13
    recursive-avx2-fourstep-two13
    recursive-avx2-blocked-two13
    recursive-avx2-fused-fourstep-two13
    recursive-avx2-fused-blocked-two13
    recursive-avx2-blocked-nonfriendly-two11
    recursive-avx2-fused-blocked-nonfriendly-two11)
endif()
if(SVENTT_AVX512_BUILD)
  list(
    APPEND
    ntt_test_list
    iterative-avx512-radix2-two10
    iterative-avx512-radix4-two12
    iterative-avx512-radix4-p63-two12
    iterative-avx512-radix4-p64-two12
    iterative-avx512-radix8-two12
    iterative-avx512-radix8-p63-two12
    iterative-avx512-radix8-p64-two12
    iterative-avx512-extended-harvey-radix4-two12
    iterative-avx512-extended-harvey-radix8-two12
    recursive-avx512-radix248-two13
    recursive-avx512-fourstep-two13
    recursive-avx512-blocked-two13
    recursive-avx512-fused-fourstep-two13
    recursive-avx512-fused-blocked-two13)
endif()
if(SVENTT_AVX512IFMA_BUILD)
  list(
    APPEND
    ntt_test_list
    iterative-avx512-radix4-p48-two12
    iterative-avx512-radix4-p49-two12
    iterative-avx512-radix4-p50-two12
    iterative-avx512-radix4-p51-two12
    iterative-avx512-radix4-p52-two12
    iterative-avx512-ifma-radix4-p48-two12
    iterative-avx512-ifma-radix4-p49-two12
    iterative-avx512-ifma-radix4-p50-two12
    iterative-avx512-ifma-radix4-p51-two12
    iterative-avx512-ifma-radix4-p52-two12
    iterative-avx512-lazy-radix4-p48-two12
    iterative-avx512-lazy-radix4-p49-two12
    iterative-avx512-lazy-radix4-p50-two12
    iterative-avx512-lazy-radix4-p51-two12
    iterative-avx512-lazy-radix4-p52-two12
    iterative-avx512-ifma-lazy-radix4-p48-two12
    iterative-avx512-ifma-lazy-radix4-p49-two12
    iterative-avx512-ifma-lazy-radix4-p50-two12
    iterative-avx512-ifma-lazy-radix4-p51-two12
    iterative-avx512-ifma-lazy-radix4-p52-two12)
endif()
foreach(ntt_test IN LISTS ntt_test_list)
  add_executable(test-ntt-${ntt_test} bench-ntt.cpp)
  target_compile_definitions(
    test-ntt-${ntt_test}
    PRIVATE
      NTT_TEST_CASE_FILE="${CMAKE_CURRENT_SOURCE_DIR}/ntt-tests/${ntt_test}.hpp"
  )
  target_compile_options(test-ntt-${ntt_test} PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(test-ntt-${ntt_test} ${SVENTT_LINK_LIBRARIES}
                        benchmark::benchmark)
  add_test(NAME test-ntt-${ntt_test} COMMAND test-ntt-${ntt_test})
endforeach()

if(SVENTT_AVX2_FMA_BUILD
   OR SVENTT_AVX512_BUILD
   OR SVENTT_SVE_BUILD
   OR SVENTT_ASIMD_BUILD)
  add_executable(test-binary64-modmul test-binary64-modmul.cpp)
  target_compile_options(test-binary64-modmul PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(test-binary64-modmul ${SVENTT_LINK_LIBRARIES}
                        GTest::gtest_main)
  gtest_discover_tests(test-binary64-modmul)
endif()

set(binary64_ntt_test_list)
if(SVENTT_AVX2_FMA_BUILD)
  list(
    APPEND
    binary64_ntt_test_list
    iterative-avx2-binary64-shoup-two12
    iterative-avx2-binary64-montgomery-two12
    recursive-avx2-binary64-montgomery-radix248-two13
    recursive-avx2-binary64-montgomery-blocked-two13)
endif()
if(SVENTT_AVX512_BUILD)
  list(
    APPEND
    binary64_ntt_test_list
    iterative-avx512-binary64-shoup-two12
    iterative-avx512-binary64-montgomery-two12
    recursive-avx512-binary64-montgomery-radix248-two13
    recursive-avx512-binary64-montgomery-blocked-two13)
endif()
if(SVENTT_SVE_BUILD)
  list(
    APPEND
    binary64_ntt_test_list
    iterative-sve-binary64-shoup-two12
    iterative-sve-binary64-montgomery-two12
    recursive-sve-binary64-montgomery-radix248-two13
    recursive-sve-binary64-montgomery-blocked-two13)
endif()
if(SVENTT_ASIMD_BUILD)
  list(
    APPEND
    binary64_ntt_test_list
    iterative-asimd-binary64-shoup-two12
    iterative-asimd-binary64-montgomery-two12
    recursive-asimd-binary64-montgomery-radix248-two13
    recursive-asimd-binary64-montgomery-blocked-two13)
endif()
foreach(ntt_test IN LISTS binary64_ntt_test_list)
  add_executable(test-ntt-binary64-${ntt_test} bench-binary64-ntt.cpp)
  target_compile_definitions(
    test-ntt-binary64-${ntt_test}
    PRIVATE
      BINARY64_NTT_TEST_CASE_FILE="${CMAKE_CURRENT_SOURCE_DIR}/ntt-tests-binary64/${ntt_test}.hpp"
  )
  target_compile_options(test-ntt-binary64-${ntt_test}
                         PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(test-ntt-binary64-${ntt_test}
                        ${SVENTT_LINK_LIBRARIES} benchmark::benchmark)
  add_test(NAME test-ntt-binary64-${ntt_test}
           COMMAND test-ntt-binary64-${ntt_test})
endforeach()

if(SVENTT_AVX2_BUILD)
  add_executable(test-ntt-p52-integer-avx2 bench-ntt.cpp)
  target_compile_definitions(
    test-ntt-p52-integer-avx2
    PRIVATE
      NTT_TEST_CASE_FILE="${CMAKE_CURRENT_SOURCE_DIR}/ntt-tests-binary64/iterative-avx2-integer-two12.hpp"
  )
  target_compile_options(test-ntt-p52-integer-avx2
                         PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(test-ntt-p52-integer-avx2 ${SVENTT_LINK_LIBRARIES}
                        benchmark::benchmark)
  add_test(NAME test-ntt-p52-integer-avx2 COMMAND test-ntt-p52-integer-avx2)
endif()
if(SVENTT_AVX512IFMA_BUILD)
  add_executable(test-ntt-p52-integer-avx512 bench-ntt.cpp)
  target_compile_definitions(
    test-ntt-p52-integer-avx512
    PRIVATE
      NTT_TEST_CASE_FILE="${CMAKE_CURRENT_SOURCE_DIR}/ntt-tests-binary64/iterative-avx512-integer-two12.hpp"
  )
  target_compile_options(test-ntt-p52-integer-avx512
                         PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(test-ntt-p52-integer-avx512 ${SVENTT_LINK_LIBRARIES}
                        benchmark::benchmark)
  add_test(NAME test-ntt-p52-integer-avx512
           COMMAND test-ntt-p52-integer-avx512)
endif()
if(SVENTT_SVE_BUILD)
  add_executable(test-ntt-p52-integer-sve bench-ntt.cpp)
  target_compile_definitions(
    test-ntt-p52-integer-sve
    PRIVATE
      NTT_TEST_CASE_FILE="${CMAKE_CURRENT_SOURCE_DIR}/ntt-tests-binary64/iterative-sve-integer-two12.hpp"
  )
  target_compile_options(test-ntt-p52-integer-sve
                         PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(test-ntt-p52-integer-sve ${SVENTT_LINK_LIBRARIES}
                        benchmark::benchmark)
  add_test(NAME test-ntt-p52-integer-sve COMMAND test-ntt-p52-integer-sve)
endif()
if(SVENTT_ASIMD_BUILD)
  add_executable(test-ntt-p52-integer-asimd bench-ntt.cpp)
  target_compile_definitions(
    test-ntt-p52-integer-asimd
    PRIVATE
      NTT_TEST_CASE_FILE="${CMAKE_CURRENT_SOURCE_DIR}/ntt-tests-binary64/iterative-asimd-integer-two12.hpp"
  )
  target_compile_options(test-ntt-p52-integer-asimd
                         PRIVATE ${SVENTT_CXX_FLAGS})
  target_link_libraries(test-ntt-p52-integer-asimd ${SVENTT_LINK_LIBRARIES}
                        benchmark::benchmark)
  add_test(NAME test-ntt-p52-integer-asimd
           COMMAND test-ntt-p52-integer-asimd)
endif()
