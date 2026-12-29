if(NOT BUILD_TESTING)
  return()
endif()

find_package(GTest REQUIRED)

include_directories(../../include .)

add_executable(test-magic-series-kinnaes test-magic-series-kinnaes.cpp)
target_compile_options(test-magic-series-kinnaes PRIVATE -fopenmp)
target_link_libraries(test-magic-series-kinnaes GTest::gtest_main -fopenmp)
gtest_discover_tests(test-magic-series-kinnaes)
