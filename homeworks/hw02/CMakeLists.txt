cmake_minimum_required(VERSION 3.20)
project(hw02 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCL REQUIRED)

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/kernels.cl)
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/kernels.cl KERNELS_SRC)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/kernels.cl.inc "R\"CLSRC(${KERNELS_SRC})CLSRC\"\n")

add_library(hw02_gpu gpu.cpp)
target_include_directories(hw02_gpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(hw02_gpu PRIVATE OpenCL::OpenCL)

if(NOT TARGET GTest::gtest_main)
  include(FetchContent)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(googletest)
endif()

enable_testing()
add_executable(hw02_tests tests.cpp)
target_link_libraries(hw02_tests PRIVATE hw02_gpu GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(hw02_tests DISCOVERY_TIMEOUT 60)

add_executable(hw02_bench bench.cpp)
target_link_libraries(hw02_bench PRIVATE hw02_gpu)
