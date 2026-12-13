cmake_minimum_required(VERSION 4.2)

project(Happa LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)
find_package(Threads REQUIRED)

FetchContent_Declare(
        googlebenchmark
        GIT_REPOSITORY https://github.com/google/benchmark.git
        GIT_TAG v1.8.3
)

set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(googlebenchmark)

add_library(happa INTERFACE)

target_include_directories(happa INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(happa INTERFACE Threads::Threads)

add_executable(Happa_Test
        test/test.cpp
        test/test_vector.hpp
)

target_include_directories(Happa_Test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(Happa_Test PRIVATE happa)

add_executable(Happa_Benchmark
        benchmark/benchmark_matrix.cpp
)

target_include_directories(Happa_Benchmark PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(Happa_Benchmark PRIVATE
        happa
        benchmark::benchmark
        benchmark::benchmark_main
)

add_executable(happa_vector_bench
        benchmark/benchmark_vector.cpp
)

target_link_libraries(happa_vector_bench PRIVATE
        happa
        benchmark::benchmark
        benchmark::benchmark_main
)

add_executable(Happa_Numerics_Benchmark
        benchmark/benchmark_numerics.cpp
)

target_link_libraries(Happa_Numerics_Benchmark PRIVATE
        happa
        benchmark::benchmark
        benchmark::benchmark_main
)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    foreach(target IN ITEMS Happa_Benchmark happa_vector_bench Happa_Numerics_Benchmark)
        target_compile_options(${target} PRIVATE -O3)
        target_compile_features(${target} PRIVATE cxx_std_26)
    endforeach()
endif()
