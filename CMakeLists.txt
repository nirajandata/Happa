cmake_minimum_required(VERSION 4.2)

project(Happa LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Threads REQUIRED)

option(HAPPA_BUILD_TESTS "Build Happa tests" ON)
option(HAPPA_BUILD_BENCHMARKS "Build Happa benchmarks" ON)
option(HAPPA_BUILD_EXAMPLES "Build Happa header compatibility examples" OFF)

add_library(happa INTERFACE)
add_library(Happa::Happa ALIAS happa)
set_target_properties(happa PROPERTIES EXPORT_NAME Happa)
target_compile_features(happa INTERFACE cxx_std_26)

target_include_directories(happa INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(happa INTERFACE Threads::Threads)

if(HAPPA_BUILD_TESTS)
    add_executable(Happa_Test test/test.cpp test/test_vector.hpp)
    target_link_libraries(Happa_Test PRIVATE happa)
endif()

if(HAPPA_BUILD_BENCHMARKS)
    include(FetchContent)
    FetchContent_Declare(
            googlebenchmark
            GIT_REPOSITORY https://github.com/google/benchmark.git
            GIT_TAG v1.8.3
    )
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googlebenchmark)

    add_executable(Happa_Benchmark benchmark/benchmark_matrix.cpp)
    add_executable(happa_vector_bench benchmark/benchmark_vector.cpp)
    add_executable(Happa_Numerics_Benchmark benchmark/benchmark_numerics.cpp)
    add_executable(Happa_Signal_Benchmark benchmark/benchmark_signal.cpp)
    add_executable(Happa_Ode_Benchmark benchmark/benchmark_ode.cpp)
    add_executable(Happa_Optimization_Benchmark benchmark/benchmark_optimization.cpp)
    add_executable(Happa_Statistics_Benchmark benchmark/benchmark_statistics.cpp)
    foreach(target IN ITEMS
            Happa_Benchmark
            happa_vector_bench
            Happa_Numerics_Benchmark
            Happa_Signal_Benchmark
            Happa_Ode_Benchmark
            Happa_Optimization_Benchmark
            Happa_Statistics_Benchmark)
        target_link_libraries(${target} PRIVATE happa benchmark::benchmark benchmark::benchmark_main)
    endforeach()

    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        foreach(target IN ITEMS
                Happa_Benchmark
                happa_vector_bench
                Happa_Numerics_Benchmark
                Happa_Signal_Benchmark
                Happa_Ode_Benchmark
                Happa_Optimization_Benchmark
                Happa_Statistics_Benchmark)
            target_compile_options(${target} PRIVATE -O3)
        endforeach()
    endif()
endif()

install(TARGETS happa EXPORT HappaTargets)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(EXPORT HappaTargets
        FILE HappaTargets.cmake
        NAMESPACE Happa::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Happa)

configure_package_config_file(
        cmake/HappaConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/HappaConfig.cmake"
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Happa)

write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/HappaConfigVersion.cmake"
        VERSION 1.0.0
        COMPATIBILITY SameMajorVersion)

install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/HappaConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/HappaConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Happa)
