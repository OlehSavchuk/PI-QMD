cmake_minimum_required(VERSION 3.18)
project(DynWidthQMD
    VERSION 0.1.0
    DESCRIPTION "Batched CPU/CUDA Relativistic Dynamic-Width Worldline QMD"
    LANGUAGES CXX
)

option(DYNQMD_ENABLE_CUDA "Enable CUDA GPU batched backend (AUTO, ON, OFF)" ON)
option(DYNQMD_BUILD_TESTS "Build unit and physics verification tests" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

include(CheckLanguage)
set(DYNQMD_HAS_CUDA FALSE)
if(DYNQMD_ENABLE_CUDA)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES native)
        endif()
        set(DYNQMD_HAS_CUDA TRUE)
        message(STATUS "DynWidthQMD: CUDA compiler found (${CMAKE_CUDA_COMPILER}), enabling GPU batched backend.")
    else()
        message(STATUS "DynWidthQMD: CUDA compiler not found, building multi-threaded CPU batched backend.")
    endif()
endif()

set(DYNQMD_SOURCES src/cpu_engine.cpp)
if(DYNQMD_HAS_CUDA)
    list(APPEND DYNQMD_SOURCES src/cuda_engine.cu)
endif()

add_library(dynqmd STATIC ${DYNQMD_SOURCES})
target_include_directories(dynqmd PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(dynqmd PUBLIC Threads::Threads)
target_compile_options(dynqmd PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
)
if(DYNQMD_HAS_CUDA)
    target_compile_definitions(dynqmd PUBLIC DYNQMD_USE_CUDA=1)
endif()

add_executable(dynqmd_cli src/main.cpp)
target_link_libraries(dynqmd_cli PRIVATE dynqmd)
target_compile_options(dynqmd_cli PRIVATE -O3 -Wall -Wextra -Wpedantic)

if(DYNQMD_BUILD_TESTS)
    enable_testing()
    add_executable(test_dynqmd tests/test_dynqmd.cpp)
    target_link_libraries(test_dynqmd PRIVATE dynqmd)
    target_compile_options(test_dynqmd PRIVATE -O3 -Wall -Wextra -Wpedantic)
    add_test(NAME DynWidthQMDTestSuite COMMAND test_dynqmd)
endif()
