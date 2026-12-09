cmake_minimum_required(VERSION 3.18)
project(PI_QMD
    VERSION 0.1.0
    DESCRIPTION "Batched CPU/CUDA Relativistic Dynamic-Width Worldline QMD"
    LANGUAGES CXX
)

option(PIQMD_ENABLE_CUDA "Enable CUDA GPU batched backend (AUTO, ON, OFF)" ON)
option(PIQMD_BUILD_TESTS "Build unit and physics verification tests" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

include(CheckLanguage)
set(PIQMD_HAS_CUDA FALSE)
if(PIQMD_ENABLE_CUDA)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES native)
        endif()
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(PIQMD_HAS_CUDA TRUE)
        message(STATUS "PI-QMD: CUDA compiler found (${CMAKE_CUDA_COMPILER}), enabling GPU batched backend.")
    else()
        message(STATUS "PI-QMD: CUDA compiler not found, building multi-threaded CPU batched backend.")
    endif()
endif()

set(PIQMD_SOURCES src/cpu_engine.cpp)
if(PIQMD_HAS_CUDA)
    list(APPEND PIQMD_SOURCES src/cuda_engine.cu)
endif()

add_library(piqmd STATIC ${PIQMD_SOURCES})
target_include_directories(piqmd PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(piqmd PUBLIC Threads::Threads)
target_compile_options(piqmd PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
)
if(PIQMD_HAS_CUDA)
    target_compile_definitions(piqmd PUBLIC PIQMD_USE_CUDA=1)
endif()

add_executable(pi-qmd src/main.cpp)
target_link_libraries(pi-qmd PRIVATE piqmd)
target_compile_options(pi-qmd PRIVATE -O3 -Wall -Wextra -Wpedantic)

if(PIQMD_BUILD_TESTS)
    enable_testing()
    add_executable(test_piqmd tests/test_piqmd.cpp)
    target_link_libraries(test_piqmd PRIVATE piqmd)
    target_compile_options(test_piqmd PRIVATE -O3 -Wall -Wextra -Wpedantic)
    add_test(NAME PIQMDTestSuite COMMAND test_piqmd)
endif()
