cmake_minimum_required(VERSION 3.20)
project(blis_libfork_bench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_compile_options(-O3 -march=native -fopenmp -fpermissive)
add_link_options(-fopenmp)

# Paths: set via -D on cmake command line or defaults for git submodule layout
set(BLIS_DIR    "${CMAKE_SOURCE_DIR}/../blis"    CACHE PATH "BLIS source root")
set(LIBFORK_DIR "${CMAKE_SOURCE_DIR}/../libfork" CACHE PATH "libfork source root")

set(BLIS_INC     ${BLIS_DIR}/include/haswell)
set(BLIS_LIB     ${BLIS_DIR}/lib/haswell)
set(LIBFORK_INC  ${LIBFORK_DIR}/include)
set(COMMON_INC   ${CMAKE_SOURCE_DIR})

# Single-point GEMM benchmark (independent process per cell)
add_executable(bench_gemm_point bench_gemm_point.cpp)
target_include_directories(bench_gemm_point PRIVATE ${BLIS_INC} ${COMMON_INC})
target_link_directories(bench_gemm_point PRIVATE ${BLIS_LIB})
target_link_libraries(bench_gemm_point PRIVATE ${BLIS_LIB}/libblis.a pthread dl)
