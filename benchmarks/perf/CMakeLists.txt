# Native performance cases, one subdirectory per domain. Built only with
# -DATV_BUILD_BENCHMARKS=ON; binaries land in <build>/bin. Never registered
# with CTest. Every timed case is registered with ATV_PERF_CASE
# (core/perf.h) and linked into the one atv_perf executable (see the end
# of this file). Two executables stay outside it by design (README.md,
# "Separate executables"): the MPI GAFF engine run_atv_gaff and the allocation
# counter bench_nddo_allocations (it replaces operator new process-wide).

set(_atv_bench_bin ${CMAKE_BINARY_DIR}/bin)

# MPI GAFF (PPPM) timing. Multi-rank by nature.
if(
    ATV_BUILD_MD
    AND ATV_BUILD_POTENTIALS
    AND ATV_BUILD_NEIGHBOR
    AND ATV_USE_MPI
    AND ATV_BUILD_KSPACE
)
    add_executable(run_atv_gaff md/run_atv_gaff.cpp)
    target_link_libraries(run_atv_gaff PRIVATE atomiverse MPI::MPI_CXX)
    set_target_properties(run_atv_gaff PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${_atv_bench_bin})
endif()

# C++ new counts of NDDO derivative primitives and public CPU force calls.
if(ATV_BUILD_SEMIEMPIRICAL)
    add_executable(bench_nddo_allocations semiempirical/nddo_forces/count_allocations.cpp)
    target_link_libraries(bench_nddo_allocations PRIVATE atomiverse)
    set_target_properties(
        bench_nddo_allocations
        PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${_atv_bench_bin}
    )
endif()

# ── atv_perf ────────────────────────────────────────────────────────────────
# atv_perf_cases(SOURCES <file>... [REQUIRES <gate>...]) adds case sources
# when every gate holds. A gate is an ATV_BUILD_<gate> option (MD, KSPACE,
# ...), CUDA (a GPU backend, CUDA or HIP) or FP64 (double storage, work and
# CUDA precision). Case
# objects are linked straight into atv_perf, never through a static library,
# so their static registrars are not dropped by the linker.
function(atv_perf_cases)
    cmake_parse_arguments(ARG "" "" "SOURCES;REQUIRES" ${ARGN})
    get_property(listed GLOBAL PROPERTY ATV_PERF_CASES_LISTED)
    foreach(source IN LISTS ARG_SOURCES)
        if(source IN_LIST listed)
            message(FATAL_ERROR "benchmarks/perf/cases.cmake: ${source} is listed twice")
        endif()
    endforeach()
    set_property(GLOBAL APPEND PROPERTY ATV_PERF_CASES_LISTED ${ARG_SOURCES})
    foreach(gate IN LISTS ARG_REQUIRES)
        if(gate STREQUAL "FP64")
            if(
                NOT ATV_REAL_STORAGE STREQUAL "double"
                OR NOT ATV_REAL_WORK STREQUAL "double"
                OR (ATV_BUILD_GPU AND NOT ATV_CUDA_PREC_MODE STREQUAL "double")
            )
                return()
            endif()
        elseif(gate STREQUAL "CUDA")
            if(NOT ATV_BUILD_GPU)
                return()
            endif()
        elseif(NOT ATV_BUILD_${gate})
            return()
        endif()
    endforeach()
    if("PYTHON" IN_LIST ARG_REQUIRES)
        set(_atv_perf_embed_python ON PARENT_SCOPE)
    endif()
    list(TRANSFORM ARG_SOURCES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")
    atv_mark_hip_sources(${ARG_SOURCES})
    set_property(GLOBAL APPEND PROPERTY ATV_PERF_CASE_SOURCES ${ARG_SOURCES})
endfunction()

if(ATV_BUILD_CUDA)
    set_source_files_properties(vibration/rrho.cpp PROPERTIES LANGUAGE CUDA)
elseif(ATV_BUILD_HIP)
    set_source_files_properties(vibration/rrho.cpp PROPERTIES LANGUAGE HIP)
endif()
include(cases.cmake)

# Build fingerprint: configure-time facts in build_info.cpp; the commit and
# dirty state are refreshed by git_info.cmake on every build (rewritten only
# when they change).
set(ATV_PERF_DOMAINS_JSON "")
foreach(
    domain
    MD
    MC
    MINIMIZER
    VIB
    PATH
    SEMIEMPIRICAL
    CLASS2
    POTENTIALS
    NEIGHBOR
    EVALUATE
    ANALYSIS
    IO
    MOLPY
    KSPACE
    HF
    PW
    GPW
    PYTHON
    CUDA
    HIP
)
    if(ATV_BUILD_${domain})
        string(APPEND ATV_PERF_DOMAINS_JSON "\"${domain}\":true,")
    else()
        string(APPEND ATV_PERF_DOMAINS_JSON "\"${domain}\":false,")
    endif()
endforeach()
string(REGEX REPLACE ",$" "" ATV_PERF_DOMAINS_JSON "${ATV_PERF_DOMAINS_JSON}")
if(ATV_USE_MPI)
    set(ATV_PERF_MPI true)
else()
    set(ATV_PERF_MPI false)
endif()
if(ATV_BUILD_CUDA)
    set(ATV_PERF_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    set(ATV_PERF_CUDA_PREC_MODE "${ATV_CUDA_PREC_MODE}")
    set(ATV_PERF_NVCC "${CMAKE_CUDA_COMPILER_VERSION}")
    set(_atv_perf_device core/device_cuda.cu)
elseif(ATV_BUILD_HIP)
    set(ATV_PERF_CUDA_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}")
    set(ATV_PERF_CUDA_PREC_MODE "${ATV_CUDA_PREC_MODE}")
    set(ATV_PERF_NVCC "")
    set(_atv_perf_device core/device_hip.cu)
    atv_mark_hip_sources(core/device_hip.cu)
else()
    set(ATV_PERF_CUDA_ARCHITECTURES "")
    set(ATV_PERF_CUDA_PREC_MODE "")
    set(ATV_PERF_NVCC "")
    set(_atv_perf_device core/device_none.cpp)
endif()
if(_atv_perf_embed_python)
    find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Embed)
endif()
set(_atv_perf_gen "${CMAKE_CURRENT_BINARY_DIR}/atv_perf")
configure_file(core/build_info.cpp.in "${_atv_perf_gen}/build_info.cpp" @ONLY)
add_custom_target(
    atv_perf_git_info
    COMMAND
        "${CMAKE_COMMAND}" "-DSOURCE_DIR=${PROJECT_SOURCE_DIR}"
        "-DOUTPUT=${_atv_perf_gen}/git_info.cpp" -P
        "${CMAKE_CURRENT_SOURCE_DIR}/core/git_info.cmake"
    BYPRODUCTS "${_atv_perf_gen}/git_info.cpp"
    COMMENT "atv_perf: refresh git sha and dirty state"
    VERBATIM
)

get_property(_atv_perf_cases GLOBAL PROPERTY ATV_PERF_CASE_SOURCES)
add_executable(
    atv_perf
    core/main.cpp
    core/perf.cpp
    core/compare.cpp
    ${_atv_perf_device}
    "${_atv_perf_gen}/build_info.cpp"
    "${_atv_perf_gen}/git_info.cpp"
    ${_atv_perf_cases}
)
add_dependencies(atv_perf atv_perf_git_info)
target_include_directories(atv_perf PRIVATE core)
# nvtx3 is header-only (CUDA toolkit include dir); it needs only dlopen.
target_link_libraries(atv_perf PRIVATE atomiverse nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS})
if(_atv_perf_embed_python)
    target_link_libraries(atv_perf PRIVATE Python::Python)
    add_dependencies(atv_perf _atomiverse)
endif()
if(ATV_BUILD_CUDA)
    target_link_libraries(atv_perf PRIVATE CUDA::nvml) # GPU clock while samples run
endif()
set_target_properties(atv_perf PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
