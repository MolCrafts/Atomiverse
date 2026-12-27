# Native performance cases, one subdirectory per domain. Built only with
# -DATV_BUILD_BENCHMARKS=ON; binaries land in <build>/bin. Never registered
# with CTest. Every timed case is registered with ATV_PERF_CASE
# (harness/perf.h) and linked into the one atv_perf executable (see the end
# of this file). Four executables stay outside it by design (README.md,
# "Separate executables"): the PW/GPW accuracy participant atv_periodic_dft,
# the MPI GAFF harnesses run_atv_gaff and fd_check, and the allocation
# counter bench_nddo_allocations (it replaces operator new process-wide).

set(_atv_bench_bin ${CMAKE_BINARY_DIR}/bin)

# Public C++ participant for the PW/QE and GPW/CP2K accuracy campaigns
# (benchmarks/pw, benchmarks/gpw drive it); not a performance case.
if(ATV_BUILD_PW)
    if(ATV_BUILD_CUDA)
        set_source_files_properties(periodic/periodic_dft.cpp PROPERTIES LANGUAGE CUDA)
    endif()
    add_executable(atv_periodic_dft periodic/periodic_dft.cpp)
    target_link_libraries(atv_periodic_dft PRIVATE atomiverse)
    set_target_properties(atv_periodic_dft PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${_atv_bench_bin})
    if(ATV_BUILD_CUDA)
        set_target_properties(atv_periodic_dft PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    endif()
endif()

# MPI GAFF (PPPM) timing and finite-difference force check; driven by
# compare/gaff-liquid and compare/gaff-peo-lammps. Multi-rank by nature.
if(ATV_BUILD_MD AND ATV_BUILD_POTENTIALS AND ATV_BUILD_NEIGHBOR
   AND ATV_USE_MPI AND ATV_BUILD_KSPACE)
    foreach(_mpi_harness run_atv_gaff fd_check)
        add_executable(${_mpi_harness} md/${_mpi_harness}.cpp)
        target_link_libraries(${_mpi_harness} PRIVATE atomiverse MPI::MPI_CXX)
        set_target_properties(${_mpi_harness} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${_atv_bench_bin})
    endforeach()
endif()

# C++ new counts of NDDO derivative primitives and public CPU force calls.
if(ATV_BUILD_SEMIEMPIRICAL)
    add_executable(bench_nddo_allocations
                   semiempirical/nddo_forces/count_allocations.cpp)
    target_link_libraries(bench_nddo_allocations PRIVATE atomiverse)
    set_target_properties(bench_nddo_allocations PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${_atv_bench_bin})
endif()

# ── atv_perf ────────────────────────────────────────────────────────────────
# atv_perf_cases(SOURCES <file>... [REQUIRES <gate>...]) adds case sources
# when every gate holds. A gate is an ATV_BUILD_<gate> option (CUDA, MD,
# KSPACE, ...) or FP64 (double storage, work and CUDA precision). Case
# objects are linked straight into atv_perf, never through a static library,
# so their static registrars are not dropped by the linker.
function(atv_perf_cases)
    cmake_parse_arguments(ARG "" "" "SOURCES;REQUIRES" ${ARGN})
    foreach(gate IN LISTS ARG_REQUIRES)
        if(gate STREQUAL "FP64")
            if(NOT ATV_REAL_STORAGE STREQUAL "double"
               OR NOT ATV_REAL_WORK STREQUAL "double"
               OR (ATV_BUILD_CUDA AND NOT ATV_CUDA_PREC_MODE STREQUAL "double"))
                return()
            endif()
        elseif(NOT ATV_BUILD_${gate})
            return()
        endif()
    endforeach()
    list(TRANSFORM ARG_SOURCES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")
    set_property(GLOBAL APPEND PROPERTY ATV_PERF_CASE_SOURCES ${ARG_SOURCES})
endfunction()

# md
atv_perf_cases(SOURCES md/lj_cpu.cpp md/radial_cpu.cpp md/qeq_cpu.cpp md/charmm_cpu.cpp
               REQUIRES MD POTENTIALS NEIGHBOR EVALUATE)
atv_perf_cases(SOURCES md/lincs_cpu.cpp
               REQUIRES MD POTENTIALS NEIGHBOR FP64)
atv_perf_cases(SOURCES md/lj_pme_cpu.cpp
               REQUIRES MD POTENTIALS NEIGHBOR KSPACE FP64)
atv_perf_cases(SOURCES md/virtual_sites_cpu.cpp
               REQUIRES MD POTENTIALS NEIGHBOR FP64)
atv_perf_cases(SOURCES md/gear_cpu.cpp
               REQUIRES MD POTENTIALS NEIGHBOR FP64)
atv_perf_cases(SOURCES md/sw_cpu.cpp REQUIRES POTENTIALS NEIGHBOR EVALUATE MOLPY)
atv_perf_cases(SOURCES md/gb_obc2_cpu.cpp
               REQUIRES POTENTIALS NEIGHBOR EVALUATE)
atv_perf_cases(SOURCES md/ewald_2d.cpp REQUIRES POTENTIALS NEIGHBOR EVALUATE)
atv_perf_cases(SOURCES md/nacl_ewald.cpp
               REQUIRES MD POTENTIALS NEIGHBOR EVALUATE)
atv_perf_cases(SOURCES md/lj_cuda.cu md/radial_cuda.cu md/qeq_cuda.cu md/charmm_cuda.cu
               REQUIRES CUDA MD POTENTIALS NEIGHBOR EVALUATE)
atv_perf_cases(SOURCES md/lincs_cuda.cu
               REQUIRES CUDA MD POTENTIALS NEIGHBOR FP64)
atv_perf_cases(SOURCES md/lj_pme_cuda.cu
               REQUIRES CUDA MD POTENTIALS NEIGHBOR KSPACE FP64)
atv_perf_cases(SOURCES md/gear_cuda.cu
               REQUIRES CUDA MD POTENTIALS NEIGHBOR FP64)
atv_perf_cases(SOURCES md/multi_gpu.cu md/multi_gpu_md.cu
               REQUIRES CUDA MD POTENTIALS NEIGHBOR EVALUATE)
atv_perf_cases(SOURCES md/gaff.cu
               REQUIRES CUDA MD POTENTIALS NEIGHBOR KSPACE EVALUATE)
atv_perf_cases(SOURCES md/residency.cu
               REQUIRES CUDA MD KSPACE EVALUATE MINIMIZER)
# path
atv_perf_cases(SOURCES path/replica_cpu.cpp REQUIRES PATH POTENTIALS)
atv_perf_cases(SOURCES path/replica_cuda.cu REQUIRES CUDA PATH POTENTIALS)
# minimize
atv_perf_cases(SOURCES minimize/distance_cuda.cu
               REQUIRES CUDA MINIMIZER POTENTIALS NEIGHBOR EVALUATE FP64)
atv_perf_cases(SOURCES minimize/internal_coordinates_cpu.cpp
               REQUIRES MINIMIZER POTENTIALS NEIGHBOR EVALUATE)
atv_perf_cases(SOURCES minimize/internal_coordinates_cuda.cu
               REQUIRES CUDA MINIMIZER POTENTIALS NEIGHBOR EVALUATE FP64)
atv_perf_cases(SOURCES minimize/minimize_cpu.cpp
               REQUIRES MINIMIZER POTENTIALS NEIGHBOR EVALUATE)
atv_perf_cases(SOURCES minimize/cell_cuda.cu
               REQUIRES CUDA MINIMIZER POTENTIALS NEIGHBOR EVALUATE FP64)
# vibration
atv_perf_cases(SOURCES vibration/hessian_cpu.cpp REQUIRES VIB POTENTIALS FP64)
if(ATV_BUILD_CUDA)
    set_source_files_properties(vibration/rrho.cpp PROPERTIES LANGUAGE CUDA)
endif()
atv_perf_cases(SOURCES vibration/rrho.cpp REQUIRES VIB POTENTIALS FP64)
# scf
atv_perf_cases(SOURCES scf/hf_cpu.cpp REQUIRES HF)
atv_perf_cases(SOURCES scf/ts_cpu.cpp REQUIRES HF)
atv_perf_cases(SOURCES scf/ts_cuda.cu REQUIRES CUDA HF)
atv_perf_cases(SOURCES observe/hirshfeld_cpu.cpp REQUIRES HF)
atv_perf_cases(SOURCES scf/xdm_cpu.cpp REQUIRES HF FP64)
atv_perf_cases(SOURCES scf/d4_cpu.cpp REQUIRES HF)
atv_perf_cases(SOURCES scf/cam_cpu.cpp REQUIRES HF)
atv_perf_cases(SOURCES scf/cam_cuda.cu REQUIRES CUDA HF)
atv_perf_cases(SOURCES scf/mp2_cpu.cpp REQUIRES HF)
atv_perf_cases(SOURCES scf/rpa_cpu.cpp REQUIRES HF)
atv_perf_cases(SOURCES scf/rpa_cuda.cu REQUIRES CUDA HF)
atv_perf_cases(SOURCES scf/uhf_tda_cpu.cpp REQUIRES HF)
atv_perf_cases(SOURCES scf/selected_ci_cpu.cpp REQUIRES HF)
atv_perf_cases(SOURCES scf/ip_adc_cpu.cpp REQUIRES HF)
atv_perf_cases(SOURCES scf/mp2.cu REQUIRES CUDA HF)
atv_perf_cases(SOURCES scf/ccsd.cu REQUIRES CUDA HF)
atv_perf_cases(SOURCES scf/ump2.cu REQUIRES CUDA HF)
atv_perf_cases(SOURCES scf/uhf_tda.cu REQUIRES CUDA HF)
# pw
atv_perf_cases(SOURCES pw/pw_cpu.cpp REQUIRES PW)
atv_perf_cases(SOURCES pw/pw.cu REQUIRES CUDA PW)
# semiempirical
atv_perf_cases(SOURCES semiempirical/gfn1_cpu.cpp REQUIRES SEMIEMPIRICAL EVALUATE FP64)
atv_perf_cases(SOURCES semiempirical/gfn1_cuda.cu REQUIRES CUDA SEMIEMPIRICAL EVALUATE FP64)
atv_perf_cases(SOURCES semiempirical/dftb0_cpu.cpp REQUIRES SEMIEMPIRICAL)
atv_perf_cases(SOURCES semiempirical/dftb0.cu REQUIRES CUDA SEMIEMPIRICAL EVALUATE FP64)
atv_perf_cases(SOURCES semiempirical/gfn0_cpu.cpp REQUIRES SEMIEMPIRICAL EVALUATE FP64)
atv_perf_cases(SOURCES semiempirical/ipea_cpu.cpp REQUIRES SEMIEMPIRICAL EVALUATE FP64)
atv_perf_cases(SOURCES semiempirical/gfn0_cuda.cu REQUIRES CUDA SEMIEMPIRICAL EVALUATE FP64)
atv_perf_cases(SOURCES semiempirical/gasteiger.cu REQUIRES CUDA SEMIEMPIRICAL EVALUATE FP64)
atv_perf_cases(SOURCES semiempirical/nddo_forces_cpu.cpp
                       semiempirical/nddo_energy_cpu.cpp
               REQUIRES SEMIEMPIRICAL)
atv_perf_cases(SOURCES semiempirical/nddo_forces.cu
                       semiempirical/nddo_energy.cu
               REQUIRES CUDA SEMIEMPIRICAL EVALUATE FP64)

# Build fingerprint: configure-time facts in build_info.cpp; the commit and
# dirty state are refreshed by git_info.cmake on every build (rewritten only
# when they change).
set(ATV_PERF_DOMAINS_JSON "")
foreach(domain MD MC MINIMIZER VIB PATH SEMIEMPIRICAL CLASS2 POTENTIALS
        NEIGHBOR EVALUATE ANALYSIS IO MOLPY KSPACE HF PW GPW PYTHON CUDA HIP)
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
    set(_atv_perf_device harness/device_cuda.cu)
else()
    set(ATV_PERF_CUDA_ARCHITECTURES "")
    set(ATV_PERF_CUDA_PREC_MODE "")
    set(ATV_PERF_NVCC "")
    set(_atv_perf_device harness/device_none.cpp)
endif()
set(_atv_perf_gen "${CMAKE_CURRENT_BINARY_DIR}/atv_perf")
configure_file(harness/build_info.cpp.in "${_atv_perf_gen}/build_info.cpp" @ONLY)
add_custom_target(atv_perf_git_info
    COMMAND "${CMAKE_COMMAND}" "-DSOURCE_DIR=${PROJECT_SOURCE_DIR}"
            "-DOUTPUT=${_atv_perf_gen}/git_info.cpp"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/harness/git_info.cmake"
    BYPRODUCTS "${_atv_perf_gen}/git_info.cpp"
    COMMENT "atv_perf: refresh git sha and dirty state"
    VERBATIM)

get_property(_atv_perf_cases GLOBAL PROPERTY ATV_PERF_CASE_SOURCES)
add_executable(atv_perf harness/main.cpp harness/perf.cpp ${_atv_perf_device}
               "${_atv_perf_gen}/build_info.cpp" "${_atv_perf_gen}/git_info.cpp"
               ${_atv_perf_cases})
add_dependencies(atv_perf atv_perf_git_info)
target_include_directories(atv_perf PRIVATE harness)
# nvtx3 is header-only (CUDA toolkit include dir); it needs only dlopen.
target_link_libraries(atv_perf PRIVATE atomiverse ${CMAKE_DL_LIBS})
set_target_properties(atv_perf PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
