# Native performance harnesses, one subdirectory per domain. Built only with
# -DATV_BUILD_BENCHMARKS=ON; binaries land in <build>/bin. Never registered
# with CTest. Cases registered with ATV_PERF_CASE (harness/perf.h) link into
# the one atv_perf executable (see the end of this file); the remaining
# standalone harnesses use atv_add_bench until they migrate.

find_package(OpenMP)

# atv_add_bench(<name> <source> [MPI] [OPENMP] [SEPARABLE])
function(atv_add_bench name src)
    cmake_parse_arguments(ARG "MPI;OPENMP;SEPARABLE" "" "" ${ARGN})
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE atomiverse)
    set_target_properties(${name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    if(ARG_SEPARABLE)
        set_target_properties(${name} PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    endif()
    if(ARG_MPI)
        target_link_libraries(${name} PRIVATE MPI::MPI_CXX)
    endif()
    if(ARG_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(${name} PRIVATE OpenMP::OpenMP_CXX)
        target_compile_definitions(${name} PRIVATE ATV_BENCH_HAS_OPENMP)
    endif()
endfunction()

# Public C++ participant for the PW/QE and GPW/CP2K accuracy campaigns.
if(ATV_BUILD_PW)
    if(ATV_BUILD_CUDA)
        set_source_files_properties(periodic/periodic_dft.cpp PROPERTIES LANGUAGE CUDA)
        atv_add_bench(atv_periodic_dft periodic/periodic_dft.cpp SEPARABLE)
    else()
        atv_add_bench(atv_periodic_dft periodic/periodic_dft.cpp)
    endif()
endif()

# ── md ──────────────────────────────────────────────────────────────────────
if(ATV_BUILD_MD AND ATV_BUILD_POTENTIALS AND ATV_BUILD_NEIGHBOR)
    # CPU LJ/EAM/SW MD; compare/lj-lammps/compare.py checks it against LAMMPS.
    atv_add_bench(bench_lj_cpu md/bench_lj_cpu.cpp)
    # 512-ion molten NaCl (Born + CoulLong + direct Ewald, GearPC + Gauss):
    # ms/step per component; compare/nacl-ewald-lammps sets it beside LAMMPS.
    atv_add_bench(bench_nacl_ewald md/bench_nacl_ewald.cpp)
    if(ATV_USE_MPI AND ATV_BUILD_KSPACE)
        # MPI GAFF (PPPM/PME) timing and finite-difference force check;
        # driven by compare/gaff-liquid and compare/gaff-peo-lammps.
        atv_add_bench(run_atv_gaff md/run_atv_gaff.cpp MPI)
        atv_add_bench(fd_check md/fd_check.cpp MPI)
    endif()
    if(ATV_BUILD_CUDA)
        # OpenMM cluster/tile LJ engine: bench_nonbonded_style [N] [steps] [warmup]
        atv_add_bench(bench_nonbonded_style md/bench_nonbonded_style.cu)
        atv_add_bench(bench_multi_gpu_force md/bench_multi_gpu_force.cu)
        atv_add_bench(bench_multi_gpu_md md/bench_multi_gpu_md.cu)
        if(ATV_BUILD_KSPACE AND ATV_BUILD_EVALUATE)
            atv_add_bench(bench_gaff md/bench_gaff.cu)
        endif()
    endif()
endif()

# ── minimize ────────────────────────────────────────────────────────────────
if(ATV_BUILD_MINIMIZER AND ATV_BUILD_POTENTIALS AND ATV_BUILD_NEIGHBOR)
    # CPU minimizer overhead + force-call counts (Rosenbrock / LJ fcc).
    atv_add_bench(bench_minimize_cpu minimize/bench_minimize_cpu.cpp)
endif()

# ── scf ─────────────────────────────────────────────────────────────────────
if(ATV_BUILD_HF)
    # CPU HF diagnostic with J/K phase logs (profile_hf_cpu.py drives it).
    atv_add_bench(bench_hf_cpu scf/bench_hf_cpu.cpp)
    if(ATV_BUILD_CUDA)
        atv_add_bench(bench_mp2_cpu_vs_cuda scf/bench_mp2_cpu_vs_cuda.cu
                      SEPARABLE OPENMP)
    endif()
endif()

# ── pw ──────────────────────────────────────────────────────────────────────
# CPU vs CUDA plane-wave wall over Si supercells.
# Run: bench_pw_large_cell <upf> <n_rep> <cpu|cuda|both> [ecut_ry] [k_mesh]
if(ATV_BUILD_PW AND ATV_BUILD_CUDA)
    atv_add_bench(bench_pw_large_cell pw/bench_pw_large_cell.cu SEPARABLE OPENMP)
endif()

# ── semiempirical ───────────────────────────────────────────────────────────
if(ATV_BUILD_SEMIEMPIRICAL)
    atv_add_bench(bench_nddo_allocations
                  semiempirical/nddo_forces/count_allocations.cpp)
    if(ATV_BUILD_CUDA AND ATV_BUILD_EVALUATE)
        atv_add_bench(bench_nddo_energy semiempirical/nddo_energy/run.cu)
    endif()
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

atv_perf_cases(SOURCES md/residency.cu
               REQUIRES CUDA MD KSPACE EVALUATE MINIMIZER)
atv_perf_cases(SOURCES semiempirical/nddo_forces_cpu.cpp
               REQUIRES SEMIEMPIRICAL)
atv_perf_cases(SOURCES semiempirical/nddo_forces.cu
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
