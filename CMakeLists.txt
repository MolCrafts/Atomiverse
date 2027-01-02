cmake_minimum_required(VERSION 3.25)

# Single source of truth for the release version. python/pyproject.toml and
# python/src/atomiverse/__init__.py must match it; the Python native-install
# CLI additionally requires the git tag to be v${VERSION}.
project(Atomiverse VERSION 0.1.0 LANGUAGES CXX)

# Default to an optimized build. An empty CMAKE_BUILD_TYPE compiles at
# -O0, which makes the ERI / SCF / PW hot paths 10-30x slower — easy to
# ship by accident since -march=native alone carries no -O level.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(
        CACHE CMAKE_BUILD_TYPE
        PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel
    )
endif()

# xtensor 0.27.1 needs C++20: it uses `requires` clauses and passes
# cxx_std_20 on to every target that links it.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(ATV_BUILD_CUDA "Build CUDA backend (requires CUDA toolkit)" OFF)
option(ATV_BUILD_HIP "Build GPU backend for AMD (requires ROCm)" OFF)
if(ATV_BUILD_CUDA AND ATV_BUILD_HIP)
    message(FATAL_ERROR "ATV_BUILD_CUDA and ATV_BUILD_HIP are mutually exclusive")
endif()
if(ATV_BUILD_HIP)
    enable_language(HIP)
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    set(ATV_BUILD_GPU ON)
elseif(ATV_BUILD_CUDA)
    set(ATV_BUILD_GPU ON)
endif()
option(
    ATV_BUILD_KOKKOS
    "Build the Kokkos Serial CPU-execution-space LJ foothold (does not vendor Kokkos)"
    OFF
)
if(ATV_BUILD_CUDA)
    # Before enable_language(CUDA): compiler detection caches the nvcc default
    # (sm_75), and code for the wrong architecture is compiled by the driver at
    # the first kernel launch, which takes over 10 s.
    include(cmake/AtvCudaArchitectures.cmake)
    enable_language(CUDA)
    # CUDA sources that include xtensor (through cpu/frame/frame.h) need C++20 too:
    # nvcc cannot parse GCC 13's `<concepts>` at -std=c++17.
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

# CUDA precision mode (cuda/frame/types.cuh): one knob, one type per
# physical role. mixed: FP32 force math and coordinates
# plus an FP32 coordinate correction, FP64 integration and reductions,
# 64-bit fixed-point force accumulation.
set(ATV_CUDA_PREC_MODE "double" CACHE STRING "CUDA precision mode: double | mixed | single")
set_property(CACHE ATV_CUDA_PREC_MODE PROPERTY STRINGS double mixed single)
string(TOLOWER "${ATV_CUDA_PREC_MODE}" _atv_cuda_prec_mode)
if(_atv_cuda_prec_mode STREQUAL "double")
    set(ATV_CUDA_PRECISION_DEFINE "ATV_CUDA_PRECISION_DOUBLE")
elseif(_atv_cuda_prec_mode STREQUAL "mixed")
    set(ATV_CUDA_PRECISION_DEFINE "ATV_CUDA_PRECISION_MIXED")
elseif(_atv_cuda_prec_mode STREQUAL "single")
    set(ATV_CUDA_PRECISION_DEFINE "ATV_CUDA_PRECISION_SINGLE")
else()
    message(
        FATAL_ERROR
        "ATV_CUDA_PREC_MODE must be double|mixed|single (got '${ATV_CUDA_PREC_MODE}')"
    )
endif()
message(STATUS "CUDA precision mode=${_atv_cuda_prec_mode}")

# CPU/shared numerical precision (include/atomiverse/core/precision.h).
# Storage and kernel-work reals may be float independently; accumulators
# are always double.
set(ATV_REAL_STORAGE "double" CACHE STRING "Per-atom storage real precision (float or double)")
set_property(CACHE ATV_REAL_STORAGE PROPERTY STRINGS float double)

set(ATV_REAL_WORK "double" CACHE STRING "Transient kernel-work real precision (float or double)")
set_property(CACHE ATV_REAL_WORK PROPERTY STRINGS float double)

# bigbig: 64-bit atom IDs. smallbig: 32-bit IDs, the on-disk tag width of
# molpy, to save memory.
set(ATV_ID_SIZE
    "bigbig"
    CACHE STRING
    "Global-ID integer width: bigbig (64-bit IDs, default) or smallbig (32-bit IDs)"
)
set_property(CACHE ATV_ID_SIZE PROPERTY STRINGS smallbig bigbig)

# Byte budget of a driver's shared asynchronous capture buffer: every
# frame captured for an asynchronous recorder or online-analysis
# observer and not yet consumed lives in it, allocated once when a run
# starts. A full buffer makes the run wait, never drops a step. A
# driver's `set_capture_buffer_bytes` (Python `capture_buffer_bytes=`)
# overrides it at run time.
set(ATV_CAPTURE_BUFFER_BYTES
    "268435456"
    CACHE STRING
    "Default asynchronous capture buffer budget per driver [bytes] (256 MiB)"
)
if(NOT ATV_CAPTURE_BUFFER_BYTES MATCHES "^[1-9][0-9]*$")
    message(
        FATAL_ERROR
        "ATV_CAPTURE_BUFFER_BYTES must be a positive integer byte count "
        "(got '${ATV_CAPTURE_BUFFER_BYTES}')"
    )
endif()

option(ATV_BUILD_HF "Build RHF electronic structure code" OFF)
option(ATV_BUILD_PW "Build plane-wave DFT module (requires FFTW3)" OFF)
option(ATV_BUILD_GPW "Build GPW DFT module (Gaussian + uniform-grid Hartree/XC + GTH PP)" OFF)
option(
    ATV_BUILD_KSPACE
    "Build Particle-Mesh Ewald (PME) electrostatics (CPU: FFTW3, CUDA: cuFFT)"
    OFF
)
option(ATV_BUILD_XC_ORACLE "Build the libxc comparison of the XC functionals (tests only)" OFF)
# The local MolCrafts/molpy checkout (sibling ../molpy); CI checks it out at
# MOLPY_COMMIT from .github/ci.toml.
set(_atv_molpy_default "${CMAKE_SOURCE_DIR}/../molpy")
if(DEFINED ENV{ATV_MOLPY_PATH})
    set(_atv_molpy_default "$ENV{ATV_MOLPY_PATH}")
endif()
set(ATV_MOLPY_PATH
    "${_atv_molpy_default}"
    CACHE PATH
    "Path to the MolCrafts/molpy repository containing molcxx/ and molpy/"
)
option(ATV_BUILD_PYTHON "Build Python bindings (nanobind)" OFF)
# The nanobind module is a shared object that links the static atomiverse
# and the fetched archives (spdlog, ...), so everything must be PIC. Set
# before FetchContent so that the fetched targets inherit it.
if(ATV_BUILD_PYTHON)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()
option(ATV_BUILD_TESTS "Build tests" OFF)
option(ATV_BUILD_BENCHMARKS "Build benchmarks" OFF)
option(ATV_BUILD_EXAMPLES "Build examples" OFF)
option(ATV_BUILD_LAUNCHER "Embed MPI Python hosting in the atomiverse CLI (rank-0 CPython)" OFF)

# Product-module gates (MD/MC/… + ANALYSIS/IO/MOLPY DAG).
# Must run after ATV_BUILD_KSPACE / HF / GPW / PYTHON are declared.
include("${CMAKE_SOURCE_DIR}/cmake/AtvProductModules.cmake")

# molpy CXX only when the DAG left MOLPY on.
if(ATV_BUILD_MOLPY)
    if(NOT EXISTS "${ATV_MOLPY_PATH}/molcxx/Cargo.toml")
        message(
            FATAL_ERROR
            "molpy source not found at ATV_MOLPY_PATH='${ATV_MOLPY_PATH}'. "
            "Set ATV_MOLPY_PATH to the local MolCrafts/molpy checkout."
        )
    endif()
    message(STATUS "molpy source: ${ATV_MOLPY_PATH} (local checkout)")
else()
    message(STATUS "molpy CXX: OFF (no Rust link; pure engine build)")
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake/deps")

# ── Dependencies ──
# Archives of one commit: a clone would fetch the whole history into every build tree.

include(FetchContent)
FetchContent_Declare(
    xtl
    URL
        https://github.com/xtensor-stack/xtl/archive/c52350e283b98e5d69dbc50726925a1f8e16c57c.tar.gz # 0.8.2
    URL_HASH SHA256=dc659dacad0edcd263d994027b0e397768d6f951a65991b4357f4dd11414648d
    SYSTEM
)
FetchContent_Declare(
    xtensor
    URL
        https://github.com/xtensor-stack/xtensor/archive/f115228a7fc277b9be1bef34572831f8fd53ac73.tar.gz # 0.27.1
    URL_HASH SHA256=fad3c8e944bb6e1f1909c291aeb6f7bd3859055e2783bca9acd50c3b74d40880
    SYSTEM
)
FetchContent_Declare(
    xtensor-blas
    URL
        https://github.com/xtensor-stack/xtensor-blas/archive/836a8047413eb64ce8e034ab6ab7ce1608562bfc.tar.gz # 0.23.0
    URL_HASH SHA256=316ed75e7424607ff4d8d6f62f81eb1aaa4dddf17e21c69177444c5da32a3069
    SYSTEM
)
FetchContent_Declare(
    spdlog
    URL
        https://github.com/gabime/spdlog/archive/79524ddd08a4ec981b7fea76afd08ee05f83755d.tar.gz # v1.17.0
    URL_HASH SHA256=c6dee844e35a54cc80e3ab76aae2310763e0b49c7397549dfa4d4657d9737138
    SYSTEM
)
FetchContent_Declare(
    xsimd
    URL
        https://github.com/xtensor-stack/xsimd/archive/e88a72831858123924f7118f345dfe5d70d95991.tar.gz # 14.3.0
    URL_HASH SHA256=9b9f6d92f4502d7d60861282deee7b5d3e2ea84ed29aceaa02d7e25f1c01de89
    SYSTEM
)
set(SPDLOG_INSTALL ON CACHE BOOL "Install public C++ dependency" FORCE)
FetchContent_MakeAvailable(
    xtl
    xtensor
    xtensor-blas
    spdlog
    xsimd
)

# Apple Clang 21 needs fmt's runtime formatting path. Configure the
# dependency target instead of rewriting its headers on every configure.
if(APPLE AND CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    target_compile_definitions(spdlog PRIVATE FMT_USE_CONSTEVAL=0)
endif()

# ── Library ──

include(cmake/AtvWarnings.cmake)

# ── OpenMP ──
# Apple Clang doesn't ship OpenMP; use Homebrew libomp if available.
if(APPLE AND NOT OpenMP_CXX_FOUND)
    find_library(LIBOMP_LIB omp PATHS /opt/homebrew/opt/libomp/lib NO_DEFAULT_PATH)
    if(LIBOMP_LIB)
        set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp" CACHE STRING "" FORCE)
        set(OpenMP_CXX_LIB_NAMES "omp" CACHE STRING "" FORCE)
        set(OpenMP_omp_LIBRARY "${LIBOMP_LIB}" CACHE STRING "" FORCE)
        include_directories(/opt/homebrew/opt/libomp/include)
    endif()
endif()
if(ATV_BUILD_HF)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
else()
    find_package(OpenMP)
endif()

# ── MPI (optional) ──
option(ATV_USE_MPI "Enable optional MPI support (MD decomposition and HF J/K)" OFF)
if(ATV_USE_MPI)
    find_package(MPI QUIET)
endif()
if(ATV_USE_MPI AND NOT MPI_CXX_FOUND)
    message(
        FATAL_ERROR
        "ATV_USE_MPI=ON but no MPI installation was found. "
        "Install an MPI implementation (OpenMPI, MPICH, MVAPICH) or "
        "configure with -DATV_USE_MPI=OFF."
    )
endif()

# Always-on core + product-module gated domain sources (see AtvProductModules.cmake).
set(ATOMIVERSE_SRCS
    # Cross-cutting core (logging registry, metrics)
    src/core/capture_ledger.cpp
    src/core/cleanup.cpp
    # Grimme D3 reference tables shared by GPW, molecular D3(BJ), DFTB/xTB
    # and plane-wave D3.
    src/core/dispersion/dftd3_parameters.cpp
    src/core/log.cpp
    src/core/lj_type_table.cpp
    src/core/periodic_torsion.cpp
    src/core/pppm_accuracy.cpp
    src/core/profile.cpp
    src/core/real_harmonics.cpp
    src/core/thermo_style.cpp
    # Backend-agnostic longrange operator math (Ewald/PME headers are
    # header-only; FMM needs translation-operator / tree sources). Always
    # compiled — not gated by ATV_BUILD_*.
    src/cpu/longrange/multipole_expansion.cpp
    src/cpu/longrange/fmm_operators.cpp
    src/cpu/longrange/fmm_tree.cpp
    # Shared dense linear algebra. S-metric orbital primitives (projected
    # band gradient, tangent projection, Löwdin re-orthonormalization) are
    # used by the GPW OT minimizer and by the electronic-state propagators,
    # so they are never gated on a method flag.
    src/cpu/linalg/density.cpp
    src/cpu/linalg/orbital_tangent.cpp
    src/cpu/linalg/pulay.cpp
    src/cpu/linalg/internal/diis_mixer.cpp
    # Niklasson dissipative XL recursion: used by Gaussian SCF and GPW and by
    # the classical PIM dipoles (cpu/potentials/pim_xl_dipole.*) of MD-only
    # builds, so it is not gated.
    src/cpu/electronic/xl_bomd.cpp
    # Kolafa ASPC extrapolation: used by Gaussian SCF and GPW for the density
    # and by DFTB2 for the charges in builds without HF, so it is not gated.
    src/cpu/electronic/aspc_predictor.cpp
    # Regular k meshes of the plane-wave, GPW and DFTB2 methods.
    src/cpu/electronic/k_points.cpp
    src/cpu/io/lammps_data.cpp
    src/cpu/io/lammps_coeffs.cpp
    # molpy-backed IO / ANALYSIS / exchange — gated below (ATV_BUILD_*)
    src/cpu/record/thermo.cpp
    src/cpu/record/profile_report.cpp
    # CPU runtime infrastructure (Runtime + composed sub-runtimes)
    src/cpu/frame/frame.cpp
    src/cpu/frame/internal/search_axes.cpp
    src/cpu/units/frame.cpp
    src/cpu/driver/runtime.cpp
    src/cpu/communication/domain_runtime.cpp
    src/cpu/device/device_runtime.cpp
    src/cpu/asynchronous/capture_buffer.cpp
    src/cpu/driver/dof.cpp
    src/cpu/frame/box.cpp
    src/cpu/component/zero.cpp
    src/cpu/driver/driver.cpp
    # Multiscale shared machinery (QmEvaluator slot; used by SE and HF couplings)
    src/cpu/multiscale/internal/qm_subsystem.cpp
    src/cpu/multiscale/internal/qm_mm_vdw.cpp
    src/cpu/asynchronous/async_consumer.cpp
    src/cpu/observe/widom.cpp
    src/cpu/observe/electrode_charge.cpp
    src/cpu/observe/classical_polarization.cpp
    src/cpu/observe/capacitance_charge_fluctuation.cpp
    src/cpu/observe/potential_profile.cpp
    src/cpu/observe/species_density_profile.cpp
    src/cpu/observe/charge_autocorr.cpp
    src/cpu/observe/elastance_observer.cpp
    src/cpu/observe/voronoi_volume.cpp
    # CPU MPI communication subsystem (ATV::cpu::comm::*)
    src/cpu/communication/atom_pack.cpp
    src/cpu/communication/bcast_frame.cpp
    src/cpu/communication/comm_brick.cpp
    # comm_brick.cpp calls md::sort_owned_atoms on every border refresh.
    # The function is not an MD integrator, so an SE-only build (MD OFF)
    # still has to link it.
    src/cpu/dynamics/atom_sort.cpp
    src/cpu/communication/halo.cpp
    src/cpu/communication/domain.cpp
    src/cpu/communication/reduce.cpp
    src/cpu/communication/gather.cpp
    src/cpu/communication/gather_for_io.cpp
    src/cpu/communication/rebalance.cpp
    # Direct Ewald always (no external deps); PME gated by ATV_BUILD_KSPACE below
    src/cpu/longrange/ewald_sum.cpp
    src/cpu/longrange/ewald.cpp
)

# ── molpy surfaces (IO / ANALYSIS / exchange / Element tables) ─────────
if(ATV_BUILD_MOLPY)
    list(APPEND ATOMIVERSE_SRCS src/cpu/frame/molpy_exchange.cpp src/cpu/frame/molpy_writeback.cpp)
endif()
# Products own features; MOLPY is already derived (AtvProductModules).
if(ATV_BUILD_IO)
    list(
        APPEND ATOMIVERSE_SRCS
        src/cpu/io/frame_writer.cpp
        src/cpu/io/extxyz.cpp
        src/cpu/record/xyz.cpp
        src/cpu/record/xyz_recorder.cpp
        src/cpu/record/mrec.cpp
        src/cpu/record/mrec_recorder.cpp
    )
endif()
if(ATV_BUILD_ANALYSIS)
    list(
        APPEND ATOMIVERSE_SRCS
        src/cpu/observe/rdf.cpp
        src/cpu/observe/rdf_curve.cpp
        src/cpu/observe/msd.cpp
        src/cpu/observe/vacf.cpp
        src/cpu/observe/trajectory_metrics.cpp
    )
endif()

if(ATV_BUILD_SEMIEMPIRICAL AND NOT ATV_BUILD_VIB AND NOT ATV_BUILD_PW)
    list(APPEND ATOMIVERSE_SRCS src/cpu/electronic/spectrum.cpp)
endif()

if(ATV_BUILD_SEMIEMPIRICAL)
    list(
        APPEND ATOMIVERSE_SRCS
        src/semiempirical/am1_parameters.cpp
        src/semiempirical/rm1_parameters.cpp
        src/semiempirical/mndo_parameters.cpp
        src/semiempirical/pddg_pm3_parameters.cpp
        src/semiempirical/pm3_parameters.cpp
        src/semiempirical/nddo_parameters.cpp
        src/semiempirical/nddo_controls.cpp
        src/semiempirical/nddo_geometry.cpp
        src/semiempirical/scc_controls.cpp
        src/cpu/semiempirical/nddo_density.cpp
        src/cpu/semiempirical/nddo_fock.cpp
        src/cpu/semiempirical/nddo_hcore.cpp
        src/cpu/semiempirical/nddo_matrix.cpp
        src/cpu/semiempirical/nddo_overlap.cpp
        src/cpu/semiempirical/nddo_pairs.cpp
        src/cpu/semiempirical/nddo_system.cpp
        src/cpu/semiempirical/nddo_two_electron.cpp
        src/cpu/semiempirical/nddo_solver.cpp
        src/cpu/semiempirical/nddo_solver_history.cpp
        src/cpu/semiempirical/nddo_solver_results.cpp
        src/cpu/semiempirical/nddo_solver_setup.cpp
        src/cpu/semiempirical/nddo_method.cpp
        src/cpu/semiempirical/scc_method.cpp
        src/cpu/semiempirical/semiempirical.cpp
        src/cpu/semiempirical/slater_koster_set.cpp
        src/cpu/semiempirical/am1.cpp
        src/cpu/semiempirical/gasteiger.cpp
        src/cpu/semiempirical/rm1.cpp
        src/cpu/semiempirical/mndo.cpp
        src/cpu/semiempirical/pddg_pm3.cpp
        src/cpu/semiempirical/pm3.cpp
        src/cpu/semiempirical/dftb2.cpp
        src/cpu/semiempirical/dftb2_3ob.cpp
        src/cpu/semiempirical/dftb2_3ob_assembly.cpp
        src/cpu/semiempirical/dftb2_3ob_lattice.cpp
        src/cpu/semiempirical/dftb2_3ob_prepare.cpp
        src/cpu/semiempirical/dftb2_charge_derivatives.cpp
        src/cpu/semiempirical/dftb2_compute.cpp
        src/cpu/semiempirical/dftb2_dispersion.cpp
        src/cpu/semiempirical/dftb2_electric_field.cpp
        src/cpu/semiempirical/dftb2_gbsa.cpp
        src/cpu/semiempirical/dftb2_hamiltonian.cpp
        src/cpu/semiempirical/dftb2_hubbard.cpp
        src/cpu/semiempirical/dftb2_lc.cpp
        src/cpu/semiempirical/dftb2_mio_launch.cpp
        src/cpu/semiempirical/dftb2_onsite.cpp
        src/cpu/semiempirical/dftb2_periodic.cpp
        src/cpu/semiempirical/dftb2_point_charges.cpp
        src/cpu/semiempirical/dftb2_populations.cpp
        src/cpu/semiempirical/dftb2_predictor.cpp
        src/cpu/semiempirical/dftb2_publish.cpp
        src/cpu/semiempirical/dftb2_result_state.cpp
        src/cpu/semiempirical/dftb2_result_validation.cpp
        src/cpu/semiempirical/dftb2_results.cpp
        src/cpu/semiempirical/dftb2_scc.cpp
        src/cpu/semiempirical/dftb2_scf.cpp
        src/cpu/semiempirical/dftb2_space_bloch.cpp
        src/cpu/semiempirical/dftb2_space_gamma.cpp
        src/cpu/semiempirical/dftb2_space_packed.cpp
        src/cpu/semiempirical/dftb2_spin.cpp
        src/cpu/semiempirical/stda_xtb.cpp
        src/cpu/semiempirical/stda_xtb_orbitals.cpp
        src/cpu/semiempirical/td_dftb2.cpp
        src/cpu/semiempirical/td_dftb2_kmesh.cpp
        src/cpu/semiempirical/td_dftb3.cpp
        src/cpu/semiempirical/dftb0.cpp
        src/cpu/semiempirical/dftb0_lattice.cpp
        src/cpu/semiempirical/gfn0.cpp
        src/cpu/semiempirical/gfn0_elements.cpp
        src/cpu/semiempirical/gfn0_neighbors.cpp
        src/cpu/semiempirical/gfn0_orbitals.cpp
        src/cpu/semiempirical/dftb_3ob_sk.cpp
        src/cpu/semiempirical/dftb3_3ob.cpp
        src/cpu/semiempirical/dftb3_3ob_charge.cpp
        src/cpu/semiempirical/dftb3_3ob_density.cpp
        src/cpu/semiempirical/dftb3_3ob_geometry.cpp
        src/cpu/semiempirical/dftb3_3ob_periodic.cpp
        src/cpu/semiempirical/dftb3_3ob_prepare.cpp
        src/cpu/semiempirical/dftb3_3ob_publish.cpp
        src/cpu/semiempirical/dftb3_3ob_settings.cpp
        src/cpu/semiempirical/dftb3_3ob_spin.cpp
        src/cpu/semiempirical/dftb3_3ob_third_order.cpp
        src/cpu/semiempirical/dftb3.cpp
        src/cpu/semiempirical/dftb3_dispersion.cpp
        src/cpu/semiempirical/dftb3_kmesh.cpp
        src/cpu/semiempirical/dftb3_lattice.cpp
        src/cpu/semiempirical/dftb3_scc.cpp
        src/cpu/semiempirical/dftb_spin.cpp
        src/cpu/semiempirical/mio_sk_block.cpp
        src/cpu/semiempirical/dftb_gamma_lattice.cpp
        src/cpu/semiempirical/scc_mixer.cpp
        src/cpu/multiscale/qmmm_mechanical.cpp
        src/cpu/multiscale/qmmm_oniom.cpp
        src/cpu/multiscale/internal/classical_nonbonded.cpp
        src/cpu/semiempirical/am1_bcc_charges.cpp
    )
    if(ATV_BUILD_HF)
        list(APPEND ATOMIVERSE_SRCS src/cpu/multiscale/qmmm_polarizable.cpp)
    endif()
    list(
        APPEND ATOMIVERSE_SRCS
        src/cpu/semiempirical/alpb_field.cpp
        src/cpu/semiempirical/cpcmx.cpp
        src/cpu/semiempirical/gfn1.cpp
        src/cpu/semiempirical/gfn1_alpb.cpp
        src/cpu/semiempirical/gfn1_bond_orders.cpp
        src/cpu/semiempirical/gfn1_build.cpp
        src/cpu/semiempirical/gfn1_geometry.cpp
        src/cpu/semiempirical/gfn1_halogen.cpp
        src/cpu/semiempirical/gfn1_lattice.cpp
        src/cpu/semiempirical/gfn1_neighbors.cpp
        src/cpu/semiempirical/gfn1_results.cpp
        src/cpu/semiempirical/gfn1_scc.cpp
        src/cpu/semiempirical/gfn2.cpp
        src/cpu/semiempirical/gfn2_band_gradient.cpp
        src/cpu/semiempirical/gfn2_basis.cpp
        src/cpu/semiempirical/gfn2_bond_orders.cpp
        src/cpu/semiempirical/gfn2_energy.cpp
        src/cpu/semiempirical/gfn2_evaluation.cpp
        src/cpu/semiempirical/gfn2_gbsa.cpp
        src/cpu/semiempirical/gfn2_gradient.cpp
        src/cpu/semiempirical/gfn2_integrals.cpp
        src/cpu/semiempirical/gfn2_lattice.cpp
        src/cpu/semiempirical/gfn2_matrices.cpp
        src/cpu/semiempirical/gfn2_multipoles.cpp
        src/cpu/semiempirical/gfn2_orbitals.cpp
        src/cpu/semiempirical/gfn2_periodic.cpp
        src/cpu/semiempirical/gfn2_predictor.cpp
        src/cpu/semiempirical/gfn2_results.cpp
        src/cpu/semiempirical/gfn2_scc.cpp
        src/cpu/semiempirical/gfn_born.cpp
        src/cpu/semiempirical/ipea.cpp
    )
    if(NOT ATV_BUILD_PW)
        list(APPEND ATOMIVERSE_SRCS src/cpu/electronic/smearing.cpp)
    endif()
    # Grimme D3 (DFTB2::d3) and D4 (GFN2). With HF on, the HF source list
    # below holds these files.
    if(NOT ATV_BUILD_HF)
        list(APPEND ATOMIVERSE_SRCS src/cpu/gpw/internal/dftd3.cpp src/cpu/scf/dftd4.cpp)
    endif()
endif()

if(ATV_BUILD_MC)
    list(
        APPEND ATOMIVERSE_SRCS
        src/cpu/montecarlo/gibbs.cpp
        src/cpu/montecarlo/mc.cpp
        src/cpu/montecarlo/kmc.cpp
        src/cpu/montecarlo/kinetic.cpp
        src/cpu/montecarlo/translate_move.cpp
        src/cpu/montecarlo/transmutation_move.cpp
        src/cpu/montecarlo/internal/bridge_closure.cpp
        src/cpu/montecarlo/internal/closure_roots.cpp
        src/cpu/montecarlo/polymer_moves.cpp
        src/cpu/montecarlo/rigid_moves.cpp
        src/cpu/montecarlo/transaction.cpp
        src/cpu/montecarlo/volume_move.cpp
        src/cpu/montecarlo/wang_landau.cpp
        src/cpu/montecarlo/insert_delete_move.cpp
        src/cpu/observe/widom_mixture.cpp
    )
endif()

if(ATV_BUILD_NEIGHBOR)
    list(APPEND ATOMIVERSE_SRCS src/cpu/neighbor/cell_list.cpp src/cpu/neighbor/frame_pairs.cpp)
endif()

if(ATV_BUILD_MD)
    list(
        APPEND ATOMIVERSE_SRCS
        src/cpu/dynamics/md.cpp
        src/cpu/dynamics/adaptive_timestep.cpp
        src/cpu/record/pressure_series_recorder.cpp
        src/cpu/dynamics/init.cpp
        src/cpu/dynamics/cpmd_conserved.cpp
        src/cpu/dynamics/velocity_verlet.cpp
        src/cpu/dynamics/nve_limit.cpp
        src/cpu/dynamics/nose_hoover.cpp
        src/cpu/dynamics/nose_hoover_nh.cpp
        src/cpu/dynamics/parrinello_rahman_npt.cpp
        src/cpu/dynamics/fix_langevin.cpp
        src/cpu/dynamics/fix_efield.cpp
        src/cpu/dynamics/fix_force_projection.cpp
        src/cpu/dynamics/fix_addforce.cpp
        src/cpu/dynamics/fix_aveforce.cpp
        src/cpu/dynamics/fix_smd_cvel.cpp
        src/cpu/dynamics/fix_spring_couple.cpp
        src/cpu/dynamics/fix_spring_self.cpp
        src/cpu/dynamics/fix_spring_tether.cpp
        src/cpu/dynamics/fix_viscous.cpp
        src/cpu/dynamics/fix_move.cpp
        src/cpu/dynamics/fix_wall_reflect.cpp
        src/cpu/dynamics/fix_wall_region.cpp
        src/cpu/dynamics/fix_dfield.cpp
        src/cpu/dynamics/fix_gravity.cpp
        src/cpu/dynamics/fix_oscillating_efield.cpp
        src/cpu/dynamics/fix_wall_harmonic.cpp
        src/cpu/dynamics/fix_wall_lj1043.cpp
        src/cpu/dynamics/fix_wall_lj.cpp
        src/cpu/dynamics/fix_wall_morse.cpp
        src/cpu/dynamics/berendsen.cpp
        src/cpu/dynamics/fix_csvr.cpp
        src/cpu/dynamics/temp_rescale.cpp
        src/cpu/dynamics/fix_rattle.cpp
        src/cpu/dynamics/fix_recenter.cpp
        src/cpu/dynamics/fix_lincs.cpp
        src/cpu/dynamics/fix_setforce.cpp
        src/cpu/dynamics/fix_settle.cpp
        src/cpu/dynamics/virtual_sites.cpp
        src/cpu/dynamics/const_pot_bo.cpp
        src/cpu/dynamics/const_pot_bo_2d.cpp
        src/cpu/electrodes/gaussian_ewald_2d.cpp
        src/cpu/electrodes/joint_radial.cpp
        src/cpu/dynamics/const_pot_cg.cpp
        src/cpu/dynamics/qeq.cpp
        src/cpu/dynamics/const_pot_maze.cpp
        src/cpu/dynamics/dipole_electrode_joint.cpp
        src/cpu/dynamics/dipole_electrode_joint_ewald.cpp
        src/cpu/dynamics/dipole_electrode_joint_slab.cpp
        src/cpu/dynamics/fix_freeze.cpp
        src/cpu/dynamics/piston_electrode.cpp
        src/cpu/dynamics/brownian.cpp
        src/cpu/dynamics/barostat.cpp
        src/cpu/dynamics/deform.cpp
        src/cpu/dynamics/deform_wiggle.cpp
        src/cpu/dynamics/nvt_sllod.cpp
        src/cpu/dynamics/rigid_nvt.cpp
        src/cpu/dynamics/gauss_constraint.cpp
        src/cpu/dynamics/configurational_temperature.cpp
        src/cpu/dynamics/gear_pc.cpp
        # Charging work and charge extrapolation of the electrodes
        src/cpu/electrodes/charging_work.cpp
        src/cpu/electrodes/charge_aspc.cpp
    )
endif()

if(ATV_BUILD_VIB)
    list(
        APPEND ATOMIVERSE_SRCS
        src/cpu/vibration/hessian.cpp
        src/cpu/vibration/internal/acoustic_sum_rule.cpp
        src/cpu/vibration/mass_weighting.cpp
        src/cpu/vibration/hessian_diagonalizer.cpp
        src/cpu/vibration/ir_intensities.cpp
        src/cpu/vibration/thermochem.cpp
        src/cpu/vibration/frequency_report.cpp
        src/cpu/vibration/normal_mode_writer.cpp
        src/cpu/vibration/supercell.cpp
        src/cpu/vibration/phonon.cpp
        src/cpu/vibration/phonon_diagonalizer.cpp
        src/cpu/vibration/phonon_dispersion.cpp
        src/cpu/electronic/spectrum.cpp
    )
endif()

if(ATV_BUILD_FEM)
    list(
        APPEND ATOMIVERSE_SRCS
        src/cpu/finite_element/brick_mesh.cpp
        src/cpu/finite_element/element.cpp
        src/cpu/finite_element/euler_bernoulli_beam.cpp
        src/cpu/finite_element/internal/enhanced_strain.cpp
        src/cpu/finite_element/internal/heat_flux.cpp
        src/cpu/finite_element/internal/j2_return.cpp
        src/cpu/finite_element/j2_plasticity.cpp
        src/cpu/finite_element/weak_form.cpp
        src/cpu/finite_element/thin_shell.cpp
        src/cpu/finite_element/sparse_matrix.cpp
        src/cpu/finite_element/linear_solver.cpp
        src/cpu/finite_element/rigid_plane.cpp
        src/cpu/finite_element/sparse_cholesky.cpp
        src/cpu/finite_element/assembly.cpp
        src/cpu/finite_element/elastic_modes.cpp
        src/cpu/finite_element/static_problem.cpp
    )
    if(ATV_BUILD_MD)
        list(
            APPEND ATOMIVERSE_SRCS
            src/cpu/multiscale/continuum_contact.cpp
            src/cpu/multiscale/continuum_tie.cpp
            src/cpu/multiscale/elastic_solid.cpp
            src/cpu/multiscale/internal/bond_path.cpp
            src/cpu/multiscale/internal/group_projection.cpp
            src/cpu/multiscale/internal/midpoint_correction.cpp
            src/cpu/multiscale/internal/moving_crossings.cpp
            src/cpu/multiscale/internal/overlap_weights.cpp
            src/cpu/multiscale/internal/projected_ties.cpp
            src/cpu/multiscale/internal/site_pairs.cpp
            src/cpu/multiscale/internal/thermal_patch.cpp
            src/cpu/multiscale/internal/thermal_surface.cpp
            src/cpu/multiscale/internal/traction_mesh.cpp
            src/cpu/multiscale/static_continuum_tie.cpp
        )
        # These operators rest on a long double with more digits than double.
        # On Apple silicon the two are the same type.
        include(CheckCXXSourceCompiles)
        check_cxx_source_compiles(
            "#include <cfloat>
            static_assert(LDBL_MANT_DIG > DBL_MANT_DIG);
            int main() {}"
            ATV_BUILD_EXTENDED_PRECISION
        )
        if(ATV_BUILD_EXTENDED_PRECISION)
            list(
                APPEND ATOMIVERSE_SRCS
                src/cpu/multiscale/internal/bath_verlet.cpp
                src/cpu/multiscale/internal/brick_embedding.cpp
                src/cpu/multiscale/internal/clamped_balance.cpp
                src/cpu/multiscale/internal/defect_mesh.cpp
                src/cpu/multiscale/internal/defect_overlay.cpp
                src/cpu/multiscale/internal/defect_radius.cpp
                src/cpu/multiscale/internal/defect_transfer.cpp
                src/cpu/multiscale/internal/j2_brick.cpp
                src/cpu/multiscale/internal/j2_increment.cpp
                src/cpu/multiscale/internal/j2_origin.cpp
                src/cpu/multiscale/internal/modal_projection.cpp
                src/cpu/multiscale/internal/moving_moments.cpp
                src/cpu/multiscale/internal/moving_transfer.cpp
                src/cpu/multiscale/internal/prescribed_path.cpp
                src/cpu/multiscale/internal/projected_slab.cpp
                src/cpu/multiscale/internal/site_fit.cpp
                src/cpu/multiscale/internal/slab_elasticity.cpp
                src/cpu/multiscale/internal/sliding_transfer.cpp
                src/cpu/multiscale/internal/thermal_assembly.cpp
                src/cpu/multiscale/internal/thermal_contact.cpp
                src/cpu/multiscale/internal/thermal_diffusion.cpp
                src/cpu/multiscale/internal/thermal_mode.cpp
                src/cpu/multiscale/internal/thermal_star.cpp
                src/cpu/multiscale/internal/thermal_step.cpp
                src/cpu/multiscale/internal/thermal_window.cpp
                src/cpu/multiscale/internal/traction_filter.cpp
                src/cpu/multiscale/internal/traction_ties.cpp
                src/cpu/multiscale/internal/whitney_lift.cpp
                src/cpu/multiscale/internal/whitney_patch.cpp
            )
        endif()
    endif()
    if(ATV_BUILD_MOLPY)
        list(APPEND ATOMIVERSE_SRCS src/cpu/finite_element/molpy_exchange.cpp)
    endif()
    if(ATV_BUILD_MD AND ATV_BUILD_MOLPY)
        list(APPEND ATOMIVERSE_SRCS src/cpu/multiscale/internal/eam_work.cpp)
        list(APPEND ATOMIVERSE_SRCS src/cpu/multiscale/molpy_exchange.cpp)
        if(ATV_BUILD_EXTENDED_PRECISION)
            list(
                APPEND ATOMIVERSE_SRCS
                src/cpu/multiscale/internal/eam_difference.cpp
                src/cpu/multiscale/internal/embedded_eam.cpp
                src/cpu/multiscale/internal/embedded_fields.cpp
                src/cpu/multiscale/internal/embedded_step.cpp
                src/cpu/multiscale/internal/weighted_eam.cpp
            )
        endif()
    endif()
endif()

if(ATV_BUILD_MINIMIZER)
    if(ATV_BUILD_MD)
        list(APPEND ATOMIVERSE_SRCS src/cpu/minimize/minima_hopping.cpp)
    endif()
    list(
        APPEND ATOMIVERSE_SRCS
        src/cpu/minimize/basin_hopping.cpp
        src/cpu/minimize/lbfgs.cpp
        src/cpu/minimize/lbfgs_history.cpp
        src/cpu/minimize/cg.cpp
        src/cpu/minimize/projected_gradient.cpp
        src/cpu/minimize/internal_coordinates.cpp
        src/cpu/minimize/fire.cpp
        src/cpu/minimize/sd.cpp
        src/cpu/minimize/cell_relax.cpp
        src/cpu/minimize/anisotropic_cell_relax.cpp
        src/cpu/minimize/triclinic_cell_relax.cpp
        src/cpu/minimize/joint_cell_relax.cpp
        src/cpu/minimize/opt_log.cpp
    )
endif()
# These two recorders write through `cpu::XYZ` (src/cpu/record/xyz.cpp),
# which is compiled only with ATV_BUILD_IO.
if(ATV_BUILD_MINIMIZER AND ATV_BUILD_IO)
    list(
        APPEND ATOMIVERSE_SRCS
        src/cpu/minimize/trajectory_writer.cpp
        src/cpu/minimize/final_geometry.cpp
    )
endif()

if(ATV_BUILD_PATH)
    if(ATV_BUILD_GPU)
        list(APPEND ATOMIVERSE_SRCS src/cuda/path/path_driver.cu)
        if(ATV_BUILD_MD)
            list(APPEND ATOMIVERSE_SRCS src/cuda/path/pimd.cu src/cuda/path/internal/pimd_modes.cu)
        endif()
    endif()
    list(
        APPEND ATOMIVERSE_SRCS
        src/cpu/replica/replica_expansion.cpp
        src/cpu/path/neb.cpp
        src/cpu/path/remd.cpp
        src/cpu/path/hremd.cpp
        $<$<BOOL:${ATV_BUILD_MD}>:src/cpu/path/rest2.cpp>
        src/cpu/path/pimd.cpp
        $<$<BOOL:${ATV_BUILD_MD}>:src/cpu/path/rpmd.cpp>
        $<$<BOOL:${ATV_BUILD_MD}>:src/cpu/path/internal/rpmd_contraction.cpp>
        $<$<BOOL:${ATV_BUILD_MD}>:src/cpu/path/internal/rpmd_modes.cpp>
        src/cpu/path/internal/static_forces.cpp
        src/cpu/path/internal/local_pile.cpp
        src/cpu/path/internal/pimd_modes.cpp
        src/cpu/path/dimer.cpp
        src/cpu/path/mecp.cpp
        src/cpu/path/eigenvector_following.cpp
        src/cpu/path/growing_string.cpp
        src/cpu/path/string_method.cpp
        src/cpu/path/irc.cpp
        $<$<BOOL:${ATV_BUILD_MD}>:src/cpu/bias/abf.cpp>
        src/cpu/bias/distance_cv.cpp
        src/cpu/bias/angle_cv.cpp
        src/cpu/bias/coordination_cv.cpp
        src/cpu/bias/dihedral_cv.cpp
        src/cpu/bias/rmsd_cv.cpp
        src/cpu/bias/harmonic_bias.cpp
        src/cpu/bias/metadynamics_1d.cpp
        src/cpu/bias/opes_1d.cpp
        src/cpu/bias/metadynamics.cpp
    )
endif()

# CPU task infrastructure (TaskSpec + codec + materializer + protocol).
# Serves the MPI Python launcher only; the materializer instantiates
# components across domains (EAM/SW/PW headers reach molrs::Element), so
# the whole block follows MOLPY (LAUNCHER ⇒ PYTHON ⇒ IO ⇒ MOLPY).
if(ATV_BUILD_MOLPY)
    list(
        APPEND ATOMIVERSE_SRCS
        src/cpu/task/task_spec.cpp
        src/cpu/task/task_codec.cpp
        src/cpu/task/task_materializer.cpp
        src/cpu/task/task_protocol.cpp
        src/cpu/task/launcher_gate.cpp
    )
    # Typed Minimize params -> components/criterion, shared by the
    # materializer replay and the Python Minimize handle; the materializer
    # gates its MD and Minimize replay on ATV_HAS_MD / ATV_HAS_MINIMIZER.
    if(ATV_BUILD_MINIMIZER)
        list(APPEND ATOMIVERSE_SRCS src/cpu/task/internal/minimize_builders.cpp)
    endif()
endif()

# CPU potentials — globbed so new pair/bond/angle/dihedral styles drop in.
# EAM/SW table lookups use molrs::Element — omit when MOLPY is off.
if(ATV_BUILD_POTENTIALS)
    list(APPEND ATOMIVERSE_SRCS src/cpu/longrange/ewald_group_group.cpp)
    # Preserve separate products and sums in fitted AGNI kernels and near-planar torsion projections.
    set_property(
        SOURCE
            src/cpu/potentials/agni.cpp
            src/cpu/potentials/dihedral_quadratic.cpp
            src/cpu/potentials/periodic_torsion.cpp
        APPEND
        PROPERTY COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>"
    )
    set_property(
        SOURCE src/cuda/potentials/periodic_torsion.cu
        APPEND
        PROPERTY COMPILE_OPTIONS "$<$<CUDA_COMPILER_ID:NVIDIA>:--fmad=false>"
    )
    file(GLOB CPU_POTENTIALS_SRCS CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/cpu/potentials/*.cpp")
    if(NOT ATV_BUILD_MOLPY)
        list(FILTER CPU_POTENTIALS_SRCS EXCLUDE REGEX ".*/eam\\.cpp$")
        list(FILTER CPU_POTENTIALS_SRCS EXCLUDE REGEX ".*/sw\\.cpp$")
    endif()
    if(ATV_BUILD_CLASS2)
        list(
            APPEND CPU_POTENTIALS_SRCS
            src/cpu/potentials/class2/bond_class2.cpp
            src/cpu/potentials/class2/angle_class2.cpp
            src/cpu/potentials/class2/dihedral_class2.cpp
            src/cpu/potentials/class2/improper_class2.cpp
            src/cpu/potentials/class2/pair_lj_class2_coul_long.cpp
            src/cpu/potentials/class2/pair_lj_class2_soft.cpp
            src/potentials/class2/lj_class2_table.cpp
        )
    endif()
    list(APPEND ATOMIVERSE_SRCS src/potentials/mie_cut.cpp)
    list(APPEND ATOMIVERSE_SRCS ${CPU_POTENTIALS_SRCS})
endif()

if(ATV_BUILD_KSPACE)
    list(
        APPEND ATOMIVERSE_SRCS
        src/cpu/longrange/pme.cpp
        src/cpu/longrange/grid_remap.cpp # pencil remap (MPI)
        src/cpu/longrange/pencil_fft.cpp # pencil FFT (MPI)
        src/cpu/longrange/lj_pme.cpp
        src/cpu/longrange/multilevel_summation.cpp
        src/cpu/longrange/pppm.cpp
    ) # true Hockney–Eastwood PPPM (r2c + HE green)
endif()

if(ATV_BUILD_GPU)
    list(
        APPEND ATOMIVERSE_SRCS
        src/cuda/device/log_callback.cpp
        src/cuda/device/device_manager.cu
        src/cuda/communication/spatial_grid.cu
        src/cuda/asynchronous/capture_buffer.cu
        src/cuda/frame/transfer.cu
        src/cuda/units/electronic_frame.cu
        src/cuda/device/event_ring.cu
        src/cuda/driver/driver.cu
        src/cuda/component/zero.cu
        src/cuda/observe/classical_polarization.cu
    )
    if(ATV_BUILD_HIP)
        list(APPEND ATOMIVERSE_SRCS src/cuda/device/conditional_graph.cu)
    endif()
    list(
        APPEND ATOMIVERSE_SRCS
        src/cuda/linalg/batched_eigen.cu
        src/cuda/linalg/eigen_solver.cu
        src/cuda/linalg/eigen_solver_jacobi.cu
    )
    list(APPEND ATOMIVERSE_SRCS src/cuda/longrange/ewald.cu)
    if(ATV_BUILD_MC)
        list(APPEND ATOMIVERSE_SRCS src/cuda/montecarlo/mc.cu)
        list(APPEND ATOMIVERSE_SRCS src/cuda/montecarlo/kmc.cu src/cuda/observe/widom.cu)
    endif()
    if(ATV_BUILD_PATH)
        list(APPEND ATOMIVERSE_SRCS src/cuda/bias/harmonic_bias.cu)
        list(APPEND ATOMIVERSE_SRCS src/cuda/path/dimer.cu)
        list(APPEND ATOMIVERSE_SRCS src/cuda/path/string_method.cu)
    endif()
    if(ATV_BUILD_MOLPY)
        list(APPEND ATOMIVERSE_SRCS src/cuda/frame/molpy_exchange.cu)
    endif()
    if(ATV_BUILD_MD)
        list(
            APPEND ATOMIVERSE_SRCS
            src/cuda/dynamics/const_pot_bo.cu
            src/cuda/electrodes/charging_work.cu
        )
        # multi_gpu_run.cu links launch_nve_limit_* of nve_limit.cu: keep both under MD.
        list(
            APPEND ATOMIVERSE_SRCS
            src/cuda/communication/multi_gpu.cu
            src/cuda/communication/multi_gpu_bonded.cu
            src/cuda/communication/multi_gpu_halo.cu
            src/cuda/communication/multi_gpu_migration.cu
            src/cuda/communication/multi_gpu_run.cu
            src/cuda/dynamics/velocity_verlet.cu
            src/cuda/dynamics/nve_limit.cu
            src/cuda/dynamics/fix_langevin.cu
            src/cuda/dynamics/langevin_middle.cu
            src/cuda/dynamics/fix_csvr.cu
            src/cuda/dynamics/fix_rattle.cu
            src/cuda/dynamics/fix_freeze.cu
            src/cuda/dynamics/fix_settle.cu
            src/cuda/dynamics/fix_spring_self.cu
            src/cuda/dynamics/virtual_sites.cu
            src/cuda/dynamics/fix_efield.cu
            src/cuda/dynamics/fix_dfield.cu
            src/cuda/dynamics/qeq.cu
            src/cuda/dynamics/fix_addforce.cu
            src/cuda/dynamics/fix_move.cu
            src/cuda/dynamics/fix_wall_lj1043.cu
            src/cuda/dynamics/fix_wall_lj.cu
            src/cuda/observe/internal/potential_profile.cu
            src/cuda/dynamics/configurational_temperature.cu
            src/cuda/observe/electrode_charge.cu
            src/cuda/observe/voronoi_volume.cu
            src/cuda/dynamics/gear_pc.cu
            src/cuda/dynamics/brownian.cu
            src/cuda/dynamics/nose_hoover_nh.cu
            src/cuda/dynamics/init.cu
            src/cuda/dynamics/kinetic_energy.cu
            src/cuda/dynamics/nose_hoover.cu
            src/cuda/dynamics/deform.cu
            src/cuda/dynamics/nvt_sllod.cu
            src/cuda/record/pressure_series.cu
            src/cuda/dynamics/barostat.cu
        )
    endif()
    # Both MD and Minimize can record through cpu::MrecWriter.
    if(ATV_BUILD_MD OR ATV_BUILD_MINIMIZER)
        if(ATV_BUILD_IO)
            list(APPEND ATOMIVERSE_SRCS src/cuda/record/mrec_recorder.cu)
        endif()
    endif()
    if(ATV_BUILD_NEIGHBOR)
        list(
            APPEND ATOMIVERSE_SRCS
            src/cuda/neighbor/neighbor_list.cu
            src/cuda/neighbor/sort_and_cluster.cu
            src/cuda/neighbor/pair_search.cu
            src/cuda/neighbor/fused_search.cu
            src/cuda/neighbor/atom_cell_sort.cu
            src/cuda/neighbor/setup.cu
        )
    endif()
    if(ATV_BUILD_SEMIEMPIRICAL)
        list(APPEND ATOMIVERSE_SRCS src/cuda/semiempirical/gasteiger.cu)
        list(
            APPEND ATOMIVERSE_SRCS
            src/cuda/semiempirical/gfn0.cu
            src/cuda/semiempirical/gfn1.cu
            src/cuda/semiempirical/gfn1_build.cu
            src/cuda/semiempirical/gfn1_loop.cu
            src/cuda/semiempirical/gfn1_molecular.cu
            src/cuda/semiempirical/gfn1_orbitals.cu
            src/cuda/semiempirical/gfn1_projector.cu
            src/cuda/semiempirical/gfn1_results.cu
            src/cuda/semiempirical/gfn1_spin.cu
            src/cuda/semiempirical/semiempirical.cu
            src/cuda/semiempirical/dftb0.cu
            src/cuda/semiempirical/dftb2.cu
            src/cuda/semiempirical/nddo_graph.cu
            src/cuda/semiempirical/am1_bcc_charges.cu
            src/cuda/semiempirical/nddo_fock.cu
            src/cuda/semiempirical/nddo_hcore.cu
            src/cuda/semiempirical/nddo_forces.cu
            src/cuda/semiempirical/nddo_rows.cu
            src/cuda/semiempirical/nddo_two_electron.cu
            src/cuda/semiempirical/gfn1_filling.cu
            src/cuda/semiempirical/gfn1_response.cu
            src/cuda/semiempirical/gfn1_rows.cu
            src/cuda/semiempirical/gfn1_spin_curvature.cu
            src/cuda/semiempirical/gfn1_spin_response.cu
            src/cuda/semiempirical/gfn1_scc.cu
            src/cuda/semiempirical/gfn1_geometry.cu
            src/cuda/semiempirical/nddo_ion.cu
            src/cuda/semiempirical/nddo_orbitals.cu
            src/cuda/semiempirical/gfn2_geometry.cu
            src/cuda/semiempirical/gfn2_integrals.cu
            src/cuda/semiempirical/gfn2_interactions.cu
            src/cuda/semiempirical/ipea.cu
            src/cuda/semiempirical/nddo_workspace.cu
            src/cuda/semiempirical/nddo_method.cu
        )
    endif()
    if(ATV_BUILD_MINIMIZER)
        list(
            APPEND ATOMIVERSE_SRCS
            src/cuda/minimize/minimize.cu
            src/cuda/minimize/sd.cu
            src/cuda/minimize/projected_gradient.cu
            src/cuda/minimize/cell_relax.cu
            src/cuda/minimize/cg.cu
            src/cuda/minimize/internal_coordinates.cu
            src/cuda/minimize/fire.cu
            src/cuda/minimize/lbfgs.cu
            src/cuda/minimize/line_search.cu
            src/cuda/minimize/conv_check.cu
        )
    endif()
    if(ATV_BUILD_POTENTIALS)
        file(
            GLOB CUDA_POTENTIALS_SRCS
            CONFIGURE_DEPENDS
            "${CMAKE_SOURCE_DIR}/src/cuda/potentials/*.cu"
        )
        if(ATV_BUILD_CLASS2)
            set(ATV_CUDA_CLASS2_SRCS
                src/cuda/potentials/class2/pair_lj_class2_coul_long.cu
                src/cuda/potentials/class2/bond_class2.cu
                src/cuda/potentials/class2/angle_class2.cu
                src/cuda/potentials/class2/dihedral_class2.cu
                src/cuda/potentials/class2/improper_class2.cu
            )
            # potentials/class2/terms.h reads std::array coefficient rows
            # in device code. nvcc needs the flag; HIP clang treats
            # constexpr functions as host and device already.
            set_source_files_properties(
                ${ATV_CUDA_CLASS2_SRCS}
                PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
            )
            list(APPEND CUDA_POTENTIALS_SRCS ${ATV_CUDA_CLASS2_SRCS})
        endif()
        list(APPEND ATOMIVERSE_SRCS ${CUDA_POTENTIALS_SRCS})
    endif()
    if(ATV_BUILD_KSPACE)
        list(APPEND ATOMIVERSE_SRCS src/cuda/longrange/pme.cu)
        if(ATV_BUILD_POTENTIALS AND ATV_BUILD_NEIGHBOR)
            list(APPEND ATOMIVERSE_SRCS src/cuda/longrange/lj_pme.cu)
        endif()
    endif()
endif()

add_library(atomiverse ${ATOMIVERSE_SRCS})
atv_apply_product_module_defs(atomiverse)

if(ATV_BUILD_HF)
    target_sources(
        atomiverse
        PRIVATE
            src/cpu/scf/slater_determinant.cpp
            src/cpu/scf/basis_set.cpp
            src/cpu/scf/hf3c.cpp
            src/cpu/scf/internal/hf3c_corrections.cpp
            src/cpu/scf/internal/one_electron.cpp
            src/cpu/scf/internal/core_derivatives.cpp
            src/cpu/scf/internal/rhf_symmetry.cpp
            src/cpu/scf/internal/scf_moments.cpp
            src/cpu/scf/two_electron.cpp
            src/cpu/scf/internal/integrals.cpp
            src/cpu/scf/ecp_potential.cpp
            src/cpu/scf/internal/ecp_integrals.cpp
            src/cpu/scf/internal/f12_integrals.cpp
            src/cpu/scf/native_integrals.cpp
            src/cpu/scf/orbital_projection.cpp
            src/cpu/scf/rys_roots.cpp
            src/cpu/scf/rys_roots_iterative.cpp
            src/cpu/scf/rys_eri.cpp
            src/cpu/scf/internal/shell_pair.cpp
            src/cpu/observe/multipole.cpp
            src/cpu/scf/wannier.cpp
            src/cpu/observe/lowdin.cpp
            src/cpu/observe/hirshfeld.cpp
            src/cpu/observe/esp_charges.cpp
            src/cpu/observe/resp_charges.cpp
            src/cpu/scf/internal/cart2sph.cpp
            src/cpu/scf/internal/ediis_adiis.cpp
            src/cpu/scf/internal/hueckel_guess.cpp
            src/cpu/scf/internal/sap_guess.cpp
            src/cpu/scf/internal/hamiltonian_builder.cpp
            src/cpu/scf/internal/vv10.cpp
            src/cpu/scf/internal/exact_jk.cpp
            src/cpu/scf/internal/exact_jk_direct.cpp
            src/cpu/scf/internal/exact_jk_screened_cache.cpp
            src/cpu/scf/internal/periodic_hf.cpp
            src/cpu/scf/internal/kpoint_hf.cpp
            src/cpu/scf/internal/kpoint_hf_gradient.cpp
            src/cpu/scf/internal/kpoint_hf_stress.cpp
            src/cpu/scf/internal/krhf_fermi.cpp
            src/cpu/scf/internal/cfmm_j.cpp
            src/cpu/scf/internal/density_fitting.cpp
            src/cpu/scf/internal/df_uccsd.cpp
            src/cpu/scf/internal/fitted_gradient.cpp
            src/cpu/scf/internal/fitted_mo.cpp
            src/cpu/scf/internal/xc_response_kernel.cpp
            src/cpu/scf/internal/multicollinear_pbe.cpp
            src/cpu/scf/xc_grid_engine.cpp
            src/cpu/scf/internal/tda_gradient.cpp
            src/cpu/scf/internal/uks_lsda_hessian.cpp
            src/cpu/scf/internal/uks_tddft_gradient.cpp
            src/cpu/scf/internal/transition_space.cpp
            src/cpu/scf/internal/tda_nac.cpp
            src/cpu/scf/internal/mp2_density.cpp
            src/cpu/scf/internal/mp2_gradient.cpp
            src/cpu/scf/internal/cvs_eom_ip.cpp
            src/cpu/scf/internal/eom_ccsd_common.cpp
            src/cpu/scf/internal/eom_ee_singlet.cpp
            src/cpu/scf/internal/cc_diis.cpp
            src/cpu/scf/internal/cc_pair_domains.cpp
            src/cpu/scf/internal/ci_engine.cpp
            src/cpu/scf/internal/ci_roots.cpp
            src/cpu/scf/internal/fitted_casci.cpp
            src/cpu/scf/internal/selected_ci.cpp
            src/cpu/scf/internal/external_field.cpp
            src/cpu/scf/internal/level_shift.cpp
            src/cpu/scf/internal/point_charges.cpp
            src/cpu/scf/internal/pcm.cpp
            src/cpu/scf/internal/soscf.cpp
            src/cpu/scf/internal/orbital_canonicalization.cpp
            src/cpu/scf/internal/x2c.cpp
            src/cpu/scf/internal/x2c_hessian.cpp
            # Electrostatic QM/MM: needs the HF engine.
            src/cpu/multiscale/nuclear_site_evaluator.cpp
            src/cpu/multiscale/qmmm_electrostatic.cpp
            src/cpu/scf/stages/fock_stage.cpp
            src/cpu/scf/stages/mix_stage.cpp
            src/cpu/scf/stages/density_stage.cpp
            src/cpu/scf/internal/mean_field_energy.cpp
            src/cpu/scf/mean_field_dynamics.cpp
            src/cpu/scf/mean_field_guess.cpp
            src/cpu/scf/mean_field_integrals.cpp
            src/cpu/scf/mean_field_method.cpp
            src/cpu/scf/mean_field_results.cpp
            src/cpu/scf/mean_field_settings.cpp
            src/cpu/scf/post_hf.cpp
            src/cpu/scf/nuclear_hessian.cpp
            src/cpu/scf/response.cpp
            src/cpu/scf/mbd.cpp
            src/cpu/scf/tkatchenko_scheffler.cpp
            src/cpu/scf/internal/ts_grid.cpp
            src/cpu/scf/internal/ts_rks_response.cpp
            src/cpu/scf/internal/orbital_hessian.cpp
            src/cpu/scf/internal/rohf_stability.cpp
            src/cpu/scf/internal/spin_flip_response.cpp
            src/cpu/scf/internal/stability.cpp
            src/cpu/scf/internal/uhf_stability.cpp
            src/cpu/scf/tdhf.cpp
            src/cpu/scf/adiabatic_propagation.cpp
            src/cpu/scf/rt_td.cpp
            src/cpu/scf/internal/rt_propagator.cpp
            src/cpu/scf/cisd.cpp
            src/cpu/scf/adc.cpp
            src/cpu/scf/almo_eda.cpp
            src/cpu/scf/uadc.cpp
            src/cpu/scf/internal/uadc_ip.cpp
            src/cpu/scf/uadc3.cpp
            src/cpu/scf/internal/uadc3.cpp
            src/cpu/scf/uadc_ip.cpp
            src/cpu/scf/internal/uadc3_ip.cpp
            src/cpu/scf/internal/adc_amplitudes.cpp
            src/cpu/scf/internal/ea_adc.cpp
            src/cpu/scf/internal/ea_adc3.cpp
            src/cpu/scf/internal/ip_adc_density.cpp
            src/cpu/scf/internal/ip_adc2x.cpp
            src/cpu/scf/g0w0.cpp
            src/cpu/scf/g0w0_cd.cpp
            src/cpu/scf/rpa.cpp
            src/cpu/scf/bse.cpp
            src/cpu/scf/ubse.cpp
            src/cpu/scf/rhf.cpp
            src/cpu/scf/krhf.cpp
            src/cpu/scf/kuhf.cpp
            src/cpu/scf/gf2.cpp
            src/cpu/scf/rohf.cpp
            src/cpu/scf/rohf_stability.cpp
            src/cpu/scf/uhf.cpp
            src/cpu/scf/uhf_stability.cpp
            src/cpu/scf/ghf.cpp
            src/cpu/scf/complex_ghf.cpp
            src/cpu/scf/internal/complex_ghf.cpp
            src/cpu/scf/internal/spinor_jk.cpp
            src/cpu/scf/gks.cpp
            src/cpu/scf/internal/gks.cpp
            src/cpu/scf/dhf.cpp
            src/cpu/scf/internal/dhf.cpp
            src/cpu/scf/internal/dhf_attraction.cpp
            src/cpu/scf/internal/dhf_gaunt.cpp
            src/cpu/scf/internal/dhf_gradient.cpp
            src/cpu/scf/internal/dhf_jk.cpp
            src/cpu/scf/internal/dhf_ssss.cpp
            src/cpu/scf/rks.cpp
            src/cpu/scf/uks.cpp
            src/cpu/scf/roks.cpp
            src/cpu/scf/minao_data.cpp
            src/cpu/scf/internal/minao.cpp
            src/cpu/scf/grid.cpp
            src/cpu/scf/internal/integral_derivatives.cpp
            src/cpu/scf/internal/two_electron_gradient.cpp
            src/cpu/scf/internal/two_electron_fock_derivative.cpp
            src/cpu/scf/internal/two_electron_hessian.cpp
            src/cpu/scf/internal/cphf_pack.cpp
            src/cpu/scf/internal/ucphf_pack.cpp
            src/cpu/scf/internal/uhf_polarizability.cpp
            src/cpu/scf/internal/gradient.cpp
            src/cpu/scf/f12.cpp
            src/cpu/scf/mp2.cpp
            src/cpu/scf/npa.cpp
            src/cpu/scf/mp3.cpp
            src/cpu/scf/mp4.cpp
            src/cpu/scf/ccsd.cpp
            src/cpu/scf/internal/uccsd_cycle.cpp
            src/cpu/scf/internal/ueom_ea_ccsd.cpp
            src/cpu/scf/internal/ueom_ip.cpp
            src/cpu/scf/internal/unrestricted_gw.cpp
            src/cpu/scf/ccsd_spatial.cpp
            src/cpu/scf/internal/ccsd_density.cpp
            src/cpu/scf/internal/ccsd_lambda.cpp
            src/cpu/scf/internal/ccsd_t_gradient.cpp
            src/cpu/scf/ccsd_triples.cpp
            src/cpu/scf/eom_ee_ccsd.cpp
            src/cpu/scf/eom_ea_ccsd.cpp
            src/cpu/scf/eom_ip_ccsd.cpp
            src/cpu/scf/fci.cpp
            src/cpu/scf/dmet.cpp
            src/cpu/scf/casscf.cpp
            src/cpu/scf/internal/casci_gradient.cpp
            src/cpu/scf/internal/casscf_gradient.cpp
            src/cpu/scf/nevpt2.cpp
            src/cpu/scf/qd_nevpt2.cpp
            src/cpu/scf/internal/nevpt2_contractions.cpp
            src/cpu/scf/orbital_info_observer.cpp
            # Car–Parrinello dynamics: used by Gaussian SCF and by GPW, which
            # requires HF.
            src/cpu/electronic/cpmd.cpp
            # Molecular DFT-D3 (BJ); GPW zero damping uses the same sources. The
            # Grimme tables in core/dispersion are always compiled.
            src/cpu/gpw/internal/dftd3.cpp
            src/cpu/gpw/internal/ts_dispersion.cpp
            src/cpu/gpw/internal/xdm_dispersion.cpp
            src/cpu/gpw/internal/mbd_dispersion.cpp
            src/cpu/gpw/internal/hirshfeld_volumes.cpp
            src/cpu/scf/dftd3.cpp
            src/cpu/scf/d3_zero.cpp
            src/cpu/scf/gcp.cpp
            src/cpu/scf/xdm.cpp
            src/cpu/scf/dftd4.cpp
            # Selects the dispersion evaluator for forces, mp2_forces and
            # ccsd_forces.
            src/cpu/scf/internal/dispersion.cpp
            src/cpu/record/cube.cpp
            src/cpu/record/density_cube_writer.cpp
            src/cpu/record/orbital_cube_writer.cpp
            src/cpu/observe/mulliken.cpp
            # eval_density_grid calls scf::build_shell_list (basis_set.cpp above).
            src/cpu/observe/density.cpp
    )
    if(ATV_BUILD_GPU)
        target_sources(
            atomiverse
            PRIVATE
                src/cuda/observe/hirshfeld.cu
                src/cuda/scf/rhf.cu
                src/cuda/scf/rt_td.cu
                src/cuda/scf/rt_moments.cu
                src/cuda/observe/esp_charges.cu
                src/cuda/scf/rks.cu
                src/cuda/scf/lsda_grid.cu
                src/cuda/scf/lowdin.cu
                src/cuda/scf/d3_zero.cu
                src/cuda/scf/internal/ts_pairs.cu
                src/cuda/scf/internal/ts_grid.cu
                src/cuda/scf/internal/ts_response.cu
                src/cuda/scf/tkatchenko_scheffler.cu
                src/cuda/scf/mp2.cu
                src/cuda/scf/npa.cu
                src/cuda/scf/polar_response.cu
                src/cuda/scf/ccsd.cu
                src/cuda/scf/uccsd.cu
                src/cuda/scf/dftd4.cu
                src/cuda/scf/selected_ci.cu
                src/cuda/scf/adc.cu
                src/cuda/scf/tda.cu
                src/cuda/scf/rpa.cu
                src/cuda/scf/internal/tdhf_integrals.cu
                src/cuda/scf/eigen_solver.cu
                src/cuda/scf/convergence_check.cu
                src/cuda/scf/hf_control.cu
                src/cuda/scf/rhf_scf_cycle.cu
                src/cuda/scf/rhf_fock.cu
                src/cuda/scf/rhf_density.cu
                src/cuda/linalg/pulay.cu
                src/cuda/scf/diis_mixer.cu
                src/cuda/scf/device_forces.cu
                src/cuda/scf/device_integrals.cu
                src/cuda/scf/internal/point_charges.cu
                src/cuda/scf/hermite_integrals.cu
                src/cuda/scf/uhf.cu
                src/cuda/scf/tdhf.cu
                src/cuda/scf/delta_scf.cu
                src/cuda/scf/uhf_minao.cpp
                src/cuda/scf/uhf_guess.cu
                src/cuda/scf/uhf_scf_cycle.cu
                src/cuda/scf/uhf_fock.cu
                src/cuda/scf/uhf_density.cu
                src/cuda/scf/krhf.cu
                src/cuda/scf/kuhf.cu
                src/cuda/scf/xdm.cu
                src/cuda/scf/fci.cu
                src/cuda/scf/internal/krhf_fermi.cu
        )
        if(ATV_BUILD_CUDA)
            target_link_libraries(atomiverse PUBLIC CUDA::cufft)
        endif()
    endif()
    # Keep the separate operations at saturated Becke switches.
    set_property(
        SOURCE src/cpu/scf/grid.cpp
        APPEND
        PROPERTY COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>"
    )
    target_compile_definitions(atomiverse PUBLIC ATV_HAS_HF)
endif()

# Semilocal XC is shared by Gaussian SCF and plane waves; a PW-only
# product must not depend on enabling the Gaussian method domain.
if(ATV_BUILD_HF OR ATV_BUILD_PW)
    if(ATV_BUILD_GPU)
        target_sources(atomiverse PRIVATE src/cuda/xc/xc_lsda.cu)
        target_sources(atomiverse PRIVATE src/cuda/xc/xc_cam.cu)
    endif()
    target_sources(
        atomiverse
        PRIVATE
            src/cpu/xc/xc_functional.cpp
            src/cpu/xc/wb97m/kernel.cpp
            src/cpu/xc/xc_gga.cpp
            src/cpu/xc/pade.cpp
    )
    # Keep the reference rounding at density/sigma/tau endpoints.
    set_property(
        SOURCE src/cpu/xc/wb97m/kernel.cpp
        APPEND
        PROPERTY COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>"
    )
    # The generated kernels compute terms that not every spin case reads.
    set_property(
        SOURCE src/cpu/xc/wb97m/kernel.cpp
        APPEND
        PROPERTY
            COMPILE_OPTIONS
                "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wno-unused-variable;-Wno-unused-but-set-variable>"
    )
endif()

if(ATV_BUILD_GPW)
    if(NOT ATV_BUILD_HF)
        message(FATAL_ERROR "ATV_BUILD_GPW=ON requires ATV_BUILD_HF=ON (Gaussian SCF).")
    endif()
    if(NOT ATV_BUILD_PW)
        message(FATAL_ERROR "ATV_BUILD_GPW=ON requires ATV_BUILD_PW=ON (FFTW plane-wave stack).")
    endif()
    # GPW = Gaussian basis + density collocated on a uniform FFT grid +
    # analytic GTH pseudopotentials.
    target_sources(
        atomiverse
        PRIVATE
            src/cpu/gpw/internal/local_pp.cpp
            src/cpu/gpw/gapw_augmentation.cpp
            src/cpu/gpw/gapw_rks.cpp
            src/cpu/gpw/gaussian_basis.cpp
            src/cpu/gpw/internal/gth_integrals.cpp
            src/cpu/gpw/internal/ot.cpp
            src/cpu/gpw/internal/collocate.cpp
            src/cpu/gpw/internal/multigrid.cpp
            src/cpu/gpw/internal/xc_grid.cpp
            src/cpu/gpw/internal/gapw_ks.cpp
            src/cpu/gpw/internal/gapw_projection.cpp
            src/cpu/gpw/internal/gapw_xc.cpp
            src/cpu/gpw/internal/one_electron.cpp
        # The propagators of GPWEvaluator (cpu/electronic/) and the D3 engine
        # are in the always-on and HF source lists.
    )
    # PW supplies FFTW through fftw3_stub.
    target_sources(
        atomiverse
        PRIVATE
            src/cpu/gpw/internal/fft_cache.cpp
            # Nonlocal grid correlation uses GPW FFTs and compressed kernels,
            # not the molecular dispersion path shared with Gaussian SCF.
            src/cpu/gpw/internal/vdw_df.cpp
            src/cpu/gpw/internal/vdw_df_kernel_data.cpp
            src/cpu/gpw/internal/vv10.cpp
            src/cpu/gpw/internal/rvv10.cpp
            src/cpu/gpw/internal/rvv10_kernel_data.cpp
            src/cpu/gpw/internal/poisson_fft.cpp
            src/cpu/gpw/internal/grid_fft.cpp
            src/cpu/gpw/internal/xc_grid_gga.cpp
            src/cpu/gpw/internal/mt_poisson.cpp
            src/cpu/gpw/internal/kpoints.cpp
            src/cpu/gpw/internal/gamma_matrices.cpp
            src/cpu/gpw/internal/gamma_scf.cpp
            src/cpu/gpw/internal/gpw_geometry.cpp
            src/cpu/gpw/internal/kpoint_scf.cpp
            src/cpu/gpw/internal/plus_u_shells.cpp
            src/cpu/gpw/internal/shell_projection.cpp
            src/cpu/gpw/internal/spin_densities.cpp
            src/cpu/gpw/internal/ks_grid_build.cpp
            src/cpu/gpw/internal/product_collint.cpp
            src/cpu/gpw/gpw_parameters.cpp
            src/cpu/gpw/internal/geometry_dispersion.cpp
            src/cpu/gpw/internal/xdm_moments.cpp
            src/cpu/gpw/gpw.cpp
            src/cpu/gpw/internal/occupied_links.cpp
            src/cpu/gpw/internal/periodic_d2.cpp
            src/cpu/gpw/bands_dos.cpp
            src/cpu/gpw/periodic_wannier.cpp
            src/cpu/gpw/berry_polarization.cpp
            src/cpu/gpw/internal/gpw_forces.cpp
            src/cpu/gpw/internal/gpw_stress.cpp
            src/cpu/gpw/internal/correlation.cpp
            src/cpu/gpw/correlation.cpp
            src/cpu/gpw/gpw_evaluator.cpp
    )
    # CUDA GPW: Γ-point Poisson/FFT, LDA and closed-shell PBE grids, and
    # multigrid collocation and integration of product densities.
    if(ATV_BUILD_GPU)
        target_sources(
            atomiverse
            PRIVATE
                src/cuda/gpw/internal/poisson_fft.cu
                src/cuda/xc/xc_pade.cu
                src/cuda/gpw/internal/product_collocate.cu
                src/cuda/gpw/internal/product_integrate.cu
                src/cuda/gpw/internal/spectral_fft.cu
                src/cuda/gpw/internal/multigrid_transfer.cu
                src/cuda/gpw/internal/ks_chain.cu
                src/cuda/gpw/internal/gpw_forces.cu
                src/cuda/gpw/internal/periodic_d2.cu
                src/cuda/gpw/internal/ao_diis_eigen.cu
                src/cuda/gpw/internal/product_weight_pack.cu
                src/cuda/gpw/internal/kpoint_collocate.cu
                src/cuda/gpw/internal/kpoint_integrate.cu
                src/cuda/gpw/internal/kpoint_diis_eigen.cu
                src/cuda/gpw/internal/kpoint_stvnl.cu
                src/cuda/gpw/gpw.cu
        )
        if(ATV_BUILD_CUDA)
            target_link_libraries(atomiverse PUBLIC CUDA::cufft)
        endif()
        message(
            STATUS
            "GPW: CUDA Γ Poisson + Padé/PBE KS chain + multigrid + public GpwDft product enabled"
        )
    endif()
    # vdW-DF kernel tables ship zlib-compressed (float32); inflate at first use.
    find_package(ZLIB REQUIRED)
    target_link_libraries(atomiverse PUBLIC ZLIB::ZLIB)
    target_compile_definitions(atomiverse PUBLIC ATV_HAS_GPW)
endif()

if(ATV_BUILD_PW)
    # $FFTW3_ROOT / $FFTW_ROOT come from the HPC buildenv Lmod modules
    # (no hardcoded paths); homebrew/usr-local hints cover macOS.
    find_library(
        FFTW3_LIB
        fftw3
        HINTS
            $ENV{FFTW3_ROOT}/lib
            $ENV{FFTW3_ROOT}/lib64
            $ENV{FFTW_ROOT}/lib
            $ENV{FFTW_ROOT}/lib64
            /opt/homebrew/opt/fftw/lib
            /usr/local/lib
    )
    find_path(
        FFTW3_INC
        fftw3.h
        HINTS
            $ENV{FFTW3_ROOT}/include
            $ENV{FFTW_ROOT}/include
            /opt/homebrew/opt/fftw/include
            /usr/local/include
    )
    if(NOT FFTW3_LIB OR NOT FFTW3_INC)
        message(
            FATAL_ERROR
            "FFTW3 required for ATV_BUILD_PW but not found. "
            "Install it (apt: libfftw3-dev, brew: fftw) or "
            "set FFTW3_ROOT."
        )
    endif()
    add_library(fftw3_stub INTERFACE)
    target_link_libraries(fftw3_stub INTERFACE ${FFTW3_LIB})
    target_include_directories(fftw3_stub INTERFACE ${FFTW3_INC})

    target_sources(
        atomiverse
        PRIVATE
            src/cpu/planewave/internal/g_vector.cpp
            src/cpu/planewave/internal/fft.cpp
            src/cpu/planewave/internal/upf_reader.cpp
            src/cpu/planewave/internal/nc_potential.cpp
            src/cpu/planewave/norm_conserving_potential.cpp
            # Analytic GTH pseudopotentials, shared with GPW, which requires PW.
            # The file includes only its own table header.
            src/cpu/gpw/gth_potential.cpp
            src/cpu/planewave/internal/gth_radial.cpp
            src/cpu/planewave/internal/ewald.cpp
            src/cpu/planewave/internal/pw_setup.cpp
            src/cpu/planewave/internal/core_correction.cpp
            src/cpu/planewave/internal/pw_radial_derivatives.cpp
            src/cpu/planewave/internal/frozen_operator_virial.cpp
            src/cpu/planewave/internal/frozen_functional_virial.cpp
            src/cpu/planewave/internal/pw_final_state.cpp
            src/cpu/planewave/internal/ground_state.cpp
            src/cpu/planewave/internal/pw_forces.cpp
            src/cpu/planewave/internal/pw_stress.cpp
            src/cpu/planewave/internal/dispersion_term.cpp
            src/cpu/planewave/internal/ts_dispersion.cpp
            src/cpu/planewave/internal/periodic_d2.cpp
            src/cpu/planewave/internal/periodic_d3.cpp
            src/cpu/planewave/internal/dfpt.cpp
            src/cpu/planewave/internal/metallic_response.cpp
            src/cpu/planewave/internal/pw_subspace.cpp
            src/cpu/planewave/internal/poisson.cpp
            src/cpu/planewave/internal/xc_builder.cpp
            src/cpu/planewave/internal/veff_builder.cpp
            src/cpu/planewave/internal/davidson.cpp
            src/cpu/planewave/internal/translation_predictor.cpp
            src/cpu/planewave/internal/paw_augmentation.cpp
            src/cpu/planewave/internal/paw_one_center.cpp
            src/cpu/planewave/internal/paw_overlap.cpp
            src/cpu/planewave/internal/wave_fft.cpp
            src/cpu/planewave/internal/density_builder.cpp
            src/cpu/planewave/internal/convergence.cpp
            src/cpu/planewave/internal/occupied_overlap.cpp
            src/cpu/electronic/berry_phase.cpp
            src/cpu/electronic/smearing.cpp
            src/cpu/electronic/wannier_localization.cpp
            src/cpu/planewave/internal/restricted_bands.cpp
            src/cpu/planewave/pw.cpp
            src/cpu/planewave/pw_parameters.cpp
            src/cpu/planewave/bands_dos.cpp
            src/cpu/planewave/internal/lowdin_projection.cpp
            src/cpu/planewave/projected_bands.cpp
            src/cpu/planewave/dfpt_phonon.cpp
            src/cpu/planewave/berry_polarization.cpp
            src/cpu/planewave/periodic_wannier.cpp
    )
    # Public DFPT phonons use supercell construction, the band path and IFC
    # Fourier assembly even when the optional vibration product is disabled.
    if(NOT ATV_BUILD_VIB)
        target_sources(
            atomiverse
            PRIVATE
                src/cpu/electronic/spectrum.cpp
                src/cpu/vibration/supercell.cpp
                src/cpu/vibration/phonon_dispersion.cpp
        )
    endif()
    target_link_libraries(
        atomiverse
        PUBLIC $<BUILD_INTERFACE:fftw3_stub> $<INSTALL_INTERFACE:Atomiverse::fftw>
    )
    target_compile_definitions(atomiverse PUBLIC ATV_HAS_PW)

    # CUDA plane-wave backend — device-resident kernels mirroring the CPU
    # pw module (cuFFT FFT layer, G-space Hartree solver, sparse-G ↔ dense
    # grid bridge, LDA/PBE XC and Veff stages) plus the full pw SCF band
    # solver (cuFFT + cuBLAS Davidson). Only built when CUDA is enabled.
    if(ATV_BUILD_GPU)
        target_sources(
            atomiverse
            PRIVATE
                src/cuda/planewave/internal/fft.cu
                src/cuda/planewave/internal/poisson.cu
                src/cuda/planewave/internal/grid_map.cu
                src/cuda/xc/xc_pbe.cu
                src/cuda/xc/internal/pbe_spin_grid.cu
                src/cuda/planewave/internal/veff.cu
                src/cuda/planewave/internal/device_solver.cu
                src/cuda/planewave/internal/frozen_operator_virial.cu
                src/cuda/planewave/internal/xc_frozen_virial.cu
                src/cuda/planewave/internal/frozen_functional_virial.cu
                src/cuda/planewave/internal/device_density.cu
                src/cuda/planewave/internal/pw_forces.cu
                src/cuda/planewave/internal/pw_stress.cu
                src/cuda/planewave/internal/periodic_dispersion.cu
                src/cuda/planewave/internal/ts_dispersion.cu
                src/cuda/planewave/pw.cu
        )
        # Keep the low-density endpoint partials without changing native PBE.
        set_property(
            SOURCE src/cuda/xc/internal/pbe_spin_grid.cu
            APPEND
            PROPERTY COMPILE_OPTIONS "$<$<CUDA_COMPILER_ID:NVIDIA>:--fmad=false>"
        )
        if(ATV_BUILD_CUDA)
            target_link_libraries(atomiverse PUBLIC CUDA::cufft)
        endif()
    endif()
endif()

if(ATV_BUILD_KSPACE)
    # CPU PME needs FFTW3 (shared `fftw3_stub` with the PW module).
    if(NOT TARGET fftw3_stub)
        find_library(
            FFTW3_LIB
            fftw3
            HINTS $ENV{FFTW3_ROOT}/lib $ENV{FFTW_ROOT}/lib /opt/homebrew/opt/fftw/lib /usr/local/lib
        )
        find_path(
            FFTW3_INC
            fftw3.h
            HINTS
                $ENV{FFTW3_ROOT}/include
                $ENV{FFTW_ROOT}/include
                /opt/homebrew/opt/fftw/include
                /usr/local/include
        )
        if(NOT FFTW3_LIB OR NOT FFTW3_INC)
            message(FATAL_ERROR "FFTW3 required for ATV_BUILD_KSPACE but not found.")
        endif()
        add_library(fftw3_stub INTERFACE)
        target_link_libraries(fftw3_stub INTERFACE ${FFTW3_LIB})
        target_include_directories(fftw3_stub INTERFACE ${FFTW3_INC})
    endif()
    target_link_libraries(
        atomiverse
        PUBLIC $<BUILD_INTERFACE:fftw3_stub> $<INSTALL_INTERFACE:Atomiverse::fftw>
    )
    target_compile_definitions(atomiverse PUBLIC ATV_HAS_KSPACE)
    # CUDA PME (cuFFT) — only when the CUDA backend is also enabled.
    if(ATV_BUILD_CUDA)
        target_link_libraries(atomiverse PUBLIC CUDA::cufft)
    endif()
endif()

# Optional FFTW3 OpenMP threading for every CPU FFT (GPW grids, PPPM/PME
# meshes). fftw_plan_with_nthreads is global, so the one
# `cpu::device::ensure_fft_threads()` before the first plan threads all
# of them. Link libfftw3_omp if present.
if(TARGET fftw3_stub)
    find_library(
        FFTW3_OMP_LIB
        fftw3_omp
        HINTS $ENV{FFTW3_ROOT}/lib $ENV{FFTW3_ROOT}/lib64 $ENV{FFTW_ROOT}/lib $ENV{FFTW_ROOT}/lib64
    )
    if(FFTW3_OMP_LIB AND OpenMP_CXX_FOUND)
        target_link_libraries(
            atomiverse
            PUBLIC
                $<BUILD_INTERFACE:${FFTW3_OMP_LIB}>
                $<INSTALL_INTERFACE:Atomiverse::fftw_omp>
                OpenMP::OpenMP_CXX
        )
        target_compile_definitions(atomiverse PUBLIC ATV_FFT_THREADS)
        message(STATUS "FFTW3 OpenMP threading enabled (${FFTW3_OMP_LIB})")
    endif()
endif()

# Optional libxc for the test targets under tests/cpu/xc/oracle/. The
# library itself never links libxc.
if(ATV_BUILD_XC_ORACLE)
    # No version in find_package: libxc's SameMajorVersion rule would reject
    # every newer major. The minimum is checked below.
    find_package(Libxc CONFIG QUIET)
    if(NOT Libxc_FOUND OR Libxc_VERSION VERSION_LESS 6.0)
        message(
            FATAL_ERROR
            "\nATV_BUILD_XC_ORACLE=ON but libxc >= 6 was not found "
            "(found: ${Libxc_VERSION}).\n"
            "Install libxc 6+ on the build host:\n"
            "  macOS:  brew install libxc\n"
            "  Linux:  apt install libxc-dev\n"
            "No FetchContent fallback is provided -- libxc is a test-only "
            "oracle and must be installed system-wide to exercise the XC "
            "parity tests.\n"
        )
    endif()
    message(STATUS "libxc test oracle enabled: ${Libxc_VERSION} (${Libxc_DIR})")
endif()

function(atv_mark_hip_sources)
    if(ATV_BUILD_HIP)
        foreach(src IN LISTS ARGN)
            if(src MATCHES "\\.cu$")
                set_source_files_properties(${src} PROPERTIES LANGUAGE HIP)
            endif()
        endforeach()
    endif()
endfunction()
if(ATV_BUILD_GPU AND ATV_BUILD_VIB AND ATV_BUILD_POTENTIALS)
    target_sources(atomiverse PRIVATE src/cuda/vibration/hessian.cu)
endif()
get_target_property(_atv_sources atomiverse SOURCES)
atv_mark_hip_sources(${_atv_sources})

if(ATV_BUILD_CUDA)
    # Conditional graphs.
    find_package(CUDAToolkit 12.4 REQUIRED)
endif()
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)

# FindBLAS supplies the library but no CBLAS header usage requirement.
# Gaussian CDIIS and density products use the vendor C API.
set(_atv_cblas_hints)
foreach(_atv_blas_library IN LISTS BLAS_LIBRARIES)
    if(_atv_blas_library MATCHES "\\.framework$")
        list(APPEND _atv_cblas_hints "${_atv_blas_library}/Frameworks/vecLib.framework/Headers")
    elseif(IS_ABSOLUTE "${_atv_blas_library}")
        get_filename_component(_atv_blas_directory "${_atv_blas_library}" DIRECTORY)
        list(APPEND _atv_cblas_hints "${_atv_blas_directory}/../include")
    endif()
endforeach()
# Look beside the library first: on macOS the default search starts in the system
# frameworks and would pair the header of Accelerate with another library.
find_path(
    ATV_CBLAS_INCLUDE_DIR
    NAMES cblas.h
    HINTS ${_atv_cblas_hints} "$ENV{OPENBLAS_ROOT}/include"
    PATH_SUFFIXES openblas
    NO_DEFAULT_PATH
)
find_path(ATV_CBLAS_INCLUDE_DIR NAMES cblas.h PATH_SUFFIXES openblas REQUIRED)

# ── The Python extension must not use an OpenMP-flavour BLAS ────────
# An OpenBLAS built with USE_OPENMP hangs in threaded `dgemm` once it is
# loaded with dlopen into CPython; in a statically linked executable it
# works. The hang is silent, so warn here. The pthread and sequential
# flavours are safe, e.g.
#   -DBLAS_LIBRARIES=<prefix>/pthread/lp64/lib/libopenblas.so
#   -DLAPACK_LIBRARIES=<prefix>/pthread/lp64/lib/libopenblas.so
# An OpenMP flavour is recognised by its link to libgomp/libomp, not by its
# path.
if(ATV_BUILD_PYTHON AND BLAS_LIBRARIES)
    list(GET BLAS_LIBRARIES 0 _atv_blas_first)
    if(EXISTS "${_atv_blas_first}")
        execute_process(
            COMMAND ldd "${_atv_blas_first}"
            OUTPUT_VARIABLE _atv_blas_ldd
            ERROR_QUIET
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        if(_atv_blas_ldd MATCHES "libgomp|libomp\\.so|libiomp5")
            message(
                WARNING
                "ATV_BUILD_PYTHON is ON and BLAS '${_atv_blas_first}' is an "
                "OpenMP-threaded build (it links libgomp/libomp). Such a "
                "BLAS deadlocks in threaded GEMM when dlopen'ed into "
                "CPython — the extension will HANG on any system large "
                "enough to cross the BLAS threading threshold. Point "
                "BLAS_LIBRARIES/LAPACK_LIBRARIES at the pthread or "
                "sequential flavour instead."
            )
        endif()
    endif()
endif()

if(ATV_BUILD_GPU)
    target_include_directories(atomiverse PRIVATE src/cuda/neighbor)
endif()
if(ATV_BUILD_HF)
    # Append the specialized cache workers to preserve the existing source order.
    target_sources(
        atomiverse
        PRIVATE
            src/cpu/scf/internal/exact_jk_dense_cache.cpp
            src/cpu/scf/internal/exact_jk_screened_symmetric_cache.cpp
    )
endif()
include(GNUInstallDirs)
target_include_directories(
    atomiverse
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_include_directories(atomiverse PRIVATE ${ATV_CBLAS_INCLUDE_DIR})
target_compile_features(atomiverse PUBLIC cxx_std_20)
target_link_libraries(
    atomiverse
    PUBLIC xtensor xtensor-blas xsimd spdlog::spdlog LAPACK::LAPACK BLAS::BLAS
)

# xsimd is linked for direct use in the ERI loops (native_integrals.cpp).
# Do not define XTENSOR_USE_XSIMD: `reshape_view(<lazy expression>, {G,1})`,
# used in cpu/scf/xc_grid_engine.h, does not compile with it
# (xtensor-stack/xtensor#2929).
#
# "native" enables NEON on ARM64 and AVX2/AVX-512 on x86-64, for the CPU that
# builds. A build that moves to other CPUs, such as a container image, names an
# older one. NVCC must not see the flag.
set(ATV_CPU_ARCH "native" CACHE STRING "CPU that the C++ code is compiled for (-march)")
target_compile_options(atomiverse PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=${ATV_CPU_ARCH}>)

# Floating point is strict: no -ffast-math for the library. A force kernel
# may opt in alone, through set_source_files_properties, when a measured gain
# is recorded here and its NVE energies still agree to 1e-12 (relative).
# Never opt in an integrator or a thermostat: reordered sums break the time
# reversibility of velocity Verlet and the conserved quantity of Nosé–Hoover.

# clang contracts products and sums across statements in device code. Near a planar
# improper, and for a force that cancels, the CPU's value then differs beyond 1e-9.
if(ATV_BUILD_HIP)
    set_source_files_properties(
        src/cuda/potentials/periodic_torsion.cu
        src/cuda/semiempirical/dftb0.cu
        src/cuda/semiempirical/dftb2.cu
        PROPERTIES COMPILE_OPTIONS -ffp-contract=off
    )
endif()

# Export the same fmt mode for consumers of the public logging headers.
if(APPLE AND CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    target_compile_definitions(atomiverse PUBLIC FMT_USE_CONSTEVAL=0)
endif()
if(ATV_BUILD_CUDA)
    # NVTX v3 (cuda/device/nvtx.cuh) is header-only from the toolkit include
    # directory and loads its tool with dlopen.
    target_link_libraries(
        atomiverse
        PUBLIC CUDA::cuda_driver CUDA::cublas CUDA::cusolver ${CMAKE_DL_LIBS}
    )
    # Resolve the library device code here so client kernels can load without
    # JIT-compiling the entire engine on a newer GPU.
    set_target_properties(
        atomiverse
        PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
    target_compile_definitions(atomiverse PUBLIC ATV_HAS_CUDA)
elseif(ATV_BUILD_HIP)
    find_package(hip REQUIRED)
    find_package(hipblas REQUIRED)
    find_package(hipsolver REQUIRED)
    find_package(rocsolver REQUIRED)
    find_package(hipfft REQUIRED)
    find_package(hipcub REQUIRED)
    find_package(rocprim REQUIRED)
    find_package(rocthrust REQUIRED)
    find_package(hiprand REQUIRED)
    # CMake HIP language supplies the device runtime for HIP translation units.
    target_link_libraries(
        atomiverse
        PUBLIC
            hip::host
            roc::hipblas
            roc::hipsolver
            roc::rocsolver
            hip::hipfft
            roc::rocprim
            hip::hiprand
    )
    # GCC before 14 leaves the constraints of a template out of its symbol; clang 18 does not.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 14)
        target_compile_options(atomiverse PUBLIC "$<$<COMPILE_LANGUAGE:HIP>:-fclang-abi-compat=17>")
    endif()
    # nvcc includes its runtime header in every CUDA source; do the same here.
    target_compile_options(
        atomiverse
        PUBLIC
            "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-include atomiverse/cuda/device/compat/cuda_runtime.h>"
    )
    # These libraries are header-only. Their ROCm 6.3 targets otherwise
    # propagate hip::device's -x hip to ordinary C++ translation units.
    target_include_directories(
        atomiverse
        SYSTEM
        PUBLIC
            $<TARGET_PROPERTY:hip::hipcub,INTERFACE_INCLUDE_DIRECTORIES>
            $<TARGET_PROPERTY:roc::rocthrust,INTERFACE_INCLUDE_DIRECTORIES>
    )
    target_compile_definitions(
        atomiverse
        PUBLIC
            ATV_HAS_CUDA
            ATV_GPU_HIP
            HIP_ENABLE_WARP_SYNC_BUILTINS
            ROCM_MATHLIBS_API_USE_HIP_COMPLEX
    )
endif()
target_compile_definitions(atomiverse PUBLIC ${ATV_CUDA_PRECISION_DEFINE})

# CPU/shared tiered precision (core/precision.h). Accumulators are always
# double and intentionally not configurable here.
target_compile_definitions(
    atomiverse
    PUBLIC ATV_REAL_STORAGE_TYPE=${ATV_REAL_STORAGE} ATV_REAL_WORK_TYPE=${ATV_REAL_WORK}
)
if(ATV_ID_SIZE STREQUAL "bigbig")
    target_compile_definitions(atomiverse PUBLIC ATV_ID_BIGBIG)
endif()
target_compile_definitions(atomiverse PUBLIC ATV_CAPTURE_BUFFER_BYTES=${ATV_CAPTURE_BUFFER_BYTES})

if(OpenMP_CXX_FOUND)
    target_link_libraries(atomiverse PUBLIC OpenMP::OpenMP_CXX)
endif()

if(ATV_USE_MPI)
    target_link_libraries(atomiverse PUBLIC MPI::MPI_CXX)
    target_compile_definitions(atomiverse PUBLIC ATV_HAS_MPI)
endif()

# ── molpy CXX (only when products derived ATV_BUILD_MOLPY) ──
if(ATV_BUILD_MOLPY)
    FetchContent_Declare(
        Corrosion
        URL
            https://github.com/corrosion-rs/corrosion/archive/1499b14e4906a2890f5cee1547c8848db261753d.tar.gz # v0.6.1
        URL_HASH SHA256=68556a48c0b00264565e158935dc3f1e7656f06e9a2837fd49612f41dbac7ab8
    )
    FetchContent_MakeAvailable(Corrosion)
    # The molpy repository ships its C++ bridge in molcxx/.
    corrosion_import_crate(
        MANIFEST_PATH "${ATV_MOLPY_PATH}/molcxx/Cargo.toml"
        CRATES molcrafts-molcxx
    )
    # molpy-core hardcodes F = f64.  Bridge always uses double.
    # Package is `molcrafts-molcxx` in Cargo.toml, but `[lib] name` is
    # `molcxx` -- corrosion exposes the target under the lib name.
    corrosion_add_cxxbridge(molpy_cxx
        CRATE molcxx
        FILES bridge.rs
    )

    # corrosion v0.6.1: mark generated cxxbridge outputs GENERATED (CMP0118).
    if(POLICY CMP0118)
        cmake_policy(SET CMP0118 NEW)
    endif()
    set(_molpy_cxx_gen_dir "${CMAKE_BINARY_DIR}/corrosion_generated/cxxbridge/molpy_cxx")
    set_source_files_properties(
        "${_molpy_cxx_gen_dir}/include/rust/cxx.h"
        "${_molpy_cxx_gen_dir}/include/molpy_cxx/src/bridge.rs.h"
        "${_molpy_cxx_gen_dir}/src/bridge.rs.cc"
        PROPERTIES GENERATED TRUE
    )

    target_link_libraries(
        atomiverse
        PUBLIC $<BUILD_INTERFACE:molpy_cxx> $<INSTALL_INTERFACE:Atomiverse::molpy_cxx>
    )
    # Headers gate their molrs::FrameRef convenience overloads on this
    # (md.h / minimize.h / evaluate.h compile molpy-free without it).
    target_compile_definitions(atomiverse PUBLIC ATV_HAS_MOLPY)
endif()

include(cmake/AtvModules.cmake)
atv_split_into_modules(atomiverse)

# ── Python bindings (nanobind) ──
# When built via scikit-build-core (pip install), nanobind is installed into
# the build venv before CMake runs, so find_package(nanobind) resolves via
# `python -m nanobind --cmake_dir`.  For standalone cmake builds, nanobind
# must be installed in the active Python environment (pip install nanobind).
if(ATV_BUILD_PYTHON)
    find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)

    # Locate nanobind from the active Python environment
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE NB_CMAKE_DIR
        RESULT_VARIABLE NB_RESULT
    )
    if(NOT NB_RESULT EQUAL 0)
        message(
            FATAL_ERROR
            "nanobind not found in Python environment. "
            "Run: pip install nanobind>=2.4"
        )
    endif()
    list(APPEND CMAKE_PREFIX_PATH "${NB_CMAKE_DIR}")
    find_package(nanobind CONFIG REQUIRED)

    set(_ATV_NB_SRCS python/src/bindings/bind.cpp)
    if(ATV_BUILD_PATH)
        list(APPEND _ATV_NB_SRCS python/src/bindings/bind_bias.cpp)
    endif()
    if(ATV_BUILD_POTENTIALS)
        list(APPEND _ATV_NB_SRCS python/src/bindings/bind_potentials.cpp)
    endif()
    if(ATV_BUILD_MD)
        list(APPEND _ATV_NB_SRCS python/src/bindings/bind_md.cpp)
        if(ATV_BUILD_PATH)
            list(APPEND _ATV_NB_SRCS python/src/bindings/bind_remd.cpp)
            list(APPEND _ATV_NB_SRCS python/src/bindings/bind_pimd.cpp)
            list(APPEND _ATV_NB_SRCS python/src/bindings/bind_rpmd.cpp)
            list(APPEND _ATV_NB_SRCS python/src/bindings/bind_hremd.cpp)
            list(APPEND _ATV_NB_SRCS python/src/bindings/bind_rest2.cpp)
        endif()
    endif()
    if(ATV_BUILD_MC)
        list(APPEND _ATV_NB_SRCS python/src/bindings/bind_mc.cpp)
    endif()
    if(ATV_BUILD_MINIMIZER)
        list(APPEND _ATV_NB_SRCS python/src/bindings/bind_minimizer.cpp)
    endif()
    if(ATV_BUILD_PATH)
        list(APPEND _ATV_NB_SRCS python/src/bindings/bind_path.cpp)
        if(ATV_BUILD_GPU AND ATV_BUILD_POTENTIALS)
            list(APPEND _ATV_NB_SRCS python/src/bindings/bind_cuda_string.cu)
        endif()
    endif()
    if(ATV_BUILD_VIB)
        list(
            APPEND _ATV_NB_SRCS
            python/src/bindings/bind_vib.cpp
            python/src/bindings/bind_phonon.cpp
        )
        if(ATV_BUILD_GPU AND ATV_BUILD_POTENTIALS)
            list(APPEND _ATV_NB_SRCS python/src/bindings/bind_cuda_vib.cu)
        endif()
    endif()
    if(ATV_BUILD_FEM)
        list(APPEND _ATV_NB_SRCS python/src/bindings/bind_fem.cpp)
        if(ATV_BUILD_MD)
            list(APPEND _ATV_NB_SRCS python/src/bindings/bind_continuum.cpp)
        endif()
    endif()
    if(ATV_BUILD_GPW)
        list(APPEND _ATV_NB_SRCS python/src/bindings/bind_gpw.cpp)
    endif()
    if(ATV_BUILD_PW)
        list(APPEND _ATV_NB_SRCS python/src/bindings/bind_pw.cpp)
        if(ATV_BUILD_GPU)
            list(APPEND _ATV_NB_SRCS python/src/bindings/bind_cuda_xc.cu)
        endif()
    endif()
    if(ATV_BUILD_HF OR ATV_BUILD_PW)
        list(APPEND _ATV_NB_SRCS python/src/bindings/bind_xc.cpp)
    endif()
    if(ATV_BUILD_SEMIEMPIRICAL)
        file(
            GLOB _ATV_NB_SEMIEMPIRICAL
            CONFIGURE_DEPENDS
            "${CMAKE_SOURCE_DIR}/python/src/bindings/semiempirical/*.cpp"
        )
        list(
            APPEND _ATV_NB_SRCS
            python/src/bindings/bind_semiempirical.cpp
            ${_ATV_NB_SEMIEMPIRICAL}
        )
    endif()
    # CUDA Evaluate / MD / Minimize handles. Semiempirical is one client,
    # not the gate (bind.cpp mirrors this condition).
    if(
        ATV_BUILD_GPU
        AND (
            ATV_BUILD_SEMIEMPIRICAL
            OR ATV_BUILD_MD
            OR ATV_BUILD_MINIMIZER
            OR (ATV_BUILD_POTENTIALS AND ATV_BUILD_EVALUATE)
        )
    )
        list(APPEND _ATV_NB_SRCS python/src/bindings/bind_cuda.cu)
    endif()
    if(ATV_BUILD_HF)
        list(APPEND _ATV_NB_SRCS python/src/bindings/bind_scf.cpp)
        if(ATV_BUILD_GPU)
            list(APPEND _ATV_NB_SRCS python/src/bindings/bind_cuda_scf.cu)
        endif()
    endif()
    atv_mark_hip_sources(${_ATV_NB_SRCS})
    nanobind_add_module(_atomiverse NB_SUPPRESS_WARNINGS ${_ATV_NB_SRCS})
    # The library of nanobind is built in this directory and would get the warnings of this project.
    target_compile_options(nanobind-static PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-w>)
    if(ATV_BUILD_HF)
        set_property(
            SOURCE python/src/bindings/bind_scf.cpp
            APPEND
            PROPERTY
                COMPILE_DEFINITIONS
                    ATV_HF_CXX_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
                    ATV_HF_CXX_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}"
                    ATV_HF_CXX_COMPILER_PATH="${CMAKE_CXX_COMPILER}"
        )
    endif()
    target_link_libraries(_atomiverse PRIVATE atomiverse)
    target_include_directories(_atomiverse PRIVATE include python/src/bindings)
    # The source revision the extension is built from (git checkout, or
    # the `.atv-source-commit` a copy without .git carries), re-read on
    # every build: `_atomiverse.__git_commit__` / `__git_dirty__`.
    set(_atv_stamp_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/stamp")
    add_custom_target(
        atv_source_stamp
        COMMAND
            "${CMAKE_COMMAND}" -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
            -DOUTPUT=${_atv_stamp_dir}/atv_source_stamp.h -P
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/AtvSourceStamp.cmake"
        BYPRODUCTS "${_atv_stamp_dir}/atv_source_stamp.h"
        COMMENT "Stamping the source revision"
        VERBATIM
    )
    add_dependencies(_atomiverse atv_source_stamp)
    target_include_directories(_atomiverse PRIVATE "${_atv_stamp_dir}")

    # ── Pin the extension to the BLAS it was linked against ────────
    # All OpenBLAS flavours share the soname `libopenblas.so.0`, so the first
    # directory in the DT_RPATH of the extension picks the one that is loaded,
    # before LD_LIBRARY_PATH. CMake fills the RPATH from the compiler's
    # implicit link path, which may hold the OpenMP flavour that hangs in
    # CPython (see find_package(BLAS) above). Put the directory of the linked
    # BLAS first.
    if(BLAS_LIBRARIES)
        list(GET BLAS_LIBRARIES 0 _atv_py_blas)
        if(EXISTS "${_atv_py_blas}")
            get_filename_component(_atv_py_blas_dir "${_atv_py_blas}" DIRECTORY)
            # BUILD_RPATH would come after the implicit link directories;
            # LINK_OPTIONS come before the rpath flags of CMake.
            if(APPLE)
                # Let CMake manage Mach-O paths at both build and install
                # time; a manual linker rpath is otherwise added twice by
                # install_name_tool during installation.
                set_property(TARGET _atomiverse APPEND PROPERTY BUILD_RPATH "${_atv_py_blas_dir}")
            else()
                target_link_options(_atomiverse PRIVATE "LINKER:-rpath,${_atv_py_blas_dir}")
            endif()
            set_property(TARGET _atomiverse APPEND PROPERTY INSTALL_RPATH "${_atv_py_blas_dir}")
            message(STATUS "python extension BLAS rpath: ${_atv_py_blas_dir}")
        endif()
    endif()
    if(ATV_BUILD_PW)
        target_link_libraries(_atomiverse PRIVATE ${FFTW3_LIB})
    endif()
    install(TARGETS _atomiverse LIBRARY DESTINATION atomiverse COMPONENT python)

    # The signatures of the extension for type checkers and editors, beside
    # it. The private names are in it because the package itself uses them.
    if(ATV_BUILD_GPU)
        # Writing them imports the extension, which needs the GPU driver. A
        # machine that only compiles may have none, so do it at installation
        # and go on without them there.
        nanobind_add_stub(
            atv_python_stub
            INSTALL_TIME
            INCLUDE_PRIVATE
            COMPONENT python
            MODULE _atomiverse
            PYTHON_PATH atomiverse
            OUTPUT atomiverse/_atomiverse.pyi
        )
    else()
        nanobind_add_stub(
            atv_python_stub
            INCLUDE_PRIVATE
            MODULE _atomiverse
            PYTHON_PATH $<TARGET_FILE_DIR:_atomiverse>
            OUTPUT _atomiverse.pyi
            DEPENDS _atomiverse
        )
        install(
            FILES "${CMAKE_CURRENT_BINARY_DIR}/_atomiverse.pyi"
            DESTINATION atomiverse
            COMPONENT python
        )
    endif()

    # The configuration this extension was compiled with, shipped beside
    # it so `python -m atomiverse status` reports the installed build.
    set(_atv_build_info "")
    foreach(
        _atv_key
        IN
        ITEMS
            ATV_BUILD_MD
            ATV_BUILD_MINIMIZER
            ATV_BUILD_MC
            ATV_BUILD_EVALUATE
            ATV_BUILD_VIB
            ATV_BUILD_FEM
            ATV_BUILD_PATH
            ATV_BUILD_HF
            ATV_BUILD_PW
            ATV_BUILD_GPW
            ATV_BUILD_SEMIEMPIRICAL
            ATV_BUILD_CUDA
            ATV_BUILD_HIP
            ATV_BUILD_KSPACE
            ATV_BUILD_CLASS2
            ATV_BUILD_POTENTIALS
            ATV_BUILD_NEIGHBOR
            ATV_USE_MPI
            ATV_REAL_STORAGE
            ATV_REAL_WORK
            ATV_ID_SIZE
            ATV_CAPTURE_BUFFER_BYTES
    )
        if(_atv_build_info)
            string(APPEND _atv_build_info ",\n")
        endif()
        string(APPEND _atv_build_info "    \"${_atv_key}\": \"${${_atv_key}}\"")
    endforeach()
    file(
        WRITE "${CMAKE_CURRENT_BINARY_DIR}/atomiverse_build_info.json"
        "{\n  \"defines\": {\n${_atv_build_info}\n  }\n}\n"
    )
    install(
        FILES "${CMAKE_CURRENT_BINARY_DIR}/atomiverse_build_info.json"
        DESTINATION atomiverse
        RENAME _build_info.json
        COMPONENT python
    )
endif()

# ── Plain `cmake --install` layout. A wheel installs only the `python`
#    component and carries none of this; `.github/check.py` installs it from
#    the tree of the wheel to build examples/extensions against it ──
install(
    TARGETS atomiverse
    EXPORT AtomiverseTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
include(cmake/AtvInstallHeaders.cmake)
atv_install_headers(atomiverse)
include(cmake/AtvPackage.cmake)

# ── atomiverse binary: native -in with MD, MPI Python host with LAUNCHER ──
if(ATV_BUILD_LAUNCHER)
    if(NOT ATV_USE_MPI)
        message(
            FATAL_ERROR
            "ATV_BUILD_LAUNCHER=ON requires ATV_USE_MPI=ON: the launcher "
            "is the MPI process model (rank 0 embeds Python, workers run "
            "the task protocol). Configure with -DATV_USE_MPI=ON or drop "
            "-DATV_BUILD_LAUNCHER."
        )
    endif()
    if(NOT ATV_BUILD_PYTHON)
        message(
            FATAL_ERROR
            "ATV_BUILD_LAUNCHER=ON requires ATV_BUILD_PYTHON=ON: the "
            "launcher hosts the Python bindings built from this tree. "
            "Configure with -DATV_BUILD_PYTHON=ON or drop "
            "-DATV_BUILD_LAUNCHER."
        )
    endif()
endif()
if(ATV_BUILD_MD OR ATV_BUILD_LAUNCHER)
    add_subdirectory(app/atomiverse)
endif()

# ctest runs the unit tests and may run checks of the benchmarks.
if(ATV_BUILD_TESTS OR ATV_BUILD_BENCHMARKS)
    enable_testing()
endif()

# Kokkos Serial backend (atomiverse_kokkos). OFF returns immediately
# and adds no sources. Included after atomiverse so Kokkos's own
# project() cannot rewrite the main library's flags.
include("${CMAKE_SOURCE_DIR}/cmake/AtvKokkos.cmake")

if(ATV_BUILD_TESTS OR (ATV_BUILD_BENCHMARKS AND ATV_BUILD_MD AND ATV_BUILD_IO))
    include(FetchContent)

    FetchContent_Declare(
        googletest
        URL
            https://github.com/google/googletest/archive/52eb8108c5bdec04579160ae17225d66034bd723.tar.gz # v1.17.0
        URL_HASH SHA256=745c55415660044610f7fcd3af7a6420d5de16a7dbb9ebfe2e131275676232be
        SYSTEM
    )
    FetchContent_MakeAvailable(googletest)
    # Its own sources get the options of this directory, and a newer compiler warns about them.
    foreach(target IN ITEMS gtest gtest_main gmock gmock_main)
        target_compile_options(${target} PRIVATE "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-error>")
    endforeach()
endif()

if(ATV_BUILD_TESTS OR ATV_BUILD_BENCHMARKS)
    # atv_perf reads its own results back to compare them.
    FetchContent_Declare(
        nlohmann_json
        URL
            https://github.com/nlohmann/json/archive/55f93686c01528224f448c19128836e7df245f72.tar.gz # v3.12.0
        URL_HASH SHA256=67f4cdd9ca930c9c1e130af4a437c7fc98fab77a2846fc2d2a14b4943831f8ef
        SYSTEM
    )
    FetchContent_MakeAvailable(nlohmann_json)
endif()

if(ATV_BUILD_TESTS)
    # Surface the build option as a compile definition so library code
    # that wants to enable test-only hooks can compile them in. PUBLIC so
    # test executables that link atomiverse pick up the same definition.
    target_compile_definitions(atomiverse PUBLIC ATV_BUILD_TESTS)
    add_subdirectory(tests)
endif()

# Kokkos unit test. Kept out of tests/CMakeLists.txt so an OFF build
# adds no Kokkos test target. Uses the same GTest as the CPU units.
if(ATV_BUILD_TESTS AND ATV_BUILD_KOKKOS)
    add_subdirectory(tests/portable)
endif()

if(ATV_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

if(ATV_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
