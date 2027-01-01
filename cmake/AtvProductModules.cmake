# AtvProductModules.cmake — product-module options, auto-enable DAG, HAS macros.
#
# Always-on core (no product gate): core/, frame/ (cpu::Frame only), driver/,
# component/, async/, comm/, task/, direct Ewald,
# classical observers that do not call molpy CXX (virial, profiles, …).
#
# Product gates (default ON for monorepo/CI parity):
#   ATV_BUILD_MD, MC, MINIMIZER, VIB, FEM, PATH, SEMIEMPIRICAL, POTENTIALS, NEIGHBOR,
#   EVALUATE, ANALYSIS, IO
#
# molpy CXX (molcxx, Rust) is **derived**, not a peer product switch:
#   ATV_BUILD_ANALYSIS / IO / PYTHON / GPW / HF / PW / SEMIEMPIRICAL → enable MOLPY
#   User turns ANALYSIS (or IO/…) on/off; MOLPY follows. Never “MOLPY requires
#   ANALYSIS” — the product owns the feature, molpy is the implementation.
#
# Auto-enable DAG (one-way, no cycles):
#   MD, MC, MINIMIZER → POTENTIALS + NEIGHBOR
#   PATH → MINIMIZER  (then inherits minimizer → potentials+neighbor)
#   CLASS2, KSPACE → POTENTIALS
#   PYTHON → IO (exchange for nanobind)
#   ANALYSIS | IO | PYTHON | GPW | HF | PW | SEMIEMPIRICAL → MOLPY (derived)
# GPW → HF ∧ PW, LAUNCHER → MPI∧PYTHON remain FATAL elsewhere.

option(ATV_BUILD_MD "Build classical MD domain (cpu/dynamics, cuda/dynamics)" ON)
option(ATV_BUILD_MC "Build Monte Carlo domain (cpu/montecarlo)" ON)
option(ATV_BUILD_MINIMIZER "Build geometry optimization (cpu/minimizer, cuda/minimizer)" ON)
option(ATV_BUILD_VIB "Build vibrational analysis (cpu/vibration)" ON)
option(ATV_BUILD_FEM "Build static and dynamic finite elements (cpu/finite_element)" ON)
option(ATV_BUILD_PATH "Build path methods + replica + bias (cpu/path, replica, bias)" ON)
option(ATV_BUILD_SEMIEMPIRICAL "Build NDDO/AM1/RM1/DFTB semiempirical domain" ON)
option(ATV_BUILD_CLASS2 "Build class2 force-field components" OFF)
option(ATV_BUILD_POTENTIALS "Build real-space force-field potentials" ON)
option(ATV_BUILD_NEIGHBOR "Build neighbor-list infrastructure" ON)
option(ATV_BUILD_EVALUATE "Advertise Evaluate product surface (ATV_HAS_EVALUATE)" ON)
option(ATV_BUILD_ANALYSIS "Trajectory analysis observers (RDF/MSD/VACF) — enables molpy CXX" ON)
option(
    ATV_BUILD_IO
    "File I/O + trajectory recorders (extxyz, XYZ/Zarr, from_molpy/to_molpy) — enables molpy CXX"
    ON
)

# ── Auto-enable DAG ──────────────────────────────────────────────────────────
macro(atv_force_on _opt _because)
    if(NOT ${_opt})
        set(${_opt} ON CACHE BOOL "Auto-enabled because ${_because}" FORCE)
        message(STATUS "Auto-enabled ${_opt}=ON because ${_because}")
    endif()
endmacro()

if(ATV_BUILD_MD)
    atv_force_on(ATV_BUILD_POTENTIALS "ATV_BUILD_MD")
    atv_force_on(ATV_BUILD_NEIGHBOR "ATV_BUILD_MD")
endif()
if(ATV_BUILD_MC)
    atv_force_on(ATV_BUILD_POTENTIALS "ATV_BUILD_MC")
    atv_force_on(ATV_BUILD_NEIGHBOR "ATV_BUILD_MC")
endif()
if(ATV_BUILD_MINIMIZER)
    atv_force_on(ATV_BUILD_POTENTIALS "ATV_BUILD_MINIMIZER")
    atv_force_on(ATV_BUILD_NEIGHBOR "ATV_BUILD_MINIMIZER")
endif()
if(ATV_BUILD_PATH)
    atv_force_on(ATV_BUILD_MINIMIZER "ATV_BUILD_PATH")
    # PATH → MINIMIZER may have just flipped minimizer; re-apply minimizer edges.
    atv_force_on(ATV_BUILD_POTENTIALS "ATV_BUILD_PATH→MINIMIZER")
    atv_force_on(ATV_BUILD_NEIGHBOR "ATV_BUILD_PATH→MINIMIZER")
endif()
if(ATV_BUILD_CLASS2)
    atv_force_on(ATV_BUILD_POTENTIALS "ATV_BUILD_CLASS2")
endif()
if(ATV_BUILD_KSPACE)
    atv_force_on(ATV_BUILD_POTENTIALS "ATV_BUILD_KSPACE")
endif()
if(ATV_BUILD_PYTHON)
    atv_force_on(ATV_BUILD_IO "ATV_BUILD_PYTHON (Frame exchange)")
    if(ATV_BUILD_HF OR ATV_BUILD_SEMIEMPIRICAL)
        atv_force_on(ATV_BUILD_POTENTIALS "Python NeighborList binding for HF or semiempirical methods")
    endif()
endif()

# ── MOLPY is derived from products (products control molpy, not the reverse) ─
set(_atv_need_molpy FALSE)
set(_atv_molpy_why "")
if(ATV_BUILD_ANALYSIS)
    set(_atv_need_molpy TRUE)
    list(APPEND _atv_molpy_why "ANALYSIS")
endif()
if(ATV_BUILD_IO)
    set(_atv_need_molpy TRUE)
    list(APPEND _atv_molpy_why "IO")
endif()
if(ATV_BUILD_PYTHON)
    set(_atv_need_molpy TRUE)
    list(APPEND _atv_molpy_why "PYTHON")
endif()
if(ATV_BUILD_GPW)
    atv_force_on(ATV_BUILD_NEIGHBOR "ATV_BUILD_GPW")
    set(_atv_need_molpy TRUE)
    list(APPEND _atv_molpy_why "GPW")
endif()
# PW consumes the shared analytic GTH tables, which key on molrs::Element.
if(ATV_BUILD_PW)
    set(_atv_need_molpy TRUE)
    list(APPEND _atv_molpy_why "PW")
endif()
if(ATV_BUILD_HF)
    atv_force_on(ATV_BUILD_NEIGHBOR "ATV_BUILD_HF")
    atv_force_on(ATV_BUILD_EVALUATE "ATV_BUILD_HF")
    set(_atv_need_molpy TRUE)
    list(APPEND _atv_molpy_why "HF")
endif()
if(ATV_BUILD_SEMIEMPIRICAL)
    atv_force_on(ATV_BUILD_NEIGHBOR "ATV_BUILD_SEMIEMPIRICAL")
    set(_atv_need_molpy TRUE)
    list(APPEND _atv_molpy_why "SEMIEMPIRICAL")
endif()

if(_atv_need_molpy)
    string(REPLACE ";" "+" _atv_molpy_why_str "${_atv_molpy_why}")
    set(ATV_BUILD_MOLPY ON CACHE BOOL "Derived: link molpy CXX when ANALYSIS/IO/… are on" FORCE)
    message(STATUS "ATV_BUILD_MOLPY=ON (derived from ${_atv_molpy_why_str})")
else()
    set(ATV_BUILD_MOLPY OFF CACHE BOOL "Derived: link molpy CXX when ANALYSIS/IO/… are on" FORCE)
    message(STATUS "ATV_BUILD_MOLPY=OFF (no product requested molpy)")
endif()
# EAM/SW table sources compile only when MOLPY is on (see root CMakeLists).

# ── Public compile definitions helper ───────────────────────────────────────
# Call after add_library(atomiverse): atv_apply_product_module_defs(atomiverse)
function(atv_apply_product_module_defs _target)
    if(ATV_BUILD_CLASS2)
        target_compile_definitions(${_target} PUBLIC ATV_HAS_CLASS2)
    endif()
    if(ATV_BUILD_MD)
        target_compile_definitions(${_target} PUBLIC ATV_HAS_MD)
    endif()
    if(ATV_BUILD_MC)
        target_compile_definitions(${_target} PUBLIC ATV_HAS_MC)
    endif()
    if(ATV_BUILD_MINIMIZER)
        target_compile_definitions(${_target} PUBLIC ATV_HAS_MINIMIZER)
    endif()
    if(ATV_BUILD_VIB)
        target_compile_definitions(${_target} PUBLIC ATV_HAS_VIB)
    endif()
    if(ATV_BUILD_FEM)
        target_compile_definitions(${_target} PUBLIC ATV_HAS_FEM)
    endif()
    if(ATV_BUILD_PATH)
        target_compile_definitions(${_target} PUBLIC ATV_HAS_PATH)
    endif()
    if(ATV_BUILD_SEMIEMPIRICAL)
        target_compile_definitions(${_target} PUBLIC ATV_HAS_SEMIEMPIRICAL)
    endif()
    if(ATV_BUILD_POTENTIALS)
        target_compile_definitions(${_target} PUBLIC ATV_HAS_POTENTIALS)
    endif()
    if(ATV_BUILD_NEIGHBOR)
        target_compile_definitions(${_target} PUBLIC ATV_HAS_NEIGHBOR)
    endif()
    if(ATV_BUILD_EVALUATE)
        target_compile_definitions(${_target} PUBLIC ATV_HAS_EVALUATE)
    endif()
    if(ATV_BUILD_ANALYSIS)
        target_compile_definitions(${_target} PUBLIC ATV_HAS_ANALYSIS)
    endif()
    if(ATV_BUILD_IO)
        target_compile_definitions(${_target} PUBLIC ATV_HAS_IO)
    endif()
    if(ATV_BUILD_MOLPY)
        target_compile_definitions(${_target} PUBLIC ATV_HAS_MOLPY)
    endif()
endfunction()

message(
    STATUS
    "ATV product modules: "
    "MD=${ATV_BUILD_MD} MC=${ATV_BUILD_MC} MINIMIZER=${ATV_BUILD_MINIMIZER} "
    "VIB=${ATV_BUILD_VIB} FEM=${ATV_BUILD_FEM} PATH=${ATV_BUILD_PATH} SE=${ATV_BUILD_SEMIEMPIRICAL} "
    "POTENTIALS=${ATV_BUILD_POTENTIALS} CLASS2=${ATV_BUILD_CLASS2} NEIGHBOR=${ATV_BUILD_NEIGHBOR} "
    "EVALUATE=${ATV_BUILD_EVALUATE} ANALYSIS=${ATV_BUILD_ANALYSIS} "
    "IO=${ATV_BUILD_IO} MOLPY=${ATV_BUILD_MOLPY}"
)
