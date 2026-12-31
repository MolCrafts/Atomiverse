# AtvModules.cmake — the C++ library in modules, so that a build compiles what it uses.
#
# The root CMakeLists.txt lists the sources and settings of `atomiverse` as if it
# were one library. atv_split_into_modules() then compiles each module below into an
# archive `atv_<module>`, with those settings, and makes `atomiverse` of their objects.
# Products link `atomiverse`. The tests of a module link the archives it uses:
#
#   cmake --build <build> --target atv_tests_scf     # compiles nothing of planewave, multiscale, …
#
# A module may use only what USES names, and what that uses in turn. A new use between
# modules fails to link; move the code to the lower module, or add the name if the
# graph stays without a cycle. The sources of a GPU build are not split: they stay in
# `atomiverse`.
#
#   atv_module(<name>
#       [DIRECTORIES <dir>...] source files of src/cpu/<dir>, src/cuda/<dir> and src/<dir>
#       [FILES <file>...]      single files of other directories, below src/, no suffix
#       [USES <module>...]     modules declared above
#       [TESTS_USE <module>...] what only its tests need beyond that)
function(atv_module name)
    cmake_parse_arguments(M "" "" "DIRECTORIES;FILES;USES;TESTS_USE" ${ARGN})
    foreach(used IN LISTS M_USES)
        if(NOT used IN_LIST ATV_MODULES)
            message(FATAL_ERROR "atv_module(${name}): ${used} is not declared above it")
        endif()
    endforeach()
    foreach(directory IN LISTS M_DIRECTORIES)
        set(ATV_MODULE_OF_${directory} ${name} PARENT_SCOPE)
    endforeach()
    foreach(file IN LISTS M_FILES)
        set(ATV_MODULE_OF_${file} ${name} PARENT_SCOPE)
    endforeach()
    set(ATV_MODULE_${name}_USES ${M_USES} PARENT_SCOPE)
    set(ATV_MODULE_${name}_TESTS_USE ${M_TESTS_USE} PARENT_SCOPE)
    set(ATV_MODULES ${ATV_MODULES} ${name} PARENT_SCOPE)
endfunction()

atv_module(core DIRECTORIES core device)
atv_module(frame DIRECTORIES frame units)
atv_module(linalg DIRECTORIES linalg)
atv_module(xc DIRECTORIES xc)
atv_module(component DIRECTORIES component USES frame TESTS_USE driver)
atv_module(io DIRECTORIES io USES frame)
atv_module(finite_element DIRECTORIES finite_element USES frame)
atv_module(bias DIRECTORIES bias USES frame TESTS_USE neighbor)
atv_module(
    electronic
    DIRECTORIES electronic
    FILES cpu/gpw/gth_potential
    USES core linalg
)
atv_module(electrodes DIRECTORIES electrodes USES electronic frame)
atv_module(longrange DIRECTORIES longrange USES core frame TESTS_USE driver neighbor)
atv_module(communication DIRECTORIES communication USES core frame TESTS_USE driver)
atv_module(neighbor DIRECTORIES neighbor USES communication frame TESTS_USE driver)
# The runtime checks the adaptive biases and the CHARMM 1-4 terms of a plan.
atv_module(
    driver
    DIRECTORIES driver asynchronous
    FILES
        cpu/dynamics/atom_sort
        cpu/potentials/dihedral_charmm
        cpu/potentials/pair_coul_cut
        cpu/potentials/pair_lj_cut
        cpu/potentials/periodic_torsion
    USES bias communication component core frame
    TESTS_USE neighbor
)
atv_module(
    potentials
    DIRECTORIES potentials
    USES core driver electronic frame
    TESTS_USE neighbor
)
atv_module(
    dispersion
    DIRECTORIES dispersion
    FILES
        cpu/gpw/internal/dftd3
        cpu/gpw/internal/mbd_dispersion
        cpu/planewave/internal/dispersion_term
        cpu/planewave/internal/periodic_d2
        cpu/scf/d3_zero
        cpu/scf/dftd3
        cpu/scf/dftd4
    USES frame neighbor
)
atv_module(
    integrals
    FILES
        cpu/scf/basis_set
        cpu/scf/ecp_potential
        cpu/scf/grid
        cpu/scf/internal/cart2sph
        cpu/scf/internal/cfmm_j
        cpu/scf/internal/core_derivatives
        cpu/scf/internal/density_fitting
        cpu/scf/internal/ecp_integrals
        cpu/scf/internal/exact_jk
        cpu/scf/internal/exact_jk_dense_cache
        cpu/scf/internal/exact_jk_direct
        cpu/scf/internal/exact_jk_screened_cache
        cpu/scf/internal/exact_jk_screened_symmetric_cache
        cpu/scf/internal/f12_integrals
        cpu/scf/internal/integral_derivatives
        cpu/scf/internal/integrals
        cpu/scf/internal/one_electron
        cpu/scf/internal/orbital_canonicalization
        cpu/scf/internal/point_charges
        cpu/scf/internal/scf_moments
        cpu/scf/internal/shell_pair
        cpu/scf/internal/two_electron_fock_derivative
        cpu/scf/internal/two_electron_gradient
        cpu/scf/internal/two_electron_hessian
        cpu/scf/internal/x2c
        cpu/scf/internal/x2c_hessian
        cpu/scf/mp2
        cpu/scf/native_integrals
        cpu/scf/rys_eri
        cpu/scf/rys_roots
        cpu/scf/rys_roots_iterative
        cpu/scf/slater_determinant
        cpu/scf/two_electron
    USES core frame longrange xc
    TESTS_USE linalg
)
atv_module(record DIRECTORIES record USES communication core driver frame TESTS_USE minimize)
atv_module(vibration DIRECTORIES vibration USES core driver electronic frame TESTS_USE neighbor)
atv_module(montecarlo DIRECTORIES montecarlo USES core driver frame TESTS_USE neighbor)
atv_module(
    dynamics
    DIRECTORIES dynamics
    FILES cpu/record/profile_report
    USES core driver electrodes frame longrange neighbor
    TESTS_USE record
)
atv_module(
    minimize
    DIRECTORIES minimize
    USES communication core driver dynamics frame record
)
atv_module(
    path
    DIRECTORIES path replica
    USES core driver dynamics frame minimize neighbor potentials
)
# Mean-field methods: Hartree-Fock, density functional theory, their response, gradients
# and population analyses.
atv_module(
    scf
    DIRECTORIES scf
    FILES
        cpu/observe/density
        cpu/observe/esp_charges
        cpu/observe/lowdin
        cpu/observe/mulliken
        cpu/observe/multipole
        cpu/record/density_cube_writer
    USES core dispersion driver electronic frame integrals linalg neighbor record xc
)
# What starts from a mean-field reference: perturbation theory, coupled cluster,
# configuration interaction, ADC, GW.
atv_module(
    correlation
    FILES
        cpu/scf/adc
        cpu/scf/bse
        cpu/scf/casscf
        cpu/scf/ccsd
        cpu/scf/ccsd_spatial
        cpu/scf/ccsd_triples
        cpu/scf/cisd
        cpu/scf/dmet
        cpu/scf/eom_ea_ccsd
        cpu/scf/eom_ee_ccsd
        cpu/scf/eom_ip_ccsd
        cpu/scf/f12
        cpu/scf/fci
        cpu/scf/g0w0
        cpu/scf/g0w0_cd
        cpu/scf/gf2
        cpu/scf/internal/adc_amplitudes
        cpu/scf/internal/casci_gradient
        cpu/scf/internal/casscf_gradient
        cpu/scf/internal/cc_diis
        cpu/scf/internal/cc_pair_domains
        cpu/scf/internal/ccsd_density
        cpu/scf/internal/ccsd_lambda
        cpu/scf/internal/ccsd_t_gradient
        cpu/scf/internal/ci_engine
        cpu/scf/internal/ci_roots
        cpu/scf/internal/cvs_eom_ip
        cpu/scf/internal/df_uccsd
        cpu/scf/internal/ea_adc
        cpu/scf/internal/ea_adc3
        cpu/scf/internal/eom_ccsd_common
        cpu/scf/internal/eom_ee_singlet
        cpu/scf/internal/fitted_casci
        cpu/scf/internal/fitted_mo
        cpu/scf/internal/ip_adc2x
        cpu/scf/internal/ip_adc_density
        cpu/scf/internal/mp2_density
        cpu/scf/internal/mp2_gradient
        cpu/scf/internal/nevpt2_contractions
        cpu/scf/internal/selected_ci
        cpu/scf/internal/uadc3
        cpu/scf/internal/uadc3_ip
        cpu/scf/internal/uadc_ip
        cpu/scf/internal/uccsd_cycle
        cpu/scf/internal/ueom_ea_ccsd
        cpu/scf/internal/ueom_ip
        cpu/scf/internal/unrestricted_gw
        cpu/scf/mp3
        cpu/scf/mp4
        cpu/scf/nevpt2
        cpu/scf/post_hf
        cpu/scf/qd_nevpt2
        cpu/scf/response
        cpu/scf/rpa
        cpu/scf/uadc
        cpu/scf/uadc3
        cpu/scf/uadc_ip
        cpu/scf/ubse
    USES core driver frame integrals linalg scf
)
atv_module(
    planewave
    DIRECTORIES planewave
    USES core dispersion driver electronic frame linalg vibration xc
)
atv_module(
    gpw
    DIRECTORIES gpw
    USES core dispersion driver electronic frame integrals linalg neighbor scf xc
)
atv_module(
    semiempirical
    DIRECTORIES semiempirical
    USES core dispersion driver electronic frame linalg longrange neighbor
)
atv_module(observe DIRECTORIES observe USES core driver dynamics frame neighbor scf)
atv_module(
    multiscale
    DIRECTORIES multiscale
    USES finite_element frame potentials
    TESTS_USE driver neighbor
)
atv_module(qmmm FILES cpu/multiscale/qmmm_oniom USES multiscale scf)
atv_module(
    task
    DIRECTORIES task
    USES
        core
        driver
        dynamics
        frame
        longrange
        minimize
        neighbor
        planewave
        potentials
        record
        semiempirical
)

# Without sources: the programs of tests that use several modules together. What a
# class does with another domain is tested apart, in test_<class>_hybrid.cpp, so that
# its own tests do not compile that domain.
atv_module(classical TESTS_USE io montecarlo path vibration)
atv_module(hybrid TESTS_USE correlation gpw io montecarlo observe path qmmm task vibration)

# The module of a file below src/ (or of the test of one), empty when it has none.
function(atv_module_of out path)
    string(REGEX REPLACE "\\.[a-z]+$" "" file "${path}")
    string(REGEX REPLACE "^(cpu/|cuda/)?([^/]+)/.*" "\\2" directory "${file}")
    if(DEFINED ATV_MODULE_OF_${file})
        set(${out} ${ATV_MODULE_OF_${file}} PARENT_SCOPE)
    else()
        set(${out} "${ATV_MODULE_OF_${directory}}" PARENT_SCOPE)
    endif()
endfunction()

function(atv_split_into_modules target)
    get_target_property(sources ${target} SOURCES)
    get_target_property(libraries ${target} LINK_LIBRARIES)
    get_target_property(pic ${target} POSITION_INDEPENDENT_CODE)
    set(rest "")
    foreach(source IN LISTS sources)
        if(source MATCHES "^\\$<\\$<BOOL:([^>]*)>:(.*)>$")
            if(NOT CMAKE_MATCH_1)
                continue()
            endif()
            set(source ${CMAKE_MATCH_2})
        endif()
        string(REPLACE "${CMAKE_CURRENT_SOURCE_DIR}/" "" source ${source})
        if(NOT source MATCHES "^src/.*\\.cpp$" OR (ATV_BUILD_GPU AND source MATCHES "^src/cuda/"))
            list(APPEND rest ${source})
            continue()
        endif()
        string(REGEX REPLACE "^src/" "" file ${source})
        atv_module_of(module ${file})
        if(NOT module)
            message(FATAL_ERROR "cmake/AtvModules.cmake: ${source} belongs to no module")
        endif()
        list(APPEND sources_${module} ${source})
    endforeach()
    foreach(module IN LISTS ATV_MODULES)
        list(TRANSFORM ATV_MODULE_${module}_USES PREPEND atv_ OUTPUT_VARIABLE used)
        if(NOT sources_${module}) # its product is off, or it has headers only
            add_library(atv_${module} INTERFACE)
            target_link_libraries(atv_${module} INTERFACE ${used} ${libraries})
            continue()
        endif()
        add_library(atv_${module} STATIC ${sources_${module}})
        target_link_libraries(atv_${module} PUBLIC ${used} ${libraries})
        set_target_properties(atv_${module} PROPERTIES POSITION_INDEPENDENT_CODE ${pic})
        foreach(what IN ITEMS DEFINITIONS OPTIONS)
            set_property(
                TARGET atv_${module}
                PROPERTY COMPILE_${what} "$<TARGET_PROPERTY:${target},COMPILE_${what}>"
            )
        endforeach()
        set_property(
            TARGET atv_${module}
            PROPERTY INCLUDE_DIRECTORIES "$<TARGET_PROPERTY:${target},INCLUDE_DIRECTORIES>"
        )
        list(APPEND rest $<TARGET_OBJECTS:atv_${module}>)
    endforeach()
    foreach(module IN LISTS ATV_MODULES)
        foreach(what IN ITEMS COMPILE_DEFINITIONS INCLUDE_DIRECTORIES COMPILE_FEATURES)
            set_property(
                TARGET atv_${module}
                PROPERTY INTERFACE_${what} "$<TARGET_PROPERTY:${target},INTERFACE_${what}>"
            )
        endforeach()
    endforeach()
    set_target_properties(${target} PROPERTIES SOURCES "${rest}" LINKER_LANGUAGE CXX)
endfunction()
