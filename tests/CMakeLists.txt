include(GoogleTest)

# One OpenMP thread per unit test: the systems are tiny, and some tests compare
# two runs bit for bit.
set(ATV_TEST_OMP_THREADS 1 CACHE STRING
    "OMP_NUM_THREADS for single-process unit tests")
set(ATV_TEST_MPI_OMP_THREADS 1 CACHE STRING
    "OMP_NUM_THREADS per rank for MPI unit tests")
# GPUs on every host that runs this build's CUDA tests. A CUDA test named
# `*On<Two|Four|Eight>Gpus` needs that many devices: it is registered (label
# `multigpu`) only when this count covers it, and never registered otherwise;
# atv_tests_cuda fails at start-up on a host with fewer devices. No test skips.
set(ATV_TEST_GPUS 1 CACHE STRING
    "GPUs of every host that runs this build's CUDA tests")
if(NOT ATV_TEST_GPUS MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "ATV_TEST_GPUS=${ATV_TEST_GPUS}: a positive GPU count")
endif()
# Every ctest entry is killed at this wall time.
set(ATV_TEST_TIMEOUT_SECONDS 10 CACHE STRING
    "Maximum wall seconds for any unit test under ctest")

# Thread pins for every single-process unit test, as gtest_discover_tests
# PROPERTIES pairs with one variable per property. A two-entry ENVIRONMENT
# list does not cross gtest_discover_tests on every CMake: unescaped, CMake
# 4.2 splits it and drops OPENBLAS_NUM_THREADS; escaped (`\;`), CMake 4.4
# keeps the escape and hands each test the one variable
# OMP_NUM_THREADS="1;OPENBLAS_NUM_THREADS=1", which libgomp rejects and
# ignores. (CMake < 3.22 ignores ENVIRONMENT_MODIFICATION, and OpenBLAS then
# follows OMP_NUM_THREADS.)
set(ATV_TEST_THREAD_PROPERTIES
    ENVIRONMENT "OMP_NUM_THREADS=${ATV_TEST_OMP_THREADS}"
    ENVIRONMENT_MODIFICATION "OPENBLAS_NUM_THREADS=set:${ATV_TEST_OMP_THREADS}")

# Layout. tests/<tree>/<path>/test_<stem>.{cpp,cu} tests the source file
# include/atomiverse/<tree>/<path>/<stem>.* (or src/<tree>/<path>/<stem>.*).
# tests/mpi/<path>/ holds the multi-rank tests of cpu/<path>/, tests/app/
# mirrors app/atomiverse/. One test file per source file, one suite per class,
# one test per function and direction.
#
#   atv_unit_test(<file>
#       [REQUIRES <domain>...]   skipped unless every ATV_BUILD_<domain> is ON;
#                                "<a>|<b>" is satisfied by either domain
#       [RANKS <n>...]           files under mpi/: the rank counts to run at;
#                                a test named *On<Two>[Or<Four>...]Rank(s)
#                                runs at the counts its name lists only
#       [SERIAL]                 ctest runs the suites of this file alone
#       [OWN_EXE                 own executable instead of the shared one, with
#        [SOURCES <file>...] [INCLUDES <dir>...] [LINK <lib>...] [DEFINES <def>...]])
#
# .cpp files are compiled into atv_tests, .cu files into atv_tests_cuda (only
# with ATV_BUILD_CUDA) and files under mpi/ into atv_tests_mpi (only with MPI).
function(atv_unit_test file)
    cmake_parse_arguments(T "SERIAL;OWN_EXE" ""
        "REQUIRES;RANKS;SOURCES;INCLUDES;LINK;DEFINES" ${ARGN})
    if(T_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "atv_unit_test(${file}): unknown arguments ${T_UNPARSED_ARGUMENTS}")
    endif()
    foreach(requirement IN LISTS T_REQUIRES)
        string(REPLACE "|" ";" alternatives "${requirement}")
        set(satisfied OFF)
        foreach(domain IN LISTS alternatives)
            if(ATV_BUILD_${domain})
                set(satisfied ON)
            endif()
        endforeach()
        if(NOT satisfied)
            return()
        endif()
    endforeach()
    set(labels unit)
    if(file MATCHES "\\.cu$")
        if(NOT ATV_BUILD_GPU)
            return()
        endif()
        if(ATV_BUILD_HIP)
            set_source_files_properties(${file} PROPERTIES LANGUAGE HIP)
            list(FILTER T_LINK EXCLUDE REGEX "^CUDA::")
        endif()
        set(labels cuda)
    endif()
    if(file MATCHES "^cuda/potentials/class2/")
        set_source_files_properties(${file} PROPERTIES COMPILE_OPTIONS
            "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>")
    endif()
    set(path ${CMAKE_CURRENT_SOURCE_DIR}/${file})
    if(NOT EXISTS ${path})
        message(FATAL_ERROR "atv_unit_test: ${file} does not exist")
    endif()

    # The suites of the file, as a gtest filter.
    file(STRINGS ${path} lines REGEX "^(TEST|TEST_F|TEST_P)\\(")
    set(suites "")
    foreach(line IN LISTS lines)
        string(REGEX REPLACE "^TEST[_A-Z]*\\( *([A-Za-z0-9_]+).*" "\\1" suite "${line}")
        list(APPEND suites ${suite}.*)
        if(line MATCHES "^TEST_P")
            # Parameterised suites register as <Instantiation>/<Suite>.
            list(APPEND suites */${suite}.*)
        endif()
    endforeach()
    list(REMOVE_DUPLICATES suites)
    if(NOT suites)
        message(FATAL_ERROR "atv_unit_test: ${file} defines no test")
    endif()
    list(JOIN suites ":" filter)

    string(REGEX REPLACE "\\.(cpp|cu)$" "" name ${file})
    string(REPLACE "/test_" "/" name ${name})
    string(REPLACE "/" "_" name ${name})

    if(file MATCHES "^mpi/")
        if(NOT (ATV_USE_MPI AND MPIEXEC_EXECUTABLE))
            return()
        endif()
        if(NOT T_RANKS)
            message(FATAL_ERROR "atv_unit_test(${file}): a file under mpi/ needs RANKS")
        endif()
        set_property(GLOBAL APPEND PROPERTY ATV_UNIT_MPI_SOURCES ${path})
        # A test named *On<Count>[Or<Count>...]Rank(s) (counts One Two Four
        # Seven Eight Twelve, e.g. OnOneRank, OnTwoOrFourRanks) runs at those
        # world sizes only and asserts it; every other test of the file runs
        # at each of its RANKS. No test skips on its world size.
        set(rank_words One Two Four Seven Eight Twelve)
        set(rank_counts 1 2 4 7 8 12)
        file(READ ${path} content)
        string(REGEX MATCHALL
            "\nTEST[_A-Z]*\\([ \t\n]*[A-Za-z0-9_]+[ \t\n]*,[ \t\n]*[A-Za-z0-9_]+"
            decls "\n${content}")
        list(LENGTH decls n_tests)
        set(tagged "")
        foreach(decl IN LISTS decls)
            string(REGEX REPLACE
                "^\nTEST[_A-Z]*\\([ \t\n]*([A-Za-z0-9_]+)[ \t\n]*,[ \t\n]*([A-Za-z0-9_]+)$"
                "\\1.\\2" test "${decl}")
            set(word_re "(One|Two|Four|Seven|Eight|Twelve)")
            if(NOT test MATCHES "On(${word_re}(Or${word_re})*)Ranks?$")
                continue()
            endif()
            string(REPLACE "Or" ";" words "${CMAKE_MATCH_1}")
            set(counts "")
            foreach(word IN LISTS words)
                list(FIND rank_words ${word} k)
                list(GET rank_counts ${k} count)
                if(NOT count IN_LIST T_RANKS)
                    message(FATAL_ERROR "atv_unit_test(${file}): ${test} runs on "
                        "${count} ranks, which RANKS (${T_RANKS}) does not list")
                endif()
                list(APPEND counts ${count})
            endforeach()
            if(decl MATCHES "^\nTEST_P")
                set(pattern "*/${test}/*")
            else()
                set(pattern "${test}")
            endif()
            # One "<pattern>=<count>,<count>" entry per rank-tagged test.
            string(REPLACE ";" "," counts "${counts}")
            list(APPEND tagged "${pattern}=${counts}")
        endforeach()
        foreach(n IN LISTS T_RANKS)
            set(excluded "")
            foreach(entry IN LISTS tagged)
                string(REGEX MATCH "^([^=]+)=(.*)$" _ "${entry}")
                set(pattern "${CMAKE_MATCH_1}")
                string(REPLACE "," ";" counts "${CMAKE_MATCH_2}")
                if(NOT n IN_LIST counts)
                    list(APPEND excluded "${pattern}")
                endif()
            endforeach()
            list(LENGTH excluded n_excluded)
            if(n_excluded EQUAL n_tests)
                message(FATAL_ERROR "atv_unit_test(${file}): no test runs on "
                    "${n} ranks; drop ${n} from RANKS")
            endif()
            set(rank_filter "${filter}")
            if(excluded)
                list(JOIN excluded ":" excluded)
                set(rank_filter "${filter}-${excluded}")
            endif()
            add_test(
                NAME ${name}_n${n}
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${n}
                        ${MPIEXEC_PREFLAGS} $<TARGET_FILE:atv_tests_mpi> ${MPIEXEC_POSTFLAGS}
                        --gtest_filter=${rank_filter})
            set_tests_properties(${name}_n${n} PROPERTIES
                LABELS "mpi"
                RUN_SERIAL TRUE
                RESOURCE_LOCK "mpi_singleton"
                TIMEOUT ${ATV_TEST_TIMEOUT_SECONDS}
                ENVIRONMENT "OMP_NUM_THREADS=${ATV_TEST_MPI_OMP_THREADS}"
                PASS_REGULAR_EXPRESSION "PASSED[^a-zA-Z]"
                FAIL_REGULAR_EXPRESSION "FAILED[^a-zA-Z]")
        endforeach()
        return()
    endif()

    if(T_OWN_EXE)
        if(ATV_BUILD_HIP AND labels STREQUAL "cuda")
            set_property(GLOBAL APPEND PROPERTY ATV_HIP_TEST_TARGETS test_${name})
        endif()
        add_executable(test_${name} ${file} ${T_SOURCES})
        target_link_libraries(test_${name} PRIVATE atomiverse GTest::gtest_main ${T_LINK})
        set_target_properties(test_${name} PROPERTIES CXX_STANDARD 20
                              CUDA_SEPARABLE_COMPILATION ON)
        target_include_directories(test_${name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR} ${T_INCLUDES})
        target_compile_definitions(test_${name} PRIVATE ${T_DEFINES})
        gtest_discover_tests(test_${name} DISCOVERY_MODE PRE_TEST
            PROPERTIES TIMEOUT ${ATV_TEST_TIMEOUT_SECONDS} LABELS ${labels}
                       ${ATV_TEST_THREAD_PROPERTIES})
        return()
    endif()

    if(labels STREQUAL "cuda")
        set_property(GLOBAL APPEND PROPERTY ATV_UNIT_CUDA_SOURCES ${path})
    else()
        set_property(GLOBAL APPEND PROPERTY ATV_UNIT_SOURCES ${path})
    endif()
    if(T_SERIAL)
        set_property(GLOBAL APPEND PROPERTY ATV_UNIT_SERIAL_SUITES ${suites})
    endif()
endfunction()

# ── core ──────────────────────────────────────────────────────────────
atv_unit_test(core/test_binding.cpp)
atv_unit_test(core/test_csvr.cpp)
atv_unit_test(core/dispersion/test_dftd2_parameters.cpp)
atv_unit_test(core/dispersion/test_dftd3_parameters.cpp)
atv_unit_test(core/dispersion/internal/test_d3_zero.cpp)
atv_unit_test(core/dispersion/internal/test_ts.cpp)
atv_unit_test(core/dispersion/internal/test_xdm.cpp)
atv_unit_test(core/test_driver_template.cpp REQUIRES EVALUATE)
atv_unit_test(core/test_dynamics_math.cpp)
atv_unit_test(core/test_ewald_2d.cpp)
atv_unit_test(core/test_evaluation_history.cpp)
atv_unit_test(core/test_field_units.cpp)
atv_unit_test(core/test_gear_pc.cpp)
atv_unit_test(core/test_ghost_contract.cpp)
atv_unit_test(core/test_gto.cpp)
atv_unit_test(core/test_rhf_reflection.cpp REQUIRES HF)
atv_unit_test(core/test_gto.cu)
atv_unit_test(core/test_lj_type_table.cpp)
atv_unit_test(core/test_mat3.cpp)
atv_unit_test(core/test_neighbor_check.cpp)
atv_unit_test(core/test_pair_kernel.cpp)
atv_unit_test(core/test_physical_units.cpp)
atv_unit_test(core/planewave/internal/test_d2.cpp REQUIRES PW)
atv_unit_test(core/planewave/internal/test_d3.cpp REQUIRES PW)
atv_unit_test(core/test_plan.cpp)
atv_unit_test(core/test_plan.cu)
atv_unit_test(core/test_pppm_accuracy.cpp)
atv_unit_test(core/test_lj_pme.cpp REQUIRES KSPACE)
atv_unit_test(core/test_pppm_ik.cpp)
atv_unit_test(core/test_quantity.cpp)
atv_unit_test(core/test_profile.cpp)
atv_unit_test(core/test_real_harmonics.cpp)
atv_unit_test(core/test_report.cpp)
atv_unit_test(core/test_respa.cpp REQUIRES MD)
atv_unit_test(core/test_sllod_flow.cpp REQUIRES MD)
atv_unit_test(core/test_stage.cpp)
atv_unit_test(core/test_thermo_style.cpp)
atv_unit_test(core/test_unit_constants.cpp)
atv_unit_test(core/test_unit_system.cpp)
atv_unit_test(core/test_vec3.cpp)
atv_unit_test(core/test_verdict.cpp)

# ── electronic ────────────────────────────────────────────────────────
atv_unit_test(electronic/test_gaussian_core.cpp)
atv_unit_test(electronic/test_norm_conserving_potential.cpp REQUIRES PW)
atv_unit_test(electronic/test_smearing.cpp REQUIRES PW)
atv_unit_test(electronic/test_vwn5_endpoint.cpp)
atv_unit_test(electronic/test_xc_functional.cpp REQUIRES HF)

# ── semiempirical ─────────────────────────────────────────────────────
atv_unit_test(semiempirical/test_am1_parameters.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(semiempirical/internal/test_dftb0_density.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(semiempirical/test_nddo_geometry.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(semiempirical/test_nddo_parameters.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(semiempirical/test_rm1_parameters.cpp REQUIRES SEMIEMPIRICAL)

# ── app ───────────────────────────────────────────────────────────────
atv_unit_test(app/test_cli_args.cpp
    OWN_EXE
    SOURCES ${CMAKE_SOURCE_DIR}/app/atomiverse/input_script.cpp
    INCLUDES ${CMAKE_SOURCE_DIR}/app/atomiverse)
atv_unit_test(app/test_input_script.cpp
    REQUIRES MD NEIGHBOR POTENTIALS
    OWN_EXE
    SOURCES ${CMAKE_SOURCE_DIR}/app/atomiverse/input_script.cpp
    INCLUDES ${CMAKE_SOURCE_DIR}/app/atomiverse)
atv_unit_test(app/test_interpreter_locator.cpp
    OWN_EXE
    SOURCES ${CMAKE_SOURCE_DIR}/app/atomiverse/interpreter_locator.cpp
    INCLUDES ${CMAKE_SOURCE_DIR}/app/atomiverse)

# ── cpu/asynchronous ──────────────────────────────────────────────────
atv_unit_test(cpu/asynchronous/test_async_consumer.cpp REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cpu/asynchronous/test_capture_buffer.cpp REQUIRES MD NEIGHBOR POTENTIALS)

# ── cpu/bias ──────────────────────────────────────────────────────────
atv_unit_test(cpu/bias/test_angle_cv.cpp REQUIRES PATH)
atv_unit_test(cpu/bias/test_dihedral_cv.cpp REQUIRES PATH)
atv_unit_test(cpu/bias/test_distance_cv.cpp REQUIRES PATH)
atv_unit_test(cpu/bias/test_harmonic_bias.cpp REQUIRES PATH)
atv_unit_test(cpu/bias/test_rmsd_cv.cpp REQUIRES PATH)
atv_unit_test(core/bias/internal/test_rmsd_fit.cpp REQUIRES PATH)
atv_unit_test(cpu/bias/test_metadynamics.cpp REQUIRES PATH)
atv_unit_test(cpu/bias/test_metadynamics_1d.cpp REQUIRES PATH)

# ── cpu/communication ─────────────────────────────────────────────────
atv_unit_test(cpu/communication/test_atom_pack.cpp)
atv_unit_test(cpu/communication/test_comm_brick.cpp)
atv_unit_test(cpu/communication/test_domain.cpp)
atv_unit_test(cpu/communication/test_domain_runtime.cpp)
atv_unit_test(cpu/communication/test_halo.cpp)

# ── cpu/component ─────────────────────────────────────────────────────
atv_unit_test(cpu/component/test_barostat.cpp)
atv_unit_test(cpu/component/test_bias.cpp)
atv_unit_test(cpu/component/test_comm.cpp)
atv_unit_test(cpu/component/test_component.cpp)
atv_unit_test(cpu/component/test_constraint.cpp)
atv_unit_test(cpu/component/test_context.cpp)
atv_unit_test(cpu/component/test_gpw.cpp)
atv_unit_test(cpu/component/test_hf.cpp)
atv_unit_test(cpu/component/test_integrator.cpp)
atv_unit_test(cpu/component/test_mover.cpp)
atv_unit_test(cpu/component/test_observer.cpp)
atv_unit_test(cpu/component/test_optimizer.cpp)
atv_unit_test(cpu/component/test_path_coupling.cpp)
atv_unit_test(cpu/component/test_plane_wave.cpp)
atv_unit_test(cpu/component/test_potential.cpp)
atv_unit_test(cpu/component/test_qm_engine.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/component/test_recorder.cpp)
atv_unit_test(cpu/component/test_semiempirical.cpp)
atv_unit_test(cpu/component/test_thermostat.cpp)
atv_unit_test(cpu/component/test_zero.cpp)

# ── cpu/device ────────────────────────────────────────────────────────
atv_unit_test(cpu/device/test_chunked_range.cpp)
atv_unit_test(cpu/device/test_device_runtime.cpp)
atv_unit_test(cpu/device/test_profile_scope.cpp)

# ── cpu/driver ────────────────────────────────────────────────────────
atv_unit_test(cpu/driver/test_backend_traits.cpp REQUIRES MD EVALUATE)
atv_unit_test(cpu/driver/test_criteria.cpp)
atv_unit_test(cpu/driver/test_driver.cpp REQUIRES MD EVALUATE)
atv_unit_test(cpu/driver/test_outcome_policy.cpp REQUIRES MC)
atv_unit_test(cpu/driver/test_runtime.cpp)

# ── cpu/dynamics ──────────────────────────────────────────────────────
atv_unit_test(cpu/dynamics/test_atom_sort.cpp)
atv_unit_test(cpu/dynamics/test_barostat.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_berendsen.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_brownian.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_charge_packer.cpp)
atv_unit_test(cpu/dynamics/test_configurational_temperature.cpp
    REQUIRES MD EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cpu/dynamics/test_const_pot_bo.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_const_pot_cg.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_const_pot_maze.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_const_potential.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_deform.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_dipole_electrode_joint.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_fix_addforce.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_fix_csvr.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_fix_dfield.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_fix_efield.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_fix_freeze.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_fix_langevin.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_fix_lincs.cpp REQUIRES MD POTENTIALS)
atv_unit_test(cpu/dynamics/test_fix_move.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_fix_oscillating_efield.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_fix_rattle.cpp REQUIRES MD POTENTIALS)
atv_unit_test(cpu/dynamics/test_fix_settle.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_fix_shake.cpp REQUIRES MD POTENTIALS)
atv_unit_test(cpu/dynamics/test_fix_wall_lj1043.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_fix_wall_lj.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_gear_pc.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_init.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_md.cpp REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cpu/dynamics/test_nose_hoover.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_nose_hoover_nh.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_nve_limit.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_nvt_sllod.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_parrinello_rahman_npt.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_piston_electrode.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_qeq.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_velocity_verlet.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/test_virtual_sites.cpp REQUIRES MD)
atv_unit_test(cpu/dynamics/internal/test_gauss_constraint.cpp REQUIRES MD)

# ── cpu/electrodes ────────────────────────────────────────────────────
atv_unit_test(cpu/electrodes/test_charge_aspc.cpp REQUIRES MD)
atv_unit_test(cpu/electrodes/test_charging_work.cpp REQUIRES MD)

# ── cpu/electronic ────────────────────────────────────────────────────
atv_unit_test(cpu/electronic/test_aimd_method.cpp)
atv_unit_test(cpu/electronic/test_aspc_predictor.cpp REQUIRES HF)

# ── cpu/evaluate ──────────────────────────────────────────────────────
atv_unit_test(cpu/evaluate/test_evaluate.cpp REQUIRES EVALUATE)
atv_unit_test(cpu/evaluate/test_single_point.cpp REQUIRES EVALUATE HF)

# ── cpu/finite_element ────────────────────────────────────────────────
atv_unit_test(cpu/finite_element/test_element.cpp REQUIRES FEM)
atv_unit_test(cpu/finite_element/test_linear_solver.cpp REQUIRES FEM)
atv_unit_test(cpu/finite_element/test_molpy_exchange.cpp REQUIRES FEM MOLPY)
atv_unit_test(cpu/finite_element/test_sparse_matrix.cpp REQUIRES FEM)
atv_unit_test(cpu/finite_element/test_static_problem.cpp REQUIRES FEM)
atv_unit_test(cpu/finite_element/test_weak_form.cpp REQUIRES FEM)

# ── cpu/frame ─────────────────────────────────────────────────────────
atv_unit_test(cpu/frame/test_block.cpp)
atv_unit_test(cpu/frame/test_box.cpp)
atv_unit_test(cpu/frame/test_frame.cpp)
atv_unit_test(cpu/frame/test_input_snapshot.cpp)
atv_unit_test(cpu/frame/test_meta.cpp)
atv_unit_test(cpu/frame/test_molpy_exchange.cpp REQUIRES IO MOLPY)
atv_unit_test(cpu/frame/test_pbc.cpp)

# ── cpu/gpw ───────────────────────────────────────────────────────────
atv_unit_test(cpu/gpw/test_bands_dos.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/test_berry_polarization.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/test_gaussian_basis.cpp REQUIRES GPW)
atv_unit_test(cpu/gpw/test_gpw_evaluator.cpp REQUIRES GPW PW MD)
atv_unit_test(cpu/gpw/test_gpw_solver.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/test_gth_potential.cpp REQUIRES PW)
atv_unit_test(cpu/gpw/internal/test_collocate.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/internal/test_core_overlap.cpp REQUIRES GPW)
atv_unit_test(cpu/gpw/internal/test_dft_plus_u.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/internal/test_fft_cache.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/internal/test_gpw_forces.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/internal/test_grid_fft.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/internal/test_gth_integrals.cpp REQUIRES GPW)
atv_unit_test(cpu/gpw/internal/test_hartree_grid.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/internal/test_kpoints.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/internal/test_ks_grid_build.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/internal/test_mbd_dispersion.cpp REQUIRES HF)
atv_unit_test(cpu/gpw/internal/test_mp2_kernels.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/internal/test_mt_poisson.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/internal/test_multigrid.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/internal/test_one_electron.cpp REQUIRES GPW)
atv_unit_test(cpu/gpw/internal/test_periodic.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/internal/test_poisson_fft.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/internal/test_ts_dispersion.cpp REQUIRES HF)
atv_unit_test(cpu/gpw/internal/test_vdw_df.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/internal/test_xc_grid.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/internal/test_xc_grid_gga.cpp REQUIRES GPW PW)
atv_unit_test(cpu/gpw/stages/test_density_stage.cpp REQUIRES GPW)
atv_unit_test(cpu/gpw/stages/test_diagonalize_stage.cpp REQUIRES GPW)
atv_unit_test(cpu/gpw/stages/test_gpw_converged.cpp REQUIRES GPW)
atv_unit_test(cpu/gpw/stages/test_ks_build_stage.cpp REQUIRES GPW)
atv_unit_test(cpu/gpw/stages/test_mix_stage.cpp REQUIRES GPW)

# ── cpu/io ────────────────────────────────────────────────────────────
atv_unit_test(cpu/io/test_extxyz.cpp REQUIRES IO)
atv_unit_test(cpu/io/test_frame_writer.cpp REQUIRES IO MOLPY)
atv_unit_test(cpu/io/test_lammps_coeffs.cpp)
atv_unit_test(cpu/io/test_lammps_data.cpp)
atv_unit_test(cpu/io/test_lammps_real.cpp)

# ── cpu/linalg ────────────────────────────────────────────────────────
atv_unit_test(cpu/linalg/test_eigensolve.cpp)
atv_unit_test(cpu/linalg/test_linear_solve.cpp)
atv_unit_test(cpu/linalg/test_pulay.cpp)
atv_unit_test(cpu/linalg/internal/test_diis_mixer.cpp)

# ── cpu/longrange ─────────────────────────────────────────────────────
atv_unit_test(cpu/longrange/test_ewald.cpp REQUIRES NEIGHBOR POTENTIALS)
atv_unit_test(cpu/longrange/test_ewald_sum.cpp)
atv_unit_test(cpu/longrange/test_fmm_operators.cpp)
atv_unit_test(cpu/longrange/test_fmm_tree.cpp)
atv_unit_test(cpu/longrange/test_gaussian_extent.cpp)
atv_unit_test(cpu/longrange/test_multipole_expansion.cpp)
atv_unit_test(cpu/longrange/test_pme.cpp REQUIRES KSPACE NEIGHBOR POTENTIALS)
atv_unit_test(cpu/longrange/test_pme_influence.cpp)
atv_unit_test(cpu/longrange/test_pme_spline.cpp)
atv_unit_test(cpu/longrange/test_lj_pme.cpp REQUIRES KSPACE NEIGHBOR POTENTIALS)
atv_unit_test(cpu/longrange/test_pppm.cpp REQUIRES KSPACE NEIGHBOR POTENTIALS)
atv_unit_test(cpu/longrange/test_slab_corr.cpp)

# ── cpu/minimize ──────────────────────────────────────────────────────
atv_unit_test(cpu/minimize/test_anisotropic_cell_relax.cpp REQUIRES MINIMIZER)
atv_unit_test(cpu/minimize/test_cell_relax.cpp REQUIRES MINIMIZER)
atv_unit_test(cpu/minimize/test_basin_hopping.cpp REQUIRES MINIMIZER)
atv_unit_test(cpu/minimize/test_cg.cpp REQUIRES MINIMIZER)
atv_unit_test(cpu/minimize/test_projected_gradient.cpp REQUIRES MINIMIZER)
atv_unit_test(core/minimize/test_internal_coordinates.cpp REQUIRES MINIMIZER)
atv_unit_test(cpu/minimize/test_internal_coordinates.cpp REQUIRES MINIMIZER)
atv_unit_test(cpu/minimize/test_fire.cpp REQUIRES MINIMIZER)
atv_unit_test(cpu/minimize/test_sd.cpp REQUIRES MINIMIZER)
atv_unit_test(cpu/minimize/test_joint_cell_relax.cpp REQUIRES MINIMIZER)
atv_unit_test(cpu/minimize/test_lbfgs.cpp REQUIRES MINIMIZER)
atv_unit_test(cpu/minimize/test_lbfgs_history.cpp REQUIRES MINIMIZER)
atv_unit_test(cpu/minimize/test_line_search.cpp REQUIRES MINIMIZER)
atv_unit_test(cpu/minimize/test_minimize.cpp REQUIRES MINIMIZER NEIGHBOR POTENTIALS)
atv_unit_test(cpu/minimize/test_opt_log.cpp REQUIRES IO MINIMIZER NEIGHBOR POTENTIALS)
atv_unit_test(cpu/minimize/test_trajectory_writer.cpp REQUIRES IO MINIMIZER NEIGHBOR POTENTIALS)
atv_unit_test(cpu/minimize/test_triclinic_cell_relax.cpp REQUIRES MINIMIZER)

# ── cpu/montecarlo ────────────────────────────────────────────────────
atv_unit_test(cpu/montecarlo/test_gcmc.cpp REQUIRES MC)
atv_unit_test(cpu/montecarlo/test_insert_delete_move.cpp REQUIRES MC)
atv_unit_test(cpu/montecarlo/test_kinetic.cpp REQUIRES MC)
atv_unit_test(cpu/montecarlo/test_kmc.cpp REQUIRES MC)
atv_unit_test(cpu/montecarlo/test_mc.cpp REQUIRES MC)
atv_unit_test(cpu/montecarlo/test_move_selector.cpp REQUIRES MC)
atv_unit_test(cpu/montecarlo/test_npt_mc.cpp REQUIRES MC)
atv_unit_test(cpu/montecarlo/test_polymer_moves.cpp REQUIRES MC)
atv_unit_test(cpu/montecarlo/test_transaction.cpp REQUIRES MC)
atv_unit_test(cpu/montecarlo/test_translate_move.cpp REQUIRES MC)
atv_unit_test(cpu/montecarlo/test_volume_move.cpp REQUIRES MC)

# ── cpu/multiscale ────────────────────────────────────────────────────
atv_unit_test(cpu/multiscale/test_link_atom.cpp)
atv_unit_test(cpu/multiscale/test_qmmm_electrostatic.cpp REQUIRES HF)
atv_unit_test(cpu/multiscale/test_qmmm_mechanical.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/multiscale/test_qmmm_oniom.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/multiscale/test_qmmm_polarizable.cpp REQUIRES HF SEMIEMPIRICAL)
atv_unit_test(cpu/multiscale/internal/test_classical_nonbonded.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/multiscale/internal/test_qm_mm_vdw.cpp)
atv_unit_test(cpu/multiscale/internal/test_qm_subsystem.cpp)

# ── cpu/neighbor ──────────────────────────────────────────────────────
atv_unit_test(cpu/neighbor/test_cell_list.cpp REQUIRES NEIGHBOR)
atv_unit_test(cpu/neighbor/test_neighbor_list.cpp REQUIRES NEIGHBOR)

# ── cpu/observe ───────────────────────────────────────────────────────
atv_unit_test(cpu/observe/test_capacitance_charge_fluctuation.cpp)
atv_unit_test(cpu/observe/test_charge_autocorr.cpp REQUIRES MD)
atv_unit_test(cpu/observe/test_elastance_observer.cpp REQUIRES MD)
atv_unit_test(cpu/observe/test_classical_polarization.cpp)
atv_unit_test(cpu/observe/test_constant_count_gate.cpp)
atv_unit_test(cpu/observe/test_electrode_charge.cpp)
atv_unit_test(cpu/observe/test_esp_charges.cpp REQUIRES HF)
atv_unit_test(cpu/observe/test_resp_charges.cpp REQUIRES HF)
atv_unit_test(cpu/observe/test_lowdin.cpp REQUIRES HF)
atv_unit_test(cpu/observe/test_hirshfeld.cpp REQUIRES HF)
atv_unit_test(cpu/observe/test_msd.cpp REQUIRES ANALYSIS MOLPY)
atv_unit_test(cpu/observe/test_multipole.cpp REQUIRES HF)
atv_unit_test(cpu/observe/test_potential_profile.cpp)
atv_unit_test(cpu/observe/test_species_density_profile.cpp)
atv_unit_test(cpu/observe/test_trajectory_metrics.cpp REQUIRES ANALYSIS MOLPY)
atv_unit_test(cpu/observe/test_vacf.cpp REQUIRES ANALYSIS MOLPY)
atv_unit_test(cpu/observe/test_voronoi_volume.cpp)
atv_unit_test(cpu/observe/test_widom.cpp)

# ── cpu/path ──────────────────────────────────────────────────────────
atv_unit_test(cpu/path/test_dimer.cpp REQUIRES PATH)
atv_unit_test(cpu/path/test_hremd.cpp REQUIRES PATH MD EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cpu/path/test_irc.cpp REQUIRES PATH)
atv_unit_test(cpu/path/test_neb.cpp REQUIRES PATH)
atv_unit_test(cpu/path/test_path_driver.cpp REQUIRES PATH)
atv_unit_test(cpu/path/test_pimd.cpp REQUIRES PATH MD)
atv_unit_test(cpu/path/internal/test_remd_exchange.cpp REQUIRES PATH MD)
atv_unit_test(cpu/path/internal/test_pimd_modes.cpp REQUIRES PATH MD)
atv_unit_test(cpu/path/test_remd.cpp REQUIRES PATH MD NEIGHBOR POTENTIALS)
atv_unit_test(cpu/path/test_string_method.cpp REQUIRES PATH)

# ── cpu/planewave ─────────────────────────────────────────────────────
atv_unit_test(cpu/planewave/test_dfpt_phonon.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/test_norm_conserving_potential.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/test_pw_solver.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_convergence.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_core_correction.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_davidson.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_density_builder.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_dispersion_term.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_dfpt.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_ewald.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_fft.cpp REQUIRES PW OWN_EXE LINK fftw3_stub)
atv_unit_test(cpu/planewave/internal/test_frozen_functional_virial.cpp REQUIRES PW SERIAL)
atv_unit_test(cpu/planewave/internal/test_frozen_operator_virial.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_g_vector.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_gth_radial.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_kpoint.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_nc_potential.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_periodic_d2.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_periodic_d3.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_projector_harmonics.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_pw_final_state.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_pw_forces.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_pw_radial_derivatives.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_pw_setup.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_pw_stress.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_pw_subspace.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_pw_workspace.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_radial_table.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_response_mixer.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_restricted_bands.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_upf_reader.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_wave_fft.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_xc_builder.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/internal/test_xc_quadrature.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/stages/test_density_stage.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/stages/test_diagonalize_stage.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/stages/test_mix_stage.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/stages/test_pw_converged.cpp REQUIRES PW)
atv_unit_test(cpu/planewave/stages/test_veff_stage.cpp REQUIRES PW)

# ── cpu/potentials ────────────────────────────────────────────────────
atv_unit_test(cpu/potentials/class2/test_angle_class2.cpp REQUIRES CLASS2)
atv_unit_test(cpu/potentials/class2/test_bond_class2.cpp REQUIRES CLASS2)
atv_unit_test(cpu/potentials/class2/test_dihedral_class2.cpp REQUIRES CLASS2)
atv_unit_test(cpu/potentials/class2/test_improper_class2.cpp REQUIRES CLASS2)
atv_unit_test(cpu/potentials/class2/test_pair_lj_class2_coul_long.cpp REQUIRES CLASS2)
atv_unit_test(cpu/potentials/test_angle_charmm.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_angle_cosine.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_angle_harmonic.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_bond_fene.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_bond_fene_expand.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_bond_harmonic.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_bonded_cache.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_coul_long.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_dihedral_charmm.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_dihedral_fourier.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_dihedral_multi_harmonic.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_eam.cpp REQUIRES EVALUATE MOLPY NEIGHBOR POTENTIALS)
atv_unit_test(cpu/potentials/test_gb_obc2.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_eam_potential.cpp REQUIRES MOLPY POTENTIALS)
atv_unit_test(cpu/potentials/test_ewald_2d.cpp REQUIRES POTENTIALS NEIGHBOR)
atv_unit_test(cpu/potentials/test_ewald_erfc.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_force_scratch.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_gaussian_charge.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_improper_cvff.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_improper_harmonic.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_pair_born.cpp REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cpu/potentials/test_pair_buck.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/internal/test_special_pair_rows.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_pair_coul_cut.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_pair_damped_coulomb.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_pair_coul_soft.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_pair_dpd.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_pair_gaussian_coul.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_pair_lj_cut.cpp REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cpu/potentials/test_pair_lj_cut_coul_long.cpp REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cpu/potentials/test_pair_lj_cut_tip4p_cut.cpp REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cpu/potentials/test_pair_lj_soft.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_pair_loop.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_pair_morse.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_pair_partition.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_pair_wca.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_pair_yukawa.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_pim_induced_dipole.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_pim_xl_dipole.cpp REQUIRES POTENTIALS)
atv_unit_test(cpu/potentials/test_sw.cpp REQUIRES EVALUATE MOLPY NEIGHBOR POTENTIALS)

# ── cpu/record ────────────────────────────────────────────────────────
atv_unit_test(cpu/record/test_cube.cpp REQUIRES HF)
atv_unit_test(cpu/record/test_density_cube_writer.cpp REQUIRES HF MINIMIZER)
atv_unit_test(cpu/record/test_mrec.cpp REQUIRES IO MD NEIGHBOR POTENTIALS)
atv_unit_test(cpu/record/test_mrec_recorder.cpp REQUIRES IO MD NEIGHBOR POTENTIALS)
atv_unit_test(cpu/record/test_orbital_cube_writer.cpp REQUIRES HF MINIMIZER)
atv_unit_test(cpu/record/test_profile_report.cpp)
atv_unit_test(cpu/record/test_thermo.cpp REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cpu/record/test_xyz_recorder.cpp REQUIRES IO MD NEIGHBOR POTENTIALS)

# ── cpu/replica ───────────────────────────────────────────────────────
atv_unit_test(cpu/replica/test_replica_expansion.cpp REQUIRES PATH)
atv_unit_test(cpu/replica/test_replica_set.cpp REQUIRES PATH)

# ── cpu/scf ───────────────────────────────────────────────────────────
atv_unit_test(core/scf/internal/test_ip_adc_space.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_adc.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_basis_set.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_cart.cpp)
atv_unit_test(cpu/scf/test_complex_ghf.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_dhf.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_dftd3.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_dftd4.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_d3_zero.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_xdm.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_ecp_potential.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_fci.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_g0w0.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_gradient_result.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_grid.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_krhf.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_kuhf.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_mean_field_method.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_native_integrals.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_nuclear_hessian.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_operators.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_post_hf.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_selected_ci.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_response.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_tkatchenko_scheffler.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_rys_eri.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_rys_roots.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_scf_guess.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_slater_determinant.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_tdhf.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_two_electron.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_uhf.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_xc_grid_engine.cpp REQUIRES HF)
atv_unit_test(cpu/scf/basis_data/test_aug_ccpvdz.cpp REQUIRES HF)
atv_unit_test(cpu/scf/basis_data/test_def2_jkfit.cpp REQUIRES HF)
atv_unit_test(cpu/scf/basis_data/test_def2_svp.cpp REQUIRES HF)
atv_unit_test(cpu/scf/basis_data/test_def2_tzvppd.cpp REQUIRES HF)
atv_unit_test(cpu/scf/basis_data/test_ts_neutral.cpp REQUIRES HF)
atv_unit_test(cpu/scf/basis_data/test_def2_tzvp.cpp REQUIRES HF)
atv_unit_test(cpu/scf/basis_data/test_ecp_def2.cpp REQUIRES HF)
atv_unit_test(cpu/scf/basis_data/test_pople_631g.cpp REQUIRES HF)
atv_unit_test(cpu/scf/basis_data/test_pople_631gs.cpp REQUIRES HF)
atv_unit_test(cpu/scf/basis_data/test_pople_631pgs.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_basis_workspace.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_becke_grid.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_ts_grid.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_cart2sph.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_cartesian_shell_pack.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_cc_diis.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_cfmm_j.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_ci_engine.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_selected_ci.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_complex_ghf.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_cphf_pack.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_core_derivatives.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_density_builder.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_ip_adc.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_density_fitting.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_ecp_integrals.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_ediis_adiis.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_eigen_solver.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_eom_ccsd_common.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_eri_derivatives.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_exact_jk.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_gradient.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_hamiltonian_builder.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_hueckel_guess.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_integral_derivatives.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_integral_view.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_overlap_derivatives.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_integrals.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_kpoint_hf.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_krhf_fermi.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_point_charges.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_level_shift.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_minao.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_mp2_pack.cpp REQUIRES HF)
atv_unit_test(cpu/scf/test_minao_data.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_mp3_pack.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_one_electron.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_orbital_canonicalization.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_orbital_hessian.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_periodic_hf.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_sap_data.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_sap_guess.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_scf_moments.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_scf_types.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_soscf.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_spin_orbital_eri.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_stability.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_tdhf_pack.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_unrestricted_casida.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_x2c.cpp REQUIRES HF)
atv_unit_test(cpu/scf/internal/test_xc_response_kernel.cpp REQUIRES HF)
atv_unit_test(cpu/scf/stages/test_density_stage.cpp REQUIRES HF)
atv_unit_test(cpu/scf/stages/test_diagonalize_stage.cpp REQUIRES HF)
atv_unit_test(cpu/scf/stages/test_fock_stage.cpp REQUIRES HF)
atv_unit_test(cpu/scf/stages/test_mix_stage.cpp REQUIRES HF)
atv_unit_test(cpu/scf/stages/test_scf_converged.cpp REQUIRES HF)

# ── cpu/semiempirical ─────────────────────────────────────────────────
atv_unit_test(cpu/semiempirical/test_am1_bcc_charges.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/test_am1_solver.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(core/semiempirical/internal/test_gasteiger.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/test_gasteiger.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/test_dftb0.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/test_dftb2.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/test_dftb3.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/test_gfn0.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/test_gfn1.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/test_gfn1_symmetry.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/test_gfn2.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/test_ipea.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/test_nddo_density.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/test_nddo_fock.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/test_nddo_matrix.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/test_nddo_method.cpp REQUIRES SEMIEMPIRICAL MINIMIZER)
atv_unit_test(cpu/semiempirical/test_nddo_two_electron.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/test_rm1_solver.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/internal/test_scc_stages.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/test_scc_method.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/basis_data/test_dftb_3ob_hubbard_derivs.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/basis_data/test_dftb_3ob_tables.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/basis_data/test_dftb_mio_tables.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/basis_data/test_dftb_spin_constants.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/basis_data/test_gfn0_tables.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/basis_data/test_gfn1_tables.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/basis_data/test_gfn2_xtb_tables.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/basis_data/test_ipea_tables.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/internal/test_dftb3_scc.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/internal/test_ipea_cubic.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/internal/test_ipea_orbitals.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/internal/test_dftb_gamma_lattice.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/internal/test_dftb_spin.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/internal/test_nddo_derivative.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/internal/test_nddo_solver.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/internal/test_gfn1_filling.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/internal/test_nddo_system.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/internal/test_scc_mixer.cpp REQUIRES SEMIEMPIRICAL)
atv_unit_test(cpu/semiempirical/stages/test_nddo_stages.cpp REQUIRES SEMIEMPIRICAL)

# ── cpu/task ──────────────────────────────────────────────────────────
atv_unit_test(cpu/task/test_constraint_params.cpp)
atv_unit_test(cpu/task/test_launcher_gate.cpp REQUIRES MOLPY)
atv_unit_test(cpu/task/test_task_codec.cpp REQUIRES MOLPY)
atv_unit_test(cpu/task/test_task_materializer.cpp REQUIRES MD MINIMIZER MOLPY NEIGHBOR POTENTIALS)
atv_unit_test(cpu/task/test_task_spec.cpp REQUIRES MOLPY)

# ── cpu/units ─────────────────────────────────────────────────────────
atv_unit_test(cpu/units/test_frame.cpp)

# ── cpu/vibration ─────────────────────────────────────────────────────
atv_unit_test(cpu/vibration/test_hessian.cpp REQUIRES VIB)
atv_unit_test(cpu/vibration/test_hessian_accumulator.cpp REQUIRES VIB)
atv_unit_test(cpu/vibration/test_phonon.cpp REQUIRES VIB GPW)
atv_unit_test(cpu/vibration/test_phonon_dispersion.cpp REQUIRES VIB)
atv_unit_test(cpu/vibration/test_supercell.cpp REQUIRES VIB)
atv_unit_test(cpu/vibration/test_thermochem.cpp REQUIRES VIB)

# ── cpu/xc ────────────────────────────────────────────────────────────
atv_unit_test(cpu/xc/test_xc_functional.cpp REQUIRES "HF|PW")
atv_unit_test(cpu/xc/test_xc_internal.cpp REQUIRES HF)
atv_unit_test(cpu/xc/wb97m/test_kernel.cpp REQUIRES HF)

# ── cuda/asynchronous ─────────────────────────────────────────────────
atv_unit_test(cuda/asynchronous/test_capture_buffer.cu REQUIRES MD IO NEIGHBOR POTENTIALS)

atv_unit_test(cuda/bias/test_harmonic_bias.cu REQUIRES PATH)

# ── cuda/communication ────────────────────────────────────────────────
atv_unit_test(cuda/communication/test_multi_gpu.cu REQUIRES MD)
atv_unit_test(cuda/communication/test_spatial_grid.cu)

# ── cuda/component ────────────────────────────────────────────────────
atv_unit_test(cuda/component/test_barostat.cu)
atv_unit_test(cuda/component/test_component.cu)
atv_unit_test(cuda/component/test_constraint.cu)
atv_unit_test(cuda/component/test_hf.cu)
atv_unit_test(cuda/component/test_integrator.cu)
atv_unit_test(cuda/component/test_observer.cu)
atv_unit_test(cuda/component/test_optimizer.cu)
atv_unit_test(cuda/component/test_potential.cu)
atv_unit_test(cuda/component/test_recorder.cu)
atv_unit_test(cuda/component/test_thermostat.cu)

# ── cuda/device ───────────────────────────────────────────────────────
atv_unit_test(cuda/device/test_allocation.cu)
atv_unit_test(cuda/device/test_device_manager.cu)
atv_unit_test(cuda/device/test_event_ring.cu)

# ── cuda/driver ───────────────────────────────────────────────────────
atv_unit_test(cuda/driver/test_backend.cu)
atv_unit_test(cuda/driver/test_backend_traits.cu)
atv_unit_test(cuda/driver/test_driver.cu REQUIRES MD MINIMIZER)
atv_unit_test(cuda/driver/internal/test_device_verdict.cu REQUIRES MINIMIZER)

# ── cuda/dynamics ─────────────────────────────────────────────────────
atv_unit_test(cuda/dynamics/test_barostat.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/dynamics/test_brownian.cpp REQUIRES MD)
atv_unit_test(cuda/dynamics/test_brownian.cu REQUIRES MD)
atv_unit_test(cuda/dynamics/test_brownian_step.cpp REQUIRES MD)
atv_unit_test(cuda/dynamics/test_configurational_temperature.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/dynamics/test_deform.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/dynamics/test_fix_csvr.cu REQUIRES MD)
atv_unit_test(cuda/dynamics/test_fix_efield.cu REQUIRES MD)
atv_unit_test(cuda/dynamics/test_fix_oscillating_efield.cu REQUIRES MD)
atv_unit_test(cuda/dynamics/test_qeq.cu REQUIRES MD NEIGHBOR)
atv_unit_test(cuda/dynamics/test_fix_addforce.cu REQUIRES MD)
atv_unit_test(cuda/dynamics/test_fix_move.cu REQUIRES MD)
atv_unit_test(cuda/dynamics/test_fix_wall_lj1043.cu REQUIRES MD)
atv_unit_test(cuda/dynamics/test_fix_wall_lj.cu REQUIRES MD)
atv_unit_test(cuda/dynamics/test_fix_langevin.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/dynamics/test_fix_lincs.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/dynamics/test_fix_rattle.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/dynamics/test_fix_freeze.cu REQUIRES MD)
atv_unit_test(cuda/dynamics/test_fix_settle.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/dynamics/test_virtual_sites.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/dynamics/test_fix_shake.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/dynamics/test_init.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/dynamics/test_kinetic_energy.cu REQUIRES MD)
atv_unit_test(cuda/dynamics/test_md.cu REQUIRES MD)
atv_unit_test(cuda/dynamics/test_nose_hoover.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/dynamics/test_nose_hoover_nh.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/dynamics/test_nve_limit.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/dynamics/test_nvt_sllod.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/dynamics/test_velocity_verlet.cu REQUIRES MD NEIGHBOR POTENTIALS)

# ── cuda/evaluate ─────────────────────────────────────────────────────
atv_unit_test(cuda/evaluate/test_evaluate.cu REQUIRES EVALUATE)
atv_unit_test(cuda/montecarlo/test_mc.cu REQUIRES MC)

# ── cuda/frame ────────────────────────────────────────────────────────
atv_unit_test(cuda/frame/test_force_codec.cpp)
atv_unit_test(cuda/frame/test_molpy_exchange.cu REQUIRES MOLPY)
atv_unit_test(cuda/frame/test_precision.cu)
atv_unit_test(cuda/frame/test_transfer.cu)

# ── cuda/gpw ──────────────────────────────────────────────────────────
atv_unit_test(cuda/gpw/test_gpw_solver.cu REQUIRES GPW PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/gpw/internal/test_ao_diis_eigen.cu
    REQUIRES GPW PW
    OWN_EXE
    LINK CUDA::cufft CUDA::cublas CUDA::cusolver)
atv_unit_test(cuda/gpw/internal/test_gpw_forces.cu REQUIRES GPW PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/gpw/internal/test_kpoint_basis.cu REQUIRES GPW PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/gpw/internal/test_kpoint_collocate.cu REQUIRES GPW PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/gpw/internal/test_kpoint_diis_eigen.cu
    REQUIRES GPW PW
    OWN_EXE
    LINK CUDA::cufft CUDA::cublas CUDA::cusolver)
atv_unit_test(cuda/gpw/internal/test_kpoint_integrate.cu REQUIRES GPW PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/gpw/internal/test_kpoint_stvnl.cu REQUIRES GPW PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/gpw/internal/test_ks_chain.cu REQUIRES GPW PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/gpw/internal/test_multigrid_transfer.cu REQUIRES GPW PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/gpw/internal/test_poisson_fft.cu REQUIRES GPW PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/gpw/internal/test_product_collocate.cu REQUIRES GPW PW)
atv_unit_test(cuda/gpw/internal/test_product_integrate.cu REQUIRES GPW PW)
atv_unit_test(cuda/gpw/internal/test_product_weight_pack.cu REQUIRES GPW PW)
atv_unit_test(cuda/gpw/internal/test_spectral_fft.cu REQUIRES GPW PW OWN_EXE LINK CUDA::cufft)

# ── cuda/longrange ────────────────────────────────────────────────────
atv_unit_test(cuda/longrange/test_ewald.cu)
atv_unit_test(cuda/longrange/test_lj_pme.cu REQUIRES KSPACE EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cuda/longrange/test_pme.cu REQUIRES KSPACE)

# ── cuda/minimize ─────────────────────────────────────────────────────
atv_unit_test(cuda/minimize/internal/test_batch.cu REQUIRES MINIMIZER)
atv_unit_test(cuda/minimize/test_cg.cu REQUIRES MINIMIZER)
atv_unit_test(cuda/minimize/test_conv_check.cu REQUIRES MINIMIZER)
atv_unit_test(cuda/minimize/test_fire.cu REQUIRES MINIMIZER)
atv_unit_test(cuda/minimize/test_internal_coordinates.cu REQUIRES MINIMIZER)
atv_unit_test(cuda/minimize/test_lbfgs.cu REQUIRES MINIMIZER)
atv_unit_test(cuda/minimize/test_minimize.cu REQUIRES IO MINIMIZER NEIGHBOR POTENTIALS)
atv_unit_test(cuda/minimize/test_sd.cu REQUIRES MINIMIZER)
atv_unit_test(cuda/minimize/test_projected_gradient.cu REQUIRES MINIMIZER)
if(ATV_BUILD_CUDA)
    atv_unit_test(cuda/path/test_dimer.cu REQUIRES PATH EVALUATE)
endif()
atv_unit_test(cuda/minimize/test_cell_relax.cu REQUIRES MINIMIZER)

# ── cuda/neighbor ─────────────────────────────────────────────────────
atv_unit_test(cuda/neighbor/test_atom_cell_sort.cu
    REQUIRES NEIGHBOR
    OWN_EXE
    INCLUDES ${CMAKE_SOURCE_DIR}/src/cuda/neighbor)
atv_unit_test(cuda/neighbor/test_hilbert.cu REQUIRES NEIGHBOR)
atv_unit_test(cuda/neighbor/test_neighbor_list.cu REQUIRES NEIGHBOR)
atv_unit_test(cuda/neighbor/test_sort_and_cluster.cu REQUIRES HIP NEIGHBOR)
atv_unit_test(cuda/neighbor/test_nlist_impl.cu REQUIRES NEIGHBOR)

# ── cuda/observe ──────────────────────────────────────────────────────
atv_unit_test(cuda/observe/test_hirshfeld.cu REQUIRES HF)
atv_unit_test(cuda/observe/test_rdf.cu REQUIRES MD ANALYSIS NEIGHBOR POTENTIALS)

# ── cuda/planewave ────────────────────────────────────────────────────
atv_unit_test(cuda/planewave/test_pw_solver.cu REQUIRES PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/planewave/internal/test_device_density.cu REQUIRES PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/planewave/internal/test_device_solver.cu REQUIRES PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/planewave/internal/test_fft.cu REQUIRES PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/planewave/internal/test_frozen_functional_virial.cu
    REQUIRES PW
    OWN_EXE
    LINK CUDA::cufft)
atv_unit_test(cuda/planewave/internal/test_frozen_operator_virial.cu
    REQUIRES PW
    OWN_EXE
    LINK CUDA::cufft)
atv_unit_test(cuda/planewave/internal/test_grid_map.cu REQUIRES PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/planewave/internal/test_periodic_dispersion.cu REQUIRES PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/planewave/internal/test_poisson.cu REQUIRES PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/planewave/internal/test_pw_forces.cu REQUIRES PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/planewave/internal/test_veff.cu REQUIRES PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/planewave/internal/test_xc_frozen_virial.cu REQUIRES PW OWN_EXE LINK CUDA::cufft)

# ── cuda/potentials ───────────────────────────────────────────────────
atv_unit_test(cuda/potentials/class2/test_angle_class2.cu REQUIRES CLASS2)
atv_unit_test(cuda/potentials/class2/test_bond_class2.cu REQUIRES CLASS2)
atv_unit_test(cuda/potentials/class2/test_dihedral_class2.cu REQUIRES CLASS2)
atv_unit_test(cuda/potentials/class2/test_improper_class2.cu REQUIRES CLASS2)
atv_unit_test(cuda/potentials/class2/test_pair_lj_class2_coul_long.cu REQUIRES CLASS2 NEIGHBOR)
atv_unit_test(cuda/potentials/test_angle_cosine.cu REQUIRES POTENTIALS)
atv_unit_test(cuda/potentials/test_angle_harmonic.cu REQUIRES POTENTIALS)
atv_unit_test(cuda/potentials/test_bond_fene.cu REQUIRES MD NEIGHBOR POTENTIALS)
if(ATV_BUILD_CUDA)
    atv_unit_test(cuda/path/test_path_driver.cu REQUIRES PATH)
endif()
atv_unit_test(cuda/potentials/test_bond_harmonic.cu REQUIRES POTENTIALS)
atv_unit_test(cuda/vibration/test_hessian.cu REQUIRES CUDA VIB POTENTIALS)
atv_unit_test(cuda/potentials/test_coul_long.cu REQUIRES EVALUATE MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_ewald_2d.cu REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_dihedral_multi_harmonic.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_packed_tiles.cu REQUIRES POTENTIALS)
atv_unit_test(cuda/potentials/test_pair_wca.cu REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_pair_yukawa.cu REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_pair_buck.cu REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_pair_morse.cu REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_pair_lj_soft.cu REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_pair_coul_cut.cu REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_pair_damped_coulomb.cu REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_pair_lj_cut_tip4p_cut.cu REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_gb_obc2.cu REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_pim_induced_dipole.cu REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_sw.cu REQUIRES EVALUATE MOLPY NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_pair_coul_soft.cu REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_pair_gaussian_coul.cu REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_pair_born.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_pair_dpd.cu REQUIRES EVALUATE NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_pair_lj_cut.cu REQUIRES EVALUATE MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_pair_lj_cut_coul_long.cu
    REQUIRES EVALUATE MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_improper_harmonic.cu REQUIRES MD NEIGHBOR POTENTIALS)
atv_unit_test(cuda/potentials/test_periodic_torsion.cu REQUIRES MD NEIGHBOR POTENTIALS)

# ── cuda/record ───────────────────────────────────────────────────────
atv_unit_test(cuda/record/test_density_recorder.cu REQUIRES HF EVALUATE)
atv_unit_test(cuda/record/test_mrec_recorder.cu REQUIRES MD IO NEIGHBOR POTENTIALS)
atv_unit_test(cuda/record/test_pressure_series.cu REQUIRES MD IO NEIGHBOR POTENTIALS)
atv_unit_test(cuda/record/test_recorder.cu REQUIRES MD IO NEIGHBOR POTENTIALS)
atv_unit_test(cuda/record/test_thermo.cu REQUIRES MD IO NEIGHBOR POTENTIALS)

# ── cuda/scf ──────────────────────────────────────────────────────────
atv_unit_test(cuda/scf/test_device_integrals.cu REQUIRES HF)
atv_unit_test(cuda/observe/test_esp_charges.cu REQUIRES HF)
if(ATV_BUILD_CUDA)
    atv_unit_test(cuda/scf/test_dftd4.cu REQUIRES HF)
endif()
atv_unit_test(cuda/scf/internal/test_point_charges.cu REQUIRES HF)
atv_unit_test(cuda/scf/test_rhf.cu REQUIRES HF)
if(ATV_BUILD_CUDA)
    atv_unit_test(cuda/scf/test_ccsd.cu REQUIRES HF)
    atv_unit_test(cuda/scf/internal/test_cc_diis.cu REQUIRES HF)
    atv_unit_test(cuda/scf/internal/test_cc_workspace.cu REQUIRES HF)
endif()
atv_unit_test(cuda/scf/test_tdhf.cu REQUIRES HF)
atv_unit_test(cuda/scf/test_lowdin.cu REQUIRES HF)
atv_unit_test(cuda/scf/test_adc.cu REQUIRES HF)
if(ATV_BUILD_CUDA)
    atv_unit_test(cuda/scf/test_tda.cu REQUIRES HF)
    atv_unit_test(cuda/scf/test_rpa.cu REQUIRES HF)
    atv_unit_test(cuda/scf/internal/test_rpa_device.cu REQUIRES HF)
endif()

atv_unit_test(cuda/scf/test_d3_zero.cu REQUIRES HF NEIGHBOR EVALUATE)
atv_unit_test(cuda/scf/test_dftd3.cu REQUIRES HF NEIGHBOR EVALUATE)
if(ATV_BUILD_CUDA)
    atv_unit_test(cuda/scf/internal/test_krhf_fermi.cu REQUIRES HF)
    atv_unit_test(cuda/scf/test_krhf.cu REQUIRES HF)
    atv_unit_test(cuda/scf/test_kuhf.cu REQUIRES HF)
    atv_unit_test(cuda/scf/test_xdm.cu REQUIRES HF)
    atv_unit_test(cuda/scf/internal/test_fci_device.cu REQUIRES HF)
endif()
atv_unit_test(cuda/scf/test_scf_evaluator.cu)
atv_unit_test(cuda/scf/internal/test_convergence_check.cu REQUIRES HF)
atv_unit_test(cuda/scf/internal/test_delta_scf.cu REQUIRES HF)
atv_unit_test(cuda/scf/internal/test_ts_pairs.cu REQUIRES HF)
if(ATV_BUILD_CUDA)
    atv_unit_test(cuda/scf/internal/test_ts_grid.cu REQUIRES HF)
    atv_unit_test(cuda/scf/internal/test_ts_response.cu REQUIRES HF)
    atv_unit_test(cuda/scf/test_tkatchenko_scheffler.cu REQUIRES HF)
endif()
atv_unit_test(cuda/scf/internal/test_diis_mixer.cu REQUIRES HF)
atv_unit_test(cuda/linalg/test_eigen_solver.cu REQUIRES SEMIEMPIRICAL)
atv_unit_test(cuda/scf/internal/test_eigen_solver.cu REQUIRES HF)
atv_unit_test(cuda/scf/internal/test_lsda_grid.cu REQUIRES HF)
atv_unit_test(cuda/scf/internal/test_ip_adc.cu REQUIRES HF)
atv_unit_test(cuda/scf/internal/test_mp2_device.cu REQUIRES HF)
atv_unit_test(cuda/scf/internal/test_nuclear_identity.cu REQUIRES HF)
atv_unit_test(cuda/scf/internal/test_hermite_integrals.cu REQUIRES HF)
atv_unit_test(cuda/scf/internal/test_rhf_density.cu REQUIRES HF)
atv_unit_test(cuda/scf/internal/test_rhf_fock.cu REQUIRES HF)
atv_unit_test(cuda/scf/internal/test_rhf_scf_cycle.cu REQUIRES HF)
if(ATV_BUILD_CUDA)
    atv_unit_test(cuda/scf/internal/test_selected_ci.cu REQUIRES HF)
endif()
atv_unit_test(cuda/scf/internal/test_uhf_fock.cu REQUIRES HF)
atv_unit_test(cuda/scf/internal/test_uhf_guess.cu REQUIRES HF)
atv_unit_test(cuda/scf/internal/test_uhf_scf_cycle.cu REQUIRES HF)

# ── cuda/semiempirical ────────────────────────────────────────────────
atv_unit_test(cuda/semiempirical/internal/test_gfn1_filling.cu REQUIRES SEMIEMPIRICAL)
atv_unit_test(cuda/semiempirical/internal/test_gfn1_scc.cu REQUIRES SEMIEMPIRICAL)
atv_unit_test(cuda/semiempirical/internal/test_gfn1_geometry.cu REQUIRES SEMIEMPIRICAL)
if(ATV_BUILD_CUDA)
    atv_unit_test(cuda/semiempirical/internal/test_gfn1_residual.cu REQUIRES SEMIEMPIRICAL)
    atv_unit_test(cuda/semiempirical/test_gasteiger.cu REQUIRES SEMIEMPIRICAL)
    atv_unit_test(cuda/semiempirical/internal/test_gasteiger.cu REQUIRES SEMIEMPIRICAL)
    atv_unit_test(cuda/semiempirical/test_dftb0.cu REQUIRES SEMIEMPIRICAL EVALUATE)
    atv_unit_test(cuda/semiempirical/test_gfn0.cu REQUIRES SEMIEMPIRICAL EVALUATE)
    atv_unit_test(cuda/semiempirical/test_gfn1.cu REQUIRES SEMIEMPIRICAL EVALUATE)
endif()
atv_unit_test(cuda/semiempirical/internal/test_nddo_fock.cu REQUIRES SEMIEMPIRICAL)
atv_unit_test(cuda/semiempirical/internal/test_nddo_forces.cu REQUIRES SEMIEMPIRICAL)
atv_unit_test(cuda/semiempirical/internal/test_nddo_hcore.cu REQUIRES SEMIEMPIRICAL)
atv_unit_test(cuda/semiempirical/internal/test_nddo_two_electron.cu REQUIRES SEMIEMPIRICAL)
atv_unit_test(cuda/semiempirical/internal/test_nddo_workspace.cu REQUIRES SEMIEMPIRICAL)
if(ATV_BUILD_CUDA)
    atv_unit_test(cuda/semiempirical/test_am1_bcc_charges.cu REQUIRES SEMIEMPIRICAL)
endif()

# ── cuda/units ────────────────────────────────────────────────────────
atv_unit_test(cuda/units/test_electronic_frame.cu)

# ── cuda/xc ───────────────────────────────────────────────────────────
atv_unit_test(cuda/xc/test_xc_cam.cu REQUIRES "HF|PW")
atv_unit_test(cuda/xc/test_xc_lsda.cu REQUIRES PW OWN_EXE LINK CUDA::cufft)
atv_unit_test(cuda/xc/test_xc_pade.cu REQUIRES GPW PW)
atv_unit_test(cuda/xc/test_xc_pbe.cu REQUIRES PW OWN_EXE LINK CUDA::cufft)

# ── mpi/communication ─────────────────────────────────────────────────
atv_unit_test(mpi/communication/test_bcast_frame.cpp RANKS 1 2 4)
atv_unit_test(mpi/communication/test_comm_brick.cpp RANKS 1 2 8)
atv_unit_test(mpi/communication/test_domain.cpp RANKS 1 2 4 8)
atv_unit_test(mpi/communication/test_domain_runtime.cpp RANKS 1 2 4 8)
atv_unit_test(mpi/communication/test_gather.cpp RANKS 1 2 8)
atv_unit_test(mpi/communication/test_halo.cpp REQUIRES NEIGHBOR POTENTIALS RANKS 1 2 4 8)
atv_unit_test(mpi/communication/test_rebalance.cpp RANKS 1 8)
atv_unit_test(mpi/communication/test_reduce.cpp RANKS 2)

# ── mpi/driver ────────────────────────────────────────────────────────
atv_unit_test(mpi/driver/test_driver.cpp RANKS 2 4)
atv_unit_test(mpi/driver/test_runtime.cpp RANKS 2)

# ── mpi/dynamics ──────────────────────────────────────────────────────
atv_unit_test(mpi/dynamics/test_fix_rattle.cpp REQUIRES MD NEIGHBOR POTENTIALS RANKS 2 8)
atv_unit_test(mpi/dynamics/test_fix_shake.cpp REQUIRES MD NEIGHBOR POTENTIALS RANKS 2 8)
atv_unit_test(mpi/dynamics/test_init.cpp REQUIRES MD RANKS 2 4)

# ── mpi/evaluate ──────────────────────────────────────────────────────
atv_unit_test(mpi/evaluate/test_evaluate.cpp REQUIRES EVALUATE NEIGHBOR POTENTIALS RANKS 1 2)

# ── mpi/longrange ─────────────────────────────────────────────────────
atv_unit_test(mpi/longrange/test_pencil_fft.cpp REQUIRES KSPACE RANKS 1 4 7 12)
atv_unit_test(mpi/longrange/test_pppm.cpp REQUIRES KSPACE MD NEIGHBOR POTENTIALS RANKS 1 2 4)

# ── mpi/minimize ──────────────────────────────────────────────────────
atv_unit_test(mpi/minimize/test_anisotropic_cell_relax.cpp REQUIRES MINIMIZER RANKS 2 4)
atv_unit_test(mpi/minimize/test_cell_relax.cpp REQUIRES MINIMIZER RANKS 2 4)
atv_unit_test(mpi/minimize/test_cg.cpp REQUIRES MINIMIZER RANKS 2 4)
atv_unit_test(mpi/minimize/test_fire.cpp REQUIRES MINIMIZER RANKS 2 4)
atv_unit_test(mpi/minimize/test_joint_cell_relax.cpp REQUIRES MINIMIZER RANKS 2 4)
atv_unit_test(mpi/minimize/test_lbfgs.cpp REQUIRES MINIMIZER RANKS 2 4)
atv_unit_test(mpi/minimize/test_sd.cpp REQUIRES MINIMIZER RANKS 2 4)

# ── mpi/observe ───────────────────────────────────────────────────────
atv_unit_test(mpi/observe/test_classical_polarization.cpp RANKS 2)

# ── mpi/record ────────────────────────────────────────────────────────
atv_unit_test(mpi/record/test_profile_report.cpp RANKS 1 2)

# ── mpi/potentials ────────────────────────────────────────────────────
atv_unit_test(mpi/potentials/test_angle_harmonic.cpp REQUIRES MD NEIGHBOR POTENTIALS RANKS 1 8)
atv_unit_test(mpi/potentials/test_bond_harmonic.cpp REQUIRES MD NEIGHBOR POTENTIALS RANKS 1 8)
atv_unit_test(mpi/potentials/test_coul_long.cpp REQUIRES MD NEIGHBOR POTENTIALS RANKS 1 8)
atv_unit_test(mpi/potentials/test_dihedral_multi_harmonic.cpp
    REQUIRES MD NEIGHBOR POTENTIALS
    RANKS 1 8)
atv_unit_test(mpi/potentials/test_eam.cpp REQUIRES MOLPY NEIGHBOR POTENTIALS RANKS 2 4)
atv_unit_test(mpi/potentials/test_pair_lj_cut.cpp REQUIRES MD NEIGHBOR POTENTIALS RANKS 1 8)
atv_unit_test(mpi/potentials/test_sw.cpp REQUIRES MOLPY NEIGHBOR POTENTIALS RANKS 2 4)

# ── mpi/task ──────────────────────────────────────────────────────────
atv_unit_test(mpi/task/test_task_protocol.cpp REQUIRES MD MINIMIZER MOLPY RANKS 1 2 4)

# ── executables ───────────────────────────────────────────────────────

get_property(_atv_unit_sources GLOBAL PROPERTY ATV_UNIT_SOURCES)
add_executable(atv_tests ${_atv_unit_sources})
target_link_libraries(atv_tests PRIVATE atomiverse GTest::gtest_main)
target_include_directories(atv_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(atv_tests PROPERTIES CXX_STANDARD 20)
target_precompile_headers(atv_tests PRIVATE <gtest/gtest.h>
    "${CMAKE_SOURCE_DIR}/include/atomiverse/cpu/frame/frame.h")
get_property(_atv_serial_suites GLOBAL PROPERTY ATV_UNIT_SERIAL_SUITES)
if(_atv_serial_suites)
    # SERIAL suites fit the timeout on their own; concurrent tests otherwise
    # consume their wall-time budget.
    list(JOIN _atv_serial_suites ":" _atv_serial_filter)
    gtest_discover_tests(atv_tests DISCOVERY_MODE PRE_TEST
        TEST_FILTER "*-${_atv_serial_filter}"
        PROPERTIES TIMEOUT ${ATV_TEST_TIMEOUT_SECONDS}
                   ${ATV_TEST_THREAD_PROPERTIES})
    gtest_discover_tests(atv_tests DISCOVERY_MODE PRE_TEST
        TEST_FILTER "${_atv_serial_filter}"
        PROPERTIES RUN_SERIAL TRUE TIMEOUT ${ATV_TEST_TIMEOUT_SECONDS}
                   ${ATV_TEST_THREAD_PROPERTIES})
else()
    gtest_discover_tests(atv_tests DISCOVERY_MODE PRE_TEST
        PROPERTIES TIMEOUT ${ATV_TEST_TIMEOUT_SECONDS}
                   ${ATV_TEST_THREAD_PROPERTIES})
endif()

get_property(_atv_unit_cuda_sources GLOBAL PROPERTY ATV_UNIT_CUDA_SOURCES)
if(_atv_unit_cuda_sources)
    if(ATV_BUILD_HIP)
        get_property(_atv_hip_tests GLOBAL PROPERTY ATV_HIP_TEST_TARGETS)
        add_custom_target(atv_hip_tests DEPENDS atv_tests_cuda ${_atv_hip_tests})
    endif()
    # cuda/main.cu replaces gtest_main: one actionable failure without a GPU.
    if(ATV_BUILD_HIP)
        set_source_files_properties(cuda/main.cu PROPERTIES LANGUAGE HIP)
    endif()
    add_executable(atv_tests_cuda cuda/main.cu ${_atv_unit_cuda_sources})
    if(ATV_BUILD_HIP)
        target_link_options(atv_tests_cuda PRIVATE
            "LINKER:--wrap=hipStreamSynchronize" "LINKER:--wrap=hipEventSynchronize"
            "LINKER:--wrap=hipDeviceSynchronize" "LINKER:--wrap=hipMemcpy")
    endif()
    target_link_libraries(atv_tests_cuda PRIVATE atomiverse GTest::gtest)
    target_include_directories(atv_tests_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(atv_tests_cuda PRIVATE
        ATV_TEST_GPUS=${ATV_TEST_GPUS})
    set_target_properties(atv_tests_cuda PROPERTIES CXX_STANDARD 20
                          CUDA_SEPARABLE_COMPILATION ON)
    # Multi-GPU tests carry their device count in the name. Those the test
    # hosts cover are registered with label multigpu; the others are not
    # registered at all (ATV_TEST_GPUS above).
    set(_atv_gpu_words Two Four Eight)
    set(_atv_gpu_counts 2 4 8)
    set(_atv_multigpu_tests "")
    set(_atv_uncovered_tests "")
    foreach(k RANGE 2)
        list(GET _atv_gpu_words ${k} word)
        list(GET _atv_gpu_counts ${k} gpus)
        if(ATV_TEST_GPUS GREATER_EQUAL gpus)
            list(APPEND _atv_multigpu_tests "*On${word}Gpus")
        else()
            list(APPEND _atv_uncovered_tests "*On${word}Gpus")
        endif()
    endforeach()
    set(_atv_all_multigpu ${_atv_multigpu_tests} ${_atv_uncovered_tests})
    list(JOIN _atv_all_multigpu ":" _atv_multigpu_filter)
    gtest_discover_tests(atv_tests_cuda DISCOVERY_MODE PRE_TEST
        TEST_FILTER "*-${_atv_multigpu_filter}"
        PROPERTIES TIMEOUT ${ATV_TEST_TIMEOUT_SECONDS} LABELS cuda
                   ${ATV_TEST_THREAD_PROPERTIES})
    if(_atv_multigpu_tests)
        list(JOIN _atv_multigpu_tests ":" _atv_covered_filter)
        gtest_discover_tests(atv_tests_cuda DISCOVERY_MODE PRE_TEST
            TEST_FILTER "${_atv_covered_filter}"
            PROPERTIES TIMEOUT ${ATV_TEST_TIMEOUT_SECONDS}
                       LABELS "cuda\;multigpu"
                       ${ATV_TEST_THREAD_PROPERTIES})
    endif()
endif()

get_property(_atv_unit_mpi_sources GLOBAL PROPERTY ATV_UNIT_MPI_SOURCES)
if(_atv_unit_mpi_sources)
    add_executable(atv_tests_mpi mpi/main.cpp ${_atv_unit_mpi_sources})
    target_link_libraries(atv_tests_mpi PRIVATE atomiverse GTest::gtest MPI::MPI_CXX)
    target_include_directories(atv_tests_mpi PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    set_target_properties(atv_tests_mpi PROPERTIES CXX_STANDARD 20)
endif()

# libxc comparison of the XC functionals: opt-in, it needs libxc.
if(ATV_BUILD_XC_ORACLE)
    add_subdirectory(cpu/xc/oracle)
endif()

# cmake/AtvSourceStamp.cmake (the source-revision stamp of the Python
# extension) on a git checkout, a copy carrying .atv-source-commit, and a bare
# copy.
add_test(NAME source_stamp
    COMMAND ${CMAKE_COMMAND}
            -DSTAMP=${CMAKE_SOURCE_DIR}/cmake/AtvSourceStamp.cmake
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/source_stamp
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/test_source_stamp.cmake)
set_tests_properties(source_stamp PROPERTIES
    LABELS unit TIMEOUT ${ATV_TEST_TIMEOUT_SECONDS})
