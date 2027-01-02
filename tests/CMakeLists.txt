include(GoogleTest)

# CTest assigns properties by test name. In a mixed build a CPU test with
# the same Suite.Case as a GPU test can inherit its cuda label. Keep the
# native GPU names and the names in CPU-only builds stable.
set(ATV_CPU_TEST_PREFIX)
if(ATV_BUILD_GPU)
    set(ATV_CPU_TEST_PREFIX TEST_PREFIX "cpu.")
endif()

# One OpenMP thread per unit test: the systems are tiny, and some tests compare
# two runs bit for bit.
set(ATV_TEST_OMP_THREADS 1 CACHE STRING "OMP_NUM_THREADS for single-process unit tests")
set(ATV_TEST_MPI_OMP_THREADS 1 CACHE STRING "OMP_NUM_THREADS per rank for MPI unit tests")
# GPUs on every host that runs this build's CUDA tests. A CUDA test named
# `*On<Two|Four|Eight>Gpus` needs that many devices: it is registered (label
# `multigpu`) only when this count covers it, and never registered otherwise;
# atv_tests_cuda fails at start-up on a host with fewer devices. No test skips.
set(ATV_TEST_GPUS 1 CACHE STRING "GPUs of every host that runs this build's CUDA tests")
if(NOT ATV_TEST_GPUS MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "ATV_TEST_GPUS=${ATV_TEST_GPUS}: a positive GPU count")
endif()
# Every ctest entry is killed at this wall time.
set(ATV_TEST_TIMEOUT_SECONDS 10 CACHE STRING "Maximum wall seconds for any unit test under ctest")

# Thread pins for every single-process unit test, as gtest_discover_tests
# PROPERTIES pairs with one variable per property. A two-entry ENVIRONMENT
# list does not cross gtest_discover_tests on every CMake: unescaped, CMake
# 4.2 splits it and drops OPENBLAS_NUM_THREADS; escaped (`\;`), CMake 4.4
# keeps the escape and hands each test the one variable
# OMP_NUM_THREADS="1;OPENBLAS_NUM_THREADS=1", which libgomp rejects and
# ignores. (CMake < 3.22 ignores ENVIRONMENT_MODIFICATION, and OpenBLAS then
# follows OMP_NUM_THREADS.)
set(ATV_TEST_THREAD_PROPERTIES
    ENVIRONMENT
    "OMP_NUM_THREADS=${ATV_TEST_OMP_THREADS}"
    ENVIRONMENT_MODIFICATION
    "OPENBLAS_NUM_THREADS=set:${ATV_TEST_OMP_THREADS}"
)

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
#       [MODULE <module>]        the program it goes to, when it uses more than the
#                                module it tests (cmake/AtvModules.cmake)
#       [OWN_EXE                 own executable instead of the shared one, with
#        [SOURCES <file>...] [INCLUDES <dir>...] [LINK <lib>...] [DEFINES <def>...]])
#
# .cpp files are compiled into atv_tests_<module>, a program per module of the
# library that compiles only what the module uses (ctest -L <module> runs it);
# the target atv_tests builds them all. In a GPU build the files under cuda/ are
# compiled into atv_tests_cuda_<module> in the same way (labels cuda and cuda_<module>);
# atv_tests_cuda builds them all. Files under mpi/ go into atv_tests_mpi (only with MPI).
function(atv_unit_test file)
    get_property(listed GLOBAL PROPERTY ATV_UNIT_TESTS_LISTED)
    if(file IN_LIST listed)
        message(FATAL_ERROR "tests/unit_tests.cmake: ${file} is listed twice")
    endif()
    set_property(GLOBAL APPEND PROPERTY ATV_UNIT_TESTS_LISTED ${file})
    cmake_parse_arguments(
        T
        "SERIAL;OWN_EXE"
        "MODULE"
        "REQUIRES;RANKS;SOURCES;INCLUDES;LINK;DEFINES"
        ${ARGN}
    )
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
        set_source_files_properties(
            ${file}
            PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
        )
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
        set(rank_words
            One
            Two
            Four
            Seven
            Eight
            Twelve
        )
        set(rank_counts
            1
            2
            4
            7
            8
            12
        )
        file(READ ${path} content)
        string(
            REGEX MATCHALL "\nTEST[_A-Z]*\\([ \t\n]*[A-Za-z0-9_]+[ \t\n]*,[ \t\n]*[A-Za-z0-9_]+"
            decls
            "\n${content}"
        )
        list(LENGTH decls n_tests)
        set(tagged "")
        foreach(decl IN LISTS decls)
            string(
                REGEX REPLACE
                    "^\nTEST[_A-Z]*\\([ \t\n]*([A-Za-z0-9_]+)[ \t\n]*,[ \t\n]*([A-Za-z0-9_]+)$"
                "\\1.\\2"
                test
                "${decl}"
            )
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
                    message(
                        FATAL_ERROR
                        "atv_unit_test(${file}): ${test} runs on "
                        "${count} ranks, which RANKS (${T_RANKS}) does not list"
                    )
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
                message(
                    FATAL_ERROR
                    "atv_unit_test(${file}): no test runs on "
                    "${n} ranks; drop ${n} from RANKS"
                )
            endif()
            set(rank_filter "${filter}")
            if(excluded)
                list(JOIN excluded ":" excluded)
                set(rank_filter "${filter}-${excluded}")
            endif()
            add_test(
                NAME ${name}_n${n}
                COMMAND
                    ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${n} ${MPIEXEC_PREFLAGS}
                    $<TARGET_FILE:atv_tests_mpi> ${MPIEXEC_POSTFLAGS} --gtest_filter=${rank_filter}
            )
            set_tests_properties(
                ${name}_n${n}
                PROPERTIES
                    LABELS "mpi"
                    RUN_SERIAL TRUE
                    RESOURCE_LOCK "mpi_singleton"
                    TIMEOUT ${ATV_TEST_TIMEOUT_SECONDS}
                    ENVIRONMENT "OMP_NUM_THREADS=${ATV_TEST_MPI_OMP_THREADS}"
                    PASS_REGULAR_EXPRESSION "PASSED[^a-zA-Z]"
                    FAIL_REGULAR_EXPRESSION "FAILED[^a-zA-Z]"
            )
        endforeach()
        return()
    endif()

    set(module ${T_MODULE})
    if(NOT module)
        string(REPLACE "/test_" "/" tested ${file})
        atv_module_of(module ${tested})
    endif()
    set(library atomiverse)
    if(labels STREQUAL "cuda")
        string(PREPEND module cuda_)
        set(library atv_${module})
        set(labels "cuda\\;${module}")
    endif()

    if(T_OWN_EXE)
        if(module MATCHES "^cuda_")
            set_property(GLOBAL APPEND PROPERTY ATV_UNIT_PROGRAMS_${module} test_${name})
        endif()
        add_executable(test_${name} ${file} ${T_SOURCES})
        target_link_libraries(
            test_${name}
            PRIVATE ${library} atv_test_data GTest::gtest_main ${T_LINK}
        )
        set_target_properties(test_${name} PROPERTIES CXX_STANDARD 20 CUDA_SEPARABLE_COMPILATION ON)
        target_include_directories(test_${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${T_INCLUDES})
        target_compile_definitions(test_${name} PRIVATE ${T_DEFINES})
        set(prefix ${ATV_CPU_TEST_PREFIX})
        if(module MATCHES "^cuda_")
            set(prefix)
        endif()
        gtest_discover_tests(
            test_${name}
            ${prefix}
            DISCOVERY_MODE PRE_TEST
            PROPERTIES
                TIMEOUT ${ATV_TEST_TIMEOUT_SECONDS}
                LABELS "${labels}"
                ${ATV_TEST_THREAD_PROPERTIES}
        )
        return()
    endif()

    string(REGEX REPLACE "^cuda_" "" declared "${module}")
    if(NOT declared IN_LIST ATV_MODULES)
        message(FATAL_ERROR "atv_unit_test(${file}): name its MODULE, one of ${ATV_MODULES}")
    endif()
    set_property(GLOBAL APPEND PROPERTY ATV_UNIT_SOURCES_${module} ${path})
    if(T_SERIAL)
        set_property(GLOBAL APPEND PROPERTY ATV_UNIT_SERIAL_SUITES_${module} ${suites})
    endif()
endfunction()

add_library(atv_test_data STATIC support/data_path.cpp)
target_compile_features(atv_test_data PRIVATE cxx_std_20)
target_compile_definitions(
    atv_test_data
    PRIVATE ATV_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
)
# clang-tidy reads a changed header of support/ with the flags of this target.
target_include_directories(
    atv_test_data
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include
)
# support/reference.h, which its users include, reads .npy files.
target_link_libraries(atv_test_data PUBLIC xtensor)

# ── the unit tests, one line per file ─────────────────────────────────
include(unit_tests.cmake)
get_property(listed GLOBAL PROPERTY ATV_UNIT_TESTS_LISTED)
file(
    GLOB_RECURSE present
    RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
    CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cu
)
list(FILTER present EXCLUDE REGEX "^(cpu/xc/oracle|portable)/") # these have a CMakeLists.txt of their own
list(REMOVE_ITEM present ${listed})
if(present)
    message(FATAL_ERROR "tests/unit_tests.cmake does not list ${present}")
endif()

# ── executables ───────────────────────────────────────────────────────

add_custom_target(atv_tests)
foreach(module IN LISTS ATV_MODULES)
    get_property(sources GLOBAL PROPERTY ATV_UNIT_SOURCES_${module})
    if(NOT sources)
        continue()
    endif()
    set(program atv_tests_${module})
    add_executable(${program} ${sources})
    add_dependencies(atv_tests ${program})
    list(TRANSFORM ATV_MODULE_${module}_TESTS_USE PREPEND atv_ OUTPUT_VARIABLE used)
    target_link_libraries(${program} PRIVATE atv_${module} ${used} atv_test_data GTest::gtest_main)
    target_include_directories(${program} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    set_target_properties(${program} PROPERTIES CXX_STANDARD 20)
    # SERIAL suites fit the timeout on their own; concurrent tests otherwise
    # consume their wall-time budget.
    get_property(serial GLOBAL PROPERTY ATV_UNIT_SERIAL_SUITES_${module})
    list(JOIN serial ":" serial)
    set(options
        ${ATV_CPU_TEST_PREFIX}
        DISCOVERY_MODE
        PRE_TEST
        PROPERTIES
        LABELS
        ${module}
        TIMEOUT
        ${ATV_TEST_TIMEOUT_SECONDS}
        ${ATV_TEST_THREAD_PROPERTIES}
    )
    if(serial)
        gtest_discover_tests(${program} TEST_FILTER "*-${serial}" ${options})
        gtest_discover_tests(${program} TEST_FILTER "${serial}" ${options} RUN_SERIAL TRUE)
    else()
        gtest_discover_tests(${program} ${options})
    endif()
endforeach()

# The trajectory observers are registered by reference through the C++ MD driver.
if(ATV_BUILD_MD AND ATV_BUILD_ANALYSIS)
    add_executable(test_integration_observe ../integration/trajectory_correlation.cpp)
    target_link_libraries(
        test_integration_observe
        PRIVATE atv_observe atv_test_data GTest::gtest_main
    )
    target_include_directories(test_integration_observe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_dependencies(atv_tests_observe test_integration_observe)
    gtest_discover_tests(
        test_integration_observe
        ${ATV_CPU_TEST_PREFIX}
        DISCOVERY_MODE PRE_TEST
        PROPERTIES LABELS observe TIMEOUT ${ATV_TEST_TIMEOUT_SECONDS} ${ATV_TEST_THREAD_PROPERTIES}
    )
endif()

# The converged molecular workflows exercise C++ entry points that the
# Python regressions cannot reach, including a borrowed Component and QM rows.
if(TARGET atv_tests_scf AND ATV_BUILD_HF)
    target_sources(atv_tests_scf PRIVATE ../integration/lowdin_ecp.cpp)
    target_sources(atv_tests_scf PRIVATE ../integration/spherical_cube.cpp)
endif()

if(TARGET atv_tests_semiempirical)
    add_executable(test_integration_semiempirical ../integration/gfn2.cpp)
    target_sources(test_integration_semiempirical PRIVATE ../integration/nddo_density.cpp)
    target_link_libraries(
        test_integration_semiempirical
        PRIVATE atv_semiempirical atv_test_data GTest::gtest_main
    )
    target_include_directories(test_integration_semiempirical PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_dependencies(atv_tests_semiempirical test_integration_semiempirical)
    gtest_discover_tests(
        test_integration_semiempirical
        ${ATV_CPU_TEST_PREFIX}
        DISCOVERY_MODE PRE_TEST
        PROPERTIES
            LABELS semiempirical
            TIMEOUT ${ATV_TEST_TIMEOUT_SECONDS}
            ${ATV_TEST_THREAD_PROPERTIES}
    )
endif()

if(ATV_BUILD_GPU)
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
    list(JOIN _atv_multigpu_tests ":" _atv_covered_filter)
    # cuda/main.cu replaces gtest_main: one actionable failure without a GPU.
    if(ATV_BUILD_HIP)
        set_source_files_properties(cuda/main.cu PROPERTIES LANGUAGE HIP)
    endif()
    add_custom_target(atv_tests_cuda)
endif()
foreach(module IN LISTS ATV_MODULES)
    get_property(sources GLOBAL PROPERTY ATV_UNIT_SOURCES_cuda_${module})
    get_property(others GLOBAL PROPERTY ATV_UNIT_PROGRAMS_cuda_${module})
    if(NOT sources AND NOT others)
        continue()
    endif()
    set(program atv_tests_cuda_${module})
    add_dependencies(atv_tests_cuda ${program})
    if(NOT sources) # every file has an executable of its own
        add_custom_target(${program} DEPENDS ${others})
        continue()
    endif()
    add_executable(${program} cuda/main.cu ${sources})
    if(others)
        add_dependencies(${program} ${others})
    endif()
    if(ATV_BUILD_HIP AND module STREQUAL "neighbor")
        # test_neighbor_list.cu defines the wrappers: it counts the waits of the host.
        target_link_options(
            ${program}
            PRIVATE
                "LINKER:--wrap=hipStreamSynchronize"
                "LINKER:--wrap=hipEventSynchronize"
                "LINKER:--wrap=hipDeviceSynchronize"
                "LINKER:--wrap=hipMemcpy"
        )
    endif()
    list(TRANSFORM ATV_MODULE_${module}_TESTS_USE PREPEND atv_cuda_ OUTPUT_VARIABLE used)
    target_link_libraries(${program} PRIVATE atv_cuda_${module} ${used} atv_test_data GTest::gtest)
    target_include_directories(${program} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(${program} PRIVATE ATV_TEST_GPUS=${ATV_TEST_GPUS})
    set_target_properties(${program} PROPERTIES CXX_STANDARD 20 CUDA_SEPARABLE_COMPILATION ON)
    set(options TIMEOUT ${ATV_TEST_TIMEOUT_SECONDS} ${ATV_TEST_THREAD_PROPERTIES})
    gtest_discover_tests(
        ${program}
        DISCOVERY_MODE PRE_TEST
        TEST_FILTER "*-${_atv_multigpu_filter}"
        PROPERTIES LABELS "cuda\;cuda_${module}" ${options}
    )
    if(_atv_multigpu_tests)
        gtest_discover_tests(
            ${program}
            DISCOVERY_MODE PRE_TEST
            TEST_FILTER "${_atv_covered_filter}"
            PROPERTIES LABELS "cuda\;cuda_${module}\;multigpu" ${options}
        )
    endif()
endforeach()

get_property(_atv_unit_mpi_sources GLOBAL PROPERTY ATV_UNIT_MPI_SOURCES)
if(_atv_unit_mpi_sources)
    add_executable(atv_tests_mpi mpi/main.cpp ${_atv_unit_mpi_sources})
    target_link_libraries(atv_tests_mpi PRIVATE atomiverse atv_test_data GTest::gtest MPI::MPI_CXX)
    target_include_directories(atv_tests_mpi PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    set_target_properties(atv_tests_mpi PROPERTIES CXX_STANDARD 20)
endif()

# libxc comparison of the XC functionals: opt-in, it needs libxc.
if(ATV_BUILD_XC_ORACLE)
    add_subdirectory(cpu/xc/oracle)
endif()
