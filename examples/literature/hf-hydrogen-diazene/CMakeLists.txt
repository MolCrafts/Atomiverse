add_executable(hf_hydrogen_diazene curves.cpp)
target_link_libraries(hf_hydrogen_diazene PRIVATE atv_scf)
set_target_properties(
    hf_hydrogen_diazene
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/examples
)

if(ATV_BUILD_TESTS)
    add_executable(test_hf_hydrogen_diazene test_rhf.cpp)
    target_link_libraries(test_hf_hydrogen_diazene PRIVATE atv_scf GTest::gtest_main)
    add_test(NAME HydrogenDiazene COMMAND test_hf_hydrogen_diazene)
    set_tests_properties(
        HydrogenDiazene
        PROPERTIES TIMEOUT 10 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1"
    )
endif()
