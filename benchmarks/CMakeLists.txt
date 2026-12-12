# Native performance harnesses live under perf/. Deliberately NOT registered
# with ctest — tests/ is unit-only and "if it is registered, it runs"
# (see docs/developer/project-contract.md). The Python framework
# (`python -m benchmarks`) and the compare/ scripts need no CMake; the LAMMPS units comparison uses a native executable.
add_subdirectory(perf)

if(ATV_BUILD_MD AND ATV_BUILD_IO)
    add_executable(compare_lammps_units compare/lammps-units/lammps_units.cpp)
    target_link_libraries(compare_lammps_units PRIVATE atomiverse GTest::gtest_main)
    target_compile_definitions(compare_lammps_units PRIVATE
        ATV_LAMMPS_UNITS_DATA="${PROJECT_SOURCE_DIR}/benchmarks/compare/lammps-units/data")
    set_target_properties(compare_lammps_units PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()
