cmake_minimum_required(VERSION 3.18)
project(ContinuumCoupling LANGUAGES CXX)

find_package(Atomiverse CONFIG REQUIRED COMPONENTS MD)
add_executable(driven-chain harmonic_chain.cpp)
target_link_libraries(driven-chain PRIVATE Atomiverse::atomiverse)

add_executable(surface-3d surface_3d.cpp)
target_link_libraries(surface-3d PRIVATE Atomiverse::atomiverse)

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME elastic-bar COMMAND Python3::Interpreter
        ${CMAKE_CURRENT_SOURCE_DIR}/elastic_bar.py $<TARGET_FILE:driven-chain>)
    set_tests_properties(elastic-bar PROPERTIES TIMEOUT 10 ENVIRONMENT "OMP_NUM_THREADS=1")
    add_test(NAME elastic-block COMMAND Python3::Interpreter
        ${CMAKE_CURRENT_SOURCE_DIR}/elastic_block.py $<TARGET_FILE:surface-3d>)
    set_tests_properties(elastic-block PROPERTIES TIMEOUT 15 ENVIRONMENT "OMP_NUM_THREADS=1")
    add_test(NAME interface-3d COMMAND Python3::Interpreter
        ${CMAKE_CURRENT_SOURCE_DIR}/check_interface.py $<TARGET_FILE:surface-3d>)
    set_tests_properties(interface-3d PROPERTIES TIMEOUT 15 ENVIRONMENT "OMP_NUM_THREADS=1")
endif()
