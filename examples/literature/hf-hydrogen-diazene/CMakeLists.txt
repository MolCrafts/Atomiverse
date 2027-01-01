add_executable(hf_hydrogen_diazene curves.cpp)
target_link_libraries(hf_hydrogen_diazene PRIVATE atv_scf)
set_target_properties(
    hf_hydrogen_diazene
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/examples
)
