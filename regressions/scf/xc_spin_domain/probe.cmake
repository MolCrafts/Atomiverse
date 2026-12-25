add_executable(spin_probe "${CMAKE_CURRENT_LIST_DIR}/probe.cpp")
target_link_libraries(spin_probe PRIVATE atomiverse)
target_compile_features(spin_probe PRIVATE cxx_std_20)
