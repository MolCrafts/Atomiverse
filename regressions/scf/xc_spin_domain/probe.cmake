add_executable(spin_probe "${CMAKE_CURRENT_LIST_DIR}/probe.cpp")
target_link_libraries(spin_probe PRIVATE atomiverse)
target_compile_features(spin_probe PRIVATE cxx_std_20)

add_executable(spin_spectrum "${CMAKE_CURRENT_LIST_DIR}/spectrum.cpp")
target_link_libraries(spin_spectrum PRIVATE atomiverse)
target_compile_features(spin_spectrum PRIVATE cxx_std_20)
