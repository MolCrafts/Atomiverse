add_executable(molecular_xdm "${CMAKE_CURRENT_LIST_DIR}/client.cpp")
target_link_libraries(molecular_xdm PRIVATE atomiverse)
target_compile_features(molecular_xdm PRIVATE cxx_std_20)
