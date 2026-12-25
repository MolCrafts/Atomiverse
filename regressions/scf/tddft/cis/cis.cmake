add_executable(verify_cis "${CMAKE_CURRENT_LIST_DIR}/cis.cpp")
target_link_libraries(verify_cis PRIVATE atomiverse)
target_compile_features(verify_cis PRIVATE cxx_std_20)
