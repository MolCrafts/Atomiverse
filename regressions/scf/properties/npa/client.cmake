add_executable(verify_npa "${CMAKE_CURRENT_LIST_DIR}/client.cpp")
target_link_libraries(verify_npa PRIVATE atomiverse)
target_compile_features(verify_npa PRIVATE cxx_std_20)
