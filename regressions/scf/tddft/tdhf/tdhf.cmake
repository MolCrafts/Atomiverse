add_executable(verify_tdhf "${CMAKE_CURRENT_LIST_DIR}/tdhf.cpp")
target_link_libraries(verify_tdhf PRIVATE atomiverse)
target_compile_features(verify_tdhf PRIVATE cxx_std_20)
