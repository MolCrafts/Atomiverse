add_executable(verify_pairs "${CMAKE_CURRENT_LIST_DIR}/pairs.cpp")
target_link_libraries(verify_pairs PRIVATE atomiverse)
target_compile_features(verify_pairs PRIVATE cxx_std_20)
