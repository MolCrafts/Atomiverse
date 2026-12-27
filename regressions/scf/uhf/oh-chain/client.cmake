add_executable(oh_determinant EXCLUDE_FROM_ALL "${CMAKE_CURRENT_LIST_DIR}/determinant.cpp")
target_link_libraries(oh_determinant PRIVATE atomiverse)
target_compile_features(oh_determinant PRIVATE cxx_std_20)
