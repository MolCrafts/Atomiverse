add_executable(damped_replay "${CMAKE_CURRENT_LIST_DIR}/replay.cpp")
target_link_libraries(damped_replay PRIVATE atomiverse)
target_compile_features(damped_replay PRIVATE cxx_std_20)
