add_executable(damped_replay "${CMAKE_CURRENT_LIST_DIR}/replay.cpp")
target_link_libraries(damped_replay PRIVATE atomiverse)
target_compile_features(damped_replay PRIVATE cxx_std_20)

function(damped_cuda_client)
    if(ATV_BUILD_CUDA)
        configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/replay.cpp"
                       "${CMAKE_BINARY_DIR}/damped.cu" COPYONLY)
        add_executable(damped_replay_cuda "${CMAKE_BINARY_DIR}/damped.cu")
        target_link_libraries(damped_replay_cuda PRIVATE atomiverse)
        set_target_properties(damped_replay_cuda PROPERTIES CUDA_STANDARD 20 CUDA_SEPARABLE_COMPILATION ON)
    endif()
endfunction()
cmake_language(DEFER CALL damped_cuda_client)
