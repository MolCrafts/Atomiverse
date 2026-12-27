add_executable(csvr_replay "${CMAKE_CURRENT_LIST_DIR}/client.cpp")
target_link_libraries(csvr_replay PRIVATE atomiverse)
target_compile_features(csvr_replay PRIVATE cxx_std_20)

function(csvr_cuda_client)
    if(ATV_BUILD_CUDA)
        configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/client.cpp"
                       "${CMAKE_BINARY_DIR}/csvr.cu" COPYONLY)
        add_executable(csvr_replay_cuda "${CMAKE_BINARY_DIR}/csvr.cu")
        target_link_libraries(csvr_replay_cuda PRIVATE atomiverse)
        set_target_properties(csvr_replay_cuda PROPERTIES CUDA_STANDARD 20 CUDA_SEPARABLE_COMPILATION ON)
    endif()
endfunction()
cmake_language(DEFER CALL csvr_cuda_client)
