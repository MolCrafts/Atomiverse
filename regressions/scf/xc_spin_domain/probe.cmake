add_executable(spin_probe "${CMAKE_CURRENT_LIST_DIR}/probe.cpp")
target_link_libraries(spin_probe PRIVATE atomiverse)
target_compile_features(spin_probe PRIVATE cxx_std_20)

add_executable(spin_spectrum "${CMAKE_CURRENT_LIST_DIR}/spectrum.cpp")
target_link_libraries(spin_spectrum PRIVATE atomiverse)
target_compile_features(spin_spectrum PRIVATE cxx_std_20)

if(ATV_BUILD_CUDA)
    add_executable(spin_cuda "${CMAKE_CURRENT_LIST_DIR}/probe_cuda.cu")
    target_link_libraries(spin_cuda PRIVATE atomiverse)
    set_target_properties(spin_cuda PROPERTIES CUDA_STANDARD 20)
    target_compile_options(spin_cuda PRIVATE --fmad=false -Xcompiler=-fopenmp)
endif()
