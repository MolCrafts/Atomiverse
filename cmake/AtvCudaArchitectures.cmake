# The GPUs that the CUDA code is compiled for, as CMAKE_CUDA_ARCHITECTURES. First match wins:
#
# 1. -DCMAKE_CUDA_ARCHITECTURES=120, or the environment variable ATV_CUDA_ARCHITECTURES
# 2. the GPUs of this machine, as nvidia-smi names them
# 3. no GPU here: every generation the code is tested on (A100, GH200, RTX 5090)
#
# Include it before enable_language(CUDA).

# OFF explicitly disables architecture flags. Only an empty value requests detection.
if("${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
    set(_architectures "$ENV{ATV_CUDA_ARCHITECTURES}")
    set(_origin "ATV_CUDA_ARCHITECTURES")
    if("${_architectures}" STREQUAL "")
        find_program(ATV_NVIDIA_SMI nvidia-smi)
        mark_as_advanced(ATV_NVIDIA_SMI)
        if(ATV_NVIDIA_SMI)
            # One line per GPU, e.g. "12.0"; without a working driver, a message and an exit code.
            execute_process(
                COMMAND "${ATV_NVIDIA_SMI}" --query-gpu=compute_cap --format=csv,noheader
                RESULT_VARIABLE _status
                OUTPUT_VARIABLE _gpus
                ERROR_QUIET
            )
            if(_status EQUAL 0)
                string(REGEX MATCHALL "[0-9]+\\.[0-9]" _architectures "${_gpus}")
                string(REPLACE "." "" _architectures "${_architectures}")
            endif()
            list(REMOVE_DUPLICATES _architectures)
            list(SORT _architectures COMPARE NATURAL)
        endif()
        set(_origin "the GPUs of this machine")
    endif()
    if("${_architectures}" STREQUAL "")
        set(_architectures 80 90 120)
        set(_origin "no GPU found")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES
        "${_architectures}"
        CACHE STRING
        "GPU generations that the CUDA code is compiled for"
        FORCE
    )
    message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES} (${_origin})")
endif()
