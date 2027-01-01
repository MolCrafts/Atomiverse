# Examples (see README.md). Only the C++ API examples build here:
#   cpp/         numbered C++ examples, one concept each (this CMake)
#   python/      Python API scripts (run with python)
#   cli/         input decks for the `atomiverse` CLI
#   extensions/  out-of-tree projects against an installed Atomiverse
add_subdirectory(cpp)

if(ATV_BUILD_HF)
    add_subdirectory(literature/hf-hydrogen-diazene)
endif()
