cmake_minimum_required(VERSION 3.18)
project(ProjectedSlab LANGUAGES CXX)

include(CheckCXXSourceCompiles)
check_cxx_source_compiles(
    "#include <cfloat>
    static_assert(LDBL_MANT_DIG > DBL_MANT_DIG);
    int main() {}"
    EXTENDED_PRECISION
)
if(NOT EXTENDED_PRECISION)
    message(STATUS "Skipped: this example needs a long double with more digits than double")
    return()
endif()

find_package(Atomiverse CONFIG REQUIRED COMPONENTS MD FEM)
add_executable(projected-slab slab.cpp)
target_link_libraries(projected-slab PRIVATE Atomiverse::atomiverse)
