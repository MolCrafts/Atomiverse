cmake_minimum_required(VERSION 3.18)
project(ProjectedSlab LANGUAGES CXX)

find_package(Atomiverse CONFIG REQUIRED COMPONENTS MD FEM)
add_executable(projected-slab slab.cpp)
target_link_libraries(projected-slab PRIVATE Atomiverse::atomiverse)
