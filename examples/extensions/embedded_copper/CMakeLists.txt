cmake_minimum_required(VERSION 3.18)
project(EmbeddedCopper LANGUAGES CXX)

find_package(Atomiverse CONFIG REQUIRED COMPONENTS MD FEM IO)
add_executable(embedded-copper copper.cpp)
target_link_libraries(embedded-copper PRIVATE Atomiverse::atomiverse)
