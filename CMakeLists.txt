cmake_minimum_required(VERSION 3.18)
project(tiny_voca LANGUAGES CXX)

option(TINY_VOCA_BUILD_PYTHON "Build the optional nanobind module" OFF)
include(CTest)
add_subdirectory(native)

