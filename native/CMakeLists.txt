cmake_minimum_required(VERSION 3.18)
project(tiny_voca_native LANGUAGES CXX)

set(TINY_VOCA_NATIVE_DIR ${CMAKE_CURRENT_LIST_DIR})

add_library(tiny_voca_core STATIC
    src/tiny_voca.cpp
    src/tiny_voca_c.cpp
)
target_compile_features(tiny_voca_core PUBLIC cxx_std_17)
target_include_directories(tiny_voca_core
    PUBLIC ${TINY_VOCA_NATIVE_DIR}/include
    PRIVATE ${TINY_VOCA_NATIVE_DIR}/third_party
)
set_target_properties(tiny_voca_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
if (CMAKE_DL_LIBS)
    target_link_libraries(tiny_voca_core PRIVATE ${CMAKE_DL_LIBS})
endif()
if (MSVC)
    target_compile_options(tiny_voca_core PRIVATE /W4)
else()
    target_compile_options(tiny_voca_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(tiny-voca-native src/cli.cpp)
target_link_libraries(tiny-voca-native PRIVATE tiny_voca_core)

add_executable(tiny-voca-native-daemon src/daemon.cpp)
target_link_libraries(tiny-voca-native-daemon PRIVATE tiny_voca_core)
if (UNIX)
    find_package(Threads REQUIRED)
    target_link_libraries(tiny-voca-native-daemon PRIVATE Threads::Threads)
endif()

if (TINY_VOCA_BUILD_PYTHON)
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(nanobind CONFIG REQUIRED)
    nanobind_add_module(_native python/bindings.cpp)
    target_link_libraries(_native PRIVATE tiny_voca_core)
    target_include_directories(_native PRIVATE ${TINY_VOCA_NATIVE_DIR}/include)
    install(TARGETS _native LIBRARY DESTINATION tiny_voca_native)
    install(FILES python/tiny_voca_native/__init__.py DESTINATION tiny_voca_native)
endif()

install(TARGETS tiny_voca_core tiny-voca-native tiny-voca-native-daemon)
install(DIRECTORY include/ DESTINATION include)

include(CTest)
if (BUILD_TESTING)
    add_executable(tiny-voca-native-test tests/test_native.cpp)
    target_link_libraries(tiny-voca-native-test PRIVATE tiny_voca_core)
    add_test(NAME tiny-voca-native-test COMMAND tiny-voca-native-test)
endif()

