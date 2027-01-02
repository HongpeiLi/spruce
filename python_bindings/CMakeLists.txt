# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0

# The Python module, with the library linked into it.

cmake_minimum_required(VERSION 3.20)
project(SprucePython LANGUAGES C CXX)

set(BUILD_SHARED_LIBS OFF)
set(SPRUCE_BUILD_TESTING OFF)
add_subdirectory(.. spruce)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_core MODULE bindings.cpp)
target_compile_features(_core PRIVATE cxx_std_17)
target_link_libraries(_core PRIVATE Spruce::spruce)
if(NOT MSVC)
  target_compile_options(_core PRIVATE -Wall -Wextra)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # The library's symbols stay apart from those of other modules in the process.
  target_link_options(_core PRIVATE "LINKER:--exclude-libs,ALL")
  # Python may have loaded a libstdc++ older than the compiler's: the module brings
  # its own where the static library is installed.
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_LINK_OPTIONS -static-libstdc++ -static-libgcc)
  check_cxx_source_compiles("#include <string>
int main(int argc, char **) { return std::string(argc, 'x').size() > 9; }"
    SPRUCE_HAVE_STATIC_LIBSTDCXX)
  if(SPRUCE_HAVE_STATIC_LIBSTDCXX)
    target_link_options(_core PRIVATE -static-libstdc++ -static-libgcc)
  endif()
endif()
install(TARGETS _core LIBRARY DESTINATION .)
