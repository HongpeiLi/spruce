# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(PreFOS VERSION 2.0.0 LANGUAGES C)

option(BUILD_SHARED_LIBS "Build PreFOS as a shared library" ON)
option(PREFOS_BUILD_TESTING "Build the PreFOS tests" ON)
option(PREFOS_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
# The presolver's pool of threads (design §12.7) runs on POSIX threads; OFF builds a
# serial library, whose results are the same.
if(WIN32)
  set(PREFOS_THREADS_DEFAULT OFF)
else()
  set(PREFOS_THREADS_DEFAULT ON)
endif()
option(PREFOS_THREADS "Build PreFOS with its thread pool (POSIX threads)"
       ${PREFOS_THREADS_DEFAULT})

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(PREFOS_SOURCES
  src/api/presolver.c
  src/core/affine.c
  src/core/changes.c
  src/core/cone_geometry.c
  src/core/cones.c
  src/core/maintain.c
  src/core/matrix.c
  src/core/matrix_pool.c
  src/core/model.c
  src/core/pool.c
  src/core/quadratic.c
  src/core/stack.c
  src/core/support.c
  src/core/workspace.c
  src/options/options.c
  src/primitives/bound.c
  src/primitives/coordinates.c
  src/primitives/drop_row.c
  src/primitives/eliminate_block.c
  src/primitives/fix.c
  src/primitives/fix_at_infinity.c
  src/primitives/merge.c
  src/primitives/project.c
  src/primitives/registry.c
  src/primitives/restrict_cone.c
  src/primitives/side.c
  src/primitives/snapshot.c
  src/primitives/split_cone.c
  src/primitives/substitute.c
  src/primitives/tape.c
  src/recover/faces.c
  src/recover/free.c
  src/recover/recover.c
  src/rules/conic/empty_cones.c
  src/rules/conic/faces.c
  src/rules/conic/psd_split.c
  src/rules/conic/zero_affine.c
  src/rules/lp/doubleton_equations.c
  src/rules/lp/dual_fixing.c
  src/rules/lp/parallel_columns.c
  src/rules/lp/parallel_rows.c
  src/rules/lp/propagation.c
  src/rules/lp/redundant_rows.c
  src/rules/lp/relax_bounds.c
  src/rules/lp/singleton_columns.c
  src/rules/lp/singleton_inequalities.c
  src/rules/lp/trivial.c
  src/rules/qp/block_elimination.c
  src/rules/qp/dependent_rows.c
  src/rules/qp/elimination.c
  src/rules/qp/projection.c
  src/rules/registry.c
  src/schedule/first_lines.c
  src/schedule/plan.c
  src/schedule/schedule.c
  src/verify/check.c
  src/verify/cones.c
  src/verify/eigen.c
  src/verify/evaluate.c
)

# One set of objects builds the public library and the internal library the tests link.
add_library(prefos_objects OBJECT ${PREFOS_SOURCES})
target_include_directories(prefos_objects
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src)
set_target_properties(prefos_objects PROPERTIES C_VISIBILITY_PRESET hidden)
target_compile_definitions(prefos_objects PRIVATE PREFOS_BUILDING
  $<$<BOOL:${BUILD_SHARED_LIBS}>:PREFOS_SHARED>)
if(MSVC)
  target_compile_options(prefos_objects PRIVATE /W4 /fp:precise)
else()
  # Shared numerics must round identically everywhere: no floating-point contraction.
  # Every function starts on 64 bytes, so that where its loops lie relative to the
  # fetch blocks depends on its own code alone, not on the size of the code before
  # it (design §12.8).
  target_compile_options(prefos_objects PRIVATE
    -Wall -Wextra -Wpedantic -Wshadow -Wstrict-prototypes -Wmissing-prototypes
    -ffp-contract=off -falign-functions=64)
endif()
if(PREFOS_WARNINGS_AS_ERRORS)
  target_compile_options(prefos_objects PRIVATE $<IF:$<C_COMPILER_ID:MSVC>,/WX,-Werror>)
endif()
if(PREFOS_THREADS)
  set(THREADS_PREFER_PTHREAD_FLAG ON)
  find_package(Threads REQUIRED)
  if(NOT CMAKE_USE_PTHREADS_INIT)
    message(FATAL_ERROR "PREFOS_THREADS needs POSIX threads: configure with -DPREFOS_THREADS=OFF")
  endif()
  target_compile_definitions(prefos_objects PRIVATE PREFOS_THREADS)
  target_link_libraries(prefos_objects PRIVATE Threads::Threads)
endif()

add_library(PreFOS $<TARGET_OBJECTS:prefos_objects>)
add_library(PreFOS::PreFOS ALIAS PreFOS)
target_include_directories(PreFOS PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
if(BUILD_SHARED_LIBS)
  target_compile_definitions(PreFOS INTERFACE PREFOS_SHARED)
endif()
if(NOT MSVC)
  target_link_libraries(PreFOS PRIVATE m)
endif()
if(PREFOS_THREADS)
  target_link_libraries(PreFOS PRIVATE Threads::Threads)
endif()

if(PREFOS_BUILD_TESTING)
  enable_testing()
  add_library(prefos_internal STATIC $<TARGET_OBJECTS:prefos_objects>)
  target_include_directories(prefos_internal PUBLIC
    ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tests)
  if(NOT MSVC)
    target_link_libraries(prefos_internal PUBLIC m)
  endif()
  if(PREFOS_THREADS)
    target_link_libraries(prefos_internal PUBLIC Threads::Threads)
  endif()
  foreach(name numerics matrix workspace primitives snapshot presolve dual_fixing cones
               evaluate parallel merge substitute elimination propagation dependent
               quadratic project eliminate eliminate_block conic_workspace
               affine_substitute cone_geometry certificates restrict_cone split_cone
               support free_stationarity substitute_write pool pool_matrix
               pool_rules)
    add_executable(prefos_test_${name} tests/test_${name}.c)
    target_link_libraries(prefos_test_${name} PRIVATE prefos_internal)
    if(NOT MSVC)
      target_compile_options(prefos_test_${name} PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME ${name} COMMAND prefos_test_${name})
  endforeach()
endif()
