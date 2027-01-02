# Copyright 2026 Hongpei Li
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(Spruce VERSION 0.1.2 LANGUAGES C)

option(BUILD_SHARED_LIBS "Build Spruce as a shared library" ON)
option(SPRUCE_BUILD_TESTING "Build the Spruce tests" ON)
option(SPRUCE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
# The presolver's pool of threads runs on POSIX threads; OFF builds a serial library,
# whose results are the same.
if(WIN32)
  set(SPRUCE_THREADS_DEFAULT OFF)
else()
  set(SPRUCE_THREADS_DEFAULT ON)
endif()
option(SPRUCE_THREADS "Build Spruce with its thread pool (POSIX threads)"
       ${SPRUCE_THREADS_DEFAULT})

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# The sources are UTF-8, their comments holding a few mathematical symbols; MSVC would
# read them in the system's code page. The public header is ASCII.
add_compile_options($<$<C_COMPILER_ID:MSVC>:/utf-8>)

set(SPRUCE_SOURCES
  src/api/presolver.c
  src/api/stage.c
  src/batch/batch.c
  src/batch/rounds.c
  src/core/affine.c
  src/core/changes.c
  src/core/cone_geometry.c
  src/core/cones.c
  src/core/equitable.c
  src/core/equitable_classes.c
  src/core/equitable_sums.c
  src/core/fold_lines.c
  src/core/maintain.c
  src/core/matrix.c
  src/core/matrix_pool.c
  src/core/model.c
  src/core/pool.c
  src/core/quadratic.c
  src/core/stack.c
  src/core/support.c
  src/core/workspace.c
  src/engine/engine_host.c
  src/options/options.c
  src/primitives/bound.c
  src/primitives/coordinates.c
  src/primitives/drop_row.c
  src/primitives/eliminate_block.c
  src/primitives/fix.c
  src/primitives/fix_at_infinity.c
  src/primitives/fold.c
  src/primitives/merge.c
  src/primitives/project.c
  src/primitives/registry.c
  src/primitives/restrict_cone.c
  src/primitives/restrict_kernel.c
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
  src/rules/conic/kernel_faces.c
  src/rules/conic/psd_merges.c
  src/rules/conic/psd_split.c
  src/rules/conic/zero_affine.c
  src/rules/lp/doubleton_equations.c
  src/rules/lp/dual_fixing.c
  src/rules/lp/folding.c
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
add_library(spruce_objects OBJECT ${SPRUCE_SOURCES})
target_include_directories(spruce_objects
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src)
set_target_properties(spruce_objects PROPERTIES C_VISIBILITY_PRESET hidden)
target_compile_definitions(spruce_objects PRIVATE SPRUCE_BUILDING
  $<$<BOOL:${BUILD_SHARED_LIBS}>:SPRUCE_SHARED>)
if(MSVC)
  target_compile_options(spruce_objects PRIVATE /W4 /fp:precise)
else()
  # Numerics must round identically everywhere: no floating-point contraction.
  # Every function starts on 64 bytes, so that where its loops lie relative to the
  # fetch blocks depends on its own code alone, not on the size of the code before
  # it, and its speed does not change with unrelated edits.
  target_compile_options(spruce_objects PRIVATE
    -Wall -Wextra -Wpedantic -Wshadow -Wstrict-prototypes -Wmissing-prototypes
    -ffp-contract=off -falign-functions=64)
endif()
if(SPRUCE_WARNINGS_AS_ERRORS)
  target_compile_options(spruce_objects PRIVATE $<IF:$<C_COMPILER_ID:MSVC>,/WX,-Werror>)
endif()
if(SPRUCE_THREADS)
  set(THREADS_PREFER_PTHREAD_FLAG ON)
  find_package(Threads REQUIRED)
  if(NOT CMAKE_USE_PTHREADS_INIT)
    message(FATAL_ERROR "SPRUCE_THREADS needs POSIX threads: configure with -DSPRUCE_THREADS=OFF")
  endif()
  target_compile_definitions(spruce_objects PRIVATE SPRUCE_THREADS)
  target_link_libraries(spruce_objects PRIVATE Threads::Threads)
endif()

add_library(spruce $<TARGET_OBJECTS:spruce_objects>)
add_library(Spruce::spruce ALIAS spruce)
target_include_directories(spruce PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
if(BUILD_SHARED_LIBS)
  target_compile_definitions(spruce INTERFACE SPRUCE_SHARED)
endif()
if(NOT MSVC)
  target_link_libraries(spruce PRIVATE m)
endif()
if(SPRUCE_THREADS)
  target_link_libraries(spruce PRIVATE Threads::Threads)
endif()

if(SPRUCE_BUILD_TESTING)
  enable_testing()
  add_library(spruce_internal STATIC $<TARGET_OBJECTS:spruce_objects>)
  target_include_directories(spruce_internal PUBLIC
    ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tests)
  if(NOT MSVC)
    target_link_libraries(spruce_internal PUBLIC m)
  endif()
  if(SPRUCE_THREADS)
    target_link_libraries(spruce_internal PUBLIC Threads::Threads)
  endif()
  foreach(name numerics matrix workspace primitives snapshot presolve dual_fixing cones
               evaluate parallel merge substitute elimination propagation dependent
               quadratic project eliminate eliminate_block conic_workspace
               affine_substitute cone_geometry certificates restrict_cone split_cone
               restrict_kernel psd_merges
               support free_stationarity substitute_write pool pool_matrix
               pool_rules folding stages verdicts batch)
    add_executable(spruce_test_${name} tests/test_${name}.c)
    target_link_libraries(spruce_test_${name} PRIVATE spruce_internal)
    if(NOT MSVC)
      target_compile_options(spruce_test_${name} PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME ${name} COMMAND spruce_test_${name})
  endforeach()
endif()
