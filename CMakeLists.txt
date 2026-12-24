cmake_minimum_required(VERSION 3.25)

# The version is written once, in include/boys/version.hpp.
file(READ "${CMAKE_CURRENT_LIST_DIR}/include/boys/version.hpp" boys_version_text)
string(REGEX MATCH "kVersion = \"([0-9.]+)\"" unused "${boys_version_text}")
project(boys VERSION ${CMAKE_MATCH_1} DESCRIPTION "The Boys function" LANGUAGES CXX)

# Everything but the header library is off where another project adds this one.
option(BOYS_BUILD_COMPILED "Build boys::compiled: the choice of instructions at run time, and the C interface" ${PROJECT_IS_TOP_LEVEL})
option(BOYS_BUILD_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
option(BOYS_BUILD_EXAMPLES "Build the examples" ${PROJECT_IS_TOP_LEVEL})
option(BOYS_BUILD_PROBE "Build the option probe" ${PROJECT_IS_TOP_LEVEL})
option(BOYS_BUILD_CUDA "Build the tests, the probe and the example for a CUDA device (needs the CUDA toolkit)" OFF)
option(BOYS_WARNINGS_AS_ERRORS "Stop at a compiler warning in this repository's own files" OFF)
set(BOYS_OWN_DEFAULTS "" CACHE FILEPATH "The file of default options that the option probe wrote")

include(GNUInstallDirs)

# The library: headers only.
add_library(boys INTERFACE)
add_library(boys::boys ALIAS boys)
target_compile_features(boys INTERFACE cxx_std_20)
target_include_directories(boys INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

if(BOYS_OWN_DEFAULTS)
  if(NOT EXISTS "${BOYS_OWN_DEFAULTS}")
    message(FATAL_ERROR "BOYS_OWN_DEFAULTS names a file that does not exist: ${BOYS_OWN_DEFAULTS}")
  endif()

  configure_file("${BOYS_OWN_DEFAULTS}" "${CMAKE_CURRENT_BINARY_DIR}/own/boys_own_defaults.hpp" COPYONLY)
  target_include_directories(boys INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/own>)
  target_compile_definitions(boys INTERFACE BOYS_OWN_DEFAULTS=1)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/own/boys_own_defaults.hpp"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT CMAKE_GENERATOR_PLATFORM MATCHES "ARM"
   AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
  set(boys_x64 ON)
else()
  set(boys_x64 OFF)
endif()

# What lets the compiler use an instruction set.
if(MSVC)
  set(boys_flags_avx2 /arch:AVX2)
  set(boys_flags_avx512 /arch:AVX512)
else()
  set(boys_flags_avx2 -mavx2 -mfma)
  set(boys_flags_avx512 -mavx2 -mfma -mavx512f -mavx512vl -mavx512dq)
endif()

function(boys_warnings target)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/W4 /bigobj>
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>)
  set_target_properties(${target} PROPERTIES COMPILE_WARNING_AS_ERROR ${BOYS_WARNINGS_AS_ERRORS})
endfunction()

if(BOYS_BUILD_COMPILED)
  add_library(boys_compiled src/compiled.cpp src/boys_c.cpp)
  add_library(boys::compiled ALIAS boys_compiled)
  set_target_properties(boys_compiled PROPERTIES EXPORT_NAME compiled POSITION_INDEPENDENT_CODE ON
    WINDOWS_EXPORT_ALL_SYMBOLS ON)
  target_link_libraries(boys_compiled PUBLIC boys)
  boys_warnings(boys_compiled)
  set(boys_sets baseline)

  if(boys_x64)
    list(APPEND boys_sets avx2 avx512)
  endif()

  set(boys_name_baseline kBaseline)
  set(boys_name_avx2 kAvx2)
  set(boys_name_avx512 kAvx512)

  foreach(set IN LISTS boys_sets)
    add_library(boys_calls_${set} OBJECT src/calls.cpp)
    set_target_properties(boys_calls_${set} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(boys_calls_${set} PRIVATE boys)
    target_compile_definitions(boys_calls_${set} PRIVATE BOYS_SET=${boys_name_${set}})
    target_compile_options(boys_calls_${set} PRIVATE ${boys_flags_${set}})
    boys_warnings(boys_calls_${set})
    target_sources(boys_compiled PRIVATE $<TARGET_OBJECTS:boys_calls_${set}>)
  endforeach()

  install(TARGETS boys_compiled EXPORT boys)
endif()

if(BOYS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(BOYS_BUILD_EXAMPLES)
  enable_testing()
  add_subdirectory(examples)
endif()

if(BOYS_BUILD_PROBE)
  add_subdirectory(probe)
endif()

# Installing, for find_package(boys).
include(CMakePackageConfigHelpers)
install(TARGETS boys EXPORT boys)
install(DIRECTORY include/boys DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT boys FILE boysConfig.cmake NAMESPACE boys:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/boys)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/boysConfigVersion.cmake"
  COMPATIBILITY SameMajorVersion ARCH_INDEPENDENT)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/boysConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/boys)

if(PROJECT_IS_TOP_LEVEL)
  find_package(Doxygen QUIET)
endif()

if(PROJECT_IS_TOP_LEVEL AND DOXYGEN_FOUND)
  add_custom_target(boys_docs
    COMMAND "${CMAKE_COMMAND}" -E make_directory build/doxygen
    COMMAND "${CMAKE_COMMAND}" -E env BOYS_VERSION=${PROJECT_VERSION} "${DOXYGEN_EXECUTABLE}" Doxyfile
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" COMMENT "The reference, in build/doxygen/html")
endif()
