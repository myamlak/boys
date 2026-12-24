# The option probe: boys_probe for the CPU and boys_probe_cuda for a CUDA device.

# In a project of its own the probe is compiled for this machine. As a part of another project it gets
# that project's options and nothing else.
if(NOT PROJECT_IS_TOP_LEVEL)
  set(probe_flags "")
elseif(MSVC)
  set(probe_flags $<$<NOT:$<CONFIG:Debug>>:/O2>)

  if(boys_x64)
    list(APPEND probe_flags /arch:AVX2)
  endif()
elseif(boys_x64)
  set(probe_flags -O3 -march=native)
else()
  set(probe_flags -O3 -mcpu=native)
endif()

set(BOYS_PROBE_FLAGS "${probe_flags}" CACHE STRING
  "The compiler options the measured loops get. Use those of your own program")
set(BOYS_PROBE_ORDER "" CACHE STRING
  "The order of your calls, if your program knows it when it is compiled")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "boys_probe: no CMAKE_BUILD_TYPE is set; the measured loops are optimized anyway")
endif()

set(BOYS_PROBE_METHODS "" CACHE FILEPATH
  "A header with methods of your own, which are measured, too (docs/your-own-method.md)")

add_library(boys_probe_parts INTERFACE)
target_link_libraries(boys_probe_parts INTERFACE boys)
target_include_directories(boys_probe_parts INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

if(NOT BOYS_PROBE_ORDER STREQUAL "")
  target_compile_definitions(boys_probe_parts INTERFACE BOYS_PROBE_ORDER=${BOYS_PROBE_ORDER})
endif()

if(BOYS_PROBE_METHODS)
  if(NOT EXISTS "${BOYS_PROBE_METHODS}")
    message(FATAL_ERROR "BOYS_PROBE_METHODS names a file that does not exist: ${BOYS_PROBE_METHODS}")
  endif()

  file(TO_CMAKE_PATH "${BOYS_PROBE_METHODS}" methods)
  get_filename_component(methods_name "${methods}" NAME)
  get_filename_component(methods_folder "${methods}" DIRECTORY)
  target_include_directories(boys_probe_parts INTERFACE "${methods_folder}")
  target_compile_definitions(boys_probe_parts INTERFACE BOYS_PROBE_METHODS=<${methods_name}>
    BOYS_PROBE_METHODS_NAME="${methods_name}")
endif()

# The options of one precision and family, in a file of their own each, so that they compile in
# parallel.
function(probe_parts target source)
  foreach(precision fp64 fp32)
    if(precision STREQUAL fp64)
      set(real double)
      set(name Fp64)
    else()
      set(real float)
      set(name Fp32)
    endif()

    foreach(family RANGE 2)
      set(part ${target}_${precision}_${family})
      add_library(${part} OBJECT ${source})
      target_link_libraries(${part} PRIVATE boys_probe_parts)
      target_compile_definitions(${part} PRIVATE BOYS_PROBE_REAL=${real} BOYS_PROBE_FAMILY=${family}
        BOYS_PROBE_REGISTER=Register${name}Family${family})
      target_compile_options(${part} PRIVATE ${ARGN})
      boys_warnings(${part})
      target_sources(${target} PRIVATE $<TARGET_OBJECTS:${part}>)
    endforeach()
  endforeach()
endfunction()

add_executable(boys_probe probe.cpp cpu.cpp)
target_link_libraries(boys_probe PRIVATE boys_probe_parts)
target_include_directories(boys_probe PRIVATE ${PROJECT_SOURCE_DIR}/src)
boys_warnings(boys_probe)
probe_parts(boys_probe cpu_options.cpp ${BOYS_PROBE_FLAGS})
target_compile_definitions(boys_probe_fp64_0 PRIVATE BOYS_PROBE_NAMES_THE_SET)

if(BOYS_BUILD_TESTS)
  add_test(NAME probe COMMAND boys_probe --seconds 0 --write ${CMAKE_CURRENT_BINARY_DIR}/boys_own_defaults.hpp)
endif()

if(BOYS_BUILD_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  add_executable(boys_probe_cuda probe.cpp cuda.cu)
  target_link_libraries(boys_probe_cuda PRIVATE boys_probe_parts)
  probe_parts(boys_probe_cuda cuda_options.cu --expt-relaxed-constexpr
    $<$<CXX_COMPILER_ID:MSVC>:-Xcompiler=/Zc:preprocessor,/bigobj>)
  target_compile_options(boys_probe_cuda PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/Zc:preprocessor>)
endif()
