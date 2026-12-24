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
  "The compiler options the measured loops get on the CPU. Use those of your own program. The kernels
  of boys_probe_cuda get CMAKE_CUDA_FLAGS")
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
  if(NOT BOYS_PROBE_ORDER MATCHES "^([0-9]|[12][0-9]|3[0-2])$")
    message(FATAL_ERROR "BOYS_PROBE_ORDER is \"${BOYS_PROBE_ORDER}\" and not an order from 0 to 32")
  endif()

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
  add_test(NAME probe_x_log COMMAND boys_probe --seconds 0 --x-log 1e-3-40 --other-data 64)

  # One call of three arguments and one of two.
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/calls.txt" "2 0.5\n2 1.5\n0 7\n\n4 33\n4 1e3\n")
  add_test(NAME probe_calls_file
    COMMAND boys_probe --seconds 0 --calls-file ${CMAKE_CURRENT_BINARY_DIR}/calls.txt)
  set_tests_properties(probe_calls_file PROPERTIES PASS_REGULAR_EXPRESSION "5 arguments, 40 %.*; 2 together")

  # Each line is a command line that has to be refused, with a word of the reason.
  set(refused
    "--orders@0-4-8@is not an order" "--orders@3:1:2@is not an order" "--orders@3:0@above 0"
    "--orders@1,@not a number" "--orders@33@not an order" "--x@5-1@larger" "--x@0-inf@not a number"
    "--x-log@0-40@above 0" "--count@0@whole number" "--count@inf@not a number"
    "--other-data@1e9@whole number" "--seconds@nan@not a number" "--calls@some@no call" "--what@1@not known")
  set(number 0)

  foreach(line IN LISTS refused)
    string(REPLACE "@" ";" words "${line}")
    list(GET words 0 option)
    list(GET words 1 value)
    list(GET words 2 reason)
    add_test(NAME probe_refuses_${number} COMMAND boys_probe ${option} ${value})
    set_tests_properties(probe_refuses_${number} PROPERTIES PASS_REGULAR_EXPRESSION "${reason}")
    math(EXPR number "${number} + 1")
  endforeach()
endif()

if(BOYS_BUILD_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  add_executable(boys_probe_cuda probe.cpp cuda.cu)
  target_link_libraries(boys_probe_cuda PRIVATE boys_probe_parts)
  probe_parts(boys_probe_cuda cuda_options.cu --expt-relaxed-constexpr
    $<$<CXX_COMPILER_ID:MSVC>:-Xcompiler=/Zc:preprocessor,/bigobj>)
  target_compile_options(boys_probe_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/Zc:preprocessor>)
endif()
