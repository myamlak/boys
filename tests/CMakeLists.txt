# Plain programs: exit code 0 is a pass, 77 means that the processor cannot run it.

function(boys_test name source set)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE boys)
  target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_compile_options(${name} PRIVATE ${boys_flags_${set}})
  string(TOUPPER ${set} upper)
  target_compile_definitions(${name} PRIVATE BOYS_TEST_${upper} ${ARGN})
  boys_warnings(${name})
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
endfunction()

set(sets baseline)

if(boys_x64)
  list(APPEND sets avx2 avx512)
endif()

# Every option, in every call, with every instruction set.
foreach(set IN LISTS sets)
  foreach(family RANGE 2)
    boys_test(accuracy_${set}_${family} accuracy.cpp ${set} BOYS_TEST_FAMILY=${family})
  endforeach()

  foreach(part RANGE 1)
    boys_test(calls_${set}_${part} calls.cpp ${set} BOYS_TEST_PART=${part})
  endforeach()
endforeach()

# A user-defined method in the place of an option.
if(boys_x64)
  boys_test(own_method own_method.cpp avx2)
else()
  boys_test(own_method own_method.cpp baseline)
endif()

# The calls compiled with reordered arithmetic, the test itself without.
if(boys_x64)
  boys_test(fast_math fast_math.cpp avx2)
else()
  boys_test(fast_math fast_math.cpp baseline)
endif()

target_sources(fast_math PRIVATE fast_math_calls.cpp)
set_source_files_properties(fast_math_calls.cpp PROPERTIES COMPILE_OPTIONS
  $<IF:$<CXX_COMPILER_ID:MSVC>,/fp:fast,-ffast-math>)

# Refined reciprocal without a fused multiply-add nor contraction.
if(boys_x64)
  boys_test(refined_reciprocal refined_reciprocal.cpp baseline)
  if(MSVC)
    target_compile_options(refined_reciprocal PRIVATE /fp:precise)
  else()
    target_compile_options(refined_reciprocal PRIVATE -ffp-contract=off -mno-fma)
  endif()
endif()

# The code for CUDA devices, compiled for the processor. It is the same arithmetic.
foreach(family RANGE 2)
  if(boys_x64)
    boys_test(device_${family} device.cpp avx2 BOYS_TEST_FAMILY=${family})
    boys_test(device_avx512_${family} device.cpp avx512 BOYS_TEST_FAMILY=${family})
  else()
    boys_test(device_${family} device.cpp baseline BOYS_TEST_FAMILY=${family})
  endif()
endforeach()

# The values that the other tests compare with.
boys_test(reference reference.cpp baseline)

# The headers after <windows.h>, which defines macros such as near, far, min and max.
boys_test(windows_macros windows_macros.cpp baseline)

if(NOT BOYS_OWN_DEFAULTS)
  boys_test(own_defaults own_defaults.cpp baseline BOYS_OWN_DEFAULTS=1)
  target_include_directories(own_defaults PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

if(BOYS_BUILD_COMPILED)
  boys_test(compiled compiled.cpp baseline)
  target_link_libraries(compiled PRIVATE boys_compiled)
endif()

if(BOYS_BUILD_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)

  foreach(family RANGE 2)
    add_executable(cuda_${family} accuracy_cuda.cu)
    target_link_libraries(cuda_${family} PRIVATE boys)
    target_compile_definitions(cuda_${family} PRIVATE BOYS_TEST_FAMILY=${family})
    target_compile_options(cuda_${family} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
      $<$<CXX_COMPILER_ID:MSVC>:-Xcompiler=/Zc:preprocessor,/bigobj>)
    add_test(NAME cuda_${family} COMMAND cuda_${family})
    set_tests_properties(cuda_${family} PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL ON)
  endforeach()
endif()
