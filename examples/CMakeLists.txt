foreach(name first_call many_arguments another_option hydrogen_molecule potential_and_field
             electron_repulsion measure_my_loop my_method)
  add_executable(example_${name} ${name}.cpp)
  target_link_libraries(example_${name} PRIVATE boys)
  boys_warnings(example_${name})
  add_test(NAME example_${name} COMMAND example_${name})
endforeach()

if(BOYS_BUILD_COMPILED)
  enable_language(C)
  add_executable(example_from_c from_c.c)
  target_link_libraries(example_from_c PRIVATE boys_compiled)
  set_target_properties(example_from_c PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME example_from_c COMMAND example_from_c)
endif()

# Off, because the Fortran and the C++ compiler have to fit together.
option(BOYS_BUILD_FORTRAN_EXAMPLE "Build the example in Fortran" OFF)

if(BOYS_BUILD_COMPILED AND BOYS_BUILD_FORTRAN_EXAMPLE)
  include(CheckLanguage)
  check_language(Fortran)

  if(NOT CMAKE_Fortran_COMPILER)
    message(FATAL_ERROR "BOYS_BUILD_FORTRAN_EXAMPLE needs a Fortran compiler, and CMake finds none")
  endif()

  enable_language(Fortran)
  add_executable(example_from_fortran from_fortran.f90)
  target_link_libraries(example_from_fortran PRIVATE boys_compiled)
  set_target_properties(example_from_fortran PROPERTIES LINKER_LANGUAGE CXX)
  target_link_libraries(example_from_fortran PRIVATE ${CMAKE_Fortran_IMPLICIT_LINK_LIBRARIES})
  target_link_directories(example_from_fortran PRIVATE ${CMAKE_Fortran_IMPLICIT_LINK_DIRECTORIES})
  add_test(NAME example_from_fortran COMMAND example_from_fortran)
endif()

if(BOYS_BUILD_CUDA)
  enable_language(CUDA)

  foreach(name in_a_kernel potential_on_a_device)
    add_executable(example_${name} ${name}.cu)
    target_link_libraries(example_${name} PRIVATE boys)
    set_target_properties(example_${name} PROPERTIES CUDA_STANDARD 20)
    target_compile_options(example_${name} PRIVATE --expt-relaxed-constexpr
      $<$<CXX_COMPILER_ID:MSVC>:-Xcompiler=/Zc:preprocessor>)
  endforeach()
endif()
