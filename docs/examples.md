# Examples

Each `.cpp`, `.cu`, `.c` and `.f90` file in `examples/` is a complete program. `my_method.hpp` is its header. CMake
builds the programs with the library, as `example_first_call` and so on.

| Program | shows |
| --- | --- |
| [first_call.cpp](../examples/first_call.cpp) | the first call |
| [many_arguments.cpp](../examples/many_arguments.cpp) | the two layouts of the results |
| [hydrogen_molecule.cpp](../examples/hydrogen_molecule.cpp) | the Hartree-Fock energy of H₂, with all its integrals |
| [electron_repulsion.cpp](../examples/electron_repulsion.cpp) | a contracted shell quartet of any angular momenta |
| [potential_and_field.cpp](../examples/potential_and_field.cpp) | the electrostatic potential and field on a grid |
| [another_option.cpp](../examples/another_option.cpp) | naming an option |
| [measure_my_loop.cpp](../examples/measure_my_loop.cpp) | the time of your own loop with every option |
| [my_method.cpp](../examples/my_method.cpp), [my_method.hpp](../examples/my_method.hpp) | your own method in the library's calls |
| [in_a_kernel.cu](../examples/in_a_kernel.cu) | the smallest CUDA kernel |
| [potential_on_a_device.cu](../examples/potential_on_a_device.cu) | the potential on a grid in a CUDA kernel |
| [from_c.c](../examples/from_c.c), [from_fortran.f90](../examples/from_fortran.f90), [from_python.py](../examples/from_python.py) | the compiled library from other languages |

The two CUDA programs need `-DBOYS_BUILD_CUDA=ON`. The one in Fortran needs `-DBOYS_BUILD_FORTRAN_EXAMPLE=ON` and the
compiled library.
`from_python.py` gets the path of the shared library as its argument ([Compiled library](compiled.md)).
