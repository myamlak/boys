# C, Fortran, Python and one program for every processor

The headers are compiled for the processor you name to the compiler. A program that is sent to other people has to
run on theirs. For that, and for other languages, there is a small compiled library. It contains the code for
several instruction sets and takes the best one when it is called for the first time.

```
cmake -S boys -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target boys_compiled
```

Add `-DBUILD_SHARED_LIBS=ON` for a shared library (`.so`, `.dll`), as Python needs it.

## C++

```cpp
#include <boys/compiled.hpp>

boys::compiled::AllN(4, x, out, count, boys::ByOrder{});
std::puts(boys::compiled::InstructionSet());    // "AVX-512", "AVX2" or "baseline"
```

Link `boys::compiled`. If your project adds the library with `add_subdirectory` or `FetchContent`, set
`BOYS_BUILD_COMPILED=ON` first. These calls take the order as a number and use the default options. They cannot be
compiled into your loop, so hand over many x at a time.

## C

```c
#include <boys/boys.h>

double f[5];
if (boys_all_orders(4, 1.5, f) != BOYS_OK) { /* a wrong order or argument */ }
```

Every function checks what it gets and returns a code. The names that end in `_f` compute in single precision.
A complete program: [from_c.c](../examples/from_c.c).

## Fortran

The C functions through `iso_c_binding`. [from_fortran.f90](../examples/from_fortran.f90) has a module with the
interfaces that you can copy. With `boys_all_n_by_argument` and a stride of nmax + 1 the result is an array
`f(0:nmax, count)`.

## Python

[from_python.py](../examples/from_python.py) makes a function for NumPy arrays from the shared library, in ten lines
with `ctypes`.
