# The compiled library: every processor, C, Fortran and Python

The headers are compiled for the processor that you name to the compiler. The compiled library, `boys::compiled`, contains
the code for several instruction sets and takes the best one when it is called for the first time.

**Take it if**

- you ship one program that has to run on different processors, or
- your program is not written in C++.

**Take the headers otherwise.** They are faster, because the compiler puts them into your loop, and only they let you name
an option for each call.

| | Headers, `boys::boys` | Compiled library, `boys::compiled` |
| --- | --- | --- |
| instruction set | chosen by your compiler options | chosen at run time: AVX-512, AVX2 or baseline; NEON on ARM |
| calls | compiled into your loop | function calls: hand over many x at a time |
| order | a template argument or a number | a number |
| options | one for each call | the defaults of the build |
| accuracy | the [guarantee](accuracy.md) | the same |

## Build it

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
`BOYS_BUILD_COMPILED=ON` first:

```cmake
set(BOYS_BUILD_COMPILED ON)
FetchContent_MakeAvailable(boys)
target_link_libraries(my_program PRIVATE boys::compiled)
```

It uses the default options. With `BOYS_OWN_DEFAULTS` ([Measuring](measuring.md)) you change them when you build it.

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
