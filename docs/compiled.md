# Compiled library

The headers are compiled for the processor that you name to the compiler. The compiled library, `boys::compiled`, contains
the code for several instruction sets and selects the best one at the first call.

**It is intended for**

- binaries that have to run on different processors, and
- programs in languages other than C++.

**In all other cases use the headers.** They are faster because the compiler inlines them into the calling loop, and they
allow a separate option for each call.

| | Headers, `boys::boys` | Compiled library, `boys::compiled` |
| --- | --- | --- |
| instruction set | chosen by your compiler options | chosen at run time on x86-64: AVX-512, AVX2 or baseline. On 64-bit ARM one NEON build |
| calls | compiled into your loop | function calls: pass arrays of arguments |
| order | a template argument or a number | a number |
| options | one for each call | the defaults of the build |
| accuracy | the [guarantee](accuracy.md) | the same |

## Building

```
cmake -S boys -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target boys_compiled
```

Add `-DBUILD_SHARED_LIBS=ON` for a shared library (`.so`, `.dll`), as Python needs it. With the Visual Studio generator
add `--config Release` to `cmake --build`.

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
