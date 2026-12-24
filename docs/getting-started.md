# Getting started

## 1. Get the headers

The library is the folder `include/boys`. Any of these ways is fine.

**Copy it** into your project and add the folder above it to the include path. Nothing has to be built.

**Fetch it with CMake:**

```cmake
include(FetchContent)
FetchContent_Declare(boys GIT_REPOSITORY https://github.com/myamlak/boys.git GIT_SHALLOW ON GIT_TAG v6.0.0)
FetchContent_MakeAvailable(boys)
target_link_libraries(my_program PRIVATE boys::boys)
```

**Install it** once and find it from every project:

```
cmake -S boys -B build -DCMAKE_INSTALL_PREFIX=/where/you/like -DBOYS_BUILD_TESTS=OFF -DBOYS_BUILD_PROBE=OFF
cmake --build build
cmake --install build
```

```cmake
find_package(boys 6 REQUIRED)
target_link_libraries(my_program PRIVATE boys::boys)
```

Tell your project where it is: `cmake -S . -B build -DCMAKE_PREFIX_PATH=/where/you/like`.

## 2. Tell the compiler what your processor can do

| | for the machine you compile on | for any machine from about 2015 on |
| --- | --- | --- |
| GCC, Clang | `-O3 -march=native` | `-O3 -march=x86-64-v3` |
| Visual Studio | `/O2 /arch:AVX2` or `/arch:AVX512` | `/O2 /arch:AVX2` |
| ARM | `-O3 -mcpu=native` | nothing: every 64-bit ARM processor has NEON |

The library works without these options, only slower. The accuracy is the same.

**Do you ship one program to many different machines?** Then link [the compiled library](compiled.md) instead. It
contains the code for several instruction sets and chooses at run time.

## 3. Compute

```cpp
#include <boys/boys.hpp>
#include <cstdio>

int main() {
    const double x[3] = {0.0, 2.5, 60.0};
    double out[3 * 3];
    boys::AllN<2>(x, out, 3, boys::ByOrder{});   // out[n * 3 + i] = F_n(x[i])

    for (int i = 0; i < 3; ++i)
    {
        std::printf("x = %4.1f  F_0 = %.15f  F_1 = %.15f  F_2 = %.15f\n",
                    x[i], out[i], out[3 + i], out[6 + i]);
    }
}
```

## Where to go from here

- [Which call fits](calls.md), and how the results lie in memory
- [Integrals, recipe by recipe](integrals.md)
- [Measuring](measuring.md), when speed matters
- [Everything at a glance](overview.md): all headers, settings and limits
