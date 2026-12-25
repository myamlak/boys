# Getting started

## Installation

The library consists of the headers in `include/boys`. There are four ways to use it.

**As a copy.** Copy the directory into the project and add its parent directory to the include path. Nothing has to be
built.

**With CMake's FetchContent:**

```cmake
include(FetchContent)
FetchContent_Declare(boys GIT_REPOSITORY https://github.com/myamlak/boys.git GIT_SHALLOW ON GIT_TAG v6.0.1)
FetchContent_MakeAvailable(boys)
target_link_libraries(my_program PRIVATE boys::boys)
```

**As a git submodule:**

```
git submodule add https://github.com/myamlak/boys.git external/boys
git -C external/boys checkout v6.0.1
```

```cmake
add_subdirectory(external/boys)
target_link_libraries(my_program PRIVATE boys::boys)
```

Commit the submodule. Others get it with `git clone --recurse-submodules`, or with `git submodule update --init` in an
existing clone. To change the version, check out another tag in `external/boys` and commit the change.

A project that includes the library in this way gets the headers only. Tests, examples and the option probe are not built
([CMake variables](overview.md#cmake-variables)).

**Installed**, for use by several projects:

```
cmake -S boys -B build -DCMAKE_INSTALL_PREFIX=/path/to/prefix -DBOYS_BUILD_TESTS=OFF -DBOYS_BUILD_PROBE=OFF -DBOYS_BUILD_EXAMPLES=OFF -DBOYS_BUILD_COMPILED=OFF
cmake --build build
cmake --install build
```

```cmake
find_package(boys 6 REQUIRED)
target_link_libraries(my_program PRIVATE boys::boys)
```

The project finds it with `cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/prefix`.

With the Visual Studio generator, add `--config Release` to `cmake --build` and `-C Release` to `ctest`. The programs are
in a `Release` subfolder.

## Compiler options

The library runs on x86-64 and on 64-bit ARM, and as plain C++ on other processors ([Supported
platforms](../README.md#supported-platforms)).

| Processor | Compiler | For the local machine | For a binary that others run |
| --- | --- | --- | --- |
| x86-64 (Intel, AMD) | GCC, Clang | `-std=c++20 -O3 -march=native` | `-std=c++20 -O3 -march=x86-64-v3` (most processors since about 2015) |
| | Visual C++ | `/std:c++20 /O2 /arch:AVX2` or `/arch:AVX512` | `/std:c++20 /O2 /arch:AVX2` |
| 64-bit ARM | GCC, Clang | `-std=c++20 -O3 -mcpu=native` | `-std=c++20 -O3`: every 64-bit ARM processor has NEON |
| | Visual C++ | `/std:c++20 /O2` | `/std:c++20 /O2` |

On x86-64 the library is slower without the second option, but equally accurate. On ARM it is always vectorized.

Programs distributed as one binary for different x86-64 processors can use the [compiled library](compiled.md), which
contains code for several instruction sets and selects one at run time. On 64-bit ARM it builds one NEON set.

## A first program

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

## Further reading

- [Functions](calls.md): interface and array layouts
- [Molecular integrals](integrals.md)
- [Measuring](measuring.md): benchmarks and the selection of options
- [Headers and settings](overview.md), and the [API reference](https://myamlak.github.io/boys/namespaceboys.html)
