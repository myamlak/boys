# Measuring

Everything the library offers can be measured on your machine: how fast, how accurate, and for your own calls. This page
shows how, from the simplest measurement to the most special one.

| Question | Measure with |
| --- | --- |
| Which option is fastest on my processor? | [the option probe](#the-option-probe) |
| Which option is fastest on my GPU? | [the option probe for CUDA](#on-a-gpu) |
| Which option is fastest for the calls that my program really makes? | [a file of its calls](#the-calls-of-your-program) |
| Which option makes my whole loop fastest? | [your own loop](#your-own-loop) |
| How large are the errors on my machine? | [errors](#errors) |
| How good is a method that I wrote? | [your own method](#your-own-method) |
| How does the library compare with others? | [other libraries](#other-libraries) |

## The option probe

`boys_probe` measures every option in every kind of call.

**1. Build it.** It is compiled for the processor of this machine.

```
git clone https://github.com/myamlak/boys.git
cmake -S boys -B build -DCMAKE_BUILD_TYPE=Release -DBOYS_BUILD_TESTS=OFF -DBOYS_BUILD_EXAMPLES=OFF
cmake --build build --parallel --target boys_probe
```

With the generator for Visual Studio add `--config Release` to the last line.

**2. Run it** with nothing else running. It takes half a minute.

```
build/probe/boys_probe
```

**3. Read it.** There is one line for each kind of call and precision:

```
call                    best option                                   ns per x  function table
all-n           double  function table                                    8.95            8.95
fixed-n         float   uniform horner orders                             2.02            2.15
```

- *ns per x* is the time in nanoseconds for one x, with all the orders that the call computes.
- *function table* is the time of the default option in the same call. If the two are equal, the default is the best.
- Another option counts as the best only if it is faster than the function table by more than 5 percent, and by more
  than the times change while measuring.

**4. Use it.** This writes the best options into a file that makes them the defaults of your program:

```
build/probe/boys_probe --write boys_own_defaults.hpp
cmake -S my_program -B my_build -DBOYS_OWN_DEFAULTS=/path/to/boys_own_defaults.hpp
```

Your program does not change. Without CMake, define the macro `BOYS_OWN_DEFAULTS=1` and put the file on the include
path. Do the same for every source file of the program.

### Other things to ask the probe

| You want | Setting |
| --- | --- |
| the times of all options, not just the best | `--all` |
| a table for a spreadsheet | `--csv times.csv` |
| more reliable times | `--seconds 120` |
| only some calls, only one precision | `--calls all-n,single`, `--precision fp64` |
| another limit than 5 percent | `--margin 2` |

`boys_probe --help` lists everything.

## The calls of your program

The best option depends on the orders, on x, on how many x come together, and on what else is in the caches. So measure
what your program does.

**The best way is a file of its calls.** Let your program write one line `order x` for each argument, and an empty line
after each call:

```cpp
std::fprintf(file, "%d %.17g\n", n, x);
```

```
boys_probe --calls-file calls.txt
```

A file without empty lines counts as one call. With `--count 64` it is divided into calls of 64.

**Or describe the calls.** What you do not say stays at the default: orders 0 to 32, x evenly spread between 0 and 60,
and 64 arguments in one call (65536 on a GPU).

| What your program does | Setting |
| --- | --- |
| orders 0 to 4, mostly 2 | `--orders 0:1,1:3,2:6,3:3,4:1` |
| x between 0 and 40, evenly spread | `--x 0-40` |
| many small x: the logarithm of x evenly spread | `--x-log 0.001-40` |
| 256 arguments in one call | `--count 256` |
| 512 KiB of other data between two calls | `--other-data 512` |
| values of one argument together | `--layout argument` |

**Two things are set when the probe is built,** because they change its code:

| | CMake variable |
| --- | --- |
| your program knows the order when it is compiled | `-DBOYS_PROBE_ORDER=4` |
| the compiler options of your program | `-DBOYS_PROBE_FLAGS="-O3;-march=x86-64-v3"`, and for a GPU `-DCMAKE_CUDA_FLAGS="..."` |

If your project adds the library with `add_subdirectory` or `FetchContent`, set `BOYS_BUILD_PROBE=ON` there. The probe
then gets your project's compiler options.

## On a GPU

`boys_probe_cuda` has the same settings and writes into the same file of defaults. Measure on the card that you compute
on:

```
cmake -S boys -B build-cuda -DCMAKE_BUILD_TYPE=Release -DBOYS_BUILD_CUDA=ON -DBOYS_PROBE_ORDER=4 -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-cuda --parallel --target boys_probe_cuda
build-cuda/probe/boys_probe_cuda --write boys_own_defaults.hpp
```

The order known when compiling matters more here than on a processor, so build the probe with the order you use most.

The times are those of complete kernels: their start, reading x, the library, and writing the results.

- For `fixed-n`, `all-n` and `all-n-at-orders` it is the kernel of the library.
- For `single` and `all-orders` it is a kernel of the probe, which calls the library as your own kernel does. With
  `all-orders` it adds up the orders and writes one number.
- `--other-data` works for these two. The time for reading the data is measured alone and subtracted.

## Your own loop

Sometimes only the time of the complete integral counts.
[measure_my_loop.cpp](../examples/measure_my_loop.cpp) runs a loop with every option and sorts the times. Copy it,
replace the function `PotentialOfCharges` by yours, and compile it as you compile your program:

```
c++ -std=c++20 -O3 -march=native -I boys/include measure_my_loop.cpp -o measure_my_loop
./measure_my_loop
```

Your loop needs one change: its option becomes a template parameter, as in `boys::AllN<4, Option>(...)`. The example
gets the options from `boys::ForEachOption` in `boys/every_option.hpp`.

## Errors

The [bounds](accuracy.md) are proved, so there is nothing you have to measure. To see the errors on your machine, let
`boys/accuracy.hpp` compare all kinds of calls with values of 28 digits:

```cpp
#include <boys/accuracy.hpp>

const auto report = boys::accuracy::Of<boys::FunctionTable, double>();
std::printf("%s", report.Text().c_str());
if (report.Worst() > boys::kRelativeBound) return 1;
```

It prints the largest relative error in each range of x, and where it was. `boys::accuracy::Settings` changes the
highest order, the ranges and the number of arguments.

The tests do it for every option. This prints one line for each option, with a column for each range of x:

```
cmake -S boys -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build -R accuracy --verbose
```

On a GPU, build with `-DBOYS_BUILD_CUDA=ON` and run `ctest --test-dir build -R cuda_ --verbose`.

## Your own method

A method that you wrote ([Your own method](your-own-method.md)) can be measured like an option:

- **its speed** beside all options: `-DBOYS_PROBE_METHODS=/path/to/my_method.hpp` when you build the probe,
- **its errors**: `boys::accuracy::Of<MyMethod, double>()`,
- **the errors of any other function**: `boys::accuracy::OfFunction<double>([](int nmax, double x, double* out) { ... })`.

## Other libraries

```
python3 tools/compare_libraries.py --into ../boys-comparison
```

downloads FABO, Libint, libcint and others, and measures the times and errors of all of them in the same loops. It needs
Linux or WSL on x86-64. [Comparing with other libraries](comparing.md) has the details.

## How to get times you can trust

1. **Close other programs,** plug in the laptop, and let it cool down before a long measurement.
2. **Look at the column *change* of `--all`.** It says how far the first and the second half of the measurement are
   apart. Differences between options that are smaller mean nothing. If it is above 5 percent, use `--seconds 120`.
3. **Measure on the machine you compute on,** with the compiler options of your program. The probe prints the
   processor and the instruction set at the top.
4. **Every time is the shortest of many runs,** and the options take turns. So a short disturbance does no harm.
5. **For x ≥ 32 all options do the same.** If most of your x are there, all times are alike, and the default is right.
6. **Your program has other data in the caches.** An option with large tables can win in the probe and lose in the
   program. `--other-data`, or [your own loop](#your-own-loop), shows it.
