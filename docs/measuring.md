# Measuring

This page describes how to measure the speed and the errors of the library on a given machine, for standard calls and for
those of an application.

| Quantity | Method |
| --- | --- |
| Fastest option on a processor | [option probe](#the-option-probe) |
| Fastest option on a GPU | [option probe for CUDA](#on-a-gpu) |
| Fastest option for the calls of an application | [recorded or described calls](#calls-of-an-application) |
| Fastest option for the integrals of a molecule | [calls of a molecule](#calls-of-a-molecule) |
| Effect of the options on a complete loop | [measuring a loop](#a-complete-loop) |
| Errors on the local machine, also in integrals | [error measurement](#errors) |
| Speed and errors of a user-defined method | [user-defined methods](#user-defined-methods) |

## The option probe

`boys_probe` measures every option in every kind of call.

**1. Build.** The probe is compiled for the processor of this machine.

```
git clone https://github.com/myamlak/boys.git
cmake -S boys -B build -DCMAKE_BUILD_TYPE=Release -DBOYS_BUILD_TESTS=OFF -DBOYS_BUILD_EXAMPLES=OFF
cmake --build build --parallel --target boys_probe
```

With the generator for Visual Studio add `--config Release` to the `cmake --build` line and use
`build/probe/Release/boys_probe.exe` wherever `build/probe/boys_probe` appears below.

**2. Run.** It takes half a minute. No other program should run at the same time.

```
build/probe/boys_probe
```

**3. Interpret the output.** There is one line for each kind of call and precision:

```
call                    best option                                   ns per x  function table
all-n           double  function table                                    8.95            8.95
fixed-n         float   uniform horner orders                             2.02            2.15
```

- *ns per x* is the time in nanoseconds for one x, with all the orders that the call computes.
- *function table* is the time of the default option in the same call. If the two are equal, the default is the best.
- Another option counts as the best only if it is faster than the function table by more than 5 percent, and by more
  than the times change while measuring.

**4. Apply the result.** This writes the best options into a file that makes them the defaults of your program:

```
build/probe/boys_probe --write boys_own_defaults.hpp
cmake -S my_program -B my_build -DBOYS_OWN_DEFAULTS=/path/to/boys_own_defaults.hpp
```

Your program does not change. Without CMake, define the macro `BOYS_OWN_DEFAULTS=1` and put the file on the include
path. Do the same for every source file of the program.

### Settings of the probe

| Effect | Setting |
| --- | --- |
| times of all options, not only the best | `--all` |
| a table for a spreadsheet | `--csv times.csv` |
| more reliable times | `--seconds 120` |
| only some calls, only one precision | `--calls all-n,single`, `--precision fp64` |
| another limit than 5 percent | `--margin 2` |

`boys_probe --help` lists everything.

## Calls of an application

The best option depends on the orders, on x, on how many x come together, and on what else is in the caches. The measurement
should therefore reproduce the calls of the application.

**Recorded calls** are the most accurate way. Let the program write one line `order x` for each argument, and an empty line
after each call:

```cpp
std::fprintf(file, "%d %.17g\n", n, x);
```

```
boys_probe --calls-file calls.txt
```

A file without empty lines counts as one call. With `--count 64` it is divided into calls of 64.

**Described calls.** Settings that are not given keep their defaults: orders 0 to 32, x evenly spread between 0 and 60,
and 64 arguments in one call (65536 on a GPU).

| Property of the calls | Setting |
| --- | --- |
| orders 0 to 4, mostly 2 | `--orders 0:1,1:3,2:6,3:3,4:1` |
| x between 0 and 40, evenly spread | `--x 0-40` |
| many small x: the logarithm of x evenly spread | `--x-log 0.001-40` |
| 256 arguments in one call | `--count 256` |
| 512 KiB of other data between two calls | `--other-data 512` |
| values of one argument together | `--layout argument` |

**Two settings are made when the probe is built,** because they change its code:

| | CMake variable |
| --- | --- |
| the order is known at compile time | `-DBOYS_PROBE_ORDER=4` |
| the compiler options of the application | `-DBOYS_PROBE_FLAGS="-O3;-march=x86-64-v3"`, and for a GPU `-DCMAKE_CUDA_FLAGS="..."` |

If your project adds the library with `add_subdirectory` or `FetchContent`, set `BOYS_BUILD_PROBE=ON` there. The probe
inherits the CMake-wide compiler options of your project. For flags on one target, set `BOYS_PROBE_FLAGS`.

### Calls of a molecule

`tools/molecule_calls.py` writes the calls of a real calculation without an integral program:

```
python3 tools/molecule_calls.py --write calls.txt
boys_probe --calls-file calls.txt
```

It needs Python 3 and nothing else, and takes a second. The script picks shell quartets of a molecule at random, computes the order
n and the argument x for all combinations of their primitive functions, and leaves out those with a negligible
contribution. The orders and arguments then have the proportions of the calculation of the electron repulsion integrals.
It prints them, here for a water dimer in the basis set cc-pV5Z ([Dunning, 1989](https://doi.org/10.1063/1.456153)), the default:

```
order       0     1     2     3     4     5     6     7     8     9    10    11    12  ...
%         4.3   7.9  11.8  15.1  14.6  13.4  11.1   8.4   5.7   3.6   2.1   1.1   0.5  ...
x from       0  0.001      1     12     32    106   1000
%          4.4   13.1   31.5   15.7   19.4   13.6    2.4
```

| Effect | Setting |
| --- | --- |
| your molecule | `--molecule my.xyz` |
| your basis set, in the format of Gaussian from [basissetexchange.org](https://www.basissetexchange.org) | `--basis my_basis.gbs` |
| calls with 64 arguments of one order, as in a program that collects the quartets of one kind | `--together 64` |
| more arguments (default 100000) | `--count 500000` |

The quartets are chosen at random, always in the same way. Another choice would change the percentages by a few points,
above all those of order 0, because some quartets have thousands of arguments. A larger `--count` reduces this.

A small basis set asks for other calls: low orders, and many arguments in one quartet. Benzene with cc-pVDZ is an example:

```
python3 tools/molecule_calls.py --write calls.txt --molecule tools/molecules/benzene.xyz --basis tools/molecules/cc-pvdz.gbs
```

Without `--together` a call has the arguments of one shell quartet. In a large basis set most shells have a single primitive
function, so most calls have a single argument. For such short calls, `AllOrders` in a loop is faster than `AllN`.

## On a GPU

`boys_probe_cuda` has the same settings and writes into the same file of defaults. Measure on the card that you compute
on:

```
cmake -S boys -B build-cuda -DCMAKE_BUILD_TYPE=Release -DBOYS_BUILD_CUDA=ON -DBOYS_PROBE_ORDER=4 -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-cuda --parallel --target boys_probe_cuda
build-cuda/probe/boys_probe_cuda --write boys_own_defaults.hpp
```

The order known when compiling matters more here than on a processor, so build the probe with the order you use most.

The function table has [two settings](choosing-an-option.md#settings-of-the-function-table-on-a-gpu) for a GPU, and which one is
fastest depends on how the calls mix small and large x. So give the probe the calls of your program with `--calls-file`,
in the sequence in which the threads get them. It also depends on the cache: name the amount of other data that your kernel
reads with `--other-data`.

The times are those of complete kernels: their start, reading x, the library, and writing the results.

- For `fixed-n`, `all-n` and `all-n-at-orders` it is the kernel of the library.
- For `single` and `all-orders` it is a kernel of the probe, which calls the library as your own kernel does. With
  `all-orders` it adds up the orders and writes one number.
- `--other-data` works for these two. The extra time that reading the data adds is measured with empty kernels and
  subtracted. A device can compute while it waits for data, so these times can be too short. Use them to compare options with
  each other, and not with times without other data.

## A complete loop

The deciding quantity can be the time of a complete integral loop.
[measure_my_loop.cpp](../examples/measure_my_loop.cpp) runs a loop with every option and sorts the times. Copy it,
replace the function `PotentialOfCharges` by yours, and compile it as you compile your program:

```
c++ -std=c++20 -O3 -march=native -I boys/include measure_my_loop.cpp -o measure_my_loop
./measure_my_loop
```

Your loop needs one change: its option becomes a template parameter, as in `boys::AllN<4, Option>(...)`. The example
gets the options from `boys::ForEachOption` in `boys/every_option.hpp`.

## Errors

The [bounds](accuracy.md) are proved, so a measurement is not required. `boys/accuracy.hpp` determines the errors on the
local machine by comparing all kinds of calls with values of 28 digits:

```cpp
#include <boys/accuracy.hpp>

const auto report = boys::accuracy::Of<boys::FunctionTable, double>();
std::printf("%s", report.Text().c_str());
if (report.Worst() > boys::kRelativeBound) return 1;
```

It prints the largest relative error in each range of x, and where it was. `boys::accuracy::Settings` changes the
highest order, the ranges and the number of arguments.

`boys::accuracy::OfIntegrals<boys::FunctionTable, double>()` measures what these errors do in integrals, where they can be
amplified: [Accuracy of integrals](accuracy.md#accuracy-of-integrals).

The tests do both for every option. This prints one line for each option, with a column for each range of x and one
for the errors of integrals relative to rounding:

```
cmake -S boys -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build -R accuracy --verbose
```

On a GPU, build with `-DBOYS_BUILD_CUDA=ON` and run `ctest --test-dir build -R cuda_ --verbose`. With the Visual Studio
generator, add `-C Release` to `ctest` and `--config Release` to `cmake --build`.

## User-defined methods

A user-defined method ([User-defined methods](your-own-method.md)) can be measured like an option:

- **its speed** beside all options: `-DBOYS_PROBE_METHODS=/path/to/my_method.hpp` when you build the probe,
- **its errors**: `boys::accuracy::Of<MyMethod, double>()`,
- **its errors in integrals**: `boys::accuracy::OfIntegrals<MyMethod, double>()`,
- **the errors of any other function**: `boys::accuracy::OfFunction<double>([](int nmax, double x, double* out) { ... })`,
  and `OfIntegralsWith` for those in integrals.

## Reliable timings

1. **Close other programs,** plug in the laptop, and let it cool down before a long measurement.
2. **Look at the column *change* of `--all`.** It says how far the first and the second half of the measurement are
   apart. Differences between options that are smaller mean nothing. If it is above 5 percent, use `--seconds 120`.
3. **Measure on the machine you compute on,** with the compiler options of your program. The probe prints the
   processor and the instruction set at the top.
4. **Every time is the shortest of many runs,** and the options take turns. So a short disturbance does no harm.
5. **For x ≥ 32 the default options do the same.** `MostDigits` is the exception. If most of your x are there, the
   default times are alike, and the default is right.
6. **Your program has other data in the caches.** An option with large tables can win in the probe and lose in the
   program. `--other-data`, or [your own loop](#a-complete-loop), shows it.
