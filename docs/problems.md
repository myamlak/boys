# Troubleshooting

**"include the coefficients of this option: its header in boys/fit_tables/, or boys/all_options.hpp"**
You name an option other than the function table. Include the header with its numbers, for example
`boys/fit_tables/fp64_narrow_powers.hpp`. The name says precision, partition, and `powers` (Horner), `chebyshev`
(split Clenshaw) or `quotient` (rational). The same message comes if a file of defaults is included without CMake and
lacks a header.

**"include the tables of this option: its header in boys/device_tables/, or boys/all_options.hpp"**
The option has `Grid::kFine` or `LargeArguments::kTable`. [Options](choosing-an-option.md#settings-of-the-function-table-on-a-gpu)
says which header it needs.

**"name boys::Default, a boys::Option, or a type with a function AllOrders(int, T, T*) for this precision"**
The template argument is neither an option nor [your own method](your-own-method.md) for this
precision. A method that has only `AllOrders(int, double, double*)` cannot compute in `float`.

**"the order is from 0 to kMaxOrder"**
Orders above 32 are not supported.

**No matching function for `AllOrders<4>(x, f)`**
`f` has to be an array or a pointer of `double` or `float`. An `x` that is an integer is fine there, but `Single<4>(1)`
is not: write `Single<4>(1.0)`.

**No matching function for `AllN<4>(x, out, count)`**
`AllN` needs a layout: `boys::ByOrder{}` or `boys::ByArgument{}` ([Functions](calls.md#layouts)).

**`boys_own_defaults.hpp`: no such file**
`BOYS_OWN_DEFAULTS` is defined, but the folder of the file is not on the include path. With CMake give the path of the
file: `-DBOYS_OWN_DEFAULTS=/path/to/boys_own_defaults.hpp`.

**The program stops with "illegal instruction"**
It was compiled for a processor with more instructions than this one has. Compile with a lower setting, or use the
[compiled library](compiled.md), which chooses at run time on x86-64.

**An assertion fails in a debug build**
An order is not from 0 to 32, or an x is negative or not a number. A small negative x usually comes from rounding in
R². Set it to 0. These assertions are in `Single`, `AllOrders` and the per-argument loops. The vectorised calls
`FixedN` and `AllN` with `ByOrder` do not assert. `boys/checked.hpp` returns a status in every case.

**CUDA: undefined `requires`, `consteval` or `std::same_as`**
Compile the `.cu` files as C++20: `-std=c++20`, or `CMAKE_CUDA_STANDARD 20`, and pass `--expt-relaxed-constexpr` to nvcc.
You need CUDA 12 or newer.

**CUDA with Visual Studio: errors in macros**
Add `-Xcompiler=/Zc:preprocessor`.

**CUDA: "boys: no device memory for the tables"**
The tables take up to 1.6 MB in double precision: about 1 MB for the option and half a megabyte for the function table,
which every option needs for large x. The device is full.

**The probe says that the times change while measuring**
Something else runs on the machine, or the processor changes its clock. Close other programs, plug in the laptop, and use
`--seconds 120`.

**Results differ in the last digit between machines**
This is expected. See [Accuracy](accuracy.md).

**The program is slower than expected**
See the [performance guide](speed.md).

For other problems open an [issue](https://github.com/myamlak/boys/issues) with the compiler, its options and
the smallest program that shows it.
