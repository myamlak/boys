# Comparison with other libraries

The script `tools/compare_libraries.py` compares the speed and the accuracy of this library with others on the local machine.
It downloads them into a folder outside this repository, compiles all of them with the same compiler
options, and measures them in the same loops.

```
python3 tools/compare_libraries.py --into ../boys-comparison
```

It needs Linux or WSL on x86-64, Python 3, git and GCC. The first run takes about ten minutes, most of it for
compiling, which needs up to 2.5 GB of memory for each file (`--jobs 2` compiles two at a time). No other program should run
during the measurement. The result is `report.md` in that folder, with one table for each kind
of call and each range of x, and two files for a spreadsheet, `times.csv` and `errors.csv`.

On a CUDA device:

```
python3 tools/compare_libraries.py --into ../boys-comparison --cuda --nvcc /usr/local/cuda/bin/nvcc
```

This writes `report-cuda.md` and so on into the same folder.

## Libraries and methods

| Name in the report | What it is | Highest order |
| --- | --- | --- |
| boys, … | this library: the function table, and the fits with the default settings | 32 |
| FABO | [FABO](https://github.com/LXYan2333/fabo), on the CPU and on CUDA devices | 24 |
| Vikhamar-Sandberg | the method of Vikhamar-Sandberg and Repisky, J. Chem. Phys. 164, 154111 (2026), as written by the authors of FABO | 24 on the CPU, 12 on CUDA |
| Laikov | the method of Laikov, [J. Chem. Phys. 162 (2025)](https://doi.org/10.1063/5.0275063), as written by the authors of FABO | 24 |
| Libint 2, Libint 2 Taylor | the two evaluators of [Libint](https://github.com/evaleev/libint); the first is its default | 32 |
| libcint | the function `gamma_inc_like` of [libcint](https://github.com/sunqm/libcint) | 32 |

The versions are fixed at the top of the script, and the report names them. So two runs, months apart, compare the
same programs. To compare a newer version, change the commit there.

## Settings

| Setting | Option |
| --- | --- |
| other highest orders | `--orders 0,4,12` |
| other x | `--x 0-20,20-200` |
| only some libraries | `--libraries fabo,libint2` |
| more reliable times | `--seconds 600`, and `--cpu 2` to stay on one core |
| CPU: other numbers of x in one call | `--count 64` |
| CPU: the calls of your own program | `--calls-file calls.txt` |
| CPU: another compiler, other options | `--cxx g++-14 --cc gcc-14 --flags "-O3 -march=x86-64-v3 -maes -mpclmul"` |
| CUDA: another compiler, other options | `--nvcc /path/to/nvcc --cuda-flags=-arch=sm_90` |

The file of calls is the one of the [option probe](measuring.md#calls-of-an-application) with an order on every line: `order x`, and
an empty line after each call. Each call has one order here. FABO needs the instructions of `-maes -mpclmul`
on the CPU, which `-march=native` includes.

`--help` lists them all.

## Adding a library or a method

Write a type as in [User-defined methods](your-own-method.md) that calls the other library, and name its header:

```cpp
// other_library.hpp, after the lines that include boys/own_method.hpp and the header of the other library
struct Mine {
    static constexpr const char* kName = "other library";

    static void AllOrders(int nmax, double x, double* out) noexcept {
        other_library_boys(out, x, nmax);
    }
};
```

```
python3 tools/compare_libraries.py --into ../boys-comparison --mine other_library.hpp \
    --flags "-O3 -march=native -I/opt/other/include" --link "-L/opt/other/lib -lother"
```

If the other library has a call for many x, add it as `AllN`, and calls for one order as `Single` and `FixedN`. What is
missing is made from `AllOrders`, with a loop over the x, and the report marks those times with a star. If it ends
below order 32, say so with `static constexpr int kHighestOrder = 24;`, and it is left out above. With `--cuda` the
type needs `DeviceAllOrders`, and `DeviceValues` for its tables ([User-defined methods](your-own-method.md)).

A type with another name than `Mine` is given as `--mine other_library.hpp:TheName`. The files in
`tools/compare/` are examples. `libcint.hpp` is the shortest one.

## Interpreting the report

- **A time is for one x**, with all the orders that the call computes. It is the shortest of many runs, which take
  turns, so that a change of the clock speed meets all methods. The report says by how much two
  separate sets of these runs differ. Differences below that mean nothing.
- **Compare the calls that the application makes.** A method can be the fastest for many x at once and slow for a single one, or
  the other way round.
- **Compare errors together with times.** This library promises a small *relative* error for every order. Some of
  the others promise a small *absolute* error, which is less work, and lose digits where F_n(x) is small: at high
  orders and large x. Whether you need them depends on your integrals. The report shows both errors.
- **All methods are compiled into the loop** where their authors allow it. The orders are known when compiling,
  except in the tables for `--calls-file`.
- **The times are not those of your program.** There, the integrals around the Boys function also need the caches.
  For the choice of an option within this library, the probe can imitate that (`--other-data`).
