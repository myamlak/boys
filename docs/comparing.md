# Comparing with other libraries

How fast and how accurate is this library beside others, on your machine and for your x? One script answers that.
It downloads the others into a folder outside this repository, compiles all of them with the same compiler
options, and measures them in the same loops.

```
python3 tools/compare_libraries.py --into ../boys-comparison
```

It needs Linux or WSL on x86-64, Python 3, git and GCC. The first run takes about ten minutes, most of it for
compiling. Let nothing else run at that time. The result is `report.md` in that folder, with one table for each kind
of call and each range of x, and two files for a spreadsheet, `times.csv` and `errors.csv`.

On a CUDA device, with nvcc on the path:

```
python3 tools/compare_libraries.py --into ../boys-comparison --cuda
```

This writes `report-cuda.md` and so on into the same folder.

## What is compared

| Name in the report | What it is | Highest order |
| --- | --- | --- |
| boys, … | this library: the function table, and the fits with the default settings | 32 |
| FABO | [FABO](https://github.com/LXYan2333/fabo), on the CPU and on CUDA devices | 24 |
| Vikhamar-Sandberg | the method of Vikhamar-Sandberg and Repisky, J. Chem. Phys. 164, 154111 (2026), as written by the authors of FABO | 24, on CUDA 12 |
| Laikov | the method of Laikov, [J. Chem. Phys. 162 (2025)](https://doi.org/10.1063/5.0275063), as written by the authors of FABO | 24 |
| Libint 2, Libint 2 Taylor | the two evaluators of [Libint](https://github.com/evaleev/libint); the first is its default | 32 |
| libcint | the function `gamma_inc_like` of [libcint](https://github.com/sunqm/libcint) | 32 |

The versions are fixed at the top of the script, and the report names them. So two runs, months apart, compare the
same programs. To compare a newer version, change the commit there.

## Choosing what is measured

| You want | Option |
| --- | --- |
| other highest orders | `--orders 0,4,12` |
| other x | `--x 0-20,20-200` |
| other numbers of x in one call | `--count 64` |
| the calls of your own program, in a file as for the [option probe](choosing-an-option.md) | `--calls-file calls.txt` |
| only some libraries | `--libraries fabo,libint2` |
| more reliable times | `--seconds 600`, and `--cpu 2` to stay on one core |
| another compiler, other options | `--cxx g++-14 --cc gcc-14 --flags "-O3 -march=x86-64-v3"` |

`--help` lists them all.

## Adding a library, or your own method

Write a type as in [Your own method](your-own-method.md) that calls the other library, and name its header:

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

If the other library has a call for many x, add it as `AllN`. Otherwise its times for many x are those of a loop over
single ones. A type with another name than `Mine` is given as `--mine other_library.hpp:TheName`. The files in
`tools/compare/` are examples. `libcint.hpp` is the shortest one.

## Reading the report

- **A time is for one x**, with all the orders that the call computes. It is the shortest of many runs, which take
  turns, so that a change of the clock speed meets all methods. The report says by how much the two halves of the
  measurement differ. Differences below that mean nothing.
- **Look at the call that you make.** A method can be the fastest for many x at once and slow for a single one, or
  the other way round.
- **Look at the errors beside the times.** This library promises a small *relative* error for every order. Some of
  the others promise a small *absolute* error, which is less work, and lose digits where F_n(x) is small: at high
  orders and large x. Whether you need them depends on your integrals. The report shows both errors.
- **All methods are compiled into the loop** where their authors allow it. The orders are known when compiling,
  except in the tables for `--calls-file`.
- **The times are not those of your program.** There, the integrals around the Boys function also need the caches.
  For the choice of an option within this library, the probe can imitate that (`--other-data`).
