# Comparison with other libraries

The script `tools/compare_libraries.py` compares the speed and the accuracy of this library with others on the local machine.
It downloads them into a folder outside this repository, compiles all of them with the same compiler
options, and measures them in the same loops.

```
python3 tools/compare_libraries.py --into ../boys-comparison
```

This script is written for Linux or WSL on x86-64, unlike the library itself, and needs Python 3, git and GCC. The first run takes about ten minutes, most of it for
compiling, which needs up to 2.5 GB of memory for each file (`--jobs 2` compiles two at a time). No other program should run
during the measurement. The result is `report.md` in that folder, with one table for each kind
of call and each range of x, and files for a spreadsheet: `times.csv`, `errors.csv` and, on the CPU, `integrals.csv`.

The first tables of the report are for the calls of a real calculation: the electron repulsion integrals of a water dimer in the
basis set cc-pV5Z, with their orders and arguments in the proportions in which they occur ([Calls of a
molecule](measuring.md#calls-of-a-molecule)). They are measured twice, quartet by quartet, as a program does that computes one
integral after the other, and with 64 arguments of the same order together. On a CUDA device, the arguments of one order
are computed together, and the line *all calls* adds up the orders in their proportions.

On a CUDA device:

```
python3 tools/compare_libraries.py --into ../boys-comparison --cuda --nvcc /usr/local/cuda/bin/nvcc
```

This writes `report-cuda.md` and so on into the same folder. On a CUDA device the errors are reported for the ranges
of x, not for the calls of a molecule.

## Libraries and methods

| Name in the report | What it is | Highest order |
| --- | --- | --- |
| boys, … | this library: the function table, and the fits with the default settings | 32 |
| FABO | [FABO](https://github.com/LXYan2333/fabo) ([Yan, Wu, Su, 2026](https://arxiv.org/abs/2611.32943)), on the CPU and on CUDA devices | 24 |
| Vikhamar-Sandberg | the method of Vikhamar-Sandberg and Repisky, [J. Chem. Phys. 164, 154111 (2026)](https://doi.org/10.1063/5.0316073), as written by the authors of FABO | 24 on the CPU, 12 on CUDA |
| Laikov | the method of Laikov, [J. Chem. Phys. 163, 024104 (2025)](https://doi.org/10.1063/5.0275063), as written by the authors of FABO | 24 |
| Libint 2, Libint 2 Taylor | the two evaluators of [Libint](https://github.com/evaleev/libint); the first is its default | 32 |
| libcint | the function `gamma_inc_like` of [libcint](https://github.com/sunqm/libcint) ([Sun, 2015](https://doi.org/10.1002/jcc.23981)) | 32 |
| LibintX | the Chebyshev interpolation of [LibintX](https://github.com/ValeevGroup/LibintX) ([Asadchev, Valeev, 2024](https://doi.org/10.1063/5.0217001)), on the CPU | 32 |

The versions are fixed at the top of the script, and the report names them. So two runs, months apart, compare the
same programs. To compare a newer version, change the commit there. [References](references.md) has the full titles.

## Licenses

None of the other libraries is part of this repository or of its release files. `tools/compare_libraries.py` fetches
each pinned source into the `--into` folder and builds it only there. The files in `tools/compare/` are this
repository's own adapters and contain no code from the other libraries.

| Library | License |
| --- | --- |
| FABO | MPL-2.0 or LGPL-3.0-only |
| Highway | Apache-2.0 or BSD-3-Clause |
| Libint 2 | LGPL-3.0 for the library and GPL-3.0 for its compiler |
| libcint | Apache-2.0 |
| LibintX | LGPL-3.0 |
| Eigen | MPL-2.0, with some files under other free licenses |

The Vikhamar-Sandberg and Laikov versions come from FABO's repository and carry FABO's license. If a built comparison
program that includes an LGPL library is shared, the LGPL applies to that program: its source and the terms for
replacing or relinking the library must be available. This repository distributes neither such a program nor the other
libraries. The license files of the downloaded sources have the full terms.

## Settings

| Setting | Option |
| --- | --- |
| other highest orders | `--orders 0,4,12` |
| other x | `--x 0-20,20-200` |
| only some libraries | `--libraries fabo,libint2` |
| more reliable times | `--seconds 600`, and `--cpu 2` to stay on one core |
| CPU: other numbers of x in one call | `--count 64` |
| the calls of your own program or molecule instead of the water dimer | `--calls-file calls.txt`, on the CPU also several times for several files |
| CPU: another compiler, other options | `--cxx g++-14 --cc gcc-14 --flags "-O3 -march=x86-64-v3 -maes -mpclmul"` |
| CUDA: another compiler, other options | `--nvcc /path/to/nvcc --cuda-flags=-arch=sm_90` |

The file of calls is the one of the [option probe](measuring.md#calls-of-an-application) with an order on every line: `order x`, and
an empty line after each call. Each call has one order here. `tools/molecule_calls.py` writes such a file for any molecule and basis set. FABO needs the instructions of `-maes -mpclmul`
on the CPU, which `-march=native` includes on processors that have them.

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
  orders and large x. The report shows both errors, and the errors in integrals of L derivatives, where a loss of digits has
  its effect ([Accuracy of integrals](accuracy.md#accuracy-of-integrals)).
- **LibintX** has one table for the orders 0 to 8 and one for all orders, and the calls of a file use the second one. The
  comparison on a CUDA device does not include it.
- **libcint** computes order 1 with a division by x, so its error has no limit as x goes to 0. The calls of a molecule contain
  x of about 1e-30, which come from rounding. libcint itself treats small x separately before it calls this function.
- **All methods are compiled into the loop** where their authors allow it. The orders are known when compiling,
  except in the tables for the calls of a molecule or a program on the CPU.
- **The times are not those of your program.** There, the integrals around the Boys function also need the caches.
  For the choice of an option within this library, the probe can imitate that (`--other-data`).
