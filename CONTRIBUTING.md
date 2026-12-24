# Working on boys

## Build and test

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

With the Visual Studio generator add `--config Release` to the second line and `-C Release` to the third.
Tests for instructions that your processor does not have are listed as skipped. On a machine with a CUDA
device configure with `-DBOYS_BUILD_CUDA=ON`; CI has none, so **run the tests on a device before a
release** and whenever `boys/device.hpp`, `boys/fits.hpp` or a table changes.

## Rules

1. **The guarantee holds for every option.** `boys::kRelativeBound` and `kRelativeBoundF32` state it,
   `tests/accuracy.cpp` measures it, and `tools/function_table.py --check` and `tools/fit_bounds.py`
   prove it. A change of the arithmetic needs the matching change in the proof.
2. **The tables are generated.** Change `tools/fits.py` or `tools/function_table.py` and run it with
   `--write`. CI runs both with `--check`. They need the packages in `tools/requirements.txt`.
3. **No cost for the caller.** What is known when compiling stays a template argument, and code in the
   path of a call is `BOYS_FORCE_INLINE`. No CPU call allocates, throws or
   keeps state. The host side of `boys/cuda.hpp` does: it owns device memory and throws on an error.
4. **Instruction sets live in `boys/vector.hpp`.** No other header names an intrinsic. `src/processor.hpp` asks
   the processor what it has.
5. **Everything compiled differently for an instruction set is inside `inline namespace BOYS_ISA`.** Two
   parts of one program can then be compiled for different processors.
6. **Every pull request raises the version** in `include/boys/version.hpp`, `CITATION.bib` and
   `CHANGELOG.md`. CI checks it.
7. Formatting is `clang-format` 18.1.3 with the file in the repository.

## Where things are

| | |
| --- | --- |
| `include/boys/boys.hpp` | the calls for the CPU |
| `include/boys/options.hpp` | the options and the guarantee |
| `include/boys/function_table.hpp` | the arithmetic of the function table |
| `include/boys/fits.hpp` | the arithmetic of the fitted options |
| `include/boys/vector.hpp` | registers of every instruction set under one set of names |
| `include/boys/device.hpp`, `cuda.hpp` | the calls in a kernel; tables on a device and array calls |
| `include/boys/own_method.hpp`, `accuracy.hpp`, `reference.hpp` | methods of a user's own, and measuring errors |
| `docs/` | short pages that answer one question each; the README leads to them |
| `src/` | the compiled library and the C interface |
| `probe/` | the option probe, for the CPU and for CUDA devices |
| `tools/` | what writes the tables and proves the bounds; `compare_libraries.py` and `compare/`, the comparison with other libraries |

## Checks on GitHub

`.github/required-checks.txt` lists the checks that a pull request needs. GitHub does not read that file:
when it changes, set the same names under Settings, Branches, main, "Require status checks".
