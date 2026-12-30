# Contributing

Bug reports, measurements from other machines, corrections of the documentation and new options are all welcome. For a
question or an idea open an [issue](https://github.com/myamlak/boys/issues).

You do not need to be a collaborator to contribute: open an issue or a pull request from a branch in your fork. The
maintainer is the only merger, and every pull request needs the maintainer's approval and all required checks.

- [Build and test](#build-and-test)
- [Pull requests](#pull-requests)
- [Structure of the repository](#structure-of-the-repository)
- [Extending the library](#extending-the-library)
- [Rules](#rules)
- [License, conduct and security](#license-conduct-and-security)
- [Releases](#releases)

## Build and test

You need CMake 3.25 and GCC 12, Clang 16 or Visual Studio 2022, or newer.

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

With the generator for Visual Studio add `--config Release` to the second line and `-C Release` to the third. Tests for
instructions that your processor does not have are listed as skipped.

The complete build compiles every option for every instruction set and takes some minutes. **While you work, build one
test.** These two find most mistakes:

```
cmake --build build --target calls_avx2_0 accuracy_avx2_0
ctest --test-dir build -R "calls_avx2_0|accuracy_avx2_0" --output-on-failure
```

| Test | What it checks |
| --- | --- |
| `accuracy_<set>_<0..2>` | the errors of every option in every call: 0 the function table and Horner, 1 Clenshaw, 2 rational |
| `calls_<set>_<0, 1>` | every call with every layout, stride and number of arguments |
| `device_<0..2>`, `device_avx512_<0..2>` | the arithmetic for CUDA, compiled for the processor |
| `cuda_<0..2>` | the same on a CUDA device, with `-DBOYS_BUILD_CUDA=ON` |
| `own_method`, `own_defaults` | user-defined methods, and a file of defaults |
| `reference` | the 28 digits that the other tests compare with, against values from Arb |
| `fast_math`, `windows_macros` | reordered arithmetic, and the macros of `<windows.h>` |
| `compiled`, `probe_*`, `example_*` | the compiled library, the option probe and the examples |

`<set>` is `baseline`, `avx2` or `avx512`.

## Pull requests

Open a pull request from a branch in your fork. GitHub waits for the maintainer's approval before running workflows for a
first-time contributor; later pull requests run automatically. Keep one logical change per pull request, and state what
changed and why.

1. The tests pass. On GitHub they run on every platform but a GPU. So if `boys/device.hpp`, `boys/function_table.hpp`,
   `boys/fits.hpp`, `boys/cuda.hpp` or a table changed, run `cuda_0` to `cuda_2` on a device and say so in the request.
2. The code is formatted, the documentation is right, and the version is raised. These are quick:

   ```
   python3 -m pip install clang-format==18.1.3 -r tools/requirements.txt
   git ls-files '*.hpp' '*.h' '*.cpp' '*.cu' '*.c' | xargs clang-format -i
   python3 tools/check_documentation.py            # the code in the documentation runs, and the links work
   python3 tools/check_version.py origin/main      # version.hpp, CITATION.bib and CHANGELOG.md
   ```

3. If the arithmetic or a table changed, the proofs still hold. These take some minutes:

   ```
   python3 tools/function_table.py --check
   python3 tools/device_tables.py --check
   python3 tools/fits.py --check
   python3 tools/published_bounds.py
   ```

   The last one fails if a proved bound differs from the published one. If the change is wanted, `--write` updates the tables
   in the README and in `docs/accuracy.md` and the bounds in the tests; commit them with the change.

4. If the speed changed, the request says by how much, with times from `boys_probe` before and after
   ([Measuring](docs/measuring.md)).

All jobs of `.github/workflows/ci.yml` have to pass. In the settings of the repository they are the required checks of
the branch `main`. Whoever renames a job changes them there, too.

The maintainer reviews every pull request and is the only person who merges. Address review comments and keep the branch
up to date when asked; a new push dismisses an earlier approval.

## Structure of the repository

| | |
| --- | --- |
| `include/boys/boys.hpp` | the calls for the processor |
| `include/boys/options.hpp` | the options and the guarantee |
| `include/boys/function_table.hpp` | the arithmetic of the function table and of the formula for x ≥ 106 |
| `include/boys/fits.hpp`, `fit_tables/` | the arithmetic of the fitted options, and their coefficients |
| `include/boys/vector.hpp` | registers of every instruction set under one set of names |
| `include/boys/device_tables.hpp`, `device_tables/` | further tables of the function table for CUDA |
| `include/boys/device.hpp`, `cuda.hpp` | the calls in a kernel; tables on a device and array calls |
| `include/boys/own_method.hpp`, `accuracy.hpp`, `reference.hpp` | user-defined methods, and measuring errors |
| `src/` | the compiled library and the C interface |
| `probe/` | the option probe, for the processor and for CUDA devices |
| `tests/`, `examples/` | the tests, and programs for users |
| `tools/` | the programs that write the tables, prove the bounds and check the documentation, and the calls of a molecule |
| `docs/` | short pages that answer one question each. The README links to all of them |

[Algorithms](docs/how-it-works.md) explains the methods. Read it before the code.

A call goes through few steps. `boys::AllN<4>(x, out, count, ByOrder{})` in `boys.hpp` finds the default option, checks
the order in a debug build, and calls `AllNByOrder`. This sorts the arguments by the size of x and hands them,
one register at a time, to `function_table.hpp` or `fits.hpp`. All of it is compiled into the caller.

## Extending the library

**A method.** Try it outside the library first, as [your own method](docs/your-own-method.md): one function is enough
to measure its errors and to compare its speed with every option.

**An option.**
1. Add its setting to `options.hpp`, and its name to `every_option.hpp`. The tests and the probe visit
   every option through `ForEachOption`.
2. Write the arithmetic in `fits.hpp` or `function_table.hpp` for one value and for `V::kWidth` values, and in
   `device.hpp`.
3. Prove its bound in `tools/fit_bounds.py` or `tools/function_table.py`.
4. Describe it in `docs/choosing-an-option.md`, and add its line to the tables of `tools/published_bounds.py`.

**An instruction set.** Add a type with the functions of `vec::Four` to `vector.hpp`, choose it in `platform.hpp`, and
add its name to the sets in `CMakeLists.txt`, `tests/CMakeLists.txt` and `src/processor.hpp`.

**A kind of call.** Add it to `boys.hpp`, `checked.hpp`, `compiled.hpp`, `boys.h` and `cuda.hpp`, to `Call` in
`options.hpp`, to `tests/calls.cpp` and `tests/accuracy.cpp`, and to the probe.

**A page of documentation.** One page answers one question. Link it from the README. A block of C++ that includes a
header of the library is compiled and run by `tools/check_documentation.py`.

## Rules

1. **The guarantee holds for every option.** `boys::kRelativeBound` and `kRelativeBoundF32` state it, the tests measure
   it, and the programs in `tools/` prove it. A change of the arithmetic needs the matching change in the proof.
2. **The tables are generated.** Change `tools/fits.py`, `tools/function_table.py` or `tools/device_tables.py` and run it with `--write`.
3. **No cost for the caller.** What is known when compiling is a template argument, and code in the path of a call is
   `BOYS_FORCE_INLINE`. No call on the processor allocates, throws or keeps state. The host side of `boys/cuda.hpp`
   does: it owns device memory and throws on an error.
4. **Instruction sets live in `boys/vector.hpp`.** No other header names an intrinsic.
5. **Everything that is compiled differently for an instruction set is inside `inline namespace BOYS_ISA`.** Two parts of
   one program can then be compiled for different processors.
6. **Comments say what the code cannot say:** the formula, the reason, the bound. They are short, and in the present
   tense.
7. **Every pull request raises the version** in `include/boys/version.hpp`, `CITATION.bib` and `CHANGELOG.md`.

## License, conduct and security

The library is released under the [BSD 3-Clause License](LICENSE). By submitting a pull request you agree that your
contribution is licensed under the same terms; no contributor license agreement or sign-off is required.

Participation is covered by the [Code of Conduct](CODE_OF_CONDUCT.md). Report a security or memory-safety problem
privately as described in [SECURITY.md](SECURITY.md), not in a public issue.

## Releases

After the merge, set the tag `v<version>` on the merge commit. The workflow `docs.yml` then publishes the
[API reference](https://myamlak.github.io/boys/). To read it before that, build it with Doxygen 1.18:

```
cmake -S . -B build
cmake --build build --target boys_docs      # build/doxygen/html/index.html
```
