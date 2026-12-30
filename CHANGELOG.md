# Changes

## 6.1.1

The code and its results are unchanged; only the documentation and the version changed.

- The advice for GPUs follows measurements with 6.1.0: when the settings `Grid::kFine` and `LargeArguments::kTable` help,
  when the default is the better choice, and for which calls a fit is faster.
- [Accuracy](docs/accuracy.md#conditions-of-the-proof) lists the conditions of the proof in one place, with the one for the
  exponential function.
- The [performance guide](docs/speed.md) has a section on GPUs.

## 6.1.0

The defaults and their results are unchanged. Two new settings for double precision on a CUDA device can be faster
for some calls. The option probe measures them with the other options.

- `Grid::kFine`: a function table with points closer together and four instead of six corrections, for calls up to
  order 8.
- `LargeArguments::kTable`: large x with the same sum as small x and no branch, for calls that mix them. With the even grid it
  is for orders up to 24, with the fine one up to 8.
- `boys::WithGrid` and `boys::WithLargeArguments` change these settings of an option. Their tables are in
  `boys/device_tables/`.
- `tools/device_tables.py` writes these tables and proves their bounds: 1.1e-15 for the fine grid below x = 60, and 1.6e-15
  for large x from a table.

## 6.0.3

- The refined reciprocal division is accurate without a fused multiply-add, so its published bound holds on SSE2 and other processors without FMA. Results on processors with FMA are unchanged.
- A test checks the refined reciprocal without FMA on one example and random quotients.

## 6.0.2

The calculations and results are unchanged; only the version and the contribution policy changed.

- `CONTRIBUTING.md` explains fork pull requests, maintainer review and the BSD-3-Clause contribution terms.
- Added `CODE_OF_CONDUCT.md`, `SECURITY.md`, GitHub issue forms and a pull request checklist.

## 6.0.1

The calculations are those of 6.0.0 and give the same results to the last bit, so all bounds and errors stay valid.

- Faster code with GCC in programs that use a method in several places. GCC made separate functions of the
  innermost steps there, and a call for all orders at one x took up to a third more time. It now inserts them.
- `tools/molecule_calls.py` writes the orders and arguments that the electron repulsion integrals of a molecule
  need, for the option probe. `tools/molecules/` has a water dimer
  with the basis set cc-pV5Z, and benzene with cc-pVDZ.
- `boys::accuracy::OfIntegrals` measures how the errors of an option or of your own method act in Coulomb integrals. The
  tests do it for every option. [Accuracy](docs/accuracy.md#accuracy-of-integrals) has the results.
- The README has short instructions for common tasks, answers to frequent questions, and a list of the supported
  platforms: x86-64, 64-bit ARM, CUDA, and other processors without vector instructions.
- [References](docs/references.md) lists the literature by subject, and `CITATION.bib` has its BibTeX entries.
- Removed: `tools/compare_libraries.py`, the comparison with other libraries, and its page. To compare a method of your
  own with every option, use the option probe ([User-defined methods](docs/your-own-method.md)).

## 6.0.0

A new library under the old name. Programs that used version 5 have to be changed.

- One guarantee for everything: a relative error of at most 1e-14 in double and 3e-7 in single precision, for
  every option, order and argument where F_n(x) is a normal number, on the CPU and on CUDA devices. Version 5
  stated its bounds relative to F_0(x), so high orders could be far less accurate.
- The proved bound of every option is published in `docs/accuracy.md`, and a summary in the README. CI proves the bounds
  again and fails if a published one differs (`tools/published_bounds.py`), and the tests hold every option to its own.
- A function table is the new default. The fitted options are computed anew: high orders are fitted as exp(x)
  F_n(x), and orders that come from a recursion start from a fit at the highest one.
- Headers only. An order known when compiling is a template argument, and a call is compiled into the caller's
  loop.
- One set of names for all options: `Single`, `AllOrders`, `FixedN`, `AllN`, `AllNAtOrders`, in
  `boys/boys.hpp` for the CPU and in `boys/cuda.hpp` for arrays on a CUDA device. `boys/device.hpp` has the
  first two for your own kernels.
- Code for AVX-512 and for ARM (NEON) in addition to AVX2.
- One option probe for the CPU (`boys_probe`) and one for CUDA devices (`boys_probe_cuda`). They measure the
  calls of your program and write its defaults. `boys/every_option.hpp` does the same for a whole loop
  (`examples/measure_my_loop.cpp`). `docs/measuring.md` shows every way to measure.
- Your own method can be used like an option (`boys/own_method.hpp`). The library makes all calls from one
  function, `boys/accuracy.hpp` measures its errors, and the probe its time.
- `tools/compare_libraries.py` compares the library with FABO, Libint, libcint and two more published methods
  on your machine. It downloads them into a separate folder.
- `FixedN`, and `AllN` with `ByOrder`, compute neighbouring arguments together in one register, for every
  highest order. The fits with `Pack::kOrders` do so in `FixedN` only.
- `Digits` says how many digits beyond the guarantee an option computes. The default does no more work than
  the guarantee needs; `boys::MostDigits` gives almost every digit the type has.
- `boys::compiled` chooses the instructions at run time and carries the C interface, which now has every call.
- `boys/checked.hpp` has every call with its arguments checked.
- Removed: half precision (fp16 and bf16).
