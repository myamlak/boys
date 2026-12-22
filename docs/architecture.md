# Source map

**This page says which file implements what, and which test holds each thing to its contract.** It
is written for a reader who knows C++ and numerical analysis and nothing about this tree. It is a
map, not a specification — what a lane guarantees, and why the figures are what they are, is in
[the per-lane contract](lane-contract.md) and [the accuracy contract](specification.md#accuracy-contract).

Every claim below is read off the files it names. Where this page could not tell what a file is
for, it says so instead of guessing.

## The build, in one paragraph

`CMakeLists.txt` at the root defines the `boys` library target and every test, example and
benchmark target. The public headers are under `include/boys/`, the translation units under
`src/`, the tests and the committed reference data under `tests/` and `tests/data/`, the checkers
and generators under `tools/`, the CI workflow under `.github/workflows/ci.yml`, and the two
vendored dependencies under `third_party/`. `docs/` holds the published pages.

## Runtime ISA dispatch

`BOYS_ISA_DISPATCH=OFF` is the compile-time mode and the default: the default entries are inline in
the headers, `src/boys.cpp` holds the reporting queries and the seam identity, and the vector
support units `src/boys_simd.cpp` and `src/boys_orders_simd.cpp` are members of the archive.

`BOYS_ISA_DISPATCH=ON` (x86-64 only) carries the baseline and the AVX2+FMA tiers in one image and
splits the sources by tier. Tier-independent are `src/boys.cpp` (the selection, the seam identity,
the reporting queries), `src/boys_defaults.cpp`, `src/boys_c.cpp` (the C surface forwards to the
public entries) and `src/boys_dispatch.cpp` (the default entries, defined once as forwards to the
selected tier, and the selection itself). Per tier are `src/boys_tier_baseline.cpp` and
`src/boys_tier_avx2.cpp`, each compiled at its own flags with the contraction pin restated after
them, and each taking its own compiled copy of `src/boys_simd.cpp` and `src/boys_orders_simd.cpp`.
`src/boys_probe.cpp` is compiled once, at the AVX2 flags, because what it measures is the vector
option space; it is its own library, `boys::boys-probe`, linked by the programs that call the
probe, so `boys::boys` carries the two tiers and nothing else at the vector flags. The tier bodies are given distinct symbol names by the inline namespace
`boys::isa_baseline` or `boys::isa_avx2`; the tier-independent tables stay in `boys::detail`, and the
tier guard's registry is one inline object outside the token. The checks that hold the split are
`boys-tier-symbols` (`tools/check_tier_symbols.py`: every function a tier object defines carries
that tier's token, and the shared data symbols are reported), the `BoysDispatch` tests (both tiers carried, the processor's
selection, and one digest over every default entry at each forced tier, `tests/entry_digest.hpp`),
and the flag-independence row, which in this mode keeps only the `-O2` and `-O3` caller readings.
The mode refuses `BUILD_CUDA` and a non-x86-64 target in CMake, with the reason in the message.

## The three regions

The argument line is cut into regions — intervals of x — and each is evaluated differently. The
boundaries are `kX0 = 11.899848152108484` and `kX1 = 28.98933773882074`, both committed in
`include/boys/boys_coefficients.hpp`.

| Region | Interval | What it is | The file that implements it | The test that holds it |
|---|---|---|---|---|
| A | `[0, kX0)` | Per-order piecewise Chebyshev fits, summed by a split Clenshaw recurrence or by Horner. Its top part — the **extended band** — is one fit of its own read by upward recursion, dispatched per order at the tier thresholds | Piece lookup and summation: `include/boys/boys_impl.hpp` (`RegionAValue`, `ChebyshevFit`, `ClenshawSplit`, `FitSum`, `RegionBExtendedSeed`). The stored fits: the generated master `include/boys/boys_coefficients.hpp` (metadata, extents, group markers) and the group headers it names (below). The partitions: `ShippedRegionAPartition`, `NarrowRegionAPartition` and the `UniformFit` specializations, all in `boys_impl.hpp` | `tests/boys_accuracy_test.cpp` (per-region budgets on the grid), `tests/boys_across_orders_test.cpp` (the packed-orders lane), `tests/boys_transform_test.cpp` (the transform lane), `tests/boys_accuracy_gate.cpp` (every documented bound) |
| A, vector tier | as above | The same fits evaluated four arguments or four orders to a register, and the AVX2 arithmetic behind them | The lanes a caller's own unit compiles: `include/boys/boys_arguments_lanes.hpp` (across arguments), `include/boys/boys_orders_lanes.hpp` (across orders), `include/boys/boys_backend_simd.hpp` (the 4-wide double arithmetic). The measurement-only lanes stay out of line: `src/boys_simd.cpp` (regions B and C, the half-format lanes, the backend append) and `src/boys_orders_simd.cpp` with `src/boys_orders_simd.hpp` (the across-orders measurement entries) | `tests/boys_across_orders_test.cpp`, `tests/boys_orders_f32_test.cpp`, `tests/boys_muladd_route_simd_test.cpp` |
| B | `[kX0, kX1)` | One `F_0` fit plus upward recursion; the exponential that seeds it is an axis | `include/boys/boys_impl.hpp` (`ShippedRegionBSeed`, `NarrowRegionBSeed`, `RegionBHalfExp`, `UpwardStep`); the seed's coefficients in the generated master and the group header that defines them | `tests/boys_accuracy_test.cpp`, `tests/boys_boundary_test.cpp` |
| C | `[kX1, inf)` | The default far representation above `kFlatHi`: the corrected seed (an asymptotic seed with the `erfc(sqrt(x))` correction and the `exp(-x)/2` term kept) plus upward recursion. The bare asymptotic seed and upward recurrence, one table read and two multiplies an order, and a stored scaled table are served by name; the default reads no stored fit | `include/boys/boys_impl.hpp` (`kBoysHalfSqrtPi`, `BoysAllNBodyRegionC`, `CorrectedSeedAllOrders`, `FarLadderRun`), the vector tier in `src/boys_simd.cpp` (`BoysRegionCSimd`) | `tests/boys_accuracy_test.cpp`, `tests/boys_half_native_test.cpp` |
| Which region one argument takes | — | The dispatch itself: zero, tabulated, extended, middle, asymptotic | `include/boys/boys_impl.hpp`, `BoysPath` and `BoysClassifyPath` | the region-boundary cases in `tests/boys_accuracy_test.cpp` and `tests/boys_boundary_test.cpp` |

Two more things are stated per region rather than per lane, and both live in the same two places.
`include/boys/boys_effective_degrees.hpp` carries the lane roles the region budgets and the
truncation amplification are read through. `tools/gen_boys_coefficients.py` is what places the
fits and emits the boundaries and degrees.

## The generated coefficient set

`tools/gen_boys_coefficients.py` writes one master and twenty-one group headers. The master,
`include/boys/boys_coefficients.hpp`, is what a fit body parses against: the region boundaries,
the piece metadata, an `extern` declaration of every stored array with its extent and the header
that defines it, and the tag of every group. A group header,
`include/boys/boys_coefficients_<name>.hpp`, defines the arrays of one coefficient family and
marks its group present. The fit that reads a family asserts that marker, so a translation unit
that names a policy whose fit needs a group it did not include fails to compile, with the header's
name in the message; it never reaches a link error. The marker's read is carried on a parameter of
the reading template (`include/boys/dependent_false.hpp`, `DependentGroup`), so the read resolves
where the reading template is instantiated; **the group header is included before the front door**,
because the front door's own chain instantiates the reading templates and a specialization seen
after that instantiation is ill-formed on clang.

`include/boys/boys_default_tables.hpp`, reached by `<boys/boys.hpp>`, opens the nine groups the
committed class rows read: `d_uniform_mono`, `d_uniform_mono_transposed`, `d_narrow_mono`,
`d_narrow_rat`, `d_narrow_cheb` (the half-format rows' batch seeds read it before they round to
single), `f32_uniform_mono`, `f32_narrow_cheb`, `f32_narrow_mono` and `f32_narrow_rat`.
`include/boys/boys_all.hpp` opens every group. A caller whose policy names another combination
includes the group header the fit's assertion names, before the front door; the table below reads
the axes to the headers. "Double" and "float" name the lane a policy's budget selects.

| Policy axes | Lane | Group header |
|---|---|---|
| `Chebyshev` + `Horner`, uniform | double | `boys_coefficients_d_uniform_mono.hpp` |
| `Chebyshev` + `SplitClenshaw`, uniform | double | `boys_coefficients_d_uniform_cheb.hpp` |
| `Chebyshev` + `Horner`, narrow | double | `boys_coefficients_d_narrow_mono.hpp` |
| `Chebyshev` + `SplitClenshaw`, narrow | double | `boys_coefficients_d_narrow_cheb.hpp` |
| `Chebyshev` + `Horner`, coarsest | double | `boys_coefficients_d_coarse_mono.hpp` |
| `Chebyshev` + `SplitClenshaw`, coarsest | double | `boys_coefficients_d_coarse_cheb.hpp` |
| `RationalMinimax`, uniform | double | `boys_coefficients_d_uniform_rat.hpp` |
| `RationalMinimax`, narrow | double | `boys_coefficients_d_narrow_rat.hpp` |
| `RationalMinimax`, coarsest | double | `boys_coefficients_d_coarse_rat.hpp` |
| `Chebyshev` + `Horner`, uniform | float | `boys_coefficients_f32_uniform_mono.hpp` |
| `Chebyshev` + `SplitClenshaw`, uniform | float | `boys_coefficients_f32_uniform_cheb.hpp` |
| `Chebyshev` + `Horner`, narrow | float | `boys_coefficients_f32_narrow_mono.hpp` |
| `Chebyshev` + `SplitClenshaw`, narrow | float | `boys_coefficients_f32_narrow_cheb.hpp` |
| `Chebyshev` + `Horner`, coarsest | float | `boys_coefficients_f32_coarse_mono.hpp` |
| `Chebyshev` + `SplitClenshaw`, coarsest | float | `boys_coefficients_f32_coarse_cheb.hpp` |
| `RationalMinimax`, uniform | float | `boys_coefficients_f32_uniform_rat.hpp` |
| `RationalMinimax`, narrow | float | `boys_coefficients_f32_narrow_rat.hpp` |
| `RationalMinimax`, coarsest | float | `boys_coefficients_f32_coarse_rat.hpp` |

Three groups are not selected by a policy axis. The across-orders lane reads the uniform grid by
an argument-major stride from `boys_coefficients_d_uniform_mono_transposed.hpp` and
`boys_coefficients_d_uniform_cheb_transposed.hpp`; the `kScaledTable` far representation's ladder
reads `boys_coefficients_d_far.hpp`.

## The lanes, and the entry points that serve them

A *lane* is an entry plus the arithmetic behind it; a *bound* is the error ceiling that lane
guarantees, and it always describes one lane. A fit or a combination is **certified** when the
library carries it and the accuracy gate holds it to a published bound. Five precision families
carry host entries - double, float, fp16 I/O, bf16 I/O and the native packed half - and the device
lane adds four `Precision` members of its own. Every entry is declared twice: as a plain function in
`include/boys/boys_decl.hpp`, the header of declarations alone, which `include/boys/boys.hpp`
carries to a call site that names no policy; and as a template over an evaluation policy in
`include/boys/kernels.hpp`, which is the spelling a caller that names one reaches. The bodies are
in `include/boys/boys_impl.hpp`, and both spellings compile the kernel in the caller's own
translation unit: the plain entry is defined inline at the policy this build's table carries for
its class, so a call that names no policy is the table's row compiled where it is called.

**One front door, and the table it reads.** The front door is the declarations - `boys_decl.hpp`,
the types, the entries and the queries - plus the default entries' inline bodies; it carries the
policy-taking entries at its end, so the two spellings are one surface: a call that names a policy
names the combination it wants, and a call that names none compiles the row this build's table
carries for its class. The
plain spelling exists because a value an entry returns depends on the arithmetic the translation
unit compiles it with; which row that arithmetic comes from is therefore a property of the build,
carried as source. `include/boys/boys_build_defaults.hpp` states it, and `CMakeLists.txt` measures
the contract at configure time: a default call builds from the front door alone, and a call naming
a policy builds from the kernel header.

| Lane | `Precision` member | Entry points | What it is | The test that holds it |
|---|---|---|---|---|
| double | `kFp64` | `BoysSingle`, `BoysAllOrders`, `BoysFixedN`, `BoysAllN`, `BoysAllNAtOrders`, `BoysAllOrdersWithRoute`, and the `*Checked` spellings | scalar fp64, the certified lane every other is measured against | `tests/boys_accuracy_test.cpp`, `tests/boys_all_n_test.cpp`, `tests/boys_fixed_n_test.cpp`, `tests/boys_test.cpp` |
| float | `kFp32` | `BoysSingleF32`, `BoysSingleF32WithRoute`, `BoysAllOrdersF32`, `BoysFixedNF32`, `BoysAllNF32`, `BoysAllNAtOrdersF32` | scalar fp32; the batch forms seed in double | `tests/boys_accuracy_test.cpp`, `tests/boys_orders_f32_test.cpp` |
| fp16 I/O | `kFp16` | `BoysSingleF16`, `BoysAllOrdersF16`, `BoysFixedNF16`, `BoysAllNF16`, `BoysAllNAtOrdersF16` | 16-bit storage around the float engine; types in `include/boys/f16.hpp` | `tests/f16_test.cpp`, `tests/boys_accuracy_test.cpp` |
| bf16 I/O | `kBf16` | `BoysSingleBf16`, `BoysAllOrdersBf16` | the same engine and budget, stored in this format | `tests/f16_test.cpp`, `tests/boys_accuracy_test.cpp` |
| native packed half | none — a lane with entries and no `Precision` member | `BoysAllOrdersHalf2`, `BoysAllNF16Native` | region C's ladder in packed binary16, two arguments to a register, results scaled by `2^15`; the arithmetic is defined by `include/boys/half2.hpp` and the bodies in `include/boys/boys_impl.hpp` (`HalfNativeLadder`) | `tests/boys_half_native_test.cpp` |
| CUDA, host-launched | `kFp64Device`, `kFp32Device`, `kFp16Device`, `kBf16Device` | `boys::BoysCuda::SingleF64`, `AllOrdersF64`, `AllNF64` and the f32 and f16 siblings, `InitializeTables` | device arrays with an opaque stream handle; declared in `include/boys/boys_cuda.hpp` | `tests/boys_cuda_test.cpp`, `tests/boys_cuda_route_test.cpp`, `tests/boys_cuda_accuracy_gate.cpp` |
| CUDA, device-callable | as above | `boys::BoysDeviceSingleF64`, `BoysDeviceAllOrdersF64`, `BoysDeviceAllNF64`, `BoysDeviceEachOrderF64` and the f32 and fp16 siblings | the same arithmetic inside the caller's own kernel; declared in `include/boys/boys_cuda_device.hpp` | `tests/boys_accuracy_gate_fast_device.cu`, `tests/boys_cuda_device_demo.cu`, `tests/consumer_cuda_defaults.cu` |

The C surface is `include/boys/boys_c.h` with its bodies in `src/boys_c.cpp`, one entry per lane
group above; `tests/boys_c_test.cpp` holds it to the C++ entries. `include/boys/boys_span.hpp` adds
`std::span` forwarders and `include/boys/status.hpp` the shared status enum the CUDA and C surfaces
report through.

`tests/boys_test.cpp` and `tests/boys_cuda_test.cpp` carry no file-level comment. They are the
bodies of the `boys-tests` and `boys-cuda-tests` cases; what their cases cover is read from their
case names, and this page does not guess past that.

## The option axes

An axis is a choice a call site can name. Five are the host call site's — the fit route, the
evaluation scheme, the packing axis, the fit granularity and the division form — and they are the
five axes a host `SeamPolicy` holds. The region-B exponential is the device lane's own choice and
is named at the device entry rather than in the host policy. The multiply-add route is the build's,
and no call site names it.

| Axis | The enumeration | The file that defines it | Where it is read | The test that holds it |
|---|---|---|---|---|
| fit route | `FitRoute` | `include/boys/accuracy.hpp` | `RouteFit` and the route tables in `include/boys/boys_impl.hpp`; the stored fits in the generated master and its group headers | `tests/boys_accuracy_test.cpp`, `tests/consumer_option_space.cpp` |
| evaluation scheme | `EvalScheme` | `include/boys/accuracy.hpp` | `ChebyshevValue` and `FitSum` in `boys_impl.hpp`; the across-orders lane has its own summation enumeration, `OrdersScheme`, in `include/boys/boys_orders_lanes.hpp` | `tests/boys_across_orders_test.cpp`, `tests/consumer_option_space.cpp`, `tools/check_enum_arms_covered.py` (over `OrdersScheme`, whose switches must name every member) |
| region-B exponential | `RegionBExp` | `include/boys/accuracy.hpp` | `RegionBHalfExp` and `RegionBHalfExpF32` in `boys_impl.hpp`; the device's own bodies in `include/boys/boys_cuda_arithmetic.hpp` | `tests/boys_accuracy_test.cpp`, `tests/boys_cuda_accuracy_gate.cpp` (the device sweep over both members), `tests/consumer_option_space.cpp` |
| fit granularity | `FitGranularity` | `include/boys/accuracy.hpp` | the partitions and `FitAnswersPartition` in `boys_impl.hpp`; the per-piece rows in the generated master and its group headers | `tests/boys_fixture_pins_test.cpp`, the `build_defaults_uniform` tree built by CI, `tools/check_class_combinations.py` |
| division form | `DivisionForm` | `include/boys/accuracy.hpp` | `DivideExact`, `DividePlain`, `DivideByReciprocal`, `DivideStep` in `boys_impl.hpp` | `tests/build_defaults_division_form.hpp` (the fixture that moves it on the host), `tests/boys_cuda_test.cpp` (all three on the device), `tools/check_combination_bounds.py` |
| packing axis | `PackAxis` | `include/boys/accuracy.hpp` | the vector lanes in `include/boys/boys_arguments_lanes.hpp` and `include/boys/boys_orders_lanes.hpp`. The device's reading of the same question is `DevicePacking` in `include/boys/boys_cuda_options.hpp`, which adds the `kNotApplicable` member a one-order entry states | `tests/boys_across_orders_test.cpp`, `tools/check_host_entry_bijection.py` |
| multiply-add route (the build's, not a call-site one) | `MulAddRoute` | `include/boys/accuracy.hpp` | the named arithmetic backends in `include/boys/boys_backend_simd.hpp`, appended to the table through `src/boys_backend_registry.hpp`; the device's is `include/boys/boys_cuda_muladd.hpp` | `tests/boys_backend_test.cpp`, `tests/boys_muladd_route_test.cpp`, `tests/boys_muladd_route_simd_test.cpp` |

**A call that names no policy resolves to the build-defaults seam**,
`include/boys/boys_build_defaults.hpp`: seven names — five for a host class and two for a device
one — each checked against the enumerators of the axis it initialises. A build replaces the file
with `-DBOYS_BUILD_DEFAULTS=<header>`; the fixtures that move one axis at a time are under
`tests/build_defaults_*.hpp`, and `tests/boys_build_defaults_test.cpp` and
`tests/boys_defaults.cpp` read what the seam resolved. The row table itself — `DefaultPolicyRow`,
`BOYS_DEFAULT_POLICY_BUILD_ROWS` and its device half — is in `include/boys/boys.hpp`, and the rows
it is filled from are in the seam file.

## Host and device

| Piece | File | Compiled by | The test that holds it |
|---|---|---|---|
| The front door: the entries a call site names no policy for, the policy table, and the tables a report reads | `include/boys/boys.hpp` | the host compiler, for the entries and the table; the library, for the report queries | `tests/consumer_defaults.cpp`, `tools/check_flag_independence.py` (four builds of one translation unit with one digest), `tools/check_seam_identity.py` (the linker's half) |
| The policy-taking entries, one template per entry per class | `include/boys/kernels.hpp` | the host compiler | `tests/consumer_header_only.cpp` (a translation unit that links no library at all), `tests/boys_test.cpp` |
| Everything the library carries, in one include | `include/boys/boys_all.hpp` | the host compiler | `tests/consumer_umbrella.cpp` (a translation unit whose only library include is this header, exercising the documented surface) |
| The host implementation: regions, recurrences, entry bodies | `include/boys/boys_impl.hpp` | the host compiler | `tests/boys_accuracy_test.cpp`, `tests/boys_across_orders_test.cpp` |
| The scalar instantiations and the library's own reports (`BoysFitRoutes`, `BoysEvalSchemes`, `BoysPackAxes`, `BoysFitGranularities`, `BoysDivisionForms`, `BoysRegionBExps`, `BoysLaneContracts`, `BoysAccuracyGuaranteed`, `BoysAccuracyDelivered`, `QueryCombination`) | `src/boys.cpp` | the host compiler | `tests/boys_accuracy_gate.cpp` (the bound it publishes for each lane), `tests/consumer_defaults_match_docs.cpp` (the default policy table a document states) |
| The CUDA host-side class, CUDA-header-free, with its entries' bodies | `include/boys/boys_cuda.hpp` | the host compiler | `tests/boys_cuda_test.cpp`, `tests/consumer_cuda_defaults_host.cpp` |
| The CUDA option rows and `BoysDeviceOptions()` | `src/boys_cuda.cpp` | the host compiler | `tests/boys_cuda_probe_test.cpp` (the space and its closure), `tools/check_device_entry_bijection.py` |
| The CUDA kernels and the table upload | `src/boys_cuda.cu` | nvcc | `tests/boys_cuda_accuracy_gate.cpp`, `tests/boys_cuda_test.cpp` |
| The device-callable entries and the arithmetic they run | `include/boys/boys_cuda_device.hpp`, `include/boys/boys_cuda_arithmetic.hpp` | nvcc | `tests/boys_accuracy_gate_fast_device.cu`, `tests/boys_cuda_device_demo.cu` |
| The handle a caller passes, and the lanes its tables are cut into | `include/boys/boys_device_tables.hpp` | both | `tests/boys_cuda_route_test.cu`, `tests/boys_build_defaults_test.cpp` |
| Which multiply-add the device arithmetic is built with | `include/boys/boys_cuda_muladd.hpp` | both | `tests/boys_cuda_route_test.cpp`, `tests/boys_cuda_route_test.cu` |

**The device option space is a header of its own for a compile-time reason.**
`include/boys/boys_cuda_options.hpp` carries the rows — one `DeviceOptionInfo` per `DeviceEntry`,
reached through `BoysDeviceOptions()` — and it has two readers: the host surface that declares the
entries, and the device functions that implement them. The second is compiled by nvcc in a
translation unit that has to stay free of the library's C++23 headers, and it cannot take
`boys_cuda.hpp`, which pulls in the whole library through `boys.hpp`. So the rows live in the
options header, and a probe's rows and an accuracy gate's claims are projections of one report
rather than lists that drift from it. The same constraint is why the axis enumerations are in
`accuracy.hpp` and `backend.hpp` rather than beside the kernel: a header naming them must not have
to carry the kernel.

**The policy layer beside it is a second list of the same surface, and it is not a table.**
`include/boys/boys_cuda_policy.hpp` defines the policy-templated members — `<Entry>WithPolicy`, one
per option the rows book — so that a caller can reach a device combination by naming a policy
rather than by knowing an entry name. It is included at the end of `boys_cuda.hpp` because every
definition there names a declaration of the class above, and it includes that header back at its
top so a translation unit that includes it alone still compiles: the same continuation
`boys_impl.hpp` is to `boys.hpp`. Two checkers hold the two lists to each other:
`tools/check_device_entry_bijection.py` reads the rows against the members the class declares, and
`tools/check_device_booked_surface.py` reads those members against the bodies the class's own
header defines.

For a reader who comes to `boys_cuda_policy.hpp` expecting a table: it carries none. It has no
array of rows, no accessor returning rows and no count constant — the option space's rows are in
`boys_cuda_options.hpp`, and what this header adds to them is one policy-templated member per
option the rows book.

The device probe is `include/boys/boys_cuda_probe.hpp` with its host side in
`src/boys_cuda_probe.cpp`, its device side in `src/boys_cuda_probe_kernels.cu` and the shared
option list in `src/boys_cuda_probe_entries.hpp`; the host probe is `include/boys/boys_probe.hpp`
with its bodies in `src/boys_probe.cpp`.

## Generated, recorded, and hand-written

These are easy to confuse, and the difference decides what a change to one costs. A **generated**
file is re-derived by a tool and its committed bytes are a claim about that tool. A **recorded** file
is a run kept as a file: nothing re-derives it, so it is re-made by running the program again. A
**hand-written** file is edited, and the checker beside it is what holds it to the code.

| Artifact | Written by | Refresh with | The check that holds it |
|---|---|---|---|
| `include/boys/boys_coefficients.hpp` and the twenty-one `include/boys/boys_coefficients_*.hpp` group headers, `tests/data/boys_reference.csv` | `tools/gen_boys_coefficients.py` | run it with no flag; it rewrites the whole set and the record beside them | its own `--check`: the record's digests when the generator, the pins and the environment are unchanged, and a byte-for-byte re-derivation of the set when any of them has moved |
| `tests/data/boys_coefficients_provenance.txt` | the same run that writes the tables, from what the tree carries as it runs | the same run | its own `--check`, which is what reads it |
| `tests/data/boys_accuracy_gate_reference.csv` | `tools/gen_boys_accuracy_gate_reference.py` | run it with no flag | its own `--check` |
| `tests/data/boys_far_gate_reference.csv` | `tools/gen_boys_far_gate_reference.py` | run it with no flag | its own `--check` |
| The platform table inside `docs/specification.md` | `tools/gen_platform_table.py`, from the workflow and `.github/required-checks.txt` | run it with no flag | its own `--check` |
| The row region inside `docs/build-facts.md` | `tools/gen_build_facts.py` | `--record <file>` with a captured probe row; it merges the row in and re-renders the document | its own `--check`, which also refuses a table holding no CI leg's row |
| `.github/option-matrix.json` | `tools/gen_option_matrix.py`, from the library's own declarations | run it with no flag | its own `--check`, in both directions |
| The `DeviceEntryArithmeticOf` block in `include/boys/boys_cuda_options.hpp` | `tools/gen_entry_aliases.py`, from the entries' own bodies in `include/boys/boys_cuda.hpp` | run it with no flag | its own `--check` |
| `tests/data/boys_accuracy_gate_run.txt` | a run of `boys-accuracy-gate`, kept as a file | build the gate, run it, write its output there | `tools/check_recorded_run.py` (is it this tree's run) and `tools/check_bound_transcripts.py` (do the documents quote it) |
| `tests/data/boys_option_probe_report.txt` | a run of `boys-option-probe` | build the driver, run it, write its output there | `tools/check_class_combinations.py --report`, `tools/combination_matrix.py` |
| `tests/data/boys_device_probe_report.txt` | a run of `boys-device-probe` on a machine with a card | as above | `tools/status.py` reads it for its closure; no checker holds it to the tree, because it carries no version/inputs stamp |
| `tools/host-shapes.json` | a person | edit it when a host entry moves between shapes | `tools/check_host_entry_bijection.py`, which reads it against the headers in both directions |
| The seam, `include/boys/boys_build_defaults.hpp` | a person — the committed five host names and two device ones | or: `tools/splice_default_rows.py --emitted <file> --seam <seam>` writes the rows a probe run emitted with `--emit-defaults` into it — matched by class and never by position, a class the emission did not place is left as the seam carries it, marker and cells together, and a splice that would leave the file naming a run its rows do not is refused rather than written | `tools/check_seam_macros.py` requires every name it offers to be expanded somewhere in `include/` or `src/`; `tools/splice_default_rows.py --control` holds the refusals the splicer makes; the CI legs that build against `tests/build_defaults_*.hpp` are what compiles a moved axis |

**A check that reads a recorded file is asking about the version the run names and the content of
the files it read**, and the answer changes only when someone re-makes the run.
`tests/data/boys_reference.csv` is the opposite — it is generated, and the committed bytes are
a claim about what its generator produces.

## The probes

| Program | What it emits | Who consumes it |
|---|---|---|
| `benchmarks/boys_option_probe.cpp` (`boys-option-probe`) | the host option probe's report: the options this build carries on this machine, their cost per argument, the spread of the paired rounds, and the verdict | a person; the committed report under `tests/data/`; `tools/combination_matrix.py` |
| `benchmarks/boys_device_probe.cpp` (`boys-device-probe`) | the device option probe's report: the same question for the card, with the card's own name | a person; the committed device report; `tools/status.py` |
| `tests/boys_build_facts.cpp` (`boys-build-facts`) | one line per build fact — the target ISA, the lane widths, whether a bare `a*b+c` rounds once in this build, whether the compiled library reaches the runtime's `fma` | `tools/gen_build_facts.py --record`; the CI step that compares a row against `docs/build-facts.md` |
| `tests/boys_accuracy_gate.cpp` (`boys-accuracy-gate`) | the gate's report: every documented lane and region against the committed grid, worst delivered beside the bound | a person; the committed recorded run; the specification page's printed-run table through `tools/check_bound_transcripts.py` |
| `tests/boys_avx2_probe.cpp` (`boys-avx2-probe`) | one line: what `BoysAvx2Available()` reports on this leg, beside what the leg expects | ctest, per leg; the expectation comes from `BOYS_EXPECT_AVX2` |
| `tests/boys_cuda_axis_sensitivity.cpp` (`boys-cuda-axis-sensitivity`) | a per-cell report: whether each row of the device option table really reads the axes its coordinates state | a person. It is built by CMake and registered as no test, because the cells it reports are pairs the library documents as one arithmetic under two names |
| `tests/boys_boundary_standalone.cpp` (`boys-boundary-standalone`) | the smallest argument at which the erf-seeded upward recursion matches the reference series to 5e-14, per order limit | ctest, and the CI steps that compile and run it over `tests/data/boys_reference.csv` |

The two option probes read a clock and none of the others does. No probe's figure is a fact about
the library alone: a ranking is a property of the machine, the build and the card, which is why
the probes report what they measured rather than naming a winner from a table.

## The test tiers

`ctest` is one runner over several tiers. `BOYS_BUILD_TESTS` is on by default; `-DBUILD_CUDA=ON`
adds the device tier and `-DBUILD_BENCHMARKS=ON` the benchmark drivers, which are built and never
registered.

| Tier | What it holds | The ctest names |
|---|---|---|
| The kernel contract suite | the per-region accuracy budgets on the committed grid, the C surface, the region boundaries, the fp16/bf16 conversion contract, the across-orders and transform lanes, the backend and multiply-add route contracts, the build-defaults seam | `boys-tests` |
| The gate | every documented per-lane, per-region bound, re-measured against the committed 45-digit grid | `boys-accuracy-gate` (run with `--strict`) |
| The standalone boundary check | the recursion boundary, compiled outside the library's own targets and run over the committed grid | `boys-boundary-standalone` |
| The consumer checks | that a translation unit including only `<boys/boys.hpp>` reaches the whole documented surface, that one naming a policy outside the build's default rows links nothing, that the defaults a call naming nothing compiles are the documented ones, that every combination the space serves has a name a caller can write | `boys-consumer-umbrella`, `boys-consumer-header-only`, `boys-consumer-defaults`, `boys-consumer-defaults-match-docs`, `boys-consumer-option-space` |
| The defaults report | what this build's unnamed calls resolve to, class by class, read from the table the build carries | `boys-defaults` |
| The dispatch assertion | that `BoysAvx2Available()` reports what the architecture requires, so a wrong CPUID bit cannot leave the vector tier silently dead behind a green run | `boys-avx2-probe` (built only when `BOYS_EXPECT_AVX2` is supplied) |
| The carried tiers | that the two tier object sets share no first-party function name outside the literal allowlist, and that each forced carried tier returns one digest over every default entry | `boys-tier-symbols`, `boys-tests` (the `BoysDispatch` tests) |
| The build facts | this build's own row, against the row `docs/build-facts.md` records for the leg | `boys-build-facts` |
| The examples | every program under `examples/`, run rather than only built | `boys-example-<name>` |
| The documents against the programs | that the runs `README.md` and `docs/getting-started.md` quote are what the examples print | `boys-example-transcripts` (registered only on an MSVC build with the committed defaults and the fused route, with a Python3 interpreter found) |
| The device tier | the CUDA host entries, the three division forms, the device probe's report shape and its device-free cases, the device accuracy gate, the device refusal reasons | `boys-cuda-tests`, `boys-cuda-tests-divform-control`, `boys-cuda-probe-tests`, `boys-cuda-accuracy-gate`, `boys-cuda-route-tests`, `boys-consumer-cuda-defaults`, `boys-cuda-refusal-reason-tests` |

The checkers under `tools/` are the other half of the same idea — they read the tree rather than
run it, and most of them are armed as steps of `.github/workflows/ci.yml` rather than as ctest
cases. `python tools/check_all.py` runs every one the workflow arms on its full leg, and
`--fast` runs the ones that do not pay for a derivation or a compile. `CONTRIBUTING.md` says which
check belongs to which kind of edit.
