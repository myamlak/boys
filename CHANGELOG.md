# Changelog

What changed between released versions of this library, newest first. The version this tree carries
lives in one place, `CMakeLists.txt`'s `project(boys VERSION ...)`; `boys::VersionString()` answers it
at run time.

## 5.4.0

**The four ordinary host lanes' published sentences are bound by faithful rows.** The gate now
evaluates each sentence at every cell of the committed grid: the double lane's `1e-13 F_0(x)`, the
single lane's larger of `2^-22 F_n(x)` and `1.5e-7`, and the half lanes' `1e-7` plus half a ULP of
the returned value. The cells are judged against the reference value (and the returned value's own
last digit), not a proxy constant. The older region-budget rows stay: they are the placement
budgets the fits were cut against, which is a different statement from the published sentence.

**The half lanes' published figure is tightened to the bar the suite asserts.** The fp16 and bf16
bound moves from `1.5e-7` to `1e-7` plus one half-ULP of the returned value: the base is above the
fp32 engine's measured delivered worst of `6.36e-8`, and the half digit is the term the store
adds. The exhaustive sweep's margins are now margins against the published bound itself, `0.9993`
of it for fp16 and `0.99992` for bf16. The old figure would have passed a return of zero at the
cell whose honest error is `1.539e-7`; the tightened bound, `1.298e-7` there, rejects it.

**The far region's default stays the bare asymptotic ladder.** `kDefaultFarRepresentation` is
`kAsymptoticRecurrence`: one table read and two multiplies an order, the arm whose tail the
published F_0-scaled bound covers over the default entries' span, where its worst measured cell
is n = 32, x = `kFlatHi`, at 0.288 of the bound. The corrected seed remains served by name
(`kCorrectedSeed`), holding a 2^-45 relative figure over `[kX1, inf)` at the price of a correction
read, an accurate exponential and a division-form step an order, which the default does not pay.
`BoysFarRepresentations` carries each arm's figure and the form it is stated in: `1e-13` of
`F_0(x)` for the asymptotic recurrence, `1.776e-15` relative for the scaled table's span, and
`2.842e-14` relative for the corrected seed. Every plain host entry's far ladder (arguments above
the grid's hi-bound; the fit answers at the bound itself), the arguments lane and the region-C
measurement lane run the default arm at the policy's division form.

**The accuracy gate's recorded run is regenerated** at this default, with the faithful rows
printed beside the region rows.

## 5.3.7

**Two delivered figures corrected, and the transform row now measures its worst point.**
`README.md` said the double lane returned `6.87e-14` at `n = 32, x = 29`; that figure belongs to
the retired absolute contract, not the current lane. The 140 % relative-error example belongs at
the first double above 31, not at exactly 31. `docs/lane-contract.md` and the transform header
said the fp64 transform mode delivers `1.11e-16`; the committed product-amplification archive
measures `2.20797e-16` at `n = 0, x = 0.0603`. The gate row now includes that argument and binds
the delivered figure at `2.21e-16` (`2.3e-16` at the gate's double-valued reference). No bound,
returned value, coefficient table or verdict changes; this is a documentation and
gate-registration correction.

**The claim-book RESULT line separates evaluated passes from literal prints, and a record-only
point no longer prints the failing token.** The line said `29 verified outright`, counting two rows
whose `Verified` is printed with no condition that can fail. It now reads `27 verified by an
evaluated condition, 2 printed literally without a condition`. The per-point marker for a slot no
row judges is now `OVER (record, not judged)`, so a green run no longer prints `EXCEEDED` for a
record it does not count as a verdict. No bound, figure, table, row verdict or returned value moves;
the stored release transcript is regenerated.

## 5.3.6

**Every function a carried tier defines carries that tier's token.** A dispatch build compiles the
baseline and AVX2 tiers from one source, and any inline function both objects define under one
name is a COMDAT the linker may take from the AVX2 object and run on a processor without AVX2.
At 5.3.5 the tier objects still defined such functions: the guard's `TierProbe` constructor, the
`std::array` accessors of the fit tables, `std::exp`, `std::sqrt`, `std::fma` and `std::isinf` at
`float`, `std::bit_cast`, the members of the `F16`/`Bf16` wrappers, the guard's printing refusals,
and `AppendPackedBackends`. The check passed in Release because the optimizer inlined most of them
and failed in a GCC Debug dispatch build. The tier bodies now call tokenized helpers (`BitCast`,
`IsInf`, `ExpF`, `SqrtF`, `Fma`, `LoadHalf`/`StoreHalf`, `LoadBf16`/`StoreBf16`), read the tables
through `detail::kDataOf`/`kSizeOf`, take `TierProbe` from the token, call the refusals out of line
from `src/boys_tier_guard.cpp`, and leave the packed-backend availability check to the baseline
caller. `tools/check_tier_symbols.py` asserts that no tier function lacks its token, with an empty
allowlist, and reports the shared data symbols. The option probe is its own library,
`boys::boys-probe`, in a dispatch build. No bound, figure, table, verdict or returned value moves:
`boys-entry-digest-report`, a new program, prints the entry digest of every default entry at every
runnable tier, and `docs/records/entry-digest-5.3.6.md` records it equal to 5.3.5's on every leg
measured.

## 5.3.5

**The accuracy gate's claim-book RESULT line names judged rows, not claims.** The line read
`38 of 39 claims met` while the registration table binds 38 documented claims in 39 entries and
the gate judges 38 rows, one row being not carried by this build. It now reads
`38 of 38 judged rows met` and names the one row it does not carry. The registration line and the
final PASS line already reported the two populations separately. No bound, figure, table, verdict
or returned value moves.

## 5.3.4

**The lane-contract opening states the double lane's implemented bound.** `docs/lane-contract.md`
opened by saying every bound on the page was relative to the value, |computed − true| ≤ B · F_n(x).
The double lanes' contract is the ladder-scaled `1e-13 · F_0(x)`, as the page's own *double* entry
and `docs/specification.md` state, so the opening now states it and points to both. No bound,
figure, table or returned value moves.

## 5.3.3

**The accuracy gate enumerates the half-SIMD pair-sum claim and binds it to the row that measures
it.** The new claim, P12, states the property `src/boys_simd.cpp` carries in a comment: the 8-wide
half-I/O region kernels never drift from the certified scalar half lane by a value the internal
1e-7 fit budgets cannot absorb, on the x86_64 targets that carry those kernels. The registration
binds P12 to `code.half_simd_budget`, a row that was retained and unbound until now, and the gate's
last line reports the registration table's 38 documented claims in 39 entries. No bound, figure,
table or returned value moves.

**The half-lane margin names its slot, the half-SIMD comment states what its row measures, and the
no-vector fallback is measured.** `docs/lane-contract.md`'s half-lane paragraph now states that its
0.9993 and 0.99992 fractions are of the accuracy gate's internal `1e-7` plus half-ULP test slot,
not of the published `1.5e-7` plus half-ULP contract, and that the exhaustive sweep is the
deposited `v5.1.1` record of the scalar store-half entries: the default fp16 entry has changed
since that record and no exhaustive rerun at this release is deposited. The comment above the
8-wide half-I/O region kernels is narrowed to the individual bound `code.half_simd_cells`
measures, with the implementation description moved to its own note. The no-vector scalar
fallback's comment now states that each entry returns the certified scalar lane's value bit for
bit, and the new `boys-no-vector-fallback` test compiles `src/boys_simd.cpp` with
`BOYS_SIMD_X86=0` and `BOYS_ISA_AVX2_FMA=0`, calls every region entry at every supported order,
and compares each return with the certified scalar lane. The gate's new
`code.no_vector_fallback` row carries P10 and measures the same sweep in a build that carries the
fallback; the committed CUDA record measures 4 of 4 device lanes, certifies 192 of 192 members of
the option space, and names `code.no_vector_fallback` as not carried there. The registration table
binds 38 documented claims in 39 entries. The option-probe report keeps its measured content and
its stamp follows the current sources; the guide's quoted probe figures are 110.50 and 294.84 ns
per argument, and the `linux-sanitizers asan+ubsan` build-facts row records
`sanitizers=address,undefined`, which is what that leg's compiler reports. No accuracy bound,
coefficient table or returned value moves.

## 5.3.2

**The public documentation states the surface and the guarantee the code carries.** The README no
longer restates the version; its quick start builds the library before the first call, names CMake
3.25 and the Release build type, states the `BOYS_BUILD_C_API` default, describes the installed
package by its `SameMajorVersion` rule, and lists the complete bf16 and native-half entries. The
precision surface in the opening and the API table now names fp16 and bfloat16 storage and the
native half lane. The 5.5e-14 figure is presented as the measured worst and not the guarantee.
`docs/consumer-perspective.md` separates fp16's 2^-11 from bfloat16's 2^-8, states the native-half
lane's orders 0 to 32 and its `F_k(x) >= 2^-29` normal-return domain, drops the unsupported
bottleneck and accuracy-ranking claims, qualifies the compile-time-axes sentence for the run-time
`EvalScheme` entry, and names `QueryCombination` and `DefaultGuarantee`. The default policy is
stated per device, precision and shape class. The accuracy gate's README line anchors follow the
moved paragraphs; no bound, figure, table or returned value moves.

## 5.3.1

**The record of the 5.3.0 accuracy-gate registration is corrected, and no bound, figure or returned value moves.** At 5.3.0 the gate's registration table binds 36 documented claims in 37 entries; one of those entries, P11, is bound to a row that measures its claim without restating its sentence. The 5.2.6 note's "37 claims, two measured without restating" and the 5.3.0 note's "the gate's last line is unchanged" describe the earlier state: the 5.3.0 gate removed P10 from the registration, rebound P09 to `code.half_simd_cells`, and changed the measured-only count from two to one. The recorded gate run is re-made for this release's stamp, and the option probe's report is stamped for it with its measured values and the guide figures carried unchanged.

**The documents state this release only.** The README and the guides no longer compare the figures or the archive's compatibility against earlier releases; each states the current contract and the current archive's rule. The comment above the option probe's driver no longer cites a commit id that is not an object in this repository.

## 5.3.0

**One library carries both x86-64 tiers and the processor selects one at run time.** The new
`-DBOYS_ISA_DISPATCH=ON` build mode compiles the baseline and the AVX2+FMA tiers into one image: the
default entries become declarations defined once in `src/boys_dispatch.cpp`, each carried tier's
entries are defined in its own unit (`src/boys_tier_baseline.cpp`, `src/boys_tier_avx2.cpp`) at its
own flags with the contraction pin restated, and the dispatcher selects a tier on the first call
from the CPUID answer and caches it. A later call is one load, one compare and one call into the
selected tier. `BoysActiveTier()` is new and reports the selected tier, the carried set and the
machine's capability; `BoysAvx2Available()` in this mode answers for the machine's capability and
the tier being carried together. The mode refuses `BUILD_CUDA` and a non-x86-64 target with a
stated reason. `BOYS_ISA_DISPATCH=OFF` is the compile-time mode unchanged: the entries stay inline
in the headers, and the figures the accuracy gate records are those of 5.2.6.

**The tiers are bit-equal at a fixed multiply-add route, and each tier's bodies carry an internal
token in their symbols.** The default entries are element-wise and order-preserving, so the same
input through either carried tier returns the same bits; the suite forces each tier in turn and
compares one digest over every default entry (`tests/boys_dispatch_test.cpp`). The tier bodies live
in an inline namespace, `boys::isa_baseline` or `boys::isa_avx2`, so both tiers can sit in one image
without the linker merging their definitions; the public spelling is unchanged and no installed
header names the token. The token changes the mangled names inside the archive, so a 5.3.0 dispatch
archive is not patch-compatible with a 5.2.x one. The guard is reworked rather than removed: a
dispatch client must be at the baseline tier, a tier unit registers its tier as carried, and the
dispatcher's first call refuses an image that cannot run what it selected; a compile-time build
keeps the one-tier rule exactly. `BoysForceTier()` and `BoysClearForcedTier()` are the test-only
forcing hook, compiled under `BOYS_ISA_TIER_FORCING`.

**A new check asserts that the two tier object sets share no function name.**
`tools/check_tier_symbols.py` reads each tier's symbol table and fails when a first-party function
name is defined by both; the observed shared set must equal a literal allowlist — the public `F16`
and `Bf16` wrapper members, which are class-identity API and exact integer bit manipulation — so a
new shared name and a stale entry are both loud. `ctest` runs it as `boys-tier-symbols` in a
dispatch build. The flag-independence matrix loses its two vector-flag readings in a dispatch build,
where a client unit at the vector tier is refused, and keeps `-O2` and `-O3`. The recorded gate run
and the option probe's report are re-made for this release's stamp; the gate's last line is
unchanged.

## 5.2.6

**The gate's last line states what it judged, and the 8-wide half consistency row tests its own
sentence.** The `PASS` line no longer says "every documented claim": it names the claim book's
judged rows (38 in the default build), the registration table's 37 claims, the two of those bound
to rows that measure them without restating their sentences, and says that coverage of the
documents' 155-claim enumeration is audited separately rather than by the gate. The consistency row
now measures `|body - scalar|` at every cell against `B(body) + B(scalar)`, the sum of the two
paths' own half-lane bounds and the largest difference consistent with both being individually in
bound, and is `Verified` only when no cell is over that allowance; the one-side and zero counters
stay printed as diagnostics. A build with no SIMD target reports the row as not carried rather than met
over a stated domain, which now means only a measured pass over a stated domain; a target that
carries the kernels but produced no cell stays evidence absent. A `--self-test` mode asserts the
four states, the drift predicate and the exact last-line wording, and `ctest` runs it as
`boys-accuracy-gate-selftest`. No lane, bound or returned value changes; the recorded gate run is
re-made for this release's stamp. The recorded option probe is re-made at the same stamp, and the
figures `docs/getting-started.md` quotes are re-transcribed from it.

## 5.2.5

**The region-B rational seed's coefficients come from the independent solver.** The generator now
runs the Remez exchange and Lawson's algorithm at every rational degree pair, and BRASIL (the
baryrat package) on the unweighted problem, which is the region-B scan, with both BRASIL settings.
It ships the smallest stored count whose binary64 coefficients hold the bar on the kernel's own
evaluation route. The seed stays at 13 stored coefficients; its delivered error falls from
1.69e-14 to 6.04e-15. The generator gains a pinned baryrat/numpy/scipy dependency; no API or
contract changes. The host default rows move: all twenty are re-made from a new option-probe run,
eighteen change at least one cell, the route cell moves in four classes and the packing axis in one,
and the fp16 rows whose winner names the plain reciprocal take the refined division form instead, so
their published figure is 1.5e-7 + ½ ULP rather than the 2.5e-7 + ½ ULP the plain form publishes. The
recorded gate run and the option probe's report are re-made for this release's stamp.

## 5.2.4

**The specification's float row states the figure a default float caller is held to.** The row
gave the plain-reciprocal form's figure and an alternative phrased as if the two were separate
budgets, and it did not state the figure for the refined division form the default call uses. It
now gives the larger of `2^-22 · F_n(x)` and `1.5e-7`, plus `1e-7` in the plain-reciprocal form,
which is what `README.md` states. No coefficient, bound or delivered figure moves; the recorded
gate run and the option probe's report are re-made for this release's stamp.

**The Windows CUDA build compiles.** The AVX2 and UTF-8 source flags were applied to CUDA
translation units without the `-Xcompiler` wrapper, so nvcc read `/arch:AVX2` and `/utf-8` as
input files and stopped before compiling. Both now reach the host pass in the CUDA spelling, and
the CPU builds are unchanged.

## 5.2.3

**Each registration states the figure its sentence names, and the gate holds the row's bound to
it to the last bit.** A registration that carries a figure fails the run with the claim named
when the figure is not in its quote, when it does not read as a number, when the row it names
carries no bound, or when the row's bound and the figure differ by more than one ULP. The
registrations whose sentence states no figure the row is judged against - a consistency row, a
delivered figure, a ceiling table - carry none and are counted apart, so a run reports 13 with a
checked figure and 25 without rather than letting the unchecked half pass silently. The bounded
rows expose the constants their bounds were built from, so the comparison reads the bound
itself rather than a second transcription of it. The recorded gate run and the option probe's
report are re-made for this release's stamp.

## 5.2.2

**Every registration quote is held to the line range its anchor states, and no measured figure
moves.** The accuracy gate's registration table already named, for each documented claim, the file
and an anchor for the sentence it quotes; a quote that had drifted to another part of the same file
still passed, because only the file was checked. Each anchor now carries the line range its quote
occupies (`lines A-B` and what it names), and a run fails with the claim named, at exit status 2,
when the quote begins before or ends after that range. An anchor with no range is refused, so a new
registration cannot be added without one. The 38 anchors were converted from their quotes' own line
spans; the widest covers eight lines. The recorded gate run and the option probe's report are re-made
for this release's stamp.

## 5.2.1

**Two statements the referees found false are corrected, and no measured figure moves.** The
accuracy gate's `code.half_domain_stop` row said that below the fp16/bf16 budget ceiling the return
is a subnormal number or the format's zero; `LC.half.vacuous_floor` carried the same claim as "past
it the return is the format's floor". That is true in f16, where the ceiling and the floor coincide,
but bf16's smallest normal is 2^-126, so a return below the ceiling can still be normal and meet the
bound by arithmetic. Both rows now state the budget paragraph's own account, and their sources name
`include/boys/boys_decl.hpp`. `docs/lane-contract.md` said that a bound at least as large as the
value means no error can exceed it; it now says what that means: a zero return, or complete loss of
the value, cannot exceed such a bound, while any larger error can.

## 5.2.0

**The accuracy gate's claim book is registered against the documents it quotes.** Each documented
claim the book carries now names the sentence it restates — quoted verbatim, with the file and the
anchor — in a registration table beside the rows. A run begins by checking the table against the
book and the files: a registered row the book does not hold, a book row that no claim reaches and
that is marked neither retained nor supporting nor external, or a quote that is not in the file it
names each fail the run with the claim named, and the run exits with status 2 before reporting a
verdict table. The table holds 38 entries over 37 documented claims; the rows that carry none are
marked with their treatment and the reason, so a row cannot stop being registered silently.

**Six documented claims the book measured but did not state have rows of their own.** The
double lane's worst cell (`LC.double.worst_cell`), the region-A fits' `1e-15` bar
(`LC.region_A.fit_bar`), the half lanes' returned-value floor and the base its threshold is stated
at (`LC.half.returned_value_floor`), the native half lane's published worst of 4.3 in ULP
(`native.half.suite_worst`), the packed lane's representation cost (`LC.packed.representation_cost`)
and region C's relative error below the asymptotic boundary (`LC.regionC.asym_relative`). Each row
measures the object its sentence names; where this gate's grid reads below the document's figure
rather than contradicting it, the row states both and says which is which. The double lane's row
also prints the cell it locates, because the sentence's `x = 31` is not the grid's only argument
that spells as 31: the cell the sentence's own `F_0` and `F_32` name is `31.000000000000004`, and
at the exact `31.0` the same call is accurate to `2.2e-14` of that cell's value rather than to the
1.40 the sentence records.

**Twelve row statements now restate the document's sentence, figure for figure**, so a reader
comparing the enumeration to the book finds the same domain, the same bound and the same quantifier:
the float lane's ceiling and its `4.0` times, the half budget with its `1e-7` and the `1.5e-7` the
lanes publish, the half lane's exhaustive-sweep sentence with both margins, the representation
figure narrowed to the worst cell it is about, the packed lane's no-rescaling clause and its crossing
table down to the order counts, and four rows' wording brought in line with the document. Every
figure a rewritten row states is one its own evidence already printed.

**The exhaustive half sweeps are a row that reads their deposited record.** `LC.half.worst_cell`
reads `tests/data/half-sweep/results.json`, checks the record's counts against 33 orders of each
format's arguments, checks each ratio against its margin, checks that this gate's sparser grid
rounds to the `0.999` and `0.9994` the sentence writes and reads below them — the direction the
document states — and prints the sweep's provenance. The comparison is single entry against single
entry, because the deposit measured `BoysSingleF16` and `BoysSingleBf16`; the all-orders entries,
which no deposit covers, are printed beside it and not compared to it. The row does not re-derive
the 45-digit reference and does not print the record's figure as this run's own.

**Every RESULT line names the book it counts**: the claim book, the route book, the scheme book, the
packing book, the granularity book, the entry book, the partition book and the far-field book. The
reserved wording "recorded and not judged" and every count are unchanged.

## 5.1.1

**The generator's region-B Chebyshev evaluator reads an odd degree's top coefficient.** The
transcription of `ClenshawSplit` in `tools/gen_boys_coefficients.py` seeded its odd part at
`c[2 * m - 1]` with `m = deg / 2`; the kernel seeds at `c[2 * mo - 1]` with `mo = (deg + 1) / 2`,
which at an odd degree is the degree's own top coefficient, `c[deg]`. Every odd-degree Chebyshev fit
evaluated through the transcription was therefore one odd term short, and the delivered error
reported beside it was an overestimate. The fits the generator measures through this evaluator are
the region-B Chebyshev seed (degree 24) and the shipped region-A Chebyshev pieces read beside the
rational route (degrees 18 and 20), all even, where the two seeds are the same index; the committed
tables, the numerical contract and the entries are unchanged, and no emitted coefficient reads the
corrected value. A test, `tests/gen_boys_clenshaw_split_test.py`, now holds the evaluator to a
direct Chebyshev sum at 60 digits over odd and even degrees 0 through 64, relative `1e-12`;
`ctest` runs it as `boys-generator-clenshaw-split`.

## 5.1.0

**The accuracy gate can carry another library's documented claim as rows of its own book.** A build
configured with `BOYS_GATE_EXTERNAL_BOOST=ON` (OFF by default) measures Boost.Math's documented Airy
accuracy sentence against `boost::multiprecision::cpp_bin_float_100` at 100 decimal digits and adds
two rows to the same book a strict run judges. Both rows are exceeded at Boost 1.92; the CTest entry
`boys-external-boost-gate` asserts the rows, their audit cells, the reference route and the
non-zero exit. `CONTRIBUTING.md` documents the option and the commands.

**The numerical contract, the stored tables and the entries are those of 5.0.0.** The bound, the
fits and the generated headers are unchanged; the device and scalar lanes measure what they measured.

**The libint2 comparison note is removed from the 5.0.0 notes.** The comparator it described was
never carried in this tree, so the note pointed at something a consumer could not build.

**The region-B seed figures are corrected.** The docs described an earlier revision's seed: 19
Chebyshev coefficients and 12 rational ones, delivering `9.92e-15` and `4.46e-14`. This tree stores
25 and 13 — the Chebyshev seed at degree 24, the rational one a degree-4/8 numerator/denominator
pair — delivering `5.09e-17` and `1.69e-14`. Its bar is `2.57e-14`, the band maximum of the release's
`1e-13 · F_0(x)` contract, not the pre-release absolute `5e-14` the earlier text printed.

**The granularity figures are re-read from the committed gate run.** 1345 stored coefficients on the
shipped partition and 2650 on the rational route's narrow cut; an evaluation reads 19 to 25, against
the narrow cut's 11. The certification table, the scheme table's region-B row (degree 24, 25 stored,
bound `1.110e-16`), the run's book counts and its carrying fractions now state what
`tests/data/boys_accuracy_gate_run.txt` records.

**The single-precision lane's region-A stored count is corrected from 1067 to 1408.** Its measured
and bar columns are unchanged.

## 5.0.0

**The numerical contract is unchanged from 4.0.0.** The bound, the delivered figures, and the
committed reference grid are the same; the changes below are the API, the headers, and the records.

**The seam policy is renamed.** `boys::EvalPolicy<...>` is `boys::SeamPolicy<...>`. The name says
what the alias is: the seven names the build's seam header (`boys/boys_build_defaults.hpp`) states,
and not a class's own row, which is what a call that names no policy resolves to. The lane aliases
(`DefaultPolicyFp64`, `DefaultPolicyFp32`, `DefaultPolicyFp16`, `DefaultPolicyBf16`) keep their
names and are `SeamPolicy<>` at their lane's budget. A caller who wrote `EvalPolicy<>` writes
`SeamPolicy<>`; no other spelling moved.

**The accuracy accessors answer the contract at the cell asked.** `BoysAccuracyGuaranteed`,
`BoysAccuracyGuaranteedStated` and `DefaultGuarantee` take `(n, x)`, and their figure is the lane's
published form evaluated there: on the double lane the larger of `1e-13 · F_n(x)` and
`1e-13 · F_0(x)`, on the float lane the larger of `2^-22 · F_n(x)` and `1.5e-7`, plus the term the
lane's row publishes for the division form and the region-B member named. The measured absolute
figures – `5.5e-14` on the double lane, `1.5e-7` on the float lane – are the lane's documentation
(`BoysLaneContracts()`) and not the machine-readable promise, which is the cell's contract; a cell
outside the documented domain is refused with a reason. A figure that is a measurement now says so:
`AccuracyReading` carries `kMeasured` beside `kGuaranteed` and `kDelivered`, and the archive-free
header's bound is labelled with it. `BoysAccuracyDelivered` is unchanged: a delivered figure is a
swept maximum and not a function of the cell.

**`BoysFixedN`'s container overload spells its stride through `BoysStride{}`.** The `std::span`
overload in `boys/boys_span.hpp` took a bare `std::size_t` stride in the position where the pointer
entry takes the count, so the same position meant two things under one name; it now takes
`BoysStride{stride}` (default `BoysStride{}`, which is one). The pointer entry is unchanged, and a
count written in the container overload's stride position is a compile error rather than a stride
no size-check can see. The three container overloads also refuse a span whose extent arithmetic
would overflow, rather than admitting it.

**The CUDA lane is published as the CPU+GPU target.** `boys::boys-cuda` is one complete path with
its own figures: the device option probe measured its whole option space and the device accuracy
gate answers for it against the same committed reference grid. A build either carries the lane or
does not; there is no partial offload. The CPU-only path and the cluster path are the host targets,
as before.

**The archive-free accuracy header.** `boys/boys_accuracy_here.hpp` answers the eight lane figures
and each default-policy class's bound and delivered figure from the headers alone, with no archive
on the link line and no tool to run. It is not in `boys/boys.hpp`'s chain: a unit that includes the
front door does not pay for it.

**The coefficient tables are split by what a consumer uses.** The generated
`include/boys/boys_coefficients.hpp` used to define every stored array in one 16 MB header, parsed
by every translation unit that included the front door. It is now the master — metadata,
declarations and the seam the group headers share — and twenty-one group headers define the arrays,
one group per stored table. A call that names no policy parses the groups its class rows and the
seam select — nine groups, about 6.3 MB of tables, 6.5 MB with the master — in the scalar default;
a consumer that names another route, scheme,
partition or packing axis includes that group's header, before the front door, because it uses it;
a named policy without its header is a compile-time diagnostic naming the header.
`include/boys/boys_all.hpp`
opens every group. The values are bit-for-bit the
ones the monolith carried, and the entries run the same code. The generator and its manifest
(`tests/data/boys_coefficients_provenance.txt`) are committed beside them; `--check` verifies every
artifact and the manifest.

**A record's identity is its version and its content digests.** The accuracy gate's recorded run
and the option probe's report no longer carry a revision line. Each states the version it was taken
at and one digest per group of the files the program read, so a squash merge keeps the record's
identity and a checker compares content rather than history (`tools/record_stamp.py`).

## 4.0.0

**The double lane's accuracy contract is read against the ladder's first rung.** For every
`n <= 32` and `x >= 0` the error of a returned value is at or below the larger of `1e-13 · F_n(x)`
and `1e-13 · F_0(x)`. Releases before 4.0.0 carried absolute figures instead, the widest
`5.5e-14`. The change breaks a caller who pinned on that figure, and the new form is not
uniform read against the returned value: the value is held to `1e-13` of `F_n(x)` below the
region-C boundary and again above `x ≈ 93` at `n = 32`, and in between the delivered error reaches
140 % of the value at the worst cell, `n = 32, x = 31`. The float lane states the larger
of `2^-22 · F_n(x)` and the `1.5e-7` it already published, plus `1e-7` in the plain-reciprocal form;
the half lanes keep their own figures. `docs/specification.md#accuracy-contract` is the contract,
lane by lane, and it names the two combinations that hold the wider arm rather than the figure read
against `F_n(x)`.

**The coefficient file gains the uniform-grid tables** (`include/boys/boys_coefficients.hpp`): one
derived grid over `[0, 31.0)` of width `1/16` — 496 intervals — each order fitted at its interval's
own degree, cap 5, serving `FitGranularity::kUniform`. **The shipped partitions' tables are carried
beside the grid's rows, not replaced by them**: the file's growth is the uniform grid, and the rows
the coarsest and narrow partitions are read from are carried unchanged. What an unnamed call reaches
is its class's row rather than the seam's seven: every host double row in this build names the
uniform grid, read by Horner on the monomial form, while the seam's fallback (`SeamPolicy<>`) names
the narrow partition. The generator and its provenance record
(`tests/data/boys_coefficients_provenance.txt`) are committed beside them.

**The accuracy rung is not offered.** The axis traded accuracy for time, and the library does not
carry it: the slot the device handle reserves for it is read by no
entry.

**The shipped defaults are measured rather than assumed.** `boys-option-probe --emit-defaults`
writes a build's own winners, and `BOYS_BUILD_DEFAULTS` points a build at that header. The committed
defaults are one host's measured choices; each row names the run it came from, and a later run of
the same protocol on that host is the transcript `tests/data/boys_option_probe_report.txt`. The far
region's default representation is the bare asymptotic recurrence above the fitted grid's edge.

**Every option the policy space carries is reachable and stated.** Each combination either carries
its own measured bound or refuses to compile with a sentence saying why, and `README.md`'s "Which
entry do I call?" is the consumer's view of the surface.

### Platforms and tiers

x86-64 at the AVX2+FMA tier (the default) and at the portable scalar tier (`BOYS_ISA_AVX2=OFF`), on
Windows/MSVC and Linux (gcc, clang); arm64 at the scalar tier on Linux (gcc), Windows (MSVC) and
macOS. Optional: the fp16/bfloat16 seam (`BOYS_FP16_SEAM`, on by default), the C linkage surface,
the option probe, and the CUDA device lane (`BUILD_CUDA=ON`).

### What certifies a build of it

- `boys-accuracy-gate --strict` ends in its `PASS: every documented claim met at this revision`
  line at this release, and the run it records is `tests/data/boys_accuracy_gate_run.txt`: 33
  orders over 1797 arguments, whose double lane's worst cell sits at `0.288` of the bound, at
  `n = 32, x = 31`. (From 5.2.6 the line names the claim rows it judged and the registered
  claims.)
- `boys-cuda-accuracy-gate` answers for the device lane against the same committed reference grid,
  and the option probe and the device probe measure their whole spaces
  (`tests/data/boys_option_probe_report.txt`, `tests/data/boys_device_probe_report.txt`).

## Before 4.0.0

The tag `v1.1.4` predates this file.
