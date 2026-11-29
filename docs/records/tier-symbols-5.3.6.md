# Tier symbols at 5.3.6

`boys-tier-symbols` (`tools/check_tier_symbols.py`) on a dispatch build: every function defined by
`boys-tier-baseline` or `boys-tier-avx2` carries that tier's token, `isa_baseline` or `isa_avx2`.
`HALF_MEMBERS` is empty; `COMPILER_GENERATED` admits one name, Clang's `-O0` landing pad
`__clang_call_terminate`, whose four instructions no tier flag selects. The data symbols the two objects share are reported, not judged: they are
the tier-independent tables in `boys::detail`, read and never executed.

| Leg | Compiler | Build | 5.3.5 | 5.3.6 |
| --- | --- | --- | --- | --- |
| Linux x86-64 | GCC 13.3.0 | Release | PASS (one untokenized function, `AppendPackedBackends`, allowlisted) | PASS, 0 untokenized |
| Linux x86-64 | GCC 13.3.0 | Debug | FAIL (12 `F16`/`Bf16` members outside the MSVC-spelled allowlist, plus the `std` and table helpers) | PASS, 0 untokenized |
| Linux x86-64 | Clang 18.1.3 | Release | PASS | PASS, 0 untokenized |
| Linux x86-64 | Clang 18.1.3 | Debug | not run | PASS, 0 untokenized outside `COMPILER_GENERATED` |
| Windows x64 | MSVC (release machine) | Release, Debug | to be recorded on the release machine | to be recorded on the release machine |
