# Entry digests, 5.3.5 against 5.3.6

`boys-entry-digest-report` prints one JSON line per runnable tier with the digest of every default
entry (`tests/entry_digest.hpp`). Each leg is built at both releases and the two outputs are
compared with `python tools/compare_entry_digests.py --before 5.3.5.jsonl --after 5.3.6.jsonl`.
A PATCH release must show every row equal.

| Build | Shape | Tier | fp16 seam | 5.3.5 | 5.3.6 |
| --- | --- | --- | --- | --- | --- |
| GCC 13.3.0 Release | dispatch | baseline | 1 | 19186abae85c238b | 19186abae85c238b |
| GCC 13.3.0 Release | dispatch | avx2 | 1 | 19186abae85c238b | 19186abae85c238b |
| GCC 13.3.0 Debug | dispatch | baseline | 1 | 19186abae85c238b | 19186abae85c238b |
| GCC 13.3.0 Debug | dispatch | avx2 | 1 | 19186abae85c238b | 19186abae85c238b |
| Clang 18.1.3 Release | dispatch | baseline | 1 | 19186abae85c238b | 19186abae85c238b |
| Clang 18.1.3 Release | dispatch | avx2 | 1 | 19186abae85c238b | 19186abae85c238b |
| Clang 18.1.3 Debug | dispatch | baseline | 1 | 19186abae85c238b | 19186abae85c238b |
| Clang 18.1.3 Debug | dispatch | avx2 | 1 | 19186abae85c238b | 19186abae85c238b |
| GCC 13.3.0 Release | compile-time AVX2 | avx2 | 1 | 19186abae85c238b | 19186abae85c238b |
| GCC 13.3.0 Release | compile-time scalar | baseline | 1 | 19186abae85c238b | 19186abae85c238b |
| MSVC 19.51 (release machine) | compile-time AVX2 | avx2 | 1 | 19186abae85c238b | 19186abae85c238b |
| MSVC 19.51 (release machine) | compile-time scalar | baseline | 1 | 19186abae85c238b | 19186abae85c238b |
| MSVC 19.51 (release machine) | dispatch | baseline | 1 | 19186abae85c238b | 19186abae85c238b |
| MSVC 19.51 (release machine) | dispatch | avx2 | 1 | 19186abae85c238b | 19186abae85c238b |

The Linux rows were measured on 5.3.4 and on the 5.3.6 code applied to 5.3.4; 5.3.5 changes no
source the digest reads. The MSVC rows were measured at 5.3.5 and 5.3.6 with the same driver in a
Release build; the four shapes agree. The dispatch legs use `BOYS_ISA_TIER_FORCING=ON` at 5.3.5 so
both tiers are read.
