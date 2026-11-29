#!/usr/bin/env python3
"""The two carried tiers are two sets of object files: every function either defines is its own.

WHAT IT CHECKS. A dispatch build compiles the library's bodies twice, once per tier, and links
both into one image. A name defined by both tiers is one symbol in that image: the linker keeps
whichever definition it met first, so the tier the processor selected is not the tier whose body
runs, and on a machine without AVX2 the merged choice is an illegal instruction. The per-tier
inline namespace token exists to give every tier-varying definition its own mangled name; this
tool is the regression test for that property - it reads the symbol table of each tier's object
files and asserts two things about the functions they define.

  (a) No first-party function name is defined by both tiers. The literal allowlist below
      (HALF_MEMBERS) is empty since 5.3.6, and it stays the place a reviewed exception would be
      named: the observed shared set must equal it.
  (b) Every external function a tier's objects define carries that tier's own token
      (`isa_avx2` or `isa_baseline`) in its mangled name - standard-library and C-runtime
      functions included. Since 5.3.6 a tier body reaches the standard library only through
      tokenized helpers (`kernel::BitCast`, `IsInf`, `ExpF`, `SqrtF`, `FmaF`), reads tables
      through compile-time pointers (`detail::kDataOf`), moves half bits through the tokenized
      codec, and names the guard's refusals instead of defining them. So an untokenized function
      in a tier object is a body that escaped the token: one the linker may merge with another
      tier's - or with a program's own copy at its own flags - and run on a processor it was not
      compiled for. Before 5.3.6 these names were reported and not asserted, on the reasoning
      that the token cannot be applied to them; the answer is that they can be made absent, and
      they are.

What is reported and not asserted: data names. The coefficient tables are tier-independent - both
copies come from the same header and hold the same bytes, so the linker's choice between them
changes nothing that executes, and token-namespacing them would put a second copy of every table
in the image - and the guard's registry is one object by design.

The names are read in the platform's own form and never demangled: a token is part of the mangled
name, and a demangler that drops or reorders namespaces would hide exactly the difference this
check reads. A tier object with no symbol table is a failure and not a pass: a check over nothing
has found nothing.

Two symbol-table readers are supported, the ones this tree's own build-facts probe uses:

    python tools/check_tier_symbols.py --check --mode msvc-dump --tool link.exe \\
        --baseline base1.obj base2.obj --avx2 avx1.obj avx2.obj
    python tools/check_tier_symbols.py --check --mode nm --tool nm \\
        --baseline base1.o base2.o --avx2 avx1.o avx2.o
    python tools/check_tier_symbols.py ...                    # report only

`msvc-dump` runs `<tool> -dump -symbols` (link.exe carries dumpbin's dump mode on every MSVC
install) and reads the COFF symbol table: a symbol with a section index and the External storage
class is defined, a function is the `()`-marked record, and an `UNDEF` record is a reference and
not a definition. `nm` runs `<tool> --defined-only -g`: an uppercase type is a definition, `T`/`W`
are functions and `D`/`B`/`R`/`S`/`G`/`V`/`C` are data.

Exit status: 0 when both assertions hold, or when --check was not asked for; 1 when either does
not, and 1 when an object cannot be read or holds no symbols.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

# One COFF symbol record: index, value, where it lives, what it is, its storage class, its name.
# A record with a section index and the External storage class is a definition; `UNDEF` is a
# reference, and a `Static` or `Label` record is not an external name at all.
MSVC_SYMBOL = re.compile(
    r"^\s*[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(UNDEF|SECT[0-9A-Fa-f]+|ABS)\s+"
    r"notype(\s+\(\))?\s+(External|WeakExternal|Static|Label)\s+\|\s+(\S+)")

# One nm line: address, type, name. A line without an address is still a symbol.
NM_SYMBOL = re.compile(r"^\s*(?:[0-9A-Fa-f]+)?\s*([A-Za-z?])\s+(\S+)\s*$")

NM_FUNCTIONS = "TW"
NM_DATA = "DBRSGVCu"

# The first-party functions this check accepts as defined by both tiers, each with the reason it
# cannot carry the tier token. Empty: tier bodies convert halves through
# detail::HalfCodec<kernel::TierTag>, whose instantiation carries the token, so no member of the
# public half-format wrappers is odr-used by tier code, and an entry here would be reported stale
# by the equality rule below.
#
# The set is asserted by equality, not by membership: the observed shared set must equal the
# entries whose wrapper type this build compiles. A type is compiled when a symbol carrying its
# class name is defined by either tier set; a toolchain with std::float16_t has no wrapper class
# and so expects no entry. An entry whose type is compiled while the name is not shared is a
# stale allowlist and fails the same way a new shared name does.
HALF_MEMBERS: dict[str, tuple[str, str]] = {}

# The tier tokens, as they appear in a mangled name: the Itanium ABI spells a namespace as its
# length and name (`8isa_avx2`), MSVC as `isa_avx2@`; the substring is common to both.
TIER_TOKENS = {"baseline": "isa_baseline", "avx2": "isa_avx2"}

# Functions a compiler generates on its own and no source names, admitted in a tier object with
# the reason each is harmless there. Matched as exact names. A name added here is reviewed like a
# change to a body; the MSVC legs are recorded in docs/records/tier-symbols-5.3.6.md.
COMPILER_GENERATED: dict[str, str] = {
    "__clang_call_terminate": "Clang's noexcept landing pad at -O0: a frame push and two calls "
    "(__cxa_begin_catch, std::terminate), fixed by the compiler, with no instruction the tier "
    "flags select; any copy the linker keeps runs on every x86-64 processor",
    "??_H@YAXPEAX_K1P6APEAX0@Z@Z": "MSVC's vector-constructor iterator helper, generated for an "
    "array of non-trivial elements: it calls a constructor through a function pointer and selects "
    "no instruction the tier flags change; no source names it and any copy runs on every x86-64 "
    "processor",
}

# How a compiled wrapper type is recognised: its class name inside a mangled boys symbol. The
# names above are the MSVC manglings; a non-MSVC toolchain that compiles the wrapper (it has no
# std::float16_t) spells them differently, so the check fails rather than passing silently, and
# its spellings belong here once such a build registers the test.
HALF_TYPE_MARKERS = {"F16": "F16@boys@@", "Bf16": "Bf16@boys@@"}


class Symbols:
    """One tier's defined external names, split into functions and data."""

    def __init__(self, functions: set[str], data: set[str]) -> None:
        self.functions = functions
        self.data = data

    def names(self) -> set[str]:
        return self.functions | self.data


def read_msvc(tool: str, path: Path) -> Symbols:
    completed = subprocess.run([tool, "-dump", "-symbols", str(path)],
                               capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"{path.name}: {tool} -dump -symbols exited "
                           f"{completed.returncode}: {completed.stderr.strip()[:300]}")
    functions: set[str] = set()
    data: set[str] = set()
    for line in completed.stdout.splitlines():
        match = MSVC_SYMBOL.match(line)
        if not match:
            continue
        section, is_function, storage, name = match.groups()
        if section == "UNDEF" or storage not in ("External", "WeakExternal"):
            continue
        (functions if is_function else data).add(name)
    return Symbols(functions, data)


def read_nm(tool: str, path: Path) -> Symbols:
    completed = subprocess.run([tool, "--defined-only", "-g", str(path)],
                               capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"{path.name}: {tool} --defined-only -g exited "
                           f"{completed.returncode}: {completed.stderr.strip()[:300]}")
    functions: set[str] = set()
    data: set[str] = set()
    for line in completed.stdout.splitlines():
        match = NM_SYMBOL.match(line)
        if not match:
            continue
        kind, name = match.groups()
        if kind in NM_FUNCTIONS:
            functions.add(name)
        elif kind in NM_DATA:
            data.add(name)
    return Symbols(functions, data)


READERS = {"msvc-dump": read_msvc, "nm": read_nm}


def object_paths(spelled: list[str]) -> list[Path]:
    """The object files one argument names.

    A test command hands a member's `$<TARGET_OBJECTS:...>` as ONE argument holding the list
    separated by semicolons, because the generator expression is expanded inside the argument and
    not into new arguments; a person copying the command out of the test file gets the same form.
    Both spellings name the same set, so both are read here.
    """
    paths = [Path(part) for argument in spelled for part in argument.split(";") if part]
    return paths


def read_tier(reader, tool: str, paths: list[Path]) -> Symbols:
    """The union of every object's defined names, with a tool failure leaving through."""
    functions: set[str] = set()
    data: set[str] = set()
    for path in paths:
        symbols = reader(tool, path)
        functions |= symbols.functions
        data |= symbols.data
    return Symbols(functions, data)


def is_first_party(name: str) -> bool:
    """Whether the mangled name names this library: the token is a boys namespace, and a
    standard-library or C-runtime definition carries none."""
    return "boys" in name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="exit non-zero when a first-party function name is defined by both "
                             "tiers")
    parser.add_argument("--mode", choices=sorted(READERS), required=True,
                        help="how to read an object's symbol table")
    parser.add_argument("--tool", required=True,
                        help="the symbol-table reader: link.exe for msvc-dump, nm for nm")
    parser.add_argument("--baseline", nargs="+", required=True,
                        help="the baseline tier's object files")
    parser.add_argument("--avx2", nargs="+", required=True,
                        help="the vector tier's object files")
    arguments = parser.parse_args()

    baseline_paths = object_paths(arguments.baseline)
    vector_paths = object_paths(arguments.avx2)
    reader = READERS[arguments.mode]
    try:
        baseline = read_tier(reader, arguments.tool, baseline_paths)
        vector = read_tier(reader, arguments.tool, vector_paths)
    except RuntimeError as failure:
        print(f"check_tier_symbols: {failure}")
        return 1

    if not baseline.names() or not vector.names():
        print("check_tier_symbols: a tier object set yielded no defined external names "
              f"(baseline {len(baseline.names())}, vector {len(vector.names())}); a check over "
              "nothing is not a pass")
        return 1

    print(f"check_tier_symbols: baseline {len(baseline_paths)} objects, "
          f"{len(baseline.functions)} functions and {len(baseline.data)} data names")
    print(f"check_tier_symbols: vector {len(vector_paths)} objects, "
          f"{len(vector.functions)} functions and {len(vector.data)} data names")

    untokenized = {tier: sorted(name for name in symbols.functions
                                if TIER_TOKENS[tier] not in name
                                and name not in COMPILER_GENERATED)
                   for tier, symbols in (("baseline", baseline), ("avx2", vector))}
    for tier, names in untokenized.items():
        print(f"check_tier_symbols: {len(names)} {tier} functions carry no {TIER_TOKENS[tier]} "
              "token")
        for name in names:
            print(f"  untokenized {tier} function: {name}")

    shared_functions = sorted(name for name in baseline.functions & vector.functions
                              if is_first_party(name))
    shared_data = sorted(name for name in baseline.data & vector.data
                         if is_first_party(name))
    shared_other = sorted((baseline.names() & vector.names())
                          - set(shared_functions) - set(shared_data))

    print(f"check_tier_symbols: {len(shared_data)} first-party data names are defined by both "
          "tiers (reported, not asserted: the tier-independent tables hold identical bytes, and "
          "the one guard registry is an inline object the linker merges)")
    print(f"check_tier_symbols: {len(shared_other)} names outside this project are defined by "
          "both tiers (each is also an untokenized function or a data name, counted above)")

    # The allowlist is the assertion, not a filter: the observed set must equal the entries whose
    # wrapper type this build compiles, so a new shared name and a stale entry are both loud.
    every_name = baseline.names() | vector.names()
    compiled_types = {type_name for type_name, marker in HALF_TYPE_MARKERS.items()
                      if any(marker in name for name in every_name)}
    expected = {name for name, (type_name, _) in HALF_MEMBERS.items()
                if type_name in compiled_types}

    observed = set(shared_functions)
    shared_allowed = sorted(observed & set(HALF_MEMBERS))
    unexpected = sorted(observed - set(HALF_MEMBERS))
    stale = sorted(expected - observed)

    if shared_allowed:
        print(f"check_tier_symbols: {len(shared_allowed)} first-party function names are shared "
              "by both tiers and allowlisted (the public half-format wrappers)")
        for name in shared_allowed:
            print(f"  allowlisted: {name} - {HALF_MEMBERS[name][1]}")

    any_untokenized = any(untokenized.values())
    if any_untokenized:
        print("FAIL: a tier object defines a function outside its tier's token; such a function "
              "is one the linker may merge with another tier's copy, or with a program's own, and "
              "run on a processor it was not compiled for")

    if unexpected or stale:
        for name in unexpected:
            print(f"  unexpected shared function: {name}")
        for name in stale:
            print(f"  stale allowlist entry: {name} - its wrapper type is compiled in this "
                  "build but the two tiers no longer share this definition")
        print(f"FAIL: the shared first-party function set does not equal the allowlist "
              f"({len(observed)} shared, {len(expected)} expected); a shared name the linker can "
              "choose between is the failure the token exists to prevent, and an allowlist that "
              "has drifted is a check that no longer checks")
        return 1 if arguments.check else 0

    if any_untokenized:
        return 1 if arguments.check else 0

    if not observed:
        print(f"PASS: the tiers share no first-party function name and every defined function "
              f"carries its tier's token ({len(baseline.functions)} baseline against "
              f"{len(vector.functions)} vector functions)")
        return 0

    print(f"PASS: the shared first-party function set equals the allowlist "
          f"({len(shared_allowed)} shared, every one a public half-wrapper member)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
