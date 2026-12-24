#!/usr/bin/env python3
"""The values that tests/reference.cpp compares boys/reference.hpp with.

They come from another formula and another program: F_n(x) = gamma(n + 1/2, x) / (2 x^(n + 1/2)), with the
lower incomplete gamma function of Arb in 400 bits.

Usage:
  python3 tools/reference_values.py --write    # write tests/reference_values.hpp
  python3 tools/reference_values.py --check    # fail if it is not what --write writes
"""

import argparse
import pathlib
import sys

from flint import arb, ctx

PATH = pathlib.Path(__file__).resolve().parent.parent / "tests" / "reference_values.hpp"
ORDERS = (0, 1, 2, 4, 8, 15, 16, 24, 31, 32)
#: Small and large x, and both sides of the places where the library or the reference changes its formula.
ARGUMENTS = (0.0, 2.0**-40, 2.0**-7, 0.7, 2.0, 5.3, 11.9, 17.7, 31.9, 32.0, 47.1, 80.3, 105.9, 106.0, 199.9, 200.0,
             200.1, 333.3, 1e4, 2.0**31, 1e8)
ctx.prec = 400


def value(n: int, x: float) -> arb:
    if x == 0.0:
        return 1 / arb(2 * n + 1)
    order = arb(n) + arb(1) / 2
    return arb(x).gamma_lower(order) / (2 * arb(x) ** order)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write the header")
    parser.add_argument("--check", action="store_true", help="fail if the header differs")
    arguments = parser.parse_args()
    lines = ["#pragma once", "", "// Written by tools/reference_values.py. Do not edit.", "",
             "// F_n(x) = high + low, from Arb.", "struct Value {", "    double x;", "    int n;", "    double high;",
             "    double low;", "};", "", "// clang-format off", "inline constexpr Value kValues[] = {"]
    for x in ARGUMENTS:
        for n in ORDERS:
            exact = value(n, x)
            high = float(exact)
            if high > 1e-250:    # below, the second number would leave the range of a double
                lines.append(f"    {{{x.hex()}, {n}, {high.hex()}, {float(exact - arb(high)).hex()}}},")
    text = "\n".join([*lines, "};", "// clang-format on", ""])
    if arguments.write:
        PATH.write_text(text, encoding="utf-8", newline="\n")
    if arguments.check and PATH.read_text(encoding="utf-8") != text:
        print(f"{PATH.name} is not what --write writes", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
