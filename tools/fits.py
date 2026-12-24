#!/usr/bin/env python3
"""The coefficients of the fitted options: write them, and check the headers against this program.

Every fit covers one interval of [0, 32) and one order n. The intervals of a partition are equally
wide, 2 (coarsest), 1/2 (narrow) or 1/16 (uniform), and on each of them t = 2 (x - centre) / width runs
from -1 to 1. A fit is a polynomial in t or a quotient of two polynomials that agrees with its
function at the Chebyshev points of the interval.

The function is F_n(x), or exp(x) F_n(x) from a certain order on: F_n of a high order falls almost as
fast as exp(-x), so exp(x) F_n hardly changes, and a fit of the same length is accurate relative to
the value itself. The first such order of each interval is stored with the coefficients; it is the one
that makes the largest error bound of the interval smallest.

Usage:
  python3 tools/fits.py --write    # write include/boys/fit_tables/
  python3 tools/fits.py --check    # fail if a header is not what --write writes
"""

from __future__ import annotations

import argparse
import ctypes
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

from flint import arb, arb_mat, ctx, fmpq

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from function_table import boys  # noqa: E402

FOLDER = pathlib.Path(__file__).resolve().parent.parent / "include" / "boys" / "fit_tables"
ORDERS = 33
END = 32
ctx.prec = 240

#: Of each partition: intervals per unit of x, and per precision the polynomial's degree and the
#: degrees of the quotient's numerator and denominator.
PARTITIONS = {
    "coarsest": (fmpq(1, 2), {"double": (13, 6, 5), "float": (8, 4, 3)}),
    "narrow": (fmpq(2), {"double": (9, 4, 4), "float": (4, 3, 1)}),
    "uniform": (fmpq(16), {"double": (6, 4, 2), "float": (3, 2, 1)}),
}


def points(count: int) -> list[arb]:
    return [(arb.pi() * (2 * j + 1) / (2 * count)).cos() for j in range(count)]


def polynomial(values: list[arb]) -> tuple[list[arb], list[arb]]:
    """The interpolating polynomial through the values at points(len(values)): its Chebyshev
    coefficients and its coefficients of 1, t, t^2, ..."""
    count = len(values)
    chebyshev = []
    for k in range(count):
        total = sum((v * (arb.pi() * k * (2 * j + 1) / (2 * count)).cos()
                     for j, v in enumerate(values)), arb(0))
        chebyshev.append(total * (1 if k == 0 else 2) / count)
    before, now = [arb(1)], [arb(0), arb(1)]
    powers = [arb(0)] * count
    for k in range(count):
        for i, c in enumerate(before):
            powers[i] += chebyshev[k] * c
        following = [arb(0)] + [2 * c for c in now]
        for i, c in enumerate(before):
            following[i] -= c
        before, now = now, following
    return chebyshev, powers


def denominator(values: list[arb], top: int, bottom: int) -> list[arb]:
    """q_1..q_bottom (q_0 = 1) of the quotient through the values at the points."""
    at = points(top + bottom + 1)
    rows = [[t ** k for k in range(top + 1)] + [-v * t ** k for k in range(1, bottom + 1)]
            for t, v in zip(at, values)]
    solved = arb_mat(rows).solve(arb_mat([[v] for v in values]))
    return [solved[i, 0] for i in range(top + 1, top + bottom + 1)]


def horner(c: list[arb], t: arb) -> arb:
    total = arb(0)
    for v in reversed(c):
        total = total * t + v
    return total


def rounded(value: arb, kind: str) -> float:
    v = float(value.mid())
    return ctypes.c_float(v).value if kind == "float" else v


def fit_interval(
        job: tuple[str, str, int]) -> tuple[dict, dict, dict]:
    """All fits of one interval: the first order of exp(x) F_n, the coefficients [family][k][order],
    and for each family the largest relative error, the fit's at test points plus an estimate of
    what rounding adds."""
    name, kind, i = job
    per_unit, degrees = PARTITIONS[name]
    degree, top, bottom = degrees[kind]
    unit = 2.0 ** (-24 if kind == "float" else -53)
    half = arb(fmpq(1, 2) / per_unit)
    centre = arb(fmpq(2 * i + 1, 2) / per_unit)
    tests = [arb(fmpq(j, 16)) for j in range(-16, 17)]
    known = {}

    def functions(t: arb) -> list[list[arb]]:
        key = float(t)
        if key not in known:
            x = centre + half * t
            plain = boys(x, ORDERS - 1)
            growth = x.exp()
            known[key] = [plain, [growth * v for v in plain]]
        return known[key]

    poly_values = [functions(t) for t in points(degree + 1)]
    ratio_values = [[functions(t) for t in points(count + bottom + 1)]
                    for count in (top - 1, top, top + 1)]
    top_values = [functions(t) for t in points(top + 1)]
    test_values = [functions(t) for t in tests]
    kinds = []
    for scaled in (0, 1):
        if scaled and name == "uniform":
            break
        fits = []
        for n in range(ORDERS):
            chebyshev, powers = polynomial([v[scaled][n] for v in poly_values])
            stored = [[rounded(c, kind) for c in family] for family in (chebyshev, powers)]
            smallest = min(float(v[scaled][n]) for v in test_values)
            exact = [v[scaled][n] for v in test_values]
            errors = [0.0] * 2
            for t, f in zip(tests, exact):
                a = arb(0)
                x = t.acos() if abs(float(t)) < 1 else (arb(0) if float(t) > 0 else arb.pi())
                for k, c in enumerate(stored[0]):
                    a += c * (x * k).cos()
                b = horner([arb(c) for c in stored[1]], t)
                for j, value in enumerate((a, b)):
                    errors[j] = max(errors[j], abs(float((value / f - 1).mid())))
            # What rounding adds, estimated by the size of the coefficients against the value.
            size = sum(abs(c) for c in stored[1]) / smallest
            # Clenshaw's rule has more steps, whose roundings add up to about twice as much.
            bounds = [errors[0] + 2 * size * unit, errors[1] + size * unit]
            # A quotient through the points can have a zero of its denominator close by. The
            # denominators of quotients with other numerators serve as well, since the numerator is
            # fitted again; the best one is taken.
            best = None
            for count, values in enumerate(ratio_values, top - 1):
                q = [rounded(c, kind) for c in
                     denominator([v[scaled][n] for v in values], count, bottom)]
                whole = [arb(1)] + [arb(c) for c in q]
                # The numerator is fitted to the rounded denominator, so that rounding it costs
                # nothing.
                _, p = polynomial([v[scaled][n] * horner(whole, t)
                                   for t, v in zip(points(top + 1), top_values)])
                p = [rounded(c, kind) for c in p]
                below = [float(horner(whole, t)) for t in tests]
                if min(below) <= 0:
                    continue
                error = max(abs(float((horner([arb(c) for c in p], t) / arb(d) / f - 1).mid()))
                            for t, d, f in zip(tests, below, exact))
                size = max(sum(abs(c) for c in p) / (d * float(f)) + (1 + sum(abs(c) for c in q)) / d
                           for d, f in zip(below, exact))
                if best is None or error + size * unit < best[0]:
                    best = (error + size * unit, p + q)
            fits.append((stored + [best[1]], bounds + [best[0]]))
        kinds.append(fits)
    first, families, worst = {}, {}, {}
    for j, family in enumerate(("chebyshev", "powers", "quotient")):
        first[family] = ORDERS
        if len(kinds) == 2:
            first[family] = min(range(ORDERS + 1),
                                key=lambda s: max([kinds[0][n][1][j] for n in range(s)]
                                                  + [kinds[1][n][1][j] for n in range(s, ORDERS)]))
        chosen = [kinds[1 if n >= first[family] else 0][n] for n in range(ORDERS)]
        length = len(chosen[0][0][j])
        families[family] = [[chosen[n][0][j][k] for n in range(ORDERS)] for k in range(length)]
        worst[family] = max(chosen[n][1][j] for n in range(ORDERS))
    return first, families, worst


def text_of(value: float, kind: str) -> str:
    if kind == "float":
        text = f"{value:.9g}"
        return (text if "e" in text or "." in text else text + ".0") + "f"
    text = f"{value:.17g}"
    return text if "e" in text or "." in text else text + ".0"


def header(name: str, kind: str, family: str, results: list) -> str:
    per_unit, degrees = PARTITIONS[name]
    degree, top, bottom = degrees[kind]
    row = 40 if kind == "float" else 36
    precision = "Fp32" if kind == "float" else "Fp64"
    struct = f"{precision}{name.capitalize()}{family.capitalize()}"
    lines, line = [], "   "
    for _, families, _ in results:
        for column in families[family]:
            for v in column + [0.0] * (row - ORDERS):
                text = " " + text_of(v, kind) + ","
                if len(line) + len(text) > 100:
                    lines.append(line)
                    line = "   "
                line += text
    lines.append(line.rstrip(","))
    count = len(results[0][1][family])
    shape = (f"    static constexpr int kTop = {top};\n    static constexpr int kBottom = {bottom};\n"
             if family == "quotient" else f"    static constexpr int kDegree = {degree};\n")
    route = "kRational" if family == "quotient" else "kChebyshev"
    scheme = "kSplitClenshaw" if family == "chebyshev" else "kHorner"
    what = {"chebyshev": "the Chebyshev polynomials T_0..T_degree",
            "powers": "the powers of t from 0 up",
            "quotient": "the numerator's powers of t from 0 up, then the denominator's from 1 up"}[family]
    first = ", ".join(str(r[0][family]) for r in results)
    body = "\n".join(lines)
    wrapped, current = [], "       "
    for item in first.split(", "):
        if len(current) + len(item) + 2 > 98:
            wrapped.append(current)
            current = "       "
        current += f" {item},"
    wrapped.append(current.rstrip(","))
    first = "\n".join(wrapped)
    first_comment = ("    /// From this order on the interval's fits are those of exp(x) F_n(x).\n"
                     if name != "uniform" else "    /// Not used while kSomeScaled is false.\n")
    return f"""#pragma once

/// \\file
/// Generated by tools/fits.py --write; do not edit. One coefficient of every order stands together:
/// kValues[(i * kTerms + k) * kRow + n] belongs to interval i, term k and order n. The terms are
/// those of {what}.

#include "boys/fits.hpp"

// clang-format off
/// \\cond
namespace boys::fit_tables {{

struct {struct} {{
    using Real = {kind};
    static constexpr int kIntervals = {len(results)};
    static constexpr double kPerUnit = {float(per_unit.p) / float(per_unit.q)};
    static constexpr int kTerms = {count};
    static constexpr int kRow = {row};
{shape}    static constexpr bool kSomeScaled = {"true" if name != "uniform" else "false"};
{first_comment}    static constexpr int kFirstScaled[kIntervals] = {{
{first}}};
    alignas(64) static constexpr {kind} kValues[kIntervals * kTerms * kRow] = {{
{body}}};
}};

template <> struct Of<{kind}, Route::{route}, Partition::k{name.capitalize()}, Scheme::{scheme}> {{
    using Type = {struct};
}};

}} // namespace boys::fit_tables
/// \\endcond
// clang-format on
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write the headers")
    parser.add_argument("--check", action="store_true", help="fail on a header that differs")
    arguments = parser.parse_args()
    failed = False
    with ProcessPoolExecutor() as pool:
        for name, (per_unit, _) in PARTITIONS.items():
            for kind in ("double", "float"):
                count = int(END * per_unit)
                results = list(pool.map(fit_interval, [(name, kind, i) for i in range(count)],
                                        chunksize=max(1, count // 32)))
                for family in ("chebyshev", "powers", "quotient"):
                    print(f"{kind:6s} {name:8s} {family:9s} largest relative error, rounding included, "
                          f"{max(r[2][family] for r in results):.1e}")
                    path = FOLDER / f"{'fp32' if kind == 'float' else 'fp64'}_{name}_{family}.hpp"
                    text = header(name, kind, family, results)
                    if arguments.write:
                        FOLDER.mkdir(exist_ok=True)
                        path.write_text(text, encoding="utf-8", newline="\n")
                    if arguments.check and path.read_text(encoding="utf-8") != text:
                        print(f"{path.name} is not what --write writes", file=sys.stderr)
                        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
