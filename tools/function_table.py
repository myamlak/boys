#!/usr/bin/env python3
"""The table behind Route::kFunctionTable: write it, and prove the relative error bounds.

The table (include/boys/function_table_data.hpp) holds F_0(c)..F_39(c) at the centres c of 1696
intervals of width 1/16 over [0, 106), and the constants of the closed form above 106. Every entry is
the double nearest to the exact value.

The proof is a computation in interval arithmetic (Arb, through python-flint): every number it prints
is an upper bound and not a sample. It reads the numbers from the header the library compiles.

Below 106, for each interval and each order it bounds
  * the difference between the Taylor series and the sum the library adds up, over the whole
    interval;
  * the rounding of the table entries, of the steps and of every multiply and add.
The sum has six steps. The constants of its steps are not exactly 1/(16 k): they are chosen so that
the sum also carries almost all of the seventh and eighth terms of the series. One set of constants
serves every order and every interval, and the proof uses the constants as stored.
The offset t itself is exact, because the centre and the argument are within a factor of two of each
other or the argument is below 1/16, where the subtraction rounds by less than 2^-58.
From 106 on, it bounds the dropped part, the terms beyond the second in 1 - x y^2 (y is 1/sqrt(x) in
single precision), the last addition, and the rounding of what is carried into it.

It also bounds what Digits::kGuaranteed leaves out: from 106 on, the roundings of the plain products of
powers of 1/x, and below, the sum with three steps that a single-precision result on the CPU gets.

The same computation bounds the device's single-precision version (device.hpp): the table
rounded to float, three steps, and that header's closed form.

Assumptions: IEEE 754, rounding to nearest, division and sqrt correctly rounded in single precision,
one rounding per multiply-add in the float version, an argument that is a number of the working
precision, and a result that is a normal number.

Usage:
  python3 tools/function_table.py            # each order's bound
  python3 tools/function_table.py --check    # also fail on a wrong table or above the published figure
  python3 tools/function_table.py --write    # write the table
"""

from __future__ import annotations

import argparse
import ctypes
import math
import pathlib
import sys

from flint import arb, ctx, fmpq

REPO = pathlib.Path(__file__).resolve().parent.parent
HEADER = REPO / "include" / "boys" / "function_table_data.hpp"

ORDERS = 33
STEPS = 6
ROW = 40
END = 106
PER_UNIT = 16
INTERVALS = END * PER_UNIT
UNIT = arb(2) ** -53
UNIT32 = arb(2) ** -24
STEPS_F32 = 3

#: What the terms of the series are multiplied by, as 1 + the number; every other term is unchanged.
#: Found by minimising the largest relative difference over all orders and intervals.
TUNING = {1: 1.7608e-14, 3: -9.0876e-10, 5: 3.8932e-05}
TUNING_F32 = {2: 6.3623e-05}

#: The published figures (boys::kFunctionTableBound and kFunctionTableBoundF32).
PUBLISHED = 3.6e-16
PUBLISHED_F32 = 1.4e-7
#: boys::kLargeArgumentBound, and what the documentation says of single precision on the CPU.
PUBLISHED_LARGE = 7.5e-15
PUBLISHED_CPU_F32 = 6.9e-8


def boys(x: fmpq, top: int) -> list[arb]:
    """F_0(x)..F_top(x), enclosed: the series at the top order, then downward recurrence."""
    point = arb(x)
    decay = (-point).exp()
    total, term, k = arb(0), arb(1) / (2 * top + 1), 0
    while bool(2 * point > top + k) or not bool(term < total * arb(2) ** -190):
        total += term
        k += 1
        term *= 2 * point / (2 * top + 1 + 2 * k)
    ratio = 2 * point / (2 * top + 3 + 2 * k)
    total += arb(0, (term / (1 - ratio)).upper()) + term
    values = [arb(0)] * (top + 1)
    values[top] = decay * total
    for m in range(top, 0, -1):
        values[m - 1] = (2 * point * values[m] + decay) / (2 * m - 1)
    return values


def nearest(value: arb) -> float:
    """The double nearest to an enclosed number, which the enclosure must decide."""
    low, high = float(value.lower()), float(value.upper())
    candidate = float(value.mid())
    ulp = abs(candidate) * 2.0**-52
    error = abs(value - arb(candidate))
    if low != high and not bool(error < arb(ulp)):
        raise SystemExit("an enclosure is too wide to round")
    return candidate


def step_constants(steps: int, tuning: dict[int, float]) -> list[float]:
    """The factor from term k - 1 of the sum to term k, for k = 1..steps, times 1 / t."""
    exact = [fmpq(1)] + [1 + fmpq(*tuning.get(k, 0.0).as_integer_ratio())
                         for k in range(1, steps + 1)]
    return [nearest(arb(exact[k] / exact[k - 1] / (PER_UNIT * k))) for k in range(1, steps + 1)]


def constants() -> tuple[list[float], list[float]]:
    """Gamma(n + 1/2) / 2, each a double and what it leaves out, relative."""
    gamma, rest, value = [], [], arb.pi().sqrt() / 2
    for n in range(ROW):
        stored = nearest(value)
        gamma.append(stored)
        rest.append(float((value / arb(stored) - 1).mid()))
        value *= fmpq(2 * n + 1, 2)
    return gamma, rest


def table() -> list[float]:
    values: list[float] = []
    for i in range(INTERVALS):
        values += [nearest(v) for v in boys(fmpq(2 * i + 1, 2 * PER_UNIT), ROW - 1)]
    return values


def listed(values: list[float], indent: str = "    ") -> str:
    lines, line = [], indent
    for v in values:
        text = f"{v:.17g}"
        text += "" if "e" in text or "." in text else ".0"
        if len(line) + len(text) + 1 > 100:
            lines.append(line.rstrip())
            line = indent
        line += text + ", "
    lines.append(line.rstrip().rstrip(","))
    return "\n".join(lines)


def listed_f32(values: list[float]) -> str:
    return "    " + ", ".join(f"{ctypes.c_float(v).value:.9g}f" for v in values)


def header(gamma: list[float], rest: list[float], values: list[float]) -> str:
    return f"""#pragma once

/// \\file
/// Generated by tools/function_table.py --write; do not edit. The table and the constants of
/// function_table.hpp.

#include <cstddef>

// clang-format off
/// \\cond
namespace boys {{

/// The orders served are 0..{ORDERS - 1}.
inline constexpr std::size_t kSeriesOrders = {ORDERS};

/// F_0..F_{ROW - 1} at the centre of each interval: kSeriesSteps orders above the highest served, and one more so
/// that every row starts on a multiple of four doubles.
inline constexpr std::size_t kSeriesRow = {ROW};

/// The table covers [0, {END}); from there the closed form is the value to within 2^-55.
inline constexpr double kSeriesEnd = {END}.0;

/// Row i, for i below {INTERVALS}, holds F_0(c)..F_{ROW - 1}(c) at c = (i + 1/2) / {PER_UNIT}. The two rows after
/// them hold Gamma(n + 1/2) / 2 for n = 0..{ROW - 1} and what each of those leaves out, relative.
inline constexpr std::size_t kSeriesGamma = {INTERVALS * ROW};
inline constexpr std::size_t kSeriesGammaRest = {(INTERVALS + 1) * ROW};
inline constexpr std::size_t kSeriesTableSize = {(INTERVALS + 2) * ROW};

/// The steps of the sum below {END}: term k of the sum is term k - 1 times t kSeriesStep[k - 1], where t is
/// 16 (c - x).
inline constexpr int kSeriesSteps = {STEPS};
inline constexpr double kSeriesStep[kSeriesSteps] = {{
{listed(step_constants(STEPS, TUNING))}}};

/// The same for a result in single precision: for the arithmetic of a CUDA device in single precision, and for
/// that of the CPU in double precision.
inline constexpr int kSeriesStepsF32 = {STEPS_F32};
inline constexpr float kSeriesStepF32[kSeriesStepsF32] = {{
{listed_f32(step_constants(STEPS_F32, TUNING_F32))}}};
inline constexpr double kSeriesStepShort[kSeriesStepsF32] = {{
{listed(step_constants(STEPS_F32, TUNING_F32))}}};

alignas(64) inline constexpr double kSeriesTable[kSeriesTableSize] = {{
{listed(values + gamma + rest)}}};

}} // namespace boys
/// \\endcond
// clang-format on
"""


def array(text: str, name: str) -> list[float]:
    body = text[text.index(name + "["):]
    body = body[body.index("{") + 1:body.index("};")]
    return [float(v.strip().rstrip("f")) for v in body.split(",")]


def up(value: arb) -> float:
    """A double at or above an enclosed number."""
    return float(value.upper()) * (1 + 1e-12)


def largest_on_interval(coefficients: list[arb]) -> arb:
    """An upper bound of |c_0 + c_1 u + c_2 u^2 + ...| for u in [-1, 1]: the sum of the sizes of the
    polynomial's Chebyshev coefficients."""
    in_chebyshev = [arb(0)] * len(coefficients)
    for k, c in enumerate(coefficients):
        for j in range(k // 2 + 1):
            m = k - 2 * j
            share = c * math.comb(k, j) * arb(2) ** (1 - k)
            in_chebyshev[m] += share / 2 if m == 0 else share
    return sum((abs(c) for c in in_chebyshev), arb(0))


def near_bound(values: list[float], unit: arb, constants_: list[float]) -> list[float]:
    """Per order, the largest relative error over [0, 106) in arithmetic of one rounding unit."""
    steps = len(constants_)
    beyond = steps + 4  # the first term of the series whose size alone is counted
    half = arb(1) / 2   # the largest |t|
    # Term k of the sum and of the series at |t| = 1/2, without the function value.
    summed, series = [arb(1)], [arb(1)]
    for k in range(1, beyond + 1):
        summed.append(summed[-1] * half * arb(constants_[k - 1]) if k <= steps else arb(0))
        series.append(series[-1] * half / (PER_UNIT * k))
    worst = [0.0] * ORDERS
    low = boys(fmpq(0), ORDERS + beyond)
    for i in range(INTERVALS):
        centre = boys(fmpq(2 * i + 1, 2 * PER_UNIT), ORDERS + beyond)
        high = boys(fmpq(i + 1, PER_UNIT), ORDERS + beyond)
        row = values[i * ROW:(i + 1) * ROW]
        # t is exact from the second interval on; below it, |x| <= 1/16 and the subtraction rounds by
        # at most half a unit of t.
        t_error = half * unit if i == 0 else arb(0)
        stored = [abs(arb(row[k]) - centre[k]) for k in range(ROW)]
        for n in range(ORDERS):
            size = arb(row[n + steps])
            error = stored[n + steps]
            for k in range(steps, 0, -1):
                # a <- a (t c_k) + F_(n+k-1): t c_k rounds once, and the product once more where the
                # tier does not fuse.
                step = half * arb(constants_[k - 1])
                step_error = t_error * arb(constants_[k - 1]) + step * unit * 1.0001
                product = size * step
                error = error * (step + step_error) + size * step_error
                error += unit * (product + error)
                size = product + arb(row[n + k - 1])
                error += stored[n + k - 1]
                error += unit * (size + error)
            truncation = largest_on_interval(
                [(summed[k] - series[k]) * centre[n + k] for k in range(beyond)])
            truncation += series[beyond] * low[n + beyond]
            # F_n falls with x, so F_n at the upper end is the smallest value. The error is judged
            # against F_n at the same argument: the last addition's size is F_n itself, and the rest
            # is divided by the smallest value.
            last = unit * (size + error)
            at_end = (error - last + truncation) / high[n]
            total = at_end * (1 + unit) + unit * 1.0001
            worst[n] = max(worst[n], up(total))
        low = high
    return worst


def far_bound(gamma: list[float], rest: list[float]) -> list[float]:
    """Per order, the largest relative error from 106 on.

    The kernel holds 1/x^(n + 1/2) as a + left. Relative to a, `size` bounds left and `error` what
    a + left misses; every constant below that counts roundings is at or above their number.
    """
    # y = 1/sqrt(x) in single precision: the rounded argument counts half, the root and the quotient
    # one unit each, and the square doubles the sum, so |1 - x y^2| < 5.01 * 2^-24.
    e = arb("5.01") * arb(2) ** -24
    exact = arb.pi().sqrt() / 2

    def powers(order: arb, second: arb) -> tuple[arb, arb]:
        """The size of (1 - e)^-order - 1, and the error of its first two terms as computed."""
        size = order * e + second * e * e
        left_out = 1 / (1 - e) ** order - 1 - size
        return size, left_out + 5 * UNIT * size

    size4, error4 = powers(arb(4), arb(10))
    # z^4 is a rounded product of two rounded squares: 3 roundings, each kept.
    rest4 = 3 * UNIT * (1 + 4 * UNIT)
    error4 += 4 * UNIT * (size4 + rest4) + size4 * rest4
    size4 += rest4

    worst = []
    point = arb(END)
    for n in range(ORDERS):
        j = n % 4
        half = arb(fmpq(2 * j + 1, 2))
        size, error = powers(half, half * (half + 1) / 2)
        kept = 3 * UNIT * (1 + 4 * UNIT)
        error += 4 * UNIT * (size + kept) + size * kept
        size = (size + kept) * (1 + 2 * UNIT) + UNIT * (1 + 4 * UNIT)
        error = error * (1 + 2 * UNIT) + 4 * UNIT * size

        for _ in range(n // 4):
            new = size * (1 + size4) + size4 + UNIT
            error = error * (1 + size4) + error4 * (1 + size) + 5 * UNIT * new
            size = new * (1 + 4 * UNIT)
            error = error * (1 + 4 * UNIT)

        value = exact
        for k in range(1, n + 1):
            value *= fmpq(2 * k - 1, 2)
        constant = abs((value / arb(gamma[n]) - 1) - arb(rest[n]))
        order = arb(fmpq(2 * n + 1, 2))
        dropped = point.gamma_upper(order) / order.gamma()
        # Gamma's own rest is at most UNIT; its product with left is not in the sum.
        total = error + constant + dropped + UNIT * size + 5 * UNIT * (size + UNIT)
        total = (total + UNIT * (1 + size)) / (1 - 2 * size)
        worst.append(up(total))
    return worst


def short_far_bound(gamma: list[float], end: int = END, orders: int = ORDERS) -> list[float]:
    """Per order, the largest relative error from `end` on of the plain products of powers of 1/x."""
    # 1/x is one rounding away. Its square root halves that and adds one, or, corrected from single
    # precision, has one and terms of third order below 2^-60. The same holds for 1/x there.
    by = (1 + UNIT) * (1 + arb(2) ** -59) - 1
    root = (1 + by) * (1 + UNIT / 2) - 1
    one = 1 + UNIT
    worst = []
    point = arb(end)
    value = arb.pi().sqrt() / 2
    # The CUDA version multiplies by 1/x once for each order, the CPU by powers of it.
    by2 = (1 + by) ** 2 * one
    powers = [arb(1), (1 + by) * one, by2 * one, by2 * (1 + by) * one * one]
    by4 = by2**2 * one
    for n in range(orders):
        if n > 0:
            value *= fmpq(2 * n - 1, 2)
        grouped = (1 + root) * powers[n % 4] * (by4 * one) ** (n // 4)
        single = (1 + root) * ((1 + by) * one) ** n
        constant = 1 + abs(arb(gamma[n]) / value - 1)
        order = arb(fmpq(2 * n + 1, 2))
        dropped = point.gamma_upper(order) / order.gamma()
        worst.append(max(up((product * constant * one - 1 + dropped) / (1 - dropped))
                         for product in (grouped, single)))
    return worst


def far_bound_f32() -> list[float]:
    """Per order, the largest relative error of TableFar for float (device.hpp).

    It holds the value as p + rest. Relative to p, `size` bounds rest and `error` what p + rest
    misses; the constants count roundings and are at or above their number.
    """
    u = UNIT32
    # The root and the quotient count one unit each, and the square doubles them.
    e = arb("4.01") * u
    # What the first two terms of (1 - e)^-1/2 leave out, and e as computed.
    left_out = 1 / (1 - e).sqrt() - 1 - e / 2
    error = left_out + 6 * u * u + 6 * u * u
    # The product's own rest, the constant's and half of e; three roundings of their sum, and the
    # constant's second part is rounded once.
    size = (2 * u + e / 2) * (1 + 4 * u)
    error += 4 * u * size + u * u
    worst = []
    point = arb(END)
    for n in range(ORDERS):
        if n > 0:
            # s = (n - 1/2) / x as a value and a rest of two units, which misses five units squared.
            new = (size + 3 * u) * (1 + 4 * u)
            error = error * (1 + 3 * u) + 5 * u * u * (1 + size) + 2 * u * size + 3 * u * new
            size = new
        order = arb(fmpq(2 * n + 1, 2))
        dropped = point.gamma_upper(order) / order.gamma()
        total = (error + dropped + u * (1 + size)) / (1 - 2 * size)
        worst.append(up(total))
    return worst


def bounds(text: str) -> dict[str, list[float]]:
    """The largest relative errors for each order, from the numbers in the header's text."""
    values = array(text, "kSeriesTable")
    cut = INTERVALS * ROW
    values, gamma, rest = values[:cut], values[cut:cut + ROW], values[cut + ROW:]
    single = [float(ctypes.c_float(v).value) for v in values]
    steps = array(text, "kSeriesStep")
    steps_f32 = [ctypes.c_float(v).value for v in array(text, "kSeriesStepF32")]
    steps_short = array(text, "kSeriesStepShort")
    short_far = short_far_bound(gamma)

    def rounded(column: list[float]) -> list[float]:
        """The same after one more rounding, to single precision."""
        return [up((1 + arb(v)) * (1 + UNIT32) - 1) for v in column]

    return {"most digits, x < 106": near_bound(values, UNIT, steps),
            "most digits, x >= 106": far_bound(gamma, rest),
            "device float, x < 106": near_bound(single, UNIT32, steps_f32),
            "device float, x >= 106": far_bound_f32(),
            "double, x >= 106": short_far,
            "float, x < 106": rounded(near_bound(values, UNIT, steps_short)),
            "float, x >= 106": rounded(short_far)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write the table's header")
    parser.add_argument("--check", action="store_true",
                        help="fail on a wrong table or above the published figure")
    arguments = parser.parse_args()
    ctx.prec = 200

    if arguments.write:
        HEADER.write_text(header(*constants(), table()), encoding="utf-8", newline="\n")
        print(f"wrote {HEADER.relative_to(REPO)}")

    text = HEADER.read_text(encoding="utf-8")
    values = array(text, "kSeriesTable")
    cut = INTERVALS * ROW
    values, gamma, rest = values[:cut], values[cut:cut + ROW], values[cut + ROW:]

    if arguments.check and (gamma, rest, values) != (*constants(), table()):
        print(f"{HEADER.name} is not what --write writes", file=sys.stderr)
        return 1

    steps = array(text, "kSeriesStep")
    steps_f32 = [ctypes.c_float(v).value for v in array(text, "kSeriesStepF32")]
    steps_short = array(text, "kSeriesStepShort")

    if arguments.check and (steps, steps_f32, steps_short) != (
            step_constants(STEPS, TUNING),
            [ctypes.c_float(v).value for v in step_constants(STEPS_F32, TUNING_F32)],
            step_constants(STEPS_F32, TUNING_F32)):
        print(f"{HEADER.name} is not what --write writes", file=sys.stderr)
        return 1

    columns = list(bounds(text).values())

    def upward(value: float) -> str:
        """Three decimals, rounded up."""
        text = f"{value:.3e}"
        mantissa, exponent = text.split("e")
        return text if float(text) >= value else f"{float(mantissa) + 0.001:.3f}e{exponent}"

    print("        double, most digits     float, CUDA device      double      float, CPU")
    print("order" + "   x < 106     x >= 106 " * 2 + "   x >= 106 " + "   x < 106     x >= 106 ")
    for n in range(ORDERS):
        print(f"{n:5d}" + "".join(f"   {upward(column[n])}" for column in columns))

    failed = False
    figures = [("double, most digits", PUBLISHED, columns[0] + columns[1]),
               ("float on a CUDA device", PUBLISHED_F32, columns[2] + columns[3]),
               (f"double, x >= {END}", PUBLISHED_LARGE, columns[4]),
               ("float on the CPU", PUBLISHED_CPU_F32, columns[5] + columns[6])]
    for name, published, column in figures:
        worst = max(column)
        print(f"largest relative error, every order 0..{ORDERS - 1}, {name}: {upward(worst)}")
        if arguments.check and worst > published:
            print(f"above the published {published}", file=sys.stderr)
            failed = True

    if failed:
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
