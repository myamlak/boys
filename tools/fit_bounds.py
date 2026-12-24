#!/usr/bin/env python3
"""Proves an error bound for every fitted option from the coefficients in include/boys/fit_tables/.

[0, 32) is cut into slices, each inside one interval of the partition. On a slice, for every order:

1. The fit. The function, F_n(x) or exp(x) F_n(x), is replaced by its Taylor polynomial about the
   interval's centre with a bound for the rest. All its derivatives are integrals of one sign, so the
   rest is at most its size at one end of the interval. The difference to the stored polynomial is a
   polynomial again, and the sum of its coefficients' sizes about the slice's middle bounds it. For a
   quotient p / q the difference is (p - q f) / q.
2. Rounding in the fit, step by step, from the sizes of the coefficients.
3. The exponential, and the product with it.
4. The recursion F_l = (x F_(l+1) + exp(-x) / 2) / (l + 1/2). Both terms are positive, so the relative
   error of the sum is a weighted mean of theirs, and the weights are known at the slice's ends.

The bounds hold for processors with and without a fused multiply-add. They assume that the arithmetic
rounds to nearest and that the compiler's own exp() is right to two units in the last place.
Single precision on the CPU is this arithmetic in double precision, rounded once at the end. On a device it
is single precision with the last roundings of every step carried along.

Usage: python3 tools/fit_bounds.py       # prints the bounds, exit code 1 above the library's bound
"""

from __future__ import annotations

import math
import pathlib
import re
import sys
from concurrent.futures import ProcessPoolExecutor

from flint import arb, arb_poly, ctx, fmpq

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from function_table import boys  # noqa: E402

INCLUDE = pathlib.Path(__file__).resolve().parent.parent / "include" / "boys"
ctx.prec = 200
ORDERS = 33
END = 32
PARTITIONS = ("coarsest", "narrow", "uniform")
FAMILIES = ("chebyshev", "powers", "quotient")
#: Slices per interval, and the number of Taylor terms.
SLICES = {"coarsest": 64, "narrow": 16, "uniform": 4}
TERMS = {"coarsest": 34, "narrow": 22, "uniform": 14}
DOUBLE, FLOAT = 2.0 ** -53, 2.0 ** -24
#: More than all products of two roundings of one step in single precision, relative to the value.
SECOND = 1e-12
#: kLongestWay of boys/fits.hpp, and the relative errors of the stored 1 / (l + 1/2) in double precision.
LONGEST_WAY = int(re.search(r"kLongestWay = (\d+);", (INCLUDE / "fits.hpp").read_text(encoding="utf-8"))[1])
RECIPROCAL = [float(abs(fmpq(*(2 / (2 * l + 1)).as_integer_ratio()) * fmpq(2 * l + 1, 2) - 1)) * (1 + 1e-9)
              for l in range(ORDERS)]


def up(value: arb) -> float:
    """A double that is not below |value|."""
    return float(value.abs_upper()) * (1 + 2.0 ** -50)


def down(value: arb) -> float:
    """A double that is not above |value|."""
    return float(value.abs_lower()) * (1 - 2.0 ** -50)


class Table:
    """One header of coefficients."""

    def __init__(self, kind: str, name: str, family: str) -> None:
        text = (INCLUDE / "fit_tables" / f"{kind}_{name}_{family}.hpp").read_text(encoding="utf-8")

        def number(what: str) -> float:
            return float(re.search(rf"{what} = ([0-9.]+);", text)[1])

        def numbers(what: str) -> list[str]:
            return re.findall(r"[-+0-9.e]+", re.search(rf"{what}\[[^]]*\] = {{(.*?)}};", text, re.S)[1]
                              .replace("f", ""))
        self.terms, self.row = int(number("kTerms")), int(number("kRow"))
        self.top = int(number("kTop")) if family == "quotient" else None
        self.first = [int(v) for v in numbers("kFirstScaled")]
        values = [float(v) for v in numbers("kValues")]
        if kind == "fp32":
            import ctypes
            values = [ctypes.c_float(v).value for v in values]
        self.values = values

    def coefficients(self, interval: int, n: int) -> list[float]:
        at = interval * self.terms * self.row + n
        return [self.values[at + k * self.row] for k in range(self.terms)]


def powers_of_chebyshev(c: list[float]) -> arb_poly:
    before, now, total = arb_poly([1]), arb_poly([0, 1]), arb_poly([arb(c[0])])
    for v in c[1:]:
        total += now * arb(v)
        before, now = now, arb_poly([0, 2]) * now - before
    return total


def ball(value: arb_poly, at: arb) -> float:
    """A bound of |value| on the ball at."""
    return up(value(at))


class Rounding:
    """What the roundings add to a value at the arguments t of a ball. A rounded value of size v is off
    by at most u times the power of two at or below v. With carry the roundings of the last step are
    kept, so they add nothing, and every product and sum is one fused operation."""

    def __init__(self, unit: float, at: arb, carry: bool) -> None:
        self.u, self.at, self.carry, self.reach = unit, at, carry, min(1.0, up(at))

    def half(self, size: float) -> float:
        """Half a unit in the last place of a number of at most this size."""
        return 0.0 if size == 0.0 else self.u * 2.0 ** math.floor(math.log2(size * (1 + 1e-6)))

    def product(self, size: float) -> float:
        """The rounding of a product that a sum follows."""
        return 0.0 if self.carry else self.half(size)

    def horner(self, partial: list[arb_poly]) -> float:
        """partial[k] is c[k] + t (c[k + 1] + ...); the error of partial[0]."""
        sizes = [ball(p, self.at) for p in partial]
        error = 0.0
        for k in range(len(sizes) - 2, -1, -1):
            error *= self.reach
            if not (self.carry and k == 0):
                error += self.product(sizes[k + 1] * self.reach) + self.half(sizes[k])
        return error * (1 + 1e-6)

    def clenshaw(self, parts: tuple) -> float:
        """The even and the odd Chebyshev polynomials apart, in u = 2 t^2 - 1. An error of one step
        reaches the sum multiplied by one Chebyshev polynomial of t, so by at most one. With carry
        c_0 + c_1 t is apart and exact, and the odd steps begin with b_3."""
        # 2 t^2 is at most 2 and 2 t^2 - 1 at most 1 in size, so their roundings are at most u and u / 2;
        # 2 u is twice as far off.
        off = 2 * (self.product(2 - 1e-5) + self.u / 2)
        error = 0.0
        sums = []
        for steps in parts:
            sizes = [ball(p, self.at) for p, _ in steps]
            inner = [ball(p, self.at) for _, p in steps]
            for k in range(len(steps) - 1):
                error += (off * sizes[k + 1] + self.half(inner[k]) + self.product(2 * sizes[k + 1])
                          + self.half(sizes[k]))
            sums.append((sizes[0], sizes[1] if len(sizes) > 1 else 0.0, steps))
        (_, _, odd), (even, even_next, _) = sums
        right = even + even_next
        if self.carry:
            third, fifth = sums[0][:2]
            # 2 u - 1 is rounded once more, below 4 in size.
            error += (off + 2 * self.u) * third + self.half(3 * third + fifth) * self.reach
            error += off / 2 * even + self.half(right)
            return (error + self.half((3 * third + fifth) * self.reach + right)) * (1 + 1e-6)
        inner = ball(odd[0][0] - (odd[1][0] if len(odd) > 1 else 0), self.at)
        left = inner * self.reach
        error += self.half(inner) * self.reach + self.half(left) + self.half(left + self.first)
        error += off / 2 * even + self.half(even) + self.half(right)
        return (error + self.half(left + self.first + right)) * (1 + 1e-6)

    first = 0.0


def partial_sums(c: list[float]) -> list[arb_poly]:
    """c[k] + t (c[k + 1] + ...) for every k."""
    sums = [arb_poly([arb(c[-1])])]
    for v in reversed(c[:-1]):
        sums.append(arb_poly([arb(v)]) + arb_poly([0, 1]) * sums[-1])
    return sums[::-1]


def clenshaw_steps(c: list[float]) -> list[tuple[arb_poly, arb_poly]]:
    """The b_k of Clenshaw's rule over these coefficients, and c_k - b_(k + 2), as polynomials in t."""
    u2 = arb_poly([-2, 0, 4])
    steps, now, after = [], arb_poly([0]), arb_poly([0])
    for v in reversed(c):
        inner = arb_poly([arb(v)]) - after
        now, after = u2 * now + inner, now
        steps.append((now, inner))
    return steps[::-1]


def exponential(unit: float) -> float:
    """The relative error of the library's exp(-x) for x in [0, 32]."""
    text = (INCLUDE / ("fits.hpp" if unit == DOUBLE else "device.hpp")).read_text(encoding="utf-8")
    if unit == DOUBLE:
        head, tail = (arb(float(re.search(rf"kLn2{w} = ([-0-9.e]+);", text)[1]))
                      for w in ("Head", "Tail"))
        c = [float(v) for v in re.findall(r"[-0-9.e]+", re.search(
            r"kTerms\[11\] = \{(.*?)\};", text, re.S)[1])]
        sign = -1
    else:
        head, tail = arb(0.693147182464599609375), arb(-1.90465421212259e-09)
        for used in ("0.693147182f", "-1.90465421e-09f", "0.000198412701f", "0.00138888892f",
                     "0.00833333377f", "0.0416666679f", "0.166666672f"):
            assert used in text, used
        import ctypes
        c = [ctypes.c_float(1.0 / math.factorial(k)).value for k in range(8)]
        sign = 1
    top_k = 47
    # r is within half of ln 2 of zero, but for the rounding of x / ln 2.
    reach = 0.34657359 * (1 + 1e-5) + 1e-5
    # k times the head less x is exact: both are multiples of the last place of the smaller one, and
    # their difference is below 1/2. The tail's sum is rounded once, below 1/2, and without a fused
    # operation its product, which is tiny. Then what the two parts of ln 2 leave out.
    parts = up(head + tail - arb(2).log()) * top_k
    off = parts + unit * (0.25 + 2e-7)
    # The polynomial against exp, by the same sum of coefficients on 64 pieces.
    exact = arb_poly([arb(sign) ** k / arb(math.factorial(k)) for k in range(24)])
    difference = arb_poly([arb(v) for v in c]) - exact
    fit = 0.0
    for j in range(64):
        middle, half = arb(reach) * fmpq(2 * j - 63, 64), arb(reach) / 64
        local = difference(arb_poly([middle, half]))
        size = sum((v.abs_upper() for v in local.coeffs()), arb(0)) + arb(reach) ** 24 / math.factorial(24)
        fit = max(fit, up(size / (middle * sign - half).exp()))
    rounding = 0.0
    for j in range(-16, 16):
        at = arb(reach) * (arb(fmpq(2 * j + 1, 32)) + arb(0, fmpq(1, 32)))
        step = Rounding(unit, at, False)
        smallest = down((sign * at).exp())
        if unit == DOUBLE:
            rounding = max(rounding, step.horner(partial_sums(c)) / smallest)
        else:
            # 1 + beyond is kept in two parts, with beyond = r + (p r) r and p from its own steps.
            p = partial_sums(c[2:])
            product = ball(p[0], at) * step.reach
            inner = (step.horner(p) * step.reach + step.half(product)) * step.reach
            rounding = max(rounding, (inner + step.half(up(at.exp() - 1))) / smallest)
    return (fit + rounding + off) * 1.00001 + (unit if unit == DOUBLE else SECOND)


def interval(job: tuple[str, int]) -> dict:
    """The largest relative errors of one interval: {(kind of arithmetic, family, pack, exp): bound}."""
    name, i = job
    per_unit = {"coarsest": fmpq(1, 2), "narrow": fmpq(2), "uniform": fmpq(16)}[name]
    half = fmpq(1, 2) / per_unit
    centre = fmpq(2 * i + 1, 2) / per_unit
    terms, slices = TERMS[name], SLICES[name]
    at_centre = boys(arb(centre), ORDERS + terms)
    low, high = centre - half, centre + half
    at_low, at_high = boys(arb(low), ORDERS + terms), boys(arb(high), ORDERS + terms)
    growth, growth_high = arb(centre).exp(), arb(high).exp()
    taylor = {}
    for n in range(ORDERS):
        plain, scaled = [], []
        differences = list(at_centre[n:n + terms])
        factor = arb(1)
        for k in range(terms):
            plain.append(factor * (-1) ** k * at_centre[n + k])
            # The k-th derivative of exp(x) F_n(x) is exp(x) times the k-th difference F - F' ...
            scaled.append(factor * growth * differences[0])
            differences = [a - b for a, b in zip(differences, differences[1:])]
            factor = factor * arb(half) / (k + 1)
        taylor[n, 0] = (arb_poly(plain), up(factor * at_low[n + terms]))
        taylor[n, 1] = (arb_poly(scaled), up(factor * growth_high * at_high[n]))

    edges = [boys(arb(low + 2 * half * fmpq(j, slices)), ORDERS) for j in range(slices + 1)]
    result = {}
    for kind in ("fp64", "fp32"):
        for family in FAMILIES:
            table = TABLES[kind, name, family]
            first = table.first[i]
            stored, local_fit = [], []
            for n in range(ORDERS):
                c = table.coefficients(i, n)
                poly, rest = taylor[n, 1 if n >= first else 0]
                if family == "quotient":
                    p, q = arb_poly([arb(v) for v in c[:table.top + 1]]), arb_poly(
                        [arb(1)] + [arb(v) for v in c[table.top + 1:]])
                    steps = (partial_sums(c[:table.top + 1]), partial_sums([1.0] + c[table.top + 1:]))
                    stored.append((steps, p - q * poly, rest, q))
                else:
                    p = powers_of_chebyshev(c) if family == "chebyshev" else arb_poly([arb(v) for v in c])
                    steps = (({False: (clenshaw_steps(c[1::2]), clenshaw_steps(c[2::2])),
                               True: (clenshaw_steps(c[3::2]), clenshaw_steps(c[2::2]))}, abs(c[0]))
                             if family == "chebyshev" else partial_sums(c))
                    stored.append((steps, p - poly, rest, None))
            for j in range(slices):
                x_low, x_high = arb(low + 2 * half * fmpq(j, slices)), arb(low + 2 * half * fmpq(j + 1, slices))
                place = arb_poly([arb(fmpq(2 * j + 1, slices) - 1), arb(fmpq(1, slices))])
                at = arb(fmpq(2 * j + 1, slices) - 1) + arb(0, fmpq(1, slices))
                shares = [(min(1.0, up(x_high * edges[j + 1][l + 1] / (edges[j + 1][l] * (l + 0.5)))),
                           min(1.0, down(x_low * edges[j][l + 1] / (edges[j][l] * (l + 0.5)))))
                          for l in range(ORDERS - 1)]
                fits = {}
                for arithmetic, unit, carry in ((kind, DOUBLE, False), ("device", FLOAT, True)):
                    if arithmetic == "device" and kind != "fp32":
                        continue
                    rounding = Rounding(unit, at, carry)
                    errors = []
                    for n in range(ORDERS):
                        steps, difference, rest, q = stored[n]
                        # F falls and exp(x) F grows with x.
                        smallest = (down(x_low.exp() * edges[j][n]) if n >= first
                                    else down(edges[j + 1][n]))
                        largest = (up(x_high.exp() * edges[j + 1][n]) if n >= first
                                   else up(edges[j][n]))
                        off = up(sum((v.abs_upper() for v in difference(place).coeffs()), arb(0)))
                        if q is None:
                            error = (off + rest) / smallest
                            if family == "chebyshev":
                                rounding.first = steps[1]
                                error += rounding.clenshaw(steps[0][carry]) / smallest
                            else:
                                error += rounding.horner(steps) / smallest
                        else:
                            around = q(place).coeffs()
                            least = down(around[0] - sum((v.abs_upper() for v in around[1:]), arb(0)))
                            most = up(sum((v.abs_upper() for v in around), arb(0)))
                            error = (off / least + rest * most / least) / smallest
                            error += rounding.horner(steps[0]) / (least * smallest)
                            error += rounding.horner(steps[1]) / least
                            error += 0.0 if carry else unit
                        # t itself is exact but in the first quarter of the first interval.
                        if i == 0 and j < max(1, slices // 4):
                            error += unit / 2 * float(half) * largest / smallest
                        errors.append(error * (1 + 1e-6) + (SECOND if carry else 0.0))
                    fits[arithmetic] = errors
                for arithmetic, errors in fits.items():
                    carry = arithmetic == "device"
                    unit = FLOAT if carry else DOUBLE
                    final = FLOAT if arithmetic != "fp64" else 0.0
                    for exp_name, e in (("fast", EXP[unit]), ("library", 4 * DOUBLE)):
                        if carry and exp_name == "library":
                            continue
                        product = 0.0 if carry else unit
                        own = [errors[n] + (e + product if n >= first else 0.0) for n in range(ORDERS)]
                        key = (arithmetic, family, "orders", exp_name, "")
                        result[key] = max(result.get(key, 0.0), max(own) + final)
                        if name == "uniform":
                            continue
                        for division in ("exact", "reciprocal", "refined"):
                            # way[s] is the error of order l when it is s steps below a fit.
                            longest = ORDERS if carry else LONGEST_WAY
                            way = [own[ORDERS - 1]]
                            worst = way[0]
                            for l in range(ORDERS - 2, -1, -1):
                                # The share of x F_(l+1), which grows with x.
                                most, least = shares[l]
                                step = 0.0 if carry else 2 * unit
                                if not carry and division == "exact":
                                    step += unit
                                elif not carry and division == "reciprocal":
                                    step += unit + RECIPROCAL[l]
                                elif not carry:
                                    step += unit * (1 + 1e-9)
                                more = (1 - least) * e + step + (SECOND if carry else 0.0)
                                way = [own[l]] + [most * w + more for w in way[:longest]]
                                worst = max(worst, max(way))
                            key = (arithmetic, family, "arguments", exp_name, division)
                            result[key] = max(result.get(key, 0.0), worst + final)
    return result


TABLES = {(kind, name, family): Table(kind, name, family)
          for kind in ("fp64", "fp32") for name in PARTITIONS for family in FAMILIES}
EXP = {DOUBLE: exponential(DOUBLE), FLOAT: exponential(FLOAT)}


def bounds() -> dict[tuple[str, str, str, str, str, str], float]:
    """The bound of every option: {(partition, arithmetic, family, pack, division, exponential): bound}."""
    found: dict = {}
    with ProcessPoolExecutor() as pool:
        for name in PARTITIONS:
            count = {"coarsest": 16, "narrow": 64, "uniform": 512}[name]
            total: dict = {}
            for part in pool.map(interval, [(name, i) for i in range(count)], chunksize=max(1, count // 32)):
                for key, value in part.items():
                    total[key] = max(total.get(key, 0.0), value)
            for (arithmetic, family, pack, exp_name, division), value in sorted(total.items()):
                found[name, arithmetic, family, pack, division, exp_name] = value
    return found


def main() -> int:
    options = (INCLUDE / "options.hpp").read_text(encoding="utf-8")
    allowed = {"fp64": float(re.search(r"kRelativeBound = ([0-9.e-]+);", options)[1]),
               "fp32": float(re.search(r"kRelativeBoundF32 = ([0-9.e-]+);", options)[1])}
    print(f"exp(-x): fp64 {EXP[DOUBLE]:.2e}, fp32 on a device {EXP[FLOAT]:.2e}")
    failed = False
    for (name, arithmetic, family, pack, division, exp_name), value in bounds().items():
        bound = allowed["fp64" if arithmetic == "fp64" else "fp32"]
        failed |= not value <= bound
        print(f"{name:8s} {arithmetic:6s} {family:9s} {pack:9s} {division:10s} {exp_name:7s} "
              f"{value:.2e}{'' if value <= bound else '  ABOVE ' + str(bound)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
