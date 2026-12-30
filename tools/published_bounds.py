#!/usr/bin/env python3
"""Keeps the published error bounds equal to the proved ones.

It proves the bound of every option from the coefficients in the headers (function_table.py, device_tables.py and
fit_bounds.py) and writes them, rounded upwards to two digits, into

    README.md                the bounds of each kind of option
    docs/accuracy.md         the same, and the bound of every fitted option
    tests/option_bounds.hpp  the bound to which the tests hold every fitted option

Usage: python3 tools/published_bounds.py           # exit code 1 if a file differs, or above the guarantee
       python3 tools/published_bounds.py --write   # writes them

CI runs the first line. A change that moves a bound therefore has to change the published tables, too.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import device_tables  # noqa: E402
import fit_bounds  # noqa: E402
import function_table  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent
FAMILIES = {"powers": "`kChebyshev`, `kHorner`", "chebyshev": "`kChebyshev`, `kSplitClenshaw`",
            "quotient": "`kRational`"}
PARTITIONS = {"uniform": "`kUniform`", "narrow": "`kNarrow`", "coarsest": "`kCoarsest`"}
DIVISIONS = {"exact": "`kExact`", "reciprocal": "`kReciprocal`", "refined": "`kRefinedReciprocal`"}
EXPONENTIALS = {"fast": "`kFast`", "library": "`kLibrary`"}
POWER = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def two_digits(value: float) -> tuple[int, int]:
    """The two digits of the value, rounded upwards, and the power of ten of the first one."""
    exponent = math.floor(math.log10(value))
    digits = math.ceil(value / 10.0 ** (exponent - 1) * (1 - 1e-12))
    return (digits, exponent) if digits < 100 else (10, exponent + 1)


def text_of(value: float) -> str:
    digits, exponent = two_digits(value)
    return f"{digits // 10}.{digits % 10}·10{str(exponent).translate(POWER)}"


def number_of(value: float) -> str:
    digits, exponent = two_digits(value)
    return f"{digits // 10}.{digits % 10}e{exponent}"


def table(head: list[str], rows: list[list[str]]) -> str:
    return "".join("| " + " | ".join(row) + " |\n" for row in [head, ["---"] * len(head), *rows])


class Bounds:
    """All proved bounds."""

    def __init__(self) -> None:
        self.table = {name: max(column) for name, column in
                      function_table.bounds(function_table.HEADER.read_text(encoding="utf-8")).items()}
        self.fits = fit_bounds.bounds()
        self.device = {name: max(column) for name, column in device_tables.bounds().items()}

    def fit(self, **wanted: str) -> float:
        """The largest bound of the fits that agree with what is given."""
        names = ("partition", "arithmetic", "family", "pack", "division", "exponential")
        return max(value for key, value in self.fits.items()
                   if all(key[names.index(name)] == text for name, text in wanted.items()))

    def kinds(self) -> str:
        t = self.table
        most = max(t["most digits, x < 106"], t["most digits, x >= 106"])
        rows = [["function table (default), x < 106", t["most digits, x < 106"], t["float, x < 106"],
                 t["device float, x < 106"]],
                ["every option, x ≥ 106", t["double, x >= 106"], t["float, x >= 106"], t["device float, x >= 106"]],
                ["fits, each order from its own (`Pack::kOrders`), x < 32",
                 *(self.fit(arithmetic=a, pack="orders") for a in ("fp64", "fp32", "device"))],
                ["fits, `Pack::kArguments` (recursion for `kNarrow` and `kCoarsest`), x < 32",
                 *(self.fit(arithmetic=a, pack="arguments") for a in ("fp64", "fp32", "device"))],
                # One rounding to single precision after the same arithmetic.
                ["`boys::MostDigits`, every x", most, (1 + most) * (1 + 2.0 ** -24) - 1,
                 max(t["device float, x < 106"], t["device float, x >= 106"])]]
        return table(["Proved bound, relative to F_n(x)", "double", "float, CPU", "float, CUDA"],
                     [[row[0], *map(text_of, row[1:])] for row in rows])

    def device_tables(self) -> str:
        names = {"fine grid, x < 60": "`Grid::kFine`, x < 60",
                 "fine grid, formula for x >= 60": "`Grid::kFine`, x ≥ 60",
                 "fine grid, table for x >= 60": "`Grid::kFine` with `LargeArguments::kTable`, x ≥ 60",
                 "even grid, table for x >= 106": "`Grid::kEven` with `LargeArguments::kTable`, x ≥ 106"}
        orders = {name: 24 if name.startswith("even") else 8 for name in names}
        return table(["Proved bound, relative to F_n(x)", "orders", "double, CUDA"],
                     [[text, f"0 to {orders[name]}", text_of(self.device[name])] for name, text in names.items()])

    def every_fit(self) -> str:
        rows = []
        for partition, width in PARTITIONS.items():
            for family, kind in FAMILIES.items():
                here = {"partition": partition, "arithmetic": "fp64", "family": family}
                if partition == "uniform":
                    # Every order has a fit of its own, without a division and an exponential.
                    rows.append([width, kind, "not used"] + [text_of(self.fit(**here))] * 4)
                    continue
                for exponential, name in EXPONENTIALS.items():
                    rows.append([width, kind, name, text_of(self.fit(**here, exponential=exponential, pack="orders"))]
                                + [text_of(self.fit(**here, exponential=exponential, pack="arguments", division=d))
                                   for d in DIVISIONS])
        double = table(["`Partition`", "`Route`, `Scheme`", "`Exponential`", "`kOrders`",
                        *(f"`kArguments`, {name}" for name in DIVISIONS.values())], rows)
        single = table(["`Partition`", "`Route`, `Scheme`", "CPU", "CUDA"],
                       [[width, kind, *(text_of(self.fit(partition=partition, family=family, arithmetic=a))
                                        for a in ("fp32", "device"))]
                        for partition, width in PARTITIONS.items() for family, kind in FAMILIES.items()])
        return (f"Double precision:\n\n{double}\n"
                f"Single precision. These are the largest bounds over `Pack`, `Division` and "
                f"`Exponential`.\n\n{single}")

    def header(self) -> str:
        """Partitions, families and settings in the sequence of the enumerations in options.hpp."""
        ways = [("orders", None), ("arguments", "exact"), ("arguments", "reciprocal"), ("arguments", "refined")]
        blocks = []
        for partition in ("coarsest", "narrow", "uniform"):
            families = []
            for family in ("powers", "chebyshev", "quotient"):
                entries = []
                for pack, division in ways:
                    for exponential in ("library", "fast"):
                        here = {"partition": partition, "arithmetic": "fp64", "family": family}
                        if partition != "uniform":
                            here |= {"pack": pack, "exponential": exponential}
                            here |= {"division": division} if division else {}
                        entries.append(number_of(self.fit(**here)))
                families.append("     {" + ", ".join(entries) + "}")
            blocks.append("    {\n" + ",\n".join(families) + ",\n    }")
        single = [["{" + ", ".join(number_of(self.fit(partition=partition, family=family, arithmetic=arithmetic))
                                   for family in ("powers", "chebyshev", "quotient")) + "}"
                   for partition in ("coarsest", "narrow", "uniform")] for arithmetic in ("fp32", "device")]
        doubles = ",\n".join(blocks)
        cpu, device = (", ".join(rows) for rows in single)
        return f"""#pragma once

/// \\file
/// The proved bound of every fitted option for x < 32, written by tools/published_bounds.py.

namespace options {{

// clang-format off
/// By partition, then Horner, split Clenshaw and quotients, then kOrders and kArguments with the three
/// divisions, each with the compiler's exponential and the library's.
inline constexpr double kFitBounds[3][3][8] = {{
{doubles},
}};

/// In single precision by partition and family, on the CPU and on a CUDA device.
inline constexpr double kFitBoundsF32[3][3] = {{{cpu}}};
inline constexpr double kFitBoundsDevice[3][3] = {{{device}}};
// clang-format on

}} // namespace options
"""


def with_block(path: pathlib.Path, name: str, content: str, text: str) -> str:
    """The text with the content between the two marks of that name."""
    begin, end = f"<!-- {name}: written by tools/published_bounds.py -->\n", f"<!-- end of {name} -->\n"
    if text.count(begin) != 1 or text.count(end) != 1:
        raise SystemExit(f"{path}: the marks of '{name}' are missing")
    before, rest = text.split(begin)
    return f"{before}{begin}\n{content}\n{end}{rest.split(end)[1]}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write the bounds into the files")
    write = parser.parse_args().write
    proved = Bounds()

    options = (REPO / "include" / "boys" / "options.hpp").read_text(encoding="utf-8")
    failed = False
    for arithmetic, name in (("fp64", "kRelativeBound"), ("fp32", "kRelativeBoundF32"),
                             ("device", "kRelativeBoundF32")):
        guarantee = float(re.search(rf"{name} = ([0-9.e-]+);", options)[1])
        if not proved.fit(arithmetic=arithmetic) <= guarantee:
            print(f"a fit is above the guarantee of {guarantee} ({arithmetic})", file=sys.stderr)
            failed = True
    for name, value in (("kFunctionTableBound", function_table.PUBLISHED),
                        ("kLargeArgumentBound", function_table.PUBLISHED_LARGE),
                        ("kFunctionTableBoundF32", function_table.PUBLISHED_F32),
                        ("kFineTableBound", device_tables.PUBLISHED_FINE),
                        ("kLargeTableBound", device_tables.PUBLISHED_LARGE)):
        found = re.search(rf"{name} = ([0-9.e-]+);", options)
        if found is None or float(found[1]) != value:
            print(f"{name} in options.hpp is not the value in function_table.py ({value})", file=sys.stderr)
            failed = True

    readme, accuracy, header = REPO / "README.md", REPO / "docs" / "accuracy.md", REPO / "tests" / "option_bounds.hpp"
    new = {readme: with_block(readme, "bounds", proved.kinds(), readme.read_text(encoding="utf-8")),
           accuracy: with_block(accuracy, "bounds of every fit", proved.every_fit(),
                                with_block(accuracy, "bounds of the device tables", proved.device_tables(),
                                           with_block(accuracy, "bounds", proved.kinds(),
                                                      accuracy.read_text(encoding="utf-8")))),
           header: proved.header()}
    for path, text in new.items():
        if path.is_file() and path.read_text(encoding="utf-8") == text:
            continue
        if write:
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {path.relative_to(REPO)}")
        else:
            print(f"{path.relative_to(REPO)} does not have the proved bounds. If the change is wanted, run "
                  "python3 tools/published_bounds.py --write and commit it.", file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
