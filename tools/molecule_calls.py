#!/usr/bin/env python3
"""Writes the calls of the Boys function that the repulsion integrals of a molecule need.

    python3 tools/molecule_calls.py --write calls.txt
    python3 tools/molecule_calls.py --write calls.txt --together 64
    python3 tools/molecule_calls.py --write calls.txt --molecule my.xyz --basis my_basis.gbs

An integral over four contracted Gaussian shells a, b, c and d needs F_0(x) to F_n(x) for every combination of
their primitive functions. Here n is the sum of the four angular momenta, and x = p q / (p + q) |P - Q|^2, where p
and P are the exponent and the centre of the product of the functions of a and b, and q and Q those of c and d.
This script takes shell quartets of the molecule at random, each with the same probability, and writes n and x
for all of their combinations that are not negligible. So the file has the orders and arguments of a real
calculation in their real proportions, and no integral program is needed.

The file is for the option probe and for tools/compare_libraries.py (--calls-file of both). Without --molecule and
--basis the molecule is a water dimer in the basis set cc-pV5Z, both in tools/molecules/. The format of a basis
set file is that of the program Gaussian, which https://www.basissetexchange.org writes for most basis sets.
"""

import argparse
import math
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
BOHR = 0.529177210903  # angstrom
LETTERS = "SPDFGHIKL"
HIGHEST = 32
SEED = 20261225


def read_molecule(path):
    """The atoms of an xyz file: (symbol, position in bohr)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        sys.exit(f"{path} is empty")
    try:
        count = int(lines[0].strip())
    except ValueError:
        sys.exit(f"{path}: the first line is not an atom count")
    if count < 1 or len(lines) < 2 + count:
        sys.exit(f"{path}: the declared atom count does not match the coordinates")
    atoms = []
    for line in lines[2:2 + count]:
        fields = line.split()
        if len(fields) < 4:
            sys.exit(f"{path}: \"{line}\" is not an atom and three coordinates")
        symbol, *position = fields[:4]
        try:
            atoms.append((symbol.capitalize(), tuple(float(each) / BOHR for each in position)))
        except ValueError:
            sys.exit(f"{path}: \"{line}\" has a coordinate that is not a number")
    return atoms


def read_basis(path):
    """{symbol: [(angular momentum, [(exponent, coefficient), ...]), ...]}"""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text and not text.startswith("!"):
            lines.append(text)
    basis = {}
    shells = None
    at = 0
    while at < len(lines):
        words = lines[at].split()
        at += 1
        if words[0] == "****":
            shells = None
        elif shells is None:
            shells = basis.setdefault(words[0].lstrip("-").capitalize(), [])
        else:
            if len(words) < 2:
                sys.exit(f"{path}: \"{lines[at - 1]}\" is not a shell header")
            kinds, count = words[0].upper(), int(words[1])
            if len(words) > 2 and float(words[2]) != 1.0:
                sys.exit(f"{path}: shell scale factors other than 1.00 are not supported")
            if len(lines) - at < count:
                sys.exit(f"{path}: a shell has fewer rows than its count")
            rows = [[float(each.upper().replace("D", "E")) for each in line.split()] for line in lines[at:at + count]]
            at += count
            for column, kind in enumerate(kinds, 1):  # SP stands for two shells with the same exponents
                shells.append((LETTERS.index(kind), [(row[0], row[column]) for row in rows if row[column] != 0.0]))
    return basis


def shell_pairs(atoms, basis, least):
    """For each pair of shells: the sum of the angular momenta, and p, P and the size of each product.

    The size is about the integral of the absolute value of the product. The product is a Gaussian function
    around P, and there the distance to the centre of a function is |P - A|, give or take the width of the product.
    """
    shells = []
    for symbol, position in atoms:
        if symbol not in basis:
            sys.exit(f"the basis set has no functions for {symbol}")
        for l, primitives in basis[symbol]:
            odd = math.prod(range(1, 2 * l, 2))
            shells.append((l, position, [(a, abs(c) * (2.0 * a / math.pi) ** 0.75 * (4.0 * a) ** (l / 2) / math.sqrt(odd))
                                         for a, c in primitives]))
    pairs = []
    for i, (la, at_a, functions_a) in enumerate(shells):
        for lb, at_b, functions_b in shells[:i + 1]:
            distance = math.dist(at_a, at_b)
            products = []
            for a, ca in functions_a:
                for b, cb in functions_b:
                    p = a + b
                    size = (ca * cb * math.exp(-a * b / p * distance ** 2) * (math.pi / p) ** 1.5
                            * (b / p * distance + math.sqrt(la / (2.0 * p))) ** la
                            * (a / p * distance + math.sqrt(lb / (2.0 * p))) ** lb)
                    if size > least:
                        products.append((p, tuple((a * u + b * v) / p for u, v in zip(at_a, at_b)), size))
            if products:
                pairs.append((la + lb, products))
    return pairs


def quartet_calls(first, second, threshold):
    """The arguments of a shell quartet. Left out are products that repel each other by less than the threshold."""
    found = []
    for p, at_p, size_p in first:
        for q, at_q, size_q in second:
            rho = p * q / (p + q)
            x = rho * math.dist(at_p, at_q) ** 2
            f = math.sqrt(math.pi / (4.0 * x)) * math.erf(math.sqrt(x)) if x > 1e-8 else 1.0
            if size_p * size_q * 2.0 * math.sqrt(rho / math.pi) * f > threshold:
                found.append(x)
    return found


def calls(pairs, count, threshold):
    """(order, arguments) of random shell quartets, until there are count arguments."""
    rng = random.Random(SEED)
    total = 0
    empty = 0
    while total < count:
        i, j = int(rng.random() * len(pairs)), int(rng.random() * len(pairs))
        if i > j:  # each unordered pair once, and all with the same probability
            continue
        x = quartet_calls(pairs[i][1], pairs[j][1], threshold)
        if x:
            empty = 0
            total += len(x)
            yield pairs[i][0] + pairs[j][0], x
        else:
            empty += 1
            if empty > 10000 and total == 0:
                sys.exit("no shell quartet contributes above --threshold; lower it")


def collected(quartets, together):
    """The same arguments in calls of a fixed number, as in a program that collects quartets of the same order."""
    waiting = {}
    for order, x in quartets:
        store = waiting.setdefault(order, [])
        store += x
        while len(store) >= together:
            yield order, store[:together]
            del store[:together]
    yield from ((order, store) for order, store in sorted(waiting.items()) if store)


def describe(found):
    total = sum(len(x) for _, x in found)
    orders = {}
    for order, x in found:
        orders[order] = orders.get(order, 0) + len(x)
    print(f"{total} arguments in {len(found)} calls")
    print("order  " + "".join(f"{order:6d}" for order in sorted(orders)))
    print("%      " + "".join(f"{100.0 * orders[order] / total:6.1f}" for order in sorted(orders)))
    ends = (0.0, 1e-3, 1.0, 12.0, 32.0, 106.0, 1000.0, math.inf)
    print("x from " + "".join(f"{end:7g}" for end in ends[:-1]))
    shares = [sum(low <= each < high for _, x in found for each in x) for low, high in zip(ends, ends[1:])]
    print("%      " + "".join(f"{100.0 * share / total:7.1f}" for share in shares))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("--write", required=True, type=pathlib.Path, metavar="FILE", help="where the calls go")
    add("--molecule", type=pathlib.Path, default=HERE / "molecules" / "water_dimer.xyz", help="an xyz file, in angstrom")
    add("--basis", type=pathlib.Path, default=HERE / "molecules" / "cc-pv5z.gbs", help="a basis set in the format of Gaussian")
    add("--count", type=int, default=100000, help="the number of arguments (default %(default)s)")
    add("--together", type=int, metavar="N", help="N arguments of the same order in each call, as in a program that collects "
        "them; the last calls can be shorter. Without it, a call has the arguments of one shell quartet")
    add("--threshold", type=float, default=1e-12, help="estimated contributions below it, in hartree, are left out (default "
        "%(default)s)")
    arguments = parser.parse_args()
    if arguments.count < 1 or (arguments.together is not None and arguments.together < 1):
        parser.error("--count and --together are at least 1")
    if not math.isfinite(arguments.threshold) or arguments.threshold <= 0.0:
        parser.error("--threshold is a positive finite number")
    pairs = shell_pairs(read_molecule(arguments.molecule), read_basis(arguments.basis), arguments.threshold * 1e-3)
    if not pairs:
        parser.error("no primitive product is above the threshold; check the molecule, the basis set and --threshold")
    highest = 2 * max(order for order, _ in pairs)
    if highest > HIGHEST:
        parser.error(f"the basis set needs the order {highest}, and the library ends at {HIGHEST}")
    found = list(calls(pairs, arguments.count, arguments.threshold))
    if arguments.together:
        found = list(collected(found, arguments.together))
    with open(arguments.write, "w", encoding="utf-8", newline="\n") as file:
        for order, x in found:
            file.writelines(f"{order} {each!r}\n" for each in x)
            file.write("\n")
    describe(found)
    return 0


if __name__ == "__main__":
    sys.exit(main())
