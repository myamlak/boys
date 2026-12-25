#!/usr/bin/env python3
"""Compares this library with other ones: the time and the largest errors, on this machine.

    python3 tools/compare_libraries.py --into ../boys-comparison
    python3 tools/compare_libraries.py --into ../boys-comparison --cuda
    python3 tools/compare_libraries.py --into ../boys-comparison --mine my_library.hpp

It downloads the other libraries into the folder of --into, always the same versions, compiles all of them
into one program with the same compiler options, runs it, and writes there

    report.md      tables of the times and errors, with the machine, the compiler and the versions
    times.csv      one line for each time
    errors.csv     one line for each error
    integrals.csv  the errors in integrals, on the CPU

(report-cuda.md and so on for a CUDA device). No other library becomes a part of this repository, and the
downloaded sources keep their own licenses (docs/comparing.md#licenses).
The first tables are for the calls of a real calculation, those of tools/molecule_calls.py if no other file is
given with --calls-file. docs/comparing.md explains how the comparison is made and how to add a library.

It needs Linux or WSL on x86-64, git, and GCC; nvcc for --cuda.
"""

import argparse
import concurrent.futures
import csv
import datetime
import math
import os
import pathlib
import platform
import shlex
import shutil
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
HERE = REPO / "tools" / "compare"

# The versions that are compared: a repository and a commit of it, with its tag if it has one.
SOURCES = {
    "fabo": ("https://github.com/LXYan2333/fabo", "028a6f4e2ac1d5ceb281427af3ab9b232b0c8d75", ""),
    "highway": ("https://github.com/google/highway", "2607d3b5b0113992fe84d3848859eae13b3b52c1", "1.4.0"),
    "libint2": ("https://github.com/evaleev/libint", "71967695fafd2170bb4577f87deddcfe5cbdb2f7", "v2.14.1"),
    "libcint": ("https://github.com/sunqm/libcint", "ab88a545c5799f45a2bcc720551eda2c43039f0f", "v6.2.1"),
    "libintx": ("https://github.com/ValeevGroup/LibintX", "dd5bb8b9536c913afea3260a1ef68dae4ce1dc0e", ""),
    "eigen": ("https://gitlab.com/libeigen/eigen", "3147391d946bb4b6c68edd901f2add6ac1f31f8c", "3.4.0"),
}
# What each choice of --libraries needs, its header in tools/compare/, its types for an order known when
# compiling and for one known at run time, and the highest order it has.
LIBRARIES = {
    "fabo": (["fabo", "highway"], "fabo.hpp", ["compare::Fabo<kOrder>"],
             ["compare::AtRunTime<compare::FaboOneTable, 24>"], 24),
    "published": (["fabo", "highway"], "published.hpp",
                  ["compare::VikhamarRepisky<kOrder>", "compare::Laikov<kOrder>"],
                  ["compare::AtRunTime<compare::VikhamarRepisky, 24>", "compare::AtRunTime<compare::Laikov, 24>"], 24),
    "libint2": (["libint2"], "libint2.hpp", ["compare::Libint2<kOrder>", "compare::Libint2Taylor<kOrder>"],
                ["compare::Libint2<32>", "compare::Libint2Taylor<32>"], 32),
    "libcint": (["libcint"], "libcint.hpp", ["compare::Libcint<kOrder>"], ["compare::Libcint<32>"], 32),
    "libintx": (["libintx", "eigen"], "libintx.hpp", ["compare::Libintx<kOrder>"],
                ["compare::AtRunTime<compare::LibintxOneTable, 32>"], 32),
}
# The same for a CUDA device.
CUDA_LIBRARIES = {
    "fabo": (["fabo"], "fabo.hpp", ["compare::Fabo<kOrder>"], [], 24),
    "published": (["fabo"], "published.hpp", ["compare::VikhamarRepisky<kOrder>"], [], 12),
}


def run(*command, **settings):
    print("+", " ".join(str(part) for part in command), flush=True)
    code = subprocess.run([str(part) for part in command], check=False, **settings).returncode
    if code != 0:
        sys.exit(f"{command[0]} failed")


def fetch(name, into):
    """The files of one commit, once."""
    address, commit, _ = SOURCES[name]
    folder = into / "sources" / name
    if not (folder / ".git").exists():
        folder.mkdir(parents=True, exist_ok=True)
        run("git", "init", "-q", folder)
    head = subprocess.run(["git", "-C", str(folder), "rev-parse", "-q", "--verify", "HEAD"],
                          capture_output=True, text=True, check=False).stdout.strip()
    if head != commit:
        run("git", "-C", folder, "fetch", "-q", "--depth", "1", address, commit)
        run("git", "-C", folder, "checkout", "-q", "FETCH_HEAD")
    return folder


def prepare(libraries, into, cuda):
    """Fetches what is needed. Returns the include folders and the C files to compile."""
    needed = dict.fromkeys(source for library in libraries.values() for source in library[0])
    folders = {name: fetch(name, into) for name in needed}
    include, sources, link = [], [], []
    made = into / "made"
    (made / "include").mkdir(parents=True, exist_ok=True)
    if "fabo" in folders:
        include += [folders["fabo"] / "include", folders["fabo"]]
    if "highway" in folders:
        include.append(folders["highway"])
    if "published" in libraries and not cuda:
        ports = folders["fabo"] / "benchmark" / "ports" / "cpu"
        include.append(ports)
        laikov = ports / "laikov_global_approximation"
        sources += [(laikov / "adapter.c", []), (laikov / "source" / "c0n4.c", []),
                    (laikov / "source" / "z1nm4.c", [])]
        link += ["-lmvec", "-lquadmath"]
    if "libint2" in folders:
        # Three headers that Libint's own build would write. Its Boys function needs nothing from them.
        stub = made / "include" / "libint2"
        stub.mkdir(exist_ok=True)
        (stub / "config.h").write_text("#pragma once\n#define LIBINT2_REALTYPE double\n", encoding="utf-8")
        (stub / "initialize.h").write_text("#pragma once\n", encoding="utf-8")
        (stub / "libint2_params.h").write_text("#pragma once\n", encoding="utf-8")
        include.append(folders["libint2"] / "include")
    if "libintx" in folders:
        include += [folders["libintx"] / "src", folders["eigen"]]
    if "libcint" in folders:
        source = folders["libcint"]
        config = made / "libcint"
        config.mkdir(exist_ok=True)
        lines = (source / "src" / "cint_config.h.in").read_text(encoding="utf-8").splitlines()
        have = {"HAVE_EXPL", "HAVE_SQRTL", "HAVE_FABSL"}
        (config / "cint_config.h").write_text(
            "\n".join(f"#define {line.split()[1]}" if line.startswith("#cmakedefine") and line.split()[1] in have
                      else "" if line.startswith("#cmakedefine") else line for line in lines) + "\n",
            encoding="utf-8")
        header = source / "include" / "cint.h.in"
        text = header.read_text(encoding="utf-8")
        version = SOURCES["libcint"][2].lstrip("v")
        text = "\n".join("" if line.startswith("#cmakedefine") else line for line in text.splitlines()) + "\n"
        for word in ("cint_VERSION", "cint_SOVERSION"):
            text = text.replace(f"@{word}@", version)
        (config / "cint.h").write_text(text, encoding="utf-8")
        sources.append((source / "src" / "fmt.c", [f"-I{config}", f"-I{source / 'src'}"]))
    return include, sources, link


def write_compared(path, libraries, mine, orders, file_orders, cuda):
    """The header that says what takes part."""
    lines = ["// Written by tools/compare_libraries.py", "#pragma once", "#include <utility>"]
    if not cuda:
        lines.append(f'#include "{HERE / "at_run_time.hpp"}"')
    if "fabo" in libraries:  # "published" takes FABO's files and not its tables
        # The table of each order, and that of 24 for the calls whose order is known at run time.
        tables = {order for order in [*orders, *(file_orders if cuda else [])] if order <= 24} | {24}
        lines += [f"#include <fast_boys/models/data_0_{order}.h>" for order in sorted(tables)]
    lines += [f'#include "{HERE / library[1]}"' for library in libraries.values()]
    lines += [f'#include "{header}"' for header, _ in mine]
    lines += ["namespace compare {",
              f"using Orders = std::integer_sequence<int, {', '.join(map(str, orders))}>;"]
    lines += ["template <int kOrder> struct OthersAt {"]
    known = [(kind, library[4]) for library in libraries.values() for kind in library[2]]
    known += [(kind, 32) for _, kind in mine]  # one with a smaller kHighestOrder is left out there
    tops = sorted({top for _, top in known} | {32})
    lines.append("    static auto List() {")
    previous = -1
    for top in tops:
        names = ", ".join(kind for kind, highest in known if highest >= top)
        condition = f"if constexpr (kOrder > {previous} && kOrder <= {top})"
        lines += [f"        {condition}", "        {", f"            return boys::Methods<{names}>{{}};",
                  "        }"]
        previous = top
    lines += ["    }", "};", "template <int kOrder> using Others = decltype(OthersAt<kOrder>::List());"]
    late = [kind for library in libraries.values() for kind in library[3]] + [kind for _, kind in mine]
    if cuda:
        lines.append(f"using FileOrders = std::integer_sequence<int, {', '.join(map(str, file_orders))}>;")
    else:
        lines.append(f"using OthersAtRunTime = boys::Methods<{', '.join(late)}>;")
    lines += ["} // namespace compare", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def build(arguments, into, orders, include, sources, link):
    made = into / "made"
    flags = shlex.split(arguments.flags)
    objects = []
    for source, more in sources:
        target = made / f"{source.parent.name}-{source.stem}.o"
        run(arguments.cc, *flags, "-w", *more, "-c", source, "-o", target)
        objects.append(target)
    program = made / ("compare_cuda" if arguments.cuda else "compare_cpu")
    folders = [REPO / "include", made / "include", *include]
    if arguments.cuda:
        run(arguments.nvcc, "-std=c++20", "-O3", "--expt-relaxed-constexpr", *shlex.split(arguments.cuda_flags),
            *(f"-I{folder}" for folder in folders), HERE / "compare.cu", "-o", program)
    else:
        compiler = [arguments.cxx, "-std=c++20", "-DNDEBUG", "-DHWY_COMPILE_ONLY_STATIC", *flags,
                    f"-I{folders[0]}", f"-I{folders[1]}", *(f"-isystem{folder}" for folder in folders[2:])]
        commands = [[*compiler, f"-DCOMPARE_ORDER={order}", "-c", HERE / "compare_order.cpp", "-o",
                     made / f"compare-{order}.o"] for order in orders]
        commands.append([*compiler, "-c", HERE / "compare.cpp", "-o", made / "compare.o"])
        with concurrent.futures.ThreadPoolExecutor(arguments.jobs) as pool:
            for done in [pool.submit(run, *command) for command in reversed(commands)]:
                done.result()
        run(arguments.cxx, *flags, *(command[-1] for command in commands), *objects, *link, *shlex.split(arguments.link),
            "-o", program)
    return program


def output_of(*command):
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def compiler_version(arguments):
    lines = output_of(arguments.nvcc if arguments.cuda else arguments.cxx, "--version").splitlines()
    if arguments.cuda:
        lines = [line for line in lines if "release" in line]
        return "nvcc: " + lines[0] if lines else ""
    return lines[0] if lines else ""


def files_at_once():
    """How many files to compile at the same time: one for each core, and 2.5 GB of free memory for each."""
    free = 0
    for line in pathlib.Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable"):
            free = int(line.split()[1]) * 1024
    return max(1, min(len(os.sched_getaffinity(0)), int(free / 2.5e9)))


def machine():
    for line in pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    return lines + ["| " + " | ".join(row) + " |" for row in rows] + [""]


def molecule_files(into, cuda):
    """Two files with the calls of the water dimer. A device needs only the collected one."""
    where = into / "calls"
    where.mkdir(exist_ok=True)
    if cuda:
        path = where / "collected.txt"
        run(sys.executable, REPO / "tools" / "molecule_calls.py", "--write", path, "--together", "64")
        return [("water dimer", path)]
    files = []
    for name, more in (("water dimer, 64 together", ["--together", "64"]), ("water dimer, quartet by quartet", [])):
        path = where / ("collected.txt" if more else "quartets.txt")
        run(sys.executable, REPO / "tools" / "molecule_calls.py", "--write", path, *more)
        files.append((name, path))
    return files


def check_calls(path, parser):
    """Fails unless the file has lines "order x" with order from 0 to 32 and a finite x >= 0."""
    count = 0
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        words = line.split()
        try:
            order = int(words[0])
            x = float(words[1])
        except (ValueError, IndexError):
            parser.error(f"{path}:{number} is not \"order x\"")
        if len(words) != 2 or not 0 <= order <= 32 or not math.isfinite(x) or x < 0.0:
            parser.error(f"{path}:{number} is not \"order x\" with an order from 0 to 32 and x >= 0")
        count += 1
    if count == 0:
        parser.error(f"{path} has no calls")


def shares(path):
    """How large a part of the arguments in a file of calls each order has."""
    counts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            order = int(line.split()[0])
            counts[order] = counts.get(order, 0) + 1
    return {order: counts[order] / sum(counts.values()) for order in sorted(counts)}


def totals(times, files):
    """For a device: the time of all calls of a file for one argument, from the times of the orders."""
    rows = []
    for name, path in files:
        part = shares(path)
        of = {}
        for call, order, where, method, ns, change in times:
            if where == name:
                of.setdefault((call, method), {})[int(order)] = (float(ns), float(change))
        for (call, method), known in of.items():
            if known.keys() == part.keys():
                rows.append([call, "-1", name, method, f"{sum(part[n] * known[n][0] for n in part):.4f}",
                             f"{max(change for _, change in known.values()):.1f}"])
    return rows


def report(arguments, libraries, lines, into, files):
    end = "-cuda" if arguments.cuda else ""
    # Of the calls that a method has no version for, the last number is 1.
    times = [line[1:] for line in lines if line[0] == "time"]
    if arguments.cuda:
        times += totals(times, files)
    of_files = {name for name, _ in files}
    times.sort(key=lambda row: row[2] not in of_files)  # the calls of a real calculation first
    derived = {(row[0], row[3]) for row in times if row[6:] == ["1"]}
    times = [row[:6] + ["no" if (row[0], row[3]) in derived else "yes"] for row in times]
    errors = [line[1:] for line in lines if line[0] == "error"]
    errors.sort(key=lambda row: row[1] not in of_files)
    integrals = [line[1:] for line in lines if line[0] == "integral"]
    device = [line[1] for line in lines if line[0] == "machine"]
    for name, head, rows in (
            ("times", ["call", "order", "x", "method", "ns_per_argument", "change_percent", "own_version"], times),
            ("errors", ["order", "x", "method", "relative", "absolute", "worst_n", "worst_x"], errors),
            ("integrals", ["derivatives", "x", "method", "error"], integrals)):
        if not rows:
            continue
        with open(into / f"{name}{end}.csv", "w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerows([head, *rows])
    methods = list(dict.fromkeys(row[3] for row in times))
    commit = output_of("git", "-C", str(REPO), "describe", "--always", "--dirty", "--tags") or "not a git checkout"
    text = ["# Comparison of libraries for the Boys function", "",
            f"- {datetime.date.today()}, {device[0] if device else machine()}",
            f"- {compiler_version(arguments)}, {'-O3 ' + arguments.cuda_flags if arguments.cuda else arguments.flags}",
            f"- boys: {commit}"]
    for name in dict.fromkeys(source for library in libraries.values() for source in library[0]):
        address, commit, tag = SOURCES[name]
        text.append(f"- {name}: {address}, {tag or 'commit ' + commit}")
    unrest = max((float(row[5]) for row in times), default=0.0)
    text += ["", "Times are nanoseconds for one argument x with all the orders the call computes, the shortest of "
             f"many. The first and the second half of the runs differ by up to {unrest:.0f} %.", ""]
    if derived:
        text += ["\\* The method has no version for this call. It is made from its call for all orders at one "
                 "x, so one order costs as much as all, and many x as much as a loop over them.", ""]
    for call in dict.fromkeys(row[0] for row in times):
        for where in dict.fromkeys(row[2] for row in times if row[0] == call):
            some = [row for row in times if row[0] == call and row[2] == where]
            order = ", highest order known at run time" if where in of_files and not arguments.cuda else ""
            text += [f"## {call}, {'calls of ' if where in of_files else 'x '}{where}{order}", ""]
            rows = []
            for n in dict.fromkeys(row[1] for row in some):
                of = {row[3]: row[4] for row in some if row[1] == n}
                fastest = min(float(value) for value in of.values())

                def cell(method):
                    if method not in of:
                        return ""
                    value = f"{float(of[method]):.2f}"
                    value = f"**{value}**" if float(of[method]) == fastest else value
                    return value + (" \\*" if (call, method) in derived else "")

                rows.append([n if n != "-1" else "all calls"] + [cell(m) for m in methods])
            text += table(["n", *methods], rows)
    text += ["## Largest errors", "",
             "Relative to F_n(x), and in brackets absolute, over all orders from 0 to n. The two are different "
             "promises: a method made for a small absolute error can lose all digits of the small values at high "
             "orders.", ""]
    for where in dict.fromkeys(row[1] for row in errors):
        some = [row for row in errors if row[1] == where]
        rows = []
        for n in dict.fromkeys(row[0] for row in some):
            of = {row[2]: f"{float(row[3]):.1e} ({float(row[4]):.1e})" for row in some if row[0] == n}
            rows.append([n if n != "-1" else "all calls"] + [of.get(m, "") for m in methods])
        text += [f"### {'calls of ' if where in of_files else 'x '}{where}", "", *table(["n", *methods], rows)]
    if integrals:
        text += ["## Errors of integrals", "",
                 "The largest error that the values of a method cause in Coulomb integrals with L derivatives, relative to "
                 "the largest such integral at the same x. The integral adds up several orders with large factors of both "
                 "signs, so even exact values, rounded to double precision, give an error. No method can do much better "
                 "than that.", ""]
        names = list(dict.fromkeys(row[2] for row in integrals))
        rows = []
        for where, L in dict.fromkeys((row[1], row[0]) for row in integrals):
            of = {row[2]: f"{float(row[3]):.1e}" for row in integrals if (row[1], row[0]) == (where, L)}
            rows.append([where, L] + [of.get(name, "") for name in names])
        text += table(["x", "L", *names], rows)
    (into / f"report{end}.md").write_text("\n".join(text), encoding="utf-8")
    print(f"\nWritten: {into / f'report{end}.md'}, times{end}.csv, errors{end}.csv"
          + (", integrals.csv" if integrals else ""))


def whole(least):
    """A type of argument: a whole number from least on."""
    def convert(text):
        value = int(text)
        if value < least:
            raise argparse.ArgumentTypeError(f"{text} is below {least}")
        return value
    convert.__name__ = "whole number"
    return convert


def positive(text):
    value = float(text)
    if not 0.0 < value < float("inf"):
        raise argparse.ArgumentTypeError(f"{text} is not a positive number")
    return value


def order_list(text):
    orders = sorted({int(order) for order in text.split(",")})
    if not (0 <= orders[0] and orders[-1] <= 32):
        raise argparse.ArgumentTypeError("the orders are from 0 to 32")
    return orders


# What only the CPU's part of the comparison uses, with the defaults.
CPU_ONLY = {"count": 1000, "cc": "gcc", "cxx": "g++", "flags": "-O3 -march=native",
            "link": "", "jobs": None, "cpu": None}
# What only the CUDA part of the comparison uses, with the defaults.
CUDA_ONLY = {"nvcc": "nvcc", "cuda_flags": "-arch=native"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("--into", required=True, type=pathlib.Path, help="a folder outside this repository")
    add("--libraries", help="a list out of " + ",".join(LIBRARIES) + " (default all; with --cuda " + ",".join(CUDA_LIBRARIES) + ")")
    add("--mine", action="append", default=[], metavar="HEADER[:TYPE]",
        help="a header with a method as in docs/your-own-method.md; its type is Mine if none is given")
    add("--orders", type=order_list, default="0,2,4,8,16,24,32", help="highest orders known when compiling (default %(default)s)")
    add("--x", default="0-32,32-106,106-1000", help="ranges of x (default %(default)s)")
    add("--count", type=whole(1), help="CPU: arguments that stand together (default 1000)")
    add("--calls-file", type=pathlib.Path, action="append", default=[], help="the calls of a program, a line \"order x\" "
        "for each argument and an empty line after each call; on the CPU also several times, for several files "
        "(default: those of a water dimer from tools/molecule_calls.py)")
    add("--seconds", type=positive, help="measuring time: of all together on the CPU (default 120), of each kernel "
        "on a CUDA device (default 0.5)")
    add("--cpu", type=whole(0), help="run on this processor core alone")
    add("--cc", help="CPU: the C compiler (default gcc)")
    add("--cxx", help="CPU: the C++ compiler (default g++)")
    add("--flags", help="CPU: compiler options for all libraries (default -O3 -march=native)")
    add("--link", help="CPU: additional options for the linker, for --mine")
    add("--cuda", action="store_true", help="compare on a CUDA device")
    add("--nvcc", help="CUDA: the nvcc compiler (default nvcc)")
    add("--cuda-flags", help="CUDA: options for nvcc (default -arch=native)")
    add("--jobs", type=whole(1), help="CPU: files compiled at the same time (default: one for each core that has "
        "2.5 GB of free memory)")
    add("--build-only", action="store_true", help="compile and do not run")
    arguments = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("this needs Linux on x86-64; on Windows use WSL")
    for name, default in CPU_ONLY.items():
        if getattr(arguments, name) is None:
            setattr(arguments, name, default)
        elif arguments.cuda:
            parser.error(f"--{name.replace('_', '-')} is for the CPU and does nothing with --cuda")
    for name, default in CUDA_ONLY.items():
        if getattr(arguments, name) is None:
            setattr(arguments, name, default)
        elif not arguments.cuda:
            parser.error(f"--{name.replace('_', '-')} is for --cuda and does nothing on the CPU")
    if not arguments.cuda:
        arguments.jobs = arguments.jobs or files_at_once()
    for path in arguments.calls_file:
        if not path.is_file():
            parser.error(f"there is no file {path}")
        check_calls(path, parser)
    if arguments.cuda and len(arguments.calls_file) > 1:
        parser.error("--cuda takes one --calls-file")
    if len({path.stem for path in arguments.calls_file}) < len(arguments.calls_file):
        parser.error("the files of --calls-file need different names")
    into = arguments.into.resolve()
    if into == REPO or REPO in into.parents:
        parser.error("--into has to be outside this repository")
    known = CUDA_LIBRARIES if arguments.cuda else LIBRARIES
    names = list(known) if arguments.libraries is None else [name for name in arguments.libraries.split(",") if name]
    if any(name not in known for name in names):
        parser.error("--libraries takes " + ",".join(known))
    libraries = {name: known[name] for name in names}
    orders = arguments.orders
    for tool in [arguments.nvcc] if arguments.cuda else [arguments.cc, arguments.cxx]:
        if not shutil.which(tool):
            parser.error(f"there is no {tool}")
    into.mkdir(parents=True, exist_ok=True)
    include, sources, link = prepare(libraries, into, arguments.cuda)
    mine = []
    for each in arguments.mine:
        header, _, kind = each.partition(":")
        mine.append((pathlib.Path(header).resolve(), "::" + (kind or "Mine").lstrip(":")))
    if arguments.calls_file:
        files = [(path.stem, path.resolve()) for path in arguments.calls_file]
    else:
        files = molecule_files(into, arguments.cuda)
    write_compared(into / "made" / "include" / "compared.hpp", libraries, mine, orders, shares(files[0][1]), arguments.cuda)
    program = build(arguments, into, orders, include, sources, link)
    if arguments.build_only:
        return 0
    if arguments.cpu is not None:
        try:
            os.sched_setaffinity(0, {arguments.cpu})
        except OSError:
            parser.error(f"there is no processor core {arguments.cpu}")
    if arguments.cuda:
        command = [program, arguments.seconds or 0.5, arguments.x]
    else:
        command = [program, arguments.seconds or 120, arguments.count, arguments.x]
    command += [each for file in files for each in file]
    with open(into / "output.txt", "w", encoding="utf-8") as output:
        run(*command, stdout=output)
    lines = [line.split(";") for line in (into / "output.txt").read_text(encoding="utf-8").splitlines() if line]
    report(arguments, libraries, lines, into, files)
    return 0


if __name__ == "__main__":
    sys.exit(main())
