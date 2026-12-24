#!/usr/bin/env python3
"""Compiles and runs every C++ block of README.md and docs/ that includes a header of the library.

A block with its own main() is a program. Any other block becomes the body of one, after its #include
lines. Blocks for CUDA and for the compiled library are left to the examples.

Usage: python3 tools/check_documentation.py        # CXX names the compiler, c++ otherwise
"""

import os
import pathlib
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent


def program(block: str) -> str:
    if "int main(" in block:
        return block
    top, body = [], []
    for line in block.split("\n"):
        (top if line.startswith("#") else body).append(line)
    return "\n".join(["#include <cstddef>", "#include <cstdio>", "#include <vector>"] + top
                     + ["int main() {"] + body + ["return 0;", "}"])


def run(job: tuple[str, str]) -> str:
    where, block = job
    with tempfile.TemporaryDirectory() as folder:
        source = pathlib.Path(folder) / "block.cpp"
        source.write_text(program(block), encoding="utf-8")
        binary = pathlib.Path(folder) / "block"
        for command in ([os.environ.get("CXX", "c++"), "-std=c++20", "-O1", "-I", str(ROOT / "include"),
                         str(source), "-o", str(binary)], [str(binary)]):
            done = subprocess.run(command, capture_output=True, text=True)
            if done.returncode != 0:
                return f"{where} failed:\n{done.stderr[:2000]}{done.stdout[:500]}\n"
    return ""


def main() -> int:
    jobs = []
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        for number, block in enumerate(re.findall(r"```cpp\n(.*?)```", path.read_text(encoding="utf-8"), re.S), 1):
            if "#include <boys/" in block and "cuda" not in block and "compiled.hpp" not in block and "__global__" not in block:
                jobs.append((f"{path.relative_to(ROOT)}, C++ block {number}", block))
    with ThreadPoolExecutor(4) as pool:
        failures = [text for text in pool.map(run, jobs) if text]
    print("".join(failures) + f"{len(jobs)} blocks, {len(failures)} failed")
    return 1 if failures or not jobs else 0


if __name__ == "__main__":
    sys.exit(main())
