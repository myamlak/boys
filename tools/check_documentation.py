#!/usr/bin/env python3
"""Checks the documentation: its code compiles and runs, and its links lead somewhere.

Every C++ block of README.md and docs/ that includes a header of the library is compiled and run. A block with its own main() is a program. Any other block becomes the body of one, after its #include
lines. Blocks for CUDA and for the compiled library are left to the examples.

Every link to a file or a heading of the repository has to exist, and the README has to link to every page.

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


def anchors(text: str) -> set[str]:
    """The names GitHub gives to the headings."""
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).strip().replace(" ", "-")
            for heading in re.findall(r"^#+ (.*)$", text, re.M)}


def broken_links() -> list[str]:
    pages = [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")]
    broken = []
    from_readme = set()

    for page in pages:
        text = page.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)\s]+)\)", re.sub(r"```.*?```", "", text, flags=re.S)):
            if re.match(r"https?:", target):
                continue
            name, _, heading = target.partition("#")
            file = (page.parent / name).resolve() if name else page
            if page.name == "README.md" and page.parent == ROOT:
                from_readme.add(file)
            if not file.exists():
                broken.append(f"{page.relative_to(ROOT)}: no file {name}\n")
            elif heading and heading not in anchors(file.read_text(encoding="utf-8")):
                broken.append(f"{page.relative_to(ROOT)}: no heading #{heading} in {file.name}\n")

    broken += [f"README.md has no link to {page.relative_to(ROOT)}\n" for page in pages
               if page.name != "README.md" and page not in from_readme and page.parent.name == "docs"]
    return broken


def main() -> int:
    broken = broken_links()
    jobs = []
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        for number, block in enumerate(re.findall(r"```cpp\n(.*?)```", path.read_text(encoding="utf-8"), re.S), 1):
            if "#include <boys/" in block and not re.search(r"<boys/(cuda|compiled)\.hpp>|__(global|device)__", block):
                jobs.append((f"{path.relative_to(ROOT)}, C++ block {number}", block))
    with ThreadPoolExecutor(4) as pool:
        failures = [text for text in pool.map(run, jobs) if text]
    print("".join(broken + failures) + f"{len(jobs)} blocks, {len(failures)} failed; {len(broken)} broken links")
    return 1 if broken or failures or not jobs else 0


if __name__ == "__main__":
    sys.exit(main())
