#!/usr/bin/env python3
"""Fails unless the version is higher than on the branch a pull request goes to.

Usage: python3 tools/check_version.py origin/main
"""

import pathlib
import re
import subprocess
import sys

FILE = "include/boys/version.hpp"
ROOT = pathlib.Path(__file__).resolve().parent.parent


def parts(text: str) -> tuple[int, ...]:
    return tuple(int(re.search(rf"kVersion{part} = (\d+);", text)[1]) for part in ("Major", "Minor", "Patch"))


def main() -> int:
    here = (ROOT / FILE).read_text(encoding="utf-8")
    now = parts(here)
    named = re.search(r'kVersion = "([0-9.]+)";', here)[1]

    if named != ".".join(map(str, now)):
        print(f"{FILE} states {named} and {now}", file=sys.stderr)
        return 1

    for path in ("CITATION.bib", "CHANGELOG.md"):
        if named not in (ROOT / path).read_text(encoding="utf-8"):
            print(f"{path} does not name version {named}", file=sys.stderr)
            return 1

    for path in ("README.md", "docs/getting-started.md"):
        if f"GIT_TAG v{named})" not in (ROOT / path).read_text(encoding="utf-8"):
            print(f"{path} fetches another version than {named}", file=sys.stderr)
            return 1

    before = subprocess.run(["git", "show", f"{sys.argv[1]}:{FILE}"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout

    if now <= parts(before):
        print(f"the version is {now} and has to be higher than {parts(before)}", file=sys.stderr)
        return 1

    print(f"version {named}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
