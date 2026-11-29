#!/usr/bin/env python3
"""Holds a release to the bits of the one before it: two entry-digest records, compared row by row.

Each record is the JSON-lines output of boys-entry-digest-report (tests/boys_entry_digest_report.cpp)
built from one tree, one line per (build, shape, tier). A row is keyed by those three and the fp16
seam; the release field is what differs between the two records and is not part of the key.

    python tools/compare_entry_digests.py --before 5.3.5.jsonl --after 5.3.6.jsonl

Exit status: 0 when every row of --before has a row of --after with the same key and the same
digest, and --after has no row --before lacks; 1 otherwise. A row present on one side only is a
failure, not a skip: a comparison that silently lost a tier has compared less than it claims.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def read(path: Path) -> dict[tuple[str, str, str, int], dict]:
    rows: dict[tuple[str, str, str, int], dict] = {}
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        key = (row["build"], row["shape"], row["tier"], int(row["fp16_seam"]))
        if key in rows:
            raise SystemExit(f"{path}:{number}: the row {key} appears twice")
        rows[key] = row
    if not rows:
        raise SystemExit(f"{path}: no rows; a comparison over nothing is not a pass")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    arguments = parser.parse_args()

    before = read(arguments.before)
    after = read(arguments.after)
    failures = 0
    for key in sorted(before.keys() | after.keys()):
        old, new = before.get(key), after.get(key)
        build, shape, tier, seam = key
        name = f"{build} / {shape} / {tier} / fp16 seam {seam}"
        if old is None or new is None:
            side = "--after" if new is None else "--before"
            print(f"FAIL {name}: missing from {side}")
            failures += 1
        elif old["digest"] != new["digest"]:
            print(f"FAIL {name}: {old['boys']} {old['digest']} != {new['boys']} {new['digest']}")
            failures += 1
        else:
            print(f"same {name}: {old['boys']} = {new['boys']} = {new['digest']}")
    verdict = "FAIL" if failures else "PASS"
    print(f"{verdict}: {len(before)} rows before, {len(after)} after, {failures} differing or "
          "missing")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
