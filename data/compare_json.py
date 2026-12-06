#!/usr/bin/env python3
"""Compare two result JSON files value by value (numbers to a relative tolerance of 1e-12).

    python data/compare_json.py <new.json> <reference.json>

Keys that record when or where a file was written (time stamps, run times, versions of the interpreter and
libraries, folder names) are ignored.  Exit status 1 and a list of differences if any other value differs.
"""
import json
import math
import sys

IGNORE = {"written_utc", "created_utc", "time_utc", "timestamp", "elapsed_s", "seconds", "python", "platform",
          "versions", "out", "out_dir", "path", "host"}


def walk(a, b, path, diffs):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGNORE:
                continue
            if k not in a or k not in b:
                diffs.append(f"{path}/{k}: only in {'reference' if k not in a else 'new'}")
            else:
                walk(a[k], b[k], f"{path}/{k}", diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", diffs)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not (a == b or (math.isfinite(a) and math.isfinite(b) and abs(a - b) <= 1e-12 * max(abs(a), abs(b)))):
            diffs.append(f"{path}: {a!r} vs {b!r}")
    elif a != b:
        diffs.append(f"{path}: {str(a)[:80]!r} vs {str(b)[:80]!r}")


def main():
    new, ref = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
    diffs = []
    walk(new, ref, "", diffs)
    for d in diffs[:50]:
        print("differs:", d)
    print(f"{sys.argv[1]}: {'identical to' if not diffs else f'{len(diffs)} differences from'} {sys.argv[2]}")
    sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    main()
