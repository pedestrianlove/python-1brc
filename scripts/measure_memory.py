#!/usr/bin/env python3
"""Compare peak memory of the CPU Polars queries, all cores vs ``taskset`` pinned.

Each shape runs in a fresh process under ``/usr/bin/time -v``; the parent
collects ``Maximum resident set size`` and reports it minus the interpreter +
Polars baseline. All numbers are MiB.

Usage:
    python scripts/measure_memory.py [measurements.txt] [--limit N] [--shapes ...]
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBE = ROOT / "scripts" / "mem_probe.py"
DEFAULT_PATH = Path("/home/jsl/Work/python-1brc/measurements.txt")
SHAPES = ("count", "string", "float", "group", "agg", "sorted")
TIME = shutil.which("time") or "/usr/bin/time"
TASKSET = shutil.which("taskset")
RSS_RE = re.compile(r"Maximum resident set size \(kbytes\): (\d+)")

MODES: dict[str, list[str]] = {
    "all cores": [],
    "2 cores": [TASKSET, "-c", "0,1"] if TASKSET else [],
}


def measure(cmd: list[str]) -> float:
    """Run ``cmd`` under time -v and return its peak RSS in MiB."""
    proc = subprocess.run(
        [TIME, "-v", *cmd], capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}")
    match = RSS_RE.search(proc.stderr)
    if match is None:  # pragma: no cover
        raise SystemExit(f"no RSS line in time output for: {' '.join(cmd)}")
    return int(match.group(1)) / 1024


def baseline(python: str, mode: list[str]) -> float:
    return measure([*mode, python, "-c", "import polars"])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--limit", type=int, default=100_000_000,
                        help="rows to read (default: 100M; 0 means no limit)")
    parser.add_argument("--shapes", nargs="+", choices=SHAPES, default=list(SHAPES))
    args = parser.parse_args(argv)

    limit = ["--limit", str(args.limit)] if args.limit else []
    results: dict[str, dict[str, float]] = {}
    base: dict[str, float] = {}
    for name, prefix in MODES.items():
        base[name] = baseline(sys.executable, prefix)
        for shape in args.shapes:
            results.setdefault(shape, {})[name] = measure(
                [*prefix, sys.executable, str(PROBE), shape, str(args.path), *limit]
            )

    width = max(len(shape) for shape in args.shapes) + 2
    header = f"{'shape':<{width}}{'all cores':>12}{'2 cores':>10}{'pinned - all':>15}"
    print(f"\npeak RSS in MiB, file tail {args.limit:,} rows" if args.limit
          else "\npeak RSS in MiB, full file")
    for name, value in base.items():
        print(f"baseline ({name}): {value:.0f} MiB")
    print(f"\n{header}")
    print("-" * len(header))
    for shape, rows in results.items():
        all_cores = rows["all cores"] - base["all cores"]
        pinned = rows["2 cores"] - base["2 cores"]
        print(f"{shape:<{width}}{all_cores:>11.0f}M{pinned:>9.0f}M{pinned - all_cores:>+14.0f}M")


if __name__ == "__main__":
    main()
