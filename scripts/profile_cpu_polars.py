#!/usr/bin/env python3
"""Profile the CPU Polars implementation (``src/02-...``) with cProfile.

Polars executes the scan, group-by and sort inside Rust, so cProfile only sees
the Python glue around ``LazyFrame.collect``. To get a real section breakdown
the script therefore *also* times equivalently-shaped queries separately:

    count rows            -> CSV read + line handling (no string grouping)
    group_by + min/mean/max -> aggregation
    ... + sort            -> sorting

The sort cost is the difference between the last two. Formatting the result
(``iter_rows`` + f-strings) and printing are timed independently.

Usage:
    python scripts/profile_cpu_polars.py [measurements.txt] [--limit N]
"""

from __future__ import annotations

import argparse
import cProfile
import importlib.util
import io
import pstats
import sys
import time
import types
from collections.abc import Callable, Sequence
from contextlib import redirect_stdout
from pathlib import Path
from typing import TypeVar, cast

import polars as pl

IMPL = Path(__file__).resolve().parent.parent / "src" / "02-parse_measurements_polars.py"
DEFAULT_PATH = Path("/home/jsl/Work/python-1brc/measurements.txt")

T = TypeVar("T")


def load_impl() -> types.ModuleType:
    """Import ``02-parse_measurements_polars.py`` (not a valid module name)."""
    spec = importlib.util.spec_from_file_location("cpu_polars_impl", IMPL)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise RuntimeError(f"cannot load {IMPL}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def best_of(fn: Callable[[], T], repeat: int) -> tuple[T, float]:
    """Run ``fn`` ``repeat`` times and return its last result and best time."""
    best = float("inf")
    result: T | None = None
    for _ in range(repeat):
        started = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - started)
    return cast(T, result), best


def print_table(
    title: str, rows: dict[str, float], total: float | None = None
) -> None:
    """Print ``rows`` as a small table, with shares of ``total`` if given."""
    width = max(len(label) for label in rows) + 2
    header = f"{'section':<{width}}{'time':>9}"
    if total is not None:
        header += f"{'share':>8}"
    print(f"\n{title}")
    print(header)
    print("-" * len(header))
    for label, seconds in rows.items():
        line = f"{label:<{width}}{seconds:>8.3f}s"
        if total is not None:
            line += f"{seconds / total:>8.1%}"
        print(line)
    print("-" * len(header))
    if total is not None:
        print(f"{'sum':<{width}}{total:>8.3f}s{1.0:>8.1%}")


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {number}")
    return number


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--engine", choices=("streaming", "in-memory"), default="streaming")
    parser.add_argument("--limit", type=_positive_int, default=None,
                        help="only read the first N rows")
    parser.add_argument("--repeat", type=_positive_int, default=2,
                        help="passes per query section, best-of (default: 2)")
    parser.add_argument("--profile-out", type=Path,
                        default=Path("cprofile_cpu_polars.prof"))
    parser.add_argument("--top", type=_positive_int, default=20,
                        help="number of cProfile entries to print (default: 20)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    impl = load_impl()
    engine = impl.CPU_ENGINES[args.engine]
    size = args.path.stat().st_size
    limit_args = {"limit": args.limit}

    temperature = pl.col("temperature")
    base = impl.scan_measurements(args.path, **limit_args)
    agg_query = (
        base.group_by("station")
        .agg(
            temperature.min().alias("min"),
            temperature.mean().alias("mean"),
            temperature.max().alias("max"),
        )
    )
    sorted_query = agg_query.sort("station")
    count_query = base.select(pl.len())
    group_count_query = base.group_by("station").agg(pl.len().alias("count"))
    # Isolation probes: one only touches the string column, one only the float
    # column, so parsing can be separated from the hash group-by itself.
    string_probe = base.select(pl.col("station").str.len_bytes().sum())
    float_probe = base.select(pl.col("temperature").sum())

    # Warm the page cache so the measured passes are not dominated by cold I/O.
    count_query.collect(engine=engine)

    _, t_count = best_of(lambda: count_query.collect(engine=engine), args.repeat)
    _, t_string = best_of(lambda: string_probe.collect(engine=engine), args.repeat)
    _, t_float = best_of(lambda: float_probe.collect(engine=engine), args.repeat)
    _, t_group = best_of(lambda: group_count_query.collect(engine=engine), args.repeat)
    _, t_agg = best_of(lambda: agg_query.collect(engine=engine), args.repeat)
    df, t_sorted = best_of(lambda: sorted_query.collect(engine=engine), args.repeat)
    _, t_format = best_of(lambda: impl.format_results(df), max(args.repeat, 3))
    _, t_print = best_of(lambda: print(impl.format_results(df)), 1)

    probes = {
        "CSV read + count rows": t_count,
        "CSV + station parse (len_bytes)": t_string,
        "CSV + station parse + group_by (count)": t_group,
        "CSV + temperature parse (sum)": t_float,
        "CSV + group_by + min/mean/max": t_agg,
        "CSV + group_by + min/mean/max + sort": t_sorted,
        "format results (iter_rows)": t_format,
        "print results": t_print,
    }
    attributed = {
        "1. CSV read + line handling": t_count,
        "2. station string parse (UTF-8)": t_string - t_count,
        "3. hash group-by over all rows": t_group - t_string,
        "4. temperature parse + min/mean/max": t_agg - t_group,
        "5. sort by station": t_sorted - t_agg,
        "6. format + print (Python)": t_format + t_print,
    }
    pipeline = t_sorted + t_format + t_print
    print_table("measured query probes", probes)
    print_table("attributed pipeline sections", attributed, total=pipeline)
    print(
        "\nnote: standalone per-column probes are not additive; the fused query\n"
        "parses both columns in one pass, so section 4 is its marginal cost over\n"
        "the station-only query (compare it with the temperature-only probe)."
    )

    print(
        f"\nfile: {args.path} ({size / 1e6:.1f} MB"
        + (f", first {args.limit:,} rows" if args.limit else ", full file")
        + f"), engine: {engine.name}, stations: {df.height}"
    )
    if args.limit is None:
        print(f"end-to-end query throughput: {size / pipeline / 1e6:.1f} MB/s")

    profiler = cProfile.Profile()
    profiler.enable()
    with redirect_stdout(io.StringIO()):
        impl.main([str(args.path), "--engine", args.engine]
                  + (["--limit", str(args.limit)] if args.limit else []))
    profiler.disable()
    profiler.dump_stats(args.profile_out)

    print(f"\n=== cProfile, cumulative (saved to {args.profile_out}) ===")
    pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(args.top)
    print("=== cProfile, tottime ===")
    pstats.Stats(profiler).strip_dirs().sort_stats("tottime").print_stats(args.top)


if __name__ == "__main__":
    main()
