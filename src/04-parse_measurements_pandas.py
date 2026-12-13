#!/usr/bin/env python3
"""Parse measurements.txt with pandas only.

The default path is the straightforward one: load the whole headerless
``station;temperature`` CSV into a DataFrame with pandas' C parser, then a
single ``groupby`` computes min/mean/max per station.  ``--chunksize`` keeps the
same single-threaded parsing but aggregates chunk by chunk, so peak memory stays
bounded instead of holding one billion rows in RAM.

Stdout matches ``02-``, so the two can be compared with ``diff``.

Usage:
    python src/04-parse_measurements_pandas.py [measurements.txt]
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

DEFAULT_PATH = Path("/home/jsl/Work/python-1brc/measurements.txt")
COLUMNS = ("station", "temperature")
DTYPES = {"temperature": "float64"}

#: ``read_csv`` options shared by the whole-file and chunked paths.
READ_OPTIONS: dict[str, object] = {
    "sep": ";",
    "header": None,
    "names": list(COLUMNS),
    "dtype": DTYPES,
    "engine": "c",
    "quoting": csv.QUOTE_NONE,  # 1BRC data never quotes fields
    "na_filter": False,  # no missing values to detect
    "low_memory": False,
}


def read_measurements(path: Path, *, limit: int | None = None) -> pd.DataFrame:
    """Load ``path`` as a headerless ``station;temperature`` table."""
    return pd.read_csv(path, nrows=limit, **READ_OPTIONS)


def station_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate min/mean/max per station and sort by station name."""
    return (
        df.groupby("station", sort=True)["temperature"]
        .agg(["min", "mean", "max"])
        .astype({"min": "float64", "mean": "float64", "max": "float64"})
    )


def station_stats_chunked(path: Path, *, chunksize: int, limit: int | None = None) -> pd.DataFrame:
    """Aggregate chunk by chunk, so only one chunk is resident at a time."""
    remaining = limit
    partials: list[pd.DataFrame] = []
    chunks = pd.read_csv(path, chunksize=chunksize, **READ_OPTIONS)
    for chunk in chunks:
        if remaining is not None:
            chunk = chunk.iloc[:remaining]
            remaining -= chunk.shape[0]
        aggregated = chunk.groupby("station")["temperature"].agg(
            minimum="min", maximum="max", total="sum", count="count"
        )
        partials.append(aggregated)
        if remaining is not None and remaining <= 0:
            break

    merged = pd.concat(partials)
    stats = merged.groupby(level=0, sort=True).agg(
        minimum=("minimum", "min"),
        maximum=("maximum", "max"),
        total=("total", "sum"),
        count=("count", "sum"),
    )
    stats["mean"] = stats["total"] / stats["count"]
    return stats[["minimum", "mean", "maximum"]]


def format_results(stats: pd.DataFrame) -> str:
    """Render the 1BRC output line: ``name=min/mean/max``."""
    return "\n".join(
        f"{station}={minimum:.1f}/{mean:.1f}/{maximum:.1f}"
        for station, minimum, mean, maximum in stats.itertuples(index=True, name=None)
    )


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {number}")
    return number


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=DEFAULT_PATH,
        help=f"measurement file (default: {DEFAULT_PATH})",
    )
    parser.add_argument(
        "--chunksize",
        type=_positive_int,
        default=None,
        help="rows per chunk (bounded memory); omit to load the whole file",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help="only read the first N rows (useful for quick checks)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    size = args.path.stat().st_size

    started = time.perf_counter()
    if args.chunksize is None:
        stats = station_stats(read_measurements(args.path, limit=args.limit))
    else:
        stats = station_stats_chunked(
            args.path, chunksize=args.chunksize, limit=args.limit
        )
    elapsed = time.perf_counter() - started

    print(format_results(stats))

    summary = f"{stats.shape[0]} stations in {elapsed:.2f}s"
    if args.limit is None:
        summary += f" ({size / elapsed / 1e6:.1f} MB/s)"
    else:
        summary += f" (first {args.limit:,} rows)"
    print(summary, file=sys.stderr)


if __name__ == "__main__":
    main()
