#!/usr/bin/env python3
"""Parse measurements.txt with Polars' CPU engines only.

The whole ``station;temperature`` scan, group-by and sort is pushed into
Polars, so the aggregation runs in Polars' Rust engine on the CPU — no GPU, no
``multiprocessing``, no hand-written per-line Python. An explicit CPU engine
object is passed to ``collect`` so a ``POLARS_ENGINE_AFFINITY`` setting cannot
silently send the query to the GPU.

Stdout matches ``01-``, so the two can be compared with ``diff``.

Usage:
    python src/02-parse_measurements_polars.py [measurements.txt]
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import polars as pl

DEFAULT_PATH = Path("/home/jsl/Work/python-1brc/measurements.txt")

#: Column names and dtypes of the headerless input, so no inference pass is needed.
SCHEMA_OVERRIDES = (pl.String, pl.Float64)

#: CPU engines, selected by name. Explicit objects ignore the configured affinity.
CPU_ENGINES: dict[str, pl.Engine] = {
    "streaming": pl.StreamingEngine(),
    "in-memory": pl.InMemoryEngine(),
}


def scan_measurements(path: Path, *, limit: int | None = None) -> pl.LazyFrame:
    """Lazily scan ``path`` as a headerless ``station;temperature`` CSV."""
    return pl.scan_csv(
        path,
        separator=";",
        has_header=False,
        new_columns=("station", "temperature"),
        schema_overrides=SCHEMA_OVERRIDES,
        quote_char=None,  # 1BRC data never quotes fields
        infer_schema=False,  # schema is fully known
        n_rows=limit,
    )


def station_stats(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Aggregate min/mean/max per station and sort by station name."""
    temperature = pl.col("temperature")
    return (
        lf.group_by("station")
        .agg(
            temperature.min().alias("min"),
            temperature.mean().alias("mean"),
            temperature.max().alias("max"),
        )
        .sort("station")
    )


def format_results(df: pl.DataFrame) -> str:
    """Render the 1BRC output line: ``name=min/mean/max``."""
    return "\n".join(
        f"{station}={minimum:.1f}/{mean:.1f}/{maximum:.1f}"
        for station, minimum, mean, maximum in df.iter_rows()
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
        "--engine",
        choices=tuple(CPU_ENGINES),
        default="streaming",
        help="Polars CPU engine (default: streaming)",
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
    engine = CPU_ENGINES[args.engine]

    started = time.perf_counter()
    df = station_stats(scan_measurements(args.path, limit=args.limit)).collect(
        engine=engine
    )
    elapsed = time.perf_counter() - started

    print(format_results(df))

    summary = f"{df.height} stations in {elapsed:.2f}s"
    if args.limit is None:
        summary += f" ({size / elapsed / 1e6:.1f} MB/s)"
    else:
        summary += f" (first {args.limit:,} rows)"
    print(summary, file=sys.stderr)


if __name__ == "__main__":
    main()
