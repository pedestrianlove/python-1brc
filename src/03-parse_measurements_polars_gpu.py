#!/usr/bin/env python3
"""Parse measurements.txt on the GPU through Polars' cuDF backend.

The Polars query is the same as in the CPU variant (``02-``), but it is
collected with :class:`polars.GPUEngine`, which executes it with
``cudf-polars`` on CUDA. ``raise_on_fail`` is enabled by default so the query
cannot silently fall back to the CPU engine; pass ``--allow-cpu-fallback`` to
opt into the fallback. Run with ``POLARS_VERBOSE=1`` to see which engine
actually executed the query.

Stdout matches ``01-`` and ``02-``, so the engines can be compared with ``diff``.

Usage:
    python src/03-parse_measurements_polars_gpu.py [measurements.txt]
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
        "--device",
        type=int,
        default=None,
        help="CUDA device to run on (default: the current CUDA device)",
    )
    parser.add_argument(
        "--allow-cpu-fallback",
        action="store_true",
        help="fall back to the CPU engine for unsupported operations instead of failing",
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
    engine = pl.GPUEngine(
        device=args.device,
        raise_on_fail=not args.allow_cpu_fallback,
    )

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
