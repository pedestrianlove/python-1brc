#!/usr/bin/env python3
"""Parse measurements.txt with pandas backed by Apache Arrow (``pyarrow``).

``04-`` uses pandas' historical storage: Python strings for ``station`` and a
NumPy ``float64`` for ``temperature``.  This script swaps the storage and/or the
reader for Arrow instead, to test the hypothesis that Polars' speed advantage
comes mostly from Arrow's columnar representation:

``pandas-numpy``
    pandas' C CSV parser, NumPy ``float64``, pandas' default string storage
    (Arrow-backed when ``pyarrow`` is installed).
``pandas-python-strings``
    same reader, but ``string_storage = "python"`` — the pre-``pyarrow``
    pandas baseline.
``pandas-arrow``
    pandas' C CSV parser with ``dtype_backend="pyarrow"``, so both columns are
    Arrow arrays, aggregated by pandas ``groupby``.
``arrow-csv``
    ``pyarrow.csv`` reads straight into Arrow, then ``to_pandas`` with
    ``ArrowDtype``, aggregated by pandas ``groupby``.
``arrow-table``
    ``pyarrow.csv`` plus Arrow's own ``Table.group_by`` — the same reader as
    ``arrow-csv`` but with no pandas in the aggregation path.

The ``arrow-*`` backends always stream in ``--block-size-mib`` blocks, so peak
memory stays bounded.  ``pandas-*`` backends stream when ``--chunksize`` is set
and otherwise load the whole file.

Stdout matches ``02-``, so the two can be compared with ``diff``.

Usage:
    python src/05-parse_measurements_pandas_arrow.py [measurements.txt] \\
        [--backend arrow-table]
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

DEFAULT_PATH = Path("/home/jsl/Work/python-1brc/measurements.txt")
COLUMNS = ("station", "temperature")
BACKENDS = (
    "pandas-numpy",
    "pandas-python-strings",
    "pandas-arrow",
    "arrow-csv",
    "arrow-table",
)

#: Per-block aggregates.  ``sum``/``count`` compose across blocks; ``mean`` does not.
ARROW_AGGREGATES = (
    ("temperature", "min"),
    ("temperature", "max"),
    ("temperature", "sum"),
    ("temperature", "count"),
)

#: Merging per-block aggregates: min/max/sum/count all compose.
MERGE_AGGREGATES = (
    ("temperature_min", "min"),
    ("temperature_max", "max"),
    ("temperature_sum", "sum"),
    ("temperature_count", "sum"),
)


def pandas_read_options(*, arrow_floats: bool) -> dict[str, object]:
    """``read_csv`` options; ``arrow_floats`` keeps both columns Arrow-backed."""
    options: dict[str, object] = {
        "sep": ";",
        "header": None,
        "names": list(COLUMNS),
        "engine": "c",
        "quoting": csv.QUOTE_NONE,  # 1BRC data never quotes fields
        "na_filter": False,  # no missing values to detect
        "low_memory": False,
    }
    if arrow_floats:
        options["dtype_backend"] = "pyarrow"
    else:
        options["dtype"] = {"temperature": "float64"}
    return options


def pyarrow_read_options(block_size: int) -> dict[str, object]:
    """``pyarrow.csv`` options: headerless ``station;temperature``, no inference."""
    return {
        "read_options": pacsv.ReadOptions(
            column_names=list(COLUMNS), block_size=block_size
        ),
        "parse_options": pacsv.ParseOptions(delimiter=";"),
        "convert_options": pacsv.ConvertOptions(
            column_types={"station": pa.string(), "temperature": pa.float64()},
            strings_can_be_null=False,
            quoted_strings_can_be_null=False,
        ),
    }


def arrow_batches(
    path: Path, *, block_size: int, limit: int | None = None
) -> Iterator[pa.RecordBatch]:
    """Yield Arrow record batches, stopping after ``limit`` rows if given."""
    remaining = limit
    for batch in pacsv.open_csv(path, **pyarrow_read_options(block_size)):
        if remaining is not None:
            batch = batch.slice(0, remaining)
            remaining -= batch.num_rows
        if batch.num_rows:
            yield batch
        if remaining is not None and remaining <= 0:
            break


def pandas_stats(options: dict[str, object], path: Path, *, limit: int | None) -> pd.DataFrame:
    """Load the whole file with pandas' C parser, then aggregate."""
    df = pd.read_csv(path, nrows=limit, **options)
    stats = df.groupby("station", sort=True)["temperature"].agg(["min", "mean", "max"])
    stats.columns = ["minimum", "mean", "maximum"]
    return stats.astype("float64")


def pandas_stats_chunked(
    options: dict[str, object], path: Path, *, chunksize: int, limit: int | None
) -> pd.DataFrame:
    """Aggregate chunk by chunk, so only one chunk is resident at a time."""
    remaining = limit
    partials: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, chunksize=chunksize, **options):
        if remaining is not None:
            chunk = chunk.iloc[:remaining]
            remaining -= chunk.shape[0]
        partials.append(
            chunk.groupby("station")["temperature"].agg(
                minimum="min", maximum="max", total="sum", count="count"
            )
        )
        if remaining is not None and remaining <= 0:
            break
    return merge_partials(partials)


def arrow_table_stats(
    path: Path, *, block_size: int, limit: int | None
) -> pd.DataFrame:
    """Stream Arrow blocks and aggregate them with Arrow's ``Table.group_by``."""
    partials = [
        pa.Table.from_batches([batch]).group_by("station").aggregate(ARROW_AGGREGATES)
        for batch in arrow_batches(path, block_size=block_size, limit=limit)
    ]
    merged = (
        pa.concat_tables(partials)
        .group_by("station")
        .aggregate(MERGE_AGGREGATES)
        .sort_by("station")
    )
    stats = merged.to_pandas().set_index("station")
    # Aggregating an aggregate column appends the function: ``temperature_sum``
    # merged with ``sum`` becomes ``temperature_sum_sum``.
    stats = stats.rename(
        columns={
            "temperature_min_min": "minimum",
            "temperature_max_max": "maximum",
            "temperature_sum_sum": "total",
            "temperature_count_sum": "count",
        }
    )
    stats["mean"] = stats["total"] / stats["count"]
    return stats[["minimum", "mean", "maximum"]]


def arrow_csv_stats(
    path: Path, *, block_size: int, limit: int | None
) -> pd.DataFrame:
    """Read Arrow blocks, convert to a pandas ArrowDtype frame, then ``groupby``."""
    partials: list[pd.DataFrame] = []
    for batch in arrow_batches(path, block_size=block_size, limit=limit):
        frame = pa.Table.from_batches([batch]).to_pandas(types_mapper=pd.ArrowDtype)
        partials.append(
            frame.groupby("station")["temperature"].agg(
                minimum="min", maximum="max", total="sum", count="count"
            )
        )
    return merge_partials(partials)


def merge_partials(partials: list[pd.DataFrame]) -> pd.DataFrame:
    """Combine per-chunk min/max/sum/count into sorted min/mean/max."""
    merged = pd.concat(partials)
    stats = merged.groupby(level=0, sort=True).agg(
        minimum=("minimum", "min"),
        maximum=("maximum", "max"),
        total=("total", "sum"),
        count=("count", "sum"),
    )
    stats["mean"] = stats["total"] / stats["count"]
    return stats[["minimum", "mean", "maximum"]].astype("float64")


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
        "--backend",
        choices=BACKENDS,
        default="pandas-arrow",
        help="storage/reader combination (default: pandas-arrow)",
    )
    parser.add_argument(
        "--chunksize",
        type=_positive_int,
        default=None,
        help="rows per chunk for pandas-* backends (bounded memory)",
    )
    parser.add_argument(
        "--block-size-mib",
        type=_positive_int,
        default=4,
        help="Arrow read block size in MiB for arrow-* backends (default: 4)",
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

    if args.backend == "pandas-python-strings":
        pd.options.mode.string_storage = "python"

    started = time.perf_counter()
    match args.backend:
        case "pandas-numpy" | "pandas-python-strings" | "pandas-arrow":
            options = pandas_read_options(arrow_floats=args.backend == "pandas-arrow")
            if args.chunksize is None:
                stats = pandas_stats(options, args.path, limit=args.limit)
            else:
                stats = pandas_stats_chunked(
                    options, args.path, chunksize=args.chunksize, limit=args.limit
                )
        case "arrow-csv":
            stats = arrow_csv_stats(
                args.path,
                block_size=args.block_size_mib << 20,
                limit=args.limit,
            )
        case "arrow-table":
            stats = arrow_table_stats(
                args.path,
                block_size=args.block_size_mib << 20,
                limit=args.limit,
            )
        case _:  # pragma: no cover - argparse restricts the choices
            raise AssertionError(args.backend)
    elapsed = time.perf_counter() - started

    print(format_results(stats))

    summary = (
        f"{stats.shape[0]} stations in {elapsed:.2f}s "
        f"[{args.backend}]"
    )
    if args.limit is None:
        summary += f" ({size / elapsed / 1e6:.1f} MB/s)"
    else:
        summary += f" (first {args.limit:,} rows)"
    print(summary, file=sys.stderr)


if __name__ == "__main__":
    main()
