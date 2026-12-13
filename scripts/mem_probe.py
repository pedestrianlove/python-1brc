#!/usr/bin/env python3
"""Execute one Polars query shape once, for peak-RSS measurement.

Used by ``scripts/measure_memory.py`` together with ``/usr/bin/time -v`` so
that each shape gets a fresh process and its peak RSS is attributable.
"""

from __future__ import annotations

import argparse
import importlib.util
import types
from pathlib import Path

import polars as pl

IMPL = Path(__file__).resolve().parent.parent / "src" / "02-parse_measurements_polars.py"
DEFAULT_PATH = Path("/home/jsl/Work/python-1brc/measurements.txt")

SHAPES = ("count", "string", "float", "group", "agg", "sorted")


def load_impl() -> types.ModuleType:
    """Import ``02-parse_measurements_polars.py`` (not a valid module name)."""
    spec = importlib.util.spec_from_file_location("cpu_polars_impl", IMPL)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise RuntimeError(f"cannot load {IMPL}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_queries(lf: pl.LazyFrame) -> dict[str, pl.LazyFrame]:
    temperature = pl.col("temperature")
    agg = (
        lf.group_by("station")
        .agg(
            temperature.min().alias("min"),
            temperature.mean().alias("mean"),
            temperature.max().alias("max"),
        )
    )
    return {
        "count": lf.select(pl.len()),
        "string": lf.select(pl.col("station").str.len_bytes().sum()),
        "float": lf.select(temperature.sum()),
        "group": lf.group_by("station").agg(pl.len().alias("count")),
        "agg": agg,
        "sorted": agg.sort("station"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("shape", choices=SHAPES)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--engine", choices=("streaming", "in-memory"), default="streaming")
    args = parser.parse_args()

    impl = load_impl()
    lf = impl.scan_measurements(args.path, limit=args.limit)
    df = build_queries(lf)[args.shape].collect(engine=impl.CPU_ENGINES[args.engine])
    print(f"{args.shape}: {df.height} rows")


if __name__ == "__main__":
    main()
