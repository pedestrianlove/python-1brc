#!/usr/bin/env python3
"""Parse measurements.txt with an asyncio pipeline that overlaps I/O and compute.

The event loop never blocks on ``read``: a single reader thread performs the
blocking ``os.pread`` calls (regular files cannot be polled with epoll, so
``loop.add_reader`` would not help) and hands fully newline-terminated chunks
to the event loop through a bounded queue. While that thread waits for the
kernel/page cache, the loop is busy parsing the previous chunk, which is
exactly the overlap we want.

There is no fork, no process pool and no second parser: all parsing happens on
the event loop thread, so the workload stays single-core.

Usage:
    python src/01-parse_measurements_async.py [measurements.txt]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path("/home/jsl/Work/python-1brc/measurements.txt")
DEFAULT_CHUNK_SIZE = 8 << 20  # 8 MiB per read
DEFAULT_QUEUE_SIZE = 4  # chunks in flight -> bounded memory use


@dataclass(slots=True)
class StationStats:
    """Min/max/sum/count for one station, in one slotted object."""

    minimum: float
    maximum: float
    total: float
    count: int

    def add(self, temperature: float) -> None:
        if temperature < self.minimum:
            self.minimum = temperature
        elif temperature > self.maximum:
            self.maximum = temperature
        self.total += temperature
        self.count += 1

    @property
    def mean(self) -> float:
        return self.total / self.count


type StationTable = dict[bytes, StationStats]


def parse_chunk(chunk: bytes, stations: StationTable) -> int:
    """Aggregate one newline-terminated chunk into ``stations``.

    Keys stay as ``bytes`` because the file is ~1e9 lines but only a few
    hundred distinct stations: decoding once at output time is much cheaper
    than decoding every line.

    Returns:
        The number of measurements folded into ``stations``.
    """
    measurements = 0
    for line in chunk.split(b"\n"):
        if not line:
            continue
        if line.endswith(b"\r"):
            line = line[:-1]
        name, separator, raw_temperature = line.partition(b";")
        if not separator:
            continue

        try:
            temperature = float(raw_temperature)
        except ValueError:
            continue

        if (stats := stations.get(name)) is None:
            stations[name] = StationStats(temperature, temperature, temperature, 1)
        else:
            stats.add(temperature)
        measurements += 1
    return measurements


def format_results(stations: StationTable) -> str:
    """Render the 1BRC output line: ``name=min/mean/max``, sorted by name."""
    return "\n".join(
        f"{name.decode()}={stats.minimum:.1f}/{stats.mean:.1f}/{stats.maximum:.1f}"
        for name, stats in sorted(stations.items())
    )


async def _read_chunks(
    fd: int,
    chunk_size: int,
    queue: asyncio.Queue[bytes | None],
) -> None:
    """Read ``fd`` in chunks without blocking the loop, and enqueue them.

    Chunks always end on a newline so ``parse_chunk`` never sees a partial
    record. The tail of the last read is carried over to the next one.

    ``None`` is enqueued exactly once when the reader is done so the consumer
    can terminate; it is enqueued from ``finally`` so a failure cannot leave
    the consumer waiting forever.
    """
    carry = b""
    offset = 0
    try:
        while data := await asyncio.to_thread(os.pread, fd, chunk_size, offset):
            offset += len(data)
            buffer = carry + data if carry else data

            split_at = buffer.rfind(b"\n")
            if split_at < 0:
                # A whole chunk without a newline: keep accumulating.
                carry = buffer
                continue

            carry = buffer[split_at + 1 :]
            await queue.put(buffer[: split_at + 1])

        if carry:
            await queue.put(carry)
    finally:
        await queue.put(None)


async def _consume(
    queue: asyncio.Queue[bytes | None],
    stations: StationTable,
) -> int:
    """Drain the queue, parsing every chunk on the current (event loop) thread."""
    measurements = 0
    while (chunk := await queue.get()) is not None:
        measurements += parse_chunk(chunk, stations)
    return measurements


async def process(
    path: Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    queue_size: int = DEFAULT_QUEUE_SIZE,
) -> tuple[StationTable, int]:
    """Parse ``path`` concurrently: one reader thread, one parser (this loop)."""
    stations: StationTable = {}
    chunk_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=queue_size)

    fd = os.open(path, os.O_RDONLY)
    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(_read_chunks(fd, chunk_size, chunk_queue))
            consumer = group.create_task(_consume(chunk_queue, stations))
    finally:
        os.close(fd)

    return stations, consumer.result()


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
        "--chunk-size",
        type=_positive_int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"bytes per read (default: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--queue-size",
        type=_positive_int,
        default=DEFAULT_QUEUE_SIZE,
        help=f"chunks buffered between reader and parser (default: {DEFAULT_QUEUE_SIZE})",
    )
    return parser.parse_args(argv)


async def amain(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    size = args.path.stat().st_size

    started = time.perf_counter()
    stations, measurements = await process(
        args.path,
        chunk_size=args.chunk_size,
        queue_size=args.queue_size,
    )
    elapsed = time.perf_counter() - started

    print(format_results(stations))
    print(
        f"{measurements:,} measurements, {len(stations)} stations from "
        f"{size / 1e6:.1f} MB in {elapsed:.2f}s "
        f"({size / elapsed / 1e6:.1f} MB/s)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    asyncio.run(amain())
