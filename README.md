# python-1brc

Python implementations of the [One Billion Row Challenge](https://github.com/gunnarmorling/1brc):
parse `station;temperature` rows and report `min/mean/max` per station.

## Implementations

| file | approach |
| --- | --- |
| `src/00-parse_measurements.py` | plain Python loop, reference output |
| `src/01-parse_measurements_async.py` | asyncio pipeline: reader thread + event-loop parser, bounded queue |
| `src/02-parse_measurements_polars.py` | Polars CPU engine (`--engine streaming` or `in-memory`) |
| `src/03-parse_measurements_polars_gpu.py` | Polars GPU engine (`cudf-polars`, CUDA) |
| `src/04-parse_measurements_pandas.py` | pandas C parser + `groupby` (`--chunksize` for bounded memory) |

All emit identical `name=min/mean/max` stdout (`00-` ≡ `02-` on a 2M-row subset;
`04-` byte-identical to `02-` on the full file).

## Benchmark

Full `measurements.txt`: **13.8 GB, 1,000,000,000 rows, 413 stations**.
AMD Ryzen 9 5950X: **16 physical cores / 32 SMT threads** (siblings
`(0,16) … (15,31)`), single NUMA node. Polars 2.x streaming engine, warm page
cache. `taskset` sets affinity; Polars sizes its thread pool to the available
CPUs (`pl.thread_pool_size()`), so `taskset` also limits workers.

### End-to-end (`02-`, full file)

| config | wall | peak RSS | CPU | throughput |
| --- | ---: | ---: | ---: | ---: |
| default (≈25 threads) | 6.96 s | 3751 MiB | 2512% | 144 M rows/s |
| `taskset -c 0,1` | 26.00 s | 408 MiB | 184% | 38 M rows/s |
| 1 core (`-c 0` … `-c 31`) | 46.5–50.3 s | 268–271 MiB | 99% | 20–22 M rows/s |
| 2× 1 core, distinct physical cores (0, 8) | 48.7–49.0 s each (group 49.0 s) | 267–269 MiB each | 99% each | 20 M/s each, **41 M/s total** |
| 2× 1 core, SMT siblings (0, 16) | 83.0 s each | 266–268 MiB each | 99% each | 12 M/s each, **24 M/s total** |

Findings:

- **2 cores:** 3.7× slower than default but **9.2× less memory**.
- **1 core:** 6.7× slower, **13.8× less memory**, and **3.7× less total CPU time**
  (46.8 s vs 174.9 s). At ~25 threads most extra cycles go to coordination and
  memory contention: throughput per core drops from ~21 M rows/s to ~6 M rows/s.
- **Two 1-core processes on distinct physical cores** have no systematic
  contention: per-instance wall varies ±5% (run-to-run), RSS is unchanged, and
  aggregate throughput doubles to 41 M rows/s — slightly better than one 2-core
  Polars process (38 M rows/s) for ~31% more total RAM (536 vs 408 MiB).
- **Never pair SMT siblings for concurrent single-thread runs:** `(0, 16)`
  makes each instance ~78% slower (83 s) and yields only 24 M rows/s total.

### Choosing a core

Single instance, full file:

| pinned CPU | wall |
| --- | ---: |
| 0 | 46.48 s |
| 8 | 50.25 s |
| 16 (SMT sibling of 0) | 46.88 s |
| 31 (SMT sibling of 15) | 48.97 s |

Pinning to a higher-index core does **not** help: cpu0 was fastest and the other
physical cores tested were 1–8% slower (single runs, ~1–2% run-to-run noise).
With one NUMA node this is core-to-core boost / host-scheduling variation, not
memory locality. RSS is identical (~270 MiB). The important topology rule is to
spread concurrent instances across physical cores, not SMT siblings.

### pandas vs single-core Polars

pandas 3.1.2 / NumPy 2.5.5, full file, one core (`taskset -c 0` unless noted):

| implementation | wall | peak RSS | throughput |
| --- | ---: | ---: | ---: |
| `00-` plain Python loop | ~8 min+ | — | — |
| `04-` pandas, whole file | 123.5 s | 58,999 MiB (57.6 GiB) | 8.1 M rows/s |
| `04-` pandas, whole file (unpinned) | 132.9 s | 58,998 MiB | 7.5 M rows/s |
| `04-` pandas, `--chunksize 5000000` | 124.8 s | 467 MiB | 8.0 M rows/s |
| `04-` pandas, chunked (unpinned) | 126.0 s | 467 MiB | 7.9 M rows/s |
| `02-` Polars, streaming engine | **46.5 s** | **270 MiB** | **21.5 M rows/s** |

Findings:

- **`taskset` does not help pandas.** `read_csv` + `groupby` is already
  single-threaded: at 100 M rows pinning changed wall time by <1% (12.21 s vs
  12.29 s). The 7% gap on the full file (123.5 s pinned vs 132.9 s unpinned) is
  noise / scheduling, not a reproducible win, and total CPU time is the same.
- **Chunking is free and cuts memory 126×.** 5 M-row chunks run as fast as
  loading all 1 B rows (124.8 s vs 123.5 s) with **467 MiB instead of 57.6 GiB**.
  The whole-file path needs more RAM than many machines have; chunked is the only
  sane pandas default at this scale.
- **pandas ≈4× faster than `00-`, but ≈2.7× slower than one-core Polars** and
  uses 1.7× its memory even when chunked; whole-file pandas uses ~218× the RSS.
  Per-core throughput is 8 M rows/s vs Polars' 21.5 M rows/s.

### Memory is thread-bound, not data-bound

Peak RSS of the aggregation query (MiB, baseline subtracted):

| rows | default threads | 2 cores |
| --- | ---: | ---: |
| 100 M | 3594 | 346 |
| 1 B | 3713 | 344 |

≈150–225 MiB per active worker, flat with row count. Pinned RSS is
data-size independent; default RSS scales with thread count.

### Section profile (`02-`, full file, default threads)

| section | time | share |
| --- | ---: | ---: |
| CSV read + line handling | 0.49 s | 7% |
| station string parse (UTF-8) | 4.42 s | 65% |
| hash group-by | 0.50 s | 7% |
| temperature parse + min/mean/max | 1.40 s | 21% |
| sort (413 rows) | 0.01 s | 0% |
| format + print | 0.001 s | 0% |

String decoding dominates; sort and Python-side work are noise. On 2 cores the
shares shift (string ≈39%, temperature ≈32%, group-by ≈19%) because per-thread
overheads no longer hide the other stages.

## perf: where Polars' 2.6× comes from

Dedicated low-level comparison of `04-` pandas (chunked) vs `02-` Polars
(streaming) on the full file, each pinned to core 0 (`taskset -c 0`), measured
with `perf stat` and sampled with `perf record -F 199 -g`. Both ran at the same
effective **~4.8 GHz**, so cycles map directly to time.

| counter | pandas chunked | Polars streaming | ratio |
| --- | ---: | ---: | ---: |
| wall | 125.6 s | 47.6 s | 2.6× |
| instructions | 1.67e12 | 7.70e11 | 2.2× |
| cycles | 6.04e11 | 2.27e11 | 2.7× |
| IPC | 2.76 | 3.39 | 1.23× |
| branches | 3.99e11 | 1.16e11 | 3.4× |
| branch misses | 3.30e9 | 1.05e9 | 3.1× |
| L1D load misses | 16.5e9 | 5.24e9 | 3.1× |
| cache misses | 1.84e9 | 0.43e9 | 4.3× |
| page faults | 19.4 M | 0.76 M | 25× |
| user / sys time | 104.1 / 21.6 s | 45.1 / 2.4 s | 2.3× / 8.9× |

Where the cycles go (self-time, from `perf report`):

| phase | pandas | Polars |
| --- | ---: | ---: |
| CSV read + value construction | ~63 s (50%) | ~33 s (69%) |
| group-by | ~26 s (21%) | ~8 s (17%) |
| kernel / page-fault handling | ~21 s (17%) | ~2.4 s (5%) |
| min/mean/max reduction | in group-by | ~3.3 s (7%) |

Findings:

- **The win is mostly less work, not better IPC.** Polars executes 2.2× fewer
  instructions and its IPC is only 1.23× better; ~4/5 of the speedup is simply
  doing less per row (770 vs 1668 instructions/row).
- **pandas boxes every field into Python objects.** Its 5 M-row chunk costs
  313 MiB (47-byte `str` object + 8-byte pointer per station), and
  `parsers`/`pandas_parser`/`lib`/`missing` own ~50% of cycles. Polars writes
  `fast_float` values and 16-byte Arrow binary views, with short station names
  stored inline, so it needs no per-row allocation.
- **Group-by is ~3× cheaper in absolute terms** (≈26 s vs ≈8 s): pandas hashes
  Python string objects again for every chunk (`hashtable` 16% + `groupby` 5% of
  cycles); Polars runs one streaming `BinviewHashHotGrouper` over the binary
  views (`HotGrouper` 15% + `HashKeys` 2% of a much smaller cycle budget).
- **Chunking bounds RSS but does not reuse memory.** 200 chunks of ~313 MiB
  each (≈63 GiB allocated in total, plus group-by temporaries) cause 19.4 M
  minor page faults (≈76 GiB first-touched) and 21.6 s of kernel time — 17% of
  pandas' runtime. Polars recycles buffers: 0.76 M faults and 2.4 s sys time.

Counters were multiplexed (~45% coverage) and are scaled estimates, but the
instruction/cycle/IPC ratios match the wall-time gap.

## Profiling

- `scripts/profile_cpu_polars.py` — cProfile plus per-section query probes
  (cProfile alone shows `collect()` = 99.97% of runtime, as the work is in Rust).
- `scripts/measure_memory.py` / `scripts/mem_probe.py` — peak RSS per query
  shape, default vs pinned, one fresh process per shape.
- `perf` comparison — run each implementation under
  `taskset -c 0 perf stat -e ...` and `taskset -c 0 perf record -F 199 -g`,
  then `perf report --stdio --no-children -g none --sort dso,symbol` for
  per-library/per-symbol self time.

Note: `systemd-run --user --scope -p AllowedCPUs=...` is a no-op in this
environment because the `cpuset` controller is not delegated to the user
manager; `CPUQuota` works but is redundant with `taskset`.
