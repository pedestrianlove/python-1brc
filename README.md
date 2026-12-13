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

All emit identical `name=min/mean/max` stdout (verified `00-` ≡ `02-` on a 2M-row subset).

## Benchmark

Full `measurements.txt`: **13.8 GB, 1,000,000,000 rows, 413 stations**.
32-vCPU Linux box, Polars 2.x streaming engine, warm page cache.
`taskset` sets affinity; Polars sizes its thread pool to the available CPUs
(`pl.thread_pool_size()`), so `taskset` also limits workers.

### End-to-end (`02-`, full file)

| config | wall | peak RSS | CPU | throughput |
| --- | ---: | ---: | ---: | ---: |
| default (≈25 threads) | 6.96 s | 3751 MiB | 2512% | 144 M rows/s |
| `taskset -c 0,1` | 26.00 s | 408 MiB | 184% | 38 M rows/s |
| `taskset -c 0` | 46.81 s | 271 MiB | 99% | 21 M rows/s |
| 2× `taskset -c 0` / `-c 1` | 47.3–47.5 s each (group 47.45 s) | 269–270 MiB each | 99% each | 21 M rows/s each, 42 M/s total |

Findings:

- **2 cores:** 3.7× slower than default but **9.2× less memory**.
- **1 core:** 6.7× slower, **13.8× less memory**, and **3.7× less total CPU time**
  (46.8 s vs 174.9 s). At ~25 threads most extra cycles go to coordination and
  memory contention: throughput per core drops from ~21 M rows/s to ~6 M rows/s.
- **Two independent 1-core processes** on distinct cores show **no contention**:
  +1% wall and unchanged RSS versus one 1-core instance, while aggregate
  throughput doubles (42 M rows/s). That slightly beats one 2-core Polars
  process (38 M rows/s) for ~32% more total RAM (540 vs 408 MiB).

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

## Profiling

- `scripts/profile_cpu_polars.py` — cProfile plus per-section query probes
  (cProfile alone shows `collect()` = 99.97% of runtime, as the work is in Rust).
- `scripts/measure_memory.py` / `scripts/mem_probe.py` — peak RSS per query
  shape, default vs pinned, one fresh process per shape.

Note: `systemd-run --user --scope -p AllowedCPUs=...` is a no-op in this
environment because the `cpuset` controller is not delegated to the user
manager; `CPUQuota` works but is redundant with `taskset`.
