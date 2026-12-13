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
| `src/05-parse_measurements_pandas_arrow.py` | pandas/pyarrow Arrow storage and reader (`--backend`, see below) |

All emit identical `name=min/mean/max` stdout (`00-` ≡ `02-` on a 2M-row subset;
`04-` and every `05-` backend byte-identical to `02-` on the full file).
`05-` backends: `pandas-numpy`, `pandas-python-strings`, `pandas-arrow`,
`arrow-csv`, `arrow-table` (default `pandas-arrow`).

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

### Thread-pool tuning

Polars sizes its global pool from the CPU affinity mask **at import**:
`taskset -c 0` gives `pl.thread_pool_size() == 1` and a single OS thread, while
`taskset -c 0,1` gives 2. There is no hidden second worker on one core, so
forcing `POLARS_MAX_THREADS=1` changes nothing: 46.9–47.0 s, identical to the
default (one 52.1 s run at 90% CPU was host interference, not config).

Knobs measured on the 100 M-row subset, one core:

| knob | wall |
| --- | ---: |
| default (1 thread, streaming engine) | 4.71–4.74 s |
| `POLARS_MAX_THREADS=2` / `=4` on one core | 4.80 / 4.92 s |
| `--engine in-memory` | 5.27–5.29 s |
| streaming chunk 100 k … 5 M | 4.69–4.73 s |
| `low_memory=True` | 4.78–4.83 s |
| `encoding="utf8-lossy"` | 5.67 s |
| `empty_string_is_null=False` | 4.71–4.73 s |
| `null_values=[]` / `[""]` | 4.88 / 4.99 s |

The current settings are already the optimum: one thread, streaming engine,
default chunk size, `infer_schema=False`, `quote_char=None`. UTF-8 validation
is cheaper than the lossy path, and extra threads only add contention.

On two cores a little oversubscription does help fill stalls: **4 threads take
25.2 s vs 25.8 s with 2** (CPU 184% → 193%), but at **615 vs 389 MiB** RSS and
more total CPU (48.8 vs 47.5 s), so it is not a default.

Caveat: because the pool is created at import, pin from outside
(`taskset ... python`), not with `os.sched_setaffinity()` after `import polars`;
the latter leaves 32 workers on one core (100 M: 5.4 s and 2.0 GiB vs 4.7 s and
274 MiB).

### pandas vs single-core Polars

pandas 3.1.2 / NumPy 2.5.5 / pyarrow 26.0.1, full file, one core
(`taskset -c 0`):

| implementation | storage / reader | wall | peak RSS | throughput |
| --- | --- | ---: | ---: | ---: |
| `00-` plain Python loop | — | ~8 min+ | — | — |
| `05-` `pandas-python-strings` | Python `str` + NumPy (pre-pyarrow `04-`) | 122.0 s | 59,034 MiB | 8.2 M rows/s |
| `04-` pandas, current default | Arrow `str` + NumPy | 75.0 s | 66,620 MiB | 13.3 M rows/s |
| `05-` `pandas-arrow`, whole file | Arrow `str` + Arrow `double` | 143.9 s | 72,461 MiB | 6.9 M rows/s |
| `05-` `pandas-numpy`, 5 M chunks | Arrow `str` + NumPy | 76.0 s | 624 MiB | 13.2 M rows/s |
| `05-` `pandas-arrow`, 5 M chunks | Arrow `str` + Arrow `double` | 76.2 s | 589 MiB | 13.1 M rows/s |
| `05-` `arrow-csv`, 4 MiB blocks | Arrow reader + pandas `groupby` | 82.8 s | 412 MiB | 12.1 M rows/s |
| `05-` `arrow-table`, 4 MiB blocks | Arrow reader + Arrow `group_by` | **67.3 s** | **402 MiB** | **14.9 M rows/s** |
| `02-` Polars, streaming engine | Arrow binview | **46.5 s** | **270 MiB** | **21.5 M rows/s** |

Findings:

- **Arrow storage alone is worth ~1.6×.** The same pandas code and C parser
  take 122 s with Python-string storage and 75 s once pandas 3 uses
  Arrow-backed strings (its default when `pyarrow` is installed). A large part
  of the old 2.6× gap was indeed representation.
- **Polars is still 1.45–1.6× faster.** The pure-Arrow pipeline
  (`arrow-table`) takes 67.3 s and the best chunked pandas+Arrow run 76.2 s;
  Polars takes 46.5 s. So Arrow narrows the gap but does not close it, and
  Polars also uses 2.2× less RSS than chunked pandas (270 vs 589 MiB).
- **Whole-file `dtype_backend="pyarrow"` is a trap at 1 B rows:** reading takes
  111.5 s vs 49.3 s with NumPy dtypes (group-by is comparable, 27.1 vs 24.4 s).
  pandas converts block by block and scales badly. Chunking fixes it completely
  (5 M rows: 76.2 s, 589 MiB), as does streaming `pyarrow.csv`.
- **Chunking is free and cuts memory ~107×.** 5 M-row chunks match whole-file
  speed (76.0–76.2 s vs 75.0 s) with **589–624 MiB instead of 66.6 GiB**, for
  both NumPy and Arrow float storage. It is the sane pandas default at this
  scale.
- **Streaming Arrow is fast and compact:** 402–412 MiB, versus 65–72 GiB for
  a whole-file pandas frame.
- **`taskset` does not help pandas.** `read_csv` + `groupby` is already
  single-threaded: at 100 M rows pinning changed wall time by <1% (12.21 s vs
  12.29 s). The old 7% full-file gap was noise, not a reproducible win.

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

## perf: what Arrow does and does not fix

Full file, each pinned to core 0, `perf stat` + `perf record -F 199 -g`. All
three ran at the same effective **~4.78 GHz**, so cycles map directly to time.
"Python str" is the old `04-` baseline from before `pyarrow` was installed;
"Arrow table" is `05- --backend arrow-table`.

| counter | pandas, Python str (`04-`, chunked) | Arrow table (`05-`) | Polars (`02-`) |
| --- | ---: | ---: | ---: |
| wall | 125.6 s | 67.5 s | 46.9 s |
| instructions | 1.67e12 | 9.70e11 | 7.69e11 |
| cycles | 6.04e11 | 3.23e11 | 2.25e11 |
| IPC | 2.76 | 3.00 | 3.42 |
| branches | 3.99e11 | 1.75e11 | 1.16e11 |
| branch misses | 3.30e9 | 3.12e9 | 1.05e9 |
| L1D load misses | 16.5e9 | 4.16e9 | 5.19e9 |
| cache misses | 1.84e9 | 0.56e9 | 0.45e9 |
| page faults | 19.4 M | 63.7 M | 0.74 M |
| user / sys time | 104.1 / 21.6 s | 65.4 / 2.3 s | 44.7 / 2.4 s |

Where the time goes (self-time shares from `perf report`, × wall):

| phase | pandas, Python str | Arrow table | Polars |
| --- | ---: | ---: | ---: |
| CSV parse + value construction | ~63 s | ~43 s | ~32 s |
| hash group-by + reductions | ~26 s | ~15 s | ~11 s |
| kernel + other | ~37 s | ~9 s | ~4 s |

Findings:

- **Arrow fixes the representation problem.** Instructions fall from 1.67e12 to
  9.70e11 (1668 → 970 per row) and IPC rises from 2.76 to 3.00. The Python-string
  path spent ~50% of cycles in parser/converter/missing-value libraries and
  ~17% in the kernel; Arrow builds binary views directly. Its remaining hot
  spots are `BlockParserImpl` (26%), `StringToFloat` (13%), the double/string
  converters (18%) and UTF-8 validation (6%).
- **Polars still does less work.** Against the Arrow pipeline it executes
  1.26× fewer instructions with 1.14× better IPC → 1.44× fewer cycles. The
  residual is the parser: on a 100 M-row subset `pyarrow.csv` alone takes 5.2 s,
  more than Polars' 4.7 s end-to-end, and Arrow's `group_by` adds another 1.6 s.
- **Group-by is no longer the differentiator.** Arrow's SwissTable + AVX2
  hashing with grouped min/max consumes ~20% of its cycles versus ~24% for
  Polars' `BinviewHashHotGrouper`. pandas' `groupby` on top of the Arrow reader
  (`arrow-csv`) still adds ~15 s, but the Arrow kernel itself is competitive.
- **Page faults are not the residual.** Arrow takes 63.7 M minor faults to
  Polars' 0.74 M, yet both spend ~2.4 s in the kernel: recycling 4 MiB blocks
  is cheap. The old chunked path's 21.6 s of sys time came from 200 fresh chunk
  allocations and reads, not from the aggregation itself.

Counters were multiplexed (~45% coverage) and are scaled estimates, but the
instruction/cycle/IPC ratios match the wall-time gap.

## Profiling

- `scripts/profile_cpu_polars.py` — cProfile plus per-section query probes
  (cProfile alone shows `collect()` = 99.97% of runtime, as the work is in Rust).
- `scripts/measure_memory.py` / `scripts/mem_probe.py` — peak RSS per query
  shape, default vs pinned, one fresh process per shape.
- `05- --backend ...` — swap pandas storage (Python strings, Arrow strings,
  Arrow floats) or the reader (`pandas` C parser vs `pyarrow.csv`) while keeping
  identical output, to separate representation from execution engine.
- `perf` comparison — run each implementation under
  `taskset -c 0 perf stat -e ...` and `taskset -c 0 perf record -F 199 -g`,
  then `perf report --stdio --no-children -g none --sort dso,symbol` for
  per-library/per-symbol self time.

Note: `systemd-run --user --scope -p AllowedCPUs=...` is a no-op in this
environment because the `cpuset` controller is not delegated to the user
manager; `CPUQuota` works but is redundant with `taskset`.
