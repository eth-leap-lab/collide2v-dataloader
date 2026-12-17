# Benchmarks

These scripts measure how fast `collide2v` reads COLLIDE-2V from EOS. They are not part of the
package and need the EOS mount (`/eos/project/f/foundational-model-dataset`). Only
`collide2v_v2.0` files are read.

All results were measured on a Kubernetes pod with 22 CPU cores and 90 GB of memory, with the EOS
FUSE mount, Python 3.14 and Polars 2.2. Keep in mind:

- Reads from EOS are mostly limited by I/O, and EOS is shared: wall times vary between runs by up
  to an order of magnitude. Bytes read and memory are stable.
- A file is *cold* the first time this machine reads it and *warm* afterwards, when it is served
  from the local page cache. Training reads most events once, so cold is the realistic case.

Each case runs in a fresh Python process. Tables show the median of 3 runs, with the range of the
wall time.

## Row-group size

Parquet files are split into row groups, and a reader can only skip whole row groups. Most v2.0
files have row groups of 1k events, but some (HH, VBFH, VH and a few early WJets and tt files) are
a single row group of 10k events. This benchmark reads the first *n* events of one file with
`pl.scan_parquet(file).head(n)`, for files of both layouts of the same process (WJetsToLNu).

![Wall time and bytes read vs events read, for one collection and for all columns](plots/rowgroups.png)

With one row group, reading a single event costs as much as reading the whole file. Only the
last, partly read file of a process is affected, so the layout matters most for small reads: a
quick look at the data, a validation split, or a mix of many processes with few events each.

## Loader

Common uses of `collide2v.scan`: six processes (ggHbb, ggHgammagamma, minbias, QCD_HT250to500,
ZJetsToQQ, semileptonic tt) in a flat mix, reading either one collection (`L1T_PUPPIPart`) or all
columns, with or without `max_entries_per_event=128`.

### Collecting 10k events

`scan(n_events=10_000, ...).collect()`, six processes.

| Columns | `max_entries_per_event` | Wall time | Events/s | Read | Memory |
|---|---|---|---|---|---|
| one collection | 128 | 1.2 s (1.2–2.1) | 8,300 | 0.13 GB | 0.7 GB |
| one collection | none | 4.2 s (3.9–4.9) | 2,400 | 0.13 GB | 1.5 GB |
| all | 128 | 53 s (52–66) | 190 | 2.6 GB | 5.5 GB |
| all | none | 84 s (81–89) | 120 | 2.6 GB | 19.6 GB |

Truncation does not reduce the bytes read (whole lists are still decoded), but it saves time and memory
downstream. Reading all columns costs about 20× more than one collection.

### Streaming 100k events

One collection, six processes. `collect_batches(chunk_size=1000)` consumed in a loop, or
`sink_parquet` to local disk with the default row group size (a `row_group_size` such as 500
lowers the writer's memory; not benchmarked yet). "First batch" is the time until the loop gets its first batch.

| How | `max_entries_per_event` | `streaming_chunk_size` | Wall time | First batch | Memory |
|---|---|---|---|---|---|
| batches | 128 | default | 20 s (15–21) | 19.7 s | 2.0 GB |
| batches | 128 | 250 | 15 s (9–16) | 14.5 s | 2.0 GB |
| batches | none | default | 22 s (19–28) | 19.1 s | 10.9 GB |
| batches | none | 250 | 14 s (12–16) | 11.5 s | 9.3 GB |
| sink | 128 | default | 10 s (9–11) | – | 2.2 GB |
| sink | none | default | 24 s (21–28) | – | 13.3 GB |

The first batch arrives only shortly before the last: Polars' streaming `merge_sorted`, which
interleaves the processes, reads far ahead of its output (see the caveat in the main README).
A smaller `streaming_chunk_size` brings it forward somewhat. Without truncation, memory grows with
the output size.

Without the interleave (`interleave=False`, a separate run on other files, with the interleaved
cases repeated for comparison):

| How | `max_entries_per_event` | `interleave` | Wall time | First batch | Memory |
|---|---|---|---|---|---|
| batches | 128 | True | 14 s (9–15) | 13.2 s | 1.9 GB |
| batches | 128 | False | 15 s (13–15) | 2.3 s | 1.1 GB |
| batches | none | True | 21 s (19–35) | 16.4 s | 10.8 GB |
| batches | none | False | 18 s (14–20) | 2.5 s | 1.3 GB |
| sink | 128 | True | 12 s (11–13) | – | 2.1 GB |
| sink | 128 | False | 18 s (17–19) | – | 1.8 GB |
| sink | none | True | 24 s (22–26) | – | 13.0 GB |
| sink | none | False | 17 s (14–18) | – | 7.9 GB |

Without the interleave the first batch comes right away and streaming memory stays at about 1 GB
even untruncated; total time is about the same.

### Other cases

10k events, one collection.

| Case | Wall time | Events/s | Memory |
|---|---|---|---|
| 1 process, `collide2v.scan` | 3.1 s (1.7–3.5) | 3,300 | 0.6 GB |
| 1 process, plain `pl.scan_parquet(files, n_rows=n)` | 4.2 s (2.0–4.5) | 2,400 | 0.6 GB |
| all processes, flat, truncated at 128 | 8.4 s (8.3–10.6) | 1,200 | 0.8 GB |
| 6 processes, cross-section mix, truncated at 128 | 3.1 s (2.2–3.9) | 3,200 | 0.7 GB |
| building the query (`scan(...)` without collecting) | 0.06 s | – | – |
| `pad_to_rect` on the collected frame | 0.03 s | 310,000 | – |

The loader adds no overhead over plain Polars on the same files; building the query and padding
are negligible next to the read.

## Reproducing

```bash
uv run --group bench benchmarks/rowgroups.py   # about 20 min
uv run benchmarks/loader.py                    # about 30 min
uv run --group bench benchmarks/plot.py
```

`--quick` runs a smaller version and writes to separate files. `--seed` picks other files, so
that a second run reads cold files again. Results are appended to `benchmarks/results/*.jsonl`
(not committed) together with the machine, Python, Polars and git versions.

The scripts record wall time, the bytes read through the FUSE mount (`rchar` in
`/proc/self/io`, which counts page-cache hits too) and the increase of peak memory over the
process baseline. `--threads` sets `POLARS_MAX_THREADS`.
