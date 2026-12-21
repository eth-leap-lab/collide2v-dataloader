# Benchmarks

These scripts measure how fast `collide2v` reads COLLIDE-2V from EOS. They are not part of the
package and need the EOS mount (`/eos/project/f/foundational-model-dataset`). Only
`collide2v_v2.0` files are read.

Unless a section says otherwise, results were measured on a Kubernetes pod with 22 CPU cores and
90 GB of memory, with the EOS FUSE mount, Python 3.14 and Polars 2.2. Keep in mind:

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
columns, with or without `max_entries_per_event=128`. All sections except
[Interleave](#interleave) were measured with 0.1.0a1 and are not re-measured yet.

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

### Interleave

Cold reads with `scan` in 0.1.0a2: six processes as above, one collection, untruncated, batches
of 1000 events, unless noted.

| Case | Events | Runs | Wall time | First batch | Memory | Read |
|---|---|---|---|---|---|---|
| batches | 100k | 9 | 13 s (9–47) | 5.9 s | 3.8 GB | 1.1 GB |
| sink | 100k | 9 | 17 s (10–44) | – | 4.3 GB | 1.1 GB |
| shards | 100k | 9 | 20 s (9–34) | – | 4.4 GB | 1.2 GB |
| collect | 100k | 9 | 16 s (7–38) | – | 6.8 GB | 1.1 GB |
| batches, truncated at 128 | 100k | 9 | 14 s (8–22) | 6.7 s | 2.0 GB | 1.1 GB |
| sink, truncated at 128 | 100k | 9 | 17 s (9–26) | – | 2.0 GB | 1.1 GB |
| collect, truncated at 128 | 100k | 9 | 16 s (8–56) | – | 2.0 GB | 1.1 GB |
| batches, 5 HH processes | 30k | 3 | 3.5 s (3.0–4.0) | 3.4 s | 3.2 GB | 0.56 GB |
| batches, 5 HH processes, truncated at 128 | 30k | 3 | 3.0 s (2.9–22.9) | 2.9 s | 1.9 GB | 0.57 GB |
| batches, scalar columns | 1M | 3 | 20 s (18–21) | 1.0 s | 0.9 GB | 0.07 GB |
| collect, scalar columns | 1M | 3 | 18 s (18–19) | – | 1.1 GB | 0.07 GB |
| `head(10)`, 52 processes | 10 | 3 | 0.6 s (0.4–1.7) | – | 1.4 GB | 0.13 GB |
| batches, 52 processes | 520k | 3 | 31 s (18–32) | 5.0 s | 11.2 GB | 5.9 GB |
| batches, all columns, 2 processes | 20k | 3 | 38 s (37–46) | 28 s | 11.8 GB | 4.4 GB |
| batches, all columns, 2 processes, truncated at 128 | 20k | 6 | 143 s (31–441) | 32 s | 9.8 GB | 4.4 GB |

Sinks write `row_group_size=500`; shards use `pl.PartitionBy(..., max_rows_per_file=1000)`.
Scalar columns are `Event`, `L1T_MET` and `FullReco_MET` of six other processes (minbias,
QCD_HT500to700, ZJetsTobb, hadronic tt, WJetsToQQ, gamma).

Memory grows with the number of processes and the width of the selection, not with the number of
events. Wall times vary a lot between runs: the same case had medians up to 3× apart on two
machines. With the files in the page cache, the 100k-event cases take about 1 s.

Batches of one collection from six other processes (QCD_HT1000to2000, QCD_HT700to1000,
ZJetsTocc, ZJetsTovv, leptonic tt, WJetsToLNu):

| Events | Runs | Wall time | Events/s | First batch | Memory | Read |
|---|---|---|---|---|---|---|
| 100k | 3 | 17 s (10–23) | 6,000 | 14 s | 3.2 GB | 1.1 GB |
| 300k | 3 | 43 s (37–44) | 7,000 | 10 s | 4.2 GB | 3.4 GB |
| 1M | 3 | 135 s (128–136) | 7,400 | 6.1 s | 4.9 GB | 11.3 GB |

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

The interleave tables were measured with Python 3.12, Polars 2.2.0 and 124 Polars threads on two
Kubernetes pods with the EOS FUSE mount (62 cores and 750 GB; 190 cores and 1.5 TB), with other
jobs on the same hosts. The six-process rows pool both pods; the others are from the 62-core pod,
and the event-count table from the 190-core pod. They used a separate harness (not in this
repository) that runs the cases of `loader.py` in fresh processes. About 40% of the files of a
run had been read on the pod before and were dropped from its page cache first; EOS may still
have held them in its own cache. Memory is the peak resident memory (`VmHWM`). The truncated
all-columns row was measured later, when EOS was slower; its wall times do not compare with the
other rows.

`--quick` runs a smaller version and writes to separate files. `--seed` picks other files, so
that a second run reads cold files again. Results are appended to `benchmarks/results/*.jsonl`
(not committed) together with the machine, Python, Polars and git versions.

The scripts record wall time, the bytes read through the FUSE mount (`rchar` in
`/proc/self/io`, which counts page-cache hits too) and the increase of peak memory over the
process baseline. `--threads` sets `POLARS_MAX_THREADS`.
