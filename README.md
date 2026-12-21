# Dataloader for COLLIDE-2V

[![CI](https://github.com/eth-leap-lab/collide2v-dataloader/actions/workflows/ci.yml/badge.svg)](https://github.com/eth-leap-lab/collide2v-dataloader/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/eth-leap-lab/collide2v-dataloader/blob/main/LICENSE)
[![Polars](https://img.shields.io/badge/built%20with-Polars-CD792C?logo=polars&logoColor=white)](https://pola.rs)

This repo provides `collide2v`, a small Python package to select, mix and stream events from the
[COLLIDE-2V](https://huggingface.co/datasets/fastmachinelearning/collide-2v) dataset.

- **Discover** the processes, collections and variables in the dataset.
- **Select** events by exact counts per process, or a total split flat, by cross section or by
  custom weights. Every prefix of the output has the requested mix.
- **Choose columns** by collection (e.g. `L1T_PUPPIPart`), optionally keeping only the first N
  objects per event.
- **Stream** the result: you get a lazy [Polars](https://pola.rs) query, so you can collect it in
  memory, iterate over batches or write it to disk. Only the files, row groups and columns you
  need are read.
- **Deterministic**: the same arguments and seed give the same events in the same order (not yet
  guaranteed across releases or data updates).
- **Pin** the dataset version (default `collide2v_v2.0`).

## Install

Needs Python ≥ 3.11; the dependencies are `polars>=2.2`, `pyarrow>=15` (to read the files row
group by row group) and `cloudpickle` (so that a scan can be pickled, e.g. for `spawn` workers). Reading the data needs the CERN EOS
mount and read access to the `foundational-model-dataset` project (without it only
`list_processes` works).

For now the package is on TestPyPI only:

```bash
pip install --pre --index-url https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/ collide2v              # or "collide2v[notebooks]"
```

From a clone: `pip install -e ".[notebooks]"`.

The `notebooks` extra adds JupyterLab and numpy for the tutorial.

## Quickstart

```python
import collide2v
import polars as pl

collide2v.list_processes()      # process | n_available | xsec_pb
collide2v.list_collections()    # collection | variables

lf = collide2v.scan(
    n_events=10_000,
    mix="flat",                                    # or {"minbias": 3, "HH_4b": 1, ...}
    processes=["minbias", "ggHbb", "HH_4b"],
    collections=["L1T_PUPPIPart", "L1T_JetPuppiAK4"],
    max_entries_per_event=128,                     # or {"L1T_PUPPIPart": 128, "L1T_JetPuppiAK4": 8}
    seed=1,
)

df = lf.collect()                                  # in memory
for batch in lf.collect_batches(chunk_size=1000):  # streamed
    ...
lf.sink_parquet("subset.parquet", row_group_size=500)  # one local file
lf.sink_parquet(                                   # sharded
    pl.PartitionBy("out/", max_rows_per_file=1000), row_group_size=500, mkdir=True
)
```

All arguments are described in `help(collide2v.scan)`.
[`notebooks/tutorial.ipynb`](https://github.com/eth-leap-lab/collide2v-dataloader/blob/main/notebooks/tutorial.ipynb) shows more usage: train/test splits,
padding to fixed-size arrays and custom object selections.

## Data access

Data is read from the CERN EOS mount,
`/eos/project/f/foundational-model-dataset/samples/production_final`. Reading from Hugging Face
is planned.

## Caveats

- **Dataset versions.** The default is `collide2v_v2.0`.
  Six processes exist only in v1.0 so far (`ttW_incl`, `ttZ_incl`, `upsilon_to_leptons`,
  `QCD_HT50tobb`, `VVV_incl`, `tri_gamma`); pass `dataset_version="collide2v_v1.0"` to use them.
- **Cross sections are work in progress and in part wrong.** They are a proof of principle, not
  for physics results, taken from the
  [COLLIDE sample page](https://bmaier.web.cern.ch/bmaier/collide/index.html) (CERN login). `mix="xsec"`
  warns, and skips processes without a cross section.
- **Truncation and `ConstituentsIdx`.** Truncating a particle collection with
  `max_entries_per_event` invalidates jet `ConstituentsIdx` entries ≥ N, because they point to
  dropped particles. `fUniqueID`-based `Constituents` stay valid.
- **Memory of the interleave.** To interleave the processes, `scan` reads each process in the
  background, one read ahead. If a file of every process holds at most 1 GB of the selected
  columns (uncompressed), as for one collection of up to about seven processes or scalar
  columns, it reads whole files with Polars. Otherwise it reads a few row groups at a time with
  PyArrow (about 1000 events each in most files; together about 1 GB decoded, and at least one
  row group per process). Memory therefore grows with the number of processes and the width of
  the selected columns, not with the number of events: for untruncated `L1T_PUPPIPart`, about
  4 GB for six processes and 12 GB for 52; 12 GB for 20k events of two processes with all
  columns. The first batch comes once the first file of each process is read (5 to 10 s for one
  collection of six processes) or the first row group (about 5 s for all 52, about 20 s for
  all columns). If you do not need mixed batches, `scan(..., interleave=False)` returns the
  processes one after another; its prefixes are not mixed, so do not split it with
  `head`/`slice`.
- **Speed.** Cold reads from EOS, medians on a quiet 124-core machine: one collection, six
  processes, 100k events, about 13 s; all 52 processes, 520k events, about 25 s (0.1.0a1:
  80 s); all columns of two processes, 20k events, about 45 s. `head(n)` reads only the row
  groups it needs. EOS timings vary by 2 to 3x from run to run.
- **Worker processes.** Polars hangs in a child process that is forked after the parent has used
  Polars, which `scan` already does. Start DataLoader or `multiprocessing` workers with `spawn`
  or `forkserver` and build the scan inside the worker.
- **Sinks need `row_group_size`.** Pass a `row_group_size` (e.g. 500) to `sink_parquet`: without
  it the writer's memory grows with the output, even with `interleave=False`.
- **`L1T_PUPPIPart` has a fixed length.** In v2.0 every event stores exactly 1000 candidates,
  including those PUPPI rejected (`PuppiW` = 0), so `n_L1T_PUPPIPart` is always 1000.
- **`Event_Number` is not unique.** It repeats across files of the same process, so do not use it
  to identify or deduplicate events.

## Development

```bash
uv sync --all-extras
uv run pre-commit install
# rebuild the manifest after the data changes:
uv run scripts/build_manifest.py /eos/project/f/foundational-model-dataset/samples/production_final
```
