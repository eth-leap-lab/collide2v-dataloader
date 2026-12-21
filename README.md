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
- **Deterministic**: the same arguments and seed give the same events in the same order.
- **Pin** the dataset version (default `collide2v_v2.0`).

## Install

Needs Python ≥ 3.11; the dependencies are `polars>=2.2`, `pyarrow>=15` and
`cloudpickle` (so that a scan can be pickled, e.g. for `spawn` workers). Reading the data needs
the CERN EOS mount and read access to the `foundational-model-dataset` project (without it only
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

All arguments are described in `help(collide2v.scan)`. Cuts go after `scan`, e.g.
`lf.filter(pl.col("n_L1T_JetPuppiAK4") >= 2)`: the counts and the mix then refer to events before
the cut, so each process keeps its share times its efficiency.
[`notebooks/tutorial.ipynb`](https://github.com/eth-leap-lab/collide2v-dataloader/blob/main/notebooks/tutorial.ipynb) shows more usage: train/test splits,
padding to fixed-size arrays and custom object selections.

## Data access

Data is read from the CERN EOS mount,
`/eos/project/f/foundational-model-dataset/samples/production_final`. Reading from Hugging Face
will be supported once the dataset is available there.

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
- **Memory of the interleave.** Mixed batches need data from every process at the same time, so
  memory grows with the number of processes and the width of the selected columns, not with the
  number of events. One particle collection such as untruncated `L1T_PUPPIPart` over all 52
  processes takes about 11 GB. `scan` warns when many processes x collections are interleaved.
  Then use fewer processes or collections, truncate with `max_entries_per_event` if it applies,
  or use `scan(..., interleave=False)` if you do not need mixed batches. Its prefixes are not
  mixed, so do not split it with `head`/`slice`.
- **Processes stored as one 10,000-event row group per file.** The 13 processes `HH_4b`,
  `HH_bbWW`, `HH_bbZZ`, `HH_bbgammagamma`, `HH_bbtautau`, `VBFHWW`, `VBFHZZ`, `VBFHbb`,
  `VBFHcc`, `VBFHgammagamma`, `VBFHgluglu`, `VBFHtautau`, `VH_incl` and some files of
  `WJetsToLNu_13TeV-madgraphMLM-pythia8` use more memory per process than the others: about
  0.6 GB for one particle collection and 6.8 GB with all columns. A rewrite with 1000-event row
  groups would fix this.
- **Ctrl-C.** Ctrl-C stops a scan within about a second, also before the first batch. The process
  can take several more seconds to exit while reads already started finish. With `collect()`,
  Polars raises a second `KeyboardInterrupt` while the first is handled, so you see two
  tracebacks. If your code installs its own SIGINT handler after importing Polars (some notebook
  or training tools do), Polars may notice Ctrl-C only late or not at all.
- **Sinks need `row_group_size`.** Pass a `row_group_size` (e.g. 500) to `sink_parquet`: without
  it the writer's memory grows with the output, even with `interleave=False`.
- **`Event_Number` is not unique.** It repeats across files of the same process, so do not use it
  to identify or deduplicate events.

## Development

```bash
uv sync --all-extras
uv run pre-commit install
# rebuild the manifest after the data changes:
uv run scripts/build_manifest.py /eos/project/f/foundational-model-dataset/samples/production_final
```
