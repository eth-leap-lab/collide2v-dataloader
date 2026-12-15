# TODO

- [ ] Add a citation section to the README once there is a paper.
- [ ] Cross sections (`src/collide2v/data/cross_sections.csv`): currently parsed from the [process
  inventory page](https://bmaier.web.cern.ch/bmaier/collide/index.html) and in part wrong (e.g. the
  HT-binned samples). Fix them, fill the missing ones, and apply decay BRs where the reference cross
  section is inclusive.
- [ ] CI: ruff and the unit tests on every push, for Python 3.11 and 3.14 and for the lowest (2.2)
  and latest Polars; the EOS integration tests and the notebook (`nbconvert --execute`) where EOS is
  available; build and publish on tags.
- [ ] Memory of `merge_sorted`: 2 events each from 6 processes with all columns peaks at ~39 GB
  RSS, vs ~3.9 GB when the processes are collected separately and concatenated (same ~8 s).
  Find out why the merge holds ~10× more, and fix it or work around it (e.g. merge after a
  per-process collect, or warn for `collections=None` with many processes).
- [ ] Package metadata before public PyPI: `authors`, `[project.urls]` (repository, issues),
  Python version classifiers. Make the README links absolute (the notebook link is relative and
  breaks on PyPI), and revisit the Hugging Face link (the dataset repo is empty so far).
- [ ] Event selection in `scan`: an optional `where=` expression applied per process before
  `head(n)` and before the interleave key, so that counts, mix and interleave refer to events that
  pass the cut. Files can then no longer be chosen from the manifest's `n_events`: pass all files
  in the seeded order and check that Polars stops reading once `head(n)` is satisfied. Decide what
  to do when too few events pass (error vs. fewer events), and warn or refuse with `mix="xsec"` (the
  weight should be xsec × efficiency). Today the notebook can only do it per process with
  `pl.concat`, which loses the interleave.
- [ ] `utils.stack(df, collection, feats, k, dtype=np.float32) -> (X, mask)`: pad the features
  with `pad_to_rect`, stack them into `(N, k, F)`, and build the `(N, k)` mask from the list
  lengths (not from `n_<view>_<collection>`). Returns numpy, which hands over to torch
  (`torch.from_numpy`, no copy), JAX and TensorFlow; adds numpy as a dependency. Integer features
  (e.g. `PID`) go in a separate call. Add a torch `IterableDataset` over `collect_batches` to the
  notebook.

## Discuss
- [ ] Rounding of `n_events` + `mix` into counts. Currently deterministic largest remainder: each
  process gets `floor(n_events * w_p / Σw)`, the leftover events go to the largest remainders, and a
  process that rounds to 0 is dropped without a warning. Alternative: multinomial sampling (rare
  processes appear sometimes; totals per process fluctuate by ~√n). Only matters for processes with
  very few events at that sample size; `counts=` gives full control. Decide, then document in the
  `scan` docstring (and maybe warn on processes that round to 0).
- [ ] Interleave. Currently stratified: process p's i-th event sits at `(i + u)/n_p`, so every
  prefix (batch) is within 1 event of the target mix per process, and only the order within a round
  is random. Alternative: i.i.d. draws (each event picks its process at random), whose batch
  composition fluctuates binomially (~Poisson for rare processes). Probably irrelevant for ML
  training; decide whether to keep, offer both, or document only.
- [ ] Binned samples with `mix="flat"`. Each bin (`QCD_HT100to250`, ..., `DYJetsToLL_M-2to10`,
  ...) is currently its own process, so a flat mix over-weights binned classes (QCD gets 6 shares,
  DY 3). Proposal: group bins into a class, give each class one flat share, and split it over its
  bins according to each bin's cross section. Needs a bin → class map and correct per-bin
  cross sections.
- [ ] `mix="xsec"` needs consistent generator cuts. Cross sections are only comparable, and
  samples only addable, if the generator-level phase spaces are consistent: no overlap between
  bins or between e.g. `minbias` and the QCD HT bins, and no gaps. Check the gen cuts of all
  samples and document which combinations are valid (or restrict/warn in `scan`).
- [ ] Row groups (with the dataset producers). Each EOS file is one ~2.2 GB row group of 10k
  events, so even `head(2)` decodes whole column chunks of a file: small reads cost as much as a
  full file of the selected columns. Smaller row groups (e.g. ~1k events) would make small and
  mixed reads much cheaper. Not fixable in the loader.

## Tests

pytest, in `tests/`. Unit tests run anywhere on a small synthetic dataset; integration tests run on
EOS and are skipped elsewhere.

- [ ] Fixture: a few tiny Parquet files per process in `tmp_path`, written with the real naming
  (`{view}_{collection}_{variable}`, view-independent `Vertex_*`/`Event_*`, nested `Constituents`,
  float16 kinematics, pT-sorted lists), two dataset versions, and a manifest. Point
  `_manifest`/`_schema` at it (monkeypatch `EOS_ROOT` and the manifest file, then
  `_manifest.cache_clear()` / `_schema.cache_clear()`).
- [ ] Sizing: `counts` exact; `n_events` sums exactly for flat, xsec and dict mixes (largest
  remainder, ties independent of dict order); `xsec` skips processes without σ with a warning.
- [ ] Validation errors: both/neither of `counts`/`n_events`, `counts` with `mix`/`processes`, dict
  `mix` with `processes`, negative or all-zero counts/weights, empty `mix`/`processes`, unknown keys
  in `counts`, `mix` dicts and `processes`, unknown `mix` string, unknown or view-less collection
  names (`"PUPPIPart"`), bad `max_entries_per_event` keys or values, string instead of list, unknown
  `dataset_version`/`source`, `source="hf"` not available yet, requested > available, empty
  `collections`, non-whole or non-numeric counts/`seed`/`max_entries_per_event` (while `1e3` and
  numpy ints work), non-numeric `mix` weights.
- [ ] Warnings: `mix="xsec"` always warns (WIP cross sections) and names skipped processes.
- [ ] Columns: view-qualified (`"L1T_X"`) and view-independent (`"Vertex"`) selection, in the
  requested order; output columns and dtypes; `n_*` counts before truncation;
  `max_entries_per_event` as int and as dict; nested `Constituents` truncated on the jet axis;
  `dataset_version` selects files and schema.
- [ ] Order and randomness: identical output for identical arguments; a golden test (fixed arguments
  → hard-coded first events and process order) to catch changes across Polars versions; different
  seed → different files; larger count is a superset; a process's events do not depend on the other
  processes; every prefix has the target mix (within one event per process); `head`/`slice`
  partition the output.
- [ ] Streaming: `collect_batches` and `sink_parquet` give the same rows as `collect`.
- [ ] `list_processes`/`list_collections`: columns, row counts, view parsing.
- [ ] `pad_to_rect`: truncation, padding, dtype kept (float16, int8), numpy shape `(N, k)`, nested
  `Constituents` with `fill=[]`.
- [ ] Integration first (EOS, `@pytest.mark.eos`): manifest matches the files on disk (sample), a
  small `scan` per dataset version with `collect_batches`.
