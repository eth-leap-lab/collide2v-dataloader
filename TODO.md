# TODO

- [ ] Add a citation section to the README once there is a paper.
- [ ] Cross sections (`src/collide2v/data/cross_sections.csv`): currently parsed from the [process
  inventory page](https://bmaier.web.cern.ch/bmaier/collide/index.html) and in part wrong (e.g. the
  HT-binned samples). Fix them, fill the missing ones, and apply decay BRs where the reference cross
  section is inclusive.
- [ ] CI, the rest (`.github/workflows/ci.yml` has lint, unit tests for Python 3.11/3.14 × Polars
  2.2/latest, and the build): the EOS tests and the notebook (`nbconvert --execute`) on a machine
  with EOS, and publishing on tags.
- [ ] Upstream report (optional): Polars' streaming `merge_sorted` (2.2) reads far ahead of its
  output. Each merge waits for a morsel from every pipeline, so the first batch comes late, and
  without truncation memory peaks at ~2x the output (26 GB for a 13 GB output vs 4 GB with
  `concat`; all columns untruncated, 30k events, ran out of 90 GB). Related: pola-rs/polars#27401.
  The README documents `streaming_chunk_size=250` and `POLARS_ROW_GROUP_PREFETCH_SIZE=4`; revisit
  both if the row-group size changes or Polars fixes the merge.
- [ ] Decide who goes in `authors` in `pyproject.toml` and add them.
- [ ] Before the PyPI (not TestPyPI) release: switch the README install section from TestPyPI to
  `pip install collide2v`, and revisit the Hugging Face link (the dataset repo is empty so far).
- [ ] Warn when a process rounds to 0 events under `n_events` + `mix`.
- [ ] Event selection in `scan`: an optional `where=` expression applied per process before
  `head(n)` and before the interleave key, so that counts, mix and interleave refer to events that
  pass the cut. Files can then no longer be chosen from the manifest's `n_events`: pass all files
  in the seeded order and check that Polars stops reading once `head(n)` is satisfied. Decide what
  to do when too few events pass (error vs. fewer events), and warn or refuse with `mix="xsec"` (the
  weight should be xsec × efficiency). Today the notebook can only do it per process with
  `pl.concat`, which loses the interleave.
- [ ] `utils.stack(df, collection, feats, k, dtype=np.float32) -> (X, mask)`: pad the features
  with `pad_to_rect`, stack them into `(N, k, F)`, and build the `(N, k)` mask from the list
  lengths (not from `n_<collection>`). Returns numpy, which hands over to torch
  (`torch.from_numpy`, no copy), JAX and TensorFlow; adds numpy as a dependency. Integer features
  (e.g. `PID`) go in a separate call.
- [ ] Binned samples: a flat mix is flat over physics processes, not bins. Today each bin
  (`QCD_HT100to250`, ..., `DYJetsToLL_M-2to10`, ...) is its own process, so QCD gets 6 shares and
  DY 3. Group bins into one process with one flat share, split over its bins by each bin's cross
  section. Needs a bin → process map and correct per-bin cross sections (see the cross-section
  item). Bins stay internal: users see one process.
- [ ] `utils.to_varlen(df, collection, feats) -> (values, offsets)` (maybe): the padding-free
  counterpart of `stack`, for attention kernels that take packed sequences plus cumulative
  offsets (torch nested tensors, flash-attention varlen). Polars lists already store values +
  offsets, so it is nearly free.
- [ ] Sharding for multi-GPU/multi-host training: consumer i of N gets a disjoint part of the
  stream that keeps the mix and reads only its own rows. Must act per process before the
  interleave, so it cannot take a finished LazyFrame: a separate function with `scan`'s arguments
  (e.g. `scan_shard(rank, world_size, **kwargs)`, preferred) or an argument of `scan`; decide.
  Needed by every framework (torch DDP and DataLoader workers, JAX multi-host, Keras 3
  distribution, TF multi-worker); each then just iterates `collect_batches` of its shard.
- [ ] `torch` dependency group: an `IterableDataset` over the shard of the current rank and
  DataLoader worker (so `num_workers > 1` does not repeat events). Only after sharding exists.
- [ ] Tutorials (numbering open):
  1. Getting started (the current notebook), plus choosing data: flat vs. cross-section vs. custom
     mix, binned samples, reproducibility; event selection (cuts) here or in 2.
  2. Processing: transforms in the stream vs. before `sink_parquet`, truncation and padding,
     integer labels from `process`, one scan for train/val/test.
  3. Distributed training with torch and the shipped `IterableDataset`; 3.1 the same in JAX,
     Keras 3 and TF from plain `collect_batches` of a shard.
  4. (Optional) Many epochs on a fixed sample: `sink_ipc(compression="uncompressed")` +
     `memory_map=True` for random access and sharing through the page cache. Check first
     whether re-reading local parquet is fast enough, in which case this is not needed.

## Discuss
- [ ] Binned samples and `where=`: a cut that excludes whole bins (e.g. QCD with HT > 1000)
  should not open the files of those bins. Polars already skips row groups by their statistics
  if the binning variable is stored, but still reads every file's footer (seconds over thousands
  of EOS files). Options: prune bins in `scan` from their known ranges for simple cuts on the
  binning variable (`>`, `<`, `is_between`, `&`; keep the bin otherwise), or let users pick bins
  by name. Caveat: bins are defined at generator level, so pruning is only exact for a cut on the
  generator-level binning variable; with a cut on e.g. reconstructed HT, events from a "wrong"
  bin can still pass. Also, with a cut the right split over bins is σ × efficiency, which is
  unknown before reading; do not add a separate counting pass to find it.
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
- [ ] `mix="xsec"` needs consistent generator cuts. Cross sections are only comparable, and
  samples only addable, if the generator-level phase spaces are consistent: no overlap between
  bins or between e.g. `minbias` and the QCD HT bins, and no gaps. Check the gen cuts of all
  samples and document which combinations are valid (or restrict/warn in `scan`).
- [ ] Row groups (with the dataset producers). Most v2.0 files already have 1k-event row groups,
  but HH_*, VBFH*, VH_incl, the first WJetsToLNu/tt-hadronic files and all of v1.0 are one ~2.1 GB
  group of 10k events, so small reads of those cost ~10× more.
  Ask for them to be rewritten. Not fixable in the loader.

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
