# TODO

## Before PyPI
- [ ] Authors in `pyproject.toml` (to decide).
- [ ] README install section: `pip install collide2v` instead of TestPyPI; check the Hugging Face
  link (the dataset repo is empty so far).
- [ ] Citation section once there is a paper.
- [ ] README badges for the PyPI version and supported Python versions
  (`img.shields.io/pypi/v/collide2v`, `img.shields.io/pypi/pyversions/collide2v`).

## Data
- [ ] Cross sections (`data/cross_sections.csv`) are parsed from the
  [sample page](https://bmaier.web.cern.ch/bmaier/collide/index.html) and in part wrong (e.g. the
  HT bins): fix, fill the missing ones, apply BRs where the reference is inclusive.
- [ ] Binned samples: a flat mix should be flat over physics processes, not bins (today QCD gets 6
  shares, DY 3). Group bins into one process, split its share by per-bin cross section. Bins stay
  internal.
- [ ] Reproducibility across releases: only promise the same events once the data source is
  pinned (e.g. a tagged Hugging Face revision).

## API
- [ ] `where=` in `scan`: a cut applied per process before `head(n)` and the interleave, so counts
  and mix refer to passing events. Files can then no longer be chosen from `n_events`. Decide
  what happens when too few events pass, and what `mix="xsec"` does (weight is σ × efficiency).
- [ ] Sharding: part i of N of the stream, disjoint, mixed, reading only its own rows. Must act
  per process before the interleave, so not on a finished LazyFrame; a separate function with
  `scan`'s arguments is preferred. Serves DDP ranks, DataLoader workers, JAX hosts, and also
  train/test splits (today `lf.slice(n)` reads the whole selection).
- [ ] `torch` group: an `IterableDataset` over the shard of the current rank and worker. After
  sharding.
- [ ] Event id: a unique, stable int64 per event, `RS × 2^14 + row in the file`, where `RS` is
  the generator seed in the file name (unique per dataset version, < 2^27). For deduplicating and
  checking that splits are disjoint; `Event_Number` repeats.
- [ ] `utils.stack(df, collection, feats, k) -> (X, mask)`, shape `(N, k, F)`, mask from list
  lengths; adds numpy. Maybe `utils.to_varlen(...) -> (values, offsets)` for packed attention.
- [ ] Warn when a process rounds to 0 events.

## Docs
- [ ] Tutorials: 1 getting started + choosing data (mixes, bins, cuts); 2 processing (transforms
  in the stream or before sinking, padding, labels from `process`, splits); 3 distributed training
  with torch, 3.1 JAX/Keras/TF; 4 (maybe) memory-mapped IPC for many epochs, if re-reading local
  Parquet turns out too slow.

## Infra
- [ ] CI: EOS tests and the notebook on a machine with EOS.
- [ ] Benchmark the sinks with `row_group_size=500`, and add it to the `benchmarks/loader.py` sinks.
- [ ] Publish from CI with trusted publishing (OIDC) on version tags. Not urgent: alphas go up by
  hand with `uv publish`; maybe only for the first stable release.
- [ ] Tests on a synthetic dataset (tiny Parquet files with the real naming, two versions, own
  manifest): columns, order and prefix mix, streaming vs `collect`, `list_*`, `pad_to_rect`,
  the remaining validation errors.
- [ ] Polars issue (draft ready, not filed): merging List columns costs ~10× the output, and the
  streaming read-ahead is limited in rows, not bytes, so with our wide rows (~44 kB) memory grows
  with the stream. Revisit the README workarounds (`streaming_chunk_size`,
  `POLARS_ROW_GROUP_PREFETCH_SIZE`) when fixed.

## Discuss
- [ ] Bin pruning with `where=`: a cut that excludes whole bins should not open their files.
  Prune from known bin ranges for simple cuts, or let users pick bins by name. Exact only for cuts
  on the generator-level binning variable (a reconstructed-HT cut can pass events from any bin).
- [ ] Rounding counts: deterministic largest remainder (now) vs. multinomial.
- [ ] Interleave: stratified (now, every prefix within about two events of the mix) vs. i.i.d.
  draws.
- [ ] `mix="xsec"` needs consistent generator cuts (no overlap or gaps between bins, `minbias`
  vs. QCD): check and document valid combinations.
- [ ] Ask the producers to rewrite the files with one 10k-event row group (HH_*, VBFH*, VH_incl,
  early WJets/tt, all of v1.0) into 1k-event groups; smaller groups also cut the merge memory.
