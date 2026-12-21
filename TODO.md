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
  train/test splits (today `lf.slice(n)` reads the whole selection). The interleave order is
  computed up front, so a part could start mid-stream.
- [ ] `torch` group: an `IterableDataset` over the shard of the current rank and worker. After
  sharding.
- [ ] Access from outside EOS: a `source` argument (`"eos"`, `"hf"`, or a path or URL; the scheme
  picks the reader), with XRootD (`root://`) for off-site users. Polars reads `hf://` natively. On
  EOS, FUSE stays the default: Polars over FUSE was about as fast as XRootD at 1 to 4 streams, and
  warm `root://` reads are 3 to 20x slower than warm FUSE. Use XRootD only when the mount is absent.
  Wide column reads through fsspec's parquet opener collapse to about 35 MB/s: avoid that path.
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
- [ ] Publish from CI with trusted publishing (OIDC) on version tags. Not urgent: alphas go up by
  hand with `uv publish`; maybe only for the first stable release.
- [ ] Extend the synthetic-dataset tests (`tests/unit/test_scan_synthetic.py`) to `list_*`,
  `pad_to_rect` and the remaining validation errors.
- [ ] The interleave uses `polars.io.plugins.register_io_source`, which Polars marks unstable;
  CI also runs the latest Polars to catch changes.
- [ ] Polars issue on streaming `merge_sorted` memory (draft, not filed): `scan` no longer uses
  it, so file only if still useful upstream.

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
  early WJets/tt, all of v1.0) into 1k-event groups.
- [ ] The interleave picks whole-file Polars reads or PyArrow row-group reads by
  processes x file size (`FILE_BYTES`). Why row groups are slower than whole files for a few
  processes on EOS is not understood (more requests in flight, `posix_fadvise` and parallel
  `pread` did not help).
- [ ] Ctrl-C is only seen when Polars hands the next batch to Python, then the reads in flight
  finish (about 50 s for a cold 52-process scan interrupted before its first batch).
- [ ] Warm narrow selections (scalar columns): 0.9 s for 1M events against 0.65 s
  with Polars-only reads, probably from the larger reads (`READ_BYTES`).
- [ ] `register_io_source` is unstable and called with four positional arguments: consider
  `polars>=2.2,<2.3` until it has been stable for a release or two.
