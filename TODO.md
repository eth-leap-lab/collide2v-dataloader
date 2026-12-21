# TODO

## Before PyPI
- [ ] Authors in `pyproject.toml` (to decide).
- [ ] README install section: `pip install collide2v` instead of TestPyPI; check the Hugging Face
  link (the dataset repo is empty so far).
- [ ] Citation section once there is a paper.
- [ ] README badges for the PyPI version and supported Python versions
  (`img.shields.io/pypi/v/collide2v`, `img.shields.io/pypi/pyversions/collide2v`).

## Data
- [ ] **High priority: row groups.** Ask the producers to rewrite the files that hold one
  10k-event row group (the 13 processes in the README caveats, some WJetsToLNu files, all of v1.0)
  with `row_group_size=1000`, everything else unchanged: same values, 1.5% larger. The first 1000
  events of HH_4b, all columns, then take 2.1 GB at peak instead of 15.5 GB (row group read whole;
  `scan`'s 1000-row reads of it hold about 6.8 GB per process), read 0.22 instead of 2.19 GB and
  come in 0.4 instead of 3.1 s. Removes the README caveat and the 1000-row reader of large row
  groups (`_pieces`, `PAGE_BYTES`, about 20 lines).
- [ ] Cross sections (`data/cross_sections.csv`) are parsed from the
  [sample page](https://bmaier.web.cern.ch/bmaier/collide/index.html) and in part wrong (e.g. the
  HT bins): fix, fill the missing ones, apply BRs where the reference is inclusive.
- [ ] Binned samples: a flat mix should be flat over physics processes, not bins (today QCD gets 6
  shares, DY 3). Group bins into one process, split its share by per-bin cross section. Bins stay
  internal.
- [ ] Store the manifest with the dataset (data root, Hugging Face repo), built by
  `scripts/build_manifest.py`, and have `scan` read it from there. The packaged copy then stays
  only as a reference, not used by the code. Today the package's copy must match the files: a
  missing file fails at read time and a file with fewer events raises, but new files are silently
  ignored.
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
  Every rank x worker runs its own interleave, so memory multiplies (8 ranks x 4 workers x 12 GB
  for 52 processes): needs a memory budget per worker, e.g. read sizes divided by the workers, or
  each worker reading a subset of the processes.
- [ ] Maybe `utils.to_varlen(...) -> (values, offsets)` for packed attention.
- [ ] Jet constituents: gather each jet's particles through `ConstituentsIdx` into padded
  arrays (jets x constituents x features), for jet tagging. Best designed by someone who knows the
  dataset and what its users train on.
- [ ] Access from outside EOS: a `source` argument (`"eos"`, `"hf"`, or a path or URL; the scheme
  picks the reader), with XRootD (`root://`) for off-site users. Polars reads `hf://` natively. On
  EOS, FUSE stays the default: Polars over FUSE was about as fast as XRootD at 1 to 4 streams, and
  warm `root://` reads are 3 to 20x slower than warm FUSE. Use XRootD only when the mount is absent.
  Wide column reads through fsspec's parquet opener collapse to about 35 MB/s: avoid that path.
- [ ] Event id: a unique, stable int64 per event, `RS × 2^14 + row in the file`, where `RS` is
  the generator seed in the file name (unique per dataset version, < 2^27). For deduplicating and
  checking that splits are disjoint; `Event_Number` repeats.
- [ ] Warn when a process rounds to 0 events.
- [ ] Low-memory mode for a real mix on a 16 GB laptop (today one particle collection over 52
  processes takes about 12 GB). Options: materialise the selection to local Parquet first and
  interleave from there (`wip-a5`: all columns of 52 processes in 15 GB, but 840 s); reads smaller
  than a row group (page by page, slow over FUSE); the producers' smaller row groups.
  Polars' spill-to-disk does not help yet (2.2.0, synthetic 8 and 18 GB): it is set only by
  private env vars, does not see the reads `scan` buffers in Python, and a concat + sort with a
  1 GB budget still peaked at 11 and 23 GB, 7-20x slower. A sort per key window (a row slice of
  each process) gives the same order in 1.7 and 2.9 GB with stable APIs, but still needs a row
  group per process in memory. Re-measure spilling on new Polars versions.

## Docs
- [ ] Tutorials: 1 getting started + choosing data (mixes, bins, cuts); 2 processing (transforms
  in the stream or before sinking, padding, labels from `process`, splits); 3 distributed training
  with torch, 3.1 JAX/Keras/TF; 4 (maybe) memory-mapped IPC for many epochs, if re-reading local
  Parquet turns out too slow.
- [ ] Maybe a tutorial on querying the dataset with SQL (`pl.sql` on the scan), e.g. for a web
  dashboard that selects and downloads events once the data is on Hugging Face. Same engine as
  the LazyFrame API, so no speed gain.
- [ ] Document (e.g. in the torch tutorial) that Polars hangs in a child process forked after the
  parent has used Polars, which `scan` already does. DataLoader or `multiprocessing` workers must
  start with `spawn` or `forkserver`; a scan pickles, so it can be passed to them.

## Infra
- [ ] CI: EOS tests and the notebook on a machine with EOS.
- [ ] Publish from CI with trusted publishing (OIDC) on version tags. Not urgent: alphas go up by
  hand with `uv publish`; maybe only for the first stable release.
- [ ] Extend the synthetic-dataset tests (`tests/unit/test_scan_synthetic.py`) to `list_*`,
  `pad_to_rect` and the remaining validation errors.
- [ ] The interleave uses `polars.io.plugins.register_io_source`, which Polars marks unstable;
  CI also runs the latest Polars to catch changes.
- [ ] Monitor Polars upstream (on main after 2.2.0, or open):
  - `pl.Config.set_memory_budget` (#31122, on main, unstable): a public setting for the spill
    budget, plus less overshoot (#31065). Re-measure the concat + sort mix and the 1 GB budget on
    the first release with it; it still cannot see the reads `scan` buffers in Python.
  - `slice` is not pushed into IO sources (#29974): sharding must compute its own row ranges.
  - n-ary `merge_sorted` (#27401) and our read-ahead issue: the way back to the 0.1.0a1 loader.
  - Polars' own row-group reads on the EOS mount: re-test on new releases; if they no longer
    stall, the interleave could read with Polars only and drop PyArrow.
  - `list.pad_start` (#23323) or a `pad_end` would shorten `utils._pad`.
  - `fill_null` with a fill value the dtype cannot hold exactly warns and fails in Polars 3
    (#31110): check `pad_to_rect` / `stack` on float16 columns in the weekly CI.
  - `hf://` fixes for globs and hive paths (#31630, #31610): the Hugging Face source can be thin.
- [ ] Polars issues, drafted with self-contained repros, not filed:
  - `collect_batches` swallows Ctrl-C when Python code runs while Polars closes an IO-plugin
    generator, and Polars acts on Ctrl-C only when the generator yields. `scan` works around both
    (it yields an empty batch every 0.2 s while it waits, and runs no code at close). Related:
    `collect` raises a second KeyboardInterrupt, and a SIGINT handler installed after importing
    Polars disables its Ctrl-C hook.
  - Streaming `merge_sorted` reads ahead a number of rows, not bytes, so wide rows take a lot of
    memory. `scan` no longer uses it; if fixed upstream, the 0.1.0a1 interleave (no IO source, no
    PyArrow) would be the simplest loader again.

## Discuss
- [ ] `L1T_PUPPIPart` has a fixed length: in v2.0 every event stores exactly 1000 candidates,
  including those PUPPI rejected (`PuppiW` = 0), so `n_L1T_PUPPIPart` is always 1000. Decide
  whether to mention it in the docs or report it to the producers (it is about the data, not the
  loader).
- [ ] Bin pruning with `where=`: a cut that excludes whole bins should not open their files.
  Prune from known bin ranges for simple cuts, or let users pick bins by name. Exact only for cuts
  on the generator-level binning variable (a reconstructed-HT cut can pass events from any bin).
- [ ] Rounding counts: deterministic largest remainder (now) vs. multinomial.
- [ ] Interleave: stratified (now, every prefix within about two events of the mix) vs. i.i.d.
  draws.
- [ ] `mix="xsec"` needs consistent generator cuts (no overlap or gaps between bins, `minbias`
  vs. QCD): check and document valid combinations.
- [ ] The interleave picks whole-file Polars reads or PyArrow row-group reads by
  processes x file size (`FILE_BYTES`). For a few processes, row groups alone are 2.5-3x slower
  on cold EOS (6 processes: 25-33 s against 10-16 s). Cold FUSE requests take about 1 s, some
  up to 20 s, and only many large requests in flight give throughput. Whole-file reads send them
  all at once; row-group reads go ahead one read per process, so a slow request stalls the
  output. PyArrow's 8-thread IO pool explains half the gap (`pa.set_io_thread_count(64)` takes
  row-group-only reads from about 55 to 25-33 s, but does not help the hybrid). More row groups
  in flight did not help further, so the rest is not understood. A reader that reads ahead by
  bytes (as many row groups as fit in its share of `READ_BYTES`) might replace both paths.
- [ ] Warm narrow selections (scalar columns): 0.9 s for 1M events against 0.65 s
  with Polars-only reads, probably from the larger reads (`READ_BYTES`).
- [ ] `register_io_source` is unstable and called with four positional arguments: consider
  `polars>=2.2,<2.3` until it has been stable for a release or two.
