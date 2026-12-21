# Changelog

## 0.1.0a2 (unreleased)

This release makes mixing many processes much lighter on memory and faster to start, and adds
helpers that turn particle collections into fixed-size arrays. Outputs are identical to 0.1.0a1:
the same arguments give the same events in the same order.

### Performance
- New interleave. 0.1.0a1 merged the processes with Polars' streaming `merge_sorted`, whose
  memory grew with the row width, so mixing many processes or wide selections took a lot of
  memory; single processes and `interleave=False` were not affected. 0.1.0a2 reads each process
  ahead in the background and fills the output through a Polars IO source: one particle
  collection of all 52 processes takes about 11 GB instead of 82 GB and about 30 s instead of
  100 s, with the first batch after 5 s instead of 90 s, and `head(10)` over 52 processes takes
  under 1 s instead of 23 s.

### Enhancements
- `utils.stack` (several list columns of a collection as one `(k, features)` array) and
  `utils.mask` (which padded entries are real), both Polars expressions.
- A warning when an interleave reads more than 64 processes x collections, which can take a lot
  of memory.

### Other
- New dependencies: `pyarrow>=15`, to read row groups, and `cloudpickle`, so that a scan can be
  pickled (e.g. for `spawn` workers).
- Documentation website with the API reference, the tutorial and this changelog:
  <https://eth-leap-lab.github.io/collide2v-dataloader/>.
- README caveats on memory, processes stored in one row group per file, and Ctrl-C.
- CI runs weekly against the latest Polars and PyArrow, and tests the lowest supported PyArrow.

## 0.1.0a1

First alpha, on TestPyPI: `scan`, `list_processes`, `list_collections` and `utils.pad_to_rect`.
