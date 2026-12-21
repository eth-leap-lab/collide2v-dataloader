"""Interleave several processes in a fixed order, reading each process a few row groups at a time.

The output order depends only on each process's event count and salt, so it is computed
up front (in windows) and a Polars IO source fills it from per-process buffers.
"""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
import math

import polars as pl
from polars.io.plugins import register_io_source
import pyarrow as pa
import pyarrow.parquet as pq

# rows of the first batch and the fewest of any later batch; row groups larger than this are read
# this many rows at a time
STEP = 1000
BATCH_BYTES = 8 * 2**20  # later batches hold about this much, so narrow rows come in long batches
WINDOW = 1_000_000  # about this many events of the order are built at a time
READ_BYTES = 2**30  # the reads of all processes at one time hold about this much, decoded
GROUP_READS = 32  # reads of row groups at once, over all processes
GROUP_BYTES = 4 * 2**20  # compressed bytes worth a file handle of their own (one costs about 2 ms)
PAGE_BYTES = 2**20  # read size per column when only the first rows of a row group are needed
FILE_BYTES = 2**30  # read whole files with Polars while one file per process holds at most this


@dataclass
class Part:
    """The first `n` events of one process, read from `files` (path, events) in order."""

    name: str
    n: int
    salt: int
    files: list[tuple[str, int]]


def interleave(
    parts: list[Part], schema: pl.Schema, exprs: list[pl.Expr], dtype: pl.Enum
) -> pl.LazyFrame:
    """Events of `parts` in the order of `order`, with `exprs` applied to files of `schema`.

    The result has the columns of `exprs` and ``process`` (of type `dtype`), like the
    per-process frames of `core.scan`.
    """
    out = pl.LazyFrame(schema=schema).select(exprs).with_columns(process=pl.lit(None, dtype))
    process = pl.Series("process", [p.name for p in parts], dtype=dtype)
    total = sum(p.n for p in parts)

    def source(with_columns, predicate, n_rows, batch_size) -> Iterator[pl.DataFrame]:
        cols = set(out.collect_schema() if with_columns is None else with_columns)
        sel = [e for e in exprs if e.meta.output_name() in cols]
        left = total if n_rows is None else min(n_rows, total)
        step = min(batch_size or STEP, STEP)  # until the first batch shows the row size
        # one read per process at a time, each waiting for its row groups (in the same pool)
        pool = ThreadPoolExecutor(len(parts) + GROUP_READS)
        try:
            bufs = [
                _Buffer(p, n, sel, pool, len(parts))
                for p, n in zip(parts, _needed(parts, left), strict=True)
            ]
            for codes in order(parts):
                codes = codes.head(left)
                left -= len(codes)
                while len(codes):
                    chunk, codes = codes.head(step), codes.slice(step)
                    if not sel:  # a frame without columns would lose its height
                        df = process.gather(chunk).to_frame()
                    else:
                        df = _take(bufs, chunk)
                        if "process" in cols:
                            df = df.with_columns(process.gather(chunk))
                    step = _step(df, batch_size)
                    rows = max(step, READ_BYTES * df.height // max(1, df.estimated_size()))
                    for b, p in zip(bufs, parts, strict=True):
                        b.rows = rows * p.n // total  # its share of a read
                    yield df if predicate is None else df.filter(predicate)
                if left == 0:
                    return
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    return register_io_source(source, schema=out.collect_schema(), is_pure=True)


class _Buffer:
    """Rows of one process that were read but not yet output, and the next read, in the background.

    Files are read with PyArrow a few row groups at a time (about 1000 events each in most
    processes), one read in flight per process: on the EOS FUSE mount many row-group reads at
    once are fast, while whole files take long to arrive and Polars' row-group slices stall. A
    read covers at least `rows` events, the process's share of `READ_BYTES` or of a batch, so
    that a few processes, or narrow rows, read several row groups at once.
    """

    def __init__(
        self, part: Part, n: int, sel: list[pl.Expr], pool: ThreadPoolExecutor, procs: int = 1
    ) -> None:
        self.name, self.left, self.sel, self.pool, self.rows = part.name, n, sel, pool, 0
        self.procs = procs
        cols = sorted({c for e in sel for c in e.meta.root_names()})
        self.frames = self._frames(part.files, cols)
        self.df = None
        self.next = pool.submit(self._read) if sel and n else None

    def _frames(self, files: list[tuple[str, int]], cols: list[str]) -> Iterator[pl.DataFrame]:
        """Rows of `files` (path, events) in order, a read's worth at a time.

        If a file of every process holds at most `FILE_BYTES` of `cols` (uncompressed, from the
        first file's footer), the files are read whole with Polars: with few processes or
        narrow rows this is faster on EOS than row groups. Otherwise row groups of up to `STEP`
        events are read whole, as many at once as `rows` asks for, and a larger row group (10k
        events in some processes) `STEP` rows at a time.
        """
        if files and self.procs * _size(pq.read_metadata(files[0][0]), cols) <= FILE_BYTES:
            yield from self._files(files, cols)
            return
        for path, _ in files:
            meta = pq.read_metadata(path)
            sizes = [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]
            i = 0
            while i < len(sizes):
                if sizes[i] > STEP:
                    yield from self._pieces(path, meta, i, cols)
                    i += 1
                    continue
                j = i + 1
                want = min(self.rows, self.left)
                while j < len(sizes) and sizes[j] <= STEP and sum(sizes[i:j]) < want:
                    j += 1
                runs = _runs(meta, cols, range(i, j))
                tables = self.pool.map(partial(_group, path, meta, cols), runs)
                yield pl.from_arrow(pa.concat_tables(tables))
                i = j

    def _files(self, files: list[tuple[str, int]], cols: list[str]) -> Iterator[pl.DataFrame]:
        """Whole files with Polars, one or as many as `rows` asks for at a time."""
        k = 0
        while k < len(files):
            j, n = k + 1, files[k][1]
            while j < len(files) and n < min(self.rows, self.left):
                n += files[j][1]
                j += 1
            paths = [path for path, _ in files[k:j]]
            yield pl.scan_parquet(paths).head(self.left).select(cols).collect()
            k = j

    def _pieces(
        self, path: str, meta: pq.FileMetaData, i: int, cols: list[str]
    ) -> Iterator[pl.DataFrame]:
        """Row group `i` of `path`, `STEP` rows at a time, so that it is not held decoded.

        If fewer events are needed than it holds (``head``), it is read page by page, so that
        only its first pages are read.
        """
        whole = meta.row_group(i).num_rows <= self.left
        buffer = 0 if whole else PAGE_BYTES
        with pq.ParquetFile(path, metadata=meta, pre_buffer=whole, buffer_size=buffer) as f:
            for b in f.iter_batches(min(STEP, self.left), row_groups=[i], columns=cols):
                yield pl.from_arrow(b)

    def _read(self) -> pl.DataFrame:
        """The next `rows` events or more, at most the events still needed (in the pool)."""
        frames, n = [], 0
        while self.left and n < max(self.rows, 1):
            if (df := next(self.frames, None)) is None:
                raise ValueError(
                    f"files of process {self.name!r} hold fewer events than the manifest says"
                )
            df = df.head(self.left)
            frames.append(df)
            n += df.height
            self.left -= df.height
        return pl.concat(frames).select(self.sel)

    def take(self, k: int) -> pl.DataFrame:
        """The next `k` rows."""
        while self.df is None or self.df.height < k:
            new = self.next.result()
            self.next = self.pool.submit(self._read) if self.left else None
            self.df = new if self.df is None else pl.concat([self.df, new])
        out, self.df = self.df.head(k), self.df.slice(k)
        return out


def _runs(meta: pq.FileMetaData, cols: list[str], groups: range) -> list[range]:
    """`groups` split into runs of consecutive row groups of about `GROUP_BYTES` of `cols`."""
    names = set(cols)
    keep = [k for k in range(meta.num_columns) if meta.schema.column(k).path.split(".")[0] in names]
    runs, start, size = [], groups.start, 0
    for i in groups:
        size += sum(meta.row_group(i).column(k).total_compressed_size for k in keep)
        if size >= GROUP_BYTES or i == groups.stop - 1:
            runs.append(range(start, i + 1))
            start, size = i + 1, 0
    return runs


def _size(meta: pq.FileMetaData, cols: list[str]) -> int:
    """Uncompressed bytes of `cols` in the file of `meta`."""
    names = set(cols)
    keep = [k for k in range(meta.num_columns) if meta.schema.column(k).path.split(".")[0] in names]
    rgs = range(meta.num_row_groups)
    return sum(meta.row_group(i).column(k).total_uncompressed_size for i in rgs for k in keep)


def _group(path: str, meta: pq.FileMetaData, cols: list[str], groups: range) -> pa.Table:
    """Row groups `groups` of `path`, read with a file handle of their own.

    On the EOS FUSE mount the row groups of one handle are fetched one after another, about a
    second each when cold, so large row groups get a handle each and are fetched at once.
    """
    with pq.ParquetFile(path, metadata=meta, pre_buffer=True) as f:
        return f.read_row_groups(groups, columns=cols)


def _needed(parts: list[Part], rows: int) -> list[int]:
    """Events of each process among the first `rows` of the output."""
    if rows == sum(p.n for p in parts):
        return [p.n for p in parts]
    n = [0] * len(parts)
    for codes in order(parts):
        for c, k in codes.head(rows).value_counts().iter_rows():
            n[c] += k
        rows -= min(rows, len(codes))
        if rows == 0:
            break
    return n


def _step(df: pl.DataFrame, batch_size: int | None) -> int:
    """Rows of the next batch: about `BATCH_BYTES` at the row size of `df`, at least `STEP`.

    Polars' `batch_size` hint caps it. Wide rows (e.g. a list collection) keep `STEP`.
    """
    rows = BATCH_BYTES * df.height // max(1, df.estimated_size())
    return min(max(rows, STEP), batch_size or math.inf)


def _take(bufs: list[_Buffer], chunk: pl.Series) -> pl.DataFrame:
    """The next rows of each process, in the order given by the process indices `chunk`."""
    need = dict(chunk.value_counts().iter_rows())
    pieces = [bufs[c].take(need[c]) for c in sorted(need)]
    # `pieces` are grouped by process; the rank of each row of `chunk` within that grouping
    pos = chunk.to_frame().select(pl.arg_sort_by(chunk.name, maintain_order=True).arg_sort())
    # gathering from the many small chunks of a read is slow for long batches; copy them first
    return pl.concat(pieces, rechunk=len(chunk) > STEP)[pos.to_series()]


def order(parts: list[Part]) -> Iterator[pl.Series]:
    """Index into `parts` of every output row, in windows of about `WINDOW` rows.

    Event i of a process with n events gets the key (i + u_i) / n, with u_i = _u01(i, salt)
    in [0, 1); rows are sorted by key, ties by position in `parts`. So every prefix has the
    target mix within about two events per process, with a random order within each round.
    Window k holds the keys in [k / w, (k + 1) / w), so the windows follow one another.
    """
    w = max(1, math.ceil(sum(p.n for p in parts) / WINDOW))
    ps = pl.DataFrame(
        {"c": range(len(parts)), "n": [p.n for p in parts], "salt": [p.salt for p in parts]},
        schema={"c": pl.UInt16, "n": pl.UInt64, "salt": pl.UInt64},
    )
    for k in range(w):
        last = k == w - 1
        lo, hi = k / w, math.inf if last else (k + 1) / w
        # (i + u) / n is in [i / n, (i + 1) / n), so these i cover [lo, hi), with a margin
        start = [max(0, int(lo * p.n) - 1) for p in parts]
        end = [p.n if last else min(p.n, int(hi * p.n) + 2) for p in parts]
        i, n = pl.col("i"), pl.col("n")
        key = (i + _u01(i, pl.col("salt"))) / n
        yield (
            ps.with_columns(i=pl.int_ranges(pl.Series(start), pl.Series(end), dtype=pl.UInt64))
            .explode("i")
            .filter(key >= lo, key < hi)
            .sort(key, maintain_order=True)["c"]
        )


def _u01(i: pl.Expr, salt: int | pl.Expr) -> pl.Expr:
    """Pseudo-random value in [0, 1) per non-negative integer `i`.

    A murmur3-style integer mix, written out because ``Expr.hash`` can change between Polars
    versions.
    """
    x = (i.cast(pl.UInt64) + salt) % 2**32
    for shift, mult in ((16, 0x85EBCA6B), (13, 0xC2B2AE35)):
        x = x.xor(x // 2**shift) * mult % 2**32
    return x.xor(x // 2**16) / 2**32
