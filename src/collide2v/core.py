"""Select, mix and stream COLLIDE-2V events as a Polars LazyFrame."""

from functools import cache
from importlib.resources import files
import math
from numbers import Real
import os
import random
from typing import Literal
import warnings

import polars as pl

EOS_ROOT = "/eos/project/f/foundational-model-dataset/samples/production_final"
DEFAULT_DATASET_VERSION = "collide2v_v2.0"

Source = Literal["eos", "hf"]


def scan(
    *,
    counts: dict[str, int] | None = None,
    n_events: int | None = None,
    mix: Literal["flat", "xsec"] | dict[str, float] | None = None,
    processes: list[str] | None = None,
    collections: list[str] | None = None,
    max_entries_per_event: int | dict[str, int] | None = None,
    seed: int = 0,
    interleave: bool = True,
    dataset_version: str = DEFAULT_DATASET_VERSION,
    source: Source = "eos",
) -> pl.LazyFrame:
    """Select and mix events from several processes, lazily.

    Pass exactly one of `counts` or `n_events`. Nothing is read until the result is
    collected, streamed or sunk; then only the needed files, row groups and columns are
    read.

    Parameters
    ----------
    counts : dict of {str: int}, optional
        Exact number of events per process, e.g. ``{"HH_4b": 1000, "minbias": 4000}``.
        Cannot be combined with `n_events`, `mix` or `processes`.
    n_events : int, optional
        Total number of events, split over the processes according to `mix`. The
        per-process counts are rounded (largest remainder) so that they add up to
        `n_events`. Counts may also be floats with a whole value, e.g. ``1e3``.
    mix : {"flat", "xsec"} or dict of {str: float}, optional
        How `n_events` is split. ``"flat"`` (the default) gives equal counts.
        ``"xsec"`` makes counts proportional to the cross section; this is a proof of
        principle, since the cross sections are work in progress and in part wrong, and
        it warns. Processes without a cross section are skipped. A dict gives relative
        weights, e.g. ``{"HH_4b": 1, "minbias": 3}``, and its keys are the processes.
    processes : list of str, optional
        Processes to use with ``mix="flat"`` or ``mix="xsec"``. By default, all of them.
        See `list_processes`.
    collections : list of str, optional
        Collections to load, with their view, e.g. ``["L1T_PUPPIPart", "FullReco_PUPPIPart"]``.
        View-independent collections have no view, e.g. ``"Vertex"`` or ``"Event"``. By
        default, all columns are loaded. See `list_collections`. To keep only some
        variables, use ``.select`` on the result; columns that are not selected are not
        read.
    max_entries_per_event : int or dict of {str: int}, optional
        Keep only the first N objects of each collection, for all its variables
        together. For jets this shortens the jet axis, including ``Constituents``. An int
        applies to all collections; a dict maps collections stored as lists, named as in
        `collections`, to N. By default, nothing is truncated.
    seed : int, default 0
        Seed for the order in which each process's files are used and for the order of
        processes in the interleaved output.
    interleave : bool, default True
        Interleave the processes (see Notes). With ``False`` the processes follow one
        another, which streams with less memory and gives the first batch sooner, but a
        prefix of the output is no longer mixed: do not split it with ``head``/``slice``.
    dataset_version : str, default "collide2v_v2.0"
        Dataset version to read (the ``dataset_version`` entry of the file metadata). Some
        processes exist only in ``"collide2v_v1.0"``; see `list_processes`.
    source : {"eos", "hf"}, default "eos"
        Where to read the data: the CERN EOS mount or Hugging Face. Hugging Face is not
        available yet.

    Returns
    -------
    polars.LazyFrame
        The selected columns as stored, plus ``n_<collection>`` (number of objects
        before truncation) for every collection stored as lists, and ``process``
        (``pl.Enum``).

    Raises
    ------
    ValueError
        If the arguments are invalid or inconsistent, a process, collection or dataset
        version is unknown, or more events are requested than a process has.
    TypeError
        If `processes` or `collections` is a string instead of a list, or a count is not a
        number.
    FileNotFoundError
        If the EOS data cannot be read.
    NotImplementedError
        If `source` is ``"hf"``.

    See Also
    --------
    list_processes : Processes, available events and cross sections.
    list_collections : Collections and their variables.

    Notes
    -----
    With `interleave`, every prefix of the output has the target mix, within one event per
    process; the order of processes within each round of the mix is random. ``lf.head(n)``
    and ``lf.slice(n)`` therefore give disjoint, correctly mixed parts, e.g. for a
    train/test split. Separate calls to `scan` can overlap. The interleave uses Polars'
    streaming ``merge_sorted``, which in Polars 2.2 reads far ahead of its output:
    streamed, the first batch comes late, and without `max_entries_per_event` memory
    grows with the number of events.

    Events are selected at file granularity. For each process, `seed` fixes a random
    order of its files, and events are taken in that order. A larger count gives a
    superset of a smaller one, and the events of one process do not depend on which
    other processes are requested. The same arguments give the same events in the same
    order, for a given version of this package (which ships the file manifest).

    Reconstructed collections are sorted by pT, so `max_entries_per_event` keeps the
    hardest objects. ``Gen_Part`` is in generator-history order. Truncating a particle
    collection invalidates the jet ``ConstituentsIdx`` entries that point past the cut;
    the ``fUniqueID``-based ``Constituents`` stay valid.

    Examples
    --------
    >>> lf = scan(
    ...     n_events=100_000,
    ...     processes=["HH_4b", "minbias"],
    ...     collections=["L1T_PUPPIPart"],
    ...     max_entries_per_event=128,
    ... )
    >>> df = lf.collect()
    >>> train, test = lf.head(80_000), lf.slice(80_000)
    """
    if isinstance(processes, str) or isinstance(collections, str):
        raise TypeError("processes and collections must be lists of str")
    if n_events is not None:
        n_events = _whole(n_events, "n_events", lo=1)
    if counts is not None:
        counts = {p: _whole(n, f"counts[{p!r}]", lo=0) for p, n in counts.items()}
    if isinstance(max_entries_per_event, dict):
        max_entries_per_event = {
            c: _whole(k, f"max_entries_per_event[{c!r}]", lo=1)
            for c, k in max_entries_per_event.items()
        }
    elif max_entries_per_event is not None:
        max_entries_per_event = _whole(max_entries_per_event, "max_entries_per_event", lo=1)
    seed = _whole(seed, "seed")
    man = _manifest(source, dataset_version)
    want = _resolve_counts(
        list_processes(dataset_version=dataset_version, source=source),
        counts,
        n_events,
        mix,
        processes,
    )
    schema = _schema(source, dataset_version)
    exprs = _select_exprs(schema, collections, max_entries_per_event)
    frames = [_process_frame(man, exprs, p, n, seed) for p, n in want.items() if n > 0]
    if not interleave:
        return pl.concat(frames).drop("_t")
    return pl.merge_sorted(frames, key="_t", maintain_order=True).drop("_t")


def list_processes(
    *, dataset_version: str = DEFAULT_DATASET_VERSION, source: Source = "eos"
) -> pl.DataFrame:
    """List the processes, their available events and their cross sections.

    Parameters
    ----------
    dataset_version : str, default "collide2v_v2.0"
        Dataset version to list.
    source : {"eos", "hf"}, default "eos"
        Where the data is read from.

    Returns
    -------
    polars.DataFrame
        One row per process, with columns ``process``, ``n_available`` (events),
        ``n_files`` and ``xsec_pb`` (cross section in pb).

    Notes
    -----
    Cross sections are work in progress and in part wrong: a proof of principle, not
    for physics results. They are null where no value is available yet.
    """
    return (
        _manifest(source, dataset_version)
        .group_by("process")
        .agg(n_available=pl.col("n_events").sum(), n_files=pl.len())
        .with_columns(pl.col("process").cast(pl.String))
        .join(_xsec(), on="process", how="left")
        .sort("process")
    )


def list_collections(
    *, dataset_version: str = DEFAULT_DATASET_VERSION, source: Source = "eos"
) -> pl.DataFrame:
    """List the collections and their variables.

    The names are what `scan` accepts in ``collections``. Columns are named
    ``{collection}_{variable}``, e.g. ``L1T_PUPPIPart_PT`` or ``Vertex_X``.

    Parameters
    ----------
    dataset_version : str, default "collide2v_v2.0"
        Dataset version to list.
    source : {"eos", "hf"}, default "eos"
        Where the data is read from.

    Returns
    -------
    polars.DataFrame
        One row per collection, with columns ``collection`` and ``variables``
        (comma-separated).
    """
    groups = _collections(_schema(source, dataset_version))
    return pl.DataFrame(
        {
            "collection": list(groups),
            "variables": [", ".join(c.rsplit("_", 1)[1] for c in cs) for cs in groups.values()],
        }
    )


@cache
def _manifest(source: Source, dataset_version: str) -> pl.DataFrame:
    """Files of one dataset version: process, file, n_events, dataset_version, full path."""
    if source == "hf":
        raise NotImplementedError("source='hf' is not available yet; use source='eos'")
    if source != "eos":
        raise ValueError(f"unknown source {source!r}; use 'eos'")
    man = pl.read_parquet(
        files("collide2v").joinpath("data/manifest_eos.parquet").read_bytes()
    ).with_columns(path=pl.lit(EOS_ROOT + "/") + pl.col("file"))
    if dataset_version not in (versions := man["dataset_version"].unique().sort()):
        raise ValueError(
            f"unknown dataset_version {dataset_version!r}; available: {list(versions)}"
        )
    return man.filter(pl.col("dataset_version") == dataset_version)


@cache
def _xsec() -> pl.DataFrame:
    """Cross sections shipped with the package: process, xsec_pb (null = pending)."""
    return pl.read_csv(
        files("collide2v").joinpath("data/cross_sections.csv").read_bytes(),
        comment_prefix="#",
        schema_overrides={"xsec_pb": pl.Float64},
    )


@cache
def _schema(source: Source, dataset_version: str) -> pl.Schema:
    """Schema of a dataset version, from one file (one footer read); all its files share it."""
    man = _manifest(source, dataset_version)
    if not os.access(EOS_ROOT, os.R_OK):
        raise FileNotFoundError(
            f"cannot read {EOS_ROOT}: needs the CERN EOS mount and read access to the "
            "foundational-model-dataset project"
        )
    return pl.scan_parquet(man["path"][0]).collect_schema()


def _whole(x: object, name: str, lo: int | None = None) -> int:
    """`x` as an int if it is a whole number >= `lo` (``1e3`` is fine, ``2.5`` and ``"3"`` not)."""
    if isinstance(x, bool) or not isinstance(x, Real):
        raise TypeError(f"{name} must be a whole number, got {x!r}")
    if not float(x).is_integer() or (lo is not None and x < lo):  # nan and inf fail is_integer
        bound = "" if lo is None else f" >= {lo}"
        raise ValueError(f"{name} must be a whole number{bound}, got {x!r}")
    return int(x)


def _duplicates(xs: list[str]) -> list[str]:
    """Names that occur more than once in `xs`, sorted."""
    return sorted({x for x in xs if xs.count(x) > 1})


def _collections(schema: pl.Schema) -> dict[str, list[str]]:
    """Columns per collection: 'L1T_PUPPIPart_PT' -> 'L1T_PUPPIPart', 'Vertex_X' -> 'Vertex'."""
    groups: dict[str, list[str]] = {}
    for c in schema:
        groups.setdefault(c.rsplit("_", 1)[0], []).append(c)
    return groups


def _select_exprs(
    schema: pl.Schema,
    collections: list[str] | None,
    max_entries: int | dict[str, int] | None,
) -> list[pl.Expr]:
    """Column selection shared by all processes: per collection, n_<collection> and its columns."""
    groups = _collections(schema)
    if collections is not None:
        if not collections:
            raise ValueError("collections is empty; pass None to load all columns")
        if dup := _duplicates(collections):
            raise ValueError(f"duplicate collections {dup}")
        if missing := sorted(set(collections) - groups.keys()):
            raise ValueError(f"unknown collections {missing}; see list_collections()")
        groups = {g: groups[g] for g in collections}

    lists = {g: [c for c in cols if isinstance(schema[c], pl.List)] for g, cols in groups.items()}
    if not isinstance(max_entries, dict):
        max_entries = dict.fromkeys(groups, max_entries)
    elif unknown := sorted(set(max_entries) - groups.keys()):
        raise ValueError(f"max_entries_per_event keys {unknown} are not selected collections")
    elif scalar := sorted(g for g in max_entries if not lists[g]):
        raise ValueError(f"max_entries_per_event keys {scalar} have no lists to truncate")

    exprs = []
    for g, cols in groups.items():
        k = max_entries.get(g)
        if lists[g]:
            exprs.append(pl.col(lists[g][0]).list.len().alias(f"n_{g}"))
        exprs += [
            pl.col(c).list.head(k) if k is not None and c in lists[g] else pl.col(c) for c in cols
        ]
    return exprs


def _resolve_counts(
    procs_df: pl.DataFrame,
    counts: dict[str, int] | None,
    n_events: int | None,
    mix: str | dict[str, float] | None,
    processes: list[str] | None,
) -> dict[str, int]:
    """Exact events per process from the sizing arguments of `scan` (largest remainder)."""
    if (counts is None) == (n_events is None):
        raise ValueError("pass exactly one of counts= or n_events=")
    avail = dict(procs_df.select("process", "n_available").iter_rows())
    if counts is not None:
        if mix is not None or processes is not None:
            raise ValueError("counts= excludes mix= and processes=")
        w = counts
    elif isinstance(mix, dict):
        if processes is not None:
            raise ValueError("mix dict keys already define processes")
        w = dict(mix)
        if bad := {p: v for p, v in w.items() if isinstance(v, bool) or not isinstance(v, Real)}:
            raise TypeError(f"mix weights must be numbers, got {bad}")
    elif mix in (None, "flat", "xsec"):
        if mix == "xsec":
            warnings.warn(
                "cross sections are work in progress and in part wrong (proof of principle)",
                stacklevel=3,
            )
        if processes is not None and (dup := _duplicates(processes)):
            raise ValueError(f"duplicate processes {dup}")
        xs = dict(procs_df.select("process", "xsec_pb").iter_rows())
        ps = sorted(avail) if processes is None else processes
        w = {p: xs.get(p) if mix == "xsec" else 1.0 for p in ps}
    else:
        raise ValueError(f"unknown mix {mix!r}")

    if unknown := sorted(set(w) - set(avail)):
        raise ValueError(
            f"unknown processes {unknown}; see list_processes() (some processes exist only in "
            "another dataset_version)"
        )
    if missing := [p for p, v in w.items() if v is None]:
        warnings.warn(f"skipping processes without a cross section: {missing}", stacklevel=3)
        w = {p: v for p, v in w.items() if v is not None}
    if not w or not all(0 <= v < math.inf for v in w.values()) or sum(w.values()) <= 0:
        raise ValueError("counts/weights must be finite and >= 0, with at least one > 0")

    if counts is not None:
        want = w
    else:
        total = sum(w.values())
        q = {p: n_events * v / total for p, v in w.items()}
        want = {p: int(x) for p, x in q.items()}
        # ties by name, so the result does not depend on dict order
        for p in sorted(q, key=lambda p: (want[p] - q[p], p))[: n_events - sum(want.values())]:
            want[p] += 1
    if bad := {p: (n, avail[p]) for p, n in want.items() if n > avail[p]}:
        raise ValueError(f"requested > available (requested, available): {bad}")
    return want


def _process_frame(
    man: pl.DataFrame, exprs: list[pl.Expr], p: str, n: int, seed: int
) -> pl.LazyFrame:
    """Lazy query for `n` events of process `p`, with the interleave key `_t`.

    Files are taken in a seeded random order until they hold `n` events. Event i gets
    _t = (i + u_i) / n with a pseudo-random u_i in [0, 1), so merging processes by _t gives
    every prefix the target mix, with a random order of processes within each round.
    """
    rng = random.Random(f"{seed}:{p}")  # per process, independent of the other processes
    f = man.filter(pl.col("process") == p)
    order = list(range(f.height))
    rng.shuffle(order)
    f = f[order].filter(pl.col("n_events").cum_sum().shift(1, fill_value=0) < n)
    return (
        # n_rows, not .head(n): merge_sorted in scan() blocks slice pushdown into the scan
        pl.scan_parquet(f["path"].to_list(), n_rows=n)
        .select(exprs)
        .with_columns(process=pl.lit(p, man.schema["process"]))
        .with_row_index("_t")
        .with_columns((pl.col("_t") + _u01(pl.col("_t"), rng.getrandbits(32))) / n)
    )


def _u01(i: pl.Expr, salt: int) -> pl.Expr:
    """Pseudo-random value in [0, 1) per non-negative integer `i`.

    Looks odd, but this is a murmur3-style integer mix written out, rather than
    ``Expr.hash``, whose values can change between Polars versions: the output order then
    depends only on the seed.
    """
    x = (i.cast(pl.UInt64) + salt) % 2**32
    for shift, mult in ((16, 0x85EBCA6B), (13, 0xC2B2AE35)):
        x = x.xor(x // 2**shift) * mult % 2**32
    return x.xor(x // 2**16) / 2**32
