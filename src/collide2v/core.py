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

from collide2v import _interleave

EOS_ROOT = "/eos/project/f/foundational-model-dataset/samples/production_final"
DEFAULT_DATASET_VERSION = "collide2v_v2.0"
# warn above this many processes x collections in an interleave: 52 x one particle collection
# and 2 x all 33 collections took about 12 GB each; 52 x all is estimated at 90 to 155 GB
MEMORY_WARN = 64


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
        another, so a prefix of the output is no longer mixed: do not split it with
        ``head``/``slice``.
    dataset_version : str, default "collide2v_v2.0"
        Dataset version to read (the ``dataset_version`` entry of the file metadata). Some
        processes exist only in ``"collide2v_v1.0"``; see `list_processes`.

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

    See Also
    --------
    list_processes : Processes, available events and cross sections.
    list_collections : Collections and their variables.

    Notes
    -----
    With `interleave`, every prefix of the output has the target mix, within about two events
    per process; the order of processes within each round of the mix is random. ``lf.head(n)``
    and ``lf.slice(n)`` therefore give disjoint, correctly mixed parts, e.g. for a
    train/test split; ``lf.slice(n)`` still reads the first n events. Separate calls to
    `scan` can overlap. The interleave reads each process a whole file (few processes or
    narrow columns) or a few row groups (about 1000 events each in most files) at a time and
    the next ones in the background, so its memory grows with the number of processes and the
    selected columns, not with the number of events (about 12 GB for 52 processes and one
    particle collection; it warns above 64 processes x collections). When sinking, pass
    ``row_group_size`` (e.g. 500) to ``sink_parquet``; otherwise the writer's memory grows
    with the output.

    Events are selected at file granularity. For each process, `seed` fixes a random
    order of its files, and events are taken in that order. A larger count gives a
    superset of a smaller one, and the events of one process do not depend on which
    other processes are requested. The same arguments give the same events in the same
    order, but this is not guaranteed across releases of this package or updates of the
    data yet.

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
    man = _manifest(dataset_version)
    want = _resolve_counts(
        list_processes(dataset_version=dataset_version),
        counts,
        n_events,
        mix,
        processes,
    )
    schema = _schema(dataset_version)
    exprs = _select_exprs(schema, collections, max_entries_per_event)
    want = {p: n for p, n in want.items() if n > 0}
    if not interleave or len(want) == 1:
        return pl.concat([_process_frame(man, exprs, p, n, seed) for p, n in want.items()])
    n_coll = len(_collections(schema) if collections is None else collections)
    if len(want) * n_coll > MEMORY_WARN:
        warnings.warn(
            f"interleaving {len(want)} processes x {n_coll} collections can take a lot of "
            "memory; read fewer processes or collections, or pass interleave=False if the "
            "processes need not be mixed",
            stacklevel=2,
        )
    parts = []
    for p, n in want.items():
        f, salt = _files(man, p, n, seed)
        parts.append(_interleave.Part(p, n, salt, list(f.select("path", "n_events").iter_rows())))
    return _interleave.interleave(parts, schema, exprs, man.schema["process"])


def list_processes(*, dataset_version: str = DEFAULT_DATASET_VERSION) -> pl.DataFrame:
    """List the processes, their available events and their cross sections.

    Parameters
    ----------
    dataset_version : str, default "collide2v_v2.0"
        Dataset version to list.

    Returns
    -------
    polars.DataFrame
        One row per process, with columns ``process``, ``n_available`` (events) and
        ``xsec_pb`` (cross section in pb).

    Notes
    -----
    Cross sections are work in progress and in part wrong: a proof of principle, not
    for physics results. They are null where no value is available yet.
    """
    return (
        _manifest(dataset_version)
        .group_by("process")
        .agg(n_available=pl.col("n_events").sum())
        .with_columns(pl.col("process").cast(pl.String))
        .join(_xsec(), on="process", how="left")
        .sort("process")
    )


def list_collections(*, dataset_version: str = DEFAULT_DATASET_VERSION) -> pl.DataFrame:
    """List the collections and their variables.

    The names are what `scan` accepts in ``collections``. Columns are named
    ``{collection}_{variable}``, e.g. ``L1T_PUPPIPart_PT`` or ``Vertex_X``.
    Reads one Parquet footer, so it needs the CERN EOS mount.

    Parameters
    ----------
    dataset_version : str, default "collide2v_v2.0"
        Dataset version to list.

    Returns
    -------
    polars.DataFrame
        One row per collection, with columns ``collection`` and ``variables``
        (comma-separated).
    """
    groups = _collections(_schema(dataset_version))
    return pl.DataFrame(
        {
            "collection": list(groups),
            "variables": [", ".join(c.rsplit("_", 1)[1] for c in cs) for cs in groups.values()],
        }
    )


@cache
def _manifest(dataset_version: str) -> pl.DataFrame:
    """Files of one dataset version: process, file, n_events, dataset_version, full path."""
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
def _schema(dataset_version: str) -> pl.Schema:
    """Schema of a dataset version, from one file (one footer read); all its files share it."""
    man = _manifest(dataset_version)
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
        if processes is not None and not processes:
            raise ValueError("processes is empty")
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


def _files(man: pl.DataFrame, p: str, n: int, seed: int) -> tuple[pl.DataFrame, int]:
    """Files of process `p` that hold its first `n` events, and the salt of its interleave key.

    Files are taken in a random order fixed by `seed` and `p`, independent of the other
    processes.
    """
    rng = random.Random(f"{seed}:{p}")
    f = man.filter(pl.col("process") == p)
    order = list(range(f.height))
    rng.shuffle(order)
    f = f[order].filter(pl.col("n_events").cum_sum().shift(1, fill_value=0) < n)
    return f, rng.getrandbits(32)


def _process_frame(
    man: pl.DataFrame, exprs: list[pl.Expr], p: str, n: int, seed: int
) -> pl.LazyFrame:
    """Lazy query for the first `n` events of process `p` (see `_files`)."""
    f, _ = _files(man, p, n, seed)
    return (
        pl.scan_parquet(f["path"].to_list(), n_rows=n)
        .select(exprs)
        .with_columns(process=pl.lit(p, man.schema["process"]))
    )
