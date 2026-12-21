"""`scan` end to end on a tiny synthetic dataset with the layout of the real one.

Files are ``<root>/<process>/<name>.parquet`` with one row per event, list columns per
collection (one of them nested, like jet constituents) and either one or several row groups
per file, and Float16, array and scalar columns, whose dtypes must survive the PyArrow read.
`reference` is the earlier `pl.merge_sorted` interleave, which the IO source must
reproduce row for row.
"""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import pickle
import signal
import threading
import time
import warnings

import polars as pl
from polars.testing import assert_frame_equal
import pytest

from collide2v import _interleave, core

# process -> (rows, row groups) of each file, per dataset version
LAYOUT = {
    "collide2v_v2.0": {
        "HH_4b": [(40, 1)] * 4,  # one group per file, like the 10k-event groups
        "minbias": [(40, 4)] * 6,  # 10-row groups
        "ggHbb": [(40, 1), (40, 4), (20, 2), (40, 4)],  # mixed, like early WJets/tt
        "ttH_incl": [(15, 3), (25, 1), (40, 8)],
    },
    "collide2v_v1.0": {"ttW_incl": [(23, 1), (31, 1), (17, 1)], "ttZ_incl": [(29, 1), (13, 1)]},
}


def _events(process: str, file: int, rows: int) -> pl.DataFrame:
    """Events whose `Event_Number` identifies them, with lists of varying length."""
    ev = pl.int_range(rows, dtype=pl.Int64) + 1000 * file + 100_000 * sum(map(ord, process))
    n = (pl.int_range(rows) * 7 + file) % 5
    return pl.select(
        Event_Number=pl.concat_list(ev),
        L1T_PUPPIPart_PT=pl.int_ranges(n).cast(pl.List(pl.Float32)) + ev.cast(pl.Float32),
        L1T_PUPPIPart_Eta=pl.int_ranges(n).cast(pl.List(pl.Float32)) * -1.0,
        L1T_PUPPIPart_Mass=(pl.int_ranges(n) / 4).cast(pl.List(pl.Float16)),
        L1T_MET_PT=(ev % 97).cast(pl.Float16),
        Vertex_Pos=pl.concat_list(ev, ev + 1, ev + 2).cast(pl.Array(pl.Float32, 3)),
        L1T_Jet_PT=pl.int_ranges(n % 3).cast(pl.List(pl.Float32)),
        L1T_Jet_Constituents=pl.int_ranges(n % 3).list.eval(pl.int_ranges(pl.element() + 1)),
    )


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    """Write the files and return their manifest, as `core._manifest` gives it."""
    root = tmp_path_factory.mktemp("eos")
    rows = []
    for version, procs in LAYOUT.items():
        for p, files in procs.items():
            (root / p).mkdir(exist_ok=True)
            for k, (size, groups) in enumerate(files):
                name = f"{p}/{version}_{k}.parquet"
                _events(p, k, size).write_parquet(root / name, row_group_size=size // groups)
                rows.append((p, name, size, version, str(root / name)))
    procs = pl.Enum(sorted({r[0] for r in rows}))
    return pl.DataFrame(
        rows,
        schema=["process", "file", "n_events", "dataset_version", "path"],
        orient="row",
    ).with_columns(pl.col("process").cast(procs))


@pytest.fixture(autouse=True, params=[0, 2**62], ids=["row-groups", "whole-files"])
def _synthetic(
    dataset: pl.DataFrame, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setattr(_interleave, "FILE_BYTES", request.param)  # every test with both readers
    monkeypatch.setattr(core, "DATA_ROOT", str(Path(dataset["path"][0]).parent.parent))
    monkeypatch.setattr(core, "_manifest", lambda v: dataset.filter(dataset_version=v))
    monkeypatch.setattr(_interleave, "STEP", 7)  # several batches and refills per scan
    monkeypatch.setattr(_interleave, "BATCH_BYTES", 0)  # every batch has STEP rows
    monkeypatch.setattr(_interleave, "READ_BYTES", 0)  # reads cover the share of one batch
    monkeypatch.setattr(_interleave, "WINDOW", 50)  # several windows of the order
    core._schema.cache_clear()
    yield
    core._schema.cache_clear()


def reference(*, dataset_version: str = "collide2v_v2.0", seed: int = 0, **kw) -> pl.LazyFrame:
    """The interleave of collide2v 0.1.0a1: per-process keys merged by `pl.merge_sorted`."""
    man = core._manifest(dataset_version)
    want = core._resolve_counts(
        core.list_processes(dataset_version=dataset_version),
        kw.get("counts"),
        kw.get("n_events"),
        kw.get("mix"),
        kw.get("processes"),
    )
    schema = core._schema(dataset_version)
    exprs = core._select_exprs(schema, kw.get("collections"), kw.get("max_entries_per_event"))
    frames = []
    for p, n in want.items():
        if n:
            _, salt = core._files(man, p, n, seed)
            frames.append(
                core._process_frame(man, exprs, p, n, seed)
                .with_row_index("_t")
                .with_columns((pl.col("_t") + _interleave._u01(pl.col("_t"), salt)) / n)
            )
    return pl.merge_sorted(frames, key="_t", maintain_order=True).drop("_t")


CASES = {
    "flat": {"n_events": 120},
    "seed": {"n_events": 101, "seed": 5},
    "counts-mid-file-and-zero": {"counts": {"HH_4b": 37, "minbias": 0, "ggHbb": 93, "ttH_incl": 1}},
    "all-of-a-process": {"counts": {"ttH_incl": 80, "HH_4b": 3}},
    "truncate-int": {"n_events": 60, "max_entries_per_event": 2},
    "truncate-dict": {
        "n_events": 60,
        "collections": ["L1T_Jet", "Event"],
        "max_entries_per_event": {"L1T_Jet": 1},
    },
    "mix-dict": {"n_events": 77, "mix": {"minbias": 3, "ggHbb": 1}, "seed": 2},
    "v1": {"n_events": 70, "dataset_version": "collide2v_v1.0"},
    "one-process": {"n_events": 30, "processes": ["ggHbb"]},
    "scalar-and-array": {"n_events": 90, "collections": ["L1T_MET", "Vertex"]},
}


@pytest.fixture(params=list(CASES))
def case(request: pytest.FixtureRequest) -> dict:
    return CASES[request.param]


def test_matches_merge_sorted_reference(case: dict) -> None:
    """Same events in the same order as the merge_sorted interleave."""
    assert_frame_equal(core.scan(**case).collect(), reference(**case).collect())


def test_streaming_and_in_memory_equal_collect(case: dict) -> None:
    lf = core.scan(**case)
    df = lf.collect()
    assert_frame_equal(pl.concat(lf.collect_batches(chunk_size=5)), df)
    assert_frame_equal(lf.collect(engine="in-memory"), df)
    assert_frame_equal(pl.concat(lf.head(31).collect_batches(chunk_size=5)), df.head(31))


@pytest.mark.parametrize(
    ("batch_bytes", "read_bytes", "step"),
    [
        (300, 0, 7),
        (10**9, 0, 7),
        (0, 3000, 7),
        (0, 0, 50),
        (3000, 0, 50),
        (0, 3000, 50),
        (0, 10**9, 50),
    ],
)
def test_batch_and_read_size_change_nothing(
    case: dict, batch_bytes: int, read_bytes: int, step: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Batches of 7 rows to as long as Polars allows, reads of one row group to all, and row
    groups larger (read in pieces) or smaller than STEP (read several at once), agree."""
    df = core.scan(**case).collect()
    monkeypatch.setattr(_interleave, "BATCH_BYTES", batch_bytes)
    monkeypatch.setattr(_interleave, "READ_BYTES", read_bytes)
    monkeypatch.setattr(_interleave, "STEP", step)
    lf = core.scan(**case)
    assert_frame_equal(lf.collect(), df)
    assert_frame_equal(pl.concat(lf.collect_batches(chunk_size=5)), df)
    assert_frame_equal(lf.head(31).collect(), df.head(31))


def test_every_prefix_has_the_target_mix() -> None:
    counts = {"HH_4b": 20, "minbias": 140, "ggHbb": 41, "ttH_incl": 7}
    df = core.scan(counts=counts).select("process").collect()
    seen = df.to_dummies().select(pl.all().cum_sum())  # events of each process in every prefix
    total = sum(counts.values())
    for p, n in counts.items():
        expected = pl.int_range(1, total + 1, eager=True) * n / total
        assert (seen[f"process_{p}"] - expected).abs().max() <= 2


def test_head_and_slice_are_disjoint_and_mixed() -> None:
    lf = core.scan(n_events=160, seed=3)
    train, test = lf.head(120).collect(), lf.slice(120).collect()
    assert_frame_equal(pl.concat([train, test]), lf.collect())
    assert train.join(test, on=["process", "Event_Number"]).is_empty()
    for part in (train, test):
        assert (
            part["process"]
            .value_counts()["count"]
            .is_between(len(part) / 4 - 2, len(part) / 4 + 2)
            .all()
        )
    assert_frame_equal(lf.slice(50, 13).collect(), lf.collect().slice(50, 13))
    assert_frame_equal(lf.tail(3).collect(), lf.collect().tail(3))


def test_without_interleave_processes_follow_one_another() -> None:
    kw = {"counts": {"HH_4b": 37, "ggHbb": 50, "ttH_incl": 3}}
    blocks = core.scan(**kw, interleave=False).collect()
    assert blocks["process"].to_list() == ["HH_4b"] * 37 + ["ggHbb"] * 50 + ["ttH_incl"] * 3
    assert_frame_equal(blocks, core.scan(**kw).collect(), check_row_order=False)


@pytest.mark.parametrize(
    "query",
    [
        lambda lf: lf.select("process"),
        lambda lf: lf.select(pl.len()),
        lambda lf: lf.select("L1T_Jet_Constituents"),
        lambda lf: lf.select("process", "n_L1T_PUPPIPart").filter(pl.col("n_L1T_PUPPIPart") > 2),
        lambda lf: lf.filter(pl.col("process") == "ggHbb").head(9),
        lambda lf: lf.head(40).filter(pl.col("n_L1T_PUPPIPart") == 0),
        lambda lf: lf.group_by("process").agg(pl.len()).sort("process"),
        lambda lf: pl.concat([lf.head(5), lf.slice(100)]),
        lambda lf: lf.head(0),
        lambda lf: lf.head(1),
    ],
    ids=[
        "process",
        "len",
        "nested",
        "filter",
        "filter-head",
        "head-filter",
        "group",
        "concat",
        "empty",
        "head-1",
    ],
)
def test_queries_match_collect_then_query(query) -> None:
    lf = core.scan(n_events=120, max_entries_per_event=3)
    assert_frame_equal(query(lf).collect(), query(lf.collect().lazy()).collect())


def test_one_thread_per_pool_is_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reads wait for their row groups, in a pool of their own; one thread each still finishes."""
    df = core.scan(n_events=120).collect()
    monkeypatch.setattr(_interleave, "_READS", ThreadPoolExecutor(1))
    monkeypatch.setattr(_interleave, "_GROUPS", ThreadPoolExecutor(1))
    monkeypatch.setattr(_interleave, "READ_BYTES", 10**9)
    monkeypatch.setattr(_interleave, "STEP", 50)
    assert_frame_equal(core.scan(n_events=120).collect(), df)


def test_dtypes_survive_the_pyarrow_read() -> None:
    """Float16, nested lists and arrays come out as stored, as the schema promises."""
    lf = core.scan(n_events=60)
    df = lf.collect()
    assert df.schema == lf.collect_schema()
    assert df.schema["L1T_PUPPIPart_Mass"] == pl.List(pl.Float16)
    assert df.schema["L1T_MET_PT"] == pl.Float16
    assert df.schema["Vertex_Pos"] == pl.Array(pl.Float32, 3)
    assert df.schema["L1T_Jet_Constituents"] == pl.List(pl.List(pl.Int64))


@pytest.mark.parametrize("step", [7, 50])  # row groups larger than STEP, and not
@pytest.mark.parametrize(("rows", "left"), [(0, 140), (25, 140), (1000, 140), (0, 3), (25, 52)])
def test_row_groups_come_in_order_and_large_ones_in_pieces(
    dataset: pl.DataFrame, monkeypatch: pytest.MonkeyPatch, step: int, rows: int, left: int
) -> None:
    """Whole, several at once, or in pieces, the rows come in order, never much more than
    asked for: a read holds one row group larger than STEP or up to `rows` events in smaller ones."""
    monkeypatch.setattr(_interleave, "STEP", step)
    monkeypatch.setattr(_interleave, "FILE_BYTES", 0)
    files = dataset.filter(process="ggHbb")  # row groups of 40, 10, 10, 10, 10, 10, 10, ...
    part = _interleave.Part("ggHbb", 140, 0, list(files.select("path", "n_events").iter_rows()))
    buf = _interleave._Buffer(part, 0, [pl.col("Event_Number")], 1)
    buf.rows, buf.left = rows, left
    tables = []
    for t in buf._frames(part.files, ["Event_Number"], 1):
        assert len(t) <= max(step, rows + step)
        tables.append(t)
        buf.left -= len(t)  # as `_read` does
        if buf.left <= 0:
            break
    got = pl.concat(tables).head(left)
    expected = pl.read_parquet(files["path"].to_list(), columns=["Event_Number"]).head(left)
    assert_frame_equal(got, expected)


@pytest.mark.parametrize(
    ("procs", "file_bytes", "whole"),
    [(1, 10**9, True), (4, 10**9, True), (10**9, 10**9, False), (1, 0, False)],
)
def test_whole_files_when_a_file_of_every_process_is_small(
    dataset: pl.DataFrame, monkeypatch: pytest.MonkeyPatch, procs: int, file_bytes: int, whole: bool
) -> None:
    """Files are read whole (one frame each) if processes x uncompressed file size stay under
    FILE_BYTES, else a row group or less at a time."""
    monkeypatch.setattr(_interleave, "FILE_BYTES", file_bytes)
    files = dataset.filter(process="ggHbb")  # row groups of 40, 10, 10, 10, 10, 10, 10, ...
    part = _interleave.Part("ggHbb", 140, 0, list(files.select("path", "n_events").iter_rows()))
    buf = _interleave._Buffer(part, 0, [pl.col("Event_Number")], procs)
    buf.left = 140
    sizes = [len(t) for t in buf._frames(part.files, ["Event_Number"], procs)]
    if whole:
        assert sizes == files["n_events"].to_list()
    else:
        assert len(sizes) > len(files)
    assert sum(sizes) == files["n_events"].sum()


def test_two_scans_in_one_query() -> None:
    a, b = core.scan(n_events=50), core.scan(n_events=40, seed=1)
    assert_frame_equal(pl.concat([a, b]).collect(), pl.concat([a.collect(), b.collect()]))


def test_stopping_a_batch_loop_early() -> None:
    for i, _ in enumerate(core.scan(n_events=160).collect_batches(chunk_size=5)):
        if i == 2:
            break
    assert core.scan(n_events=160).collect().height == 160


def test_reads_stop_when_the_scan_is_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A closed scan (a loop left early, or Ctrl-C) starts no new reads."""
    done = []
    read = _interleave._Buffer._read

    def slow_read(self: _interleave._Buffer) -> pl.DataFrame:
        time.sleep(0.05)
        done.append(df := read(self))
        return df

    monkeypatch.setattr(_interleave._Buffer, "_read", slow_read)
    counts = {"minbias": 240, "ggHbb": 140}  # 10 files
    core.scan(counts=counts).collect()
    full = len(done)
    for i, _ in enumerate(core.scan(counts=counts).collect_batches(chunk_size=5)):
        if i == 0:
            break
    time.sleep(0.5)
    after = len(done) - full
    time.sleep(0.5)
    assert len(done) - full == after < full


@pytest.mark.parametrize(("read_bytes", "step"), [(0, 7), (10**9, 7), (0, 50), (10**9, 50)])
def test_file_with_fewer_events_than_the_manifest_raises(
    dataset: pl.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read_bytes: int,
    step: int,
) -> None:
    """A stale manifest gives a clear error, not an AttributeError or a short frame."""
    monkeypatch.setattr(_interleave, "READ_BYTES", read_bytes)  # one row group per read, or all
    monkeypatch.setattr(_interleave, "STEP", step)
    copies = {}
    for path in dataset.filter(process="minbias")["path"]:
        copies[path] = str(tmp_path / Path(path).name)
        Path(copies[path]).write_bytes(Path(path).read_bytes())
    first = next(iter(copies.values()))
    pl.read_parquet(first).head(5).write_parquet(first)
    moved = dataset.with_columns(pl.col("path").replace(copies))
    monkeypatch.setattr(core, "_manifest", lambda v: moved.filter(dataset_version=v))
    with pytest.raises(ValueError, match="fewer events than the manifest"):
        core.scan(counts={"HH_4b": 20, "minbias": 240}, seed=0).collect()


@pytest.mark.parametrize("step", [7, 50])
def test_read_error_is_raised(
    dataset: pl.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: int
) -> None:
    """A file that disappears between scan and collect raises instead of giving fewer rows."""
    monkeypatch.setattr(_interleave, "STEP", step)
    copies = {}
    for path in dataset.filter(process="minbias")["path"]:
        copies[path] = str(tmp_path / Path(path).name)
        Path(copies[path]).write_bytes(Path(path).read_bytes())
    moved = dataset.with_columns(pl.col("path").replace(copies))
    monkeypatch.setattr(core, "_manifest", lambda v: moved.filter(dataset_version=v))
    lf = core.scan(counts={"HH_4b": 20, "minbias": 20})
    for c in copies.values():
        Path(c).unlink()
    with pytest.raises(FileNotFoundError, match="No such file"):
        lf.collect()


@pytest.mark.parametrize("rows", [0, 1, 26, 99, 100])
def test_head_reads_only_the_events_it_needs(rows: int) -> None:
    parts = [_interleave.Part("a", 30, 1, []), _interleave.Part("b", 70, 2, [])]
    codes = pl.concat(list(_interleave.order(parts))).head(rows)
    assert _interleave._needed(parts, rows) == [(codes == 0).sum(), (codes == 1).sum()]


def test_scan_can_be_pickled() -> None:
    """A spawned DataLoader worker gets the LazyFrame by pickle; the IO source needs cloudpickle."""
    lf = core.scan(n_events=60, seed=4)
    assert_frame_equal(pickle.loads(pickle.dumps(lf)).collect(), lf.collect())


def _seconds_to_interrupt(consume, lf: pl.LazyFrame) -> float | None:
    """Seconds until `consume(lf)` raises KeyboardInterrupt after a SIGINT at 0.1 s, or None."""
    threading.Timer(0.1, os.kill, (os.getpid(), signal.SIGINT)).start()
    start, raised = time.perf_counter(), None
    for _ in range(3):
        # Polars and Python both act on the signal, so `collect` raises a second
        # KeyboardInterrupt, possibly while the first is handled: catch both
        try:
            try:
                if raised is not None:
                    time.sleep(0.05)
                    return raised
                consume(lf)
                return None
            except KeyboardInterrupt:
                raised = raised or time.perf_counter() - start
        except KeyboardInterrupt:
            raised = raised or time.perf_counter() - start
    return raised


@pytest.mark.parametrize(
    "consume",
    [pl.LazyFrame.collect, lambda lf: list(lf.collect_batches())],
    ids=["collect", "batches"],
)
def test_ctrl_c_raises_while_reads_are_slow(monkeypatch: pytest.MonkeyPatch, consume) -> None:
    """Polars acts on Ctrl-C only when the source yields, and swallows it if Python code runs
    while it closes the source: it must raise within about a second during a slow read."""
    read = _interleave._Buffer._read
    monkeypatch.setattr(_interleave._Buffer, "_read", lambda self: time.sleep(2) or read(self))
    lf = core.scan(n_events=120)
    for _ in range(20):
        assert _seconds_to_interrupt(consume, lf) < 1


@pytest.mark.parametrize(
    ("collections", "interleave", "warns"),
    [
        (["Event", "L1T_MET"], True, False),
        (["Event", "L1T_MET", "Vertex"], True, True),
        (None, True, True),
        (None, False, False),
    ],
)
def test_memory_warning_above_processes_times_collections(
    monkeypatch: pytest.MonkeyPatch, collections: list[str] | None, interleave: bool, warns: bool
) -> None:
    """4 processes x 2 collections are at the threshold (8), x 3 and x all 5 are above it."""
    monkeypatch.setattr(core, "MEMORY_WARN", 8)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        core.scan(n_events=40, collections=collections, interleave=interleave)
    assert any("a lot of memory" in str(w.message) for w in seen) == warns
