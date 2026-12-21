"""Time, bytes read and memory of common `collide2v.scan` workloads, one process per case.

Every case mixes six processes with a flat mix unless it says otherwise, and reads either
one collection (``L1T_PUPPIPart``) or all columns, with or without
``max_entries_per_event=128``.

Examples
--------
    uv run benchmarks/loader.py
    uv run benchmarks/loader.py --quick --cases collect
    uv run benchmarks/loader.py --seed 1    # other files than the last run, i.e. cold
    uv run benchmarks/loader.py --cases batches sink --where n=30000 max_entries=None
"""

import argparse
from pathlib import Path
import tempfile
import time

import _common as c
import polars as pl

import collide2v  # imported here, so that the "build" case does not time the import

PROCESSES = [
    "ggHbb",
    "ggHgammagamma",
    "minbias",
    "QCD_HT250to500",
    "ZJetsToQQ_13TeV-madgraphMLM-pythia8",
    "tt0123j_5f_ckm_LO_MLM_semiLeptonic",
]
# processes whose files have one 10k-event row group
HH = ["HH_4b", "HH_bbWW", "HH_bbZZ", "HH_bbgammagamma", "HH_bbtautau"]
COLUMNS = {"one": ["L1T_PUPPIPart"], "all": None}


def _scan(case: dict):
    processes = {"1": PROCESSES[:1], "6": PROCESSES, "hh": HH, "all": None}[case["processes"]]
    return collide2v.scan(
        n_events=case["n"],
        processes=processes,
        mix=case["mix"],
        collections=COLUMNS[case["cols"]],
        max_entries_per_event=case["max_entries"],
        seed=case["seed"],
        interleave=case["interleave"],
    )


def build(case: dict) -> dict:
    def run() -> None:
        _scan(case)

    return c.measure(run)


def collect(case: dict) -> dict:
    lf = _scan(case)
    return c.measure(lambda: {"events": lf.collect().height})


def batches(case: dict) -> dict:
    lf = _scan(case)

    def run() -> dict:
        t0, first, events = time.perf_counter(), None, 0
        with pl.Config(streaming_chunk_size=case["morsel"]):  # None keeps the default
            for df in lf.collect_batches(chunk_size=1000):
                first = first or time.perf_counter() - t0
                events += df.height
        return {"events": events, "first_batch_s": first}

    return c.measure(run)


def sink(case: dict) -> dict:
    """One local file, with the row group size the README recommends."""
    lf = _scan(case)
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "out.parquet"

        def run() -> dict:
            lf.sink_parquet(out, row_group_size=500)
            return {"events": _rows(out)}

        return c.measure(run)


def shards(case: dict) -> dict:
    """Local files of 1000 events each, as in the README."""
    lf = _scan(case)
    with tempfile.TemporaryDirectory() as d:

        def run() -> dict:
            target = pl.PartitionBy(f"{d}/", max_rows_per_file=1000)
            lf.sink_parquet(target, row_group_size=500, mkdir=True)
            return {"events": _rows(Path(d) / "**/*.parquet")}

        return c.measure(run)


def polars(case: dict) -> dict:
    """Baseline: plain `pl.scan_parquet` on files of the same process."""
    from collide2v.core import _manifest

    files = _manifest("collide2v_v2.0").filter(pl.col("process") == PROCESSES[0])
    files = files.sample(fraction=1, shuffle=True, seed=case["seed"])["path"].to_list()
    # v2.0 files hold 5k or 10k events, so this many files always cover n
    lf = pl.scan_parquet(files[: case["n"] // 5000 + 1], n_rows=case["n"])
    if prefixes := COLUMNS[case["cols"]]:
        lf = lf.select(pl.col(f"^{p}_.*$") for p in prefixes)
    return c.measure(lambda: {"events": lf.collect().height})


def pad(case: dict) -> dict:
    from collide2v.utils import pad_to_rect

    df = _scan(case).collect()
    cols = [col for col in df.columns if col.startswith("L1T_PUPPIPart_")]
    return c.measure(lambda: {"events": df.select(pad_to_rect(col, 128) for col in cols).height})


def _rows(path: Path) -> int:
    return pl.scan_parquet(path).select(pl.len()).collect().item()


FUNCS = {f.__name__: f for f in (build, collect, batches, sink, shards, polars, pad)}
DEFAULT = {
    "n": 10_000,
    "processes": "6",
    "mix": "flat",
    "cols": "one",
    "max_entries": 128,
    "morsel": None,  # pl.Config(streaming_chunk_size=...) for batches; None is the default
    "interleave": True,
}
# (kind, overrides of DEFAULT); a case is identified by its kind and these settings
CASES = [
    ("build", {}),
    *(("collect", {"cols": cols, "max_entries": k}) for cols in COLUMNS for k in (128, None)),
    *(
        (kind, {"n": n, "max_entries": k})
        for kind in ("batches", "collect", "sink", "shards")
        for n in (30_000, 100_000)
        for k in (128, None)
    ),
    *(("batches", {"n": 100_000, "max_entries": k, "morsel": 250}) for k in (128, None)),
    *(
        (kind, {"n": 30_000, "processes": "hh", "max_entries": None})
        for kind in ("batches", "collect")
    ),
    ("collect", {"processes": "1", "max_entries": None}),
    ("polars", {"processes": "1", "max_entries": None}),
    ("collect", {"processes": "all"}),
    ("collect", {"mix": "xsec"}),
    ("pad", {}),
    *(
        (kind, {"n": 100_000, "max_entries": k, "interleave": False})
        for kind in ("batches", "sink")
        for k in (128, None)
    ),
]
SETTINGS = list(DEFAULT)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cases", nargs="+", choices=FUNCS, default=list(FUNCS))
    ap.add_argument(
        "--where", nargs="+", default=[], metavar="KEY=VALUE", help="only cases with these settings"
    )
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, help="POLARS_MAX_THREADS (default: all cores)")
    ap.add_argument("--seed", type=int, default=0, help="change it to read other (cold) files")
    ap.add_argument("--quick", action="store_true", help="10x fewer events, 1 repetition")
    ap.add_argument("--out", type=Path, help="default: results/loader[_quick].jsonl")
    args = ap.parse_args()
    out = args.out or c.RESULTS / ("loader_quick.jsonl" if args.quick else "loader.jsonl")
    meta = c.metadata(args.threads) | {"process_list": PROCESSES}

    rows = []
    for rep in range(1 if args.quick else args.reps):
        for i, (kind, over) in enumerate(CASES):
            if kind not in args.cases:
                continue
            case = DEFAULT | over | {"kind": kind}
            if any(str(case.get(k)) != v for k, v in (w.split("=", 1) for w in args.where)):
                continue
            case["n"] //= 10 if args.quick else 1
            # a seed per run, case and repetition, so that each case reads other files
            case["seed"] = 10_000 * args.seed + 100 * rep + i
            r = c.run(__file__, case, args.threads)
            if r.get("events") and kind != "build":
                r["events_per_s"] = round(r["events"] / r["seconds"])
            rows.append(row := meta | case | r | {"rep": rep})
            c.append(out, [row])
            label = " ".join(f"{k}={case[k]}" for k in SETTINGS)
            print(f"{kind:8} {label} rep={rep}: {c.brief(r)}", flush=True)
    print()
    metrics = ["seconds", "first_batch_s", "events_per_s", "read_gb", "rss_increase_gb"]
    print(c.summary(rows, ["kind", *SETTINGS], metrics))


if __name__ == "__main__":
    if not c.child_main(FUNCS):
        main()
