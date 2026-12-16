"""Cost of reading the first n events of a file, for 1x10k vs 10x1k row-group layouts.

Reads ``pl.scan_parquet(file).head(n).select(cols)`` on v2.0 files of one process, once
cold (a file not read before, see ``results/used_files.txt``) and once warm.

Examples
--------
    uv run benchmarks/rowgroups.py
    uv run benchmarks/rowgroups.py --quick
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

import _common as c

COLUMNS = {"tiny": "L1T_JetPuppiAK4", "puppi": "L1T_PUPPIPart", "all": None}
LAYOUTS = {"1x10k": 1, "10x1k": 10}  # name -> row groups per 10k-event file
VERSION = "collide2v_v2.0"


def read_case(case: dict) -> dict:
    """Child: read the first `n` events of one file, with one column set."""
    import polars as pl

    lf = pl.scan_parquet(case["file"]).head(case["n"])
    if prefix := COLUMNS[case["cols"]]:
        lf = lf.select(pl.col(f"^{prefix}_.*$"))
    return c.measure(lambda: {"rows": lf.collect().height})


def pools(process: str) -> dict[str, list[str]]:
    """10k-event v2.0 files of `process`, by layout (footers are read once, then cached)."""
    cache = c.RESULTS / f"pool_{process}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    import polars as pl
    import pyarrow.parquet as pq

    from collide2v.core import EOS_ROOT, _manifest

    files = (
        _manifest("eos", VERSION)
        .filter(pl.col("process") == process, pl.col("n_events") == 10_000)["path"]
        .to_list()
    )
    with ThreadPoolExecutor(64) as ex:
        n_groups = list(ex.map(lambda p: pq.ParquetFile(p).metadata.num_row_groups, files))
    out = {
        name: sorted(f for f, g in zip(files, n_groups, strict=True) if g == k)
        for name, k in LAYOUTS.items()
    }
    if not all(out.values()):
        raise SystemExit(f"{process} has no files with both layouts under {EOS_ROOT}")
    cache.write_text(json.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--process", default="WJetsToLNu_13TeV-madgraphMLM-pythia8")
    ap.add_argument("--n", type=int, nargs="+", default=[1, 10, 100, 1000, 10_000])
    ap.add_argument("--cols", nargs="+", choices=COLUMNS, default=list(COLUMNS))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, help="POLARS_MAX_THREADS (default: all cores)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="n=1,1000; puppi; 1 repetition")
    ap.add_argument("--out", type=Path, help="default: results/rowgroups[_quick].jsonl")
    args = ap.parse_args()
    if args.quick:
        args.n, args.cols, args.reps = [1, 1000], ["puppi"], 1
    out = args.out or c.RESULTS / ("rowgroups_quick.jsonl" if args.quick else "rowgroups.jsonl")

    c.RESULTS.mkdir(parents=True, exist_ok=True)
    used_log = c.RESULTS / "used_files.txt"
    used = set(used_log.read_text().split()) if used_log.exists() else set()
    rng = random.Random(args.seed)
    fresh = {}
    for layout, files in pools(args.process).items():
        fresh[layout] = [f for f in files if f not in used]
        rng.shuffle(fresh[layout])
    meta = c.metadata(args.threads) | {"process": args.process, "dataset_version": VERSION}

    rows = []
    # layouts alternate innermost, so slow periods on EOS hit both alike
    for rep in range(args.reps):
        for n in args.n:
            for cols in args.cols:
                for layout in LAYOUTS:
                    if not fresh[layout]:
                        raise SystemExit(f"no unread {layout} files left; delete {used_log}")
                    f = fresh[layout].pop()
                    with used_log.open("a") as log:
                        log.write(f + "\n")
                    case = {"kind": "read", "file": f, "n": n, "cols": cols}
                    for cache in ("cold", "warm"):
                        r = c.run(__file__, case, args.threads)
                        row = (
                            meta
                            | case
                            | r
                            | {
                                "layout": layout,
                                "cache": cache,
                                "rep": rep,
                                "file_gb": Path(f).stat().st_size / 1e9,
                            }
                        )
                        rows.append(row)
                        c.append(out, [row])
                        print(f"{layout:6} n={n:<6} {cols:6} {cache}: {c.brief(r)}", flush=True)
    print()
    print(
        c.summary(
            rows,
            ["cols", "n", "cache", "layout"],
            ["seconds", "read_gb", "rss_increase_gb", "peak_rss_gb"],
        )
    )


if __name__ == "__main__":
    if not c.child_main({"read": read_case}):
        main()
