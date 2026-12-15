"""Build the file manifest from the Parquet footers of a COLLIDE-2V production.

Development tool, not shipped with the package. Only file footers are read, no data.

The manifest has one row per file, with columns ``process`` (``pl.Enum``), ``file`` (path
relative to the root), ``n_events`` and ``dataset_version``. Files without
``dataset_version`` metadata are skipped. The script also reports schema differences,
dataset versions and row-group layouts across files.

Examples
--------
    uv run scripts/build_manifest.py ROOT --procs 22 --threads 8
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
from pathlib import Path
import time

import polars as pl
import pyarrow.parquet as pq


def read_file(path: Path) -> dict:
    """Read the footer of one file.

    Parameters
    ----------
    path : pathlib.Path
        Parquet file, inside its process folder.

    Returns
    -------
    dict
        Process, relative path, event count (footer and metadata), number of row
        groups, dataset version and a hash of the schema.
    """
    pf = pq.ParquetFile(path)
    md = pf.metadata
    kv = {k.decode(): v.decode() for k, v in (md.metadata or {}).items() if k != b"ARROW:schema"}
    return {
        "process": path.parent.name,
        "file": f"{path.parent.name}/{path.name}",
        "n_events": md.num_rows,
        "n_row_groups": md.num_row_groups,
        "meta_n_events": int(kv.get("nEvents", -1)),
        "dataset_version": kv.get("dataset_version"),
        # column names and types only (nullability and metadata differ harmlessly)
        "schema_hash": hashlib.sha1(
            str([(f.name, str(f.type)) for f in pf.schema_arrow]).encode()
        ).hexdigest()[:12],
    }


def read_chunk(paths: list[Path], threads: int) -> list[dict]:
    """Read the footers of several files with a thread pool.

    Parameters
    ----------
    paths : list of pathlib.Path
        Parquet files.
    threads : int
        Number of threads.

    Returns
    -------
    list of dict
        One `read_file` result per file, in order.
    """
    with ThreadPoolExecutor(threads) as ex:
        return list(ex.map(read_file, paths))


def read_all(paths: list[Path], procs: int, threads: int) -> list[dict]:
    """Read the footers of all files with a process pool.

    Parsing a footer holds the GIL, so files are spread over processes, each with a
    thread pool for the I/O.

    Parameters
    ----------
    paths : list of pathlib.Path
        Parquet files.
    procs : int
        Number of processes.
    threads : int
        Number of threads per process.

    Returns
    -------
    list of dict
        One `read_file` result per file, in order.
    """
    chunks = [paths[i : i + 200] for i in range(0, len(paths), 200)]
    with ProcessPoolExecutor(procs) as ex:
        return [r for rows in ex.map(read_chunk, chunks, [threads] * len(chunks)) for r in rows]


def main():
    """Build the manifest and report inconsistencies; see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("src/collide2v/data/manifest_eos.parquet"))
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8, help="per process")
    ap.add_argument("--limit", type=int, default=None, help="first N files only (benchmarking)")
    args = ap.parse_args()

    paths = sorted(args.root.glob("*/*.parquet"))[: args.limit]
    print(f"{len(paths)} files under {args.root}", flush=True)
    t0 = time.perf_counter()
    df = pl.DataFrame(read_all(paths, args.procs, args.threads))
    dt = time.perf_counter() - t0
    print(f"read {len(paths)} footers in {dt:.0f} s ({len(paths) / dt:.0f} files/s)", flush=True)

    # checks
    if (bad := df.filter(pl.col("n_events") != pl.col("meta_n_events"))).height:
        print(f"WARNING: footer row count != nEvents metadata in {bad.height} files")
    print("dataset versions:", dict(Counter(df["dataset_version"])))
    print("row groups per file:", dict(Counter(df["n_row_groups"])))
    # files without dataset_version metadata are not from the production (stray or old format)
    if (stray := df.filter(pl.col("dataset_version").is_null())).height:
        print(
            f"WARNING: skipping {stray.height} files without dataset_version: {stray['file'].to_list()}"
        )
        df = df.filter(pl.col("dataset_version").is_not_null())

    # the loader assumes one schema per dataset version
    hashes = (
        df.group_by("dataset_version", "schema_hash")
        .agg(pl.len(), pl.col("file").first(), pl.col("process").unique().sort())
        .sort("dataset_version", "len", descending=[False, True])
    )
    with pl.Config(fmt_str_lengths=120, tbl_rows=-1, tbl_width_chars=250):
        print(hashes)
    for (version,), g in hashes.group_by("dataset_version", maintain_order=True):
        ref = pl.scan_parquet(args.root / g["file"][0]).collect_schema()
        for f in g["file"][1:]:
            s = pl.scan_parquet(args.root / f).collect_schema()
            diff = {
                c: (ref.get(c), s.get(c)) for c in ref.keys() | s.keys() if ref.get(c) != s.get(c)
            }
            print(f"WARNING: {version}: {f} differs from the majority schema: {diff}")

    procs = pl.Enum(sorted(df["process"].unique()))
    man = df.select(pl.col("process").cast(procs), "file", "n_events", "dataset_version").sort(
        "process", "file"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    man.write_parquet(args.out, compression="zstd")
    print(f"wrote {args.out}: {man.height} files, {man['n_events'].sum()} events")


if __name__ == "__main__":
    main()
