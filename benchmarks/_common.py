"""Shared benchmark plumbing: one subprocess per case, measurements, JSONL output.

Each case runs in a fresh Python process, so that its peak RSS is its own and caches
from earlier cases (Polars, the manifest) do not carry over. The parent calls `run`, the
child calls `measure` and prints one JSON line.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "benchmarks" / "results"


def bytes_read() -> int:
    """Bytes this process has read so far (``rchar``).

    Polars reads Parquet with ``pread``, so ``rchar`` counts what came over the EOS FUSE
    mount, cached or not; ``read_bytes`` stays 0 on FUSE.
    """
    with Path("/proc/self/io").open() as f:
        return int(next(line for line in f if line.startswith("rchar:")).split()[1])


def peak_rss_gb() -> float:
    """Peak resident memory of this process so far, in GB (``ru_maxrss`` is in kB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def measure(fn: Callable[[], dict | None]) -> dict:
    """Time `fn` and record its peak RSS and bytes read; `fn` may return extra fields."""
    rss0, read0 = peak_rss_gb(), bytes_read()
    t0 = time.perf_counter()
    extra = fn() or {}
    seconds = time.perf_counter() - t0
    return {
        "seconds": seconds,
        "read_gb": (bytes_read() - read0) / 1e9,
        "peak_rss_gb": peak_rss_gb(),
        "base_rss_gb": rss0,
        "rss_increase_gb": peak_rss_gb() - rss0,  # what the operation itself added
        **extra,
    }


def child_main(cases: dict[str, Callable[[dict], dict]]) -> bool:
    """If called as a child (``--case JSON``), run that case, print its result, return True."""
    if len(sys.argv) != 3 or sys.argv[1] != "--case":
        return False
    case = json.loads(sys.argv[2])
    try:
        result = cases[case["kind"]](case)
    except Exception as e:  # report and go on with the next case
        result = {"error": f"{type(e).__name__}: {e}"}
    print(json.dumps(result))
    return True


def run(script: str, case: dict, threads: int | None = None) -> dict:
    """Run one case of `script` in a fresh process and return its measurements."""
    env = dict(os.environ)
    if threads:
        env["POLARS_MAX_THREADS"] = str(threads)
    out = subprocess.run(
        [sys.executable, script, "--case", json.dumps(case)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if out.returncode != 0:
        return {"error": out.stderr.strip().splitlines()[-1] if out.stderr else "crashed"}
    return json.loads(out.stdout.strip().splitlines()[-1])


def metadata(threads: int | None) -> dict:
    """Machine and software versions, recorded with every result."""
    import polars as pl

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    cpuinfo = Path("/proc/cpuinfo").read_text().splitlines()
    cpu = next((x.split(":", 1)[1].strip() for x in cpuinfo if x.startswith("model name")), "")
    mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    n_cpus = len(os.sched_getaffinity(0))
    # in a container, the cgroup limits are what the benchmark actually gets
    cg = Path("/sys/fs/cgroup")
    if (f := cg / "cpu.max").exists() and (q := f.read_text().split())[0] != "max":
        n_cpus = min(n_cpus, int(q[0]) // int(q[1]))
    if (f := cg / "memory.max").exists() and (m := f.read_text().strip()) != "max":
        mem_gb = min(mem_gb, int(m) / 1e9)
    return {
        "time_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": platform.node(),
        "cpu": cpu,
        "n_cpus": n_cpus,
        "mem_gb": round(mem_gb),
        "python": platform.python_version(),
        "polars": pl.__version__,
        "collide2v": version("collide2v"),
        "git": git("rev-parse", "--short", "HEAD")
        + ("-dirty" if git("status", "--porcelain") else ""),
        "polars_max_threads": threads or pl.thread_pool_size(),
    }


def append(path: Path, rows: list[dict]) -> None:
    """Append result rows to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def brief(r: dict) -> str:
    """One-line description of a result, for progress output."""
    if "error" in r:
        return r["error"]
    return f"{r['seconds']:.2f} s, {r['read_gb']:.3f} GB read, +{r['rss_increase_gb']:.2f} GB RSS"


def summary(rows: list[dict], by: list[str], metrics: list[str]) -> str:
    """Markdown table per group: the median of each metric, and min-max of the first one."""
    import polars as pl

    df = pl.DataFrame([r for r in rows if "error" not in r])
    if df.is_empty():
        return "(no successful runs)"
    metrics = [m for m in metrics if m in df.columns]
    first = pl.col(metrics[0])
    t = df.group_by(by, maintain_order=True).agg(
        runs=pl.len(),
        **{m: pl.col(m).median().round(3) for m in metrics},
        **{f"{metrics[0]}_range": pl.format("{}-{}", first.min().round(2), first.max().round(2))},
    )
    lines = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * t.width]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in t.iter_rows()]
    return "\n".join(lines)
