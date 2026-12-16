"""Plot the row-group benchmark into ``benchmarks/plots/rowgroups.png``.

Medians over repetitions.

Examples
--------
    uv run --group bench benchmarks/plot.py
"""

import argparse
from pathlib import Path

import _common as c
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import polars as pl

PLAIN = FuncFormatter(lambda v, _: f"{v:g}")
PLOTS = Path(__file__).parent / "plots"
SERIES = ["#257de0", "#f47230"]  # categorical slots 1-2 of the validated palette
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
LAYOUT = {"1x10k": "1 row group of 10k events", "10x1k": "10 row groups of 1k events"}
CACHE = {"cold": "-", "warm": ":"}
COLS = {
    "puppi": "L1T_PUPPIPart (110 MB per file)",
    "all": "all columns (2.1 GB per file)",
}

plt.rcParams.update(
    {
        "font.size": 9,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
    }
)


def _load(path: Path) -> pl.DataFrame:
    df = pl.read_ndjson(path)
    return df.filter(pl.col("error").is_null()) if "error" in df.columns else df


def rowgroups(path: Path) -> Path:
    """Time (cold and warm) and bytes read vs n, one column of panels per column set."""
    df = (
        _load(path)
        .group_by("cols", "layout", "cache", "n")
        .agg(pl.col("seconds", "read_gb").median())
        .sort("n")
    )
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.6), sharex=True, layout="constrained")
    for j, (cols, title) in enumerate(COLS.items()):
        top, bottom = axes[0, j], axes[1, j]
        top.set_title(title, fontsize=9, color=TEXT)
        for color, (layout, name) in zip(SERIES, LAYOUT.items(), strict=True):
            d = df.filter(pl.col("cols") == cols, pl.col("layout") == layout)
            style = {"color": color, "lw": 1.6, "marker": "o", "ms": 3.5}
            for cache, ls in CACHE.items():
                dc = d.filter(pl.col("cache") == cache)
                top.plot(dc["n"], dc["seconds"], ls, **style)
            dc = d.filter(pl.col("cache") == "cold")
            bottom.plot(dc["n"], dc["read_gb"] * 1e3, "-", label=name, **style)
        top.set(xscale="log", yscale="log")
        bottom.set(yscale="log", xlabel="events read")
        for ax in (top, bottom):
            ax.xaxis.set_major_formatter(PLAIN)
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(PLAIN)
            ax.yaxis.set_minor_formatter(NullFormatter())
    axes[0, 0].set_ylabel("wall time [s]")
    axes[1, 0].set_ylabel("read through the mount [MB]")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    handles += [Line2D([], [], color=MUTED, ls=ls) for ls in CACHE.values()]
    labels += ["cold (first read of the file)", "warm (same read again)"]
    fig.legend(handles, labels, loc="outside upper center", ncols=2)
    return _save(fig, "rowgroups")


def _save(fig: plt.Figure, name: str) -> Path:
    PLOTS.mkdir(exist_ok=True)
    out = PLOTS / f"{name}.png"
    fig.savefig(out, dpi=150, facecolor="white")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=c.RESULTS)
    args = ap.parse_args()
    print(rowgroups(args.results / "rowgroups.jsonl"))


if __name__ == "__main__":
    main()
