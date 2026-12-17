"""How `scan` turns `counts`, `n_events` and `mix` into events per process."""

import polars as pl
import pytest

from collide2v.core import _resolve_counts

PROCS = pl.DataFrame(
    {"process": ["a", "b", "c"], "n_available": [100, 100, 100], "xsec_pb": [1.0, 3.0, None]}
)


def test_n_events_sums_exactly_with_ties_broken_by_name() -> None:
    """Rounding gives exactly n_events, and equal remainders go to the first names."""
    assert _resolve_counts(PROCS, None, 10, "flat", None) == {"a": 4, "b": 3, "c": 3}


def test_dict_mix_splits_by_weight() -> None:
    """A dict mix splits n_events in proportion to its weights."""
    assert _resolve_counts(PROCS, None, 8, {"a": 1, "b": 3}, None) == {"a": 2, "b": 6}


def test_xsec_mix_skips_processes_without_cross_section() -> None:
    """mix="xsec" warns and leaves out processes whose cross section is unknown."""
    with pytest.warns(UserWarning):
        assert _resolve_counts(PROCS, None, 8, "xsec", None) == {"a": 2, "b": 6}


def test_counts_pass_through() -> None:
    """Explicit counts are used as given."""
    assert _resolve_counts(PROCS, {"a": 5, "c": 0}, None, None, None) == {"a": 5, "c": 0}


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (({"a": 1}, 5, None, None), "exactly one"),
        ((None, None, None, None), "exactly one"),
        (({"a": 1}, None, "flat", None), "excludes"),
        ((None, 5, {"a": 1}, ["a"]), "already define"),
        ((None, 5, {"x": 1}, None), "unknown processes"),
        ((None, 5, {"a": float("nan")}, None), "finite"),
        ((None, 5, {"a": 0}, None), "at least one"),
        (({"a": 101}, None, None, None), "requested > available"),
        ((None, 5, None, ["a", "b", "a"]), "duplicate processes"),
        ((None, 5, None, []), "processes is empty"),
    ],
    ids=[
        "both",
        "neither",
        "counts-and-mix",
        "dict-and-processes",
        "unknown",
        "nan",
        "all-zero",
        "too-many",
        "duplicate",
        "empty-processes",
    ],
)
def test_invalid_sizing_raises(args: tuple, match: str) -> None:
    """Inconsistent or impossible sizing arguments raise a ValueError naming the problem."""
    with pytest.raises(ValueError, match=match):
        _resolve_counts(PROCS, *args)
