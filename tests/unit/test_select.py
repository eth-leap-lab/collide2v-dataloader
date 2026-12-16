"""How `scan` turns `collections` and `max_entries_per_event` into column expressions."""

import polars as pl
import pytest

from collide2v.core import _select_exprs

SCHEMA = pl.Schema(
    {
        "L1T_Jet_PT": pl.List(pl.Float16),
        "L1T_Jet_Eta": pl.List(pl.Float16),
        "Event_Number": pl.Int64,
    }
)


def _columns(collections, max_entries) -> list[str]:
    frame = pl.LazyFrame(schema=SCHEMA)
    return frame.select(_select_exprs(SCHEMA, collections, max_entries)).collect_schema().names()


def test_collections_in_requested_order_with_counts_for_lists() -> None:
    """Each collection brings its columns, and list collections also n_<collection>."""
    assert _columns(["Event", "L1T_Jet"], None) == [
        "Event_Number",
        "n_L1T_Jet",
        "L1T_Jet_PT",
        "L1T_Jet_Eta",
    ]


def test_truncation_keeps_the_first_entries() -> None:
    """max_entries_per_event keeps the first N entries of every list of the collection."""
    df = pl.DataFrame(
        {"L1T_Jet_PT": [[3.0, 2.0, 1.0]], "L1T_Jet_Eta": [[0.5, -0.5, 1.5]], "Event_Number": [7]},
        schema=SCHEMA,
    )
    out = df.select(_select_exprs(SCHEMA, ["L1T_Jet"], {"L1T_Jet": 2}))
    assert out.row(0) == (3, [3.0, 2.0], [0.5, -0.5])


@pytest.mark.parametrize(
    ("collections", "max_entries", "match"),
    [
        ([], None, "empty"),
        (["L1T_Jet", "L1T_Jet"], None, "duplicate collections"),
        (["Jet"], None, "unknown collections"),
        (["L1T_Jet"], {"Event": 5}, "not selected"),
        (None, {"Event": 5}, "no lists"),
    ],
    ids=["empty", "duplicate", "unknown", "key-not-selected", "key-not-a-list"],
)
def test_invalid_selection_raises(collections, max_entries, match: str) -> None:
    """Invalid collections or max_entries_per_event keys raise a ValueError naming the problem."""
    with pytest.raises(ValueError, match=match):
        _select_exprs(SCHEMA, collections, max_entries)
