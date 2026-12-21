"""The interleave key that fixes the order of `scan`'s output."""

import polars as pl

from collide2v._interleave import _u01


def test_u01_golden_values() -> None:
    """The hash is fixed, so a seed gives the same order in every Polars version."""
    got = pl.select(_u01(pl.int_range(5), 12345)).to_series().to_list()
    assert got == [
        0.23545514699071646,
        0.4286574295256287,
        0.25302733527496457,
        0.40552312694489956,
        0.28855688660405576,
    ]
