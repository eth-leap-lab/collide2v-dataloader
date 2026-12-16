"""`scan` on the real data; skipped without the CERN EOS mount."""

from polars.testing import assert_frame_equal
import pytest

import collide2v

pytestmark = pytest.mark.eos


def test_scan_golden_order() -> None:
    """Seed 0 gives these events in this order; catches changes in Polars or the manifest."""
    df = collide2v.scan(n_events=10, processes=["ggHbb", "minbias"], collections=["Event"])
    got = df.select("process", "Event_Number").collect().rows()
    assert got == [
        ("minbias", [0]),
        ("ggHbb", [0]),
        ("ggHbb", [20]),
        ("minbias", [1]),
        ("ggHbb", [40]),
        ("minbias", [2]),
        ("ggHbb", [60]),
        ("minbias", [3]),
        ("ggHbb", [80]),
        ("minbias", [4]),
    ]


def test_scan_without_interleave_gives_same_events_process_by_process() -> None:
    """interleave=False returns the same events, one process after the other."""
    kw = {"n_events": 10, "processes": ["ggHbb", "minbias"], "collections": ["Event"]}
    mixed = collide2v.scan(**kw).collect()
    blocks = collide2v.scan(**kw, interleave=False).collect()
    assert blocks["process"].to_list() == ["ggHbb"] * 5 + ["minbias"] * 5
    assert_frame_equal(blocks, mixed, check_row_order=False)
