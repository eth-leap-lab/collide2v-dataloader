"""`scan` on the real data; skipped without the CERN EOS mount."""

import pytest

import collide2v

pytestmark = pytest.mark.eos


def test_scan_golden_order() -> None:
    """Seed 0 gives the same events in the same order (the reproducibility promise)."""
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
