"""Properties of `_interleave` that the small synthetic dataset cannot show."""

import polars as pl
import pytest

from collide2v import _interleave


class _Rows:
    """Stands in for `_Buffer`: process `c` yields the integers 1000 * c, 1000 * c + 1, ..."""

    def __init__(self, c: int) -> None:
        self.c, self.i = c, 0

    def take(self, k: int) -> pl.DataFrame:
        df = pl.DataFrame({"v": pl.int_range(self.i, self.i + k, eager=True) + 10_000_000 * self.c})
        self.i += k
        return df


def test_take_keeps_rows_in_order_for_a_large_chunk() -> None:
    """Sorting the pieces by process must not shuffle the rows within a process."""
    chunk = pl.Series(pl.int_range(300_000, eager=True) * 7919 % 3).cast(pl.UInt16)
    out = _interleave._take([_Rows(c) for c in range(3)], chunk)
    counts = [0, 0, 0]
    seen = []
    for c in chunk.to_list():
        seen.append(counts[c] + 10_000_000 * c)
        counts[c] += 1
    expected = pl.Series("v", seen)
    assert out["v"].equals(expected)


def test_equal_keys_are_ordered_by_process() -> None:
    """Processes with the same count and salt tie on every key; the tie goes to the first."""
    parts = [_interleave.Part(n, 300_000, 7, []) for n in "ab"]
    codes = pl.concat(list(_interleave.order(parts)))
    assert codes.to_list() == [0, 1] * 300_000


def test_a_key_that_rounds_to_one_is_not_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """(i + u) / n is exactly 1.0 for the last event when u is just below 1; it must stay."""
    monkeypatch.setattr(_interleave, "_u01", lambda i, salt: pl.lit(1 - 2**-53))
    parts = [_interleave.Part("a", 40, 1, []), _interleave.Part("b", 25, 2, [])]
    for window in (1_000_000, 10):  # one window, and several
        monkeypatch.setattr(_interleave, "WINDOW", window)
        assert sum(len(c) for c in _interleave.order(parts)) == 65


def test_the_source_honours_the_batch_size_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = {}
    monkeypatch.setattr(
        _interleave, "register_io_source", lambda source, **kw: seen.setdefault("source", source)
    )
    parts = [_interleave.Part("a", 30, 1, []), _interleave.Part("b", 20, 2, [])]
    schema = pl.Schema({"x": pl.Int64})
    _interleave.interleave(parts, schema, [], pl.Enum(["a", "b"]))
    sizes = [len(df) for df in seen["source"](["process"], None, None, 3)]
    assert sum(sizes) == 50
    assert max(sizes) == 3


@pytest.mark.parametrize(
    ("batch_bytes", "hint", "sizes"),
    [
        (10**9, None, [1000, 49_000]),  # narrow rows: one long batch after the first
        (1, None, [1000] * 50),  # wide rows: STEP
        (10**9, 300, [300] * 166 + [200]),  # Polars' hint caps both
        (1, 300, [300] * 166 + [200]),
    ],
)
def test_batch_length_follows_the_row_size(
    monkeypatch: pytest.MonkeyPatch, batch_bytes: int, hint: int | None, sizes: list[int]
) -> None:
    monkeypatch.setattr(_interleave, "BATCH_BYTES", batch_bytes)
    seen = {}
    monkeypatch.setattr(
        _interleave, "register_io_source", lambda source, **kw: seen.setdefault("source", source)
    )
    parts = [_interleave.Part("a", 30_000, 1, []), _interleave.Part("b", 20_000, 2, [])]
    _interleave.interleave(parts, pl.Schema({"x": pl.Int64}), [], pl.Enum(["a", "b"]))
    assert [len(df) for df in seen["source"](["process"], None, None, hint)] == sizes
