import numpy as np
import polars as pl

from collide2v.utils import mask, pad_to_rect, stack

DF = pl.DataFrame(
    {"a_PT": [[1.0, 2.0, 3.0], [4.0], []], "a_Eta": [[0.1, 0.2, 0.3], [0.4], []]},
    schema={"a_PT": pl.List(pl.Float32), "a_Eta": pl.List(pl.Float32)},
)


def test_pad_to_rect_truncates_and_pads():
    x = DF.select(pad_to_rect("a_PT", 2, fill=-1)).to_series().to_numpy()
    np.testing.assert_array_equal(x, [[1, 2], [4, -1], [-1, -1]])
    assert x.dtype == np.float32


def test_stack_puts_objects_first_and_features_last():
    x = DF.lazy().select(stack(["a_PT", "a_Eta"], 2)).collect(engine="streaming").to_series()
    assert x.dtype == pl.Array(pl.Float32, (2, 2))
    want = [[[1, 0.1], [2, 0.2]], [[4, 0.4], [0, 0]], [[0, 0], [0, 0]]]
    np.testing.assert_allclose(x.to_numpy(), want)


def test_stack_equals_numpy_stack_of_pad_to_rect():
    cols, k = ["a_PT", "a_Eta"], 4
    want = np.stack([DF.select(pad_to_rect(c, k)).to_series().to_numpy() for c in cols], -1)
    np.testing.assert_array_equal(DF.select(stack(cols, k)).to_series().to_numpy(), want)


def test_mask_marks_the_real_entries():
    m = DF.select(mask("a_PT", 2)).to_series().to_numpy()
    np.testing.assert_array_equal(m, [[True, True], [True, False], [False, False]])
