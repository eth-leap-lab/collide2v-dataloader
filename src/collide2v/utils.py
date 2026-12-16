"""Helpers to use on the LazyFrame returned by `collide2v.scan`."""

import polars as pl


def pad_to_rect(col: str, k: int, fill: float | list = 0) -> pl.Expr:
    """Turn a list column into a fixed-size array column.

    Each list is truncated or padded with `fill` to length `k`. The element dtype is
    kept (e.g. float16 stays float16). Nulls inside the lists are also replaced by `fill`;
    a null list stays null.

    Parameters
    ----------
    col : str
        Name of a list column, e.g. ``"L1T_PUPPIPart_PT"``.
    k : int
        Length of the output arrays.
    fill : float or list, default 0
        Value for the padded entries. It must be representable in the element dtype
        (e.g. no ``-1`` for an unsigned column, no ``0.5`` for an integer one); otherwise
        the result is upcast.

    Returns
    -------
    polars.Expr
        Expression giving a ``pl.Array`` column of width `k`.

    Notes
    -----
    Only the outer axis is padded. For nested columns such as ``Constituents`` (one list
    per jet), pass ``fill=[]``: the result has `k` jets, each with its own, still ragged,
    list of constituents.

    The number of real entries per row is ``pl.col(col).list.len().clip(upper_bound=k)``,
    which gives the mask. Do not use ``n_<collection>`` for this: it counts objects
    before `max_entries_per_event` truncation. Convert to numpy with
    ``.to_series().to_numpy()``, which gives shape ``(N, k)``; ``DataFrame.to_numpy()`` on
    an array column gives an object array instead.

    Examples
    --------
    Needs numpy (e.g. the ``notebooks`` extra).

    >>> import numpy as np
    >>> x = df.select(pad_to_rect("L1T_PUPPIPart_PT", 128)).to_series().to_numpy()
    >>> n = df["L1T_PUPPIPart_PT"].list.len().clip(upper_bound=128).to_numpy()
    >>> mask = n[:, None] > np.arange(128)
    """
    return (
        pl.col(col)
        .list.gather(list(range(k)), null_on_oob=True)
        .list.eval(pl.element().fill_null(fill))
        .list.to_array(k)
    )
