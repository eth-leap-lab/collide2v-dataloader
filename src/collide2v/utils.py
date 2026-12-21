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

    See Also
    --------
    mask : Which entries are real.
    stack : Several list columns of a collection in one array.

    Notes
    -----
    Only the outer axis is padded. For nested columns such as ``Constituents`` (one list
    per jet), pass ``fill=[]``: the result has `k` jets, each with its own, still ragged,
    list of constituents.

    For the real entries use `mask`, not ``n_<collection>``, which counts objects before
    `max_entries_per_event` truncation. Convert the column with ``.to_numpy()``, which gives
    shape ``(N, k)``; ``DataFrame.to_numpy()`` on an array column gives an object array.

    Examples
    --------
    >>> df = lf.select(
    ...     pad_to_rect("L1T_PUPPIPart_PT", 128), m=mask("L1T_PUPPIPart_PT", 128)
    ... ).collect()
    >>> x, m = df["L1T_PUPPIPart_PT"].to_numpy(), df["m"].to_numpy()  # (N, 128) each
    """
    return _pad(pl.col(col), k, fill).list.to_array(k)


def stack(cols: list[str], k: int, fill: float = 0) -> pl.Expr:
    """Stack list columns of one collection into a ``(k, len(cols))`` array column.

    Each row becomes a ``k x len(cols)`` array: object i, feature j. Lists are truncated or
    padded with `fill` to length `k`, as in `pad_to_rect`, and the values are cast to a
    common dtype. A null list gives null entries.

    Parameters
    ----------
    cols : list of str
        List columns of one collection, e.g. ``["L1T_PUPPIPart_PT", "L1T_PUPPIPart_Eta"]``.
    k : int
        Number of objects per row.
    fill : float, default 0
        Value for the padded entries.

    Returns
    -------
    polars.Expr
        Expression giving a ``pl.Array`` column of shape ``(k, len(cols))``, named after the
        first column. ``.to_numpy()`` on it gives shape ``(N, k, len(cols))``; Polars also
        converts it with ``.to_torch()`` and ``.to_jax()``.

    See Also
    --------
    mask : Which entries are real.
    pad_to_rect : One list column as an array.

    Examples
    --------
    >>> feats = ["PT", "Eta", "Phi"]
    >>> lf = lf.with_columns(
    ...     x=stack([f"L1T_PUPPIPart_{f}" for f in feats], 128),
    ...     m=mask("L1T_PUPPIPart_PT", 128),
    ... )
    >>> df = lf.collect()
    >>> x, m = df["x"].to_numpy(), df["m"].to_numpy()  # (N, 128, 3), (N, 128)
    """
    f = len(cols)
    order = [j * k + i for i in range(k) for j in range(f)]  # feature-major to object-major
    return (
        pl.concat_list([_pad(pl.col(c), k, fill) for c in cols])
        .list.gather(order)
        .list.to_array(k * f)
        .reshape((-1, k, f))
    )


def mask(col: str, k: int) -> pl.Expr:
    """Which of the `k` entries of `pad_to_rect` or `stack` are real objects.

    Parameters
    ----------
    col : str
        A list column of the collection, e.g. ``"L1T_PUPPIPart_PT"``.
    k : int
        Length of the padded arrays.

    Returns
    -------
    polars.Expr
        Expression giving a boolean ``pl.Array`` column of width `k`, named after `col`.

    See Also
    --------
    pad_to_rect, stack
    """
    n = pl.col(col).list.len()
    return _pad(pl.int_ranges(n).list.eval(pl.element() >= 0), k, False).list.to_array(k).alias(col)


def _pad(x: pl.Expr, k: int, fill: float | list | bool) -> pl.Expr:
    """List expression `x` truncated or padded with `fill` to length `k`."""
    return x.list.gather(list(range(k)), null_on_oob=True).list.eval(pl.element().fill_null(fill))
