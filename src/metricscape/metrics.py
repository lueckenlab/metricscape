"""Batch-mixing metrics.

A NumPy re-implementation of the NEST-Score (NEighbourhood Sample homogeneiTy-Score) of
:cite:t:`Naas_2025` (R package `jn-goe/NESTScore <https://github.com/jn-goe/NESTScore>`_).

For each cell, the batch frequencies among its ``k`` nearest neighbours are divided by the global
batch frequencies and rescaled to sum to one. The cell's score is the negative Kullback-Leibler
divergence (base 2) of this distribution from the uniform one: ``0`` means the neighbourhood
mirrors the global batch composition, ``-log2(n_batches)`` means it holds a single batch.

:func:`~metricscape.metrics.nest_score` follows the ``metric(adata, use_rep) -> float``
convention of :func:`~metricscape.sim.evaluate_datasets` and by default rescales the mean to
``[0, 1]``. Known properties, which metricscape can be used to explore:

- the score is label-free, so correct integrations of datasets with batch-specific cell types
  are penalised; ``label_key`` computes it within each label instead (an extension, not part of
  the original NEST-Score);
- batches expected to contribute less than about one cell per neighbourhood make the
  global-frequency reweighting noisy; choose ``k`` well above ``1 / smallest batch fraction``;
- the range depends on the number of batches.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse
from sklearn.neighbors import NearestNeighbors


def _rep(adata: AnnData, use_rep: str | None) -> np.ndarray:
    X = adata.X if use_rep in (None, "X") else adata.obsm[use_rep]
    if sparse.issparse(X):
        X = cast(Any, X).toarray()
    return np.asarray(X, dtype=float)


def _nest(X: np.ndarray, codes: np.ndarray, n_batches: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell NEST-Scores and neighbourhood batch frequencies (cells x batches)."""
    k = min(k, len(codes) - 1)
    idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)
    # drop each cell itself; with duplicated points it need not be in the first column
    rows = np.arange(len(codes))[:, None]
    keep = idx != rows
    keep[keep.sum(1) > k, -1] = False  # cell not among its k + 1 neighbours: drop the farthest
    nn = idx[keep].reshape(len(codes), k)
    freq = np.stack([np.bincount(r, minlength=n_batches) for r in codes[nn]]) / k
    glob = np.bincount(codes, minlength=n_batches) / len(codes)
    p = freq / glob
    p /= p.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log2(p * n_batches), 0.0)
    return -terms.sum(1), freq


def nest_score_cells(
    adata: AnnData,
    use_rep: str | None = "X_pca",
    batch_key: str = "batch",
    k: int = 30,
    label_key: str | None = None,
    scaled: bool = False,
    key_added: str | None = None,
) -> np.ndarray:
    """Cell-wise NEST-Score :cite:p:`Naas_2025`.

    Parameters
    ----------
    adata
        Annotated data matrix.
    use_rep
        Key of the embedding in ``adata.obsm``; ``None`` or ``"X"`` uses ``adata.X``.
    batch_key
        Column of ``adata.obs`` with the batch assignment.
    k
        Number of nearest neighbours (Euclidean, excluding the cell itself); capped at the number
        of cells minus one.
    label_key
        Column of ``adata.obs`` with cell labels. If given, neighbours, global batch frequencies
        and the number of batches are taken within each label, so batch-specific labels are not
        penalised; cells of labels present in a single batch get ``NaN``.
    scaled
        Rescale to ``[0, 1]`` as ``1 + score / log2(n_batches)`` (``1`` is perfect mixing).
    key_added
        If given, also store the scores in ``adata.obs[key_added]``.

    Returns
    -------
    Scores per cell: in ``[-log2(n_batches), 0]``, or ``[0, 1]`` if ``scaled``.

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=400, batch_effect=0, seed=0)
    >>> s = ms.metrics.nest_score_cells(adata, use_rep="X", key_added="nest")
    >>> bool(s.max() <= 0), "nest" in adata.obs
    (True, True)
    """
    X = _rep(adata, use_rep)
    groups = (
        {None: np.arange(adata.n_obs)}
        if label_key is None
        else {lab: np.flatnonzero(adata.obs[label_key].to_numpy() == lab) for lab in adata.obs[label_key].unique()}
    )
    batch = adata.obs[batch_key].to_numpy()
    scores = np.full(adata.n_obs, np.nan)
    for ix in groups.values():
        cats, codes = np.unique(batch[ix], return_inverse=True)
        if len(cats) < 2:
            continue
        s, _ = _nest(X[ix], codes, len(cats), k)
        scores[ix] = 1 + s / np.log2(len(cats)) if scaled else s
    if key_added is not None:
        adata.obs[key_added] = scores
    return scores


def nest_score(
    adata: AnnData,
    use_rep: str | None = "X_pca",
    batch_key: str = "batch",
    k: int = 30,
    label_key: str | None = None,
    scaled: bool = True,
) -> float:
    """Mean NEST-Score over cells, as a dataset-level batch-mixing metric.

    Takes the arguments of :func:`~metricscape.metrics.nest_score_cells` and follows the
    ``metric(adata, use_rep)`` convention of :func:`~metricscape.sim.evaluate_datasets`; bind
    other arguments with :func:`functools.partial`.

    Returns
    -------
    Mean score; in ``[0, 1]`` (higher is better mixed) if ``scaled``, else in
    ``[-log2(n_batches), 0]``. With ``label_key``, cells of single-batch labels are ignored
    (``NaN`` if all labels are single-batch).

    Examples
    --------
    >>> from functools import partial
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> space = pd.DataFrame({"batch_effect": [0.0, 10.0], "n_cells": 1000})
    >>> scores = ms.sim.evaluate_space(
    ...     space,
    ...     metrics={
    ...         "nest": ms.metrics.nest_score,
    ...         "nest_by_label": partial(ms.metrics.nest_score, label_key="cell_type"),
    ...     },
    ...     methods={"unintegrated": lambda a: a.X},
    ... )
    >>> scores.pivot_table(index="batch_effect", columns="metric_id", values="metric_value").round(1)
    metric_id     nest  nest_by_label
    batch_effect
    0.0            1.0            1.0
    10.0           0.0            0.0
    """
    s = nest_score_cells(adata, use_rep, batch_key, k, label_key, scaled=scaled)
    return float(np.nanmean(s)) if np.isfinite(s).any() else float("nan")


def nest_pairwise(
    adata: AnnData,
    use_rep: str | None = "X_pca",
    batch_key: str = "batch",
    k: int = 30,
    scale_column: bool = True,
) -> pd.DataFrame:
    """Pairwise batch-to-batch NEST evaluation :cite:p:`Naas_2025`.

    Row ``a``, column ``b`` is the relative representation of batch ``b`` in the neighbourhoods of
    cells of batch ``a``, corrected for global batch frequencies; rows sum to one, so perfect
    mixing gives ``1 / n_batches`` everywhere.

    Parameters
    ----------
    adata, use_rep, batch_key, k
        As in :func:`~metricscape.metrics.nest_score_cells`.
    scale_column
        If ``True``, average the raw neighbourhood frequencies per batch and then correct for global
        frequencies; if ``False``, average the per-cell corrected frequencies (the two options of
        the R package).

    Returns
    -------
    Batches x batches data frame.

    Examples
    --------
    >>> import metricscape as ms
    >>> adata = ms.sim.simulate_dataset(n_cells=400, n_batches=3, batch_effect=10, seed=0)
    >>> ms.metrics.nest_pairwise(adata, use_rep="X").round(1)
    batch   batch_0  batch_1  batch_2
    batch
    batch_0      1.0      0.0      0.0
    batch_1      0.0      1.0      0.0
    batch_2      0.0      0.0      1.0
    """
    cats, codes = np.unique(adata.obs[batch_key].to_numpy(), return_inverse=True)
    _, freq = _nest(_rep(adata, use_rep), codes, len(cats), k)
    glob = np.bincount(codes, minlength=len(cats)) / len(codes)
    if scale_column:
        mat = np.stack([freq[codes == i].mean(0) for i in range(len(cats))]) / glob
    else:
        p = freq / glob
        p /= p.sum(1, keepdims=True)
        mat = np.stack([p[codes == i].mean(0) for i in range(len(cats))])
    mat /= mat.sum(1, keepdims=True)
    index = pd.Index(cats, name=batch_key)
    return pd.DataFrame(mat, index=index, columns=index.rename(batch_key))
