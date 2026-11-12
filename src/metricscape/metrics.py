"""Metric adapters shared with the scAtlasTb workflow.

Moran's I is computed on ``adata.obsp[graph_key]`` with :func:`scanpy.metrics.morans_i`, matching the
workflow's ``metrics/scripts/metrics/morans_i.py`` wrapper, including its convention of clipping negative
values to zero. The clip is kept as the default so values are comparable with published pipeline output, but
it is switchable: a negative Moran's I is informative when a score is *anti*-correlated across neighbours,
and clipping also hides the cancellation of opposing components.

Scanpy computes ``I = (n / sum(w)) * sum_i z_i sum_j w_ij z_j / sum(z^2)`` with ``z = x - mean(x)``, taking
``n`` from the value vector and ``sum(w)`` from the graph passed in. There is no row standardisation and no
symmetry requirement, so a masked or sliced graph is handled arithmetically — but see
:func:`graph_coverage`, because cells left without edges still contribute to ``n`` and ``sum(z^2)`` while
contributing nothing to the numerator.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from anndata import AnnData

#: Default ``obsp`` key holding the neighbour graph.
GRAPH_KEY = "connectivities"


def _as_values(adata: AnnData, values: str | pd.Series | np.ndarray) -> np.ndarray:
    """Resolve a metric input to a numeric array, accepting an ``obs`` key, a Series, or an array."""
    from scipy import sparse

    if isinstance(values, str):
        return np.asarray(adata.obs[values].values, dtype=float)
    if isinstance(values, pd.Series):
        return np.asarray(values.values, dtype=float)
    if sparse.issparse(values):
        return values.T
    return np.asarray(values)


def morans_i(
    adata: AnnData,
    values: str | pd.Series | np.ndarray,
    graph_key: str = GRAPH_KEY,
    clip_negative: bool = True,
    **kwargs: Any,
) -> float | np.ndarray:
    """Moran's I of one or more value vectors on the neighbour graph.

    Parameters
    ----------
    adata
        Annotated data matrix with a neighbour graph in ``adata.obsp[graph_key]``.
    values
        An ``obs`` column name, a Series aligned to ``adata.obs``, or an array. A 2D array is scored
        column-wise by :func:`scanpy.metrics.morans_i` and returns one value per column.
    graph_key
        ``obsp`` key of the graph.
    clip_negative
        Clip negative values to zero, as the scAtlasTb workflow does. Set ``False`` to keep the sign.
    **kwargs
        Forwarded to :func:`scanpy.metrics.morans_i`.

    Returns
    -------
    Moran's I, or ``nan`` when the graph has zero total weight.

    Examples
    --------
    >>> import anndata as ad, numpy as np, scanpy as sc
    >>> import metricscape as ms
    >>> rng = np.random.default_rng(0)
    >>> adata = ad.AnnData(rng.normal(size=(60, 5)))
    >>> sc.pp.neighbors(adata, n_neighbors=5, use_rep="X")
    >>> adata.obs["flat"] = 1.0
    >>> float(np.round(ms.metrics.morans_i(adata, "flat"), 3))
    nan
    """
    import scanpy as sc

    vals = _as_values(adata, values)
    try:
        score = sc.metrics.morans_i(adata.obsp[graph_key], vals=vals, **kwargs)
    except ZeroDivisionError:
        return float("nan")

    if isinstance(score, np.ndarray) and score.ndim > 0:
        return np.clip(score, 0, None) if clip_negative else score
    return max(float(score), 0.0) if clip_negative else float(score)


def graph_coverage(adata: AnnData, graph_key: str = GRAPH_KEY) -> dict[str, float]:
    """Report how much of the graph a metric will actually see.

    Use this before trusting a value computed on a sliced or masked graph. Cells with no remaining edges
    enter ``n`` and the variance denominator but not the numerator, biasing the statistic with no
    consistent direction, and a value above 1.0 is the usual symptom of a degenerate weight matrix.

    Parameters
    ----------
    adata
        Annotated data matrix with a neighbour graph.
    graph_key
        ``obsp`` key of the graph.

    Returns
    -------
    ``n_cells``, ``n_isolated`` (cells with zero edge weight), ``frac_isolated``, ``total_weight``
    and ``mean_degree``.
    """
    graph = adata.obsp[graph_key]
    degree = np.asarray(graph.sum(axis=1)).ravel()
    n_edges = np.asarray((graph > 0).sum(axis=1)).ravel()
    isolated = int((degree == 0).sum())
    return {
        "n_cells": float(adata.n_obs),
        "n_isolated": float(isolated),
        "frac_isolated": float(isolated / adata.n_obs) if adata.n_obs else float("nan"),
        "total_weight": float(graph.sum()),
        "mean_degree": float(n_edges.mean()) if adata.n_obs else float("nan"),
    }


#: Metric callables available to the evaluation analyses, keyed by name.
#:
#: Each entry takes ``(adata, values, **kwargs)`` and returns a float. Further scAtlasTb measures
#: (pairwise local graph dissimilarity, majority-voting disagreement) can be registered here once they
#: move out of the workflow scripts into :mod:`scatlastb_utils`.
METRICS: dict[str, Callable[..., Any]] = {"morans_i": morans_i}


def get_metric(name: str) -> Callable[..., Any]:
    """Look up a metric callable by name.

    Parameters
    ----------
    name
        Key in :data:`METRICS`.

    Returns
    -------
    The metric callable.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.metrics.get_metric("morans_i").__name__
    'morans_i'
    """
    if name not in METRICS:
        raise KeyError(f"Unknown metric {name!r}; available: {sorted(METRICS)}")
    return METRICS[name]
