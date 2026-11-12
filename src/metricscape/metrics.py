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

The batch-association statistics (:func:`batch_nmi`, :func:`batch_auc`, :func:`batch_r2`) quantify how much
information a per-cell score carries about a grouping such as batch. They never touch a neighbour graph, so
they are properties of the score and the data, not of an integration. :func:`pooled_batch_statistics`
computes them within the levels of a fixed partition and pools them, which is how they should be reported.
Neither can separate technical batch effects from genuine between-study biology: donors, disease states and
collection sites are confounded with batch by study design, so the quantity is batch-*associated*
information, not artefact.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._utils import as_rng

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


#: Graph metric callables available to the gene-set analyses, keyed by name.
#:
#: Each entry takes ``(adata, values, **kwargs)`` and returns a float. Further scAtlasTb measures
#: (pairwise local graph dissimilarity, majority-voting disagreement) can be registered here once they
#: move out of the workflow scripts into ``scatlastb_utils``.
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


#: Statistics available to :func:`~metricscape.metrics.pooled_batch_statistics`.
BATCH_STATISTICS = ("nmi", "auc", "r2")


def _entropy(labels: np.ndarray) -> float:
    counts = np.unique(labels, return_counts=True)[1]
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def _mutual_information(score: np.ndarray, batch: np.ndarray, n_bins: int) -> float:
    """Mutual information between a quantile-binned score and batch labels, in nats."""
    bins = min(n_bins, np.unique(score).size)
    if bins < 2:
        return 0.0
    edges = np.quantile(score, np.linspace(0, 1, bins + 1))
    binned = np.digitize(score, edges[1:-1])
    table = pd.crosstab(binned, batch).to_numpy(dtype=float)
    joint = table / table.sum()
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / (px @ py)[nz])).sum())


def batch_nmi(
    score: np.ndarray,
    batch: np.ndarray,
    n_bins: int = 10,
    n_permutations: int = 20,
    seed: int | np.random.Generator | None = None,
) -> float:
    """Permutation-corrected mutual information between a score and batch labels.

    Finite-sample mutual information is positive by construction, so the mean of a permuted-label null is
    subtracted before normalising by the entropy of the batch labels; the result is clipped at zero and is
    comparable to zero by design. Unlike :func:`batch_auc` and :func:`batch_r2` it also sees batches that
    differ in the *spread* of the score rather than its location.

    Parameters
    ----------
    score
        One value per cell.
    batch
        One label per cell.
    n_bins
        Quantile bins for the mutual-information estimate. The estimate depends on this, so fix it and
        report it; use fewer bins for near-zero-inflated scores.
    n_permutations
        Permutations of the batch labels for the null.
    seed
        Random seed or generator for the permutations.

    Returns
    -------
    Corrected NMI in ``[0, 1]``.
    """
    rng = as_rng(seed)
    h_batch = _entropy(batch)
    if h_batch <= 0:
        return 0.0
    observed = _mutual_information(score, batch, n_bins)
    null = np.mean([_mutual_information(score, rng.permutation(batch), n_bins) for _ in range(n_permutations)])
    return float(max(0.0, observed - null) / h_batch)


def batch_auc(score: np.ndarray, batch: np.ndarray) -> float:
    """Macro one-vs-rest Mann-Whitney AUC, folded so that 0.5 is the null regardless of direction.

    Parameters
    ----------
    score
        One value per cell.
    batch
        One label per cell.

    Returns
    -------
    AUC in ``[0.5, 1]``, or ``nan`` with fewer than two batches.
    """
    from scipy.stats import rankdata

    ranks = rankdata(score)
    aucs = []
    for level in np.unique(batch):
        inside = batch == level
        n_in, n_out = int(inside.sum()), int((~inside).sum())
        if n_in == 0 or n_out == 0:
            continue
        auc = (ranks[inside].sum() - n_in * (n_in + 1) / 2) / (n_in * n_out)
        aucs.append(max(auc, 1 - auc))
    return float(np.mean(aucs)) if aucs else float("nan")


def batch_r2(score: np.ndarray, batch: np.ndarray) -> float:
    """Fraction of score variance between batch means (one-way ANOVA), i.e. location differences only.

    Parameters
    ----------
    score
        One value per cell.
    batch
        One label per cell.

    Returns
    -------
    Variance explained in ``[0, 1]``.
    """
    total = float(((score - score.mean()) ** 2).sum())
    if total == 0:
        return 0.0
    between = sum(
        (batch == level).sum() * (score[batch == level].mean() - score.mean()) ** 2 for level in np.unique(batch)
    )
    return float(between / total)


def pooled_batch_statistics(
    score: np.ndarray,
    batch: np.ndarray,
    partition: np.ndarray | None = None,
    statistics: Sequence[str] = BATCH_STATISTICS,
    n_bins: int = 10,
    n_permutations: int = 20,
    min_cells: int = 20,
    seed: int | np.random.Generator | None = None,
) -> tuple[dict[str, float], float, int]:
    """Batch statistics computed within each partition level and pooled weighted by cell count.

    Conditioning on a partition held fixed across models removes the composition confound: batches differ
    in which cell types they contain, so a clean marker score still looks batch-associated when one study
    sequenced more of a population. Non-finite scores are ignored.

    Parameters
    ----------
    score
        One value per cell.
    batch
        One batch label per cell.
    partition
        One partition label per cell, typically a fixed cell-type annotation. ``None`` pools all cells.
    statistics
        Which of :data:`BATCH_STATISTICS` to compute.
    n_bins, n_permutations
        Passed to :func:`batch_nmi`.
    min_cells
        Partition levels with fewer usable cells than this, or a single batch, are skipped.
    seed
        Random seed or generator for the permutation null.

    Returns
    -------
    The pooled value per statistic (``nan`` when no level is usable), the number of cells used, and the
    number of partition levels used.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> rng = np.random.default_rng(0)
    >>> batch = rng.choice(["b1", "b2"], 400)
    >>> score = rng.normal(size=400) + (batch == "b2") * 3.0
    >>> values, n_cells, n_parts = ms.metrics.pooled_batch_statistics(score, batch, statistics=["r2"])
    >>> bool(values["r2"] > 0.5), n_cells, n_parts
    (True, 400.0, 1)
    """
    unknown = set(statistics) - set(BATCH_STATISTICS)
    if unknown:
        raise ValueError(f"Unknown batch statistics {sorted(unknown)}; available: {list(BATCH_STATISTICS)}")
    rng = as_rng(seed)
    funcs: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
        "nmi": lambda sc, bt: batch_nmi(sc, bt, n_bins, n_permutations, rng),
        "auc": batch_auc,
        "r2": batch_r2,
    }
    batch = np.asarray(batch)
    finite = np.isfinite(score)
    if partition is None:
        groups = [finite]
    else:
        partition = np.asarray(partition)
        groups = [finite & (partition == level) for level in pd.unique(partition)]
    usable = [g for g in groups if g.sum() >= min_cells and np.unique(batch[g]).size > 1]
    weights = np.array([g.sum() for g in usable], dtype=float)

    out: dict[str, float] = {}
    for stat in statistics:
        if not usable:
            out[stat] = float("nan")
        else:
            values = np.array([funcs[stat](score[g], batch[g]) for g in usable], dtype=float)
            out[stat] = float(np.average(values, weights=weights))
    return out, float(weights.sum()), len(usable)
