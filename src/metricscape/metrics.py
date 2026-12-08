"""Metrics on per-cell scores: smoothness on a neighbour graph, and association with a categorical covariate.

Graph metrics (:func:`morans_i`, registered in :data:`METRICS`) depend on the graph and so differ between
integrations; association statistics (:func:`nmi`, :func:`auc`, :func:`r2`) depend only on the score and the
labels. None has a built-in good direction; see the "Interpreting metrics" page of the documentation for
how to read them, and each function's notes for what applies to it specifically.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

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
    Moran's I, or ``nan`` when the graph has zero total weight or the values are constant.

    Notes
    -----
    **Definition.** ``I = (n / sum(w)) * sum_ij w_ij z_i z_j / sum(z^2)`` with ``z = x - mean(x)``: the
    covariance of a cell's value with its neighbours' values, relative to the overall variance. ``n`` comes
    from the value vector and ``sum(w)`` from the graph; there is no row standardisation and no symmetry
    requirement.

    **Range and null.** Between -1 and 1 for a well-formed graph; the expectation under no spatial structure
    is ``-1 / (n - 1)``, effectively 0. With the default clipping the range is ``[0, 1]`` and 0 covers both
    "no structure" and "anti-correlated across neighbours". A negative value, visible with
    ``clip_negative=False``, means neighbours tend to have *opposite* values. A value above 1 indicates a
    degenerate graph; see :func:`graph_coverage`.

    **High values.** The score is smoother on the graph: neighbouring cells have similar values. Whether that
    is desirable depends on what the score encodes (:doc:`/metrics`).

    **Dependencies.** The value depends on the graph — number of neighbours and which cells are included —
    and, for gene-set scores, strongly on how many genes were averaged: averaging suppresses gene-level noise,
    so larger random sets score higher. Compare against random sets of the same size on the same graph with
    :meth:`~metricscape.genesets.GeneSetEvaluation.size_matched_floor`.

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

    Use this before trusting a graph metric computed on a sliced or masked graph.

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

    Notes
    -----
    This is a diagnostic, not a metric; there is no better or worse value, only an intact or a broken graph.

    ``frac_isolated`` should be 0. Isolated cells enter Moran's I's ``n`` and variance denominator but not
    its numerator, biasing it with no consistent direction. Any value above 0 means the graph was sliced or
    masked after it was built; rebuild it on the subset instead.

    ``mean_degree`` is the average number of neighbours per cell, typically close to the ``n_neighbors`` the
    graph was built with. A value far below that also points to a sliced graph.
    """
    graph = cast(Any, adata.obsp[graph_key])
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


def morans_i_by_group(
    adata: AnnData,
    keys: str | Sequence[str],
    groupby: str,
    rebuild: bool = True,
    use_rep: str = "X_pca",
    n_neighbors: int = 15,
    graph_key: str = GRAPH_KEY,
    min_cells: int = 50,
    clip_negative: bool = True,
) -> pd.DataFrame:
    """Moran's I computed separately within each group of cells, e.g. within every batch.

    Parameters
    ----------
    adata
        Annotated data matrix with the values in ``obs`` and either an embedding in ``obsm[use_rep]`` or a
        neighbour graph in ``obsp[graph_key]``.
    keys
        One or more ``obs`` columns to score, e.g. gene-set scores.
    groupby
        ``obs`` column defining the groups.
    rebuild
        ``True`` builds a fresh neighbour graph on each group's cells from ``use_rep``. ``False`` slices the
        existing graph to the group, which is safe only when groups occupy separate neighbourhoods.
    use_rep, n_neighbors
        Embedding and neighbour count for the rebuilt graphs; use the settings of the original graph.
    graph_key
        ``obsp`` key of the graph to slice when ``rebuild=False``.
    min_cells
        Groups with fewer cells are skipped.
    clip_negative
        See :func:`morans_i`.

    Returns
    -------
    Long table with columns ``key``, ``group``, ``n_cells``, ``value``, ``frac_isolated`` and
    ``edge_weight_retained`` (``nan`` for rebuilt graphs).

    Notes
    -----
    **Why rebuild.** Slicing a graph by batch keeps only the edges inside the batch. In a well-mixed
    embedding most edges cross batches, so slicing leaves cells without neighbours and Moran's I degenerates,
    even above 1. Slicing by cell type is usually safe, because cell types occupy their own neighbourhoods;
    check ``frac_isolated`` (should be 0) and ``edge_weight_retained`` before trusting a sliced value.

    **Reading.** Each value is Moran's I on that group alone, with that group's own mean and variance, so a
    score that only separates groups — a pure batch offset — has no within-group structure to show. A value
    close to the whole-dataset value in every group means the structure is present within each of them; a
    value that collapses in some groups means it is carried by differences between groups. Values within a
    group are read against the same floor as any Moran's I, and small groups give noisier values.
    """
    import scanpy as sc

    keys = [keys] if isinstance(keys, str) else list(keys)
    labels = adata.obs[groupby].astype(str).to_numpy()
    rows = []
    for group in pd.unique(labels):
        mask = labels == group
        if mask.sum() < min_cells:
            continue
        sub = adata[mask].copy()
        retained = float("nan")
        if rebuild:
            sc.pp.neighbors(sub, n_neighbors=n_neighbors, use_rep=use_rep, key_added="_by_group")
            key = "_by_group_connectivities"
        else:
            key = graph_key
            total = float(cast(Any, adata.obsp[graph_key])[mask].sum())
            retained = float(cast(Any, sub.obsp[graph_key]).sum() / total) if total else float("nan")
        coverage = graph_coverage(sub, key)
        for value_key in keys:
            rows.append(
                {
                    "key": value_key,
                    "group": group,
                    "n_cells": int(mask.sum()),
                    "value": morans_i(sub, value_key, graph_key=key, clip_negative=clip_negative),
                    "frac_isolated": coverage["frac_isolated"],
                    "edge_weight_retained": retained,
                }
            )
    return pd.DataFrame(rows)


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


#: Statistics available to :func:`~metricscape.metrics.pooled_association`, with the value each takes when
#: the score carries no information about the covariate.
ASSOCIATION_STATISTICS: dict[str, float] = {"nmi": 0.0, "auc": 0.5, "r2": 0.0}


def _entropy(labels: np.ndarray) -> float:
    counts = np.unique(labels, return_counts=True)[1]
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def _mutual_information(score: np.ndarray, labels: np.ndarray, n_bins: int) -> float:
    """Mutual information between a quantile-binned score and labels, in nats."""
    bins = min(n_bins, np.unique(score).size)
    if bins < 2:
        return 0.0
    edges = np.quantile(score, np.linspace(0, 1, bins + 1))
    binned = np.digitize(score, edges[1:-1])
    table = pd.crosstab(binned, labels).to_numpy(dtype=float)
    joint = table / table.sum()
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / (px @ py)[nz])).sum())


def nmi(
    score: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
    n_permutations: int = 20,
    seed: int | np.random.Generator | None = None,
) -> float:
    """Permutation-corrected normalised mutual information between a continuous score and labels.

    Parameters
    ----------
    score
        One value per cell.
    labels
        One categorical label per cell, e.g. batch, donor or cell type.
    n_bins
        Quantile bins for the mutual-information estimate. The estimate depends on this, so fix it and
        report it; use fewer bins for near-zero-inflated scores.
    n_permutations
        Permutations of the labels for the null.
    seed
        Random seed or generator for the permutations.

    Returns
    -------
    Corrected NMI in ``[0, 1]``.

    Notes
    -----
    **Definition.** The score is cut into ``n_bins`` quantile bins and the mutual information ``MI`` between
    bins and labels is estimated from their contingency table. Finite-sample ``MI`` is positive even for
    unrelated variables, so the mean ``MI`` over label permutations is subtracted, and the result is divided
    by the entropy of the labels: ``max(0, MI - MI_null) / H(labels)``.

    **Range and null.** 0 means the score carries no more information about the labels than chance; it is
    the expected value for an unrelated score by construction, so it needs no separate baseline to be read.
    1 would mean the binned score determines the label completely. Because ``MI`` cannot exceed
    ``log(n_bins)``, many labels with few bins cap the reachable maximum below 1; values are comparable only
    at a fixed ``n_bins`` and similar label entropy.

    **High values.** The score tells more about the labels. Whether that is desirable depends on what the
    labels stand for (:doc:`/metrics`).

    **Sensitivity.** Any difference in the score's distribution between labels counts — location, spread or
    shape — unlike :func:`auc` and :func:`r2`, which see location only.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> rng = np.random.default_rng(0)
    >>> labels = rng.choice(["a", "b"], 600)
    >>> wider = rng.normal(size=600) * np.where(labels == "a", 3.0, 0.5)  # same mean, different spread
    >>> bool(ms.metrics.nmi(wider, labels, seed=0) > 0.1), bool(ms.metrics.r2(wider, labels) < 0.02)
    (True, True)
    """
    rng = as_rng(seed)
    h_labels = _entropy(labels)
    if h_labels <= 0:
        return 0.0
    observed = _mutual_information(score, labels, n_bins)
    null = np.mean([_mutual_information(score, rng.permutation(labels), n_bins) for _ in range(n_permutations)])
    return float(max(0.0, observed - null) / h_labels)


def auc(score: np.ndarray, labels: np.ndarray) -> float:
    """Macro one-vs-rest ROC AUC of a score for each label, folded to be direction-free.

    Parameters
    ----------
    score
        One value per cell.
    labels
        One categorical label per cell.

    Returns
    -------
    AUC in ``[0.5, 1]``, or ``nan`` with fewer than two labels.

    Notes
    -----
    **Definition.** For each label, the Mann-Whitney AUC of the score for that label against all other
    cells: the probability that a random cell of the label scores higher than a random cell outside it. Each
    AUC is folded to ``max(AUC, 1 - AUC)`` and the per-label values are averaged with equal weight.

    **Range and null.** 0.5 means the score does not separate any label from the rest; 1 means every label
    is perfectly separable by a threshold on the score.

    **High values.** The labels are more separable by the score. The folding discards *which* way a label is
    shifted, so the value is strength of separation only.

    **Sensitivity.** Rank-based and therefore robust to outliers and monotone transforms, but it sees only
    location (rank) shifts: a label whose score has the same median but a different spread scores near 0.5.
    The macro average gives rare labels the same weight as common ones.
    """
    from scipy.stats import rankdata

    ranks = rankdata(score)
    aucs = []
    for level in np.unique(labels):
        inside = labels == level
        n_in, n_out = int(inside.sum()), int((~inside).sum())
        if n_in == 0 or n_out == 0:
            continue
        value = (ranks[inside].sum() - n_in * (n_in + 1) / 2) / (n_in * n_out)
        aucs.append(max(value, 1 - value))
    return float(np.mean(aucs)) if aucs else float("nan")


def r2(score: np.ndarray, labels: np.ndarray) -> float:
    """Fraction of score variance explained by label means (one-way ANOVA eta squared).

    Parameters
    ----------
    score
        One value per cell.
    labels
        One categorical label per cell.

    Returns
    -------
    Variance explained in ``[0, 1]``.

    Notes
    -----
    **Definition.** Between-label sum of squares of the score over its total sum of squares.

    **Range and null.** 0 means all labels have the same mean score; 1 means the score is constant within
    each label. It is not permutation-corrected: with ``k`` labels and ``n`` cells an unrelated score has an
    expected value of about ``(k - 1) / (n - 1)``, which matters for many small labels.

    **High values.** The label means differ more relative to the spread within labels.

    **Sensitivity.** Location only, and on the raw scale, so it is sensitive to outliers and blind to labels
    that differ in spread or shape.
    """
    total = float(((score - score.mean()) ** 2).sum())
    if total == 0:
        return 0.0
    between = sum(
        (labels == level).sum() * (score[labels == level].mean() - score.mean()) ** 2 for level in np.unique(labels)
    )
    return float(between / total)


def pooled_association(
    score: np.ndarray,
    labels: np.ndarray,
    partition: np.ndarray | None = None,
    statistics: Sequence[str] = tuple(ASSOCIATION_STATISTICS),
    n_bins: int = 10,
    n_permutations: int = 20,
    min_cells: int = 20,
    seed: int | np.random.Generator | None = None,
) -> tuple[dict[str, float], float, int]:
    """Association statistics computed within each partition level and pooled weighted by cell count.

    Parameters
    ----------
    score
        One value per cell.
    labels
        One covariate label per cell.
    partition
        One partition label per cell, typically a cell-type annotation held fixed across all compared
        conditions. ``None`` pools all cells.
    statistics
        Which of :data:`ASSOCIATION_STATISTICS` to compute.
    n_bins, n_permutations
        Passed to :func:`nmi`.
    min_cells
        Partition levels with fewer usable cells than this, or a single label, are skipped.
    seed
        Random seed or generator for the permutation null.

    Returns
    -------
    The pooled value per statistic (``nan`` when no level is usable), the number of cells used, and the
    number of partition levels used.

    Notes
    -----
    Partitioning removes the composition confound between covariate and cell type; see :doc:`/metrics` for
    when to use it and how to choose the partition.

    **Reading the pooled value.** It is the cell-weighted mean of per-level values, so it is dominated by the
    largest levels and on the same scale and null as the underlying statistic (see
    :data:`ASSOCIATION_STATISTICS`). Levels with a single label or fewer than ``min_cells`` cells contribute
    nothing; check the returned number of levels and cells before comparing pooled values.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> rng = np.random.default_rng(0)
    >>> labels = rng.choice(["b1", "b2"], 400)
    >>> score = rng.normal(size=400) + (labels == "b2") * 3.0
    >>> values, n_cells, n_parts = ms.metrics.pooled_association(score, labels, statistics=["r2"])
    >>> bool(values["r2"] > 0.5), n_cells, n_parts
    (True, 400.0, 1)
    """
    unknown = set(statistics) - set(ASSOCIATION_STATISTICS)
    if unknown:
        raise ValueError(f"Unknown statistics {sorted(unknown)}; available: {list(ASSOCIATION_STATISTICS)}")
    rng = as_rng(seed)
    funcs: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
        "nmi": lambda sc, lb: nmi(sc, lb, n_bins, n_permutations, rng),
        "auc": auc,
        "r2": r2,
    }
    labels = np.asarray(labels)
    finite = np.isfinite(score)
    if partition is None:
        groups = [finite]
    else:
        partition = np.asarray(partition)
        groups = [finite & (partition == level) for level in pd.unique(partition)]
    usable = [g for g in groups if g.sum() >= min_cells and np.unique(labels[g]).size > 1]
    weights = np.array([g.sum() for g in usable], dtype=float)

    out: dict[str, float] = {}
    for stat in statistics:
        if not usable:
            out[stat] = float("nan")
        else:
            values = np.array([funcs[stat](score[g], labels[g]) for g in usable], dtype=float)
            out[stat] = float(np.average(values, weights=weights))
    return out, float(weights.sum()), len(usable)
