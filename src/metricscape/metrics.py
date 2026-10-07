"""scIB metrics as ``metric(adata, use_rep)`` callables.

Wraps `scib-metrics <https://scib-metrics.readthedocs.io>`_ (an optional dependency,
``pip install metricscape[scib]``) so its metrics can score any embedding stored in ``adata.obsm``,
e.g. in :func:`~metricscape.sim.evaluate_datasets`. Metric ids follow the OpenProblems batch-integration
task, so :class:`~metricscape.MetricExplorer` annotates them as ``batch`` or ``bio`` metrics.

The k-nearest-neighbour graph is computed once per dataset and embedding and shared by all
kNN-based metrics; k-means clustering is shared by ``ari`` and ``nmi``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, cast

import numpy as np
from anndata import AnnData
from scipy import sparse

#: Metrics provided by :func:`~metricscape.metrics.scib_metrics` (OpenProblems ids).
METRICS: tuple[str, ...] = (
    "ilisi",
    "clisi",
    "kbet",
    "graph_connectivity",
    "asw_batch",
    "asw_label",
    "bras",
    "sbee",
    "isolated_label_asw",
    "pcr",
    "ari",
    "nmi",
)


def _first(result):
    """Score from results that may be returned together with statistics."""
    return result[0] if isinstance(result, tuple) else result


def _embedding(adata: AnnData, use_rep: str) -> np.ndarray:
    X = adata.obsm[use_rep]
    if sparse.issparse(X):
        X = cast(Any, X).toarray()
    return np.asarray(X, dtype=np.float32)


def scib_metrics(
    metrics: Iterable[str] | None = None,
    batch_key: str = "batch",
    label_key: str = "cell_type",
    n_neighbors: int = 90,
    pre_rep: str = "X_pca",
) -> dict[str, Callable[[AnnData, str], float]]:
    """scib-metrics as ``metric(adata, use_rep) -> float`` callables.

    Parameters
    ----------
    metrics
        Metric ids from :data:`~metricscape.metrics.METRICS` (default: all).
    batch_key, label_key
        Batch and cell-type columns in ``adata.obs``.
    n_neighbors
        Neighbours of the kNN graph used by ``ilisi``, ``clisi``, ``kbet``, ``graph_connectivity`` and
        ``sbee`` (capped at the number of cells minus one), computed with pynndescent.
    pre_rep
        Unintegrated embedding for ``pcr`` (PCA comparison before vs after integration); computed
        with :func:`scanpy.pp.pca` if missing.

    Returns
    -------
    Mapping metric id -> ``f(adata, use_rep) -> float``.
    """
    import scib_metrics as sm
    from scib_metrics.nearest_neighbors import pynndescent

    from .controls import _ensure_pca

    cache: dict[tuple, Any] = {}

    def cached(adata: AnnData, use_rep: str, kind: str, compute: Callable[[], Any]):
        key = (id(adata), use_rep, adata.n_obs, kind)
        if key not in cache:
            if len(cache) > 32:
                cache.clear()
            cache[key] = compute()
        return cache[key]

    def knn(adata, use_rep):
        k = min(n_neighbors, adata.n_obs - 1)
        return cached(adata, use_rep, "knn", lambda: pynndescent(_embedding(adata, use_rep), n_neighbors=k))

    def clusters(adata, use_rep):
        return cached(
            adata,
            use_rep,
            "kmeans",
            lambda: sm.nmi_ari_cluster_labels_kmeans(_embedding(adata, use_rep), labels(adata)),
        )

    def batches(adata):
        return adata.obs[batch_key].to_numpy()

    def labels(adata):
        return adata.obs[label_key].to_numpy()

    funcs: dict[str, Callable[[AnnData, str], float]] = {
        "ilisi": lambda a, r: sm.ilisi_knn(knn(a, r), batches(a)),
        "clisi": lambda a, r: sm.clisi_knn(knn(a, r), labels(a)),
        "kbet": lambda a, r: _first(sm.kbet(knn(a, r), batches(a))),
        "graph_connectivity": lambda a, r: sm.graph_connectivity(knn(a, r), labels(a)),
        "asw_batch": lambda a, r: sm.silhouette_batch(_embedding(a, r), labels(a), batches(a)),
        "asw_label": lambda a, r: sm.silhouette_label(_embedding(a, r), labels(a)),
        "bras": lambda a, r: sm.bras(_embedding(a, r), labels(a), batches(a)),
        "sbee": lambda a, r: sm.sbee(knn(a, r), _embedding(a, r), batches(a), labels(a)),
        "isolated_label_asw": lambda a, r: sm.isolated_labels(_embedding(a, r), labels(a), batches(a)),
        "pcr": lambda a, r: sm.pcr_comparison(
            np.asarray(_ensure_pca(a, pre_rep, None, 50)), _embedding(a, r), batches(a), categorical=True
        ),
        "ari": lambda a, r: clusters(a, r)["ari"],
        "nmi": lambda a, r: clusters(a, r)["nmi"],
    }
    names = METRICS if metrics is None else tuple(metrics)
    unknown = set(names) - set(funcs)
    if unknown:
        raise ValueError(f"Unknown metrics: {sorted(unknown)}; choose from {list(METRICS)}")
    return {name: (lambda f: lambda a, r: float(f(a, r)))(funcs[name]) for name in names}
