"""Batch composition of the cells a gene-set score is highest in."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ._scoring import SCORE_PREFIX

if TYPE_CHECKING:
    from anndata import AnnData


def top_cluster_composition(
    adata: AnnData,
    cluster_key: str,
    batch_key: str,
    score_keys: Sequence[str] | None = None,
    prefix: str = SCORE_PREFIX,
    n_top: int = 1,
    min_fraction: float = 0.01,
    min_cells: int = 20,
) -> pd.DataFrame:
    """How many batches contribute the clusters in which each gene-set score is highest.

    Parameters
    ----------
    adata
        Annotated data matrix with gene-set scores, clusters and batch labels in ``obs``.
    cluster_key
        ``obs`` column with clusters, e.g. Leiden clusters of the embedding being evaluated.
    batch_key
        ``obs`` column with the batch, study or donor.
    score_keys
        ``obs`` columns to evaluate. Defaults to every column starting with ``prefix``.
    prefix
        ``obs`` key prefix for gene-set scores; stripped from the reported names.
    n_top
        Number of highest-scoring clusters reported per gene set.
    min_fraction
        A batch counts as contributing when it makes up at least this fraction of the cluster's cells.
    min_cells
        Clusters with fewer cells are not ranked.

    Returns
    -------
    One row per gene set and top cluster, with ``gene_set``, ``rank``, ``cluster``, ``mean_score``,
    ``n_cells``, ``n_batches`` (contributing batches), ``effective_n_batches`` and ``n_batches_total`` (in the
    whole dataset).

    Notes
    -----
    This is a direct answer to "do the cells that drive a high Moran's I come from one study?". It needs no
    new compute beyond the clusters and scores the benchmark already has.

    **n_batches** depends on ``min_fraction``. **effective_n_batches** is the exponential of the Shannon
    entropy of the cluster's batch composition: it equals the number of batches when they contribute equally
    and approaches 1 when one batch dominates, without a threshold. Read both against ``n_batches_total`` and
    against what the cell type can be expected to show: a population that genuinely occurs in few studies
    will come from few studies in any embedding.

    Examples
    --------
    >>> import anndata as ad, numpy as np, pandas as pd
    >>> import metricscape as ms
    >>> obs = pd.DataFrame({"cluster": ["a"] * 50 + ["b"] * 50, "batch": ["s1", "s2"] * 25 + ["s1"] * 50})
    >>> adata = ad.AnnData(np.zeros((100, 1)), obs=obs)
    >>> adata.obs["gene_score:mixed"] = np.r_[np.ones(50), np.zeros(50)]
    >>> adata.obs["gene_score:one_study"] = np.r_[np.zeros(50), np.ones(50)]
    >>> out = ms.genesets.top_cluster_composition(adata, "cluster", "batch")
    >>> out.set_index("gene_set")[["cluster", "n_batches"]]
               cluster  n_batches
    gene_set
    mixed            a          2
    one_study        b          1
    """
    if score_keys is None:
        score_keys = [k for k in adata.obs.columns if str(k).startswith(prefix)]
    missing = [k for k in score_keys if k not in adata.obs.columns]
    if missing:
        raise KeyError(f"Score columns not found in adata.obs: {missing}")

    obs = adata.obs
    clusters = obs[cluster_key].astype(str)
    batches = obs[batch_key].astype(str)
    sizes = clusters.value_counts()
    eligible = sizes.index[sizes >= min_cells]
    composition = pd.crosstab(clusters, batches)
    n_total = batches.nunique()

    rows = []
    for key in score_keys:
        means = pd.Series(np.asarray(obs[key], dtype=float), index=obs.index).groupby(clusters).mean()
        means = means.loc[means.index.isin(eligible)].dropna().sort_values(ascending=False)
        for rank, (cluster, mean) in enumerate(means.head(n_top).items(), start=1):
            counts = composition.loc[str(cluster)].to_numpy(dtype=float)
            frac = counts[counts > 0] / counts.sum()
            rows.append(
                {
                    "gene_set": str(key).removeprefix(prefix),
                    "rank": rank,
                    "cluster": cluster,
                    "mean_score": float(mean),
                    "n_cells": int(counts.sum()),
                    "n_batches": int((frac >= min_fraction).sum()),
                    "effective_n_batches": float(np.exp(-(frac * np.log(frac)).sum())),
                    "n_batches_total": int(n_total),
                }
            )
    return pd.DataFrame(rows)
