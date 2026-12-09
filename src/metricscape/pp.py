"""Annotating score tables with method and metric semantics, describing datasets, and per-modality embeddings."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import cast

import numpy as np
import pandas as pd
from anndata import AnnData

from .controls import CONTROL_TYPES, pca

#: Default roles of control methods in the batch-integration benchmark.
DEFAULT_CONTROLS: dict[str, str] = dict(CONTROL_TYPES)

#: Default metric groups of the batch-integration benchmark.
DEFAULT_METRIC_TYPES: dict[str, str] = {
    **dict.fromkeys(
        [
            "ari",
            "nmi",
            "clisi",
            "cell_cycle_conservation",
            "asw_label",
            "isolated_label_f1",
            "isolated_label_asw",
            "hvg_overlap",
        ],
        "bio",
    ),
    **dict.fromkeys(
        [
            "pcr",
            "graph_connectivity",
            "ilisi",
            "asw_batch",
            "kbet",
            "kbet_pg",
            "kbet_pg_label",
            "ari_batch",
            "nmi_batch",
            "bras",
            "cilisi",
            "cilisi_means",
            "ksim_mean",
            "ksim_accept_rate",
        ],
        "batch",
    ),
}


def annotate_controls(df: pd.DataFrame, controls: dict[str, str] | None = None) -> pd.DataFrame:
    """Label each method as positive/negative/baseline control or ``non-control``.

    Adds ``control_type`` and a coarse ``control_group`` (``"control method"`` vs
    ``"non-control method"``) so real methods can be analysed separately from controls.

    Parameters
    ----------
    df
        Long score table.
    controls
        Mapping method id -> control role; defaults to :data:`~metricscape.pp.DEFAULT_CONTROLS`.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> df = pd.DataFrame({"method_id": ["scvi", "embed_cell_types", "shuffle_integration", "no_integration"]})
    >>> ms.pp.annotate_controls(df)
                 method_id control_type       control_group
    0                 scvi  non-control  non-control method
    1     embed_cell_types     positive      control method
    2  shuffle_integration     negative      control method
    3       no_integration     baseline      control method

    Custom roles replace the defaults entirely:

    >>> ms.pp.annotate_controls(df, {"scvi": "positive"})["control_type"].tolist()
    ['positive', 'non-control', 'non-control', 'non-control']
    """
    controls = DEFAULT_CONTROLS if controls is None else controls
    out = df.copy()
    out["control_type"] = out["method_id"].map(controls).fillna("non-control")
    out["control_group"] = out["control_type"].map(
        lambda x: "non-control method" if x == "non-control" else "control method"
    )
    return out


def annotate_metric_types(
    df: pd.DataFrame, metric_types: dict[str, str] | None = None, default: str = "other"
) -> pd.DataFrame:
    """Add a ``metric_type`` column (e.g. ``bio`` or ``batch``) to a score table.

    Parameters
    ----------
    df
        Long score table.
    metric_types
        Mapping metric id -> type; defaults to :data:`~metricscape.pp.DEFAULT_METRIC_TYPES`.
    default
        Type for unmapped metrics.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> ms.pp.annotate_metric_types(pd.DataFrame({"metric_id": ["ari", "ilisi", "my_metric"]}))
       metric_id metric_type
    0        ari         bio
    1      ilisi       batch
    2  my_metric       other
    """
    metric_types = DEFAULT_METRIC_TYPES if metric_types is None else metric_types
    out = df.copy()
    out["metric_type"] = out["metric_id"].map(metric_types).fillna(default)
    return out


def scale_by_controls(
    df: pd.DataFrame, control_types: Iterable[str] = ("positive", "negative", "baseline")
) -> pd.DataFrame:
    """Rescale scores per dataset and metric to the range spanned by control methods.

    ``0`` and ``1`` are the worst and best control score on that dataset (Zappia et al., 2025),
    removing dataset-level offsets ("this dataset is hard") before comparing datasets. Values
    outside ``[0, 1]`` mean a method beats or underperforms all controls.

    Parameters
    ----------
    df
        Long score table annotated with :func:`~metricscape.pp.annotate_controls`.
    control_types
        Control roles spanning the range.

    Returns
    -------
    A copy with scaled ``metric_value`` and the original in ``metric_value_raw``. Groups whose
    controls are missing or constant become NaN.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> df = ms.pp.annotate_controls(
    ...     pd.DataFrame(
    ...         {
    ...             "dataset_id": ["easy"] * 3 + ["hard"] * 3,
    ...             "method_id": ["embed_cell_types", "shuffle_integration", "scvi"] * 2,
    ...             "metric_id": "ari",
    ...             "metric_value": [0.9, 0.1, 0.7, 0.5, 0.0, 0.4],
    ...         }
    ...     )
    ... )

    ``scvi`` has different raw scores but sits at a similar position between the controls:

    >>> ms.pp.scale_by_controls(df)[["dataset_id", "method_id", "metric_value", "metric_value_raw"]]
      dataset_id            method_id  metric_value  metric_value_raw
    0       easy     embed_cell_types          1.00               0.9
    1       easy  shuffle_integration          0.00               0.1
    2       easy                 scvi          0.75               0.7
    3       hard     embed_cell_types          1.00               0.5
    4       hard  shuffle_integration          0.00               0.0
    5       hard                 scvi          0.80               0.4
    """
    out = df.copy()
    ctrl = out[out["control_type"].isin(list(control_types))]
    bounds = ctrl.groupby(["dataset_id", "metric_id"])["metric_value"].agg(["min", "max"])
    b = out[["dataset_id", "metric_id"]].merge(
        bounds, left_on=["dataset_id", "metric_id"], right_index=True, how="left"
    )
    span = (b["max"] - b["min"]).replace(0, np.nan)
    out["metric_value_raw"] = out["metric_value"]
    out["metric_value"] = (out["metric_value"] - b["min"]) / span
    return out


# --- dataset features ------------------------------------------------------------------------


def _obs(adata: AnnData) -> pd.DataFrame:
    return cast(pd.DataFrame, adata.obs)


def gini(values) -> float:
    """Gini coefficient of non-negative values (0 = equal, ``(n - 1) / n`` = maximally unequal).

    Unlike the coefficient of variation, it is bounded and based on all pairwise differences,
    so a single very large batch does not dominate it.

    Parameters
    ----------
    values
        Non-negative values, e.g. cells per batch.

    Returns
    -------
    The Gini coefficient; 0 for empty or all-zero input.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.pp.gini([100, 100, 100, 100])
    0.0
    >>> round(ms.pp.gini([10, 20, 30, 340]), 3)
    0.625
    >>> round(ms.pp.gini([0, 0, 0, 400]), 3)
    0.75
    """
    x = np.sort(np.asarray(values, dtype=float))
    if (x < 0).any():
        raise ValueError("All values must be non-negative.")
    n, total = len(x), x.sum()
    if n == 0 or total == 0:
        return 0.0
    return float(2 * np.sum(np.arange(1, n + 1) * x) / (n * total) - (n + 1) / n)


def coefficient_of_variation(values) -> float:
    """Standard deviation over mean (population standard deviation).

    Parameters
    ----------
    values
        Values, e.g. cells per batch.

    Returns
    -------
    The coefficient of variation; 0 if the mean is 0.

    Examples
    --------
    >>> import metricscape as ms
    >>> ms.pp.coefficient_of_variation([5, 5, 15, 15])
    0.5
    >>> round(ms.pp.coefficient_of_variation([1, 1, 1, 36]), 3)
    1.554
    """
    x = np.asarray(values, dtype=float)
    return float(x.std() / x.mean()) if x.mean() else 0.0


def nesting(adata: AnnData, outer: str, inner: str) -> str:
    """Relationship between two ``adata.obs`` columns.

    Parameters
    ----------
    adata
        Annotated data matrix.
    outer
        Column of the candidate outer level (e.g. ``dataset``).
    inner
        Column of the candidate inner level (e.g. ``batch``).

    Returns
    -------
    ``"1:n"`` if every ``inner`` value belongs to exactly one ``outer`` value and some
    ``outer`` value has several (``inner`` is nested in ``outer``, e.g. batches in datasets),
    ``"n:1"`` for the reverse, ``"1:1"`` or ``"n:m"`` (crossed) otherwise.

    Examples
    --------
    >>> import anndata as ad
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> adata = ad.AnnData(
    ...     obs=pd.DataFrame(
    ...         {
    ...             "dataset": ["d1", "d1", "d2", "d2"],
    ...             "batch": ["b1", "b2", "b3", "b4"],
    ...             "assay": ["10x", "smart-seq", "10x", "smart-seq"],
    ...         },
    ...         index=["c1", "c2", "c3", "c4"],
    ...     )
    ... )
    >>> ms.pp.nesting(adata, "dataset", "batch")
    '1:n'
    >>> ms.pp.nesting(adata, "dataset", "assay")
    'n:m'
    """
    pairs = _obs(adata)[[outer, inner]].drop_duplicates()
    inner_per_outer = pairs.groupby(outer, observed=True)[inner].nunique()
    outer_per_inner = pairs.groupby(inner, observed=True)[outer].nunique()
    if (outer_per_inner == 1).all():
        return "1:n" if (inner_per_outer > 1).any() else "1:1"
    if (inner_per_outer == 1).all():
        return "n:1"
    return "n:m"


def isolated_labels(
    adata: AnnData, batch_key: str = "batch", label_key: str = "cell_type", threshold: int | None = None
) -> list:
    """Labels present in the fewest batches, as used by scIB's isolated-label metrics.

    Parameters
    ----------
    adata
        Annotated data matrix.
    batch_key, label_key
        Batch and cell-type columns in ``adata.obs``.
    threshold
        Maximum number of batches for a label to count as isolated (default: the minimum over
        labels; no label is isolated if every label occurs in every batch).

    Returns
    -------
    Sorted isolated labels.

    Examples
    --------
    >>> import anndata as ad
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> obs = pd.DataFrame(
    ...     {"batch": ["b1", "b1", "b2", "b2", "b3"], "cell_type": ["T", "B", "T", "NK", "T"]},
    ...     index=[f"c{i}" for i in range(5)],
    ... )
    >>> ms.pp.isolated_labels(ad.AnnData(obs=obs))
    ['B', 'NK']
    """
    obs = _obs(adata)
    per_label = obs.groupby(label_key, observed=True)[batch_key].nunique()
    n_batches = obs[batch_key].nunique()
    threshold = per_label.min() if threshold is None else threshold
    if threshold >= n_batches:
        return []
    return sorted(per_label.index[per_label <= threshold])


def dataset_features(
    adata: AnnData,
    batch_key: str = "batch",
    label_key: str = "cell_type",
    nesting_keys: Iterable[str] = (),
) -> dict[str, float | int | str]:
    """Describe a dataset by the properties that metrics are sensitive to.

    Parameters
    ----------
    adata
        Annotated data matrix.
    batch_key, label_key
        Batch and cell-type columns in ``adata.obs``.
    nesting_keys
        Further ``adata.obs`` columns (e.g. ``dataset``, ``donor_id``) tested for batches nested in them.

    Returns
    -------
    Mapping with dataset size (cells and genes), batch/cell-type counts, batch and cell-type imbalance (Gini and
    CV), cells per cell type (a granularity proxy), cell-type overlap between batches, scIB
    isolated labels and, per nesting key, the :func:`~metricscape.pp.nesting` relation and ``nested_in_<key>``.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> data = ms.sim.simulate_dataset(
    ...     n_cells=1000, n_batches=4, batch_imbalance=0.5, n_groups=2, cell_type_overlap=0.6
    ... )
    >>> feats = ms.pp.dataset_features(data, nesting_keys=["batch_group"])
    >>> pd.Series(feats)
    n_cells                            1000
    n_genes                              10
    n_batches                             4
    n_cell_types                          5
    batch_imbalance_gini              0.501
    batch_imbalance_cv             1.021376
    cell_type_imbalance_gini         0.3112
    cells_per_cell_type               200.0
    cell_type_overlap                   0.6
    n_batch_specific_cell_types           0
    n_isolated_labels                     3
    nesting_batch_group                 1:n
    nested_in_batch_group                 1
    dtype: object
    """
    obs = _obs(adata)
    batch_counts = obs[batch_key].value_counts()
    label_counts = obs[label_key].value_counts()
    batches_per_label = obs.groupby(label_key, observed=True)[batch_key].nunique()
    labels_per_batch = obs.groupby(batch_key, observed=True)[label_key].nunique()
    n_batches, n_labels = len(batch_counts), len(label_counts)
    feats: dict[str, float | int | str] = {
        "n_cells": adata.n_obs,
        "n_genes": adata.n_vars,
        "n_batches": n_batches,
        "n_cell_types": n_labels,
        "batch_imbalance_gini": gini(batch_counts),
        "batch_imbalance_cv": coefficient_of_variation(batch_counts),
        "cell_type_imbalance_gini": gini(label_counts),
        "cells_per_cell_type": len(obs) / n_labels,
        "cell_type_overlap": float((labels_per_batch / n_labels).mean()),
        "n_batch_specific_cell_types": int((batches_per_label == 1).sum()),
        "n_isolated_labels": len(isolated_labels(adata, batch_key, label_key)),
    }
    for key in nesting_keys:
        rel = nesting(adata, key, batch_key)
        feats[f"nesting_{key}"] = rel
        feats[f"nested_in_{key}"] = int(rel == "1:n")
    return feats


def dataset_feature_table(datasets: Mapping[str, AnnData], **kwargs) -> pd.DataFrame:
    """:func:`~metricscape.pp.dataset_features` for several datasets.

    Parameters
    ----------
    datasets
        Mapping dataset id -> annotated data matrix.
    kwargs
        Passed to :func:`~metricscape.pp.dataset_features`.

    Returns
    -------
    One row per dataset with a ``dataset_id`` column, ready to use as ``MetricExplorer`` metadata.

    Examples
    --------
    >>> import metricscape as ms
    >>> datasets = {f"imbalance_{x}": ms.sim.simulate_dataset(n_cells=500, batch_imbalance=x) for x in (0.0, 0.3, 0.6)}
    >>> ms.pp.dataset_feature_table(datasets)[["dataset_id", "n_batches", "batch_imbalance_gini"]].round(2)
          dataset_id  n_batches  batch_imbalance_gini
    0  imbalance_0.0          4                   0.0
    1  imbalance_0.3          4                   0.3
    2  imbalance_0.6          4                   0.6
    """
    rows = [{"dataset_id": k, **dataset_features(adata, **kwargs)} for k, adata in datasets.items()]
    return pd.DataFrame(rows)


# --- multimodal embeddings and subsampling ------------------------------------------------------


def rna_pca(
    adata: AnnData,
    layer: str | None = "counts",
    n_top_genes: int | None = 2000,
    n_comps: int = 50,
    key_added: str = "X_rna_pca",
) -> None:
    """RNA embedding: library-size normalisation (1e4), log1p, highly variable genes and PCA.

    Parameters
    ----------
    adata
        Annotated data matrix; ``obsm[key_added]`` is added in place.
    layer
        Layer with raw counts (``None``: ``adata.X``).
    n_top_genes
        Highly variable genes kept (``None``: all genes).
    n_comps
        Principal components (:func:`~metricscape.controls.pca`).
    key_added
        ``obsm`` key of the embedding.
    """
    import scanpy as sc

    a = AnnData(adata.layers[layer].copy() if layer else adata.X.copy())
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    if n_top_genes is not None and a.n_vars > n_top_genes:
        sc.pp.highly_variable_genes(a, n_top_genes=n_top_genes, subset=True)
    adata.obsm[key_added] = pca(a.X, n_comps=n_comps)


def adt_pca(
    adata: AnnData, protein_key: str = "protein_counts", n_comps: int = 30, key_added: str = "X_adt_pca"
) -> None:
    """Protein (ADT) embedding: centred log-ratio across cells per protein, then PCA.

    The CLR is that of ``muon.prot.pp.clr`` (Seurat flavour, ``axis=0``):
    ``log1p(x / exp(mean(log1p(x))))`` per protein.

    Parameters
    ----------
    adata
        Annotated data matrix; ``obsm[key_added]`` is added in place.
    protein_key
        ``obsm`` key of the protein counts (array or DataFrame).
    n_comps
        Principal components (:func:`~metricscape.controls.pca`).
    key_added
        ``obsm`` key of the embedding.
    """
    p = adata.obsm[protein_key]
    x = np.asarray(p.to_numpy() if isinstance(p, pd.DataFrame) else p, dtype=np.float32)
    x = np.log1p(x / np.exp(np.log1p(x).mean(axis=0, keepdims=True)))
    adata.obsm[key_added] = pca(x, n_comps=n_comps)


def joint_embedding(
    adata: AnnData, reps: Iterable[str], weights: Iterable[float] | None = None, key_added: str = "X_joint"
) -> None:
    """Concatenate per-modality embeddings with a chosen weight per modality.

    Each block is z-scored per dimension, divided by the square root of its dimension (total variance 1
    whatever its width) and multiplied by ``sqrt(weight)``, so a block's share of the joint variance is
    its weight and hence how much it drives Euclidean distances and kNN graphs.

    Parameters
    ----------
    adata
        Annotated data matrix; ``obsm[key_added]`` is added in place and the weights are recorded in
        ``uns["joint_embedding"][key_added]``.
    reps
        ``obsm`` keys of the per-modality embeddings.
    weights
        Relative weight of each block, normalised to sum to 1 (default: equal).
    key_added
        ``obsm`` key of the joint embedding.

    Examples
    --------
    >>> import numpy as np
    >>> from anndata import AnnData
    >>> import metricscape as ms
    >>> rng = np.random.default_rng(0)
    >>> adata = AnnData(np.zeros((100, 1)), obsm={"X_a": rng.normal(size=(100, 10)), "X_b": rng.normal(size=(100, 2))})
    >>> ms.pp.joint_embedding(adata, ["X_a", "X_b"], weights=(0.8, 0.2))
    >>> e = adata.obsm["X_joint"]
    >>> round(e[:, :10].var(axis=0).sum() / e.var(axis=0).sum(), 2)
    np.float64(0.8)
    """
    from sklearn.preprocessing import StandardScaler

    reps = list(reps)
    w = np.ones(len(reps)) if weights is None else np.asarray(list(weights), dtype=float)
    w = w / w.sum()
    blocks = []
    for r, wi in zip(reps, w, strict=True):
        e = StandardScaler().fit_transform(np.asarray(adata.obsm[r]))
        blocks.append(e * np.sqrt(wi) / np.sqrt(e.shape[1]))
    adata.obsm[key_added] = np.hstack(blocks)
    adata.uns.setdefault("joint_embedding", {})[key_added] = {"reps": reps, "weights": w.tolist()}


def stratified_subsample(
    adata: AnnData, n: int, strata: Iterable[str] = ("batch", "cell_type"), min_per_group: int = 1, seed: int = 0
) -> AnnData:
    """Subsample that keeps the dataset's composition.

    Each stratum (default batch x cell type) keeps its share of cells, at least ``min_per_group``.
    Unlike :func:`~metricscape.sim.subsample_batches`, batch proportions are not changed, so it is a
    preprocessing step (e.g. to make a large dataset tractable), not a perturbation.

    Parameters
    ----------
    adata
        Annotated data matrix.
    n
        Approximate number of cells to keep.
    strata
        ``obs`` columns defining the strata.
    min_per_group
        Minimum cells kept per non-empty stratum.
    seed
        Random seed.

    Returns
    -------
    Subsampled copy.
    """
    rng = np.random.default_rng(seed)
    groups = adata.obs.groupby(list(strata), observed=True).indices
    frac = n / adata.n_obs
    keep = [
        rng.choice(idx, min(len(idx), max(min_per_group, int(round(frac * len(idx))))), replace=False)
        for idx in groups.values()
    ]
    return adata[np.sort(np.concatenate(keep))].copy()
