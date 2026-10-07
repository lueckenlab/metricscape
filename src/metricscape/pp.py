"""Annotating score tables with method and metric semantics, and describing datasets."""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from os import PathLike
from typing import Literal, cast

import numpy as np
import pandas as pd
from anndata import AnnData

from .controls import CONTROL_TYPES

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
            "sbee",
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


#: ``adata.obs`` columns (CELLxGENE schema) counted by :func:`~metricscape.pp.dataset_features` when present.
DEFAULT_COUNT_KEYS: tuple[str, ...] = ("donor_id", "sample_id", "tissue", "assay", "disease")

#: Categorical ``adata.obs`` columns reported by value when present.
DEFAULT_VALUE_KEYS: tuple[str, ...] = ("organism",)


def _count_name(key: str) -> str:
    """Feature name for the number of unique values of an obs column, e.g. ``donor_id`` -> ``n_donors``."""
    name = key.removesuffix("_id")
    return f"n_{name}" if name.endswith("s") else f"n_{name}s"


def _variance_explained(emb: np.ndarray, labels) -> float:
    """Fraction of the total variance of ``emb`` explained by ``labels`` (between-group sum of squares)."""
    emb = np.asarray(emb, dtype=float)
    centred = emb - emb.mean(axis=0)
    total = (centred**2).sum()
    if total == 0:
        return 0.0
    codes, _ = pd.factorize(np.asarray(labels))
    counts = np.bincount(codes)
    group_sums = np.zeros((len(counts), emb.shape[1]))
    np.add.at(group_sums, codes, centred)
    between = ((group_sums**2).sum(axis=1) / counts).sum()
    return float(between / total)


def _sparsity(X) -> float | None:
    """Fraction of zero entries, without loading backed matrices; ``None`` if unknown."""
    n = X.shape[0] * X.shape[1]
    if n == 0:
        return None
    if hasattr(X, "nnz"):  # in-memory sparse
        nnz = X.nnz
    elif hasattr(X, "group"):  # backed sparse (anndata)
        nnz = X.group["data"].shape[0]
    elif isinstance(X, np.ndarray):
        nnz = np.count_nonzero(X)
    else:  # backed dense: would require reading the matrix
        return None
    return float(1 - nnz / n)


def dataset_features(
    adata: AnnData,
    batch_key: str = "batch",
    label_key: str = "cell_type",
    nesting_keys: Iterable[str] = (),
    count_keys: Iterable[str] | None = None,
    value_keys: Iterable[str] | None = None,
    expression: bool = False,
    use_rep: str = "X_pca",
) -> dict[str, float | int | str]:
    """Compute the properties of a dataset that metrics are sensitive to.

    All features are computed from the data: annotation-based features need only ``adata.obs``
    and the shape (so they work on backed AnnData opened with ``backed="r"``), expression-based
    features additionally use ``adata.X`` and an embedding. Properties that cannot be derived from
    the data (e.g. annotation quality) can be added from a TSV file, see
    :func:`~metricscape.io.read_dataset_features` and :func:`~metricscape.pp.merge_dataset_features`.

    Parameters
    ----------
    adata
        Annotated data matrix (in memory or backed).
    batch_key, label_key
        Batch and cell-type columns in ``adata.obs``.
    nesting_keys
        Further ``adata.obs`` columns (e.g. ``dataset``, ``donor_id``) tested for batches nested in them.
    count_keys
        ``adata.obs`` columns whose number of unique values is reported (``donor_id`` ->
        ``n_donors``, ``tissue`` -> ``n_tissues``); missing columns are skipped (default: :data:`~metricscape.pp.DEFAULT_COUNT_KEYS`).
    value_keys
        Categorical ``adata.obs`` columns reported by value (``;``-joined if several); missing
        columns are skipped (default: :data:`~metricscape.pp.DEFAULT_VALUE_KEYS`).
    expression
        Also compute expression-based features: ``sparsity`` of ``adata.X`` and the fraction of
        variance in ``adata.obsm[use_rep]`` explained by batch and by cell type (a measure of batch
        effect strength relative to biology). If ``use_rep`` is missing it is computed in place with
        :func:`scanpy.pp.pca`, which requires the data in memory.
    use_rep
        Embedding for the variance-explained features.

    Returns
    -------
    Mapping feature name -> value:

    - size: ``n_cells``, ``n_genes``, ``n_batches``, ``n_cell_types``;
    - imbalance: ``batch_imbalance_gini`` / ``_cv`` (batch sizes) and ``cell_type_imbalance_gini``;
    - granularity proxy: ``cells_per_cell_type``;
    - batch-label structure: ``cell_type_overlap`` (mean fraction of cell types per batch),
      ``n_batch_specific_cell_types``, ``n_isolated_labels`` (scIB) and
      ``batch_cell_type_association`` (Cramér's V; 1 = batch and cell type fully confounded);
    - per nesting key: the :func:`~metricscape.pp.nesting` relation and ``nested_in_<key>``;
    - per count key: the number of unique values (e.g. ``n_donors``, ``n_tissues``); per value key:
      the value(s) (e.g. ``organism``);
    - with ``expression``: ``sparsity``, ``batch_variance_explained``, ``cell_type_variance_explained``.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms

    A dataset annotated like CELLxGENE, with batches nested in donors:

    >>> adata = ms.sim.simulate_dataset(
    ...     n_cells=1000, n_batches=4, batch_imbalance=0.5, n_groups=2, cell_type_overlap=0.6
    ... )
    >>> adata.obs["donor_id"] = adata.obs["batch_group"]  # batches nested in donors
    >>> adata.obs["tissue"] = "lung"
    >>> adata.obs["organism"] = "Homo sapiens"
    >>> feats = ms.pp.dataset_features(adata, nesting_keys=["donor_id"])
    >>> pd.Series(feats)
    n_cells                                1000
    n_genes                                  10
    n_batches                                 4
    n_cell_types                              5
    batch_imbalance_gini                  0.501
    batch_imbalance_cv                 1.021376
    cell_type_imbalance_gini             0.3112
    cells_per_cell_type                   200.0
    cell_type_overlap                       0.6
    n_batch_specific_cell_types               0
    n_isolated_labels                         3
    batch_cell_type_association        0.466899
    nesting_donor_id                        1:n
    nested_in_donor_id                        1
    n_donors                                  2
    n_tissues                                 1
    organism                       Homo sapiens
    dtype: object

    Expression-based features compute a PCA (with :func:`scanpy.pp.pca`) if ``X_pca`` is missing:

    >>> feats = ms.pp.dataset_features(adata, expression=True)
    >>> {k: round(feats[k], 2) for k in ["sparsity", "batch_variance_explained", "cell_type_variance_explained"]}
    {'sparsity': 0.0, 'batch_variance_explained': 0.15, 'cell_type_variance_explained': 0.92}
    """
    from scipy.stats.contingency import association

    obs = _obs(adata)
    batch_counts = obs[batch_key].value_counts()
    label_counts = obs[label_key].value_counts()
    batches_per_label = obs.groupby(label_key, observed=True)[batch_key].nunique()
    labels_per_batch = obs.groupby(batch_key, observed=True)[label_key].nunique()
    n_batches, n_labels = len(batch_counts), len(label_counts)
    table = pd.crosstab(obs[batch_key], obs[label_key]).to_numpy()
    feats: dict[str, float | int | str] = {
        "n_cells": adata.n_obs,
        "n_genes": adata.n_vars,
        "n_batches": n_batches,
        "n_cell_types": n_labels,
        "batch_imbalance_gini": gini(batch_counts),
        "batch_imbalance_cv": coefficient_of_variation(batch_counts),
        "cell_type_imbalance_gini": gini(label_counts),
        "cells_per_cell_type": adata.n_obs / n_labels,
        "cell_type_overlap": float((labels_per_batch / n_labels).mean()),
        "n_batch_specific_cell_types": int((batches_per_label == 1).sum()),
        "n_isolated_labels": len(isolated_labels(adata, batch_key, label_key)),
        "batch_cell_type_association": float(association(table, method="cramer")) if min(table.shape) > 1 else 0.0,
    }
    for key in nesting_keys:
        rel = nesting(adata, key, batch_key)
        feats[f"nesting_{key}"] = rel
        feats[f"nested_in_{key}"] = int(rel == "1:n")
    for key in DEFAULT_COUNT_KEYS if count_keys is None else count_keys:
        if key in obs:
            feats[_count_name(key)] = int(obs[key].nunique())
    for key in DEFAULT_VALUE_KEYS if value_keys is None else value_keys:
        if key in obs:
            feats[key] = ";".join(sorted(map(str, obs[key].unique())))
    if expression:
        from .controls import _ensure_pca

        sparsity = _sparsity(adata.X)
        if sparsity is not None:
            feats["sparsity"] = sparsity
        if adata.isbacked and use_rep not in adata.obsm:
            raise ValueError(
                f"Embedding {use_rep!r} is missing and PCA cannot be computed on backed data; load the data into "
                "memory or pass the file path to metricscape.pp.dataset_feature_table, which does so when needed."
            )
        emb = _ensure_pca(adata, use_rep, None, 50)
        feats["batch_variance_explained"] = _variance_explained(emb, obs[batch_key])
        feats["cell_type_variance_explained"] = _variance_explained(emb, obs[label_key])
    return feats


def dataset_feature_table(datasets: Mapping[str, AnnData | str | PathLike], **kwargs) -> pd.DataFrame:
    """:func:`~metricscape.pp.dataset_features` for several datasets.

    Parameters
    ----------
    datasets
        Mapping dataset id -> annotated data matrix or path to an ``.h5ad`` file. Files are opened
        backed (``backed="r"``), so the expression matrix is not loaded for annotation-based
        features; with ``expression=True`` a file is only loaded into memory if it lacks the
        embedding (``use_rep``) needed for the variance-explained features.
    kwargs
        Passed to :func:`~metricscape.pp.dataset_features`.

    Returns
    -------
    One row per dataset with a ``dataset_id`` column, ready to use as ``MetricExplorer`` metadata or
    to export with :func:`~metricscape.io.write_dataset_features` for curation.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import metricscape as ms
    >>> datasets = {
    ...     f"imbalance_{x}": ms.sim.simulate_dataset(n_cells=500, batch_imbalance=x, seed=i)
    ...     for i, x in enumerate((0.0, 0.6))
    ... }

    ``.h5ad`` paths are opened backed, so only ``obs`` is read for annotation-based features:

    >>> path = pathlib.Path(tempfile.mkdtemp()) / "imbalance_0.6.h5ad"
    >>> datasets["imbalance_0.6"].write_h5ad(path)
    >>> table = ms.pp.dataset_feature_table({"imbalance_0.0": datasets["imbalance_0.0"], "imbalance_0.6": path})
    >>> table[["dataset_id", "n_batches", "batch_imbalance_gini", "batch_cell_type_association"]].round(2)
          dataset_id  n_batches  batch_imbalance_gini  batch_cell_type_association
    0  imbalance_0.0          4                   0.0                         0.06
    1  imbalance_0.6          4                   0.6                         0.05
    """
    import anndata as ad

    rows = []
    for dataset_id, data in datasets.items():
        if isinstance(data, AnnData):
            adata = data
        else:
            adata = ad.read_h5ad(data, backed="r")
            if kwargs.get("expression") and kwargs.get("use_rep", "X_pca") not in adata.obsm:
                adata.file.close()
                adata = ad.read_h5ad(data)
        try:
            rows.append({"dataset_id": dataset_id, **dataset_features(adata, **kwargs)})
        finally:
            if adata is not data and adata.isbacked:
                adata.file.close()
    return pd.DataFrame(rows)


def compare_dataset_features(computed: pd.DataFrame, provided: pd.DataFrame, rtol: float = 0.01) -> pd.DataFrame:
    """Find dataset features whose provided value disagrees with the value computed from data.

    Parameters
    ----------
    computed, provided
        Feature tables with a ``dataset_id`` column (e.g. from
        :func:`~metricscape.pp.dataset_feature_table` and :func:`~metricscape.io.read_dataset_features`).
    rtol
        Relative tolerance for numeric features.

    Returns
    -------
    Table with ``dataset_id``, ``feature``, ``computed`` and ``provided`` for every disagreement
    in datasets and features present in both tables (missing provided values are not conflicts).

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> datasets = {
    ...     f"imbalance_{x}": ms.sim.simulate_dataset(n_cells=500, batch_imbalance=x, seed=i)
    ...     for i, x in enumerate((0.0, 0.6))
    ... }
    >>> computed = ms.pp.dataset_feature_table(datasets)
    >>> provided = pd.DataFrame(
    ...     {
    ...         "dataset_id": ["imbalance_0.0", "imbalance_0.6"],
    ...         "n_batches": [4, 5],  # a curation error for imbalance_0.6
    ...         "annotation_quality": [3, 1],  # cannot be computed from the data
    ...     }
    ... )
    >>> ms.pp.compare_dataset_features(computed, provided)
          dataset_id    feature  computed  provided
    0  imbalance_0.6  n_batches         4         5
    """
    shared = [c for c in provided.columns if c in computed.columns and c != "dataset_id"]
    both = computed.merge(provided, on="dataset_id", suffixes=("_computed", "_provided"))
    rows = []
    for feat in shared:
        c, p = both[f"{feat}_computed"], both[f"{feat}_provided"]
        numeric = pd.api.types.is_numeric_dtype(c) and pd.api.types.is_numeric_dtype(p)
        if numeric:
            differs = ~np.isclose(c.astype(float), p.astype(float), rtol=rtol, equal_nan=True)
        else:
            differs = c.astype(str) != p.astype(str)
        differs &= p.notna().to_numpy()
        for i in np.flatnonzero(differs):
            rows.append(
                {
                    "dataset_id": both["dataset_id"].iloc[i],
                    "feature": feat,
                    "computed": c.iloc[i],
                    "provided": p.iloc[i],
                }
            )
    return pd.DataFrame(rows, columns=["dataset_id", "feature", "computed", "provided"])


def merge_dataset_features(
    computed: pd.DataFrame,
    provided: pd.DataFrame,
    prefer: Literal["provided", "computed"] = "provided",
    rtol: float = 0.01,
) -> pd.DataFrame:
    """Combine computed dataset features with user-provided ones (e.g. from a TSV file).

    Features only one table has are taken from it; for features in both, ``prefer`` decides and
    disagreements (see :func:`~metricscape.pp.compare_dataset_features`) raise a warning.

    Parameters
    ----------
    computed
        Features computed from data (:func:`~metricscape.pp.dataset_feature_table`).
    provided
        User-provided features (:func:`~metricscape.io.read_dataset_features`).
    prefer
        Which table wins when both have a (non-missing) value.
    rtol
        Relative tolerance for reporting numeric disagreements.

    Returns
    -------
    One row per dataset in either table. ``df.attrs["feature_source"]`` maps each feature to
    ``"computed"``, ``"provided"`` or ``"both"``.

    Examples
    --------
    >>> import warnings
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> datasets = {
    ...     f"imbalance_{x}": ms.sim.simulate_dataset(n_cells=500, batch_imbalance=x, seed=i)
    ...     for i, x in enumerate((0.0, 0.6))
    ... }
    >>> computed = ms.pp.dataset_feature_table(datasets)
    >>> provided = pd.DataFrame(
    ...     {
    ...         "dataset_id": ["imbalance_0.0", "imbalance_0.6"],
    ...         "n_batches": [4, 5],  # a curation error for imbalance_0.6
    ...         "annotation_quality": [3, 1],  # cannot be computed from the data
    ...     }
    ... )

    Provided values win by default; the disagreement on ``n_batches`` raises a warning:

    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     merged = ms.pp.merge_dataset_features(computed, provided)
    >>> print(str(caught[0].message).splitlines()[0])
    1 provided dataset feature value(s) disagree with the data; using the provided values. Inspect with metricscape.pp.compare_dataset_features:
    >>> merged[["dataset_id", "n_batches", "batch_imbalance_gini", "annotation_quality"]].round(2)
          dataset_id  n_batches  batch_imbalance_gini  annotation_quality
    0  imbalance_0.0          4                   0.0                   3
    1  imbalance_0.6          5                   0.6                   1
    >>> {k: merged.attrs["feature_source"][k] for k in ["n_batches", "batch_imbalance_gini", "annotation_quality"]}
    {'n_batches': 'both', 'batch_imbalance_gini': 'computed', 'annotation_quality': 'provided'}
    """
    conflicts = compare_dataset_features(computed, provided, rtol)
    if not conflicts.empty:
        warnings.warn(
            f"{len(conflicts)} provided dataset feature value(s) disagree with the data; using the {prefer} "
            f"values. Inspect with metricscape.pp.compare_dataset_features:\n{conflicts.to_string(index=False)}",
            stacklevel=2,
        )
    first, second = (provided, computed) if prefer == "provided" else (computed, provided)
    out = first.set_index("dataset_id").combine_first(second.set_index("dataset_id")).reset_index()
    order = ["dataset_id", *[c for c in computed.columns if c != "dataset_id"]]
    order += [c for c in provided.columns if c not in order]
    out = out[order]
    out.attrs["feature_source"] = {
        c: "both" if c in computed and c in provided else ("computed" if c in computed else "provided")
        for c in order[1:]
    }
    return out
