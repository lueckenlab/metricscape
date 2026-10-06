"""Annotating score tables with method and metric semantics, and describing datasets."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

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
        Long score table annotated with :func:`annotate_controls`.
    control_types
        Control roles spanning the range.

    Returns
    -------
    A copy with scaled ``metric_value`` and the original in ``metric_value_raw``. Groups whose
    controls are missing or constant become NaN.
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


def gini(values) -> float:
    """Gini coefficient of non-negative values (0 = equal, ``(n - 1) / n`` = maximally unequal).

    Unlike the coefficient of variation, it is bounded and based on all pairwise differences,
    so a single very large batch does not dominate it.
    """
    x = np.sort(np.asarray(values, dtype=float))
    if (x < 0).any():
        raise ValueError("All values must be non-negative.")
    n, total = len(x), x.sum()
    if n == 0 or total == 0:
        return 0.0
    return float(2 * np.sum(np.arange(1, n + 1) * x) / (n * total) - (n + 1) / n)


def coefficient_of_variation(values) -> float:
    """Standard deviation over mean (population standard deviation)."""
    x = np.asarray(values, dtype=float)
    return float(x.std() / x.mean()) if x.mean() else 0.0


def nesting(obs: pd.DataFrame, outer: str, inner: str) -> str:
    """Relationship between two annotation columns.

    Returns
    -------
    ``"1:n"`` if every ``inner`` value belongs to exactly one ``outer`` value and some
    ``outer`` value has several (``inner`` is nested in ``outer``, e.g. batches in datasets),
    ``"n:1"`` for the reverse, ``"1:1"`` or ``"n:m"`` (crossed) otherwise.
    """
    pairs = obs[[outer, inner]].drop_duplicates()
    inner_per_outer = pairs.groupby(outer, observed=True)[inner].nunique()
    outer_per_inner = pairs.groupby(inner, observed=True)[outer].nunique()
    if (outer_per_inner == 1).all():
        return "1:n" if (inner_per_outer > 1).any() else "1:1"
    if (inner_per_outer == 1).all():
        return "n:1"
    return "n:m"


def isolated_labels(obs: pd.DataFrame, batch_key: str, label_key: str, threshold: int | None = None) -> list:
    """Labels present in the fewest batches, as used by scIB's isolated-label metrics.

    Parameters
    ----------
    threshold
        Maximum number of batches for a label to count as isolated (default: the minimum over
        labels; no label is isolated if every label occurs in every batch).
    """
    per_label = obs.groupby(label_key, observed=True)[batch_key].nunique()
    n_batches = obs[batch_key].nunique()
    threshold = per_label.min() if threshold is None else threshold
    if threshold >= n_batches:
        return []
    return sorted(per_label.index[per_label <= threshold])


def dataset_features(
    obs: pd.DataFrame,
    batch_key: str = "batch",
    label_key: str = "cell_type",
    nesting_keys: Iterable[str] = (),
    n_genes: int | None = None,
) -> dict[str, float | int | str]:
    """Describe a dataset by the properties that metrics are sensitive to.

    Parameters
    ----------
    obs
        Per-cell annotations.
    batch_key, label_key
        Batch and cell-type columns.
    nesting_keys
        Further columns (e.g. ``dataset``, ``donor_id``) tested for batches nested in them.
    n_genes
        Number of genes, if known.

    Returns
    -------
    Mapping with dataset size, batch/cell-type counts, batch and cell-type imbalance (Gini and
    CV), cells per cell type (a granularity proxy), cell-type overlap between batches, scIB
    isolated labels and, per nesting key, the :func:`nesting` relation and ``nested_in_<key>``.
    """
    batch_counts = obs[batch_key].value_counts()
    label_counts = obs[label_key].value_counts()
    batches_per_label = obs.groupby(label_key, observed=True)[batch_key].nunique()
    labels_per_batch = obs.groupby(batch_key, observed=True)[label_key].nunique()
    n_batches, n_labels = len(batch_counts), len(label_counts)
    feats: dict[str, float | int | str] = {
        "n_cells": len(obs),
        "n_batches": n_batches,
        "n_cell_types": n_labels,
        "batch_imbalance_gini": gini(batch_counts),
        "batch_imbalance_cv": coefficient_of_variation(batch_counts),
        "cell_type_imbalance_gini": gini(label_counts),
        "cells_per_cell_type": len(obs) / n_labels,
        "cell_type_overlap": float((labels_per_batch / n_labels).mean()),
        "n_batch_specific_cell_types": int((batches_per_label == 1).sum()),
        "n_isolated_labels": len(isolated_labels(obs, batch_key, label_key)),
    }
    if n_genes is not None:
        feats["n_genes"] = n_genes
    for key in nesting_keys:
        rel = nesting(obs, key, batch_key)
        feats[f"nesting_{key}"] = rel
        feats[f"nested_in_{key}"] = int(rel == "1:n")
    return feats


def dataset_feature_table(datasets: Mapping[str, pd.DataFrame], **kwargs) -> pd.DataFrame:
    """:func:`dataset_features` for several datasets.

    Parameters
    ----------
    datasets
        Mapping dataset id -> ``obs``.
    kwargs
        Passed to :func:`dataset_features`.

    Returns
    -------
    One row per dataset with a ``dataset_id`` column, ready to use as ``MetricExplorer`` metadata.
    """
    rows = [{"dataset_id": k, **dataset_features(obs, **kwargs)} for k, obs in datasets.items()]
    return pd.DataFrame(rows)
