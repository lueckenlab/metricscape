"""Plotting helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import stats


def response_grid(df: pd.DataFrame, metric: str, covariate: str, methods: list[str] | None = None, ncols: int = 3):
    """Scatter a metric against a covariate with one panel per method.

    Each panel shows a regression line and its R² / p-value.

    Parameters
    ----------
    df
        Long score table containing the covariate.
    metric
        Metric id to show.
    covariate
        Column on the x axis.
    methods
        Methods to show (default: all present).
    ncols
        Panels per row.

    Returns
    -------
    The matplotlib figure.

    Examples
    --------
    .. plot::

        import numpy as np
        import metricscape as ms

        space = ms.sim.SearchSpace({"imbalance": (0, 1)}).sample(20)
        scores = ms.sim.simulate_scores(
            space,
            {
                ("scvi", "ilisi"): lambda s: 0.8 - 0.5 * s["imbalance"],
                ("scvi", "ari"): lambda s: np.full(len(s), 0.7),
                ("embed_cell_types", "ilisi"): lambda s: np.full(len(s), 0.4),
                ("embed_cell_types", "ari"): lambda s: np.full(len(s), 0.9),
                ("shuffle_integration", "ilisi"): lambda s: np.full(len(s), 0.6),
                ("shuffle_integration", "ari"): lambda s: np.full(len(s), 0.1),
            },
            noise=0.02,
        )
        ms.pl.response_grid(scores, "ilisi", "imbalance")
    """
    d = df[df["metric_id"] == metric]
    methods = sorted(d["method_id"].unique()) if methods is None else methods
    nrows = max(1, math.ceil(len(methods) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax, method in zip(axes, methods, strict=False):
        dm = d[d["method_id"] == method].dropna(subset=[covariate, "metric_value"])
        ax.scatter(dm[covariate], dm["metric_value"], alpha=0.7)
        title = method
        if len(dm) >= 3 and dm[covariate].nunique() > 1:
            res = stats.linregress(dm[covariate], dm["metric_value"])
            xs = np.linspace(dm[covariate].min(), dm[covariate].max(), 100)
            ax.plot(xs, res.intercept + res.slope * xs, linewidth=2)
            title += f"\n$R^2$={res.rvalue**2:.2f}, p={res.pvalue:.2g}"
        ax.set(xlabel=covariate, ylabel=metric, title=title)
    for ax in axes[len(methods) :]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def heatmap(matrix: pd.DataFrame, title: str = "", cmap: str = "coolwarm", vmin=-1, vmax=1):
    """Plot a square matrix (e.g. from :func:`metricscape.tl.metric_correlation`).

    Parameters
    ----------
    matrix
        Square table; its index and columns label the rows and columns.
    title
        Axes title.
    cmap, vmin, vmax
        Colour map and its limits.

    Returns
    -------
    The matplotlib axes.

    Examples
    --------
    .. plot::

        import pandas as pd
        import metricscape as ms

        scores = pd.DataFrame(
            {
                "dataset_id": ["d1"] * 9 + ["d2"] * 9,
                "method_id": (["scvi"] * 3 + ["harmony"] * 3 + ["pca"] * 3) * 2,
                "metric_id": ["ari", "nmi", "ilisi"] * 6,
                "metric_value": [0.9, 0.85, 0.3, 0.7, 0.72, 0.5, 0.4, 0.45, 0.8,
                                 0.8, 0.8, 0.2, 0.75, 0.7, 0.4, 0.3, 0.35, 0.9],
            }
        )
        ms.pl.heatmap(ms.tl.metric_correlation(scores), title="Spearman correlation")
    """
    fig, ax = plt.subplots(figsize=(0.6 * len(matrix) + 2, 0.6 * len(matrix) + 1))
    im = ax.imshow(matrix.to_numpy(), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=90)
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    return ax


#: Colours of control roles (as in Kim, 2025).
CONTROL_COLORS = {"positive": "tab:red", "negative": "tab:blue", "baseline": "tab:orange", "non-control": "tab:gray"}


def control_scatter(df: pd.DataFrame, covariate: str, metrics: list[str] | None = None, ncols: int = 4):
    """Scatter metrics against a covariate, coloured by control role, with one regression line per role.

    Shows at a glance whether real methods lie between positive and negative controls and
    whether controls themselves drift with the covariate. Requires ``control_type`` (see
    :func:`metricscape.pp.annotate_controls`).

    Parameters
    ----------
    df
        Long score table containing the covariate.
    covariate
        Column on the x axis.
    metrics
        Metrics to show, one panel each (default: all).
    ncols
        Maximum panels per row.

    Returns
    -------
    The matplotlib figure.

    Examples
    --------
    .. plot::

        import numpy as np
        import metricscape as ms

        space = ms.sim.SearchSpace({"imbalance": (0, 1)}).sample(20)
        scores = ms.sim.simulate_scores(
            space,
            {
                ("scvi", "ilisi"): lambda s: 0.8 - 0.4 * s["imbalance"],
                ("scvi", "ari"): lambda s: np.full(len(s), 0.7),
                ("embed_cell_types", "ilisi"): lambda s: 0.5 - 0.4 * s["imbalance"],
                ("embed_cell_types", "ari"): lambda s: np.full(len(s), 0.9),
                ("shuffle_integration", "ilisi"): lambda s: 0.9 - 0.4 * s["imbalance"],
                ("shuffle_integration", "ari"): lambda s: np.full(len(s), 0.1),
            },
            noise=0.02,
        )
        ms.pl.control_scatter(ms.pp.annotate_controls(scores), "imbalance", ncols=2)
    """
    metrics = sorted(df["metric_id"].unique()) if metrics is None else metrics
    ncols = max(1, min(ncols, len(metrics)))
    nrows = max(1, math.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols + 1.5, 3.5 * nrows), squeeze=False, layout="constrained")
    axes = axes.ravel()
    for ax, metric in zip(axes, metrics, strict=False):
        d = df[df["metric_id"] == metric].dropna(subset=[covariate, "metric_value"])
        for role, color in CONTROL_COLORS.items():
            dr = d[d["control_type"] == role]
            if dr.empty:
                continue
            ax.scatter(dr[covariate], dr["metric_value"], color=color, alpha=0.5, s=15, label=role)
            if len(dr) >= 3 and dr[covariate].nunique() > 1:
                res = stats.linregress(dr[covariate], dr["metric_value"])
                xs = np.linspace(dr[covariate].min(), dr[covariate].max(), 50)
                ax.plot(xs, res.intercept + res.slope * xs, color=color, linewidth=2)
        ax.set(xlabel=covariate, ylabel="score", title=metric)
    for ax in axes[len(metrics) :]:
        ax.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside right upper")
    return fig


def feature_pairs(features: pd.DataFrame, method: Literal["spearman", "pearson", "kendall"] = "spearman"):
    """Pairwise dataset-feature plot: scatter plots below, correlation coefficients above the diagonal.

    Parameters
    ----------
    features
        One row per dataset; numeric columns are used.
    method
        Correlation shown in the upper triangle.

    Returns
    -------
    The matplotlib figure.

    Examples
    --------
    .. plot::

        import metricscape as ms

        space = ms.sim.SearchSpace(
            {"n_cells": (500, 3000), "n_batches": (2, 12), "n_cell_types": (3, 15), "batch_imbalance": (0, 0.7)}
        ).sample(12)
        datasets = {f"sim_{i}": ms.sim.simulate_dataset(**point, seed=i) for i, point in space.iterrows()}
        features = ms.pp.dataset_feature_table(datasets)
        ms.pl.feature_pairs(features[["n_cells", "n_batches", "n_cell_types", "batch_imbalance_gini"]])
    """
    num = features.select_dtypes("number")
    corr = num.corr(method=method)
    k = num.shape[1]
    fig, axes = plt.subplots(k, k, figsize=(1.8 * k, 1.8 * k), squeeze=False)
    for i, a in enumerate(num.columns):
        for j, b in enumerate(num.columns):
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            if i > j:
                ax.scatter(num[b], num[a], s=10)
            elif i < j:
                r = float(corr.to_numpy()[i, j])
                ax.set_facecolor(plt.cm.coolwarm((r + 1) / 2))
                ax.text(0.5, 0.5, f"{r:.2f}", ha="center", va="center")
            else:
                ax.text(0.5, 0.5, a, ha="center", va="center", fontsize=8, wrap=True)
            if j == 0:
                ax.set_ylabel(a, fontsize=7)
            if i == k - 1:
                ax.set_xlabel(b, fontsize=7)
    fig.tight_layout()
    return fig


def umaps(
    datasets: AnnData | Mapping[str, AnnData],
    color: str | Sequence[str] = ("batch", "cell_type"),
    use_rep: str | None | Sequence[str | None] = None,
    n_neighbors: int = 15,
    seed: int = 0,
):
    """UMAPs of datasets and embeddings, to get an intuition of simulated or perturbed data.

    Each row shows one dataset in one representation, each column one ``adata.obs`` key. The
    neighbour graph and UMAP are computed with :func:`scanpy.pp.neighbors` and
    :func:`scanpy.tl.umap` and cached in ``adata.obsm["<rep>_umap"]``.

    Parameters
    ----------
    datasets
        One annotated data matrix or a mapping of row labels to annotated data matrices (e.g. from
        :func:`~metricscape.sim.simulate_space`).
    color
        ``adata.obs`` key(s) to colour by, one column each.
    use_rep
        Representation(s) to embed: ``None`` for ``adata.X`` or ``adata.obsm`` keys (e.g. method
        embeddings stored by :func:`~metricscape.sim.evaluate_datasets`). Several give one row per
        dataset and representation.
    n_neighbors
        Neighbours of the kNN graph.
    seed
        Random seed of the UMAP.

    Returns
    -------
    The matplotlib figure. Legends are shown in the last row.

    Examples
    --------
    .. plot::

        import metricscape as ms

        space = ms.sim.SearchSpace({"batch_imbalance": (0, 0.6)}).grid(2).assign(n_cells=500, batch_effect=3)
        datasets = ms.sim.simulate_space(space)
        for adata in datasets.values():
            adata.obsm["X_oracle"] = ms.sim.integrate(adata)
        ms.pl.umaps(datasets, use_rep=[None, "X_oracle"])
    """
    import scanpy as sc

    if isinstance(datasets, AnnData):
        datasets = {"": datasets}
    colors = [color] if isinstance(color, str) else list(color)
    reps = list(use_rep) if isinstance(use_rep, list | tuple) else [use_rep]
    panels = [(name, adata, rep) for name, adata in datasets.items() for rep in reps]
    fig, axes = plt.subplots(
        len(panels),
        len(colors),
        figsize=(3.4 * len(colors) + 1.5, 3 * len(panels)),
        squeeze=False,
        layout="constrained",
    )
    rng = np.random.default_rng(seed)
    for i, (name, adata, rep) in enumerate(panels):
        rep_name = "X" if rep is None else str(rep)
        basis = f"{rep_name}_umap"
        if basis not in adata.obsm:
            neighbors_key = f"{rep_name}_umap_neighbors"
            sc.pp.neighbors(
                adata, use_rep=rep_name, n_neighbors=n_neighbors, key_added=neighbors_key, random_state=seed
            )
            sc.tl.umap(adata, neighbors_key=neighbors_key, key_added=basis, random_state=seed)
        # plot cells in random order (so no group is drawn on top of all others) on a lightweight copy
        order = rng.permutation(adata.n_obs)
        obs = cast(pd.DataFrame, adata.obs).iloc[order][colors]
        shown = AnnData(obs=obs, obsm=cast(Any, {basis: np.asarray(adata.obsm[basis])[order]}))
        label = " · ".join(x for x in (name, rep_name) if x)
        for j, key in enumerate(colors):
            sc.pl.embedding(
                shown,
                basis=basis,
                color=key,
                ax=axes[i, j],
                show=False,
                frameon=False,
                title=f"{label}\n{key}",
                legend_loc="right margin" if i == len(panels) - 1 else "none",
            )
    return fig
