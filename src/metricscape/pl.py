"""Plotting helpers."""

from __future__ import annotations

import math
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

        space = ms.sim.SearchSpace({"n_cells": (500, 3000), "n_batches": (2, 8), "imbalance": (0, 0.7)}).sample(12)
        datasets = {
            f"sim_{i}": ms.sim.subsample_batches(
                ms.sim.simulate_dataset(n_cells=p.n_cells, n_batches=p.n_batches, seed=i), imbalance=p.imbalance
            )
            for i, p in space.iterrows()
        }
        features = ms.pp.dataset_feature_table(datasets)
        ms.pl.feature_pairs(features[["n_cells", "n_batches", "batch_imbalance_gini", "cell_type_imbalance_gini"]])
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


#: Colours of quality types in :func:`~metricscape.pl.quality_response`.
QUALITY_TYPE_COLORS = {"batch": "tab:purple", "bio": "tab:green"}


def quality_response(df: pd.DataFrame, metrics: list[str] | None = None, ncols: int = 4):
    """Plot how metrics respond to graded integrations of known quality.

    One panel per metric, one line per quality type (``batch`` = fraction of the batch effect removed,
    ``bio`` = fraction of cells left unshuffled): the mean score over datasets at each quality level, with
    the range over datasets shaded. A batch-correction metric should rise along ``batch`` and stay flat
    along ``bio``; a bio-conservation metric the other way round (see :func:`metricscape.tl.quality_response`).

    Parameters
    ----------
    df
        Long score table with ``quality_type`` and ``true_quality`` (from
        :func:`metricscape.sim.evaluate_graded_integrations`).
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
        import pandas as pd
        import metricscape as ms

        curves = {
            ("ari", "bio"): lambda q: 0.1 + 0.8 * q,
            ("ari", "batch"): lambda q: 0.8,
            ("ilisi", "batch"): lambda q: 0.1 + 0.8 * q,
            ("ilisi", "bio"): lambda q: 0.9 - 0.3 * q,
        }
        rng = np.random.default_rng(0)
        graded = pd.DataFrame(
            [
                {"dataset_id": d, "metric_id": m, "quality_type": t, "true_quality": q,
                 "metric_value": f(q) + rng.normal(0, 0.03)}
                for d in ["d1", "d2", "d3"]
                for (m, t), f in curves.items()
                for q in np.linspace(0, 1, 5)
            ]
        )
        ms.pl.quality_response(graded)
    """
    metrics = sorted(df["metric_id"].unique()) if metrics is None else metrics
    ncols = max(1, min(ncols, len(metrics)))
    nrows = max(1, math.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols + 1.5, 3.5 * nrows), squeeze=False, layout="constrained")
    axes = axes.ravel()
    for ax, metric in zip(axes, metrics, strict=False):
        d = df[df["metric_id"] == metric]
        for qtype, dq in d.groupby("quality_type"):
            curve = dq.groupby(["dataset_id", "true_quality"])["metric_value"].mean().unstack("dataset_id")
            color = QUALITY_TYPE_COLORS.get(str(qtype))
            ax.plot(curve.index, curve.mean(axis=1), marker="o", color=color, label=qtype)
            ax.fill_between(curve.index, curve.min(axis=1), curve.max(axis=1), color=color, alpha=0.2, linewidth=0)
        ax.set(xlabel="true quality", ylabel="score", title=metric)
    for ax in axes[len(metrics) :]:
        ax.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside right upper", title="degraded quality")
    return fig


def metric_validity(table: pd.DataFrame, thresholds=None):
    """Plot a metric validity table as a metric x check grid of pass (green) and fail (red).

    Each cell shows the check's value; grey cells were not tested. The verdict is shown next to each row.

    Parameters
    ----------
    table
        Output of :func:`metricscape.tl.metric_validity`.
    thresholds
        Overrides of the default thresholds (see :func:`metricscape.tl.validity_checks`).

    Returns
    -------
    The matplotlib axes.

    Examples
    --------
    .. plot::

        import pandas as pd
        import metricscape as ms

        table = pd.DataFrame(
            {
                "control_separation": [1.0, 0.98, 0.6],
                "control_drift": [0.01, 0.4, 0.0],
                "quality_correlation": [0.95, 1.0, None],
                "dynamic_range": [0.7, 0.5, None],
                "off_target_effect": [0.0, -0.3, None],
            },
            index=pd.Index(["ari", "ilisi", "my_metric"], name="metric_id"),
        )
        table["verdict"] = ["pass", "fail", "fail"]
        ms.pl.metric_validity(table)
    """
    from matplotlib.colors import ListedColormap

    from .tl import validity_checks

    checks = validity_checks(table, thresholds)
    grid = checks.astype(float).to_numpy()
    fig, ax = plt.subplots(figsize=(1.4 * checks.shape[1] + 2.5, 0.5 * len(checks) + 1.8))
    ax.set_facecolor("lightgrey")
    ax.imshow(np.ma.masked_invalid(grid), cmap=ListedColormap(["#f4a6a6", "#a8dba8"]), vmin=0, vmax=1, aspect="auto")
    for i, metric in enumerate(checks.index):
        for j, name in enumerate(checks.columns):
            value = float(table.at[metric, name])  # type: ignore[arg-type]
            label = "–" if np.isnan(value) else f"{value:.2f}".replace("-0.00", "0.00")
            ax.text(j, i, label, ha="center", va="center", fontsize=9)
        if "verdict" in table:
            ax.text(len(checks.columns) - 0.4, i, str(table.at[metric, "verdict"]), va="center", fontsize=9)
    ax.set_xticks(range(checks.shape[1]), [c.replace("_", " ") for c in checks.columns], rotation=45, ha="right")
    ax.set_yticks(range(len(checks)), checks.index)
    ax.set_xticks(np.arange(checks.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(checks) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    fig.tight_layout()
    return ax
