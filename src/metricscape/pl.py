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


def floor_curve(df: pd.DataFrame, ax=None, palette: dict[str, str] | None = None):
    """Plot the metric against gene-set size, each query set beside its own matched control band.

    Reads the output of :meth:`metricscape.genesets.GeneSetEvaluation.size_matched_floor`. When controls were drawn per
    gene set (``match=True``), each set is paired with *its own* control distribution, drawn dashed in the
    same colour — pooling them would mix several different nulls, because matching reproduces each set's
    expression profile and expression level strongly affects the metric. With pooled controls
    (``match=False``) a single grey band is drawn.

    The two kinds of band are not the same quantity. A control band is sampling variability across
    independently drawn gene sets, and is the distribution :func:`metricscape.genesets.floor_gap`
    computes its percentile against. A query band is variability across distinct subsets of one fixed gene
    set, so it measures how unevenly the signal is spread *within* that set and collapses to zero at the
    set's full length, where only one subset exists.

    Parameters
    ----------
    df
        Long table from :meth:`metricscape.genesets.GeneSetEvaluation.size_matched_floor`.
    ax
        Axes to draw on. A new figure is created when omitted.
    palette
        Optional mapping of query gene-set name to colour.

    Returns
    -------
    The matplotlib axes.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 3.6))

    controls = df[df["kind"] == "control"]
    queries = df[df["kind"] == "query"]
    matched = set(controls["gene_set"].unique()) != {"random"}

    def _band(frame, color, alpha, dashed, label=None):
        stats_ = frame.groupby("n_genes")["value"].agg(["mean", "std"]).sort_index()
        (line,) = ax.plot(
            stats_.index,
            stats_["mean"].to_numpy(),
            lw=1.5,
            ls="--" if dashed else "-",
            marker=None if dashed else "o",
            ms=3,
            color=color,
            label=label,
        )
        spread = stats_["std"].fillna(0).to_numpy()
        if spread.any():
            ax.fill_between(
                stats_.index,
                stats_["mean"] - spread,
                stats_["mean"] + spread,
                color=line.get_color(),
                alpha=alpha,
                lw=0,
            )
        return line.get_color()

    if not matched:
        _band(controls, "0.45", 0.25, dashed=False, label="random baseline (±1 sd)")

    for name, grp in queries.groupby("gene_set", observed=True):
        colour = _band(grp, None if palette is None else palette.get(str(name)), 0.18, dashed=False, label=str(name))
        if matched:
            own = controls[controls["gene_set"] == f"random:{name}"]
            if not own.empty:
                _band(own, colour, 0.12, dashed=True)

    if matched:
        ax.plot([], [], ls="--", lw=1.5, color="0.45", label="its matched controls")

    ax.set_xlabel("number of genes in set")
    ax.set_ylabel("metric value")
    ax.legend(frameon=False, fontsize=8)
    return ax


def covariate_association(df: pd.DataFrame, statistic: str = "nmi", ax=None, palette: dict[str, str] | None = None):
    """Plot per-gene-set covariate association from :meth:`metricscape.genesets.GeneSetEvaluation.covariate_association`.

    Also accepts the query-only table of :func:`metricscape.genesets.covariate_association`.

    One row per gene set, sorted by the chosen statistic, with a reference line at that statistic's null
    from :data:`metricscape.metrics.ASSOCIATION_STATISTICS`: zero for the permutation-corrected ``nmi`` and
    for ``r2``, 0.5 for the folded one-vs-rest ``auc``.

    When the table carries control rows — as
    :meth:`metricscape.genesets.GeneSetEvaluation.covariate_association` produces — each gene set also gets
    the ±1 sd range of random gene sets **of its own size** drawn behind it as a grey bar. A point inside
    that bar carries no more information about the covariate than arbitrary genes of the same length.

    The plot has no good or bad side: further right means more association, which is the aim against cell
    type and a concern against batch.

    Parameters
    ----------
    df
        Long table from either covariate-association entry point.
    statistic
        Which statistic to show. ``"nmi"`` is the one to report: ``r2`` and ``auc`` see only location
        differences between covariate levels and miss a difference in spread.
    ax
        Axes to draw on. A new figure is created when omitted.
    palette
        Optional mapping of gene-set name to colour.

    Returns
    -------
    The matplotlib axes.
    """
    sub = df[df["statistic"] == statistic]
    if sub.empty:
        raise ValueError(f"statistic {statistic!r} not in table; available: {sorted(df['statistic'].unique())}")

    has_controls = (sub["kind"] == "control").any()
    queries = sub[sub["kind"] == "query"]
    controls = sub[sub["kind"] == "control"].groupby("n_genes")["value"].agg(["mean", "std"]) if has_controls else None

    queries = queries.sort_values("value")
    from .metrics import ASSOCIATION_STATISTICS

    null = ASSOCIATION_STATISTICS.get(statistic, 0.0)
    covariate = ", ".join(map(str, sub["covariate"].unique())) if "covariate" in sub else "covariate"

    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 0.34 * len(queries) + 1.5))

    y = np.arange(len(queries))
    for yy, row in zip(y, queries.itertuples(), strict=True):
        if has_controls and row.n_genes in controls.index:
            ref = controls.loc[row.n_genes]
            sd = 0.0 if pd.isna(ref["std"]) else ref["std"]
            ax.plot(
                [ref["mean"] - sd, ref["mean"] + sd],
                [yy, yy],
                color="0.78",
                lw=6,
                alpha=0.7,
                solid_capstyle="butt",
                zorder=2,
                label="random sets of the same size (±1 sd)" if yy == 0 else None,
            )
        colour = "#1b7a8c" if palette is None else palette.get(str(row.gene_set), "#1b7a8c")
        ax.plot([null, row.value], [yy, yy], color="0.9", lw=0.9, zorder=1)
        ax.scatter(row.value, yy, s=30, zorder=3, color=colour)
    ax.axvline(null, color="0.55", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(queries["gene_set"])
    ax.set_xlabel(
        {
            "nmi": f"NMI with {covariate}",
            "auc": f"macro one-vs-rest AUC for {covariate}",
            "r2": f"variance explained by {covariate}",
        }.get(statistic, statistic)
    )
    ax.margins(x=0.08, y=0.10)
    if null:  # for nmi/r2 the null is zero and the axis tick already says so
        ax.annotate(
            "null",
            xy=(null, 1),
            xycoords=("data", "axes fraction"),
            xytext=(3, -8),
            textcoords="offset points",
            fontsize=7,
            color="0.5",
        )
    if has_controls:
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    return ax
