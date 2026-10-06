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

    Returns
    -------
    The matplotlib axes.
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
        Panels per row.

    Returns
    -------
    The matplotlib figure.
    """
    metrics = sorted(df["metric_id"].unique()) if metrics is None else metrics
    nrows = max(1, math.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows), squeeze=False)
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
        fig.legend(handles, labels, loc="upper right")
    fig.tight_layout()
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
                ax.text(0.5, 0.5, f"{r:.2f}", ha="center", va="center", color=plt.cm.coolwarm((r + 1) / 2))
            else:
                ax.text(0.5, 0.5, a, ha="center", va="center", fontsize=8, wrap=True)
            if j == 0:
                ax.set_ylabel(a, fontsize=7)
            if i == k - 1:
                ax.set_xlabel(b, fontsize=7)
    fig.tight_layout()
    return fig
