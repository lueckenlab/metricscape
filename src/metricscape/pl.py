"""Plotting helpers."""

from __future__ import annotations

import math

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
