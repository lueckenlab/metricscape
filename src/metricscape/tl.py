"""Tools quantifying how metrics behave over a search space."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats


def metric_response(df: pd.DataFrame, covariate: str, min_points: int = 4, by: str = "method_id") -> pd.DataFrame:
    """Fit a linear response of each metric to a covariate, per method.

    Answers: *does this metric systematically drift as the covariate (e.g. batch
    imbalance) changes, independent of the method's actual quality?*

    Parameters
    ----------
    df
        Long score table that also contains the ``covariate`` column.
    covariate
        Column describing position in the search space.
    min_points
        Groups with fewer points, or no variation in the covariate, are skipped.
    by
        Grouping column besides ``metric_id``.

    Returns
    -------
    Table with ``metric_id``, ``by``, ``n``, ``slope``, ``pvalue`` and ``r2``.

    Examples
    --------
    Simulate two methods whose ``ilisi`` drifts with batch imbalance while ``ari`` does not:

    >>> import numpy as np
    >>> import metricscape as ms
    >>> space = ms.sim.SearchSpace({"imbalance": (0, 1)}).sample(20)
    >>> scores = ms.sim.simulate_scores(
    ...     space,
    ...     {
    ...         ("scvi", "ilisi"): lambda s: 0.8 - 0.5 * s["imbalance"],
    ...         ("scvi", "ari"): lambda s: np.full(len(s), 0.7),
    ...         ("pca", "ilisi"): lambda s: 0.3 - 0.1 * s["imbalance"],
    ...         ("pca", "ari"): lambda s: np.full(len(s), 0.5),
    ...     },
    ...     noise=0.02,
    ... )
    >>> ms.tl.metric_response(scores, "imbalance").round(3)
      metric_id method_id   n  slope  pvalue     r2
    0       ari       pca  20 -0.001   0.968  0.000
    1       ari      scvi  20 -0.012   0.249  0.073
    2     ilisi       pca  20 -0.099   0.000  0.706
    3     ilisi      scvi  20 -0.518   0.000  0.991
    """
    rows = []
    for (metric, group), d in df.groupby(["metric_id", by]):
        d = d.dropna(subset=[covariate, "metric_value"])
        if len(d) < min_points or d[covariate].nunique() < 2:
            continue
        res = stats.linregress(d[covariate], d["metric_value"])
        rows.append(
            {"metric_id": metric, by: group, "n": len(d), "slope": res.slope, "pvalue": res.pvalue, "r2": res.rvalue**2}
        )
    return pd.DataFrame(rows, columns=["metric_id", by, "n", "slope", "pvalue", "r2"])


def _wide(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot_table(index=["dataset_id", "method_id"], columns="metric_id", values="metric_value")


def metric_correlation(
    df: pd.DataFrame, method: Literal["spearman", "pearson", "kendall"] = "spearman"
) -> pd.DataFrame:
    """Correlate metrics across all (dataset, method) runs.

    Parameters
    ----------
    df
        Long score table.
    method
        ``"spearman"``, ``"pearson"`` or ``"kendall"``.

    Returns
    -------
    Metric x metric correlation matrix.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> scores = pd.DataFrame(
    ...     {
    ...         "dataset_id": ["d1"] * 6 + ["d2"] * 6,
    ...         "method_id": ["scvi", "scvi", "harmony", "harmony", "pca", "pca"] * 2,
    ...         "metric_id": ["ari", "ilisi"] * 6,
    ...         "metric_value": [0.9, 0.3, 0.7, 0.5, 0.4, 0.8, 0.8, 0.2, 0.75, 0.4, 0.3, 0.9],
    ...     }
    ... )
    >>> ms.tl.metric_correlation(scores).round(3)
    metric_id    ari  ilisi
    metric_id
    ari        1.000 -0.943
    ilisi     -0.943  1.000
    """
    return _wide(df).corr(method=method)


def rank_agreement(df: pd.DataFrame, method: Literal["spearman", "kendall"] = "spearman") -> pd.DataFrame:
    """Compare how metrics rank methods, averaged over datasets.

    Parameters
    ----------
    df
        Long score table.
    method
        Rank correlation type (``"spearman"`` or ``"kendall"``).

    Returns
    -------
    Metric x metric matrix of correlation between mean-over-dataset method scores.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> scores = pd.DataFrame(
    ...     {
    ...         "dataset_id": ["d1"] * 6 + ["d2"] * 6,
    ...         "method_id": ["scvi", "scvi", "harmony", "harmony", "pca", "pca"] * 2,
    ...         "metric_id": ["ari", "ilisi"] * 6,
    ...         "metric_value": [0.9, 0.3, 0.7, 0.5, 0.4, 0.8, 0.8, 0.2, 0.75, 0.4, 0.3, 0.9],
    ...     }
    ... )

    ``ari`` and ``ilisi`` rank the three methods in exactly opposite order:

    >>> ms.tl.rank_agreement(scores)
    metric_id  ari  ilisi
    metric_id
    ari        1.0   -1.0
    ilisi     -1.0    1.0
    """
    mean = df.groupby(["method_id", "metric_id"])["metric_value"].mean().unstack()
    return mean.corr(method=method)


def control_separation(df: pd.DataFrame) -> pd.Series:
    """Score how well each metric separates positive from negative controls.

    Requires ``control_type`` (see :func:`metricscape.pp.annotate_controls`). A good metric
    scores positive controls higher than negative ones.

    Returns
    -------
    Per-metric probability that a random positive-control score exceeds a random
    negative-control score (AUC; 0.5 = no separation), sorted descending.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> scores = pd.DataFrame(
    ...     {
    ...         "metric_id": ["ari"] * 4 + ["ilisi"] * 4,
    ...         "control_type": ["positive", "positive", "negative", "negative"] * 2,
    ...         "metric_value": [0.9, 0.8, 0.1, 0.2, 0.4, 0.5, 0.6, 0.3],
    ...     }
    ... )
    >>> ms.tl.control_separation(scores)
    ari      1.0
    ilisi    0.5
    Name: auc, dtype: float64
    """
    out = {}
    for metric, d in df.groupby("metric_id"):
        pos = d.loc[d["control_type"] == "positive", "metric_value"].to_numpy()
        neg = d.loc[d["control_type"] == "negative", "metric_value"].to_numpy()
        if len(pos) == 0 or len(neg) == 0:
            out[metric] = np.nan
            continue
        diff = pos[:, None] - neg[None, :]
        out[metric] = ((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size
    return pd.Series(out, name="auc").sort_values(ascending=False)
