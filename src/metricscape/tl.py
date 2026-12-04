"""Tools quantifying how metrics behave over a search space."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats


def fdr_bh(pvalues) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (NaNs are kept and ignored).

    Parameters
    ----------
    pvalues
        P-values; NaNs are allowed.

    Returns
    -------
    Adjusted p-values in the input order.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> ms.tl.fdr_bh([0.01, 0.04, 0.03, np.nan])
    array([0.03, 0.04, 0.04,  nan])
    """
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if not ok.any():
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / np.arange(1, len(pv) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    res = np.empty_like(pv)
    res[order] = adj
    out[ok] = res
    return out


def _cooks_distance(x: np.ndarray, y: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    n = len(x)
    resid = y - (intercept + slope * x)
    sxx = ((x - x.mean()) ** 2).sum()
    h = 1 / n + (x - x.mean()) ** 2 / sxx
    s2 = (resid**2).sum() / (n - 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return resid**2 / (2 * s2) * h / (1 - h) ** 2


def metric_response(
    df: pd.DataFrame,
    covariate: str,
    min_points: int = 4,
    by: str = "method_id",
    diagnostics: bool = False,
    pvalue: float = 0.05,
    r2: float = 0.6,
) -> pd.DataFrame:
    """Fit a linear response of each metric to a covariate, per method.

    Answers: *does this metric systematically drift as the covariate (e.g. batch
    imbalance) changes, independent of the method's actual quality?* Fitted on controls,
    whose quality does not depend on the dataset, a drift points to a metric artefact
    (see :func:`~metricscape.tl.control_drift`).

    Parameters
    ----------
    df
        Long score table that also contains the ``covariate`` column.
    covariate
        Column describing position in the search space.
    min_points
        Groups with fewer points, or no variation in the covariate, are skipped.
    by
        Grouping column besides ``metric_id`` (e.g. ``"method_id"`` or ``"control_type"``).
    diagnostics
        Add multiple-testing, fit-quality and influence diagnostics (see Returns).
    pvalue, r2
        Thresholds of the ``passes`` flag (defaults as in Kim, 2025); only used with ``diagnostics``.

    Returns
    -------
    Table with ``metric_id``, ``by``, ``n``, ``slope``, ``pvalue`` and ``r2``. With
    ``diagnostics=True`` also ``fdr`` (Benjamini-Hochberg over all fits), ``passes``
    (``pvalue < pvalue`` and ``r2 >= r2``), and Cook's distance ``max_cooks`` with the
    ``most_influential`` ``dataset_id`` (``max_cooks > 1`` flags a trend driven by a single dataset).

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

    With diagnostics, only the ``ilisi`` fits pass the thesis criteria:

    >>> ms.tl.metric_response(scores, "imbalance", diagnostics=True)[["metric_id", "method_id", "passes"]]
      metric_id method_id  passes
    0       ari       pca   False
    1       ari      scvi   False
    2     ilisi       pca    True
    3     ilisi      scvi    True
    """
    cols = ["metric_id", by, "n", "slope", "pvalue", "r2"]
    extra = ["fdr", "passes", "max_cooks", "most_influential"]
    rows = []
    for (metric, group), d in df.groupby(["metric_id", by]):
        d = d.dropna(subset=[covariate, "metric_value"])
        if len(d) < min_points or d[covariate].nunique() < 2:
            continue
        x, y = d[covariate].to_numpy(float), d["metric_value"].to_numpy(float)
        res = stats.linregress(x, y)
        row = {
            "metric_id": metric,
            by: group,
            "n": len(d),
            "slope": res.slope,
            "pvalue": res.pvalue,
            "r2": res.rvalue**2,
        }
        if diagnostics:
            cooks = _cooks_distance(x, y, res.slope, res.intercept)
            top = int(np.argmax(np.where(np.isfinite(cooks), cooks, -np.inf)))
            row["max_cooks"] = cooks[top] if np.isfinite(cooks[top]) else np.nan
            row["most_influential"] = d["dataset_id"].iloc[top] if "dataset_id" in d else top
        rows.append(row)
    if not diagnostics:
        return pd.DataFrame(rows, columns=cols)
    out = pd.DataFrame(rows, columns=[*cols, "max_cooks", "most_influential"])
    out["fdr"] = fdr_bh(out["pvalue"])
    out["passes"] = (out["pvalue"] < pvalue) & (out["r2"] >= r2)
    return out[cols + extra]


def control_drift(df: pd.DataFrame, covariate: str, **kwargs) -> pd.DataFrame:
    """:func:`~metricscape.tl.metric_response` of the control methods only.

    Controls have a fixed quality by construction (e.g. a perfect label embedding), so a
    metric that drifts with the covariate for controls is biased by the dataset property
    rather than measuring method behaviour. Requires :func:`metricscape.pp.annotate_controls`.

    Parameters
    ----------
    df
        Long score table with the ``covariate`` column.
    covariate
        Column describing position in the search space.
    kwargs
        Passed to :func:`~metricscape.tl.metric_response`; ``diagnostics`` defaults to ``True``.

    Returns
    -------
    :func:`~metricscape.tl.metric_response` table with an added ``control_type`` column.

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms

    ``ilisi`` drifts with imbalance for the controls too, so the drift is a property of the metric:

    >>> scores = ms.sim.simulate_scores(
    ...     ms.sim.SearchSpace({"imbalance": (0, 1)}).sample(20),
    ...     {
    ...         ("embed_cell_types", "ilisi"): lambda s: 0.6 - 0.4 * s["imbalance"],
    ...         ("embed_cell_types", "ari"): lambda s: np.full(len(s), 0.9),
    ...         ("shuffle_integration", "ilisi"): lambda s: 0.9 - 0.4 * s["imbalance"],
    ...         ("shuffle_integration", "ari"): lambda s: np.full(len(s), 0.1),
    ...         ("scvi", "ilisi"): lambda s: 0.8 - 0.4 * s["imbalance"],
    ...         ("scvi", "ari"): lambda s: np.full(len(s), 0.7),
    ...     },
    ...     noise=0.02,
    ... )
    >>> df = ms.pp.annotate_controls(scores)
    >>> ms.tl.control_drift(df, "imbalance")[["metric_id", "method_id", "control_type", "slope", "passes"]].round(2)
      metric_id            method_id control_type  slope  passes
    0       ari     embed_cell_types     positive  -0.01   False
    1       ari  shuffle_integration     negative  -0.00   False
    2     ilisi     embed_cell_types     positive  -0.42    True
    3     ilisi  shuffle_integration     negative  -0.40    True
    """
    ctrl = df[df["control_type"] != "non-control"]
    kwargs.setdefault("diagnostics", True)
    out = metric_response(ctrl, covariate, **kwargs)
    roles = ctrl.drop_duplicates("method_id").set_index("method_id")["control_type"]
    if "method_id" in out:
        out.insert(2, "control_type", out["method_id"].map(roles))
    return out


def metric_feature_correlation(
    df: pd.DataFrame,
    features: str | list[str],
    by: str | None = "method_id",
    method: Literal["spearman", "pearson", "kendall"] = "spearman",
    min_points: int = 4,
) -> pd.DataFrame:
    """Rank correlation between metric values and dataset features, per method.

    Parameters
    ----------
    df
        Long score table containing the feature columns.
    features
        Feature column(s).
    by
        Grouping column besides ``metric_id`` (``None`` pools all methods).
    method
        Correlation type.
    min_points
        Minimum number of points per group.

    Returns
    -------
    Long table with ``metric_id``, ``by``, ``feature``, ``n``, ``rho``, ``pvalue`` and ``fdr``.
    Average ``rho`` over methods with ``.groupby(["metric_id", "feature"])["rho"].mean()``.

    Examples
    --------
    >>> import metricscape as ms
    >>> scores = ms.sim.simulate_scores(
    ...     ms.sim.SearchSpace({"imbalance": (0, 1)}).grid(8),
    ...     {
    ...         ("scvi", "ilisi"): lambda s: 0.8 - 0.3 * s["imbalance"],
    ...         ("harmony", "ilisi"): lambda s: 0.6 - 0.3 * s["imbalance"],
    ...         ("pca", "ilisi"): lambda s: 0.3 - 0.3 * s["imbalance"],
    ...     },
    ...     noise=0.02,
    ... )
    >>> ms.tl.metric_feature_correlation(scores, "imbalance").round(3)
      metric_id method_id    feature  n  rho  pvalue  fdr
    0     ilisi   harmony  imbalance  8 -1.0     0.0  0.0
    1     ilisi       pca  imbalance  8 -1.0     0.0  0.0
    2     ilisi      scvi  imbalance  8 -1.0     0.0  0.0

    Average over methods:

    >>> ms.tl.metric_feature_correlation(scores, "imbalance").groupby(["metric_id", "feature"])["rho"].mean().round(3)
    metric_id  feature
    ilisi      imbalance   -1.0
    Name: rho, dtype: float64
    """
    features = [features] if isinstance(features, str) else list(features)
    corr_fns: dict[str, Callable[..., Any]] = {
        "spearman": stats.spearmanr,
        "pearson": stats.pearsonr,
        "kendall": stats.kendalltau,
    }
    corr = corr_fns[method]
    keys = ["metric_id"] if by is None else ["metric_id", by]
    rows = []
    for key, d in df.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        for feat in features:
            dd = d.dropna(subset=[feat, "metric_value"])
            if len(dd) < min_points or dd[feat].nunique() < 2 or dd["metric_value"].nunique() < 2:
                continue
            res = corr(dd[feat].astype(float), dd["metric_value"])
            rows.append(
                {**dict(zip(keys, key, strict=True)), "feature": feat, "n": len(dd), "rho": res[0], "pvalue": res[1]}
            )
    out = pd.DataFrame(rows, columns=[*keys, "feature", "n", "rho", "pvalue"])
    out["fdr"] = fdr_bh(out["pvalue"])
    return out


def pooled_response(df: pd.DataFrame, covariate: str, by: str = "method_id") -> pd.DataFrame:
    """Fit ``metric ~ covariate + C(method)`` per metric (one shared slope, method intercepts).

    Pooling methods gives one slope per metric instead of one per method; the method
    intercepts absorb differences in overall method quality.

    Parameters
    ----------
    df
        Long score table containing the ``covariate`` column.
    covariate
        Column describing position in the search space.
    by
        Column whose levels get their own intercept.

    Returns
    -------
    Table with ``metric_id``, ``n``, ``n_groups``, ``slope``, ``se``, ``pvalue``, ``r2_within``
    and ``practical_effect`` (slope x covariate range, i.e. the expected score change across
    the observed search space).

    Examples
    --------
    >>> import metricscape as ms

    Three methods of different quality share the same drift:

    >>> scores = ms.sim.simulate_scores(
    ...     ms.sim.SearchSpace({"imbalance": (0, 1)}).grid(8),
    ...     {
    ...         ("scvi", "ilisi"): lambda s: 0.8 - 0.3 * s["imbalance"],
    ...         ("harmony", "ilisi"): lambda s: 0.6 - 0.3 * s["imbalance"],
    ...         ("pca", "ilisi"): lambda s: 0.3 - 0.3 * s["imbalance"],
    ...     },
    ...     noise=0.02,
    ... )
    >>> res = ms.tl.pooled_response(scores, "imbalance")
    >>> res[["metric_id", "n_groups", "slope", "r2_within", "practical_effect"]].round(3)
      metric_id  n_groups  slope  r2_within  practical_effect
    0     ilisi         3 -0.291      0.983            -0.291
    """
    rows = []
    for metric, d in df.groupby("metric_id"):
        d = d.dropna(subset=[covariate, "metric_value"])
        x = d[covariate].astype(float) - d.groupby(by)[covariate].transform("mean")
        y = d["metric_value"] - d.groupby(by)["metric_value"].transform("mean")
        n, k = len(d), d[by].nunique()
        dof = n - k - 1
        sxx = (x**2).sum()
        if dof < 1 or sxx == 0:
            continue
        slope = (x * y).sum() / sxx
        sse = ((y - slope * x) ** 2).sum()
        se = np.sqrt(sse / dof / sxx)
        p = 2 * stats.t.sf(abs(slope / se), dof) if se > 0 else 0.0
        sst = (y**2).sum()
        rows.append(
            {
                "metric_id": metric,
                "n": n,
                "n_groups": k,
                "slope": slope,
                "se": se,
                "pvalue": p,
                "r2_within": 1 - sse / sst if sst > 0 else np.nan,
                "practical_effect": slope * (d[covariate].max() - d[covariate].min()),
            }
        )
    out = pd.DataFrame(
        rows, columns=["metric_id", "n", "n_groups", "slope", "se", "pvalue", "r2_within", "practical_effect"]
    )
    out["fdr"] = fdr_bh(out["pvalue"])
    return out


def mixed_response(
    df: pd.DataFrame, covariate: str, by: str = "method_id", random_slope: bool = True, reml: bool = True
) -> pd.DataFrame:
    """Fit ``metric ~ covariate + (covariate | method)`` per metric with ``statsmodels``.

    Tries a random-intercept + random-slope model and falls back to a random-intercept model
    if it fails or the slope variance collapses to zero. Requires ``statsmodels``.

    Parameters
    ----------
    df
        Long score table containing the ``covariate`` column.
    covariate
        Column describing position in the search space.
    by
        Grouping column of the random effects.
    random_slope
        Try a random slope per group before falling back to random intercepts.
    reml
        Fit by restricted maximum likelihood.

    Returns
    -------
    Table with ``metric_id``, ``model`` (``"random_slope"`` / ``"random_intercept"``),
    ``slope`` (fixed effect), ``pvalue``, ``intercept_var``, ``slope_var``, ``converged`` and
    ``practical_effect`` (slope x covariate range).

    Examples
    --------
    >>> import metricscape as ms
    >>> scores = ms.sim.simulate_scores(
    ...     ms.sim.SearchSpace({"imbalance": (0, 1)}).grid(8),
    ...     {
    ...         ("scvi", "ilisi"): lambda s: 0.8 - 0.3 * s["imbalance"],
    ...         ("harmony", "ilisi"): lambda s: 0.6 - 0.3 * s["imbalance"],
    ...         ("pca", "ilisi"): lambda s: 0.3 - 0.3 * s["imbalance"],
    ...     },
    ...     noise=0.02,
    ... )
    >>> ms.tl.mixed_response(scores, "imbalance")[["metric_id", "slope", "practical_effect"]].round(2)
      metric_id  slope  practical_effect
    0     ilisi  -0.29             -0.29
    """
    import warnings

    import statsmodels.formula.api as smf  # type: ignore[import-untyped]

    rows = []
    for metric, d in df.groupby("metric_id"):
        d = d.dropna(subset=[covariate, "metric_value"])[["metric_value", covariate, by]].rename(
            columns={covariate: "x"}
        )
        if d["x"].nunique() < 2 or d[by].nunique() < 2:
            continue
        fit, model = None, "random_intercept"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if random_slope:
                try:
                    cand = smf.mixedlm("metric_value ~ x", d, groups=d[by], re_formula="~x").fit(reml=reml)
                    if cand.converged and cand.cov_re.iloc[1, 1] > 1e-9:
                        fit, model = cand, "random_slope"
                except (ValueError, np.linalg.LinAlgError):
                    pass
            if fit is None:
                try:
                    fit = smf.mixedlm("metric_value ~ x", d, groups=d[by], re_formula="~1").fit(reml=reml)
                except (ValueError, np.linalg.LinAlgError):
                    continue
        rows.append(
            {
                "metric_id": metric,
                "model": model,
                "slope": fit.fe_params["x"],
                "pvalue": fit.pvalues["x"],
                "intercept_var": fit.cov_re.iloc[0, 0],
                "slope_var": fit.cov_re.iloc[1, 1] if model == "random_slope" else 0.0,
                "converged": fit.converged,
                "practical_effect": fit.fe_params["x"] * (d["x"].max() - d["x"].min()),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "metric_id",
            "model",
            "slope",
            "pvalue",
            "intercept_var",
            "slope_var",
            "converged",
            "practical_effect",
        ],
    )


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


def control_ordering(df: pd.DataFrame) -> pd.DataFrame:
    """Mean score of each control role and of real methods, per metric.

    Requires ``control_type`` (see :func:`metricscape.pp.annotate_controls`).

    Parameters
    ----------
    df
        Long score table annotated with :func:`metricscape.pp.annotate_controls`.

    Returns
    -------
    Metric x role table of mean scores plus flags: ``negative_beats_positive`` (the metric
    rewards randomised embeddings, typical of batch-removal metrics) and
    ``baseline_beats_methods`` (unintegrated data scores higher than real methods).

    Examples
    --------
    >>> import numpy as np
    >>> import metricscape as ms
    >>> scores = ms.sim.simulate_scores(
    ...     ms.sim.SearchSpace({"imbalance": (0, 1)}).sample(20),
    ...     {
    ...         ("embed_cell_types", "ilisi"): lambda s: 0.6 - 0.4 * s["imbalance"],
    ...         ("embed_cell_types", "ari"): lambda s: np.full(len(s), 0.9),
    ...         ("shuffle_integration", "ilisi"): lambda s: 0.9 - 0.4 * s["imbalance"],
    ...         ("shuffle_integration", "ari"): lambda s: np.full(len(s), 0.1),
    ...         ("scvi", "ilisi"): lambda s: 0.8 - 0.4 * s["imbalance"],
    ...         ("scvi", "ari"): lambda s: np.full(len(s), 0.7),
    ...     },
    ...     noise=0.02,
    ... )
    >>> order = ms.tl.control_ordering(ms.pp.annotate_controls(scores))
    >>> order[["positive", "negative", "non-control", "negative_beats_positive"]].round(2)
    control_type  positive  negative  non-control  negative_beats_positive
    metric_id
    ari               0.90       0.1         0.70                    False
    ilisi             0.39       0.7         0.59                     True
    """
    out = df.groupby(["metric_id", "control_type"])["metric_value"].mean().unstack()
    for col in ("positive", "negative", "baseline", "non-control"):
        if col not in out:
            out[col] = np.nan
    out = out[["positive", "negative", "baseline", "non-control"]]
    out["negative_beats_positive"] = out["negative"] > out["positive"]
    out["baseline_beats_methods"] = out["baseline"] > out["non-control"]
    return out


def feature_correlation(
    features: pd.DataFrame, method: Literal["spearman", "pearson", "kendall"] = "spearman"
) -> pd.DataFrame:
    """Correlation between numeric dataset features, to spot confounded covariates.

    Parameters
    ----------
    features
        One row per dataset (e.g. from :func:`metricscape.pp.dataset_feature_table`).
    method
        Correlation type.

    Returns
    -------
    Feature x feature correlation matrix.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> features = pd.DataFrame(
    ...     {
    ...         "dataset_id": ["pancreas", "lung", "immune", "kidney"],
    ...         "n_cells": [16_000, 580_000, 330_000, 39_000],
    ...         "n_batches": [9, 14, 12, 11],
    ...         "batch_imbalance_gini": [0.35, 0.66, 0.46, 0.27],
    ...     }
    ... )
    >>> ms.tl.feature_correlation(features).round(2)
                          n_cells  n_batches  batch_imbalance_gini
    n_cells                   1.0        1.0                   0.8
    n_batches                 1.0        1.0                   0.8
    batch_imbalance_gini      0.8        0.8                   1.0
    """
    return features.select_dtypes("number").corr(method=method)


def covariate_spread(features: pd.DataFrame) -> pd.DataFrame:
    """How well datasets span each numeric feature.

    Parameters
    ----------
    features
        One row per dataset (e.g. from :func:`metricscape.pp.dataset_feature_table`).

    Returns
    -------
    Per-feature ``min``, ``max``, ``n_unique``, ``cv`` and ``gini`` across datasets. A low
    spread means the benchmark cannot inform about that property.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> features = pd.DataFrame(
    ...     {
    ...         "dataset_id": ["pancreas", "lung", "immune", "kidney"],
    ...         "n_cells": [16_000, 580_000, 330_000, 39_000],
    ...         "n_batches": [9, 14, 12, 11],
    ...         "batch_imbalance_gini": [0.35, 0.66, 0.46, 0.27],
    ...     }
    ... )
    >>> ms.tl.covariate_spread(features).round(2)
                               min        max  n_unique    cv  gini
    n_cells               16000.00  580000.00         4  0.96  0.51
    n_batches                 9.00      14.00         4  0.16  0.09
    batch_imbalance_gini      0.27       0.66         4  0.34  0.18
    """
    from .pp import coefficient_of_variation, gini

    num = features.select_dtypes("number")
    return pd.DataFrame(
        {
            "min": num.min(),
            "max": num.max(),
            "n_unique": num.nunique(),
            "cv": num.apply(lambda c: coefficient_of_variation(c.dropna())),
            "gini": num.apply(lambda c: gini(c.dropna()) if (c.dropna() >= 0).all() else np.nan),
        }
    )


def coverage(df: pd.DataFrame, index: str = "metric_id", columns: str = "method_id") -> pd.DataFrame:
    """Number of datasets scored per ``index`` x ``columns`` (e.g. to find failed metric runs).

    Use ``columns="run_id"`` with :func:`metricscape.io.read_runs` to compare benchmark runs.

    Parameters
    ----------
    df
        Long score table.
    index, columns
        Columns spanning the table.

    Returns
    -------
    ``index`` x ``columns`` table of dataset counts.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> scores = pd.DataFrame(
    ...     {
    ...         "dataset_id": ["d1", "d2", "d1", "d2", "d1"],
    ...         "method_id": ["scvi", "scvi", "scvi", "pca", "pca"],
    ...         "metric_id": ["ari", "ari", "kbet", "ari", "kbet"],
    ...         "metric_value": [0.8, 0.7, 0.4, 0.5, 0.2],
    ...     }
    ... )
    >>> ms.tl.coverage(scores)
    method_id  pca  scvi
    metric_id
    ari          1     2
    kbet         1     1
    """
    return df.pivot_table(index=index, columns=columns, values="dataset_id", aggfunc="nunique", fill_value=0)


def leave_out_ranking(
    df: pd.DataFrame,
    groups: Mapping[str, Sequence[str]] | None = None,
    aggregate: Callable[[pd.DataFrame], pd.Series] | None = None,
) -> pd.DataFrame:
    """How the method ranking changes when metrics are removed from the aggregate score.

    Parameters
    ----------
    df
        Long score table.
    groups
        Metrics to remove together, as ``{label: [metric_id, ...]}``, e.g. every Moran's I term of a
        benchmark. ``None`` removes each metric on its own.
    aggregate
        Function from a method x metric table to one aggregate score per method. ``None`` takes the mean over
        metrics. Pass the benchmark's own weighting to reproduce its ranking.

    Returns
    -------
    One row per dataset and removed group, with ``dataset_id``, ``removed``, ``n_metrics`` (left in the
    aggregate), ``spearman`` (between the full and the reduced ranking), ``top_full``, ``top_reduced`` and
    ``top_changed``.

    Notes
    -----
    Both outcomes are informative. A ranking that barely changes means the removed metrics do not decide the
    result; a ranking that changes means they contribute information the remaining metrics do not. Report
    whether the top method changes alongside the rank correlation: a high correlation can hide a different
    winner.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> scores = pd.DataFrame(
    ...     {
    ...         "dataset_id": "d1",
    ...         "method_id": ["scvi"] * 3 + ["harmony"] * 3 + ["pca"] * 3,
    ...         "metric_id": ["ari", "nmi", "morans_i"] * 3,
    ...         "metric_value": [0.8, 0.7, 0.2, 0.6, 0.6, 0.9, 0.3, 0.2, 0.5],
    ...     }
    ... )
    >>> out = ms.tl.leave_out_ranking(scores, groups={"morans_i": ["morans_i"]})
    >>> out[["removed", "top_full", "top_reduced", "top_changed"]]
        removed top_full top_reduced  top_changed
    0  morans_i  harmony        scvi         True
    """
    if aggregate is None:

        def aggregate(wide: pd.DataFrame) -> pd.Series:
            return wide.mean(axis=1)

    metrics = sorted(df["metric_id"].unique())
    if groups is None:
        groups = {m: [m] for m in metrics}
    rows = []
    for dataset, sub in df.groupby("dataset_id", sort=False):
        wide = sub.pivot_table(index="method_id", columns="metric_id", values="metric_value")
        full = aggregate(wide)
        for label, removed in groups.items():
            kept = [c for c in wide.columns if c not in set(removed)]
            if not kept or len(kept) == wide.shape[1]:
                continue
            reduced = aggregate(wide[kept])
            rho = stats.spearmanr(full, reduced.loc[full.index]).statistic if len(full) > 2 else np.nan
            rows.append(
                {
                    "dataset_id": dataset,
                    "removed": label,
                    "n_metrics": len(kept),
                    "spearman": float(rho),
                    "top_full": full.idxmax(),
                    "top_reduced": reduced.idxmax(),
                    "top_changed": bool(full.idxmax() != reduced.idxmax()),
                }
            )
    return pd.DataFrame(
        rows, columns=["dataset_id", "removed", "n_metrics", "spearman", "top_full", "top_reduced", "top_changed"]
    )


def replicate_spread(df: pd.DataFrame, replicate_key: str = "seed", confidence: float = 0.95) -> pd.DataFrame:
    """Run-to-run spread of each metric, and the smallest difference between two methods worth reading.

    Parameters
    ----------
    df
        Long score table with one row per replicate run, identified by ``replicate_key`` (e.g. the seed or
        the ``k`` of the neighbour graph).
    replicate_key
        Column identifying replicates of the same dataset, method and metric.
    confidence
        Two-sided confidence level for ``min_difference``.

    Returns
    -------
    One row per dataset and metric, with ``n_methods``, ``n_replicates`` (median per method), ``sd`` (pooled
    within-method standard deviation over replicates) and ``min_difference``.

    Notes
    -----
    **sd** pools the replicate variance over methods, so it is the noise of one run of one method.
    **min_difference** is ``z * sqrt(2) * sd``: the difference between two single runs that exceeds run-to-run
    noise at the given confidence, assuming roughly normal noise of equal size for both. Differences smaller
    than this are not interpretable as method differences.

    Small spread is necessary, not sufficient: a metric that rewarded the wrong structure could be just as
    stable across seeds as a good one.

    Examples
    --------
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> runs = pd.DataFrame(
    ...     {
    ...         "dataset_id": "d1",
    ...         "method_id": ["scvi"] * 3 + ["pca"] * 3,
    ...         "metric_id": "morans_i",
    ...         "seed": [0, 1, 2] * 2,
    ...         "metric_value": [0.44, 0.45, 0.46, 0.33, 0.34, 0.35],
    ...     }
    ... )
    >>> ms.tl.replicate_spread(runs).round(3)
      dataset_id metric_id  n_methods  n_replicates    sd  min_difference
    0         d1  morans_i          2           3.0  0.01           0.028
    """
    z = stats.norm.ppf(0.5 + confidence / 2)
    rows = []
    for (dataset, metric), sub in df.groupby(["dataset_id", "metric_id"], sort=False):
        per_method = sub.groupby("method_id")["metric_value"].agg(["var", "count"])
        per_method = per_method[per_method["count"] > 1]
        if per_method.empty:
            sd = float("nan")
        else:
            dof = per_method["count"] - 1
            sd = float(np.sqrt((per_method["var"] * dof).sum() / dof.sum()))
        rows.append(
            {
                "dataset_id": dataset,
                "metric_id": metric,
                "n_methods": int(sub["method_id"].nunique()),
                "n_replicates": float(sub.groupby("method_id")[replicate_key].nunique().median()),
                "sd": sd,
                "min_difference": float(z * np.sqrt(2) * sd),
            }
        )
    return pd.DataFrame(rows)
