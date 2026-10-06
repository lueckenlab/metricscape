"""Tools quantifying how metrics behave over a search space."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats


def fdr_bh(pvalues) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (NaNs are kept and ignored)."""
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
    pvalue: float = 0.05,
    r2: float = 0.6,
) -> pd.DataFrame:
    """Fit a linear response of each metric to a covariate, per method.

    Answers: *does this metric systematically drift as the covariate (e.g. batch
    imbalance) changes, independent of the method's actual quality?* Fitted on controls,
    whose quality does not depend on the dataset, a drift points to a metric artefact.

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
    pvalue, r2
        Thresholds of the ``passes`` flag (defaults as in Kim, 2025).

    Returns
    -------
    Table with ``metric_id``, ``by``, ``n``, ``slope``, ``intercept``, ``pvalue``, ``r2``,
    ``fdr`` (Benjamini-Hochberg over all fits), ``passes`` (``pvalue < pvalue`` and
    ``r2 >= r2``), and Cook's distance diagnostics ``max_cooks`` / ``most_influential``
    (the ``dataset_id`` driving the fit; ``max_cooks > 1`` flags a single-point trend).
    """
    cols = [
        "metric_id",
        by,
        "n",
        "slope",
        "intercept",
        "pvalue",
        "r2",
        "fdr",
        "passes",
        "max_cooks",
        "most_influential",
    ]
    rows = []
    for (metric, group), d in df.groupby(["metric_id", by]):
        d = d.dropna(subset=[covariate, "metric_value"])
        if len(d) < min_points or d[covariate].nunique() < 2:
            continue
        x, y = d[covariate].to_numpy(float), d["metric_value"].to_numpy(float)
        res = stats.linregress(x, y)
        cooks = _cooks_distance(x, y, res.slope, res.intercept)
        finite = np.where(np.isfinite(cooks), cooks, -np.inf)
        top = int(np.argmax(finite))
        rows.append(
            {
                "metric_id": metric,
                by: group,
                "n": len(d),
                "slope": res.slope,
                "intercept": res.intercept,
                "pvalue": res.pvalue,
                "r2": res.rvalue**2,
                "max_cooks": cooks[top] if np.isfinite(cooks[top]) else np.nan,
                "most_influential": d["dataset_id"].iloc[top] if "dataset_id" in d else top,
            }
        )
    out = pd.DataFrame(rows, columns=[c for c in cols if c not in ("fdr", "passes")])
    out["fdr"] = fdr_bh(out["pvalue"])
    out["passes"] = (out["pvalue"] < pvalue) & (out["r2"] >= r2)
    return out[cols]


def control_drift(df: pd.DataFrame, covariate: str, **kwargs) -> pd.DataFrame:
    """:func:`metric_response` of the control methods only.

    Controls have a fixed quality by construction (e.g. a perfect label embedding), so a
    metric that drifts with the covariate for controls is biased by the dataset property
    rather than measuring method behaviour. Requires :func:`metricscape.pp.annotate_controls`.

    Returns
    -------
    :func:`metric_response` table with an added ``control_type`` column.
    """
    ctrl = df[df["control_type"] != "non-control"]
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

    Returns
    -------
    Table with ``metric_id``, ``n``, ``n_groups``, ``slope``, ``se``, ``pvalue``, ``r2_within``
    and ``practical_effect`` (slope x covariate range, i.e. the expected score change across
    the observed search space).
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
    """Fit ``metric ~ covariate + (covariate | method)`` per metric with :mod:`statsmodels`.

    Tries a random-intercept + random-slope model and falls back to a random-intercept model
    if it fails or the slope variance collapses to zero. Requires ``statsmodels``.

    Returns
    -------
    Table with ``metric_id``, ``model`` (``"random_slope"`` / ``"random_intercept"``),
    ``slope`` (fixed effect), ``pvalue``, ``intercept_var``, ``slope_var``, ``converged`` and
    ``practical_effect`` (slope x covariate range).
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

    Returns
    -------
    Metric x role table of mean scores plus flags: ``negative_beats_positive`` (the metric
    rewards randomised embeddings, typical of batch-removal metrics) and
    ``baseline_beats_methods`` (unintegrated data scores higher than real methods).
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
    """
    return features.select_dtypes("number").corr(method=method)


def covariate_spread(features: pd.DataFrame) -> pd.DataFrame:
    """How well datasets span each numeric feature.

    Returns
    -------
    Per-feature ``min``, ``max``, ``n_unique``, ``cv`` and ``gini`` across datasets. A low
    spread means the benchmark cannot inform about that property.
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
    """
    return df.pivot_table(index=index, columns=columns, values="dataset_id", aggfunc="nunique", fill_value=0)
