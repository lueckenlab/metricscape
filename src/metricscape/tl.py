"""Tools quantifying how metrics behave over a search space."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from . import pp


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


def control_separation(df: pd.DataFrame, reference: str = "negative") -> pd.Series:
    """Score how well each metric separates positive from negative controls.

    Requires ``control_type`` (see :func:`metricscape.pp.annotate_controls`). A good metric
    scores positive controls higher than negative ones.

    Parameters
    ----------
    df
        Long score table annotated with :func:`metricscape.pp.annotate_controls`.
    reference
        Control role the positive controls are compared with. Shuffling cells mixes batches perfectly,
        so batch-correction metrics score the shuffled negative controls well by design; compare them
        with the unintegrated ``"baseline"`` instead.

    Returns
    -------
    Per-metric probability that a random positive-control score exceeds a random
    ``reference``-control score (AUC; 0.5 = no separation), sorted descending.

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
        neg = d.loc[d["control_type"] == reference, "metric_value"].to_numpy()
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


# --- metric validity ---------------------------------------------------------------------------


def quality_response(
    df: pd.DataFrame, quality: str = "true_quality", by: str = "quality_type", min_levels: int = 3
) -> pd.DataFrame:
    """Response of each metric to a known integration quality.

    Like :func:`~metricscape.tl.metric_response`, but the x axis is an integration quality that is known
    by construction rather than a dataset property. On graded integrations
    (:func:`metricscape.sim.evaluate_graded_integrations`), a batch-correction metric should rise as more
    of the batch effect is removed, and a bio-conservation metric should rise as fewer cells are shuffled.
    Per dataset, the mean score at each quality level forms a dose-response curve, summarised by:

    - ``rho``: Spearman correlation between score and quality. 1 means better integrations always score
      higher; 0 is also reported for a score that does not change at all.
    - ``monotonicity``: fraction of steps between consecutive quality levels where the score goes up
      (a tie counts half). 1 means the score never drops as quality improves.
    - ``dynamic_range``: score of the best minus score of the worst integration, in metric units. How
      far the metric moves between a failed and a perfect integration; a negative value means the
      metric prefers the worse integration.

    Parameters
    ----------
    df
        Long score table with a ``quality`` column of known integration quality.
    quality
        Column of known quality (0 = worst, 1 = perfect).
    by
        Grouping column besides ``metric_id`` (by default the quality type, ``"batch"`` or ``"bio"``).
    min_levels
        Curves with fewer quality levels are skipped.

    Returns
    -------
    Table with ``metric_id``, ``by``, ``n_datasets`` and the mean ``rho``, ``monotonicity`` and
    ``dynamic_range`` over datasets; ``rho_min`` is the dataset with the weakest correlation.

    Examples
    --------
    Three metrics scored on one dataset at four quality levels:

    >>> import pandas as pd
    >>> import metricscape as ms
    >>> curves = {"follows": [0.1, 0.3, 0.6, 0.9], "flat": [0.5, 0.5, 0.5, 0.5], "inverted": [0.9, 0.8, 0.5, 0.4]}
    >>> graded = pd.DataFrame(
    ...     [
    ...         {"dataset_id": "d1", "metric_id": m, "quality_type": "bio", "true_quality": q, "metric_value": v}
    ...         for m, values in curves.items()
    ...         for q, v in zip([0, 1 / 3, 2 / 3, 1], values)
    ...     ]
    ... )
    >>> ms.tl.quality_response(graded).round(2)
      metric_id quality_type  n_datasets  rho  rho_min  monotonicity  dynamic_range
    0      flat          bio           1  0.0      0.0           0.5            0.0
    1   follows          bio           1  1.0      1.0           1.0            0.8
    2  inverted          bio           1 -1.0     -1.0           0.0           -0.5
    """
    cols = ["metric_id", by, "n_datasets", "rho", "rho_min", "monotonicity", "dynamic_range"]
    rows = []
    for (metric, group), d in df.groupby(["metric_id", by]):
        curves = []
        for _, dd in d.groupby("dataset_id"):
            curve = dd.groupby(quality)["metric_value"].mean().dropna().sort_index()
            if len(curve) < min_levels:
                continue
            v = curve.to_numpy(float)
            rho = 0.0 if np.ptp(v) == 0 else float(stats.spearmanr(curve.index.to_numpy(float), v)[0])
            steps = (np.sign(np.diff(v)) + 1) / 2
            curves.append({"rho": rho, "monotonicity": steps.mean(), "dynamic_range": v[-1] - v[0]})
        if not curves:
            continue
        c = pd.DataFrame(curves)
        rows.append(
            {
                "metric_id": metric,
                by: group,
                "n_datasets": len(c),
                "rho": c["rho"].mean(),
                "rho_min": c["rho"].min(),
                "monotonicity": c["monotonicity"].mean(),
                "dynamic_range": c["dynamic_range"].mean(),
            }
        )
    return pd.DataFrame(rows, columns=cols)


#: Checks of :func:`~metricscape.tl.metric_validity`: column -> (comparison, default threshold).
#: ``control_drift``, ``dynamic_range`` and ``off_target_effect`` are in metric units and assume scores in ``[0, 1]``.
VALIDITY_CRITERIA: dict[str, tuple[str, float]] = {
    "control_separation": (">=", 0.9),
    "control_drift": ("<", 0.1),
    "quality_correlation": (">=", 0.8),
    "dynamic_range": (">=", 0.1),
    "off_target_effect": (">", -0.1),
}

#: Control role that positive controls are compared with in :func:`~metricscape.tl.metric_validity`, per
#: metric type: the shuffled ``negative`` controls for bio-conservation metrics, the unintegrated ``baseline``
#: for batch-correction metrics (shuffling cells mixes batches perfectly).
REFERENCE_CONTROLS: dict[str, str] = {"bio": "negative", "batch": "baseline"}

_COMPARE: dict[str, Callable[[pd.Series, float], pd.Series]] = {
    ">=": lambda s, t: s >= t,
    ">": lambda s, t: s > t,
    "<": lambda s, t: s < t,
    "<=": lambda s, t: s <= t,
}


def validity_checks(table: pd.DataFrame, thresholds: Mapping[str, float] | None = None) -> pd.DataFrame:
    """Pass/fail of each check in a :func:`~metricscape.tl.metric_validity` table.

    Parameters
    ----------
    table
        Output of :func:`~metricscape.tl.metric_validity`.
    thresholds
        Overrides of the default thresholds of :data:`~metricscape.tl.VALIDITY_CRITERIA`, keyed by check.

    Returns
    -------
    Metric x check table of nullable booleans; ``<NA>`` where a check was not run.
    """
    thresholds = dict(thresholds or {})
    unknown = set(thresholds) - set(VALIDITY_CRITERIA)
    if unknown:
        raise ValueError(f"Unknown checks: {sorted(unknown)}")
    out = {}
    for name, (op, default) in VALIDITY_CRITERIA.items():
        values = table[name].astype(float)
        out[name] = _COMPARE[op](values, thresholds.get(name, default)).astype("boolean").mask(values.isna())
    return pd.DataFrame(out, index=table.index)


def metric_validity(
    df: pd.DataFrame,
    covariates: Iterable[str] = (),
    graded: pd.DataFrame | None = None,
    thresholds: Mapping[str, float] | None = None,
    alpha: float = 0.05,
    reference_controls: Mapping[str, str] | None = None,
    quality_types: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Check whether each metric measures what it claims to measure.

    Collects the evidence of the other tools into one row per metric and checks it against the thresholds
    of :data:`~metricscape.tl.VALIDITY_CRITERIA`. Each check runs only when its input is given, so
    real benchmarks with controls get the first two and simulations add the last three:

    - ``control_separation`` (needs controls in ``df``): the probability that a positive control
      (e.g. ``embed_cell_types``) scores above the reference control
      (:func:`~metricscape.tl.control_separation`, an AUC). Bio-conservation metrics are compared with
      the shuffled negative controls, batch-correction metrics with the unintegrated baseline
      (:data:`~metricscape.tl.REFERENCE_CONTROLS`).
    - ``control_drift`` (needs ``covariates``): how much the score of a control changes across a
      dataset property such as batch imbalance. Controls have a fixed quality, so any change is an
      artefact of the metric (:func:`~metricscape.tl.control_drift`). Reported as the largest
      significant (FDR < ``alpha``) slope times the covariate's range; ``drift_source`` names the
      covariate and control.
    - ``quality_correlation`` (needs ``graded``): Spearman correlation between the score and the known
      quality of graded integrations of the metric's own type (:func:`~metricscape.tl.quality_response`
      ``rho``): batch-correction metrics against the fraction of batch effect removed, bio-conservation
      metrics against the fraction of cells left unshuffled.
    - ``dynamic_range`` (needs ``graded``): how far the score moves from the worst to the perfect
      integration of its own type. A metric with a tiny range cannot tell good from bad integrations
      apart, even when it correlates perfectly.
    - ``off_target_effect`` (needs ``graded``): the dynamic range along the *other* quality type. It
      should be close to zero; a negative value means the metric rewards a worse integration of the other
      kind, e.g. a batch-correction metric that improves when biological structure is shuffled away
      (the failure mode that lets batch-mixing metrics reward overcorrection).

    ``most_similar`` and ``max_corr`` (:func:`~metricscape.tl.metric_correlation`) flag redundant metrics
    but do not count as a check.

    Parameters
    ----------
    df
        Long score table with control methods and the ``covariates`` columns; annotated with
        :func:`metricscape.pp.annotate_controls` and :func:`metricscape.pp.annotate_metric_types`
        with their defaults when needed.
    covariates
        Dataset properties the metric should not depend on.
    graded
        Scores of graded integrations with known quality (from :func:`metricscape.sim.evaluate_graded_integrations`).
    thresholds
        Overrides of the default thresholds, keyed by check (see :func:`~metricscape.tl.validity_checks`).
    alpha
        FDR level of the ``control_drift`` check.
    reference_controls
        Metric type -> control role compared with positive controls (default:
        :data:`~metricscape.tl.REFERENCE_CONTROLS`; ``negative`` for other types).
    quality_types
        Metric type -> quality type of the graded integrations the metric should follow (default: ``bio``
        and ``batch`` map to themselves); metrics of other types skip the graded checks.

    Returns
    -------
    Table indexed by ``metric_id`` with the ``metric_type``, the ``reference_control``, one column per check,
    ``drift_source``, the ``monotonicity`` of the quality response, the redundancy columns, ``n_checks`` run,
    the ``failed`` checks and a ``verdict``: ``"pass"`` (every check that ran passed), ``"fail"`` (at least one
    failed) or ``"not tested"`` (no check could run).

    Examples
    --------
    Controls on 20 datasets: the ``ilisi`` of the positive control drops with batch imbalance.

    >>> import numpy as np
    >>> import pandas as pd
    >>> import metricscape as ms
    >>> space = ms.sim.SearchSpace({"imbalance": (0, 1)}).sample(20)
    >>> scores = ms.sim.simulate_scores(
    ...     space,
    ...     {
    ...         ("embed_cell_types", "ari"): lambda s: np.full(len(s), 0.9),
    ...         ("shuffle_integration", "ari"): lambda s: np.full(len(s), 0.1),
    ...         ("no_integration", "ari"): lambda s: np.full(len(s), 0.5),
    ...         ("embed_cell_types", "ilisi"): lambda s: 0.9 - 0.5 * s["imbalance"],
    ...         ("shuffle_integration", "ilisi"): lambda s: np.full(len(s), 0.95),
    ...         ("no_integration", "ilisi"): lambda s: np.full(len(s), 0.1),
    ...     },
    ...     noise=0.01,
    ... )

    Graded integrations: both metrics follow the quality of their own type, but ``ilisi`` also rises when
    cells are shuffled.

    >>> curves = {
    ...     ("ari", "bio"): lambda q: 0.1 + 0.8 * q,
    ...     ("ari", "batch"): lambda q: 0.8,
    ...     ("ilisi", "batch"): lambda q: 0.1 + 0.8 * q,
    ...     ("ilisi", "bio"): lambda q: 0.9 - 0.3 * q,
    ... }
    >>> graded = pd.DataFrame(
    ...     [
    ...         {"dataset_id": "d1", "metric_id": m, "quality_type": t, "true_quality": q, "metric_value": f(q)}
    ...         for (m, t), f in curves.items()
    ...         for q in np.linspace(0, 1, 5)
    ...     ]
    ... )
    >>> validity = ms.tl.metric_validity(scores, covariates=["imbalance"], graded=graded)
    >>> validity[["control_separation", "quality_correlation"]]
               control_separation  quality_correlation
    metric_id
    ari                       1.0                  1.0
    ilisi                     1.0                  1.0
    >>> validity[["control_drift", "off_target_effect", "verdict"]].round(2)
               control_drift  off_target_effect verdict
    metric_id
    ari                 0.00                0.0    pass
    ilisi               0.47               -0.3    fail
    >>> validity.loc["ilisi", ["drift_source", "failed"]].tolist()
    ['imbalance (embed_cell_types)', 'control_drift, off_target_effect']
    """
    reference_controls = REFERENCE_CONTROLS if reference_controls is None else reference_controls
    quality_types = {"bio": "bio", "batch": "batch"} if quality_types is None else quality_types
    if "control_type" not in df:
        df = pp.annotate_controls(df)
    if "metric_type" not in df:
        df = pp.annotate_metric_types(df)
    types = df.drop_duplicates("metric_id").set_index("metric_id")["metric_type"]
    if graded is not None:
        graded_types = pp.annotate_metric_types(graded.drop_duplicates("metric_id")).set_index("metric_id")[
            "metric_type"
        ]
        types = pd.concat([types, graded_types[~graded_types.index.isin(types.index)]])
    table = pd.DataFrame(index=pd.Index(sorted(types.index), name="metric_id"))
    table["metric_type"] = types

    # control separation
    table["reference_control"] = table["metric_type"].map(lambda t: reference_controls.get(t, "negative"))
    auc = {ref: control_separation(df, reference=ref) for ref in table["reference_control"].unique()}
    table["control_separation"] = [auc[ref].get(m, np.nan) for m, ref in table["reference_control"].items()]

    # control drift
    table["control_drift"] = np.nan
    table["drift_source"] = None
    for cov in covariates:
        ctrl = df[df["control_type"] != "non-control"]
        drift = control_drift(df, cov)
        if drift.empty:
            continue
        span = ctrl[cov].max() - ctrl[cov].min()
        drift = drift.assign(effect=drift["slope"].abs() * span)
        drift.loc[~(drift["fdr"] < alpha), "effect"] = 0.0
        top = drift.sort_values("effect").groupby("metric_id").tail(1).set_index("metric_id")
        for metric, row in top.iterrows():
            if not row["effect"] <= table.at[metric, "control_drift"]:
                table.at[metric, "control_drift"] = row["effect"]
                if row["effect"] > 0:
                    table.at[metric, "drift_source"] = f"{cov} ({row['method_id']})"

    # response to graded integrations
    for col in ("quality_correlation", "monotonicity", "dynamic_range", "off_target_effect"):
        table[col] = np.nan
    if graded is not None:
        response = quality_response(graded).set_index(["metric_id", "quality_type"])
        for metric, mtype in table["metric_type"].items():
            own = quality_types.get(mtype)
            if own is None or metric not in response.index.get_level_values(0):
                continue
            rows = response.xs(metric, level="metric_id")
            if own in rows.index:
                values = rows.loc[[own], ["rho", "monotonicity", "dynamic_range"]].to_numpy()
                table.loc[[metric], ["quality_correlation", "monotonicity", "dynamic_range"]] = values
            other = rows.drop(index=own, errors="ignore")
            if len(other):
                table.at[metric, "off_target_effect"] = other["dynamic_range"].min()

    # redundancy (not a check)
    corr = metric_correlation(df).abs()
    corr = corr.mask(np.eye(len(corr), dtype=bool))
    has = corr.notna().any(axis=1)
    table["most_similar"] = corr[has].idxmax(axis=1).reindex(table.index)
    table["max_corr"] = corr.max(axis=1).reindex(table.index)

    checks = validity_checks(table, thresholds)
    failed = checks.eq(False).fillna(False).astype(bool)
    table["n_checks"] = checks.notna().sum(axis=1)
    table["failed"] = failed.apply(lambda r: ", ".join(r.index[r]), axis=1)
    table["verdict"] = np.select([table["n_checks"] == 0, failed.any(axis=1)], ["not tested", "fail"], "pass")
    return table
