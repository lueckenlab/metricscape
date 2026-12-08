import numpy as np
import pandas as pd
import pytest

import metricscape as ms


def test_metric_response_recovers_slope():
    space = ms.sim.SearchSpace({"x": (0, 1)}).grid(10)
    df = ms.sim.simulate_scores(space, {("m", "ari"): lambda s: 1 - 0.5 * s["x"], ("m", "nmi"): lambda s: 0.2 + s["x"]})
    r = ms.tl.metric_response(df, "x").set_index("metric_id")
    assert list(r.columns) == ["method_id", "n", "slope", "pvalue", "r2"]
    assert r.loc["ari", "slope"] == pytest.approx(-0.5)
    assert r.loc["nmi", "slope"] == pytest.approx(1)
    np.testing.assert_allclose(r["r2"], 1)
    assert (r["n"] == 10).all()


def test_metric_response_skips_small_and_constant_groups():
    df = pd.DataFrame(
        {
            "method_id": ["few"] * 3 + ["flat"] * 5 + ["ok"] * 5,
            "metric_id": "ari",
            "metric_value": np.arange(13, dtype=float),
            "x": [0, 1, 2] + [1] * 5 + [0, 1, 2, 3, np.nan],
        }
    )
    r = ms.tl.metric_response(df, "x")
    assert r["method_id"].tolist() == ["ok"]  # "few" has 3 < 4 points, "flat" has a constant covariate
    assert r["n"].tolist() == [4]  # NaN covariate dropped
    assert ms.tl.metric_response(df, "x", min_points=5).empty


def test_metric_response_by():
    space = ms.sim.SearchSpace({"x": (0, 1)}).grid(5)
    df = ms.sim.simulate_scores(space, {("m", "ari"): lambda s: s["x"]}).assign(group="g")
    r = ms.tl.metric_response(df, "x", by="group")
    assert list(r.columns[:2]) == ["metric_id", "group"]
    assert r["group"].tolist() == ["g"]


def test_metric_correlation(long_table):
    corr = ms.tl.metric_correlation(long_table)
    assert corr.shape == (2, 2)
    assert corr.loc["ari", "ilisi"] == pytest.approx(-1)
    assert ms.tl.metric_correlation(long_table, method="kendall").loc["ari", "ilisi"] == pytest.approx(-1)
    np.testing.assert_allclose(np.diag(corr), 1)


def test_rank_agreement(long_table):
    extra = long_table[long_table["metric_id"] == "ari"].assign(metric_id="nmi")
    ra = ms.tl.rank_agreement(pd.concat([long_table, extra]))
    assert ra.loc["ari", "nmi"] == pytest.approx(1)
    assert ra.loc["ari", "ilisi"] == pytest.approx(-1)


def test_control_separation():
    df = pd.DataFrame(
        {
            "metric_id": ["good"] * 4 + ["tied"] * 2 + ["bad"] * 2 + ["no_neg"],
            "control_type": ["positive", "positive", "negative", "negative", "positive", "negative"]
            + ["positive", "negative", "positive"],
            "metric_value": [0.9, 0.8, 0.1, 0.85, 0.5, 0.5, 0.1, 0.9, 1.0],
        }
    )
    auc = ms.tl.control_separation(df)
    assert auc.name == "auc"
    assert auc.index.tolist() == ["good", "tied", "bad", "no_neg"]
    assert auc["good"] == pytest.approx(3 / 4)
    assert auc["tied"] == 0.5
    assert auc["bad"] == 0
    assert np.isnan(auc["no_neg"])


def test_fdr_bh():
    np.testing.assert_allclose(ms.tl.fdr_bh([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04])
    out = ms.tl.fdr_bh([np.nan, 0.02])
    assert np.isnan(out[0]) and out[1] == pytest.approx(0.02)
    assert np.isnan(ms.tl.fdr_bh([np.nan])).all()


def test_metric_response_diagnostics_flag_single_point_trend():
    rng = np.random.default_rng(0)
    y = rng.normal(0.5, 0.01, 6)
    y[-1] = 0.95
    df = pd.DataFrame(
        {
            "dataset_id": [f"d{i}" for i in range(6)],
            "method_id": "m",
            "metric_id": "kbet",
            "x": [0.1, 0.2, 0.25, 0.3, 0.35, 0.9],
            "metric_value": y,
        }
    )
    r = ms.tl.metric_response(df, "x", diagnostics=True)
    assert list(r.columns) == [
        "metric_id",
        "method_id",
        "n",
        "slope",
        "pvalue",
        "r2",
        "fdr",
        "passes",
        "max_cooks",
        "most_influential",
    ]
    r = r.iloc[0]
    assert r["most_influential"] == "d5"
    assert r["max_cooks"] > 1
    assert r["passes"]  # passes p/R² criteria although driven by one dataset
    assert not ms.tl.metric_response(df, "x", diagnostics=True, r2=0.99)["passes"].any()


def _offset_methods(slope=-0.4):
    rng = np.random.default_rng(1)
    rows = [
        {
            "dataset_id": f"d{x:.2f}",
            "method_id": m,
            "metric_id": "ilisi",
            "x": x,
            "metric_value": offset + slope * x + rng.normal(0, 0.01),
        }
        for m, offset in [("a", 0.0), ("b", 0.3), ("c", 0.6)]
        for x in np.linspace(0, 1, 8)
    ]
    return pd.DataFrame(rows)


def test_pooled_response():
    pooled = ms.tl.pooled_response(_offset_methods(), "x").iloc[0]
    assert pooled["n"] == 24 and pooled["n_groups"] == 3
    assert pooled["slope"] == pytest.approx(-0.4, abs=0.03)
    assert pooled["practical_effect"] == pytest.approx(-0.4, abs=0.03)
    assert pooled["r2_within"] > 0.9 and pooled["pvalue"] < 1e-6
    assert ms.tl.pooled_response(_offset_methods().iloc[:2], "x").empty


def test_mixed_response():
    pytest.importorskip("statsmodels")
    mixed = ms.tl.mixed_response(_offset_methods(), "x").iloc[0]
    assert mixed["slope"] == pytest.approx(-0.4, abs=0.03)
    assert mixed["model"] in {"random_slope", "random_intercept"}
    intercept_only = ms.tl.mixed_response(_offset_methods(), "x", random_slope=False).iloc[0]
    assert intercept_only["model"] == "random_intercept" and intercept_only["slope_var"] == 0
    assert ms.tl.mixed_response(_offset_methods().assign(method_id="a"), "x").empty


def test_metric_feature_correlation():
    df = _offset_methods().assign(y=lambda d: -d["x"])
    r = ms.tl.metric_feature_correlation(df, ["x", "y"])
    assert len(r) == 6
    assert (r.loc[r["feature"] == "x", "rho"] < -0.9).all()
    pooled = ms.tl.metric_feature_correlation(df, "x", by=None, method="pearson")
    assert list(pooled.columns) == ["metric_id", "feature", "n", "rho", "pvalue", "fdr"]
    assert ms.tl.metric_feature_correlation(df, "x", min_points=100).empty


def test_control_drift_and_ordering():
    df = ms.pp.annotate_controls(
        pd.DataFrame(
            {
                "dataset_id": [f"d{i}" for i in range(5)] * 3,
                "method_id": ["shuffle_integration"] * 5 + ["embed_cell_types"] * 5 + ["scvi"] * 5,
                "metric_id": "ilisi",
                "x": list(range(5)) * 3,
                "metric_value": [0.9, 0.7, 0.5, 0.3, 0.1] + [0.4] * 5 + [0.6] * 5,
            }
        )
    )
    drift = ms.tl.control_drift(df, "x").set_index("method_id")
    assert drift.loc["shuffle_integration", "control_type"] == "negative"
    assert drift.loc["shuffle_integration", "passes"]
    assert "scvi" not in drift.index
    order = ms.tl.control_ordering(df)
    assert order.loc["ilisi", "negative_beats_positive"]
    assert np.isnan(order.loc["ilisi", "baseline"])


def test_feature_tools():
    feats = pd.DataFrame({"dataset_id": list("abcd"), "size": [1, 2, 3, 4], "gini": [0.1, 0.5, 0.2, 0.9]})
    corr = ms.tl.feature_correlation(feats)
    assert list(corr.columns) == ["size", "gini"] and corr.loc["size", "gini"] == pytest.approx(0.8)
    spread = ms.tl.covariate_spread(feats.assign(neg=[-1, 0, 1, 2]))
    assert spread.loc["size", "n_unique"] == 4 and spread.loc["size", "max"] == 4
    assert np.isnan(spread.loc["neg", "gini"])


def test_coverage(long_table):
    cov = ms.tl.coverage(long_table.iloc[:-1])
    assert cov.loc["ari", "m3"] == 2 and cov.loc["ilisi", "m3"] == 1


def test_leave_out_ranking(long_table):
    out = ms.tl.leave_out_ranking(long_table)
    assert set(out["removed"]) == {"ari", "ilisi"}
    assert (out["n_metrics"] == 1).all()
    by_removed = out[out["dataset_id"] == "d1"].set_index("removed")
    # m1 wins on ari and m3 on ilisi; the mean of both puts m1 first
    assert by_removed.loc["ari", "top_reduced"] == "m3"
    assert by_removed.loc["ilisi", "top_reduced"] == "m1"
    weighted = ms.tl.leave_out_ranking(
        long_table, groups={"ilisi": ["ilisi"]}, aggregate=lambda w: 0.6 * w["ari"] + 0.4 * w.get("ilisi", 0)
    )
    assert not weighted["top_changed"].any(), "m1 leads with and without ilisi under this weighting"


def test_replicate_spread():
    rng = np.random.default_rng(0)
    runs = pd.DataFrame(
        {
            "dataset_id": "d1",
            "method_id": np.repeat(["a", "b", "c"], 20),
            "metric_id": "morans_i",
            "seed": np.tile(np.arange(20), 3),
            "metric_value": np.repeat([0.3, 0.4, 0.5], 20) + rng.normal(0, 0.01, 60),
        }
    )
    out = ms.tl.replicate_spread(runs).iloc[0]
    assert out["sd"] == pytest.approx(0.01, rel=0.3)
    assert out["min_difference"] == pytest.approx(1.96 * np.sqrt(2) * out["sd"], rel=1e-3)
    assert out["n_methods"] == 3 and out["n_replicates"] == 20
    single = ms.tl.replicate_spread(runs[runs["seed"] == 0])
    assert np.isnan(single["sd"].iloc[0])
