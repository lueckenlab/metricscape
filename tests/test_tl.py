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
