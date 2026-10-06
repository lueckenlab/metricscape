import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

import metricscape as ms


def test_gini_vs_cv():
    a, b = [5, 5, 15, 15], [1, 1, 1, 36]
    assert np.isclose(ms.pp.coefficient_of_variation(a), 0.5)
    assert ms.pp.gini(b) > ms.pp.gini(a) + 0.3
    assert ms.pp.gini([1, 1, 1]) == 0


def test_dataset_features_and_nesting():
    obs = pd.DataFrame(
        {
            "batch": ["b1", "b1", "b2", "b2", "b3", "b3"],
            "dataset": ["d1", "d1", "d1", "d1", "d2", "d2"],
            "cell_type": ["t", "u", "t", "u", "t", "t"],
        }
    )
    f = ms.pp.dataset_features(obs, nesting_keys=["dataset"], n_genes=100)
    assert f["n_batches"] == 3
    assert f["nesting_dataset"] == "1:n"
    assert f["nested_in_dataset"] == 1
    assert ms.pp.isolated_labels(obs, "batch", "cell_type") == ["u"]
    table = ms.pp.dataset_feature_table({"x": obs, "y": obs}, nesting_keys=["dataset"])
    assert table.shape[0] == 2 and "batch_imbalance_gini" in table


def test_response_diagnostics_flag_single_point_trend():
    rng = np.random.default_rng(0)
    x = np.array([0.1, 0.2, 0.25, 0.3, 0.35, 0.9])
    y = rng.normal(0.5, 0.01, 6)
    y[-1] = 0.95
    df = pd.DataFrame(
        {"dataset_id": [f"d{i}" for i in range(6)], "method_id": "m", "metric_id": "kbet", "x": x, "metric_value": y}
    )
    r = ms.tl.metric_response(df, "x").iloc[0]
    assert r["most_influential"] == "d5"
    assert r["max_cooks"] > 1


def test_pooled_and_mixed_response():
    rng = np.random.default_rng(1)
    rows = []
    for m, offset in [("a", 0.0), ("b", 0.3), ("c", 0.6)]:
        for x in np.linspace(0, 1, 8):
            rows.append(
                {
                    "dataset_id": f"d{x:.2f}",
                    "method_id": m,
                    "metric_id": "ilisi",
                    "x": x,
                    "metric_value": offset - 0.4 * x + rng.normal(0, 0.01),
                }
            )
    df = pd.DataFrame(rows)
    pooled = ms.tl.pooled_response(df, "x").iloc[0]
    assert abs(pooled["slope"] + 0.4) < 0.03
    assert abs(pooled["practical_effect"] + 0.4) < 0.03
    pytest.importorskip("statsmodels")
    mixed = ms.tl.mixed_response(df, "x").iloc[0]
    assert abs(mixed["slope"] + 0.4) < 0.03


def test_control_tools(scores):
    ex = ms.MetricExplorer(scores.assign(imbalance=scores["imbalance"]))
    drift = ex.control_drift("imbalance")
    assert set(drift["control_type"]) == {"positive", "negative"}
    assert not drift["passes"].any()
    order = ex.control_ordering()
    assert not order["negative_beats_positive"].any()
    scaled = ex.scaled().data
    ctrl = scaled[scaled["control_type"] != "non-control"]
    assert ctrl["metric_value"].between(0, 1).all()
    corr = ex.feature_correlation("imbalance")
    assert corr.set_index("metric_id").loc["ilisi", "rho"] < -0.9


def test_feature_tools_and_plots(scores):
    feats = pd.DataFrame({"dataset_id": list("abcd"), "size": [1, 2, 3, 4], "gini": [0.1, 0.5, 0.2, 0.9]})
    assert ms.tl.feature_correlation(feats).loc["size", "size"] == 1
    spread = ms.tl.covariate_spread(feats)
    assert spread.loc["size", "n_unique"] == 4
    ex = ms.MetricExplorer(scores)
    assert ex.plot_controls("imbalance") is not None
    assert ms.pl.feature_pairs(feats) is not None


def test_read_runs_and_coverage(tmp_path):
    for run, metrics in [("r1", "[ari, ilisi]"), ("r2", "[ari]")]:
        (tmp_path / run).mkdir()
        (tmp_path / run / "score_uns.yaml").write_text(
            f"- {{dataset_id: x/d1, method_id: m, metric_ids: {metrics}, metric_values: [1.0, 0.5]}}\n"
        )
    df = ms.io.read_runs([tmp_path / "r1", tmp_path / "r2"])
    cov = ms.tl.coverage(df, columns="run_id")
    assert cov.loc["ilisi", "r2"] == 0 and cov.loc["ari", "r2"] == 1
