import matplotlib.pyplot as plt
import pytest

import metricscape as ms


def test_init_annotates(scores):
    ex = ms.MetricExplorer(scores)
    assert {"control_type", "control_group", "metric_type"} <= set(ex.data.columns)
    assert set(ex.data["metric_type"]) == {"bio", "batch"}


def test_init_merges_metadata(scores):
    raw = scores.drop(columns="imbalance")
    meta = scores[["dataset_id", "imbalance"]].drop_duplicates().iloc[:10]
    ex = ms.MetricExplorer(raw, meta)
    assert ex.data["dataset_id"].nunique() == 10  # inner join
    assert "imbalance" in ex.data.columns


def test_custom_annotations(scores):
    ex = ms.MetricExplorer(scores, controls={"good": "positive"}, metric_types={"ilisi": "mine"})
    assert set(ex.data.loc[ex.data["method_id"] == "good", "control_type"]) == {"positive"}
    assert set(ex.data["metric_type"]) == {"mine", "other"}


def test_response(scores):
    ex = ms.MetricExplorer(scores)
    r = ex.response("imbalance").set_index("metric_id")
    assert set(r["method_id"]) == {"good"}
    assert r.loc["ilisi", "slope"] == pytest.approx(-0.5, abs=0.1)
    assert r.loc["ilisi", "r2"] > 0.9
    controls = ex.response("imbalance", controls=True)
    assert set(controls["method_id"]) == {"embed_cell_types", "shuffle_integration"}
    assert ex.response("imbalance", min_points=100).empty


def test_correlation_and_rank_agreement(scores):
    ex = ms.MetricExplorer(scores)
    assert ex.correlation().shape == (2, 2)
    assert ex.correlation(method="pearson").shape == (2, 2)
    # only one non-control method -> no ranking to correlate
    assert ex.rank_agreement().isna().all().all()


def test_control_separation(scores):
    assert (ms.MetricExplorer(scores).control_separation() == 1.0).all()


def test_plot_response(scores):
    fig = ms.MetricExplorer(scores).plot_response("ilisi", "imbalance", methods=["good"])
    assert isinstance(fig, plt.Figure)
    assert [ax.get_title().split("\n")[0] for ax in fig.axes if ax.get_visible()] == ["good"]


def test_control_analyses(scores):
    ex = ms.MetricExplorer(scores)
    drift = ex.control_drift("imbalance")
    assert set(drift["control_type"]) == {"positive", "negative"}
    assert not drift["passes"].any()
    assert not ex.control_ordering()["negative_beats_positive"].any()
    scaled = ex.scaled()
    ctrl = scaled.data[scaled.data["control_type"] != "non-control"]
    assert ctrl["metric_value"].between(0, 1).all()
    assert scaled.response("imbalance").set_index("metric_id").loc["ilisi", "slope"] < 0
    assert isinstance(ex.plot_controls("imbalance", metrics=["ilisi"]), plt.Figure)


def test_pooled_mixed_and_feature_correlation(scores):
    ex = ms.MetricExplorer(scores)
    assert ex.pooled_response("imbalance").set_index("metric_id").loc["ilisi", "slope"] == pytest.approx(-0.5, abs=0.1)
    assert ex.pooled_response("imbalance", controls=True).set_index("metric_id").loc["ilisi", "slope"] == pytest.approx(
        0, abs=0.05
    )
    assert ex.feature_correlation("imbalance").set_index("metric_id").loc["ilisi", "rho"] < -0.9
    pytest.importorskip("statsmodels")
    assert set(ex.mixed_response("imbalance", controls=True)["metric_id"]) == {"ari", "ilisi"}


def test_metadata_from_tsv(scores, tmp_path):
    raw = scores.drop(columns="imbalance")
    meta = scores[["dataset_id", "imbalance"]].drop_duplicates()
    ms.io.write_dataset_features(meta, tmp_path / "meta.tsv")
    ex = ms.MetricExplorer(raw, tmp_path / "meta.tsv")
    assert ex.response("imbalance").set_index("metric_id").loc["ilisi", "slope"] == pytest.approx(-0.5, abs=0.1)
    assert ms.MetricExplorer(raw, str(tmp_path / "meta.tsv")).data["imbalance"].notna().all()
