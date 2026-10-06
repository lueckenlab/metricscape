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
