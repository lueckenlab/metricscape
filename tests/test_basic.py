import metricscape as ms


def test_grid():
    assert len(ms.sim.SearchSpace({"a": (0, 1), "b": (0, 1)}).grid(4)) == 16


def test_response_recovers_slope(scores):
    ex = ms.MetricExplorer(scores)
    r = ex.response("imbalance").set_index("metric_id")
    assert abs(r.loc["ilisi", "slope"] + 0.5) < 0.1
    assert r.loc["ilisi", "r2"] > 0.9


def test_control_separation_and_corr(scores):
    ex = ms.MetricExplorer(scores)
    assert (ex.control_separation() == 1.0).all()
    assert ex.correlation().shape == (2, 2)


def test_read_scores_yaml(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("- {dataset_id: a/b, method_id: X, metric_ids: [ari, kbet], metric_values: [1.0, null]}\n")
    df = ms.io.read_scores_yaml(p, drop_metrics=["kbet"])
    assert df.to_dict("records") == [{"dataset_id": "b", "method_id": "x", "metric_id": "ari", "metric_value": 1.0}]
