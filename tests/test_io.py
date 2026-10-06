import numpy as np
import pandas as pd
import pytest

import metricscape as ms


def test_read_scores_cleans():
    df = pd.DataFrame(
        {
            "dataset_id": ["openproblems/a", "b", "c"],
            "method_id": ["x", "x", "y"],
            "metric_id": ["ari", "kbet", "ari"],
            "metric_value": [0.5, 0.1, np.nan],
        }
    )
    out = ms.io.read_scores(df, drop_metrics=["kbet"])
    assert out.to_dict("records") == [{"dataset_id": "a", "method_id": "x", "metric_id": "ari", "metric_value": 0.5}]
    assert list(out.index) == [0]
    assert len(df) == 3  # input untouched


def test_read_scores_keeps_extra_columns(long_table):
    out = ms.io.read_scores(long_table.assign(extra=1))
    assert "extra" in out.columns
    assert len(out) == len(long_table)


def test_read_scores_missing_columns():
    with pytest.raises(ValueError, match=r"Missing columns: \['metric_value'\]"):
        ms.io.read_scores(pd.DataFrame(columns=["dataset_id", "method_id", "metric_id"]))


def test_read_scores_yaml(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("- {dataset_id: a/b, method_id: X, metric_ids: [ari, kbet], metric_values: [1.0, null]}\n")
    df = ms.io.read_scores_yaml(p, drop_metrics=["kbet"])
    assert df.to_dict("records") == [{"dataset_id": "b", "method_id": "x", "metric_id": "ari", "metric_value": 1.0}]


def test_read_scores_yaml_keep_methods(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text(
        "- {dataset_id: d, method_id: ' ScVI ', metric_ids: [ari, nmi], metric_values: [0.5, 0.6]}\n"
        "- {dataset_id: d, method_id: pca, metric_ids: [ari], metric_values: [0.3]}\n"
        "- {dataset_id: d, method_id: harmony}\n"
    )
    df = ms.io.read_scores_yaml(str(p), keep_methods=["SCVI", "harmony"])
    assert df["method_id"].tolist() == ["scvi", "scvi"]
    assert df["metric_id"].tolist() == ["ari", "nmi"]


def test_read_scores_yaml_empty(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("")
    df = ms.io.read_scores_yaml(p)
    assert df.empty
    assert list(df.columns) == list(ms.io.SCORE_COLUMNS)
