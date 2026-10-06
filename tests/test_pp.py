import pandas as pd

import metricscape as ms


def _methods(*ids):
    return pd.DataFrame({"method_id": ids, "metric_id": "ari", "metric_value": 0.5})


def test_annotate_controls_default():
    df = _methods("embed_cell_types", "shuffle_integration", "no_integration", "scvi")
    out = ms.pp.annotate_controls(df)
    assert out["control_type"].tolist() == ["positive", "negative", "baseline", "non-control"]
    assert out["control_group"].tolist() == ["control method"] * 3 + ["non-control method"]
    assert "control_type" not in df.columns  # input untouched


def test_annotate_controls_custom():
    out = ms.pp.annotate_controls(_methods("embed_cell_types", "perfect"), controls={"perfect": "positive"})
    assert out["control_type"].tolist() == ["non-control", "positive"]


def test_annotate_metric_types():
    df = pd.DataFrame({"metric_id": ["ari", "ilisi", "my_metric"]})
    assert ms.pp.annotate_metric_types(df)["metric_type"].tolist() == ["bio", "batch", "other"]
    out = ms.pp.annotate_metric_types(df, {"my_metric": "custom"}, default="unknown")
    assert out["metric_type"].tolist() == ["unknown", "unknown", "custom"]
    assert "metric_type" not in df.columns


def test_default_mappings_are_disjoint():
    assert set(ms.pp.DEFAULT_METRIC_TYPES.values()) == {"bio", "batch"}
    assert set(ms.pp.DEFAULT_CONTROLS.values()) == {"positive", "negative", "baseline"}
