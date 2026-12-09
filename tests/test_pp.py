import anndata as ad
import numpy as np
import pandas as pd
import pytest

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


def test_gini_and_cv():
    assert ms.pp.gini([1, 1, 1]) == 0
    assert ms.pp.gini([0, 0, 0, 10]) == pytest.approx(0.75)  # (n - 1) / n
    assert ms.pp.gini([]) == 0
    assert ms.pp.gini([1, 1, 1, 36]) > ms.pp.gini([5, 5, 15, 15])
    with pytest.raises(ValueError, match="non-negative"):
        ms.pp.gini([-1, 2])
    assert ms.pp.coefficient_of_variation([5, 5, 15, 15]) == pytest.approx(0.5)
    assert ms.pp.coefficient_of_variation([0, 0]) == 0


@pytest.mark.parametrize(
    ("outer", "inner", "expected"),
    [
        (["d1", "d1", "d2"], ["b1", "b2", "b3"], "1:n"),
        (["d1", "d2", "d3"], ["b1", "b1", "b2"], "n:1"),
        (["d1", "d2"], ["b1", "b2"], "1:1"),
        (["d1", "d1", "d2", "d2"], ["b1", "b2", "b1", "b2"], "n:m"),
    ],
)
def test_nesting(outer, inner, expected):
    obs = pd.DataFrame({"o": outer, "i": inner}, index=[f"c{i}" for i in range(len(outer))])
    assert ms.pp.nesting(ad.AnnData(obs=obs), "o", "i") == expected


def test_isolated_labels():
    obs = pd.DataFrame({"batch": ["a", "a", "b", "b"], "ct": ["t", "u", "t", "t"]}, index=list("abcd"))
    assert ms.pp.isolated_labels(ad.AnnData(obs=obs), label_key="ct") == ["u"]
    assert ms.pp.isolated_labels(ad.AnnData(obs=obs), label_key="ct", threshold=2) == []  # threshold >= n batches
    assert ms.pp.isolated_labels(ad.AnnData(obs=obs.assign(ct="t")), label_key="ct") == []


def test_dataset_features():
    obs = pd.DataFrame(
        {
            "batch": ["b1", "b1", "b2", "b2", "b3", "b3"],
            "dataset": ["d1", "d1", "d1", "d1", "d2", "d2"],
            "cell_type": ["t", "u", "t", "u", "t", "t"],
        }
    )
    adata = ad.AnnData(X=np.zeros((6, 100)), obs=obs.set_axis([f"c{i}" for i in range(6)]))
    f = ms.pp.dataset_features(adata, nesting_keys=["dataset"])
    assert f["n_cells"] == 6 and f["n_batches"] == 3 and f["n_cell_types"] == 2 and f["n_genes"] == 100
    assert f["batch_imbalance_gini"] == 0
    assert f["cells_per_cell_type"] == 3
    assert f["cell_type_overlap"] == pytest.approx(5 / 6)
    assert f["n_batch_specific_cell_types"] == 0
    assert f["n_isolated_labels"] == 1
    assert f["nesting_dataset"] == "1:n" and f["nested_in_dataset"] == 1
    table = ms.pp.dataset_feature_table({"x": adata, "y": adata[:4]})
    assert table["dataset_id"].tolist() == ["x", "y"]
    assert "nesting_dataset" not in table


def test_scale_by_controls():
    df = ms.pp.annotate_controls(
        pd.DataFrame(
            {
                "dataset_id": ["d1"] * 3 + ["d2"] * 3,
                "method_id": ["embed_cell_types", "shuffle_integration", "scvi"] * 2,
                "metric_id": "ari",
                "metric_value": [0.9, 0.1, 0.5, 0.5, 0.5, 0.7],
            }
        )
    )
    out = ms.pp.scale_by_controls(df)
    assert out["metric_value"].iloc[:3].tolist() == pytest.approx([1, 0, 0.5])
    assert out["metric_value"].iloc[3:].isna().all()  # constant controls
    assert out["metric_value_raw"].tolist() == df["metric_value"].tolist()


def _multimodal(n=200, seed=0):
    rng = np.random.default_rng(seed)
    a = ad.AnnData(rng.poisson(1.0, (n, 300)).astype(np.float32))
    a.layers["counts"] = a.X.copy()
    a.obsm["protein_counts"] = pd.DataFrame(rng.poisson(20, (n, 12)).astype(np.float32), index=a.obs_names)
    a.obs["batch"] = pd.Categorical(rng.choice(["a", "b"], n))
    a.obs["cell_type"] = pd.Categorical(rng.choice(["T", "B", "NK"], n))
    return a


def test_modality_embeddings():
    a = _multimodal()
    ms.pp.rna_pca(a, n_top_genes=100, n_comps=10)
    ms.pp.adt_pca(a, n_comps=5)
    assert a.obsm["X_rna_pca"].shape == (200, 10) and a.obsm["X_adt_pca"].shape == (200, 5)


@pytest.mark.parametrize("w", [0.2, 0.5, 0.8])
def test_joint_embedding_weights(w):
    a = _multimodal()
    a.obsm["X_r"] = np.random.default_rng(1).normal(size=(200, 20))
    a.obsm["X_p"] = np.random.default_rng(2).normal(size=(200, 4)) * 10
    ms.pp.joint_embedding(a, ["X_r", "X_p"], weights=(1 - w, w))
    v = a.obsm["X_joint"].var(axis=0)
    assert v[20:].sum() / v.sum() == pytest.approx(w)
    assert a.uns["joint_embedding"]["X_joint"]["weights"] == pytest.approx([1 - w, w])


def test_stratified_subsample_keeps_composition():
    a = _multimodal(n=2000)
    s = ms.pp.stratified_subsample(a, 500)
    assert abs(s.n_obs - 500) <= 6
    full = a.obs.groupby(["batch", "cell_type"], observed=True).size() / a.n_obs
    sub = s.obs.groupby(["batch", "cell_type"], observed=True).size() / s.n_obs
    assert np.allclose(full, sub, atol=0.01)
