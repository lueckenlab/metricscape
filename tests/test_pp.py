import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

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


def _annotated(n=200, seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame(
        {
            "batch": rng.choice(["b1", "b2", "b3", "b4"], n),
            "cell_type": rng.choice(["t", "u"], n),
            "donor_id": "d1",
            "tissue": rng.choice(["lung", "blood"], n),
            "organism": "Homo sapiens",
        },
        index=[f"c{i}" for i in range(n)],
    )
    return ad.AnnData(X=np.zeros((n, 5)), obs=obs)


def test_dataset_features_counts_values_and_association():
    adata = _annotated()
    f = ms.pp.dataset_features(adata)
    assert f["n_donors"] == 1 and f["n_tissues"] == 2 and f["organism"] == "Homo sapiens"
    assert "n_sample_ids" not in f and "n_samples" not in f  # missing columns are skipped
    assert 0 <= f["batch_cell_type_association"] < 0.3  # random labels: independent
    adata.obs["cell_type"] = adata.obs["batch"]  # fully confounded
    assert ms.pp.dataset_features(adata)["batch_cell_type_association"] == pytest.approx(1)
    single = ms.pp.dataset_features(adata.copy(), batch_key="donor_id", count_keys=["tissue"], value_keys=[])
    assert single["batch_cell_type_association"] == 0 and "organism" not in single
    assert set(single) >= {"n_tissues"} and "n_donors" not in single


def test_variance_explained():
    emb = np.array([[0.0], [0.0], [2.0], [2.0]])
    assert ms.pp._variance_explained(emb, ["a", "a", "b", "b"]) == pytest.approx(1)
    assert ms.pp._variance_explained(emb, ["a", "b", "a", "b"]) == pytest.approx(0)
    assert ms.pp._variance_explained(np.ones((3, 2)), ["a", "b", "b"]) == 0


def test_dataset_features_expression():
    adata = ms.sim.simulate_dataset(n_cells=300, batch_effect=8, cell_type_sep=1)
    f = ms.pp.dataset_features(adata, expression=True)
    assert "X_pca" in adata.obsm
    assert f["batch_variance_explained"] > f["cell_type_variance_explained"]
    assert f["sparsity"] == pytest.approx(0)
    adata.X = sparse.csr_matrix(np.where(np.abs(adata.X) > 1, adata.X, 0))
    assert 0 < ms.pp.dataset_features(adata, expression=True)["sparsity"] < 1


def test_sparsity_backed(tmp_path):
    adata = _annotated()
    adata.X = sparse.random(200, 5, density=0.2, format="csr", random_state=0)
    adata.write_h5ad(tmp_path / "sparse.h5ad")
    adata.X = np.ones((200, 5))
    adata.write_h5ad(tmp_path / "dense.h5ad")
    backed = ad.read_h5ad(tmp_path / "sparse.h5ad", backed="r")
    assert ms.pp._sparsity(backed.X) == pytest.approx(0.8)
    backed.file.close()
    backed = ad.read_h5ad(tmp_path / "dense.h5ad", backed="r")
    assert ms.pp._sparsity(backed.X) is None  # would require reading the matrix
    backed.file.close()
    assert ms.pp._sparsity(np.zeros((0, 3))) is None


def test_dataset_feature_table_from_paths(tmp_path):
    adata = _annotated()
    adata.write_h5ad(tmp_path / "a.h5ad")
    table = ms.pp.dataset_feature_table({"file": tmp_path / "a.h5ad", "mem": adata})
    assert table["dataset_id"].tolist() == ["file", "mem"]
    assert table.iloc[0].drop("dataset_id").equals(table.iloc[1].drop("dataset_id"))
    (tmp_path / "a.h5ad").unlink()  # file handle was closed


def test_compare_and_merge_dataset_features():
    computed = pd.DataFrame({"dataset_id": ["a", "b"], "n_batches": [4, 6], "organism": ["human", "mouse"]})
    provided = pd.DataFrame(
        {
            "dataset_id": ["a", "b", "c"],
            "n_batches": [4.001, 5, 3],  # within tolerance, conflict, provided only
            "organism": ["human", None, "fly"],  # missing provided value is not a conflict
            "quality": [1, 2, 3],
        }
    )
    conflicts = ms.pp.compare_dataset_features(computed, provided)
    assert conflicts.to_dict("records") == [{"dataset_id": "b", "feature": "n_batches", "computed": 6, "provided": 5.0}]
    with pytest.warns(UserWarning, match="1 provided dataset feature"):
        merged = ms.pp.merge_dataset_features(computed, provided)
    merged = merged.set_index("dataset_id")
    assert merged.loc["b", "n_batches"] == 5 and merged.loc["b", "organism"] == "mouse"
    assert merged.loc["c", "quality"] == 3 and merged.loc["c", "organism"] == "fly"
    with pytest.warns(UserWarning):
        kept = ms.pp.merge_dataset_features(computed, provided, prefer="computed").set_index("dataset_id")
    assert kept.loc["b", "n_batches"] == 6
    out = ms.pp.merge_dataset_features(computed, provided.drop(columns="n_batches"))
    assert out.attrs["feature_source"] == {"n_batches": "computed", "organism": "both", "quality": "provided"}


def test_expression_features_on_files(tmp_path):
    adata = ms.sim.simulate_dataset(n_cells=200)
    adata.write_h5ad(tmp_path / "no_pca.h5ad")
    backed = ad.read_h5ad(tmp_path / "no_pca.h5ad", backed="r")
    with pytest.raises(ValueError, match="cannot be computed on backed data"):
        ms.pp.dataset_features(backed, expression=True)
    backed.file.close()
    ms.controls.no_integration(adata, n_comps=5)  # stores X_pca
    adata.write_h5ad(tmp_path / "with_pca.h5ad")
    table = ms.pp.dataset_feature_table(
        {"no_pca": tmp_path / "no_pca.h5ad", "with_pca": tmp_path / "with_pca.h5ad"}, expression=True
    )
    assert table["batch_variance_explained"].notna().all()
