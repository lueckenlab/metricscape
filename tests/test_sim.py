import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from scipy import sparse

import metricscape as ms


def test_grid():
    grid = ms.sim.SearchSpace({"a": (0, 1), "b": (10, 20)}).grid(3)
    assert grid.shape == (9, 2)
    assert sorted(grid["a"].unique()) == [0, 0.5, 1]
    assert sorted(grid["b"].unique()) == [10, 15, 20]
    assert not grid.duplicated().any()


def test_sample():
    space = ms.sim.SearchSpace({"a": (0, 1), "b": (-5, 5)})
    s = space.sample(200, seed=1)
    assert s.shape == (200, 2)
    assert s["a"].between(0, 1).all()
    assert s["b"].between(-5, 5).all()
    pd.testing.assert_frame_equal(s, space.sample(200, seed=1))
    assert not s.equals(space.sample(200, seed=2))


def test_repr():
    assert repr(ms.sim.SearchSpace({"a": (0, 1)})) == "SearchSpace(ranges={'a': (0, 1)})"


def test_simulate_scores_exact():
    space = ms.sim.SearchSpace({"x": (0, 1)}).grid(5)
    df = ms.sim.simulate_scores(space, {("m", "ari"): lambda s: 2 * s["x"], ("m", "nmi"): lambda s: np.ones(len(s))})
    assert list(df.columns) == ["dataset_id", "x", "method_id", "metric_id", "metric_value"]
    assert len(df) == 10
    assert df["dataset_id"].unique().tolist() == [f"sim_{i}" for i in range(5)]
    ari = df[df["metric_id"] == "ari"]
    np.testing.assert_allclose(ari["metric_value"], 2 * ari["x"])
    np.testing.assert_allclose(df.loc[df["metric_id"] == "nmi", "metric_value"], 1)


def test_simulate_scores_noise():
    space = ms.sim.SearchSpace({"x": (0, 1)}).sample(500)
    resp = {("m", "ari"): lambda s: np.zeros(len(s))}
    df = ms.sim.simulate_scores(space, resp, noise=0.1, seed=3)
    assert df["metric_value"].std() == pytest.approx(0.1, rel=0.15)
    pd.testing.assert_frame_equal(df, ms.sim.simulate_scores(space, resp, noise=0.1, seed=3))


def test_simulate_scores_is_valid_score_table():
    space = ms.sim.SearchSpace({"x": (0, 1)}).grid(3)
    df = ms.sim.simulate_scores(space, {("m", "ari"): lambda s: s["x"]})
    pd.testing.assert_frame_equal(ms.io.read_scores(df), df, check_dtype=False)


def knn_mixing(adata, use_rep, k=15):
    """Toy batch-mixing metric on a scanpy kNN graph: fraction of neighbours from another batch."""
    sc.pp.neighbors(adata, use_rep=use_rep, n_neighbors=k, key_added=f"{use_rep}_knn")
    knn = adata.obsp[f"{use_rep}_knn_distances"].copy()
    knn.data[:] = 1  # neighbours at distance 0 are stored explicitly
    onehot = pd.get_dummies(adata.obs["batch"]).to_numpy(float)
    same = np.asarray((knn @ onehot * onehot).sum(1)) / np.asarray(knn.sum(1)).ravel()
    return float(1 - same.mean())


@pytest.mark.parametrize("target", [0.0, 0.3, 0.6])
def test_batch_sizes_reach_gini(target):
    sizes = ms.sim.batch_sizes(10_000, 5, target)
    assert sizes.sum() == 10_000
    assert abs(ms.pp.gini(sizes) - target) < 0.02


def test_simulate_dataset_structure():
    adata = ms.sim.simulate_dataset(
        n_cells=600, n_batches=4.0, n_cell_types=6, n_subtypes=2, n_groups=2, cell_type_overlap=0.5
    )
    assert isinstance(adata, ad.AnnData)
    assert adata.shape == (600, 10)
    assert set(adata.obsm) == {"X_true", "batch_shift"}
    assert adata.uns["sim_params"]["n_cells"] == 600
    per_batch = adata.obs.groupby("batch", observed=True)["cell_type"].nunique()
    assert (per_batch == 3).all()
    assert ms.pp.nesting(adata, "batch_group", "batch") == "1:n"
    assert adata.obs["cell_type_fine"].nunique() > adata.obs["cell_type"].nunique()
    np.testing.assert_allclose(ms.sim.integrate(adata), adata.obsm["X_true"], atol=1e-5)
    np.testing.assert_allclose(ms.sim.integrate(adata, strength=0), adata.X, atol=1e-5)


def test_nested_only_integration_keeps_group_effect():
    adata = ms.sim.simulate_dataset(n_cells=400, n_groups=2, group_effect=10, batch_effect=1, seed=3)
    resid = ms.sim.integrate(adata, nested_only=True) - adata.obsm["X_true"]
    g = adata.obs["batch_group"].to_numpy()
    assert np.allclose(resid[g == "group_0"].std(axis=0), 0, atol=1e-4)
    assert np.linalg.norm(resid[g == "group_0"].mean(0) - resid[g == "group_1"].mean(0)) > 1


def test_overcorrect_and_islands():
    adata = ms.sim.simulate_dataset(n_cells=300)
    idx = (adata.obs["cell_type"] == "ct_0").to_numpy()
    collapsed = ms.sim.overcorrect(adata, strength=1)
    assert np.allclose(collapsed[idx].std(axis=0), 0, atol=1e-5)
    assert ms.sim.overcorrect(adata, use_rep=None, strength=0) == pytest.approx(np.asarray(adata.X))
    islands = ms.sim.drift_islands(adata)
    X = adata.obsm["X_true"][idx]
    np.testing.assert_allclose(islands[idx] - islands[idx].mean(0), X - X.mean(0), atol=1e-4)
    assert not np.allclose(ms.sim.drift_islands(adata, scale=100)[idx].mean(0), X.mean(0))


def test_perturbations():
    obs = pd.DataFrame(
        {"batch": ["a"] * 500 + ["b"] * 300 + ["c"] * 200, "ct": list("xyz") * 333 + ["x"]},
        index=[f"c{i}" for i in range(1000)],
    )
    adata = ad.AnnData(X=np.zeros((1000, 2)), obs=obs)
    sub = ms.sim.subsample_batches(adata, 0.4)
    assert abs(ms.pp.gini(sub.obs["batch"].value_counts()) - 0.4) < 0.03
    assert sub.obs_names.isin(adata.obs_names).all()
    restricted = ms.sim.restrict_cell_types(adata, 0.34, label_key="ct")
    assert (restricted.obs.groupby("batch")["ct"].nunique() <= 2).all()
    assert set(restricted.obs["ct"]) == {"x", "y", "z"}
    ms.sim.pseudo_batches(adata, 4)
    assert adata.obs["pseudo_batch"].value_counts().tolist() == [250] * 4
    ms.sim.coarsen_labels(adata, {"x": "xy", "y": "xy"}, label_key="ct", key_added="coarse")
    assert set(adata.obs["coarse"]) == {"xy", "z"}
    ms.sim.coarsen_labels(adata, {}, label_key="ct")
    assert "ct_coarse" in adata.obs
    subsets = ms.sim.subset_by(adata, "batch", min_cells=250)
    assert set(subsets) == {"a", "b"} and subsets["b"].n_obs == 300


def test_control_methods_on_anndata():
    adata = ms.sim.simulate_dataset(n_cells=100, n_dims=4)
    methods = ms.sim.control_methods(n_comps=50)
    assert methods["no_integration"](adata).shape == (100, 3)  # capped at min(shape) - 1
    assert sparse.issparse(methods["embed_cell_types"](adata))
    assert not any(k.startswith("_tmp_") for k in adata.obsm)


@pytest.mark.filterwarnings("ignore::scipy.sparse.SparseEfficiencyWarning")  # scanpy kNN on duplicated points
def test_evaluate_space_feeds_explorer():
    space = ms.sim.SearchSpace({"batch_effect": (0, 8)}).grid(3)
    scores = ms.sim.evaluate_space(space.assign(n_cells=150, n_dims=5), {"mixing": knn_mixing})
    assert {"oracle", "no_integration", "embed_cell_types", "shuffle_integration"} <= set(scores["method_id"])
    assert list(scores.columns[:3]) == ["dataset_id", "method_id", "metric_id"]
    ex = ms.MetricExplorer(scores)
    order = ex.control_ordering()
    assert order.loc["mixing", "negative"] > order.loc["mixing", "baseline"]
    unint = scores[scores["method_id"] == "no_integration"].sort_values("batch_effect")["metric_value"].to_numpy()
    oracle = scores[scores["method_id"] == "oracle"].sort_values("batch_effect")["metric_value"].to_numpy()
    assert unint[-1] < oracle[-1]


def test_simulate_space_records_covariates():
    space = ms.sim.SearchSpace({"batch_imbalance": (0, 0.5)}).grid(2).assign(n_cells=100)
    datasets = ms.sim.simulate_space(space, seed=None)
    assert list(datasets) == ["sim_0", "sim_1"]
    assert datasets["sim_1"].uns["search_space"] == {"batch_imbalance": 0.5, "n_cells": 100}
    assert datasets["sim_1"].uns["sim_params"]["batch_imbalance"] == 0.5


def test_perturbation_records_accumulate():
    adata = ms.sim.simulate_dataset(n_cells=400, n_cell_types=4, n_subtypes=2)
    sub = ms.sim.subsample_batches(adata, 0.3)
    sub = ms.sim.restrict_cell_types(sub, 0.5)
    ms.sim.pseudo_batches(sub, 2)
    ms.sim.coarsen_labels(sub, {}, label_key="cell_type_fine")
    assert sub.uns["perturbation"] == {
        "batch_imbalance": 0.3,
        "cell_type_overlap": 0.5,
        "n_pseudo_batches": 2,
        "pseudo_batch_imbalance": 0.0,
        "n_coarse_labels": sub.obs["cell_type_fine"].nunique(),
    }
    assert "perturbation" not in adata.uns  # original untouched


@pytest.mark.filterwarnings("ignore::scipy.sparse.SparseEfficiencyWarning")
def test_evaluate_datasets_on_perturbed_anndata():
    adata = ms.sim.simulate_dataset(n_cells=300, n_dims=5)
    datasets = {f"imb_{x}": ms.sim.subsample_batches(adata, x) for x in (0.0, 0.5)}
    del datasets["imb_0.5"].obsm["batch_shift"]  # e.g. real data: no oracle
    scores = ms.sim.evaluate_datasets(datasets, {"mixing": knn_mixing}, features=True)
    assert set(scores.loc[scores["dataset_id"] == "imb_0.0", "method_id"]) >= {"oracle", "no_integration"}
    assert "oracle" not in set(scores.loc[scores["dataset_id"] == "imb_0.5", "method_id"])
    assert {"batch_imbalance", "batch_imbalance_gini", "n_cells"} <= set(scores.columns)
    assert "X_no_integration" in datasets["imb_0.5"].obsm
    r = ms.MetricExplorer(scores).response("batch_imbalance", controls=True, min_points=2)
    assert not r.empty


def test_surrogates_accept_sparse_features():
    adata = ms.sim.simulate_dataset(n_cells=100, n_dims=4)
    dense = ms.sim.overcorrect(adata, use_rep=None, strength=0.5)
    adata.X = sparse.csr_matrix(adata.X)
    np.testing.assert_allclose(ms.sim.overcorrect(adata, use_rep=None, strength=0.5), dense, atol=1e-5)


def test_simulate_dataset_composition_knobs():
    base = ms.pp.dataset_features(ms.sim.simulate_dataset(n_cells=3000, n_batches=6))
    rare = ms.pp.dataset_features(ms.sim.simulate_dataset(n_cells=3000, n_batches=6, cell_type_imbalance=0.6))
    shifted = ms.pp.dataset_features(ms.sim.simulate_dataset(n_cells=3000, n_batches=6, composition_shift=1))
    assert rare["cell_type_imbalance_gini"] == pytest.approx(0.6, abs=0.05)
    assert shifted["batch_cell_type_association"] > base["batch_cell_type_association"] + 0.3


@pytest.fixture(scope="module")
def real_like():
    real = ms.sim.simulate_dataset(
        n_cells=4000,
        n_batches=8,
        n_cell_types=7,
        batch_imbalance=0.55,
        cell_type_imbalance=0.5,
        composition_shift=0.6,
        batch_effect=3,
        n_groups=4,
        seed=11,
    )
    real.obs["donor_id"] = real.obs["batch_group"]
    return ms.pp.dataset_feature_table({"real": real}, expression=True).iloc[0]


def test_simulate_like_forces_characteristics(real_like):
    adata = ms.sim.simulate_like(real_like, max_cells=None)
    fit = ms.sim.characteristic_fit(adata).set_index("feature")
    assert set(fit.index) == set(ms.sim.FEATURE_PARAMS) | set(ms.sim.CALIBRATED_FEATURES)
    assert (fit["error"].abs() < 0.01 * fit["target"].abs().clip(lower=1)).all()
    capped = ms.sim.characteristic_fit(ms.sim.simulate_like(real_like, max_cells=2000)).set_index("feature")
    assert capped.loc["n_cells", "target"] == 2000
    assert capped.loc["cell_type_overlap", "error"] < 0  # smaller batches miss rare cell types
    assert adata.obs["donor_id"].nunique() == 4
    assert all(not hasattr(v, "dtype") for v in adata.uns["target_features"].values())


def test_simulate_like_overrides_and_passthrough(real_like):
    adata = ms.sim.simulate_like(real_like, calibrate=False, batch_imbalance_gini=0.1, n_dims=4, n_donors=50)
    assert adata.n_vars == 4
    assert adata.uns["target_features"]["batch_imbalance_gini"] == 0.1
    assert "n_donors" not in adata.uns["target_features"]  # more donors than batches: not nested
    assert "batch_variance_explained" in adata.uns["target_features"]  # recorded, not calibrated
    default = ms.sim.simulate_like(n_cells=100)
    assert default.n_obs == 100 and default.uns["target_features"] == {"n_cells": 100}


def test_force_one_characteristic_over_a_space(real_like):
    from functools import partial

    space = ms.sim.SearchSpace({"batch_imbalance_gini": (0, 0.6)}).grid(3)
    datasets = ms.sim.simulate_space(space, simulate=partial(ms.sim.simulate_like, real_like, max_cells=1000))
    fit = ms.sim.characteristic_fit(datasets)
    imb = fit[fit["feature"] == "batch_imbalance_gini"]
    np.testing.assert_allclose(imb["achieved"], [0, 0.3, 0.6], atol=0.02)
    assert set(fit["dataset_id"]) == {"sim_0", "sim_1", "sim_2"}


def test_subsample_cell_types():
    adata = ms.sim.simulate_dataset(n_cells=2000, n_cell_types=5)
    sub = ms.sim.subsample_cell_types(adata, 0.5)
    assert ms.pp.gini(sub.obs["cell_type"].value_counts()) == pytest.approx(0.5, abs=0.03)
    assert sub.uns["perturbation"] == {"cell_type_imbalance": 0.5}
