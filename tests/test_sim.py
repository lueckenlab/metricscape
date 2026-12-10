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
    space = ms.sim.SearchSpace({"noise": (1, 5)}).grid(3)
    scores = ms.sim.evaluate_space(space.assign(n_cells=150, n_dims=5), {"mixing": knn_mixing})
    assert {"oracle", "no_integration", "embed_cell_types", "shuffle_integration"} <= set(scores["method_id"])
    assert list(scores.columns[:3]) == ["dataset_id", "method_id", "metric_id"]
    ex = ms.MetricExplorer(scores)
    order = ex.control_ordering()
    assert order.loc["mixing", "negative"] > order.loc["mixing", "baseline"]
    unint = scores[scores["method_id"] == "no_integration"].sort_values("noise")["metric_value"].to_numpy()
    oracle = scores[scores["method_id"] == "oracle"].sort_values("noise")["metric_value"].to_numpy()
    assert (unint < oracle).all()


def test_simulate_space_records_covariates():
    space = ms.sim.SearchSpace({"noise": (1, 2)}).grid(2).assign(n_cells=100)
    datasets = ms.sim.simulate_space(space, seed=None)
    assert list(datasets) == ["sim_0", "sim_1"]
    assert datasets["sim_1"].uns["search_space"] == {"noise": 2, "n_cells": 100}
    assert datasets["sim_1"].uns["sim_params"]["noise"] == 2


def test_perturbation_records_accumulate():
    adata = ms.sim.simulate_dataset(n_cells=400, n_batches=4, cell_type_proportions=[0.25] * 4)
    sub = ms.sim.subsample_batches(adata, 0.3)
    sub = ms.sim.restrict_cell_types(sub, 0.5)
    ms.sim.pseudo_batches(sub, 2)
    ms.sim.coarsen_labels(sub, {}, label_key="cell_type")
    assert sub.uns["perturbation"] == {
        "batch_imbalance": 0.3,
        "cell_type_overlap": 0.5,
        "n_pseudo_batches": 2,
        "pseudo_batch_imbalance": 0.0,
        "n_coarse_labels": sub.obs["cell_type"].nunique(),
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


# --- simulate_dataset --------------------------------------------------------------------------


def test_simulate_dataset_outputs():
    adata = ms.sim.simulate_dataset(n_cells=500, n_batches=3, n_dims=8, seed=1)
    assert adata.shape == (500, 8)
    assert set(adata.obsm) == {"X_true", "batch_shift", "bio_shift"}
    assert list(adata.obs.columns) == ["batch", "cell_type"]
    assert adata.obs["batch"].nunique() == 3
    assert adata.uns["sim_params"]["n_cells"] == 500
    # X = biology + batch shift + noise, X_true = biology + noise
    np.testing.assert_allclose(adata.X, adata.obsm["X_true"] + adata.obsm["batch_shift"], atol=1e-5)


def test_simulate_dataset_proportions_are_exact():
    adata = ms.sim.simulate_dataset(n_cells=1000, cell_type_proportions=[0.5, 0.25, 0.15, 0.1], seed=3)
    assert adata.obs["cell_type"].value_counts().sort_index().tolist() == [500, 250, 150, 100]
    with pytest.raises(ValueError, match="sum to 1"):
        ms.sim.simulate_dataset(cell_type_proportions=[0.5, 0.2])


def test_integrate_and_remove_biology():
    adata = ms.sim.simulate_dataset(n_cells=400, seed=7)
    true, batch_shift, bio_shift = (adata.obsm[k] for k in ("X_true", "batch_shift", "bio_shift"))
    np.testing.assert_allclose(ms.sim.integrate(adata), true, atol=1e-5)
    np.testing.assert_allclose(ms.sim.integrate(adata, strength=0), adata.X, atol=1e-5)
    np.testing.assert_allclose(ms.sim.integrate(adata, strength=0.25), true + 0.75 * batch_shift, atol=1e-5)
    # the two surrogates combine: 70% of the batch effect removed, 40% of the biology removed
    adata.obsm["X_integrated"] = ms.sim.integrate(adata, strength=0.7)
    emb = ms.sim.remove_biology(adata, strength=0.4, use_rep="X_integrated")
    np.testing.assert_allclose(emb, true + 0.3 * batch_shift - 0.4 * bio_shift, atol=1e-5)
    # with all biology removed, only noise (and the batch effect) is left: cell types sit on top of each other
    noise_only = ms.sim.remove_biology(adata, use_rep="X_true")
    centroids = pd.DataFrame(noise_only).groupby(adata.obs["cell_type"].to_numpy()).mean()
    assert np.abs(centroids.to_numpy()).max() < 0.5


def test_nested_only_integration_keeps_group_effect():
    adata = ms.sim.simulate_dataset(n_cells=400, n_batches=4, seed=3)
    sites = {"batch_0": "group_0", "batch_1": "group_0", "batch_2": "group_1", "batch_3": "group_1"}
    adata.obs["batch_group"] = adata.obs["batch"].map(sites)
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


def test_surrogates_accept_sparse_features():
    adata = ms.sim.simulate_dataset(n_cells=100, n_dims=4)
    dense = ms.sim.overcorrect(adata, use_rep=None, strength=0.5)
    adata.X = sparse.csr_matrix(adata.X)
    np.testing.assert_allclose(ms.sim.overcorrect(adata, use_rep=None, strength=0.5), dense, atol=1e-5)


@pytest.mark.parametrize("n_batches", [2, 3, 5])
def test_simulate_dataset_equal_distances(n_batches):
    adata = ms.sim.simulate_dataset(
        n_cells=600,
        n_batches=n_batches,
        cell_type_proportions=[0.2, 0.2, 0.2, 0.2, 0.1, 0.1],
        seed=2,
    )

    def pairwise_distances(rep, key):
        centres = pd.DataFrame(adata.obsm[rep]).groupby(adata.obs[key].to_numpy()).first().to_numpy()
        i, j = np.triu_indices(len(centres), k=1)
        return np.linalg.norm(centres[i] - centres[j], axis=1)

    np.testing.assert_allclose(pairwise_distances("bio_shift", "cell_type"), ms.sim.CELL_TYPE_DISTANCE, rtol=1e-5)
    np.testing.assert_allclose(pairwise_distances("batch_shift", "batch"), ms.sim.BATCH_DISTANCE, rtol=1e-5)


def test_simulate_dataset_too_many_types_for_dims():
    with pytest.raises(ValueError, match="equidistant"):
        ms.sim.simulate_dataset(n_dims=2, cell_type_proportions=[0.25] * 4)


def test_simulate_dataset_same_proportions_in_every_batch():
    adata = ms.sim.simulate_dataset(n_cells=1000, n_batches=2, cell_type_proportions=[0.5, 0.5], seed=4)
    counts = pd.crosstab(adata.obs["batch"], adata.obs["cell_type"])
    assert counts.to_numpy().tolist() == [[250, 250], [250, 250]]


def test_simulate_dataset_proportions_per_batch():
    adata = ms.sim.simulate_dataset(
        n_cells=1200, n_batches=3, cell_type_proportions_per_batch=[[0.3, 0.7], [0.5, 0.5], [1, 0]], seed=4
    )
    counts = pd.crosstab(adata.obs["batch"], adata.obs["cell_type"])
    assert counts.to_numpy().tolist() == [[120, 280], [200, 200], [400, 0]]  # equal batch sizes


def test_simulate_dataset_batch_imbalance_keeps_each_batch_mix():
    adata = ms.sim.simulate_dataset(
        n_cells=1000, n_batches=3, batch_imbalance=0.3, cell_type_proportions_per_batch=[[0.3, 0.7], [0.5, 0.5], [1, 0]]
    )
    sizes = adata.obs["batch"].value_counts().sort_index()
    assert sizes.sum() == 1000 and sizes.is_monotonic_decreasing  # batch 0 largest
    assert ms.pp.gini(sizes.to_numpy()) == pytest.approx(0.3, abs=0.01)
    mix = pd.crosstab(adata.obs["batch"], adata.obs["cell_type"], normalize="index")
    np.testing.assert_allclose(mix.to_numpy(), [[0.3, 0.7], [0.5, 0.5], [1, 0]], atol=0.01)
    with pytest.raises(ValueError, match="batch_imbalance"):
        ms.sim.simulate_dataset(batch_imbalance=1)


def test_simulate_dataset_one_batch():
    adata = ms.sim.simulate_dataset(n_cells=1000, n_batches=1, cell_type_proportions=[0.99, 0.01])
    assert adata.obs["batch"].unique().tolist() == ["batch_0"]
    assert adata.obs["cell_type"].value_counts().sort_index().tolist() == [990, 10]
    assert not adata.obsm["batch_shift"].any()  # no batch effect with one batch


def test_assign_batches_checks_counts():
    groups = np.repeat([0, 1], [6, 4])
    with pytest.raises(ValueError, match="group sizes"):
        ms.sim.assign_batches(groups, [[3, 2], [3, 1]], rng=np.random.default_rng(0))


def test_simulate_dataset_validation():
    with pytest.raises(ValueError, match="Unknown structure"):
        ms.sim.simulate_dataset(structure="trajectory")
    with pytest.raises(ValueError, match="not both"):
        ms.sim.simulate_dataset(cell_type_proportions=[0.5, 0.5], cell_type_proportions_per_batch=[[1, 0], [0, 1]])
    with pytest.raises(ValueError, match="one row per batch"):
        ms.sim.simulate_dataset(n_batches=3, cell_type_proportions_per_batch=[[1, 0], [0, 1]])
    with pytest.raises(ValueError, match="sum to 1"):
        ms.sim.simulate_dataset(cell_type_proportions_per_batch=[[0.5, 0.4], [0.5, 0.5]])
