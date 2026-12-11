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
    space = ms.sim.SearchSpace({"batch_effect": (0, 1)}).grid(3)
    scores = ms.sim.evaluate_space(space.assign(n_cells=150, n_dims=5), {"mixing": knn_mixing})
    assert {"no_integration", "embed_cell_types", "shuffle_integration"} <= set(scores["method_id"])
    assert list(scores.columns[:3]) == ["dataset_id", "method_id", "metric_id"]
    ex = ms.MetricExplorer(scores)
    order = ex.control_ordering()
    assert order.loc["mixing", "negative"] > order.loc["mixing", "baseline"]
    # the unintegrated data mixes worse as the batch effect grows
    unint = scores[scores["method_id"] == "no_integration"].sort_values("batch_effect")["metric_value"].to_numpy()
    assert unint[0] > unint[-1]


def test_simulate_space_records_covariates():
    space = ms.sim.SearchSpace({"batch_effect": (0, 0.5)}).grid(2).assign(n_cells=100)
    datasets = ms.sim.simulate_space(space, seed=None)
    assert list(datasets) == ["sim_0", "sim_1"]
    assert datasets["sim_1"].uns["search_space"] == {"batch_effect": 0.5, "n_cells": 100}
    assert datasets["sim_1"].uns["sim_params"]["batch_effect"] == 0.5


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
    scores = ms.sim.evaluate_datasets(datasets, {"mixing": knn_mixing}, features=True)
    assert set(scores["method_id"]) >= {"no_integration", "embed_cell_types", "shuffle_integration"}
    assert {"batch_imbalance", "batch_imbalance_gini", "n_cells"} <= set(scores.columns)
    assert "X_no_integration" in datasets["imb_0.5"].obsm
    r = ms.MetricExplorer(scores).response("batch_imbalance", controls=True, min_points=2)
    assert not r.empty


# --- simulate_dataset --------------------------------------------------------------------------


def test_simulate_dataset_outputs():
    adata = ms.sim.simulate_dataset(n_cells=500, n_batches=3, n_dims=8, seed=1)
    assert adata.shape == (500, 8)
    assert set(adata.obsm) == {"X_true", "batch_shift", "X_bio"}
    np.testing.assert_allclose(adata.X, adata.obsm["X_true"] + adata.obsm["batch_shift"], atol=1e-5)
    assert list(adata.obs.columns) == ["batch", "cell_type"]
    assert adata.obs["batch"].nunique() == 3
    assert adata.uns["sim_params"]["batch_effect"] == 1


def test_simulate_dataset_cell_cycle_scores():
    adata = ms.sim.simulate_dataset(n_cells=300, cell_cycle=2.0, seed=1)
    assert {"S_score", "G2M_score"} <= set(adata.obs.columns)
    radius = np.hypot(adata.obs["S_score"], adata.obs["G2M_score"])
    np.testing.assert_allclose(radius, 1.0, rtol=1e-5)  # unit scores; `cell_cycle` sets the radius in the embedding


def test_simulate_dataset_proportions_are_exact():
    adata = ms.sim.simulate_dataset(n_cells=1000, cell_type_proportions=[0.5, 0.25, 0.15, 0.1], seed=3)
    assert adata.obs["cell_type"].value_counts().sort_index().tolist() == [500, 250, 150, 100]
    with pytest.raises(ValueError, match="sum to 1"):
        ms.sim.simulate_dataset(cell_type_proportions=[0.5, 0.2])


def test_surrogates_reuse_the_same_cells():
    adata = ms.sim.simulate_dataset(n_cells=400, seed=7)
    no_batch = ms.sim.simulate_dataset(n_cells=400, batch_effect=0.0, seed=7)
    pd.testing.assert_frame_equal(adata.obs, no_batch.obs)  # same cells and labels
    np.testing.assert_allclose(adata.obsm["X_true"], no_batch.obsm["X_true"], atol=1e-5)  # same biology and noise

    np.testing.assert_allclose(ms.sim.integrate(adata), adata.obsm["X_true"], atol=1e-5)
    np.testing.assert_allclose(ms.sim.integrate(adata, strength=0), adata.X, atol=1e-5)
    half = ms.sim.integrate(adata, strength=0.5)
    np.testing.assert_allclose(half, adata.X - 0.5 * adata.obsm["batch_shift"], atol=1e-5)
    np.testing.assert_allclose(ms.sim.knob_embedding(adata, 1, 0.5), half, atol=1e-5)

    # removing all biology leaves only noise (plus the mean)
    flat = ms.sim.attenuate_biology(adata)
    noise = adata.obsm["X_true"] - adata.obsm["X_bio"]
    np.testing.assert_allclose(flat - flat.mean(0), noise - noise.mean(0), atol=1e-4)


def test_integrate_selected_batches():
    adata = ms.sim.simulate_dataset(n_cells=300, n_batches=3, seed=2)
    out = ms.sim.integrate(adata, batches=["batch_1"])
    in_b1 = (adata.obs["batch"] == "batch_1").to_numpy()
    np.testing.assert_allclose(out[in_b1], adata.obsm["X_true"][in_b1], atol=1e-5)
    np.testing.assert_allclose(out[~in_b1], adata.X[~in_b1], atol=1e-5)


@pytest.mark.parametrize("structure", ["hierarchy", "trajectory"])
def test_other_structures(structure):
    adata = ms.sim.simulate_dataset(structure=structure, n_cells=300, seed=0)
    extra = {"hierarchy": "lineage", "trajectory": "pseudotime"}[structure]
    assert extra in adata.obs


def test_perturbations_keep_the_layout():
    adata = ms.sim.simulate_dataset(n_cells=300, seed=0)
    for out in (
        ms.sim.scale_cells(adata, 2),
        ms.sim.split_batch(adata),
        ms.sim.split_label_clones(adata),
        ms.sim.change_density(adata),
        ms.sim.change_shape(adata),
    ):
        np.testing.assert_allclose(out.X, out.obsm["X_true"] + out.obsm["batch_shift"], atol=1e-4)
        assert "perturbation" in out.uns
    assert ms.sim.scale_cells(adata, 2).n_obs == 600
    assert ms.sim.split_batch(adata).obs["batch"].nunique() == 3
    assert ms.sim.split_label_clones(adata).obs["cell_type"].nunique() == 5
    X = adata.obsm["X_true"]
    assert ms.sim.change_dimensions(X, 15).shape == (300, 15)
    assert ms.sim.change_dimensions(X, 3).shape == (300, 3)
    moved = ms.sim.transform_embedding(X, scale=2.0, shift=1.0)
    from scipy.spatial.distance import pdist

    np.testing.assert_allclose(pdist(moved), 2 * pdist(X), rtol=1e-4)


@pytest.mark.parametrize("n_batches", [2, 3, 5])
def test_simulate_dataset_equal_distances(n_batches):
    adata = ms.sim.simulate_dataset(
        noise=0.0,
        n_cells=600,
        n_batches=n_batches,
        cell_type_proportions=[0.2, 0.2, 0.2, 0.2, 0.1, 0.1],
        seed=2,
    )

    def pairwise_distances(rep, key):
        centres = pd.DataFrame(adata.obsm[rep]).groupby(adata.obs[key].to_numpy()).first().to_numpy()
        i, j = np.triu_indices(len(centres), k=1)
        return np.linalg.norm(centres[i] - centres[j], axis=1)

    np.testing.assert_allclose(pairwise_distances("X_bio", "cell_type"), ms.sim.CELL_TYPE_DISTANCE, rtol=1e-5)
    np.testing.assert_allclose(pairwise_distances("batch_shift", "batch"), ms.sim.BATCH_DISTANCE, rtol=1e-5)


def test_simulate_dataset_too_many_types_for_dims():
    with pytest.raises(ValueError, match="equidistant"):
        ms.sim.simulate_dataset(n_dims=2, cell_type_proportions=[0.25] * 4)


def test_simulate_dataset_composition():
    def simulate(composition):
        return ms.sim.simulate_dataset(n_cells=1000, n_batches=2, composition=composition, seed=4)

    def ct3_share_in_batch_0(adata):  # ct_3 is the last cell type
        return (adata.obs.loc[adata.obs["cell_type"] == "ct_3", "batch"] == "batch_0").mean()

    none, half, full = simulate(0), simulate(0.5), simulate(1)
    assert ct3_share_in_batch_0(none) == pytest.approx(0.5)
    assert ct3_share_in_batch_0(half) == pytest.approx(0.75)
    assert ct3_share_in_batch_0(full) == 1

    # the other cell types stay evenly split
    counts = pd.crosstab(full.obs["cell_type"], full.obs["batch"])
    assert counts.loc[["ct_0", "ct_1", "ct_2"]].eq(150).all().all()

    # raising composition only moves ct_3 cells into batch 0
    moved = half.obs["batch"] != full.obs["batch"]
    assert (half.obs.loc[moved, "cell_type"] == "ct_3").all()
    assert (full.obs.loc[moved, "batch"] == "batch_0").all()


def test_simulate_dataset_validation():
    with pytest.raises(ValueError, match="Unknown structure"):
        ms.sim.simulate_dataset(structure="tree")
    with pytest.raises(ValueError, match="must be in"):
        ms.sim.simulate_dataset(composition=2)
    adata = ms.sim.simulate_dataset(n_cells=100)
    for kwargs in ({"bio_signal": 1.5}, {"batch_removal": -0.1}):
        with pytest.raises(ValueError, match="must be in"):
            ms.sim.knob_embedding(adata, **kwargs)
