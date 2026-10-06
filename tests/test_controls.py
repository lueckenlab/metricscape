import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from scipy import sparse

import metricscape as ms


@pytest.fixture
def small() -> ad.AnnData:
    X = np.arange(16, dtype=float).reshape(8, 2)
    obs = pd.DataFrame({"batch": ["a"] * 4 + ["b"] * 4, "cell_type": ["t", "u"] * 4}, index=[f"c{i}" for i in range(8)])
    return ad.AnnData(X=X, obs=obs, layers={"normalized": X * 10})


@pytest.fixture
def sparse_adata() -> ad.AnnData:
    rng = np.random.default_rng(0)
    n = 300
    X = sparse.random(n, 100, density=0.1, format="csr", random_state=0, dtype=np.float32)
    obs = pd.DataFrame(
        {"batch": rng.choice(["a", "b", "c"], n), "cell_type": rng.choice(["t", "u", "v"], n)},
        index=[f"c{i}" for i in range(n)],
    )
    return ad.AnnData(X=X, obs=obs)


def test_embed_cell_types_is_sparse(small):
    ms.controls.embed_cell_types(small)
    emb = small.obsm["X_embed_cell_types"]
    assert sparse.issparse(emb) and emb.format == "csr"
    assert emb.toarray().tolist()[:2] == [[1, 0], [0, 1]]
    ms.controls.embed_cell_types_jittered(small, jitter=0.01, seed=0, key_added="jit")
    assert np.abs(small.obsm["jit"] - emb.toarray()).max() <= 0.01


def test_shuffles_permute_pca_within_partition(sparse_adata):
    X = sparse_adata.X
    ms.controls.shuffle_integration_by_batch(sparse_adata, n_comps=10, seed=1)
    assert sparse_adata.X is X  # features untouched, not densified
    assert not sparse_adata.layers  # no feature copies by default
    pcs = sparse_adata.obsm["X_pca"]
    out = sparse_adata.obsm["X_shuffle_integration_by_batch"]
    batch = sparse_adata.obs["batch"].to_numpy()
    for b in "abc":
        assert sorted(out[batch == b, 0]) == pytest.approx(sorted(pcs[batch == b, 0]))
    ms.controls.shuffle_integration_by_cell_type(sparse_adata, seed=1)
    ct = sparse_adata.obs["cell_type"].to_numpy()
    out = sparse_adata.obsm["X_shuffle_integration_by_cell_type"]
    assert sorted(out[ct == "t", 0]) == pytest.approx(sorted(pcs[ct == "t", 0]))


def test_shuffle_embedding_equals_pca_of_shuffled_features(sparse_adata):
    ms.controls.shuffle_integration(sparse_adata, n_comps=5, features_key="shuffled", seed=3)
    shuffled = sparse_adata.layers["shuffled"]
    assert sparse.issparse(shuffled)  # feature output keeps sparsity
    expected = sc.pp.pca(shuffled, n_comps=5)
    np.testing.assert_allclose(sparse_adata.obsm["X_shuffle_integration"], expected, atol=1e-4)


def test_layer_is_used(small):
    ms.controls.shuffle_integration(small, layer="normalized", n_comps=1, features_key="shuffled", seed=0)
    assert sorted(small.layers["shuffled"][:, 0]) == sorted(small.layers["normalized"][:, 0])


def test_pca_pads_and_handles_sparse():
    X = np.random.default_rng(0).normal(size=(30, 8))
    assert ms.controls.pca(X, n_comps=5).shape == (30, 5)
    assert np.allclose(ms.controls.pca(X[:3], n_comps=5)[:, 2:], 0)
    assert np.allclose(ms.controls.pca(X[:1], n_comps=5), 0)
    assert ms.controls.pca(sparse.csr_matrix(np.abs(X)), n_comps=5).shape == (30, 5)


def test_no_integration_reuses_existing_pca():
    adata = ms.sim.simulate_dataset(n_cells=100, n_dims=6)
    ms.controls.no_integration(adata, n_comps=4)
    assert adata.obsm["X_no_integration"].shape == (100, 4)
    assert "pca" in adata.uns  # computed with scanpy defaults
    adata.obsm["X_custom"] = np.ones((100, 3))
    ms.controls.no_integration(adata, use_rep="X_custom", key_added="X_reused")
    assert adata.obsm["X_reused"].shape == (100, 3)


def test_no_integration_batch_pads_small_batches():
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({"batch": ["a"] * 25 + ["b"] * 5}, index=[f"c{i}" for i in range(30)])
    adata = ad.AnnData(X=sparse.csr_matrix(np.abs(rng.normal(size=(30, 8)))), obs=obs)
    ms.controls.no_integration_batch(adata, n_comps=10)
    out = adata.obsm["X_no_integration_batch"]
    assert out.shape == (30, 10)
    assert np.allclose(out[25:, 4:], 0)


def test_run_controls_on_sparse_data(sparse_adata):
    X = sparse_adata.X
    ms.controls.run_controls(sparse_adata, n_comps=10)
    for name in ms.controls.CONTROL_TYPES:
        assert sparse_adata.obsm[f"X_{name}"].shape[0] == sparse_adata.n_obs
    assert sparse_adata.X is X and not sparse_adata.layers
    assert sparse_adata.obsm["X_no_integration"].shape == (300, 10)
    assert sparse.issparse(sparse_adata.obsm["X_embed_cell_types"])
    ms.controls.run_controls(sparse_adata, controls=["no_integration"], key_prefix="ctrl_")
    np.testing.assert_array_equal(sparse_adata.obsm["ctrl_no_integration"], sparse_adata.obsm["X_pca"])
